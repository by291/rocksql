// =============================================================================
// optimizer/rewrites/cte_cost_optimizer.cpp — Cost-Based CTE Materialization vs Inlining
// =============================================================================
//
// Stage 2.5 CBO pass deciding whether each non-recursive, non-explicitly-
// materialized `LogicalCteAnchor` should remain materialized (evaluated once
// into `CteMaterializeState`) or be inlined into its `1..4` consumer
// `LogicalCteScan` sites as `LogicalSubquery(CloneLogicalPlanWithFreshBindings)`.
//
// Key Invariants:
//   1. `CloneLogicalPlanWithFreshBindings` allocates fresh `table_index`es,
//      preserves non-contiguous `explicit_bindings`, clones & remaps
//      `check_constraints` on `LogicalGet`, allocates fresh `mark_binding` on
//      `JoinType::MARK` joins, and allocates fresh `cte_id`s ONLY for nested
//      `LogicalCteAnchor`s inside the cloned producer while preserving outer
//      enclosing `cte_id`s on `LogicalCteScan`s.
//   2. Safety gates strictly preserve materialization for:
//        - `is_recursive || explicit_materialized`,
//        - producers containing `VOLATILE`, `BoundOuterColRefExpr`,
//          `BoundSubqueryExpr`, `LOCK_ROWS`, `RECURSIVE_UNION`,
//          `WORK_TABLE_SCAN`, `DEPENDENT_JOIN`, or DML,
//        - consumers referencing `cte_id` inside a `BoundSubqueryExpr`,
//        - `ref_count > kMaxInlineCteRefs (4)`.
//   3. Symmetric physical-optimizer preview costing: BOTH the materialized
//      trial (`cost_mat`, including `0.5 * producer_rows` materialization write
//      cost) AND the Stage-2-normalized inlined trial (`cost_inline`) run
//      through read-only `PhysicalOptimizer::Optimize` so pushed consumer
//      filters unlocking indexes are priced apples-to-apples against
//      materialized scans.
//   4. On commit, returns the Stage-2-normalized pure logical tree so Stage
//      2.5 `ApplyEagerAggregationInPlan`, Stage 3 DPhyp, and
//      `PhysicalOptimizer::Optimize` optimize the full plan holistically.
// =============================================================================

#include "optimizer/rewrites/cte_cost_optimizer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/physical_optimizer.hpp"

namespace rocksql {
namespace {

constexpr size_t kMaxInlineCteRefs = 4;
constexpr double kCteMaterializeWriteCostPerRow = 0.5;
constexpr double kCteInlineCostThreshold = 0.95;

// Scoped RAII helper maintaining `CteLogicalPropertiesMap` entries during
// top-down recursion through nested `LogicalCteAnchor`s.
class ScopedCteEntry {
 public:
  ScopedCteEntry(
      ankerl::unordered_dense::map<uint64_t, CteProducerProperties>* map,
      uint64_t cte_id, CteProducerProperties props)
      : map_(map), cte_id_(cte_id) {
    auto it = map_->find(cte_id_);
    if (it != map_->end()) {
      prev_ = std::move(it->second);
      it->second = std::move(props);
    } else {
      map_->emplace(cte_id_, std::move(props));
    }
  }

  ~ScopedCteEntry() {
    if (prev_.has_value()) {
      (*map_)[cte_id_] = std::move(*prev_);
    } else {
      map_->erase(cte_id_);
    }
  }

  ScopedCteEntry(const ScopedCteEntry&) = delete;
  ScopedCteEntry& operator=(const ScopedCteEntry&) = delete;

 private:
  ankerl::unordered_dense::map<uint64_t, CteProducerProperties>* map_;
  uint64_t cte_id_;
  std::optional<CteProducerProperties> prev_;
};

// =============================================================================
// Deep Logical Plan Cloner with Fresh Bindings & Scoped Nested CTE IDs
// =============================================================================

class LogicalPlanCloner {
 public:
  // Optional inline substitution: if `inline_cte_id != 0`, every
  // `LogicalCteScan` matching `inline_cte_id` is replaced with a
  // `LogicalSubquery` wrapping a freshly cloned `inline_producer` while
  // keeping `scan.table_index` and `scan.bindings` (or fresh bindings when
  // `preserve_root_scan_bindings == false`).
  explicit LogicalPlanCloner(uint64_t inline_cte_id = 0,
                             const LogicalPlanNode* inline_producer = nullptr)
      : inline_cte_id_(inline_cte_id), inline_producer_(inline_producer) {}

  [[nodiscard]] std::unique_ptr<LogicalPlanNode> Clone(
      const LogicalPlanNode& node) {
    switch (node.kind) {
      case LogicalPlanKind::GET: {
        const auto& g = static_cast<const LogicalGet&>(node);
        const uint64_t new_tbl = AllocateTableIndex();
        RegisterBaseTableRemap(g.table_index, new_tbl, g.table.get());

        auto checks = CloneAndRemapChecks(g.check_constraints);
        auto out =
            std::make_unique<LogicalGet>(g.table, g.projected_col_indices,
                                         g.schema, new_tbl, std::move(checks));
        RecordBindingPairs(g.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::VIRTUAL_SCAN: {
        const auto& v = static_cast<const LogicalVirtualScan&>(node);
        const uint64_t new_tbl = AllocateTableIndex();
        auto out = std::make_unique<LogicalVirtualScan>(
            v.virtual_table, v.table_name, v.projected_col_indices, v.schema,
            new_tbl);
        RecordBindingPairs(v.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::VALUES: {
        const auto& v = static_cast<const LogicalValues&>(node);
        const uint64_t new_tbl = AllocateTableIndex();
        std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows_copy;
        rows_copy.reserve(v.rows.size());
        for (const auto& row : v.rows) {
          std::vector<std::unique_ptr<BoundExpr>> r;
          r.reserve(row.size());
          for (const auto& cell : row) {
            r.push_back(CloneAndRemapExpr(cell.get()));
          }
          rows_copy.push_back(std::move(r));
        }
        std::vector<ColumnBinding> new_bindings =
            RemapExplicitBindings(v.bindings, new_tbl);
        auto out = std::make_unique<LogicalValues>(
            v.schema, std::move(rows_copy), new_tbl, new_bindings);
        RecordBindingPairs(v.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::TABLE_FUNC: {
        const auto& tf = static_cast<const LogicalTableFunc&>(node);
        const uint64_t new_tbl = AllocateTableIndex();
        std::vector<std::unique_ptr<BoundExpr>> args_copy;
        args_copy.reserve(tf.args.size());
        for (const auto& a : tf.args) {
          args_copy.push_back(CloneAndRemapExpr(a.get()));
        }
        auto out = std::make_unique<LogicalTableFunc>(
            tf.func, std::move(args_copy), tf.bind_data, tf.schema, new_tbl,
            tf.projected_columns, tf.with_ordinality);
        RecordBindingPairs(tf.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::JSON_TABLE: {
        const auto& jt = static_cast<const LogicalJsonTable&>(node);
        const uint64_t new_tbl = AllocateTableIndex();
        std::vector<BoundJsonPassingArg> pass_copy;
        pass_copy.reserve(jt.passing.size());
        for (const BoundJsonPassingArg& p : jt.passing) {
          pass_copy.push_back(BoundJsonPassingArg{
              .name = p.name,
              .expr = CloneAndRemapExpr(p.expr.get()),
              .format = p.format,
          });
        }
        auto clone_plan = [&](auto& self, const BoundJsonTablePlanNode* plan)
            -> std::unique_ptr<BoundJsonTablePlanNode> {
          if (plan == nullptr) {
            return nullptr;
          }
          auto copy = std::make_unique<BoundJsonTablePlanNode>();
          copy->path_canonical = plan->path_canonical;
          copy->path_name = plan->path_name;
          copy->columns.reserve(plan->columns.size());
          for (const BoundJsonTableColumn& col : plan->columns) {
            copy->columns.push_back(BoundJsonTableColumn{
                .kind = col.kind,
                .name = col.name,
                .type = col.type,
                .output_col_idx = col.output_col_idx,
                .path_canonical = col.path_canonical,
                .format = col.format,
                .wrapper = col.wrapper,
                .quotes = col.quotes,
                .on_empty = col.on_empty,
                .on_empty_expr = CloneAndRemapExpr(col.on_empty_expr.get()),
                .on_error = col.on_error,
                .on_error_expr = CloneAndRemapExpr(col.on_error_expr.get()),
            });
          }
          copy->nested_children.reserve(plan->nested_children.size());
          for (const auto& child : plan->nested_children) {
            copy->nested_children.push_back(self(self, child.get()));
          }
          return copy;
        };
        auto out = std::make_unique<LogicalJsonTable>(
            CloneAndRemapExpr(jt.context_expr.get()), jt.context_format,
            std::move(pass_copy), clone_plan(clone_plan, jt.root_plan.get()),
            jt.on_error, jt.alias, jt.schema, new_tbl, jt.projected_columns);
        RecordBindingPairs(jt.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::CTE_SCAN: {
        const auto& cs = static_cast<const LogicalCteScan&>(node);
        if (inline_cte_id_ != 0 && cs.cte_id == inline_cte_id_ &&
            inline_producer_ != nullptr) {
          auto prod_clone =
              CloneLogicalPlanWithFreshBindings(*inline_producer_);
          if (prod_clone == nullptr ||
              prod_clone->bindings.size() != cs.bindings.size()) {
            return nullptr;
          }
          const uint64_t new_tbl = AllocateTableIndex();
          std::vector<ColumnBinding> new_bindings =
              RemapExplicitBindings(cs.bindings, new_tbl);
          auto out = std::make_unique<LogicalSubquery>(
              cs.alias.empty() ? cs.cte_name : cs.alias, cs.schema,
              std::move(prod_clone), new_tbl, new_bindings);
          RecordBindingPairs(cs.bindings, out->bindings, out->schema);
          return out;
        }

        const uint64_t new_tbl = AllocateTableIndex();
        uint64_t mapped_cte_id = cs.cte_id;
        if (auto it = cte_id_remap_.find(cs.cte_id);
            it != cte_id_remap_.end()) {
          mapped_cte_id = it->second;
        }
        std::vector<ColumnBinding> new_bindings =
            RemapExplicitBindings(cs.bindings, new_tbl);
        auto out = std::make_unique<LogicalCteScan>(mapped_cte_id, cs.cte_name,
                                                    cs.alias, cs.schema,
                                                    new_tbl, new_bindings);
        RecordBindingPairs(cs.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::CTE_ANCHOR: {
        const auto& anc = static_cast<const LogicalCteAnchor&>(node);
        if (anc.children.size() != 2 || anc.children[0] == nullptr ||
            anc.children[1] == nullptr) {
          return nullptr;
        }
        auto prod = Clone(*anc.children[0]);
        if (prod == nullptr) {
          return nullptr;
        }

        // Allocate a fresh `cte_id` for nested CTE anchors so cloned copies
        // never collide in `exec_ctx->state.cte_registry`.
        const uint64_t fresh_cte_id = AllocateCteId();
        std::optional<uint64_t> prev_id;
        if (auto it = cte_id_remap_.find(anc.cte_id);
            it != cte_id_remap_.end()) {
          prev_id = it->second;
          it->second = fresh_cte_id;
        } else {
          cte_id_remap_.emplace(anc.cte_id, fresh_cte_id);
        }

        auto cons = Clone(*anc.children[1]);

        if (prev_id.has_value()) {
          cte_id_remap_[anc.cte_id] = *prev_id;
        } else {
          cte_id_remap_.erase(anc.cte_id);
        }

        if (cons == nullptr) {
          return nullptr;
        }
        return std::make_unique<LogicalCteAnchor>(
            fresh_cte_id, anc.cte_name, anc.is_recursive, std::move(prod),
            std::move(cons), anc.explicit_materialized);
      }

      case LogicalPlanKind::FILTER: {
        const auto& f = static_cast<const LogicalFilter&>(node);
        if (f.children.size() != 1 || f.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*f.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }
        return std::make_unique<LogicalFilter>(
            CloneAndRemapExpr(f.predicate.get()), std::move(ch));
      }

      case LogicalPlanKind::PROJECTION: {
        const auto& p = static_cast<const LogicalProjection&>(node);
        if (p.children.size() != 1 || p.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*p.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }
        std::vector<std::unique_ptr<BoundExpr>> exprs;
        exprs.reserve(p.expressions.size());
        for (const auto& e : p.expressions) {
          exprs.push_back(CloneAndRemapExpr(e.get()));
        }
        const uint64_t new_tbl = AllocateTableIndex();
        std::vector<ColumnBinding> new_bindings =
            RemapExplicitBindings(p.bindings, new_tbl);
        auto out = std::make_unique<LogicalProjection>(
            std::move(exprs), p.schema, std::move(ch), new_tbl, new_bindings);
        RecordBindingPairs(p.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::SUBQUERY: {
        const auto& s = static_cast<const LogicalSubquery&>(node);
        if (s.children.size() != 1 || s.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*s.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }
        const uint64_t new_tbl = AllocateTableIndex();
        std::vector<ColumnBinding> new_bindings =
            RemapExplicitBindings(s.bindings, new_tbl);
        auto out = std::make_unique<LogicalSubquery>(
            s.alias, s.schema, std::move(ch), new_tbl, new_bindings);
        RecordBindingPairs(s.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::JOIN: {
        const auto& j = static_cast<const LogicalJoin&>(node);
        if (j.children.size() != 2 || j.children[0] == nullptr ||
            j.children[1] == nullptr) {
          return nullptr;
        }
        auto lhs = Clone(*j.children[0]);
        auto rhs = Clone(*j.children[1]);
        if (lhs == nullptr || rhs == nullptr) {
          return nullptr;
        }
        auto cond = CloneAndRemapExpr(j.condition.get());
        auto mtest = CloneAndRemapExpr(j.mark_test_expr.get());
        ColumnBinding new_mark = j.mark_binding;
        if (j.join_type == JoinType::MARK) {
          new_mark = ColumnBinding{AllocateTableIndex(), 0};
          RecordSingleBinding(j.mark_binding, new_mark,
                              LogicalType{TypeId::BOOLEAN}, j.mark_col_name);
        }
        return std::make_unique<LogicalJoin>(
            j.join_type, std::move(cond), std::move(lhs), std::move(rhs),
            new_mark, j.mark_col_name, std::move(mtest), j.mark_null_aware);
      }

      case LogicalPlanKind::AGGREGATE: {
        const auto& agg = static_cast<const LogicalAggregate&>(node);
        if (agg.children.size() != 1 || agg.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*agg.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }
        std::vector<std::unique_ptr<BoundExpr>> gb;
        gb.reserve(agg.group_by.size());
        for (const auto& g : agg.group_by) {
          gb.push_back(CloneAndRemapExpr(g.get()));
        }
        std::vector<std::unique_ptr<BoundAggExpr>> aggs;
        aggs.reserve(agg.aggregates.size());
        for (const auto& a : agg.aggregates) {
          if (a == nullptr) {
            aggs.push_back(nullptr);
            continue;
          }
          auto ac = a->CloneAgg();
          for (auto& arg : ac->args) {
            arg = RemapOwnedExpr(std::move(arg));
          }
          ac->filter_expr = RemapOwnedExpr(std::move(ac->filter_expr));
          for (BoundOrderByItem& ob : ac->order_by) {
            ob.expr = RemapOwnedExpr(std::move(ob.expr));
          }
          aggs.push_back(std::move(ac));
        }
        const uint64_t new_tbl = AllocateTableIndex();
        std::vector<ColumnBinding> new_bindings =
            RemapExplicitBindings(agg.bindings, new_tbl);
        auto out = std::make_unique<LogicalAggregate>(
            std::move(gb), std::move(aggs), agg.schema, std::move(ch), new_tbl,
            agg.grouping_sets, agg.grouping_func_args, new_bindings);
        RecordBindingPairs(agg.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::GAPFILL: {
        const auto& gf = static_cast<const LogicalGapfill&>(node);
        if (gf.children.size() != 1 || gf.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*gf.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }

        auto remap_b = [&](ColumnBinding b) -> ColumnBinding {
          auto it = expr_remap_.find(b);
          if (it != expr_remap_.end() && it->second != nullptr &&
              it->second->kind == BoundExprKind::COLUMN_REF) {
            return static_cast<const BoundColumnRefExpr&>(*it->second).binding;
          }
          return b;
        };

        const uint64_t new_tbl = AllocateTableIndex();
        ColumnBinding new_bucket = remap_b(gf.bucket_binding);
        std::vector<ColumnBinding> new_groups;
        new_groups.reserve(gf.group_key_bindings.size());
        for (const ColumnBinding& gb : gf.group_key_bindings) {
          new_groups.push_back(remap_b(gb));
        }

        std::vector<LogicalGapfillFillSpec> fills;
        fills.reserve(gf.fill_specs.size());
        for (size_t i = 0; i < gf.fill_specs.size(); ++i) {
          const LogicalGapfillFillSpec& src = gf.fill_specs[i];
          fills.push_back(LogicalGapfillFillSpec{
              .output_binding =
                  ColumnBinding{new_tbl, static_cast<uint32_t>(i)},
              .func_kind = src.func_kind,
              .treat_null_as_missing = src.treat_null_as_missing,
              .input_expr = CloneAndRemapExpr(src.input_expr.get()),
              .col_name = src.col_name,
          });
        }

        auto out = std::make_unique<LogicalGapfill>(
            new_bucket, std::move(new_groups),
            CloneAndRemapExpr(gf.width_expr.get()),
            CloneAndRemapExpr(gf.start_expr.get()),
            CloneAndRemapExpr(gf.finish_expr.get()),
            CloneAndRemapExpr(gf.origin_expr.get()),
            CloneAndRemapExpr(gf.offset_expr.get()),
            CloneAndRemapExpr(gf.timezone_expr.get()), gf.start_exclusive,
            gf.finish_inclusive, std::move(fills), std::move(ch), new_tbl);
        RecordBindingPairs(gf.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::WINDOW: {
        const auto& win = static_cast<const LogicalWindow&>(node);
        if (win.children.size() != 1 || win.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*win.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }
        std::vector<std::unique_ptr<BoundExpr>> part;
        part.reserve(win.partition_by.size());
        for (const auto& p : win.partition_by) {
          part.push_back(CloneAndRemapExpr(p.get()));
        }
        std::vector<BoundOrderByItem> ord;
        ord.reserve(win.order_by.size());
        for (const auto& ob : win.order_by) {
          ord.push_back(BoundOrderByItem{CloneAndRemapExpr(ob.expr.get()),
                                         ob.is_desc, ob.nulls_first});
        }
        std::vector<std::unique_ptr<BoundWindowExpr>> wins;
        wins.reserve(win.windows.size());
        for (const auto& w : win.windows) {
          if (w == nullptr) {
            wins.push_back(nullptr);
            continue;
          }
          auto wc = w->CloneWindow();
          for (auto& a : wc->args) {
            a = RemapOwnedExpr(std::move(a));
          }
          wc->filter_expr = RemapOwnedExpr(std::move(wc->filter_expr));
          for (auto& p : wc->partition_by) {
            p = RemapOwnedExpr(std::move(p));
          }
          for (auto& ob : wc->order_by) {
            ob.expr = RemapOwnedExpr(std::move(ob.expr));
          }
          wc->frame.start.offset =
              RemapOwnedExpr(std::move(wc->frame.start.offset));
          wc->frame.end.offset =
              RemapOwnedExpr(std::move(wc->frame.end.offset));
          wins.push_back(std::move(wc));
        }

        const size_t num_wins = win.windows.size();
        std::vector<ColumnSchema> win_schemas(
            win.schema.end() - static_cast<std::ptrdiff_t>(num_wins),
            win.schema.end());
        const uint64_t new_tbl = AllocateTableIndex();
        auto out = std::make_unique<LogicalWindow>(
            std::move(part), std::move(ord), std::move(wins),
            std::move(win_schemas), std::move(ch), new_tbl);
        RecordBindingPairs(win.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::PARTITIONED_TOP_N: {
        const auto& ptn = static_cast<const LogicalPartitionedTopN&>(node);
        if (ptn.children.size() != 1 || ptn.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*ptn.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }
        std::vector<std::unique_ptr<BoundExpr>> part;
        part.reserve(ptn.partition_by.size());
        for (const auto& p : ptn.partition_by) {
          part.push_back(CloneAndRemapExpr(p.get()));
        }
        std::vector<BoundOrderByItem> ord;
        ord.reserve(ptn.order_by.size());
        for (const auto& ob : ptn.order_by) {
          ord.push_back(BoundOrderByItem{CloneAndRemapExpr(ob.expr.get()),
                                         ob.is_desc, ob.nulls_first});
        }
        const uint64_t new_tbl = AllocateTableIndex();
        auto out = std::make_unique<LogicalPartitionedTopN>(
            ptn.func_kind, ptn.limit_k, std::move(part), std::move(ord),
            ptn.rank_col_schema, std::move(ch), new_tbl);
        RecordBindingPairs(ptn.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::SORT: {
        const auto& s = static_cast<const LogicalSort&>(node);
        if (s.children.size() != 1 || s.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*s.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }
        std::vector<BoundOrderByItem> ord;
        ord.reserve(s.order_by.size());
        for (const auto& ob : s.order_by) {
          ord.push_back(BoundOrderByItem{CloneAndRemapExpr(ob.expr.get()),
                                         ob.is_desc, ob.nulls_first});
        }
        return std::make_unique<LogicalSort>(std::move(ord), std::move(ch));
      }

      case LogicalPlanKind::LIMIT: {
        const auto& lim = static_cast<const LogicalLimit&>(node);
        if (lim.children.size() != 1 || lim.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*lim.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }
        return std::make_unique<LogicalLimit>(
            CloneAndRemapExpr(lim.limit.get()),
            CloneAndRemapExpr(lim.offset.get()), std::move(ch));
      }

      case LogicalPlanKind::DISTINCT: {
        const auto& d = static_cast<const LogicalDistinct&>(node);
        if (d.children.size() != 1 || d.children[0] == nullptr) {
          return nullptr;
        }
        auto ch = Clone(*d.children[0]);
        if (ch == nullptr) {
          return nullptr;
        }
        return std::make_unique<LogicalDistinct>(std::move(ch));
      }

      case LogicalPlanKind::UNION: {
        const auto& u = static_cast<const LogicalUnion&>(node);
        if (u.children.size() != 2 || u.children[0] == nullptr ||
            u.children[1] == nullptr) {
          return nullptr;
        }
        auto lhs = Clone(*u.children[0]);
        auto rhs = Clone(*u.children[1]);
        if (lhs == nullptr || rhs == nullptr) {
          return nullptr;
        }
        const uint64_t new_tbl = AllocateTableIndex();
        auto out = std::make_unique<LogicalUnion>(u.schema, std::move(lhs),
                                                  std::move(rhs), new_tbl);
        RecordBindingPairs(u.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::SET_OP: {
        const auto& s = static_cast<const LogicalSetOp&>(node);
        if (s.children.size() != 2 || s.children[0] == nullptr ||
            s.children[1] == nullptr) {
          return nullptr;
        }
        auto lhs = Clone(*s.children[0]);
        auto rhs = Clone(*s.children[1]);
        if (lhs == nullptr || rhs == nullptr) {
          return nullptr;
        }
        const uint64_t new_tbl = AllocateTableIndex();
        auto out = std::make_unique<LogicalSetOp>(
            s.op, s.schema, std::move(lhs), std::move(rhs), new_tbl);
        RecordBindingPairs(s.bindings, out->bindings, out->schema);
        return out;
      }

      case LogicalPlanKind::DEPENDENT_JOIN:
      case LogicalPlanKind::RECURSIVE_UNION:
      case LogicalPlanKind::WORK_TABLE_SCAN:
      case LogicalPlanKind::LOCK_ROWS:
      case LogicalPlanKind::INSERT:
      case LogicalPlanKind::UPDATE:
      case LogicalPlanKind::DELETE:
        return nullptr;
    }

    return nullptr;
  }

 private:
  void RecordSingleBinding(ColumnBinding old_b, ColumnBinding new_b,
                           const LogicalType& type, const std::string& name) {
    if (!old_b.IsValid()) {
      return;
    }
    auto ref = std::make_unique<BoundColumnRefExpr>(new_b, type, name);
    expr_remap_[old_b] = ref.get();
    owned_refs_.push_back(std::move(ref));
  }

  void RecordBindingPairs(const std::vector<ColumnBinding>& old_bindings,
                          const std::vector<ColumnBinding>& new_bindings,
                          const std::vector<ColumnSchema>& schema) {
    const size_t n = std::min(old_bindings.size(), new_bindings.size());
    for (size_t i = 0; i < n; ++i) {
      const LogicalType t =
          (i < schema.size()) ? schema[i].type : LogicalType{TypeId::INVALID};
      const std::string name = (i < schema.size()) ? schema[i].name : "";
      RecordSingleBinding(old_bindings[i], new_bindings[i], t, name);
    }
  }

  void RegisterBaseTableRemap(uint64_t old_tbl, uint64_t new_tbl,
                              const TableCatalogEntry* table) {
    if (table == nullptr) {
      return;
    }
    for (uint32_t c = 0; c < static_cast<uint32_t>(table->columns.size());
         ++c) {
      RecordSingleBinding(ColumnBinding{old_tbl, c}, ColumnBinding{new_tbl, c},
                          table->columns[c].type, table->columns[c].name);
    }
  }

  [[nodiscard]] std::vector<ColumnBinding> RemapExplicitBindings(
      const std::vector<ColumnBinding>& old_bindings, uint64_t new_tbl) const {
    std::vector<ColumnBinding> out;
    out.reserve(old_bindings.size());
    for (const ColumnBinding& b : old_bindings) {
      out.push_back(ColumnBinding{new_tbl, b.column_index});
    }
    return out;
  }

  [[nodiscard]] std::unique_ptr<BoundExpr> RemapOwnedExpr(
      std::unique_ptr<BoundExpr> e) const {
    if (e == nullptr || expr_remap_.empty()) {
      return e;
    }
    return optimizer_detail::SubstituteColumnBindings(std::move(e),
                                                      expr_remap_);
  }

  [[nodiscard]] std::unique_ptr<BoundExpr> CloneAndRemapExpr(
      const BoundExpr* e) const {
    if (e == nullptr) {
      return nullptr;
    }
    return RemapOwnedExpr(e->Clone());
  }

  [[nodiscard]] std::vector<BoundCheckConstraint> CloneAndRemapChecks(
      const std::vector<BoundCheckConstraint>& checks) const {
    std::vector<BoundCheckConstraint> out;
    out.reserve(checks.size());
    for (const BoundCheckConstraint& chk : checks) {
      out.push_back(BoundCheckConstraint{
          chk.name,
          CloneAndRemapExpr(chk.expr.get()),
      });
    }
    return out;
  }

  uint64_t inline_cte_id_ = 0;
  const LogicalPlanNode* inline_producer_ = nullptr;
  std::vector<std::unique_ptr<BoundColumnRefExpr>> owned_refs_;
  ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> expr_remap_;
  ankerl::unordered_dense::map<uint64_t, uint64_t> cte_id_remap_;
};

// =============================================================================
// Safety & Reference Counting Helpers
// =============================================================================

bool IsDeterministicUniqueSort(const LogicalSort& sort,
                               LogicalPropertyDeriver* deriver) {
  if (sort.order_by.empty() || sort.children.empty() ||
      sort.children[0] == nullptr || deriver == nullptr) {
    return false;
  }
  ankerl::unordered_dense::set<ColumnBinding> sort_key_bindings;
  sort_key_bindings.reserve(sort.order_by.size());
  for (const BoundOrderByItem& item : sort.order_by) {
    if (item.expr != nullptr && item.expr->kind == BoundExprKind::COLUMN_REF) {
      sort_key_bindings.insert(
          static_cast<const BoundColumnRefExpr&>(*item.expr).binding);
    }
  }
  if (sort_key_bindings.empty()) {
    return false;
  }
  const LogicalProperties& child_props = deriver->Derive(*sort.children[0]);
  return child_props.HasUniqueKeySubsetOf(sort_key_bindings,
                                          /*require_strict=*/true);
}

bool CanSafelyInlineProducer(const LogicalPlanNode* root,
                             bool allow_nondeterministic_limit,
                             LogicalPropertyDeriver* deriver) noexcept {
  if (root == nullptr) {
    return false;
  }
  return !AnyLogicalPlanNode(*root, [&](const LogicalPlanNode& node) {
    switch (node.kind) {
      case LogicalPlanKind::LOCK_ROWS:
      case LogicalPlanKind::RECURSIVE_UNION:
      case LogicalPlanKind::WORK_TABLE_SCAN:
      case LogicalPlanKind::DEPENDENT_JOIN:
      case LogicalPlanKind::INSERT:
      case LogicalPlanKind::UPDATE:
      case LogicalPlanKind::DELETE:
        return true;
      case LogicalPlanKind::LIMIT:
        if (!allow_nondeterministic_limit) {
          // Multi-ref inlining of `LIMIT`/`OFFSET` without a provably strict
          // unique `ORDER BY` lets distinct consumer sites inherit different
          // physical orders/access paths and return inconsistent rows.
          if (node.children.empty() || node.children[0] == nullptr ||
              node.children[0]->kind != LogicalPlanKind::SORT ||
              !IsDeterministicUniqueSort(
                  static_cast<const LogicalSort&>(*node.children[0]),
                  deriver)) {
            return true;
          }
        }
        break;
      default:
        break;
    }

    bool unsafe = false;
    ForEachLogicalNodeExpr(node, [&](const BoundExpr& expr) {
      if (unsafe) {
        return;
      }

      const uint32_t props = optimizer_detail::ComputeExprProperties(&expr);
      if (optimizer_detail::HasAnyExprProp(
              props, optimizer_detail::kExprPropVolatile |
                         optimizer_detail::kExprPropSubquery |
                         optimizer_detail::kExprPropOuterRef)) {
        unsafe = true;
      }
    });
    return unsafe;
  });
}

struct ConsumerCteScanInfo {
  size_t direct_refs = 0;
  bool referenced_in_subquery = false;
};

void InspectConsumerCteRefs(const LogicalPlanNode* root, uint64_t target_cte_id,
                            bool inside_subquery, ConsumerCteScanInfo* out) {
  if (root == nullptr) {
    return;
  }
  VisitLogicalPlan(*root, [&](const LogicalPlanNode& node) {
    if (node.kind == LogicalPlanKind::CTE_SCAN) {
      const auto& cs = static_cast<const LogicalCteScan&>(node);
      if (cs.cte_id == target_cte_id) {
        if (inside_subquery) {
          out->referenced_in_subquery = true;
        } else {
          ++out->direct_refs;
        }
      }
    }

    ForEachLogicalNodeExpr(node, [&](const BoundExpr& expr) {
      VisitBoundExpr(expr, [&](const BoundExpr& n) {
        if (n.kind == BoundExprKind::SUBQUERY) {
          const auto& sq = static_cast<const BoundSubqueryExpr&>(n);
          if (sq.subquery != nullptr) {
            // Conservative: any un-decorrelated subquery in the consumer blocks
            // inlining of outer CTEs referenced inside it (its BoundSelect may
            // contain a BoundCteScan for `target_cte_id`).
            out->referenced_in_subquery = true;
          }
        }
        return true;
      });
    });
  });
}

// Replaces every `LogicalCteScan(target_cte_id)` in `consumer` in-place (on an
// already-owned cloned or live tree) with `LogicalSubquery` wrapping a fresh
// clone of `producer`, preserving `scan.table_index` and `scan.bindings` so
// parent references stay untouched.
bool InlineCteScansInPlace(std::unique_ptr<LogicalPlanNode>* slot,
                           uint64_t target_cte_id,
                           const LogicalPlanNode& producer) {
  if (slot == nullptr || *slot == nullptr) {
    return true;
  }
  LogicalPlanNode* node = slot->get();
  if (node->kind == LogicalPlanKind::CTE_SCAN) {
    const auto& cs = static_cast<const LogicalCteScan&>(*node);
    if (cs.cte_id == target_cte_id) {
      auto cloned_prod = CloneLogicalPlanWithFreshBindings(producer);
      if (cloned_prod == nullptr ||
          cloned_prod->bindings.size() != cs.bindings.size()) {
        return false;
      }
      *slot = std::make_unique<LogicalSubquery>(
          cs.alias.empty() ? cs.cte_name : cs.alias, cs.schema,
          std::move(cloned_prod), cs.table_index, cs.bindings);
      return true;
    }
    return true;
  }

  for (auto& ch : node->children) {
    if (!InlineCteScansInPlace(&ch, target_cte_id, producer)) {
      return false;
    }
  }
  return true;
}

// Runs one bounded Stage 2 follow-up normalization pass on a freshly inlined
// subtree so consumer-specific predicates push into cloned base scans.
std::unique_ptr<LogicalPlanNode> NormalizeInlinedSubtree(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  bool dummy_changed = false;
  return optimizer_detail::RunStage2RewriteIteration(
      std::move(plan), ctx, &dummy_changed, /*force_fold=*/true);
}

std::unique_ptr<LogicalPlanNode> OptimizeCteRecursive(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx,
    CteLogicalPropertiesMap* local_ctes) {
  if (node == nullptr) {
    return nullptr;
  }

  if (node->kind == LogicalPlanKind::RECURSIVE_UNION) {
    auto& ru = static_cast<LogicalRecursiveUnion&>(*node);
    if (ru.children.size() == 2) {
      ru.children[0] =
          OptimizeCteRecursive(std::move(ru.children[0]), ctx, local_ctes);
      if (ru.children[0] != nullptr) {
        LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts,
                                       local_ctes, SelectivityConfigFrom(ctx));
        CteProducerProperties prod{deriver.Derive(*ru.children[0]),
                                   ru.children[0]->bindings};
        ScopedCteEntry guard(&local_ctes->work_table_producers, ru.cte_id,
                             std::move(prod));
        ru.children[1] =
            OptimizeCteRecursive(std::move(ru.children[1]), ctx, local_ctes);
      } else {
        ru.children[1] =
            OptimizeCteRecursive(std::move(ru.children[1]), ctx, local_ctes);
      }
    }
    return node;
  }

  if (node->kind != LogicalPlanKind::CTE_ANCHOR) {
    for (auto& ch : node->children) {
      ch = OptimizeCteRecursive(std::move(ch), ctx, local_ctes);
    }
    return node;
  }

  auto& anchor = static_cast<LogicalCteAnchor&>(*node);
  if (anchor.children.size() != 2 || anchor.children[0] == nullptr ||
      anchor.children[1] == nullptr) {
    return node;
  }

  // 1. Optimize producer first so nested CTEs inside the producer are resolved.
  anchor.children[0] =
      OptimizeCteRecursive(std::move(anchor.children[0]), ctx, local_ctes);
  if (anchor.children[0] == nullptr) {
    return node;
  }

  // 2. Derive producer properties and optimize consumer with producer in scope.
  LogicalPropertyDeriver prod_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                      local_ctes, SelectivityConfigFrom(ctx));
  const LogicalProperties prod_props = prod_deriver.Derive(*anchor.children[0]);
  {
    CteProducerProperties entry{prod_props, anchor.children[0]->bindings};
    ScopedCteEntry guard(&local_ctes->cte_producers, anchor.cte_id,
                         std::move(entry));
    anchor.children[1] =
        OptimizeCteRecursive(std::move(anchor.children[1]), ctx, local_ctes);
  }
  if (anchor.children[1] == nullptr) {
    return node;
  }

  // 3. Honor explicit fences, recursion, and producer/consumer safety gates.
  if (anchor.is_recursive || anchor.explicit_materialized) {
    return node;
  }

  ConsumerCteScanInfo ref_info;
  InspectConsumerCteRefs(anchor.children[1].get(), anchor.cte_id,
                         /*inside_subquery=*/false, &ref_info);
  if (ref_info.referenced_in_subquery) {
    return node;
  }

  if (!CanSafelyInlineProducer(anchor.children[0].get(),
                               /*allow_nondeterministic_limit=*/
                               ref_info.direct_refs <= 1, &prod_deriver)) {
    return node;
  }

  // Dead CTE (0 references): drop anchor cleanly.
  if (ref_info.direct_refs == 0) {
    return std::move(anchor.children[1]);
  }

  if (ref_info.direct_refs > kMaxInlineCteRefs) {
    return node;
  }

  // 4. Symmetric Physical-Optimizer Preview Cost Comparison.
  //    Disable stats side-effects on preview runs so telemetry only reflects
  //    the final committed plan. Because `PhysicalOptimizer::Optimize` is
  //    strictly read-only on the logical tree, neither trial requires cloning
  //    solely to run index/join selection.
  OptimizerContext preview_ctx = ctx;
  preview_ctx.cte_props = local_ctes;
  preview_ctx.logical_props = nullptr;
  preview_ctx.stats = nullptr;

  // 4a. Materialized trial: price `anchor` directly via
  //     `PhysicalOptimizer::Optimize` and add explicit materialization write
  //     cost (`0.5 * producer_rows`).
  auto mat_phys_res = PhysicalOptimizer::Optimize(anchor, preview_ctx);
  if (!mat_phys_res.ok() || mat_phys_res.value() == nullptr) {
    return node;
  }
  const double cost_mat =
      mat_phys_res.value()->estimated_cost +
      prod_props.estimated_rows * kCteMaterializeWriteCostPerRow;

  // 4b. Inlined trial: clone consumer replacing every `LogicalCteScan(cte_id)`
  //     with `LogicalSubquery(Clone(producer))`, run Stage 2 normalization,
  //     then price symmetrically via `PhysicalOptimizer::Optimize`.
  LogicalPlanCloner inline_cloner(anchor.cte_id, anchor.children[0].get());
  auto inlined_trial = inline_cloner.Clone(*anchor.children[1]);
  if (inlined_trial == nullptr) {
    return node;
  }
  inlined_trial =
      NormalizeInlinedSubtree(std::move(inlined_trial), preview_ctx);
  if (inlined_trial == nullptr) {
    return node;
  }
  auto inline_phys_res =
      PhysicalOptimizer::Optimize(*inlined_trial, preview_ctx);
  if (!inline_phys_res.ok() || inline_phys_res.value() == nullptr) {
    return node;
  }
  const double cost_inline = inline_phys_res.value()->estimated_cost;

  // 5. Commit iff inlining beats materialization by at least 5%.
  if (cost_inline < cost_mat * kCteInlineCostThreshold) {
    // Perform final inlining directly on `anchor.children[1]` so the original
    // consumer root's output `bindings` stay 100% invariant for any parent
    // node above `anchor`!
    std::unique_ptr<LogicalPlanNode> committed = std::move(anchor.children[1]);
    if (!InlineCteScansInPlace(&committed, anchor.cte_id,
                               *anchor.children[0])) {
      // Defensive fallback (should never happen since trial clone succeeded).
      anchor.children[1] = std::move(committed);
      return node;
    }
    OptimizerContext commit_ctx = ctx;
    commit_ctx.cte_props = local_ctes;
    commit_ctx.logical_props = nullptr;
    committed = NormalizeInlinedSubtree(std::move(committed), commit_ctx);
    if (committed == nullptr) {
      return nullptr;
    }
    if (ctx.stats != nullptr) {
      ++ctx.stats->cte_inlined_count;
    }
    return committed;
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> CloneLogicalPlanWithFreshBindings(
    const LogicalPlanNode& root) {
  LogicalPlanCloner cloner;
  return cloner.Clone(root);
}

std::unique_ptr<LogicalPlanNode> OptimizeCteDecisionsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  if (plan == nullptr || !ctx.config.toggles.enable_cost_based_cte) {
    return plan;
  }

  CteLogicalPropertiesMap local_ctes;
  if (ctx.cte_props != nullptr) {
    local_ctes = *ctx.cte_props;
  }
  return OptimizeCteRecursive(std::move(plan), ctx, &local_ctes);
}

}  // namespace rocksql
