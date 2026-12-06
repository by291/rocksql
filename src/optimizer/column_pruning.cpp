// =============================================================================
// optimizer/column_pruning.cpp — Multi-Table Column Pruning & Covering Flags
// =============================================================================
//
// Implements Pass 6 (`PruneColumnsInPlan` + `FinalizeCoveringFlags`):
//   1. `PruneColumnsInPlan`: walks the logical plan top-down tracking the set
//      of `needed_bindings` (`std::unordered_set<ColumnBinding>`) at each
//      operator boundary, compacting scan outputs (`LogicalGet`,
//      `LogicalVirtualScan`, `LogicalIndexScan`) and derived
//      `LogicalSubquery(LogicalProjection)` boundaries directly by binding
//      membership. Because every logical expression references columns by
//      stable `ColumnBinding`, pruning requires ZERO upward `old_to_new`
//      permutations and ZERO parent expression or `LockRows` remapping.
//      Invariants:
//        - `UPDATE` / `DELETE` set `preserve_all = true` down the target side
//          so physical DML operators receive full table schemas (including
//          hidden `_rowid`), while `SEMI` / `ANTI` right children still prune
//          to join condition columns only.
//        - `DISTINCT` and `UNION` preserve all child columns to keep set
//          deduplication and arm-alignment schemas intact.
//        - `LOCK_ROWS` retains every target table's `pk_col_bindings` alongside
//          upstream needed bindings so `PhysicalLockRows` always receives the
//          required row-lock keys even when PK / `_rowid` is absent from
//          `SELECT`.
//   2. `FinalizeCoveringFlags`: recomputes `IndexScanSpec::is_covering` via
//      `optimizer_detail::ComputeIsCovering` AFTER pruning has dropped unused
//      base columns, turning previously non-covering index scans covering when
//      only indexed/PK columns survive.
// =============================================================================

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/catalog.hpp"

namespace rocksql {
namespace {

using CteNeededColsMap =
    std::unordered_map<uint64_t, std::unordered_set<size_t>>;

bool ExprHasSubquery(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& n) {
           return n.kind == BoundExprKind::SUBQUERY;
         });
}

// Conservative check: returns `true` iff any node in `subtree` carries a
// surviving `BoundSubqueryExpr` (which may internally contain a
// `BoundCteScanRef` expecting the unpruned producer schema).
bool SubtreeHasSubqueryExpr(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }
  switch (node->kind) {
    case LogicalPlanKind::FILTER:
      if (ExprHasSubquery(static_cast<const LogicalFilter&>(*node).predicate.get())) {
        return true;
      }
      break;
    case LogicalPlanKind::PROJECTION:
      for (const auto& e : static_cast<const LogicalProjection&>(*node).expressions) {
        if (ExprHasSubquery(e.get())) {
          return true;
        }
      }
      break;
    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(*node);
      if (ExprHasSubquery(j.condition.get()) ||
          ExprHasSubquery(j.mark_test_expr.get())) {
        return true;
      }
      break;
    }
    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(*node);
      if (ExprHasSubquery(dj.condition.get()) ||
          ExprHasSubquery(dj.mark_test_expr.get())) {
        return true;
      }
      break;
    }
    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(*node);
      for (const auto& gb : agg.group_by) {
        if (ExprHasSubquery(gb.get())) {
          return true;
        }
      }
      for (const auto& a : agg.aggregates) {
        if (ExprHasSubquery(a.get())) {
          return true;
        }
      }
      break;
    }
    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(*node);
      for (const auto& w : win.windows) {
        if (ExprHasSubquery(w.get())) {
          return true;
        }
      }
      break;
    }
    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(*node);
      for (const auto& p : ptn.partition_by) {
        if (ExprHasSubquery(p.get())) {
          return true;
        }
      }
      for (const auto& ob : ptn.order_by) {
        if (ExprHasSubquery(ob.expr.get())) {
          return true;
        }
      }
      break;
    }
    case LogicalPlanKind::SORT:
      for (const auto& ob : static_cast<const LogicalSort&>(*node).order_by) {
        if (ExprHasSubquery(ob.expr.get())) {
          return true;
        }
      }
      break;
    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(*node);
      if (ExprHasSubquery(lim.limit.get()) ||
          ExprHasSubquery(lim.offset.get())) {
        return true;
      }
      break;
    }
    case LogicalPlanKind::TABLE_FUNC:
      for (const auto& arg : static_cast<const LogicalTableFunc&>(*node).args) {
        if (ExprHasSubquery(arg.get())) {
          return true;
        }
      }
      break;
    case LogicalPlanKind::VALUES:
      for (const auto& row : static_cast<const LogicalValues&>(*node).rows) {
        for (const auto& cell : row) {
          if (ExprHasSubquery(cell.get())) {
            return true;
          }
        }
      }
      break;
    case LogicalPlanKind::INDEX_SCAN: {
      const auto& idx = static_cast<const LogicalIndexScan&>(*node);
      for (const IndexScanRange& r : idx.spec.ranges) {
        for (const auto& e : r.eq_prefix_exprs) {
          if (ExprHasSubquery(e.get())) {
            return true;
          }
        }
        if ((r.range_low.has_value() && ExprHasSubquery(r.range_low->expr.get())) ||
            (r.range_high.has_value() && ExprHasSubquery(r.range_high->expr.get()))) {
          return true;
        }
      }
      break;
    }
    case LogicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& ms = static_cast<const LogicalMultiIndexScan&>(*node);
      for (const IndexScanSpec& br : ms.branches) {
        for (const IndexScanRange& r : br.ranges) {
          for (const auto& e : r.eq_prefix_exprs) {
            if (ExprHasSubquery(e.get())) {
              return true;
            }
          }
          if ((r.range_low.has_value() &&
               ExprHasSubquery(r.range_low->expr.get())) ||
              (r.range_high.has_value() &&
               ExprHasSubquery(r.range_high->expr.get()))) {
            return true;
          }
        }
      }
      if (ExprHasSubquery(ms.fallback_predicate.get())) {
        return true;
      }
      break;
    }
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj = static_cast<const LogicalIndexNestedLoopJoin&>(*node);
      if (ExprHasSubquery(inlj.inner_residual_filter.get()) ||
          ExprHasSubquery(inlj.residual_condition.get())) {
        return true;
      }
      break;
    }
    case LogicalPlanKind::LOCK_ROWS:
      if (ExprHasSubquery(
              static_cast<const LogicalLockRows&>(*node).epq_filter_predicate.get())) {
        return true;
      }
      break;
    case LogicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const LogicalUpdate&>(*node);
      if (ExprHasSubquery(upd.where_predicate.get())) {
        return true;
      }
      for (const auto& a : upd.assignments) {
        if (ExprHasSubquery(a.value.get())) {
          return true;
        }
      }
      break;
    }
    case LogicalPlanKind::DELETE:
      if (ExprHasSubquery(
              static_cast<const LogicalDelete&>(*node).where_predicate.get())) {
        return true;
      }
      break;
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
    case LogicalPlanKind::SUBQUERY:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::CTE_ANCHOR:
    case LogicalPlanKind::RECURSIVE_UNION:
    case LogicalPlanKind::INSERT:
      break;
  }

  for (const auto& ch : node->children) {
    if (SubtreeHasSubqueryExpr(ch.get())) {
      return true;
    }
  }
  return false;
}

// Shrinks every `LogicalCteScan(cte_id)` in `node` to `kept_indices` and
// refreshes pass-through ancestor `(schema, bindings)` bottom-up.
void ShrinkCteScansInConsumer(LogicalPlanNode* node, uint64_t cte_id,
                              const std::vector<size_t>& kept_indices) {
  if (node == nullptr) {
    return;
  }

  if (node->kind == LogicalPlanKind::CTE_SCAN) {
    auto& scan = static_cast<LogicalCteScan&>(*node);
    if (scan.cte_id == cte_id) {
      std::vector<ColumnSchema> new_schema;
      std::vector<ColumnBinding> new_bindings;
      new_schema.reserve(kept_indices.size());
      new_bindings.reserve(kept_indices.size());
      for (size_t idx : kept_indices) {
        if (idx < scan.schema.size() && idx < scan.bindings.size()) {
          new_schema.push_back(std::move(scan.schema[idx]));
          new_bindings.push_back(scan.bindings[idx]);
        }
      }
      scan.schema = std::move(new_schema);
      scan.bindings = std::move(new_bindings);
    }
    return;
  }

  for (auto& ch : node->children) {
    ShrinkCteScansInConsumer(ch.get(), cte_id, kept_indices);
  }

  switch (node->kind) {
    case LogicalPlanKind::FILTER:
    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT:
    case LogicalPlanKind::DISTINCT:
    case LogicalPlanKind::LOCK_ROWS:
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return;
    case LogicalPlanKind::CTE_ANCHOR:
      if (node->children.size() >= 2 && node->children[1] != nullptr) {
        node->schema = node->children[1]->schema;
        node->bindings = node->children[1]->bindings;
      }
      return;
    case LogicalPlanKind::JOIN: {
      auto& j = static_cast<LogicalJoin&>(*node);
      if (j.children.size() >= 2 && j.children[0] != nullptr &&
          j.children[1] != nullptr) {
        j.schema = LogicalJoin::JoinOutputSchema(
            j.join_type, j.children[0]->schema, j.children[1]->schema,
            j.mark_col_name);
        j.bindings = LogicalJoin::JoinOutputBindings(
            j.join_type, j.children[0]->bindings, j.children[1]->bindings,
            j.mark_binding);
      }
      return;
    }
    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      if (dj.children.size() >= 2 && dj.children[0] != nullptr &&
          dj.children[1] != nullptr) {
        dj.schema = LogicalJoin::JoinOutputSchema(
            dj.join_type, dj.children[0]->schema, dj.children[1]->schema,
            dj.mark_col_name);
        dj.bindings = LogicalJoin::JoinOutputBindings(
            dj.join_type, dj.children[0]->bindings, dj.children[1]->bindings,
            dj.mark_binding);
      }
      return;
    }
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      auto& inlj = static_cast<LogicalIndexNestedLoopJoin&>(*node);
      if (inlj.children.size() >= 2 && inlj.children[0] != nullptr &&
          inlj.children[1] != nullptr) {
        inlj.schema = LogicalIndexNestedLoopJoin::InljOutputSchema(
            inlj.join_type, inlj.output_outer_first, inlj.children[0]->schema,
            inlj.children[1]->schema);
        inlj.bindings = LogicalIndexNestedLoopJoin::InljOutputBindings(
            inlj.join_type, inlj.output_outer_first, inlj.children[0]->bindings,
            inlj.children[1]->bindings);
      }
      return;
    }
    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);
      if (!win.children.empty() && win.children[0] != nullptr) {
        const size_t num_wins = win.windows.size();
        std::vector<ColumnSchema> win_schemas(
            win.schema.end() - static_cast<std::ptrdiff_t>(num_wins),
            win.schema.end());
        std::vector<ColumnBinding> win_bindings(
            win.bindings.end() - static_cast<std::ptrdiff_t>(num_wins),
            win.bindings.end());
        win.schema = win.children[0]->schema;
        win.bindings = win.children[0]->bindings;
        win.schema.insert(win.schema.end(), win_schemas.begin(),
                          win_schemas.end());
        win.bindings.insert(win.bindings.end(), win_bindings.begin(),
                            win_bindings.end());
      }
      return;
    }
    case LogicalPlanKind::PARTITIONED_TOP_N: {
      auto& ptn = static_cast<LogicalPartitionedTopN&>(*node);
      if (!ptn.children.empty() && ptn.children[0] != nullptr &&
          !ptn.schema.empty() && !ptn.bindings.empty()) {
        ColumnSchema rank_sch = ptn.schema.back();
        ColumnBinding rank_b = ptn.bindings.back();
        ptn.schema = ptn.children[0]->schema;
        ptn.bindings = ptn.children[0]->bindings;
        ptn.schema.push_back(std::move(rank_sch));
        ptn.bindings.push_back(rank_b);
      }
      return;
    }
    default:
      return;
  }
}

struct ColumnPruner {
  const Catalog* catalog = nullptr;
  CteNeededColsMap cte_needed;

  void PruneSubtree(LogicalPlanNode* node,
                    const std::unordered_set<ColumnBinding>& needed_bindings,
                    bool preserve_all) {
  if (node == nullptr) {
    return;
  }

  switch (node->kind) {
    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::MULTI_INDEX_SCAN: {
      if (preserve_all) {
        return;
      }

      std::vector<uint32_t>* projected_cols = nullptr;
      if (node->kind == LogicalPlanKind::GET) {
        projected_cols = &static_cast<LogicalGet&>(*node).projected_col_indices;
      } else if (node->kind == LogicalPlanKind::VIRTUAL_SCAN) {
        projected_cols =
            &static_cast<LogicalVirtualScan&>(*node).projected_col_indices;
      } else if (node->kind == LogicalPlanKind::INDEX_SCAN) {
        projected_cols =
            &static_cast<LogicalIndexScan&>(*node).projected_col_indices;
      } else {
        // Note: `fallback_predicate` is resolved against full base-table
        // column slots during lowering, so we intentionally do NOT add its
        // referenced columns to `projected_col_indices` (preserving zero-col
        // `COUNT(*)`).
        projected_cols =
            &static_cast<LogicalMultiIndexScan&>(*node).projected_col_indices;
      }

      const size_t prev_width = projected_cols->size();
      std::vector<uint32_t> new_projected_cols;
      std::vector<ColumnSchema> new_scan_schema;
      std::vector<ColumnBinding> new_bindings;
      new_projected_cols.reserve(needed_bindings.size());
      new_scan_schema.reserve(needed_bindings.size());
      new_bindings.reserve(needed_bindings.size());

      for (size_t i = 0;
           i < prev_width && i < node->schema.size() && i < node->bindings.size();
           ++i) {
        if (needed_bindings.contains(node->bindings[i])) {
          new_projected_cols.push_back((*projected_cols)[i]);
          new_scan_schema.push_back(std::move(node->schema[i]));
          new_bindings.push_back(node->bindings[i]);
        }
      }

      *projected_cols = std::move(new_projected_cols);
      node->schema = std::move(new_scan_schema);
      node->bindings = std::move(new_bindings);
      return;
    }

    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::WORK_TABLE_SCAN:
      return;

    case LogicalPlanKind::CTE_SCAN: {
      const auto& scan = static_cast<const LogicalCteScan&>(*node);
      const auto it = cte_needed.find(scan.cte_id);
      if (it != cte_needed.end()) {
        for (size_t i = 0; i < scan.bindings.size(); ++i) {
          if (preserve_all || needed_bindings.contains(scan.bindings[i])) {
            it->second.insert(i);
          }
        }
      }
      return;
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      auto& anc = static_cast<LogicalCteAnchor&>(*node);
      if (anc.children.size() < 2) {
        return;
      }

      const bool can_prune_producer =
          !anc.is_recursive && anc.children[0] != nullptr &&
          anc.children[1] != nullptr && !anc.children[0]->bindings.empty() &&
          !SubtreeHasSubqueryExpr(anc.children[1].get());

      if (can_prune_producer) {
        cte_needed[anc.cte_id];
        PruneSubtree(anc.children[1].get(), needed_bindings, preserve_all);

        std::unordered_set<size_t> used_pos = std::move(cte_needed[anc.cte_id]);
        cte_needed.erase(anc.cte_id);

        const std::vector<ColumnBinding> orig_prod_bindings =
            anc.children[0]->bindings;
        std::unordered_set<ColumnBinding> prod_needed;
        for (size_t pos : used_pos) {
          if (pos < orig_prod_bindings.size()) {
            prod_needed.insert(orig_prod_bindings[pos]);
          }
        }
        if (prod_needed.empty() && !orig_prod_bindings.empty()) {
          prod_needed.insert(orig_prod_bindings[0]);
        }

        PruneSubtree(anc.children[0].get(), prod_needed,
                     /*preserve_all=*/false);

        // Compute surviving original producer column indices and shrink every
        // matching `LogicalCteScan(cte_id)` in `consumer` in lockstep.
        const std::unordered_set<ColumnBinding> surviving_set(
            anc.children[0]->bindings.begin(), anc.children[0]->bindings.end());
        std::vector<size_t> kept_indices;
        kept_indices.reserve(anc.children[0]->bindings.size());
        for (size_t i = 0; i < orig_prod_bindings.size(); ++i) {
          if (surviving_set.contains(orig_prod_bindings[i])) {
            kept_indices.push_back(i);
          }
        }

        // Verify order-preserving 1:1 match before shrinking consumer scans.
        bool order_matches =
            (kept_indices.size() == anc.children[0]->bindings.size());
        for (size_t k = 0; order_matches && k < kept_indices.size(); ++k) {
          if (orig_prod_bindings[kept_indices[k]] !=
              anc.children[0]->bindings[k]) {
            order_matches = false;
          }
        }

        if (order_matches && kept_indices.size() < orig_prod_bindings.size()) {
          ShrinkCteScansInConsumer(anc.children[1].get(), anc.cte_id,
                                   kept_indices);
        }

        anc.schema = anc.children[1]->schema;
        anc.bindings = anc.children[1]->bindings;
        return;
      }

      if (anc.children[0] != nullptr) {
        std::unordered_set<ColumnBinding> prod_all(
            anc.children[0]->bindings.begin(), anc.children[0]->bindings.end());
        PruneSubtree(anc.children[0].get(), prod_all, /*preserve_all=*/false);
      }
      if (anc.children[1] != nullptr) {
        PruneSubtree(anc.children[1].get(), needed_bindings, preserve_all);
        anc.schema = anc.children[1]->schema;
        anc.bindings = anc.children[1]->bindings;
      }
      return;
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP:
    case LogicalPlanKind::RECURSIVE_UNION: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          std::unordered_set<ColumnBinding> all_bindings(ch->bindings.begin(),
                                                         ch->bindings.end());
          PruneSubtree(ch.get(), all_bindings, /*preserve_all=*/false);
        }
      }
      return;
    }

    case LogicalPlanKind::FILTER: {
      auto& filter = static_cast<LogicalFilter&>(*node);
      if (filter.children.empty() || filter.children[0] == nullptr) {
        return;
      }

      if (preserve_all) {
        PruneSubtree(filter.children[0].get(), {}, /*preserve_all=*/true);
        filter.schema = filter.children[0]->schema;
        filter.bindings = filter.children[0]->bindings;
        return;
      }

      std::unordered_set<ColumnBinding> child_needed = needed_bindings;
      CollectReferencedBindings(filter.predicate.get(), &child_needed);
      PruneSubtree(filter.children[0].get(), child_needed,
                   /*preserve_all=*/false);
      filter.schema = filter.children[0]->schema;
      filter.bindings = filter.children[0]->bindings;
      return;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return;
      }

      const std::unordered_set<ColumnBinding> left_avail(
          join.children[0]->bindings.begin(), join.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> right_avail(
          join.children[1]->bindings.begin(), join.children[1]->bindings.end());
      const bool is_semi_anti_mark =
          (join.join_type == JoinType::SEMI ||
           join.join_type == JoinType::ANTI ||
           join.join_type == JoinType::MARK);

      std::unordered_set<ColumnBinding> left_needed;
      std::unordered_set<ColumnBinding> right_needed;

      auto add_bindings = [&](const std::unordered_set<ColumnBinding>& refs) {
        for (const ColumnBinding& b : refs) {
          if (left_avail.contains(b)) {
            left_needed.insert(b);
          } else if (right_avail.contains(b)) {
            right_needed.insert(b);
          }
        }
      };

      if (preserve_all) {
        left_needed = left_avail;
        if (!is_semi_anti_mark) {
          right_needed = right_avail;
        }
      } else {
        add_bindings(needed_bindings);
      }

      std::unordered_set<ColumnBinding> cond_bindings;
      CollectReferencedBindings(join.condition.get(), &cond_bindings);
      CollectReferencedBindings(join.mark_test_expr.get(), &cond_bindings);
      add_bindings(cond_bindings);

      PruneSubtree(join.children[0].get(), left_needed, preserve_all);
      // Right child of SEMI/ANTI/MARK only supplies columns referenced by
      // `join.condition` / `join.mark_test_expr`, even under `preserve_all`.
      PruneSubtree(join.children[1].get(), right_needed,
                   is_semi_anti_mark ? false : preserve_all);

      join.schema = LogicalJoin::JoinOutputSchema(
          join.join_type, join.children[0]->schema, join.children[1]->schema,
          join.mark_col_name);
      join.bindings = LogicalJoin::JoinOutputBindings(
          join.join_type, join.children[0]->bindings,
          join.children[1]->bindings, join.mark_binding);
      return;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      if (dj.children.size() < 2 || dj.children[0] == nullptr ||
          dj.children[1] == nullptr) {
        return;
      }

      const std::unordered_set<ColumnBinding> left_avail(
          dj.children[0]->bindings.begin(), dj.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> right_avail(
          dj.children[1]->bindings.begin(), dj.children[1]->bindings.end());
      const bool is_semi_anti_mark =
          (dj.join_type == JoinType::SEMI || dj.join_type == JoinType::ANTI ||
           dj.join_type == JoinType::MARK);

      std::unordered_set<ColumnBinding> left_needed;
      std::unordered_set<ColumnBinding> right_needed;

      auto add_bindings = [&](const std::unordered_set<ColumnBinding>& refs) {
        for (const ColumnBinding& b : refs) {
          if (left_avail.contains(b)) {
            left_needed.insert(b);
          } else if (right_avail.contains(b)) {
            right_needed.insert(b);
          }
        }
      };

      if (preserve_all) {
        left_needed = left_avail;
        if (!is_semi_anti_mark) {
          right_needed = right_avail;
        }
      } else {
        add_bindings(needed_bindings);
      }

      for (const ColumnBinding& cb : dj.correlated_bindings) {
        if (left_avail.contains(cb)) {
          left_needed.insert(cb);
        }
      }
      std::unordered_set<ColumnBinding> cond_bindings;
      CollectReferencedBindings(dj.condition.get(), &cond_bindings);
      CollectReferencedBindings(dj.mark_test_expr.get(), &cond_bindings);
      add_bindings(cond_bindings);

      PruneSubtree(dj.children[0].get(), left_needed, preserve_all);
      PruneSubtree(dj.children[1].get(), right_needed,
                   is_semi_anti_mark ? false : preserve_all);

      dj.schema = LogicalJoin::JoinOutputSchema(
          dj.join_type, dj.children[0]->schema, dj.children[1]->schema,
          dj.mark_col_name);
      dj.bindings = LogicalJoin::JoinOutputBindings(
          dj.join_type, dj.children[0]->bindings, dj.children[1]->bindings,
          dj.mark_binding);
      return;
    }

    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      auto& inlj = static_cast<LogicalIndexNestedLoopJoin&>(*node);
      if (inlj.children.size() < 2 || inlj.children[0] == nullptr ||
          inlj.children[1] == nullptr) {
        return;
      }

      const std::unordered_set<ColumnBinding> outer_avail(
          inlj.children[0]->bindings.begin(), inlj.children[0]->bindings.end());
      const std::unordered_set<ColumnBinding> inner_avail(
          inlj.children[1]->bindings.begin(), inlj.children[1]->bindings.end());
      const bool is_semi_anti = (inlj.join_type == JoinType::SEMI ||
                                 inlj.join_type == JoinType::ANTI);

      std::unordered_set<ColumnBinding> outer_needed;
      std::unordered_set<ColumnBinding> inner_needed;

      auto add_bindings = [&](const std::unordered_set<ColumnBinding>& refs) {
        for (const ColumnBinding& b : refs) {
          if (outer_avail.contains(b)) {
            outer_needed.insert(b);
          } else if (inner_avail.contains(b)) {
            inner_needed.insert(b);
          }
        }
      };

      if (preserve_all) {
        outer_needed = outer_avail;
        if (!is_semi_anti) {
          inner_needed = inner_avail;
        }
      } else {
        add_bindings(needed_bindings);
      }

      // Retain every outer binding referenced by the inner index lookup spec,
      // plus every binding referenced by `inner_residual_filter` or
      // `residual_condition`.
      std::unordered_set<ColumnBinding> expr_bindings;
      if (inlj.children[1]->kind == LogicalPlanKind::INDEX_SCAN) {
        const auto& inner_scan =
            static_cast<const LogicalIndexScan&>(*inlj.children[1]);
        for (const IndexScanRange& rng : inner_scan.spec.ranges) {
          for (const auto& e : rng.eq_prefix_exprs) {
            CollectReferencedBindings(e.get(), &expr_bindings);
          }
          if (rng.range_low.has_value()) {
            CollectReferencedBindings(rng.range_low->expr.get(), &expr_bindings);
          }
          if (rng.range_high.has_value()) {
            CollectReferencedBindings(rng.range_high->expr.get(),
                                      &expr_bindings);
          }
        }
      }
      CollectReferencedBindings(inlj.inner_residual_filter.get(),
                                &expr_bindings);
      CollectReferencedBindings(inlj.residual_condition.get(), &expr_bindings);
      add_bindings(expr_bindings);

      PruneSubtree(inlj.children[0].get(), outer_needed, preserve_all);
      // For `SEMI`/`ANTI` without residual inner columns, `inner_needed` is
      // empty so `FinalizeCoveringFlags` upgrades secondary probes to covering!
      PruneSubtree(inlj.children[1].get(), inner_needed,
                   is_semi_anti ? false : preserve_all);

      inlj.schema = LogicalIndexNestedLoopJoin::InljOutputSchema(
          inlj.join_type, inlj.output_outer_first, inlj.children[0]->schema,
          inlj.children[1]->schema);
      inlj.bindings = LogicalIndexNestedLoopJoin::InljOutputBindings(
          inlj.join_type, inlj.output_outer_first, inlj.children[0]->bindings,
          inlj.children[1]->bindings);
      return;
    }

    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      if (proj.children.empty() || proj.children[0] == nullptr) {
        return;
      }

      // Drop unused pure pass-through `BoundColumnRefExpr` columns on
      // intermediate projections (e.g. decorrelation strip-projections) when
      // `!preserve_all`, keeping root `SELECT` and DML schemas untouched.
      if (!preserve_all && proj.expressions.size() == proj.bindings.size() &&
          proj.schema.size() == proj.bindings.size()) {
        bool all_pure_col_refs = !proj.expressions.empty();
        bool has_unneeded = false;
        for (size_t i = 0; i < proj.expressions.size(); ++i) {
          if (proj.expressions[i] == nullptr ||
              proj.expressions[i]->kind != BoundExprKind::COLUMN_REF) {
            all_pure_col_refs = false;
            break;
          }
          if (!needed_bindings.contains(proj.bindings[i])) {
            has_unneeded = true;
          }
        }
        if (all_pure_col_refs && has_unneeded) {
          std::vector<std::unique_ptr<BoundExpr>> new_exprs;
          std::vector<ColumnSchema> new_schema;
          std::vector<ColumnBinding> new_bindings;
          new_exprs.reserve(needed_bindings.size());
          new_schema.reserve(needed_bindings.size());
          new_bindings.reserve(needed_bindings.size());
          for (size_t i = 0; i < proj.expressions.size(); ++i) {
            if (needed_bindings.contains(proj.bindings[i])) {
              new_exprs.push_back(std::move(proj.expressions[i]));
              new_schema.push_back(std::move(proj.schema[i]));
              new_bindings.push_back(proj.bindings[i]);
            }
          }
          proj.expressions = std::move(new_exprs);
          proj.schema = std::move(new_schema);
          proj.bindings = std::move(new_bindings);
        }
      }

      std::unordered_set<ColumnBinding> child_needed;
      for (const auto& expr : proj.expressions) {
        CollectReferencedBindings(expr.get(), &child_needed);
      }
      PruneSubtree(proj.children[0].get(), child_needed,
                   /*preserve_all=*/false);
      return;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (sub.children.empty() || sub.children[0] == nullptr) {
        return;
      }

      const size_t prev_width = sub.bindings.size();
      if (!preserve_all &&
          sub.children[0]->kind == LogicalPlanKind::PROJECTION) {
        auto& proj = static_cast<LogicalProjection&>(*sub.children[0]);
        if (proj.schema.size() == prev_width &&
            proj.bindings.size() == prev_width &&
            proj.expressions.size() == prev_width &&
            sub.schema.size() == prev_width) {
          std::vector<std::unique_ptr<BoundExpr>> new_exprs;
          std::vector<ColumnSchema> new_proj_schema;
          std::vector<ColumnBinding> new_proj_bindings;
          std::vector<ColumnSchema> new_sub_schema;
          std::vector<ColumnBinding> new_sub_bindings;
          new_exprs.reserve(needed_bindings.size());
          new_proj_schema.reserve(needed_bindings.size());
          new_proj_bindings.reserve(needed_bindings.size());
          new_sub_schema.reserve(needed_bindings.size());
          new_sub_bindings.reserve(needed_bindings.size());

          std::unordered_set<ColumnBinding> child_needed;
          for (size_t i = 0; i < prev_width; ++i) {
            if (!needed_bindings.contains(sub.bindings[i])) {
              continue;
            }
            CollectReferencedBindings(proj.expressions[i].get(), &child_needed);
            new_exprs.push_back(std::move(proj.expressions[i]));
            new_proj_schema.push_back(std::move(proj.schema[i]));
            new_proj_bindings.push_back(proj.bindings[i]);
            new_sub_schema.push_back(std::move(sub.schema[i]));
            new_sub_bindings.push_back(sub.bindings[i]);
          }

          proj.expressions = std::move(new_exprs);
          proj.schema = std::move(new_proj_schema);
          proj.bindings = std::move(new_proj_bindings);
          sub.schema = std::move(new_sub_schema);
          sub.bindings = std::move(new_sub_bindings);

          if (!proj.children.empty() && proj.children[0] != nullptr) {
            PruneSubtree(proj.children[0].get(), child_needed,
                         /*preserve_all=*/false);
          }
          return;
        }
      }

      // Blocking/non-projection boundary (`DISTINCT`, `LIMIT`, `AGGREGATE`,
      // `SORT`, `UNION`, etc.): preserve all subquery output columns while
      // still pruning unused underlying table columns inside the subquery.
      std::unordered_set<ColumnBinding> all_child_bindings(
          sub.children[0]->bindings.begin(), sub.children[0]->bindings.end());
      PruneSubtree(sub.children[0].get(), all_child_bindings, preserve_all);
      return;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      if (agg.children.empty() || agg.children[0] == nullptr) {
        return;
      }

      std::unordered_set<ColumnBinding> child_needed;
      for (const auto& gb : agg.group_by) {
        CollectReferencedBindings(gb.get(), &child_needed);
      }
      for (const auto& a : agg.aggregates) {
        CollectReferencedBindings(a.get(), &child_needed);
      }
      PruneSubtree(agg.children[0].get(), child_needed,
                   /*preserve_all=*/false);
      return;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);
      if (win.children.empty() || win.children[0] == nullptr) {
        return;
      }

      std::unordered_set<ColumnBinding> child_needed = needed_bindings;
      for (const auto& p : win.partition_by) {
        CollectReferencedBindings(p.get(), &child_needed);
      }
      for (const auto& ob : win.order_by) {
        CollectReferencedBindings(ob.expr.get(), &child_needed);
      }
      for (const auto& w : win.windows) {
        CollectReferencedBindings(w.get(), &child_needed);
      }

      PruneSubtree(win.children[0].get(), child_needed, preserve_all);

      // Rebuild pass-through prefix from pruned child while preserving
      // trailing window output columns `{win.table_index, 0..m-1}`.
      const size_t win_count = win.windows.size();
      const size_t old_prefix =
          (win.schema.size() >= win_count) ? (win.schema.size() - win_count)
                                           : 0;
      std::vector<ColumnSchema> new_schema = win.children[0]->schema;
      std::vector<ColumnBinding> new_bindings = win.children[0]->bindings;
      for (size_t i = old_prefix; i < win.schema.size(); ++i) {
        new_schema.push_back(std::move(win.schema[i]));
      }
      for (size_t i = old_prefix; i < win.bindings.size(); ++i) {
        new_bindings.push_back(win.bindings[i]);
      }
      win.schema = std::move(new_schema);
      win.bindings = std::move(new_bindings);
      return;
    }

    case LogicalPlanKind::PARTITIONED_TOP_N: {
      auto& ptn = static_cast<LogicalPartitionedTopN&>(*node);
      if (ptn.children.empty() || ptn.children[0] == nullptr) {
        return;
      }

      std::unordered_set<ColumnBinding> child_needed = needed_bindings;
      for (const auto& p : ptn.partition_by) {
        CollectReferencedBindings(p.get(), &child_needed);
      }
      for (const auto& ob : ptn.order_by) {
        CollectReferencedBindings(ob.expr.get(), &child_needed);
      }

      PruneSubtree(ptn.children[0].get(), child_needed, preserve_all);

      // Rebuild pass-through prefix from pruned child while preserving
      // trailing rank column `{ptn.table_index, 0}`.
      ColumnSchema rank_sch = ptn.schema.back();
      ColumnBinding rank_b = ptn.bindings.back();
      ptn.schema = ptn.children[0]->schema;
      ptn.bindings = ptn.children[0]->bindings;
      ptn.schema.push_back(std::move(rank_sch));
      ptn.bindings.push_back(rank_b);
      return;
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      if (sort.children.empty() || sort.children[0] == nullptr) {
        return;
      }

      std::unordered_set<ColumnBinding> child_needed = needed_bindings;
      for (const auto& ob : sort.order_by) {
        CollectReferencedBindings(ob.expr.get(), &child_needed);
      }
      PruneSubtree(sort.children[0].get(), child_needed, preserve_all);
      sort.schema = sort.children[0]->schema;
      sort.bindings = sort.children[0]->bindings;
      return;
    }

    case LogicalPlanKind::LIMIT: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return;
      }

      PruneSubtree(node->children[0].get(), needed_bindings, preserve_all);
      node->schema = node->children[0]->schema;
      node->bindings = node->children[0]->bindings;
      return;
    }

    case LogicalPlanKind::DISTINCT: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return;
      }

      // Distinct deduplicates across ALL columns of its child schema.
      std::unordered_set<ColumnBinding> all_child_bindings(
          node->children[0]->bindings.begin(),
          node->children[0]->bindings.end());
      PruneSubtree(node->children[0].get(), all_child_bindings, preserve_all);
      node->schema = node->children[0]->schema;
      node->bindings = node->children[0]->bindings;
      return;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      auto& lr = static_cast<LogicalLockRows&>(*node);
      if (lr.children.empty() || lr.children[0] == nullptr) {
        return;
      }

      if (preserve_all) {
        PruneSubtree(lr.children[0].get(), {}, /*preserve_all=*/true);
        lr.schema = lr.children[0]->schema;
        lr.bindings = lr.children[0]->bindings;
        return;
      }

      // Retain every target table's PK / `_rowid` bindings alongside upstream
      // needed bindings so `PhysicalLockRows` always receives the row-lock key
      // columns even when they are absent from the `SELECT` target list.
      std::unordered_set<ColumnBinding> child_needed = needed_bindings;
      for (const LogicalRowLockTarget& lt : lr.logical_targets) {
        for (const ColumnBinding& pk_b : lt.pk_col_bindings) {
          child_needed.insert(pk_b);
        }
      }

      PruneSubtree(lr.children[0].get(), child_needed, /*preserve_all=*/false);
      lr.schema = lr.children[0]->schema;
      lr.bindings = lr.children[0]->bindings;
      return;
    }

    case LogicalPlanKind::INSERT: {
      // `INSERT` consumes every output column of its child (`LogicalValues` or
      // the column-alignment `LogicalProjection` for `INSERT ... SELECT`), but
      // unused columns inside deeper source scans can be pruned cleanly.
      if (!node->children.empty() && node->children[0] != nullptr) {
        std::unordered_set<ColumnBinding> child_needed(
            node->children[0]->bindings.begin(),
            node->children[0]->bindings.end());
        PruneSubtree(node->children[0].get(), child_needed,
                     /*preserve_all=*/false);
      }
      return;
    }

    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (node->children.empty() || node->children[0] == nullptr) {
        return;
      }

      const bool has_from =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).has_from_clause
              : static_cast<const LogicalDelete&>(*node).has_from_clause;
      if (!has_from) {
        if (node->kind == LogicalPlanKind::UPDATE) {
          PruneSubtree(node->children[0].get(), {}, /*preserve_all=*/true);
          return;
        }

        // Phase 6.2 H6.5a: single-table `DELETE` only needs primary key
        // columns (including hidden `_rowid`), all secondary/unique index key
        // columns, incoming FK referenced columns, and any columns referenced
        // by an enclosing `RETURNING` projection (`WHERE` columns are added
        // automatically by `LogicalFilter`, and `READ COMMITTED` EPQ decodes
        // the full row fresh from RocksDB in `CheckPostLockRow`).
        const auto& del = static_cast<const LogicalDelete&>(*node);
        if (catalog == nullptr || del.table == nullptr ||
            del.table_index == ColumnBinding::kInvalidTableIndex) {
          PruneSubtree(del.children[0].get(), {}, /*preserve_all=*/true);
          return;
        }

        std::unordered_set<ColumnBinding> child_needed;
        for (uint32_t pk_col : del.table->pk_col_indices) {
          child_needed.insert(ColumnBinding{del.table_index, pk_col});
        }
        for (const IndexCatalogEntry& idx : del.table->indexes) {
          for (const IndexColumnDef& kc : idx.key_columns) {
            child_needed.insert(ColumnBinding{del.table_index, kc.col_idx});
          }
        }
        for (const auto& [child_tbl, fk] :
             catalog->ListReferencingForeignKeys(del.table->table_id)) {
          (void)child_tbl;
          for (uint32_t ref_cid : fk.ref_col_ids) {
            const auto pidx = del.table->FindColumnIndexById(ref_cid);
            if (pidx.has_value()) {
              child_needed.insert(ColumnBinding{del.table_index, *pidx});
            }
          }
        }
        if (del.has_returning) {
          for (const ColumnBinding& b : needed_bindings) {
            child_needed.insert(b);
          }
        }

        PruneSubtree(del.children[0].get(), child_needed,
                     /*preserve_all=*/false);
        return;
      }

      // Multi-table `UPDATE ... FROM` / `DELETE ... USING`: preserve ALL
      // target table columns (including hidden `_rowid`) plus every binding
      // referenced in `SET` assignments or enclosing `RETURNING` projections,
      // while allowing unused `FROM`/`USING` columns to be pruned cleanly.
      const TableCatalogEntry* tbl =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).table.get()
              : static_cast<const LogicalDelete&>(*node).table.get();
      const uint64_t target_tbl_idx =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).table_index
              : static_cast<const LogicalDelete&>(*node).table_index;
      const bool has_returning =
          (node->kind == LogicalPlanKind::UPDATE)
              ? static_cast<const LogicalUpdate&>(*node).has_returning
              : static_cast<const LogicalDelete&>(*node).has_returning;

      std::unordered_set<ColumnBinding> child_needed;
      if (tbl != nullptr) {
        for (uint32_t c = 0; c < static_cast<uint32_t>(tbl->columns.size());
             ++c) {
          child_needed.insert(ColumnBinding{target_tbl_idx, c});
        }
      }

      if (node->kind == LogicalPlanKind::UPDATE) {
        const auto& upd = static_cast<const LogicalUpdate&>(*node);
        for (const BoundUpdateAssignment& assign : upd.assignments) {
          CollectReferencedBindings(assign.value.get(), &child_needed);
        }
      }

      for (const ColumnBinding& b : needed_bindings) {
        child_needed.insert(b);
      }

      PruneSubtree(node->children[0].get(), child_needed,
                   /*preserve_all=*/false);

      // Tighten `RETURNING`'s `from`-column suffix to retain ONLY bindings
      // present in BOTH `needed_bindings` AND `child->bindings` so join-only
      // or `SET`-only `FROM` columns are never copied into `DmlReturningState`.
      if (has_returning && tbl != nullptr) {
        const size_t total = tbl->columns.size();
        const size_t user_cols =
            (tbl->has_hidden_rowid && total > 0) ? (total - 1) : total;
        std::unordered_set<ColumnBinding> surviving_child(
            node->children[0]->bindings.begin(),
            node->children[0]->bindings.end());

        std::vector<ColumnSchema> new_schema;
        std::vector<ColumnBinding> new_bindings;
        new_schema.reserve(node->schema.size());
        new_bindings.reserve(node->bindings.size());

        for (size_t i = 0; i < node->bindings.size(); ++i) {
          if (i < user_cols ||
              (needed_bindings.contains(node->bindings[i]) &&
               surviving_child.contains(node->bindings[i]))) {
            new_schema.push_back(node->schema[i]);
            new_bindings.push_back(node->bindings[i]);
          }
        }
        node->schema = std::move(new_schema);
        node->bindings = std::move(new_bindings);
      }
      return;
    }
  }
  }
};

}  // namespace

void PruneColumnsInPlan(LogicalPlanNode* root, const Catalog* catalog) {
  if (root == nullptr) {
    return;
  }

  std::unordered_set<ColumnBinding> root_needed(root->bindings.begin(),
                                                root->bindings.end());
  ColumnPruner pruner{catalog, {}};
  pruner.PruneSubtree(root, root_needed, /*preserve_all=*/false);
}

void FinalizeCoveringFlags(LogicalPlanNode* node) {
  if (node == nullptr) {
    return;
  }

  for (auto& child : node->children) {
    FinalizeCoveringFlags(child.get());
  }

  if (node->kind == LogicalPlanKind::INDEX_SCAN) {
    auto& scan = static_cast<LogicalIndexScan&>(*node);
    if (scan.table != nullptr) {
      scan.spec.is_covering = optimizer_detail::ComputeIsCovering(
          *scan.table, scan.spec, scan.projected_col_indices);
    }
  }
}

}  // namespace rocksql
