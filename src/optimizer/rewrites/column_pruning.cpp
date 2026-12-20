// =============================================================================
// optimizer/rewrites/column_pruning.cpp — Multi-Table Column Pruning
// =============================================================================
//
// Implements Stage 4 (`PruneColumnsInPlan`):
//   Walks the pure logical plan top-down tracking the set of `needed_bindings`
//   (`ankerl::unordered_dense::set<ColumnBinding>`) at each operator boundary,
//   compacting scan outputs (`LogicalGet`, `LogicalVirtualScan`) and derived
//   `LogicalSubquery(LogicalProjection)` boundaries directly by binding
//   membership. Because every logical expression references columns by stable
//   `ColumnBinding`, pruning requires ZERO upward `old_to_new` permutations and
//   ZERO parent expression or `LockRows` remapping.
//   Invariants:
//     - `UPDATE` / `DELETE` set `preserve_all = true` down the target side so
//       physical DML operators receive full table schemas (including hidden
//       `_rowid`), while `SEMI` / `ANTI` right children still prune to join
//       condition columns only.
//     - `DISTINCT` and `UNION` preserve all child columns to keep set
//       deduplication and arm-alignment schemas intact.
//     - `LOCK_ROWS` retains every target table's `pk_col_bindings` alongside
//       upstream needed bindings so `PhysicalLockRows` always receives the
//       required row-lock keys even when PK / `_rowid` is absent from `SELECT`.
// =============================================================================

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/analysis/expr_properties.hpp"

namespace rocksql {
namespace {

using CteNeededColsMap =
    ankerl::unordered_dense::map<uint64_t,
                                 ankerl::unordered_dense::set<size_t>>;

using optimizer_detail::ComputeExprProperties;
using optimizer_detail::HasAnyExprProp;
using optimizer_detail::kExprPropAggregate;
using optimizer_detail::kExprPropMayFaultCore;
using optimizer_detail::kExprPropSubquery;
using optimizer_detail::kExprPropVolatile;
using optimizer_detail::kExprPropWindow;
using optimizer_detail::SubtreeHasSubqueryExpr;

// Returns true iff an unused projection expression has no volatility,
// runtime-fault risk, nested subquery, or unlowered aggregate/window state,
// so dropping it cannot alter SQL semantics or mask runtime errors (e.g. 1 / 0).
[[nodiscard]] bool IsSafeToPruneUnusedExpr(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  constexpr uint32_t kUnsafePruneProps = kExprPropVolatile | kExprPropSubquery |
                                         kExprPropWindow | kExprPropAggregate |
                                         kExprPropMayFaultCore;
  return !HasAnyExprProp(ComputeExprProperties(expr), kUnsafePruneProps);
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
    case LogicalPlanKind::GAPFILL: {
      auto& gf = static_cast<LogicalGapfill&>(*node);
      if (!gf.children.empty() && gf.children[0] != nullptr) {
        const size_t num_fills = gf.fill_specs.size();
        std::vector<ColumnSchema> fill_schemas(
            gf.schema.end() - static_cast<std::ptrdiff_t>(num_fills),
            gf.schema.end());
        std::vector<ColumnBinding> fill_bindings(
            gf.bindings.end() - static_cast<std::ptrdiff_t>(num_fills),
            gf.bindings.end());
        gf.schema = gf.children[0]->schema;
        gf.bindings = gf.children[0]->bindings;
        gf.schema.insert(gf.schema.end(), fill_schemas.begin(),
                         fill_schemas.end());
        gf.bindings.insert(gf.bindings.end(), fill_bindings.begin(),
                           fill_bindings.end());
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
  CatalogView catalog;
  CteNeededColsMap cte_needed;

  void PruneSubtree(
      LogicalPlanNode* node,
      const ankerl::unordered_dense::set<ColumnBinding>& needed_bindings,
      bool preserve_all) {
    if (node == nullptr) {
      return;
    }

    switch (node->kind) {
      case LogicalPlanKind::GET:
      case LogicalPlanKind::VIRTUAL_SCAN:
      case LogicalPlanKind::TABLE_FUNC:
      case LogicalPlanKind::JSON_TABLE:
      case LogicalPlanKind::VALUES:
      case LogicalPlanKind::WORK_TABLE_SCAN:
      case LogicalPlanKind::CTE_SCAN:
      case LogicalPlanKind::CTE_ANCHOR:
      case LogicalPlanKind::UNION:
      case LogicalPlanKind::SET_OP:
      case LogicalPlanKind::RECURSIVE_UNION:
        PruneScanOrCteNode(node, needed_bindings, preserve_all);
        return;

      case LogicalPlanKind::FILTER:
      case LogicalPlanKind::PROJECTION:
      case LogicalPlanKind::SUBQUERY:
        PruneProjectionOrFilterNode(node, needed_bindings, preserve_all);
        return;

      case LogicalPlanKind::JOIN:
      case LogicalPlanKind::DEPENDENT_JOIN:
        PruneJoinOrDependentJoinNode(node, needed_bindings, preserve_all);
        return;

      case LogicalPlanKind::AGGREGATE:
      case LogicalPlanKind::GAPFILL:
      case LogicalPlanKind::WINDOW:
      case LogicalPlanKind::PARTITIONED_TOP_N:
      case LogicalPlanKind::SORT:
      case LogicalPlanKind::LIMIT:
      case LogicalPlanKind::DISTINCT:
      case LogicalPlanKind::LOCK_ROWS:
        PruneAggregateOrWindowNode(node, needed_bindings, preserve_all);
        return;

      case LogicalPlanKind::INSERT:
      case LogicalPlanKind::UPDATE:
      case LogicalPlanKind::DELETE:
        PruneDmlNode(node, needed_bindings);
        return;
    }
  }

  // Prunes leaf scans (`GET`, `VIRTUAL_SCAN`), CTE boundaries
  // (`CTE_ANCHOR`/`CTE_SCAN`), and multi-branch set operations.
  void PruneScanOrCteNode(
      LogicalPlanNode* node,
      const ankerl::unordered_dense::set<ColumnBinding>& needed_bindings,
      bool preserve_all) {
    switch (node->kind) {
      case LogicalPlanKind::GET:
      case LogicalPlanKind::VIRTUAL_SCAN: {
        if (preserve_all) {
          return;
        }

        std::vector<uint32_t>* projected_cols = nullptr;
        if (node->kind == LogicalPlanKind::GET) {
          projected_cols =
              &static_cast<LogicalGet&>(*node).projected_col_indices;
        } else {
          projected_cols =
              &static_cast<LogicalVirtualScan&>(*node).projected_col_indices;
        }

        const size_t prev_width = projected_cols->size();
        std::vector<uint32_t> new_projected_cols;
        std::vector<ColumnSchema> new_scan_schema;
        std::vector<ColumnBinding> new_bindings;
        new_projected_cols.reserve(needed_bindings.size());
        new_scan_schema.reserve(needed_bindings.size());
        new_bindings.reserve(needed_bindings.size());

        for (size_t i = 0; i < prev_width && i < node->schema.size() &&
                           i < node->bindings.size();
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

      case LogicalPlanKind::TABLE_FUNC: {
        // Record a 0/1 output column projection mask on `LogicalTableFunc`
        // without altering `schema` or `bindings` so the TVF's fixed output
        // `DataChunk` layout stays intact while `TableFunction::init` can skip
        // materializing unreferenced expensive columns (e.g. `path` arrays).
        auto& tf = static_cast<LogicalTableFunc&>(*node);
        if (!preserve_all && !tf.bindings.empty() &&
            tf.bindings.size() == tf.schema.size()) {
          std::vector<uint8_t> mask(tf.bindings.size(), 0u);
          bool any_pruned = false;
          for (size_t i = 0; i < tf.bindings.size(); ++i) {
            if (needed_bindings.contains(tf.bindings[i])) {
              mask[i] = 1u;
            } else {
              any_pruned = true;
            }
          }
          if (any_pruned) {
            tf.projected_columns = std::move(mask);
          } else {
            tf.projected_columns.clear();
          }
        }
        return;
      }

      case LogicalPlanKind::JSON_TABLE: {
        // Sound fault-preserving projection mask for `LogicalJsonTable`:
        // unreferenced columns are marked `0` ONLY when provably pure and
        // fault-free so `ERROR ON EMPTY` / `ERROR ON ERROR`, faulting/volatile
        // `DEFAULT` expressions, and `NESTED` row-cardinality scans always run.
        auto& jt = static_cast<LogicalJsonTable&>(*node);
        if (preserve_all || jt.bindings.empty() ||
            jt.bindings.size() != jt.schema.size()) {
          jt.projected_columns.clear();
          return;
        }

        std::vector<uint8_t> can_prune(jt.bindings.size(), 0u);
        auto is_safe_default = [](const BoundExpr* e) -> bool {
          if (e == nullptr) {
            return true;
          }
          return !optimizer_detail::ExprHasVolatileOrSubquery(e) &&
                 !optimizer_detail::MayRaiseRuntimeError(e);
        };

        auto mark_prunable = [&](auto& self,
                                 const BoundJsonTablePlanNode* plan) -> void {
          if (plan == nullptr) {
            return;
          }
          for (const BoundJsonTableColumn& col : plan->columns) {
            if (col.output_col_idx >= can_prune.size()) {
              continue;
            }
            bool prunable = false;
            if (col.kind == JsonTableColKind::ORDINALITY) {
              prunable = true;
            } else if (col.kind == JsonTableColKind::EXISTS) {
              prunable = (col.on_error != JsonBehaviorKind::ERROR_VAL);
            } else {
              prunable = (col.on_empty != JsonBehaviorKind::ERROR_VAL) &&
                         (col.on_error != JsonBehaviorKind::ERROR_VAL) &&
                         is_safe_default(col.on_empty_expr.get()) &&
                         is_safe_default(col.on_error_expr.get());
            }
            can_prune[col.output_col_idx] = prunable ? 1u : 0u;
          }
          for (const auto& child : plan->nested_children) {
            self(self, child.get());
          }
        };
        mark_prunable(mark_prunable, jt.root_plan.get());

        std::vector<uint8_t> mask(jt.bindings.size(), 0u);
        bool any_pruned = false;
        for (size_t i = 0; i < jt.bindings.size(); ++i) {
          if (needed_bindings.contains(jt.bindings[i]) || can_prune[i] == 0u) {
            mask[i] = 1u;
          } else {
            any_pruned = true;
          }
        }
        if (any_pruned) {
          jt.projected_columns = std::move(mask);
        } else {
          jt.projected_columns.clear();
        }
        return;
      }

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

          ankerl::unordered_dense::set<size_t> used_pos =
              std::move(cte_needed[anc.cte_id]);
          cte_needed.erase(anc.cte_id);

          const std::vector<ColumnBinding> orig_prod_bindings =
              anc.children[0]->bindings;
          ankerl::unordered_dense::set<ColumnBinding> prod_needed;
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
          const ankerl::unordered_dense::set<ColumnBinding> surviving_set(
              anc.children[0]->bindings.begin(),
              anc.children[0]->bindings.end());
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

          if (order_matches &&
              kept_indices.size() < orig_prod_bindings.size()) {
            ShrinkCteScansInConsumer(anc.children[1].get(), anc.cte_id,
                                     kept_indices);
          }

          anc.schema = anc.children[1]->schema;
          anc.bindings = anc.children[1]->bindings;
          return;
        }

        if (anc.children[0] != nullptr) {
          ankerl::unordered_dense::set<ColumnBinding> prod_all(
              anc.children[0]->bindings.begin(),
              anc.children[0]->bindings.end());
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
            ankerl::unordered_dense::set<ColumnBinding> all_bindings(
                ch->bindings.begin(), ch->bindings.end());
            PruneSubtree(ch.get(), all_bindings, /*preserve_all=*/false);
          }
        }
        return;
      }

      default:
        return;
    }
  }

  // Prunes `FILTER`, `PROJECTION`, and `SUBQUERY` boundaries while keeping all
  // predicate-referenced and derived-table-exposed bindings alive.
  void PruneProjectionOrFilterNode(
      LogicalPlanNode* node,
      const ankerl::unordered_dense::set<ColumnBinding>& needed_bindings,
      bool preserve_all) {
    switch (node->kind) {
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

        ankerl::unordered_dense::set<ColumnBinding> child_needed =
            needed_bindings;
        CollectReferencedBindings(filter.predicate.get(), &child_needed);
        PruneSubtree(filter.children[0].get(), child_needed,
                     /*preserve_all=*/false);
        filter.schema = filter.children[0]->schema;
        filter.bindings = filter.children[0]->bindings;
        return;
      }

      case LogicalPlanKind::PROJECTION: {
        auto& proj = static_cast<LogicalProjection&>(*node);
        if (proj.children.empty() || proj.children[0] == nullptr) {
          return;
        }

        // Drop unused side-effect-free and fault-free expressions on
        // intermediate projections (e.g. decorrelation wrappers, pass-through
        // columns, constants, and pure predicates) when `!preserve_all`, keeping
        // root `SELECT` and DML schemas untouched and preserving any unused
        // expression that may fault, mutate state, or carry subplans.
        if (!preserve_all && proj.expressions.size() == proj.bindings.size() &&
            proj.schema.size() == proj.bindings.size()) {
          size_t write_idx = 0;
          const size_t n = proj.expressions.size();
          for (size_t i = 0; i < n; ++i) {
            const bool keep =
                needed_bindings.contains(proj.bindings[i]) ||
                !IsSafeToPruneUnusedExpr(proj.expressions[i].get());
            if (keep) {
              if (write_idx != i) {
                proj.expressions[write_idx] = std::move(proj.expressions[i]);
                proj.schema[write_idx] = std::move(proj.schema[i]);
                proj.bindings[write_idx] = proj.bindings[i];
              }
              ++write_idx;
            }
          }
          if (write_idx < n) {
            proj.expressions.resize(write_idx);
            proj.schema.resize(write_idx);
            proj.bindings.resize(write_idx);
          }
        }

        ankerl::unordered_dense::set<ColumnBinding> child_needed;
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

            ankerl::unordered_dense::set<ColumnBinding> child_needed;
            for (size_t i = 0; i < prev_width; ++i) {
              if (!needed_bindings.contains(sub.bindings[i])) {
                continue;
              }
              CollectReferencedBindings(proj.expressions[i].get(),
                                        &child_needed);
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
        ankerl::unordered_dense::set<ColumnBinding> all_child_bindings(
            sub.children[0]->bindings.begin(), sub.children[0]->bindings.end());
        PruneSubtree(sub.children[0].get(), all_child_bindings, preserve_all);
        return;
      }

      default:
        return;
    }
  }

  // Prunes `JOIN`, `DEPENDENT_JOIN`, and `INDEX_NESTED_LOOP_JOIN` inputs while
  // keeping join conditions, correlation keys, and INLJ probe keys live.
  void PruneJoinOrDependentJoinNode(
      LogicalPlanNode* node,
      const ankerl::unordered_dense::set<ColumnBinding>& needed_bindings,
      bool preserve_all) {
    switch (node->kind) {
      case LogicalPlanKind::JOIN: {
        auto& join = static_cast<LogicalJoin&>(*node);
        if (join.children.size() < 2 || join.children[0] == nullptr ||
            join.children[1] == nullptr) {
          return;
        }

        const ankerl::unordered_dense::set<ColumnBinding> left_avail(
            join.children[0]->bindings.begin(),
            join.children[0]->bindings.end());
        const ankerl::unordered_dense::set<ColumnBinding> right_avail(
            join.children[1]->bindings.begin(),
            join.children[1]->bindings.end());
        const bool is_semi_anti_mark = (join.join_type == JoinType::SEMI ||
                                        join.join_type == JoinType::ANTI ||
                                        join.join_type == JoinType::MARK);

        ankerl::unordered_dense::set<ColumnBinding> left_needed;
        ankerl::unordered_dense::set<ColumnBinding> right_needed;

        auto add_bindings =
            [&](const ankerl::unordered_dense::set<ColumnBinding>& refs) {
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

        ankerl::unordered_dense::set<ColumnBinding> cond_bindings;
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

        const ankerl::unordered_dense::set<ColumnBinding> left_avail(
            dj.children[0]->bindings.begin(), dj.children[0]->bindings.end());
        const ankerl::unordered_dense::set<ColumnBinding> right_avail(
            dj.children[1]->bindings.begin(), dj.children[1]->bindings.end());
        const bool is_semi_anti_mark =
            (dj.join_type == JoinType::SEMI || dj.join_type == JoinType::ANTI ||
             dj.join_type == JoinType::MARK);

        ankerl::unordered_dense::set<ColumnBinding> left_needed;
        ankerl::unordered_dense::set<ColumnBinding> right_needed;

        auto add_bindings =
            [&](const ankerl::unordered_dense::set<ColumnBinding>& refs) {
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
        ankerl::unordered_dense::set<ColumnBinding> cond_bindings;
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

      default:
        return;
    }
  }

  // Prunes `AGGREGATE`, `WINDOW`, `PARTITIONED_TOP_N`, `SORT`, `LIMIT`,
  // `DISTINCT`, and `LOCK_ROWS` subtrees while preserving ordering/key inputs.
  void PruneAggregateOrWindowNode(
      LogicalPlanNode* node,
      const ankerl::unordered_dense::set<ColumnBinding>& needed_bindings,
      bool preserve_all) {
    switch (node->kind) {
      case LogicalPlanKind::AGGREGATE: {
        auto& agg = static_cast<LogicalAggregate&>(*node);
        if (agg.children.empty() || agg.children[0] == nullptr) {
          return;
        }

        ankerl::unordered_dense::set<ColumnBinding> child_needed;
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

      case LogicalPlanKind::GAPFILL: {
        auto& gf = static_cast<LogicalGapfill&>(*node);
        if (gf.children.empty() || gf.children[0] == nullptr) {
          return;
        }

        // Prune unused fill specs unless `preserve_all` is set or the fill
        // input expression may fault / have side effects.
        if (!preserve_all) {
          std::vector<LogicalGapfillFillSpec> kept_fills;
          kept_fills.reserve(gf.fill_specs.size());
          for (LogicalGapfillFillSpec& fs : gf.fill_specs) {
            if (needed_bindings.contains(fs.output_binding) ||
                !IsSafeToPruneUnusedExpr(fs.input_expr.get())) {
              kept_fills.push_back(std::move(fs));
            }
          }
          gf.fill_specs = std::move(kept_fills);
        }

        ankerl::unordered_dense::set<ColumnBinding> child_needed =
            needed_bindings;
        child_needed.insert(gf.bucket_binding);
        for (const ColumnBinding& gb : gf.group_key_bindings) {
          child_needed.insert(gb);
        }
        for (const LogicalGapfillFillSpec& fs : gf.fill_specs) {
          CollectReferencedBindings(fs.input_expr.get(), &child_needed);
        }

        PruneSubtree(gf.children[0].get(), child_needed, preserve_all);

        // Rebuild `[child_passthrough..., fill_specs...]` schema and bindings.
        std::vector<ColumnSchema> new_schema = gf.children[0]->schema;
        std::vector<ColumnBinding> new_bindings = gf.children[0]->bindings;
        new_schema.reserve(new_schema.size() + gf.fill_specs.size());
        new_bindings.reserve(new_bindings.size() + gf.fill_specs.size());
        for (const LogicalGapfillFillSpec& fs : gf.fill_specs) {
          new_schema.push_back(ColumnSchema{
              fs.col_name,
              fs.input_expr ? fs.input_expr->return_type
                            : LogicalType{TypeId::SQL_NULL},
          });
          new_bindings.push_back(fs.output_binding);
        }
        gf.schema = std::move(new_schema);
        gf.bindings = std::move(new_bindings);
        return;
      }

      case LogicalPlanKind::WINDOW: {
        auto& win = static_cast<LogicalWindow&>(*node);
        if (win.children.empty() || win.children[0] == nullptr) {
          return;
        }

        ankerl::unordered_dense::set<ColumnBinding> child_needed =
            needed_bindings;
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
        const size_t old_prefix = (win.schema.size() >= win_count)
                                      ? (win.schema.size() - win_count)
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

        ankerl::unordered_dense::set<ColumnBinding> child_needed =
            needed_bindings;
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

        ankerl::unordered_dense::set<ColumnBinding> child_needed =
            needed_bindings;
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
        ankerl::unordered_dense::set<ColumnBinding> all_child_bindings(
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
        ankerl::unordered_dense::set<ColumnBinding> child_needed =
            needed_bindings;
        for (const LogicalRowLockTarget& lt : lr.logical_targets) {
          for (const ColumnBinding& pk_b : lt.pk_col_bindings) {
            child_needed.insert(pk_b);
          }
          if (lt.partition_id_binding.has_value()) {
            child_needed.insert(*lt.partition_id_binding);
          }
        }

        PruneSubtree(lr.children[0].get(), child_needed,
                     /*preserve_all=*/false);
        lr.schema = lr.children[0]->schema;
        lr.bindings = lr.children[0]->bindings;
        return;
      }

      default:
        return;
    }
  }

  // Prunes `INSERT`, `UPDATE`, and `DELETE` input trees while preserving
  // target PK/index/constraint/RETURNING columns.
  void PruneDmlNode(
      LogicalPlanNode* node,
      const ankerl::unordered_dense::set<ColumnBinding>& needed_bindings) {
    switch (node->kind) {
      case LogicalPlanKind::INSERT: {
        // `INSERT` consumes every output column of its child (`LogicalValues` or
        // the column-alignment `LogicalProjection` for `INSERT ... SELECT`), but
        // unused columns inside deeper source scans can be pruned cleanly.
        if (!node->children.empty() && node->children[0] != nullptr) {
          ankerl::unordered_dense::set<ColumnBinding> child_needed(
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

          // Single-table `DELETE` only needs primary key
          // columns (including hidden `_rowid`), all secondary/unique index key
          // columns, incoming FK referenced columns, and any columns referenced
          // by an enclosing `RETURNING` projection (`WHERE` columns are added
          // automatically by `LogicalFilter`, and `READ COMMITTED` EPQ decodes
          // the full row fresh from RocksDB in `CheckPostLockRow`).
          const auto& del = static_cast<const LogicalDelete&>(*node);
          if (!catalog || del.table == nullptr ||
              del.table_index == ColumnBinding::kInvalidTableIndex ||
              del.table->IsPartitionedParent()) {
            // For a partitioned parent, concrete children may carry child-local
            // inline indexes or child-local incoming FKs (from `ATTACH`), so
            // preserve all target columns alongside `partition_id_binding`.
            PruneSubtree(del.children[0].get(), {}, /*preserve_all=*/true);
            return;
          }

          ankerl::unordered_dense::set<ColumnBinding> child_needed;
          for (uint32_t pk_col : del.table->pk_col_indices) {
            child_needed.insert(ColumnBinding{del.table_index, pk_col});
          }
          for (const IndexCatalogEntry& idx : del.table->indexes) {
            if (!idx.IsInlineIndex()) {
              continue;
            }
            for (uint32_t ref_cid : idx.AllReferencedColumnIds(*del.table)) {
              if (const auto cidx = del.table->FindColumnIndexById(ref_cid);
                  cidx.has_value()) {
                child_needed.insert(ColumnBinding{del.table_index, *cidx});
              }
            }
          }
          for (const auto& [child_tbl, fk] :
               catalog.ListReferencingForeignKeys(del.table->table_id)) {
            (void)child_tbl;
            for (uint32_t ref_cid : fk.ref_col_ids) {
              const auto pidx = del.table->FindColumnIndexById(ref_cid);
              if (pidx.has_value()) {
                child_needed.insert(ColumnBinding{del.table_index, *pidx});
              }
            }
          }
          // Preserve the time-bucket timestamp column of every Continuous
          // Aggregate depending on this table (or its partitioned parent) so
          // `PhysicalDelete` can record exact dirty-bucket ranges into
          // `txn->cagg_dirty_tracker()`.
          for (const auto& mv : catalog.GetDependentCaggsForTable(
                   del.table->table_id, del.table->parent_table_id)) {
            if (mv == nullptr) {
              continue;
            }
            if (const auto ts_idx =
                    del.table->FindColumnIndex(mv->bucket_spec.ts_col_name);
                ts_idx.has_value()) {
              child_needed.insert(ColumnBinding{del.table_index, *ts_idx});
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

        ankerl::unordered_dense::set<ColumnBinding> child_needed;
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
          if (upd.partition_id_binding.has_value()) {
            child_needed.insert(*upd.partition_id_binding);
          }
        } else if (node->kind == LogicalPlanKind::DELETE) {
          const auto& del = static_cast<const LogicalDelete&>(*node);
          if (del.partition_id_binding.has_value()) {
            child_needed.insert(*del.partition_id_binding);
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
          ankerl::unordered_dense::set<ColumnBinding> surviving_child(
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

      default:
        return;
    }
  }
};

}  // namespace

void PruneColumnsInPlan(LogicalPlanNode* root, const CatalogView& catalog) {
  if (root == nullptr) {
    return;
  }

  ankerl::unordered_dense::set<ColumnBinding> root_needed(
      root->bindings.begin(), root->bindings.end());
  ColumnPruner pruner{catalog, {}};
  pruner.PruneSubtree(root, root_needed, /*preserve_all=*/false);
}

}  // namespace rocksql
