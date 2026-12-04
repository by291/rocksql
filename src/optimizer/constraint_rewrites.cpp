// =============================================================================
// optimizer/constraint_rewrites.cpp — Phase 4.2b Constraint-Driven Rewrites
// =============================================================================
//
// Stage 2 semantic optimization pass driven by Phase 4.1b's MVCC-aware
// `LogicalProperties` and catalog constraints (`PK`, `UNIQUE`, `FK`,
// `NOT NULL`, `CHECK`):
//
//   - Top-down demand analysis computes `needed_bindings` (including `CTE_SCAN`
//     multi-consumer demand, `LOCK_ROWS` PK bindings, `LogicalDependentJoin`
//     correlated bindings, `LogicalUpdate`/`LogicalDelete` target & `RETURNING`
//     bindings, and conservative `BoundSubqueryExpr` protection), plus
//     `preserve_all` and `parent_requires_positional_order`.
//   - Scoped `CteLogicalPropertiesMap` tracks `CTE_ANCHOR -> CTE_SCAN` and
//     `RECURSIVE_UNION -> WORK_TABLE_SCAN` producer properties across every
//     local `LogicalPropertyDeriver` invocation so mutated subtrees never
//     consult stale cached properties.
//   - Rewrites are strictly monotone-decreasing in operator/key count, ensuring
//     Stage 2's bounded fixed-point loop converges cleanly without oscillation.
// =============================================================================

#include "optimizer/constraint_rewrites.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql {
namespace {

using BindingSet = std::unordered_set<ColumnBinding>;
using CteNeededColsMap =
    std::unordered_map<uint64_t, std::unordered_set<size_t>>;

// -----------------------------------------------------------------------------
// Shared Expression Safety & Binding Collection Helpers
// -----------------------------------------------------------------------------

bool ExprContainsSubquery(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::SUBQUERY;
         });
}

bool ExprContainsVolatile(const BoundExpr* expr) noexcept {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           if (node.kind == BoundExprKind::SCALAR_FUNC) {
             const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
             return sf.func != nullptr &&
                    sf.func->volatility == FunctionVolatility::VOLATILE;
           }
           return false;
         });
}

// Conservative check: returns true iff `node` or any descendant owns a
// surviving `BoundSubqueryExpr`. Used to prevent pruning CTE producer columns
// or substituting join bindings that an un-decorrelated subquery might read
// via `BoundOuterColRefExpr`.
bool SubtreeHasSubqueryExpr(const LogicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }

  bool found = false;
  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    if (!found && ExprContainsSubquery(&expr)) {
      found = true;
    }
  });
  if (found) {
    return true;
  }

  for (const auto& ch : node->children) {
    if (SubtreeHasSubqueryExpr(ch.get())) {
      return true;
    }
  }
  return false;
}

// Collects all `LogicalCteScan` consumer column positions needed for
// `target_cte_id` inside `node`. If any consumer sits inside a subtree with a
// surviving `BoundSubqueryExpr`, marks ALL producer positions as needed.
void CollectCteConsumerNeededPositions(const LogicalPlanNode* node,
                                       uint64_t target_cte_id,
                                       const BindingSet& needed_above,
                                       bool preserve_all,
                                       std::unordered_set<size_t>* out_cols) {
  if (node == nullptr) {
    return;
  }

  if (node->kind == LogicalPlanKind::CTE_SCAN) {
    const auto& scan = static_cast<const LogicalCteScan&>(*node);
    if (scan.cte_id == target_cte_id) {
      for (size_t i = 0; i < scan.bindings.size(); ++i) {
        if (preserve_all || needed_above.contains(scan.bindings[i])) {
          out_cols->insert(i);
        }
      }
    }
    return;
  }

  // Gather local expression references for this operator so children see full
  // ancestor demand.
  BindingSet child_needed = needed_above;
  ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
    CollectReferencedBindings(&expr, &child_needed);
  });

  bool child_preserve = preserve_all;
  if (node->kind == LogicalPlanKind::DISTINCT ||
      node->kind == LogicalPlanKind::UNION ||
      node->kind == LogicalPlanKind::SET_OP ||
      node->kind == LogicalPlanKind::RECURSIVE_UNION) {
    child_preserve = true;
  } else if (node->kind == LogicalPlanKind::DEPENDENT_JOIN) {
    const auto& dj = static_cast<const LogicalDependentJoin&>(*node);
    for (const ColumnBinding& cb : dj.correlated_bindings) {
      child_needed.insert(cb);
    }
  } else if (node->kind == LogicalPlanKind::LOCK_ROWS) {
    const auto& lr = static_cast<const LogicalLockRows&>(*node);
    for (const LogicalRowLockTarget& t : lr.logical_targets) {
      for (const ColumnBinding& pk : t.pk_col_bindings) {
        child_needed.insert(pk);
      }
    }
  } else if (node->kind == LogicalPlanKind::SUBQUERY) {
    const auto& sub = static_cast<const LogicalSubquery&>(*node);
    if (!sub.children.empty() && sub.children[0] != nullptr) {
      const auto& inner_b = sub.children[0]->bindings;
      for (size_t i = 0; i < sub.bindings.size() && i < inner_b.size(); ++i) {
        if (preserve_all || needed_above.contains(sub.bindings[i])) {
          child_needed.insert(inner_b[i]);
        }
      }
    }
  } else if (node->kind == LogicalPlanKind::INSERT ||
             node->kind == LogicalPlanKind::UPDATE ||
             node->kind == LogicalPlanKind::DELETE) {
    child_preserve = true;
  }

  for (const auto& ch : node->children) {
    CollectCteConsumerNeededPositions(ch.get(), target_cte_id, child_needed,
                                      child_preserve, out_cols);
  }
}

// -----------------------------------------------------------------------------
// Rewrite 3: Redundant `DISTINCT` Elimination
// -----------------------------------------------------------------------------
//
// Eliminates `LogicalDistinct` when its child's `LogicalProperties` proves
// strict `IS NOT DISTINCT FROM` uniqueness (`!nulls_distinct`) over
// `node->bindings` (or `max_one_row == true`). PG `NULLS DISTINCT` unique keys
// with nullable columns (`nulls_distinct == true`) are NEVER eliminated,
// because multiple NULL tuples must still collapse into one NULL row.

std::unique_ptr<LogicalPlanNode> TryEliminateRedundantDistinct(
    std::unique_ptr<LogicalPlanNode> node, const OptimizerContext& ctx,
    const CteLogicalPropertiesMap& cte_props) {
  if (node == nullptr || node->kind != LogicalPlanKind::DISTINCT ||
      node->children.empty() || node->children[0] == nullptr) {
    return node;
  }

  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts, &cte_props);
  const LogicalProperties& child_props = deriver.Derive(*node->children[0]);

  const BindingSet out_set(node->bindings.begin(), node->bindings.end());
  if (child_props.HasUniqueKeySubsetOf(out_set, /*require_strict=*/true)) {
    return std::move(node->children[0]);
  }

  return node;
}

// -----------------------------------------------------------------------------
// Rewrite 4: `GROUP BY` Functional-Dependency Key Pruning (via `any_value`)
// -----------------------------------------------------------------------------
//
// For standard single-set `LogicalAggregate` (`grouping_sets.empty()` and
// `grouping_func_args.empty()`, `group_by.size() >= 2`):
//   - Greedily tests direct `BoundColumnRefExpr` grouping keys from right to
//     left while always preserving at least ONE grouping key (never reducing a
//     grouped aggregate to an ungrouped `GROUP BY ()`, which synthesizes 1 row
//     on empty input!).
//   - Drops a redundant key if it is a duplicate of an earlier kept key OR
//     `child_props.Determines(remaining_keys, b_j, child->bindings)` holds.
//   - Pruned keys still referenced above `LogicalAggregate` (`needed_above`)
//     are converted into O(1) `ANY_VALUE(col)` aggregates carrying the exact
//     original `ColumnBinding` and `ColumnSchema` (zero parent remapping!).
//   - Pruned keys unreferenced above `LogicalAggregate` are dropped outright.
//   - If `parent_requires_positional_order == true` (root, `SUBQUERY`,
//     `UNION`, `SET_OP`, `DISTINCT`, `CTE_ANCHOR`, `RECURSIVE_UNION`), wraps
//     the pruned `LogicalAggregate` in a passthrough `LogicalProjection`
//     restoring the exact original `(schema, bindings)` column order.

std::unique_ptr<LogicalPlanNode> TryPruneGroupByFunctionalDeps(
    std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above,
    bool preserve_all, bool parent_requires_positional_order,
    const OptimizerContext& ctx, const CteLogicalPropertiesMap& cte_props) {
  if (node == nullptr || node->kind != LogicalPlanKind::AGGREGATE) {
    return node;
  }

  auto& agg = static_cast<LogicalAggregate&>(*node);
  if (agg.children.empty() || agg.children[0] == nullptr ||
      !agg.grouping_sets.empty() || !agg.grouping_func_args.empty() ||
      agg.group_by.size() < 2) {
    return node;
  }

  // Sanity check layout: `[group_by..., aggregates...]` matches schema/bindings.
  const size_t g_cnt = agg.group_by.size();
  const size_t a_cnt = agg.aggregates.size();
  if (agg.schema.size() != g_cnt + a_cnt ||
      agg.bindings.size() != g_cnt + a_cnt) {
    return node;
  }

  const AggregateFunction* any_val_fn =
      FunctionRegistry::Instance().LookupAggregate("any_value");
  if (any_val_fn == nullptr) {
    return node;
  }

  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts, &cte_props);
  const LogicalProperties& child_props = deriver.Derive(*agg.children[0]);

  // Identify direct pure `BoundColumnRefExpr` grouping items.
  std::vector<std::optional<ColumnBinding>> gb_col_bindings(g_cnt);
  for (size_t i = 0; i < g_cnt; ++i) {
    const BoundExpr* e = agg.group_by[i].get();
    if (e != nullptr && e->kind == BoundExprKind::COLUMN_REF &&
        !ExprContainsVolatile(e) && !ExprContainsSubquery(e) &&
        !optimizer_detail::MayRaiseRuntimeError(e)) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
      if (ref.binding.IsValid()) {
        gb_col_bindings[i] = ref.binding;
      }
    }
  }

  // Greedy right-to-left pruning: keep left-most determinant keys (e.g. PK in
  // `GROUP BY d.id, d.name, d.region`), and never shrink below 1 grouping key.
  std::vector<bool> kept(g_cnt, true);
  size_t kept_count = g_cnt;

  for (size_t rev = g_cnt; rev > 0; --rev) {
    const size_t j = rev - 1;
    if (kept_count <= 1 || !gb_col_bindings[j].has_value()) {
      continue;
    }

    const ColumnBinding target_b = *gb_col_bindings[j];
    BindingSet remaining_cols;
    bool duplicate_of_kept = false;

    for (size_t i = 0; i < g_cnt; ++i) {
      if (i == j || !kept[i] || !gb_col_bindings[i].has_value()) {
        continue;
      }
      if (*gb_col_bindings[i] == target_b) {
        duplicate_of_kept = true;
        break;
      }
      remaining_cols.insert(*gb_col_bindings[i]);
    }

    if (duplicate_of_kept ||
        (!remaining_cols.empty() &&
         child_props.Determines(remaining_cols, target_b,
                                agg.children[0]->bindings))) {
      kept[j] = false;
      --kept_count;
    }
  }

  if (kept_count == g_cnt) {
    return node;
  }

  // Save original positional `(schema, bindings)` if the parent requires exact
  // positional column alignment.
  const std::vector<ColumnSchema> orig_schema = agg.schema;
  const std::vector<ColumnBinding> orig_bindings = agg.bindings;

  std::vector<std::unique_ptr<BoundExpr>> new_group_by;
  std::vector<ColumnSchema> new_gb_schema;
  std::vector<ColumnBinding> new_gb_bindings;
  new_group_by.reserve(kept_count);
  new_gb_schema.reserve(kept_count);
  new_gb_bindings.reserve(kept_count);

  std::vector<std::unique_ptr<BoundAggExpr>> new_aggs;
  std::vector<ColumnSchema> new_agg_schema;
  std::vector<ColumnBinding> new_agg_bindings;
  new_aggs.reserve(a_cnt + (g_cnt - kept_count));
  new_agg_schema.reserve(a_cnt + (g_cnt - kept_count));
  new_agg_bindings.reserve(a_cnt + (g_cnt - kept_count));

  // Carry existing aggregates first.
  for (size_t i = 0; i < a_cnt; ++i) {
    new_aggs.push_back(std::move(agg.aggregates[i]));
    new_agg_schema.push_back(std::move(agg.schema[g_cnt + i]));
    new_agg_bindings.push_back(agg.bindings[g_cnt + i]);
  }

  // Partition grouping keys into kept keys, `ANY_VALUE` carriers, and dropped
  // unreferenced keys.
  for (size_t i = 0; i < g_cnt; ++i) {
    if (kept[i]) {
      new_group_by.push_back(std::move(agg.group_by[i]));
      new_gb_schema.push_back(std::move(agg.schema[i]));
      new_gb_bindings.push_back(agg.bindings[i]);
      continue;
    }

    const bool still_needed = preserve_all || parent_requires_positional_order ||
                              needed_above.contains(agg.bindings[i]);
    if (!still_needed) {
      continue;
    }

    const LogicalType ret_type = agg.group_by[i]->return_type;
    std::vector<std::unique_ptr<BoundExpr>> av_args;
    av_args.push_back(std::move(agg.group_by[i]));
    auto av_agg = std::make_unique<BoundAggExpr>(
        any_val_fn, ret_type, std::move(av_args), /*star=*/false,
        /*distinct=*/false, /*filter=*/nullptr);

    new_aggs.push_back(std::move(av_agg));
    new_agg_schema.push_back(std::move(agg.schema[i]));
    new_agg_bindings.push_back(agg.bindings[i]);
  }

  agg.group_by = std::move(new_group_by);
  agg.aggregates = std::move(new_aggs);

  agg.schema.clear();
  agg.bindings.clear();
  agg.schema.reserve(new_gb_schema.size() + new_agg_schema.size());
  agg.bindings.reserve(new_gb_bindings.size() + new_agg_bindings.size());
  for (size_t i = 0; i < new_gb_schema.size(); ++i) {
    agg.schema.push_back(std::move(new_gb_schema[i]));
    agg.bindings.push_back(new_gb_bindings[i]);
  }
  for (size_t i = 0; i < new_agg_schema.size(); ++i) {
    agg.schema.push_back(std::move(new_agg_schema[i]));
    agg.bindings.push_back(new_agg_bindings[i]);
  }

  if (!parent_requires_positional_order) {
    return node;
  }

  // Restore exact original positional `(schema, bindings)` layout for
  // positional parents (`SUBQUERY`, `UNION`, `SET_OP`, `DISTINCT`, root, etc.).
  std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
  proj_exprs.reserve(orig_bindings.size());
  for (size_t i = 0; i < orig_bindings.size(); ++i) {
    proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        orig_bindings[i], orig_schema[i].type, orig_schema[i].name));
  }
  return std::make_unique<LogicalProjection>(
      std::move(proj_exprs), orig_schema, std::move(node),
      AllocateTableIndex(), orig_bindings);
}

// -----------------------------------------------------------------------------
// Recursive Top-Down + Bottom-Up Driver
// -----------------------------------------------------------------------------

std::unique_ptr<LogicalPlanNode> RewriteNode(
    std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above,
    bool preserve_all, bool parent_requires_positional_order,
    const OptimizerContext& ctx, CteLogicalPropertiesMap* cte_props) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      BindingSet child_needed;
      for (const auto& e : proj.expressions) {
        CollectReferencedBindings(e.get(), &child_needed);
      }
      const bool child_preserve = SubtreeHasSubqueryExpr(&proj);
      if (!proj.children.empty() && proj.children[0] != nullptr) {
        proj.children[0] = RewriteNode(
            std::move(proj.children[0]), child_needed, child_preserve,
            /*parent_requires_positional_order=*/false, ctx, cte_props);
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      auto& filt = static_cast<LogicalFilter&>(*node);
      BindingSet child_needed = needed_above;
      CollectReferencedBindings(filt.predicate.get(), &child_needed);
      const bool child_preserve =
          preserve_all || ExprContainsSubquery(filt.predicate.get());
      if (!filt.children.empty() && filt.children[0] != nullptr) {
        filt.children[0] = RewriteNode(
            std::move(filt.children[0]), child_needed, child_preserve,
            parent_requires_positional_order, ctx, cte_props);
        filt.schema = filt.children[0]->schema;
        filt.bindings = filt.children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT: {
      BindingSet child_needed = needed_above;
      ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
      });
      if (!node->children.empty() && node->children[0] != nullptr) {
        node->children[0] = RewriteNode(
            std::move(node->children[0]), child_needed, preserve_all,
            parent_requires_positional_order, ctx, cte_props);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(*node);
      BindingSet child_needed = needed_above;
      ForEachLogicalNodeExpr(win, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
      });
      if (!win.children.empty() && win.children[0] != nullptr) {
        const size_t old_child_cols = win.children[0]->bindings.size();
        std::vector<ColumnSchema> win_schemas;
        std::vector<ColumnBinding> win_bindings;
        if (win.schema.size() >= old_child_cols &&
            win.bindings.size() >= old_child_cols) {
          win_schemas.assign(win.schema.begin() + old_child_cols,
                             win.schema.end());
          win_bindings.assign(win.bindings.begin() + old_child_cols,
                              win.bindings.end());
        }

        win.children[0] = RewriteNode(
            std::move(win.children[0]), child_needed, preserve_all,
            /*parent_requires_positional_order=*/false, ctx, cte_props);

        win.schema = win.children[0]->schema;
        win.bindings = win.children[0]->bindings;
        win.schema.insert(win.schema.end(), win_schemas.begin(),
                          win_schemas.end());
        win.bindings.insert(win.bindings.end(), win_bindings.begin(),
                            win_bindings.end());
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (!sub.children.empty() && sub.children[0] != nullptr) {
        BindingSet child_needed;
        const auto& inner_b = sub.children[0]->bindings;
        for (size_t i = 0; i < sub.bindings.size() && i < inner_b.size(); ++i) {
          if (preserve_all || needed_above.contains(sub.bindings[i])) {
            child_needed.insert(inner_b[i]);
          }
        }
        // `LogicalSubquery` remaps outer bindings to inner child bindings by
        // position, so its direct child MUST preserve positional column order.
        sub.children[0] = RewriteNode(
            std::move(sub.children[0]), child_needed, preserve_all,
            /*parent_requires_positional_order=*/true, ctx, cte_props);
      }
      return node;
    }

    case LogicalPlanKind::DISTINCT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        BindingSet child_needed(node->bindings.begin(), node->bindings.end());
        node->children[0] = RewriteNode(
            std::move(node->children[0]), child_needed, /*preserve_all=*/true,
            /*parent_requires_positional_order=*/true, ctx, cte_props);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      return TryEliminateRedundantDistinct(std::move(node), ctx, *cte_props);
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      BindingSet child_needed;
      ForEachLogicalNodeExpr(agg, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
      });
      if (!agg.children.empty() && agg.children[0] != nullptr) {
        agg.children[0] = RewriteNode(
            std::move(agg.children[0]), child_needed,
            SubtreeHasSubqueryExpr(&agg),
            /*parent_requires_positional_order=*/false, ctx, cte_props);
      }
      return TryPruneGroupByFunctionalDeps(
          std::move(node), needed_above, preserve_all,
          parent_requires_positional_order, ctx, *cte_props);
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      BindingSet child_needed = needed_above;
      ForEachLogicalNodeExpr(join, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
      });
      const bool child_preserve =
          preserve_all || ExprContainsSubquery(join.condition.get()) ||
          ExprContainsSubquery(join.mark_test_expr.get());

      for (auto& ch : join.children) {
        if (ch != nullptr) {
          ch = RewriteNode(std::move(ch), child_needed, child_preserve,
                           /*parent_requires_positional_order=*/false, ctx,
                           cte_props);
        }
      }
      if (join.children.size() >= 2 && join.children[0] != nullptr &&
          join.children[1] != nullptr) {
        join.schema = LogicalJoin::JoinOutputSchema(
            join.join_type, join.children[0]->schema, join.children[1]->schema,
            join.mark_col_name);
        join.bindings = LogicalJoin::JoinOutputBindings(
            join.join_type, join.children[0]->bindings,
            join.children[1]->bindings, join.mark_binding);
      }
      return node;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      BindingSet child_needed = needed_above;
      ForEachLogicalNodeExpr(dj, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
      });
      for (const ColumnBinding& cb : dj.correlated_bindings) {
        child_needed.insert(cb);
      }
      if (dj.children.size() >= 2) {
        if (dj.children[0] != nullptr) {
          dj.children[0] = RewriteNode(
              std::move(dj.children[0]), child_needed, preserve_all,
              /*parent_requires_positional_order=*/false, ctx, cte_props);
        }
        if (dj.children[1] != nullptr) {
          dj.children[1] = RewriteNode(
              std::move(dj.children[1]), child_needed, /*preserve_all=*/true,
              /*parent_requires_positional_order=*/false, ctx, cte_props);
        }
        if (dj.children[0] != nullptr && dj.children[1] != nullptr) {
          dj.schema = LogicalJoin::JoinOutputSchema(
              dj.join_type, dj.children[0]->schema, dj.children[1]->schema,
              dj.mark_col_name);
          dj.bindings = LogicalJoin::JoinOutputBindings(
              dj.join_type, dj.children[0]->bindings,
              dj.children[1]->bindings, dj.mark_binding);
        }
      }
      return node;
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      auto& anc = static_cast<LogicalCteAnchor&>(*node);
      if (anc.children.size() >= 2 && anc.children[0] != nullptr &&
          anc.children[1] != nullptr) {
        // Compute consumer-needed column positions across the CTE body so
        // joins inside the producer are never eliminated if any consumer reads
        // their columns.
        std::unordered_set<size_t> prod_needed_pos;
        const bool body_has_subq = SubtreeHasSubqueryExpr(anc.children[1].get());
        CollectCteConsumerNeededPositions(anc.children[1].get(), anc.cte_id,
                                          needed_above,
                                          preserve_all || body_has_subq,
                                          &prod_needed_pos);

        BindingSet prod_needed;
        for (size_t pos : prod_needed_pos) {
          if (pos < anc.children[0]->bindings.size()) {
            prod_needed.insert(anc.children[0]->bindings[pos]);
          }
        }

        // CTE producer output columns are remapped by position onto
        // `LogicalCteScan`, so preserve producer positional order.
        anc.children[0] = RewriteNode(
            std::move(anc.children[0]), prod_needed,
            preserve_all || body_has_subq,
            /*parent_requires_positional_order=*/true, ctx, cte_props);

        // Register fresh producer `LogicalProperties` into scoped `cte_props`
        // while rewriting the CTE consumer body.
        auto prev_it = cte_props->cte_producers.find(anc.cte_id);
        std::optional<CteProducerProperties> saved_prev;
        if (prev_it != cte_props->cte_producers.end()) {
          saved_prev = prev_it->second;
        }

        LogicalPropertyDeriver prod_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                            cte_props);
        cte_props->cte_producers[anc.cte_id] = CteProducerProperties{
            prod_deriver.Derive(*anc.children[0]), anc.children[0]->bindings};

        anc.children[1] = RewriteNode(
            std::move(anc.children[1]), needed_above, preserve_all,
            parent_requires_positional_order, ctx, cte_props);

        if (saved_prev.has_value()) {
          cte_props->cte_producers[anc.cte_id] = std::move(*saved_prev);
        } else {
          cte_props->cte_producers.erase(anc.cte_id);
        }

        anc.schema = anc.children[1]->schema;
        anc.bindings = anc.children[1]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::RECURSIVE_UNION: {
      auto& ru = static_cast<LogicalRecursiveUnion&>(*node);
      if (ru.children.size() >= 2 && ru.children[0] != nullptr &&
          ru.children[1] != nullptr) {
        BindingSet base_needed(ru.children[0]->bindings.begin(),
                               ru.children[0]->bindings.end());
        ru.children[0] = RewriteNode(
            std::move(ru.children[0]), base_needed, /*preserve_all=*/true,
            /*parent_requires_positional_order=*/true, ctx, cte_props);

        auto prev_it = cte_props->work_table_producers.find(ru.cte_id);
        std::optional<CteProducerProperties> saved_prev;
        if (prev_it != cte_props->work_table_producers.end()) {
          saved_prev = prev_it->second;
        }

        LogicalPropertyDeriver base_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                            cte_props);
        LogicalProperties wt_props = base_deriver.Derive(*ru.children[0]);
        wt_props.unique_keys.clear();
        wt_props.functional_dependencies.clear();
        wt_props.max_one_row = false;
        cte_props->work_table_producers[ru.cte_id] = CteProducerProperties{
            std::move(wt_props), ru.children[0]->bindings};

        BindingSet rec_needed(ru.children[1]->bindings.begin(),
                              ru.children[1]->bindings.end());
        ru.children[1] = RewriteNode(
            std::move(ru.children[1]), rec_needed, /*preserve_all=*/true,
            /*parent_requires_positional_order=*/true, ctx, cte_props);

        if (saved_prev.has_value()) {
          cte_props->work_table_producers[ru.cte_id] = std::move(*saved_prev);
        } else {
          cte_props->work_table_producers.erase(ru.cte_id);
        }
      }
      return node;
    }

    case LogicalPlanKind::UNION:
    case LogicalPlanKind::SET_OP: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          BindingSet ch_needed(ch->bindings.begin(), ch->bindings.end());
          ch = RewriteNode(std::move(ch), ch_needed, /*preserve_all=*/true,
                           /*parent_requires_positional_order=*/true, ctx,
                           cte_props);
        }
      }
      return node;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      auto& lr = static_cast<LogicalLockRows&>(*node);
      BindingSet child_needed = needed_above;
      for (const LogicalRowLockTarget& t : lr.logical_targets) {
        for (const ColumnBinding& pk : t.pk_col_bindings) {
          child_needed.insert(pk);
        }
      }
      if (!lr.children.empty() && lr.children[0] != nullptr) {
        // Conservatively protect locked tables (`preserve_all = true`) so row
        // locks are never silently dropped by join elimination.
        lr.children[0] = RewriteNode(
            std::move(lr.children[0]), child_needed, /*preserve_all=*/true,
            parent_requires_positional_order, ctx, cte_props);
        lr.schema = lr.children[0]->schema;
        lr.bindings = lr.children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::INSERT:
    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      BindingSet child_needed = needed_above;
      ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
      });
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          ch = RewriteNode(std::move(ch), child_needed, /*preserve_all=*/true,
                           /*parent_requires_positional_order=*/true, ctx,
                           cte_props);
        }
      }
      return node;
    }

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::INDEX_NESTED_LOOP_JOIN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::CTE_SCAN:
    case LogicalPlanKind::WORK_TABLE_SCAN:
      return node;
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx) {
  if (plan == nullptr) {
    return nullptr;
  }

  // Root query output requires all root bindings in exact positional order.
  BindingSet root_needed(plan->bindings.begin(), plan->bindings.end());
  CteLogicalPropertiesMap cte_props;
  return RewriteNode(std::move(plan), root_needed, /*preserve_all=*/false,
                     /*parent_requires_positional_order=*/true, ctx,
                     &cte_props);
}

}  // namespace rocksql
