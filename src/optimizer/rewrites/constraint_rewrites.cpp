// =============================================================================
// optimizer/rewrites/constraint_rewrites.cpp — Constraint-Driven Rewrites Driver
// =============================================================================
//
// Stage 2 semantic optimization driver driven by MVCC-aware `LogicalProperties`
// and catalog constraints (`PK`, `UNIQUE`, `FK`, `NOT NULL`, `CHECK`):
//
//   - Top-down demand analysis computes `needed_above` (including `CTE_SCAN`
//     multi-consumer demand, `LOCK_ROWS` PK bindings, `LogicalDependentJoin`
//     correlated bindings, `LogicalUpdate`/`LogicalDelete` target & `RETURNING`
//     bindings, and conservative `BoundSubqueryExpr` protection), plus
//     `preserve_all`, `parent_requires_positional_order`, and
//     `non_substitutable` binding barriers.
//   - Dispatches Rewrite 1 (`TryEliminateOuterJoin`) & Rewrite 2
//     (`TryEliminateFkInnerJoin`) in `constraint_rewrites_joins.cpp`, Rewrite 3
//     (`TryEliminateRedundantDistinct`) & Rewrite 4
//     (`TryPruneGroupByFunctionalDeps`) here, and Rewrite 5
//     (`TryPruneFilterOverGetByCheckConstraints`) in
//     `constraint_rewrites_check.cpp`.
//   - Rewrites are strictly monotone-decreasing in operator/key count, ensuring
//     Stage 2's bounded fixed-point loop converges cleanly without oscillation.
// =============================================================================

#include "optimizer/rewrites/constraint_rewrites.hpp"
#include "optimizer/rewrites/constraint_rewrites_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql {
namespace constraint_rewrites_detail {

// -----------------------------------------------------------------------------
// Shared Expression Purity Helper
// -----------------------------------------------------------------------------

bool ExprIsPureAndFaultFree(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return true;
  }

  const uint32_t props = optimizer_detail::ComputeExprProperties(expr);
  return !optimizer_detail::HasAnyExprProp(
      props, optimizer_detail::kExprPropVolatile |
                 optimizer_detail::kExprPropSubquery |
                 optimizer_detail::kExprPropMayFaultCore |
                 optimizer_detail::kExprPropParam);
}

}  // namespace constraint_rewrites_detail

namespace {

using namespace constraint_rewrites_detail;
using optimizer_detail::ExprHasSubquery;
using optimizer_detail::SubtreeHasSubqueryExpr;

// -----------------------------------------------------------------------------
// Driver-Local Substitution & CTE-Demand Helpers
// -----------------------------------------------------------------------------

// Applies `replacements` to every `BoundExpr` owned by `node` in place using
// `optimizer_detail::SubstituteColumnBindings`.
void ApplyBindingReplacementsToNode(LogicalPlanNode* node,
                                    const BindingReplacementMap& replacements) {
  if (node == nullptr || replacements.empty()) {
    return;
  }

  std::vector<std::unique_ptr<BoundExpr>> ref_holders;
  ref_holders.reserve(replacements.size());
  ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> sub_map;
  sub_map.reserve(replacements.size());

  for (const auto& [old_b, rep] : replacements) {
    ref_holders.push_back(std::make_unique<BoundColumnRefExpr>(
        rep.target_binding, rep.type, rep.col_name));
    sub_map.emplace(old_b, ref_holders.back().get());
  }

  ForEachLogicalNodeExprMut(*node, [&](std::unique_ptr<BoundExpr>& expr) {
    if (expr != nullptr) {
      expr =
          optimizer_detail::SubstituteColumnBindings(std::move(expr), sub_map);
    }
  });
}

// Collects all `LogicalCteScan` consumer column positions needed for
// `target_cte_id` inside `node`. If any consumer sits inside a subtree with a
// surviving `BoundSubqueryExpr`, marks ALL producer positions as needed.
void CollectCteConsumerNeededPositions(
    const LogicalPlanNode* node, uint64_t target_cte_id,
    const BindingSet& needed_above, bool preserve_all,
    ankerl::unordered_dense::set<size_t>* out_cols) {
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
  } else if (node->kind == LogicalPlanKind::GAPFILL) {
    const auto& gf = static_cast<const LogicalGapfill&>(*node);
    child_needed.insert(gf.bucket_binding);
    for (const ColumnBinding& kb : gf.group_key_bindings) {
      child_needed.insert(kb);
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

  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts, &cte_props,
                                 SelectivityConfigFrom(ctx.config));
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

  LogicalPropertyDeriver deriver(ctx.catalog, ctx.snapshot_read_ts, &cte_props,
                                 SelectivityConfigFrom(ctx.config));
  const LogicalProperties& child_props = deriver.Derive(*agg.children[0]);

  std::vector<std::optional<ColumnBinding>> gb_col_bindings(g_cnt);
  for (size_t i = 0; i < g_cnt; ++i) {
    const BoundExpr* e = agg.group_by[i].get();
    if (e != nullptr && e->kind == BoundExprKind::COLUMN_REF &&
        ExprIsPureAndFaultFree(e)) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
      if (ref.binding.IsValid()) {
        gb_col_bindings[i] = ref.binding;
      }
    }
  }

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

  for (size_t i = 0; i < a_cnt; ++i) {
    new_aggs.push_back(std::move(agg.aggregates[i]));
    new_agg_schema.push_back(std::move(agg.schema[g_cnt + i]));
    new_agg_bindings.push_back(agg.bindings[g_cnt + i]);
  }

  for (size_t i = 0; i < g_cnt; ++i) {
    if (kept[i]) {
      new_group_by.push_back(std::move(agg.group_by[i]));
      new_gb_schema.push_back(std::move(agg.schema[i]));
      new_gb_bindings.push_back(agg.bindings[i]);
      continue;
    }

    const bool still_needed = preserve_all ||
                              parent_requires_positional_order ||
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

  std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
  proj_exprs.reserve(orig_bindings.size());
  for (size_t i = 0; i < orig_bindings.size(); ++i) {
    proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
        orig_bindings[i], orig_schema[i].type, orig_schema[i].name));
  }
  return std::make_unique<LogicalProjection>(
      std::move(proj_exprs), orig_schema, std::move(node), AllocateTableIndex(),
      orig_bindings);
}

// -----------------------------------------------------------------------------
// Recursive Top-Down + Bottom-Up Driver
// -----------------------------------------------------------------------------

std::unique_ptr<LogicalPlanNode> RewriteNode(
    std::unique_ptr<LogicalPlanNode> node, const BindingSet& needed_above,
    const BindingSet& non_substitutable, bool block_all_substitutions,
    bool preserve_all, bool parent_requires_positional_order,
    const OptimizerContext& ctx, CteLogicalPropertiesMap* cte_props,
    BindingReplacementMap* out_subs, bool* changed) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      BindingSet child_needed;
      bool has_subq = false;
      const size_t n = std::min(proj.expressions.size(), proj.bindings.size());
      for (size_t i = 0; i < n; ++i) {
        const BoundExpr* e = proj.expressions[i].get();
        if (ExprHasSubquery(e)) {
          has_subq = true;
        }
        // Only demand child columns for outputs actually needed above this
        // projection (or when `preserve_all` is set, or when the expression is
        // volatile/faulting/subquery so its side effects cannot be dropped).
        // This allows views (`LogicalSubquery(LogicalProjection(Joins))`) to
        // shed unused joined tables cleanly.
        if (preserve_all || needed_above.contains(proj.bindings[i]) ||
            !ExprIsPureAndFaultFree(e)) {
          CollectReferencedBindings(e, &child_needed);
        }
      }
      for (size_t i = n; i < proj.expressions.size(); ++i) {
        CollectReferencedBindings(proj.expressions[i].get(), &child_needed);
        if (ExprHasSubquery(proj.expressions[i].get())) {
          has_subq = true;
        }
      }

      if (!proj.children.empty() && proj.children[0] != nullptr) {
        BindingReplacementMap child_subs;
        proj.children[0] = RewriteNode(
            std::move(proj.children[0]), child_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/has_subq, /*preserve_all=*/has_subq,
            /*parent_requires_positional_order=*/false, ctx, cte_props,
            &child_subs, changed);
        ApplyBindingReplacementsToNode(&proj, child_subs);

        // If an unreferenced pure output expression referenced a binding from
        // an eliminated join child, replace that unused slot with a typed NULL
        // constant so positional `(schema, bindings)` remain valid until Stage
        // 4 `ColumnPruning` strips unused derived-table columns.
        const BindingSet live_child_bindings(proj.children[0]->bindings.begin(),
                                             proj.children[0]->bindings.end());
        for (size_t i = 0; i < n && i < proj.schema.size(); ++i) {
          if (preserve_all || needed_above.contains(proj.bindings[i]) ||
              !ExprIsPureAndFaultFree(proj.expressions[i].get())) {
            continue;
          }
          BindingSet refs;
          CollectReferencedBindings(proj.expressions[i].get(), &refs);
          bool dangling = false;
          for (const ColumnBinding& r : refs) {
            if (!live_child_bindings.contains(r)) {
              dangling = true;
              break;
            }
          }
          if (dangling) {
            proj.expressions[i] = std::make_unique<BoundConstantExpr>(
                Value::Null(proj.schema[i].type));
            if (changed != nullptr) {
              *changed = true;
            }
          }
        }
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      auto& filt = static_cast<LogicalFilter&>(*node);
      BindingSet child_needed = needed_above;
      CollectReferencedBindings(filt.predicate.get(), &child_needed);
      const bool has_subq = ExprHasSubquery(filt.predicate.get());

      if (!filt.children.empty() && filt.children[0] != nullptr) {
        BindingReplacementMap child_subs;
        filt.children[0] = RewriteNode(
            std::move(filt.children[0]), child_needed, non_substitutable,
            block_all_substitutions || has_subq, preserve_all || has_subq,
            parent_requires_positional_order, ctx, cte_props, &child_subs,
            changed);
        ApplyBindingReplacementsToNode(&filt, child_subs);
        filt.schema = filt.children[0]->schema;
        filt.bindings = filt.children[0]->bindings;
        for (auto& [k, v] : child_subs) {
          out_subs->emplace(k, std::move(v));
        }
      }
      const LogicalPlanNode* orig_ptr = node.get();
      auto out = TryPruneFilterOverGetByCheckConstraints(std::move(node), ctx);
      if (out.get() != orig_ptr && changed != nullptr) {
        *changed = true;
      }
      return out;
    }

    case LogicalPlanKind::SORT:
    case LogicalPlanKind::LIMIT: {
      BindingSet child_needed = needed_above;
      bool has_subq = false;
      ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprHasSubquery(&expr)) {
          has_subq = true;
        }
      });

      if (!node->children.empty() && node->children[0] != nullptr) {
        BindingReplacementMap child_subs;
        node->children[0] = RewriteNode(
            std::move(node->children[0]), child_needed, non_substitutable,
            block_all_substitutions || has_subq, preserve_all || has_subq,
            parent_requires_positional_order, ctx, cte_props, &child_subs,
            changed);
        ApplyBindingReplacementsToNode(node.get(), child_subs);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
        for (auto& [k, v] : child_subs) {
          out_subs->emplace(k, std::move(v));
        }
      }
      return node;
    }

    case LogicalPlanKind::GAPFILL: {
      auto& gf = static_cast<LogicalGapfill&>(*node);
      BindingSet child_needed = needed_above;
      child_needed.insert(gf.bucket_binding);
      for (const ColumnBinding& gb : gf.group_key_bindings) {
        child_needed.insert(gb);
      }
      bool has_subq = false;
      ForEachLogicalNodeExpr(gf, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprHasSubquery(&expr)) {
          has_subq = true;
        }
      });

      if (!gf.children.empty() && gf.children[0] != nullptr) {
        const size_t old_child_cols = gf.children[0]->bindings.size();
        std::vector<ColumnSchema> fill_schemas;
        std::vector<ColumnBinding> fill_bindings;
        if (gf.schema.size() >= old_child_cols &&
            gf.bindings.size() >= old_child_cols) {
          fill_schemas.assign(
              gf.schema.begin() + static_cast<std::ptrdiff_t>(old_child_cols),
              gf.schema.end());
          fill_bindings.assign(
              gf.bindings.begin() + static_cast<std::ptrdiff_t>(old_child_cols),
              gf.bindings.end());
        }
        BindingReplacementMap child_subs;
        gf.children[0] = RewriteNode(
            std::move(gf.children[0]), child_needed, non_substitutable,
            /*block_all_substitutions=*/true, preserve_all || has_subq,
            /*parent_requires_positional_order=*/false, ctx, cte_props,
            &child_subs, changed);
        ApplyBindingReplacementsToNode(&gf, child_subs);
        gf.schema = gf.children[0]->schema;
        gf.bindings = gf.children[0]->bindings;
        gf.schema.insert(gf.schema.end(), fill_schemas.begin(),
                         fill_schemas.end());
        gf.bindings.insert(gf.bindings.end(), fill_bindings.begin(),
                           fill_bindings.end());
      }
      return node;
    }

    case LogicalPlanKind::WINDOW:
    case LogicalPlanKind::PARTITIONED_TOP_N: {
      LogicalPlanNode& win = *node;
      BindingSet child_needed = needed_above;
      bool has_subq = false;
      ForEachLogicalNodeExpr(win, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprHasSubquery(&expr)) {
          has_subq = true;
        }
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

        BindingReplacementMap child_subs;
        win.children[0] = RewriteNode(
            std::move(win.children[0]), child_needed, non_substitutable,
            block_all_substitutions || has_subq, preserve_all || has_subq,
            /*parent_requires_positional_order=*/false, ctx, cte_props,
            &child_subs, changed);
        ApplyBindingReplacementsToNode(&win, child_subs);

        win.schema = win.children[0]->schema;
        win.bindings = win.children[0]->bindings;
        win.schema.insert(win.schema.end(), win_schemas.begin(),
                          win_schemas.end());
        win.bindings.insert(win.bindings.end(), win_bindings.begin(),
                            win_bindings.end());
        for (auto& [k, v] : child_subs) {
          out_subs->emplace(k, std::move(v));
        }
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
        BindingReplacementMap child_subs;
        sub.children[0] = RewriteNode(
            std::move(sub.children[0]), child_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/false, preserve_all,
            /*parent_requires_positional_order=*/true, ctx, cte_props,
            &child_subs, changed);
      }
      return node;
    }

    case LogicalPlanKind::DISTINCT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        BindingSet child_needed(node->bindings.begin(), node->bindings.end());
        BindingReplacementMap child_subs;
        node->children[0] =
            RewriteNode(std::move(node->children[0]), child_needed,
                        /*non_substitutable=*/{},
                        /*block_all_substitutions=*/true, /*preserve_all=*/true,
                        /*parent_requires_positional_order=*/true, ctx,
                        cte_props, &child_subs, changed);
        node->schema = node->children[0]->schema;
        node->bindings = node->children[0]->bindings;
      }
      const LogicalPlanNode* orig_ptr = node.get();
      auto out =
          TryEliminateRedundantDistinct(std::move(node), ctx, *cte_props);
      if (out.get() != orig_ptr && changed != nullptr) {
        *changed = true;
      }
      return out;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      BindingSet child_needed;
      bool has_subq = false;
      ForEachLogicalNodeExpr(agg, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprHasSubquery(&expr)) {
          has_subq = true;
        }
      });

      if (!agg.children.empty() && agg.children[0] != nullptr) {
        BindingReplacementMap child_subs;
        agg.children[0] = RewriteNode(
            std::move(agg.children[0]), child_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/has_subq, /*preserve_all=*/has_subq,
            /*parent_requires_positional_order=*/false, ctx, cte_props,
            &child_subs, changed);
        ApplyBindingReplacementsToNode(&agg, child_subs);
      }
      const LogicalPlanNode* orig_ptr = node.get();
      const size_t orig_gb_size = agg.group_by.size();
      auto out = TryPruneGroupByFunctionalDeps(
          std::move(node), needed_above, preserve_all,
          parent_requires_positional_order, ctx, *cte_props);
      if (changed != nullptr &&
          (out.get() != orig_ptr ||
           (out != nullptr && out->kind == LogicalPlanKind::AGGREGATE &&
            static_cast<const LogicalAggregate&>(*out).group_by.size() !=
                orig_gb_size))) {
        *changed = true;
      }
      return out;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      BindingSet child_needed = needed_above;
      bool has_subq = false;
      ForEachLogicalNodeExpr(join, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprHasSubquery(&expr)) {
          has_subq = true;
        }
      });

      BindingReplacementMap child_subs;
      for (auto& ch : join.children) {
        if (ch != nullptr) {
          ch = RewriteNode(std::move(ch), child_needed, non_substitutable,
                           block_all_substitutions || has_subq,
                           preserve_all || has_subq,
                           /*parent_requires_positional_order=*/false, ctx,
                           cte_props, &child_subs, changed);
        }
      }
      ApplyBindingReplacementsToNode(&join, child_subs);

      if (join.children.size() >= 2 && join.children[0] != nullptr &&
          join.children[1] != nullptr) {
        join.schema = LogicalJoin::JoinOutputSchema(
            join.join_type, join.children[0]->schema, join.children[1]->schema,
            join.mark_col_name);
        join.bindings = LogicalJoin::JoinOutputBindings(
            join.join_type, join.children[0]->bindings,
            join.children[1]->bindings, join.mark_binding);
      }

      // Attempt Rewrite 1 (`LEFT` / `RIGHT` elimination) and Rewrite 2
      // (`FK + NOT NULL` `INNER` elimination) after children have been
      // simplified.
      const LogicalPlanNode* orig_ptr = node.get();
      BindingReplacementMap self_subs;
      std::unique_ptr<LogicalPlanNode> out = TryEliminateOuterJoin(
          std::move(node), needed_above, preserve_all,
          parent_requires_positional_order, ctx, *cte_props);
      if (out != nullptr && out->kind == LogicalPlanKind::JOIN) {
        out = TryEliminateFkInnerJoin(
            std::move(out), needed_above, non_substitutable,
            block_all_substitutions, preserve_all,
            parent_requires_positional_order, ctx, *cte_props, &self_subs);
      }
      if (out.get() != orig_ptr && changed != nullptr) {
        *changed = true;
      }

      // Compose transitive substitutions: if `child_subs` mapped `a -> b` and
      // `self_subs` mapped `b -> c`, resolve `a -> c`.
      for (auto& [old_b, rep] : child_subs) {
        if (const auto it = self_subs.find(rep.target_binding);
            it != self_subs.end()) {
          rep = it->second;
        }
        out_subs->emplace(old_b, std::move(rep));
      }
      for (auto& [old_b, rep] : self_subs) {
        out_subs->emplace(old_b, std::move(rep));
      }
      return out;
    }

    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(*node);
      BindingSet child_needed = needed_above;
      BindingSet child_non_sub = non_substitutable;
      bool has_subq = false;
      ForEachLogicalNodeExpr(dj, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
        if (ExprHasSubquery(&expr)) {
          has_subq = true;
        }
      });
      // `dj.correlated_bindings` are read by `dj.children[1]` via
      // `BoundOuterColRefExpr`: mark them needed AND non-substitutable so
      // join elimination never breaks `LATERAL` outer references.
      for (const ColumnBinding& cb : dj.correlated_bindings) {
        child_needed.insert(cb);
        child_non_sub.insert(cb);
      }

      if (dj.children.size() >= 2) {
        BindingReplacementMap child_subs;
        if (dj.children[0] != nullptr) {
          dj.children[0] = RewriteNode(
              std::move(dj.children[0]), child_needed, child_non_sub,
              block_all_substitutions || has_subq, preserve_all || has_subq,
              /*parent_requires_positional_order=*/false, ctx, cte_props,
              &child_subs, changed);
        }
        if (dj.children[1] != nullptr) {
          BindingReplacementMap rhs_subs;
          dj.children[1] = RewriteNode(
              std::move(dj.children[1]), child_needed, child_non_sub,
              /*block_all_substitutions=*/true, /*preserve_all=*/true,
              /*parent_requires_positional_order=*/false, ctx, cte_props,
              &rhs_subs, changed);
        }
        ApplyBindingReplacementsToNode(&dj, child_subs);
        if (dj.children[0] != nullptr && dj.children[1] != nullptr) {
          dj.schema = LogicalJoin::JoinOutputSchema(
              dj.join_type, dj.children[0]->schema, dj.children[1]->schema,
              dj.mark_col_name);
          dj.bindings = LogicalJoin::JoinOutputBindings(
              dj.join_type, dj.children[0]->bindings, dj.children[1]->bindings,
              dj.mark_binding);
        }
        for (auto& [k, v] : child_subs) {
          out_subs->emplace(k, std::move(v));
        }
      }
      return node;
    }

    case LogicalPlanKind::CTE_ANCHOR: {
      auto& anc = static_cast<LogicalCteAnchor&>(*node);
      if (anc.children.size() >= 2 && anc.children[0] != nullptr &&
          anc.children[1] != nullptr) {
        ankerl::unordered_dense::set<size_t> prod_needed_pos;
        const bool body_has_subq =
            SubtreeHasSubqueryExpr(anc.children[1].get());
        CollectCteConsumerNeededPositions(
            anc.children[1].get(), anc.cte_id, needed_above,
            preserve_all || body_has_subq, &prod_needed_pos);

        BindingSet prod_needed;
        for (size_t pos : prod_needed_pos) {
          if (pos < anc.children[0]->bindings.size()) {
            prod_needed.insert(anc.children[0]->bindings[pos]);
          }
        }

        BindingReplacementMap prod_subs;
        anc.children[0] = RewriteNode(std::move(anc.children[0]), prod_needed,
                                      /*non_substitutable=*/{},
                                      /*block_all_substitutions=*/body_has_subq,
                                      preserve_all || body_has_subq,
                                      /*parent_requires_positional_order=*/true,
                                      ctx, cte_props, &prod_subs, changed);

        auto prev_it = cte_props->cte_producers.find(anc.cte_id);
        std::optional<CteProducerProperties> saved_prev;
        if (prev_it != cte_props->cte_producers.end()) {
          saved_prev = prev_it->second;
        }

        LogicalPropertyDeriver prod_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                            cte_props,
                                            SelectivityConfigFrom(ctx.config));
        cte_props->cte_producers[anc.cte_id] = CteProducerProperties{
            prod_deriver.Derive(*anc.children[0]), anc.children[0]->bindings};

        anc.children[1] =
            RewriteNode(std::move(anc.children[1]), needed_above,
                        non_substitutable, block_all_substitutions,
                        preserve_all, parent_requires_positional_order, ctx,
                        cte_props, out_subs, changed);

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
        BindingReplacementMap dummy_subs;
        ru.children[0] = RewriteNode(
            std::move(ru.children[0]), base_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/true, /*preserve_all=*/true,
            /*parent_requires_positional_order=*/true, ctx, cte_props,
            &dummy_subs, changed);

        auto prev_it = cte_props->work_table_producers.find(ru.cte_id);
        std::optional<CteProducerProperties> saved_prev;
        if (prev_it != cte_props->work_table_producers.end()) {
          saved_prev = prev_it->second;
        }

        LogicalPropertyDeriver base_deriver(ctx.catalog, ctx.snapshot_read_ts,
                                            cte_props,
                                            SelectivityConfigFrom(ctx.config));
        LogicalProperties wt_props = base_deriver.Derive(*ru.children[0]);
        wt_props.unique_keys.clear();
        wt_props.functional_dependencies.clear();
        wt_props.max_one_row = false;
        cte_props->work_table_producers[ru.cte_id] = CteProducerProperties{
            std::move(wt_props), ru.children[0]->bindings};

        BindingSet rec_needed(ru.children[1]->bindings.begin(),
                              ru.children[1]->bindings.end());
        ru.children[1] = RewriteNode(
            std::move(ru.children[1]), rec_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/true, /*preserve_all=*/true,
            /*parent_requires_positional_order=*/true, ctx, cte_props,
            &dummy_subs, changed);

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
          BindingReplacementMap dummy_subs;
          ch = RewriteNode(std::move(ch), ch_needed, /*non_substitutable=*/{},
                           /*block_all_substitutions=*/true,
                           /*preserve_all=*/true,
                           /*parent_requires_positional_order=*/true, ctx,
                           cte_props, &dummy_subs, changed);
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
        BindingReplacementMap dummy_subs;
        lr.children[0] = RewriteNode(
            std::move(lr.children[0]), child_needed, /*non_substitutable=*/{},
            /*block_all_substitutions=*/true, /*preserve_all=*/true,
            parent_requires_positional_order, ctx, cte_props, &dummy_subs,
            changed);
        lr.schema = lr.children[0]->schema;
        lr.bindings = lr.children[0]->bindings;
      }
      return node;
    }

    case LogicalPlanKind::UPDATE: {
      auto& upd = static_cast<LogicalUpdate&>(*node);
      if (upd.children.empty() || upd.children[0] == nullptr ||
          upd.table == nullptr) {
        return node;
      }

      const size_t user_cols = upd.table->has_hidden_rowid
                                   ? (upd.table->columns.size() - 1)
                                   : upd.table->columns.size();

      // Target table columns (including hidden `_rowid`) are always needed and
      // never eliminable/substitutable.
      BindingSet child_needed;
      BindingSet child_non_sub;
      for (size_t c = 0; c < upd.table->columns.size(); ++c) {
        const ColumnBinding tb{upd.table_index, static_cast<uint32_t>(c)};
        child_needed.insert(tb);
        child_non_sub.insert(tb);
      }

      // Collect bindings referenced by `SET` assignments and EPQ `WHERE`.
      bool has_subq = ExprHasSubquery(upd.where_predicate.get());
      CollectReferencedBindings(upd.where_predicate.get(), &child_needed);
      for (const BoundUpdateAssignment& a : upd.assignments) {
        CollectReferencedBindings(a.value.get(), &child_needed);
        if (ExprHasSubquery(a.value.get())) {
          has_subq = true;
        }
      }

      // For `UPDATE ... FROM ... RETURNING`: `PhysicalUpdate` emits post-`SET`
      // `new_row` for `[0..user_cols)` while `extra_returning_bindings`
      // (`bindings[user_cols..]`) emits pre-update `FROM` rows. Therefore, any
      // `extra_returning_binding` referenced by `RETURNING` (`needed_above`)
      // MUST be marked both needed AND non-substitutable (blocking `p.id ->
      // c.pid` substitution into `RETURNING`!).
      if (upd.has_from_clause && upd.has_returning &&
          upd.bindings.size() > user_cols) {
        for (size_t i = user_cols; i < upd.bindings.size(); ++i) {
          if (needed_above.contains(upd.bindings[i])) {
            child_needed.insert(upd.bindings[i]);
            child_non_sub.insert(upd.bindings[i]);
          }
        }
      }

      BindingReplacementMap child_subs;
      upd.children[0] = RewriteNode(
          std::move(upd.children[0]), child_needed, child_non_sub,
          /*block_all_substitutions=*/has_subq, /*preserve_all=*/has_subq,
          /*parent_requires_positional_order=*/false, ctx, cte_props,
          &child_subs, changed);
      ApplyBindingReplacementsToNode(&upd, child_subs);

      // Compact `LogicalUpdate::bindings`/`schema` suffix (`[user_cols..]`) so
      // `PhysicalPlanner` never looks up an eliminated `FROM` binding in
      // `extra_returning_bindings`.
      if (upd.has_from_clause && upd.has_returning &&
          upd.bindings.size() > user_cols &&
          upd.schema.size() == upd.bindings.size()) {
        const BindingSet live_child_bindings(upd.children[0]->bindings.begin(),
                                             upd.children[0]->bindings.end());
        std::vector<ColumnSchema> new_schema(upd.schema.begin(),
                                             upd.schema.begin() + user_cols);
        std::vector<ColumnBinding> new_bindings(
            upd.bindings.begin(), upd.bindings.begin() + user_cols);
        for (size_t i = user_cols; i < upd.bindings.size(); ++i) {
          if (live_child_bindings.contains(upd.bindings[i])) {
            new_schema.push_back(upd.schema[i]);
            new_bindings.push_back(upd.bindings[i]);
          }
        }
        upd.schema = std::move(new_schema);
        upd.bindings = std::move(new_bindings);
      }
      return node;
    }

    case LogicalPlanKind::DELETE: {
      auto& del = static_cast<LogicalDelete&>(*node);
      if (del.children.empty() || del.children[0] == nullptr ||
          del.table == nullptr) {
        return node;
      }

      const size_t user_cols = del.table->has_hidden_rowid
                                   ? (del.table->columns.size() - 1)
                                   : del.table->columns.size();

      BindingSet child_needed;
      BindingSet child_non_sub;
      for (size_t c = 0; c < del.table->columns.size(); ++c) {
        const ColumnBinding tb{del.table_index, static_cast<uint32_t>(c)};
        child_needed.insert(tb);
        child_non_sub.insert(tb);
      }

      const bool has_subq = ExprHasSubquery(del.where_predicate.get());
      CollectReferencedBindings(del.where_predicate.get(), &child_needed);

      if (del.has_from_clause && del.has_returning &&
          del.bindings.size() > user_cols) {
        for (size_t i = user_cols; i < del.bindings.size(); ++i) {
          if (needed_above.contains(del.bindings[i])) {
            child_needed.insert(del.bindings[i]);
            child_non_sub.insert(del.bindings[i]);
          }
        }
      }

      BindingReplacementMap child_subs;
      del.children[0] = RewriteNode(
          std::move(del.children[0]), child_needed, child_non_sub,
          /*block_all_substitutions=*/has_subq, /*preserve_all=*/has_subq,
          /*parent_requires_positional_order=*/false, ctx, cte_props,
          &child_subs, changed);
      ApplyBindingReplacementsToNode(&del, child_subs);

      if (del.has_from_clause && del.has_returning &&
          del.bindings.size() > user_cols &&
          del.schema.size() == del.bindings.size()) {
        const BindingSet live_child_bindings(del.children[0]->bindings.begin(),
                                             del.children[0]->bindings.end());
        std::vector<ColumnSchema> new_schema(del.schema.begin(),
                                             del.schema.begin() + user_cols);
        std::vector<ColumnBinding> new_bindings(
            del.bindings.begin(), del.bindings.begin() + user_cols);
        for (size_t i = user_cols; i < del.bindings.size(); ++i) {
          if (live_child_bindings.contains(del.bindings[i])) {
            new_schema.push_back(del.schema[i]);
            new_bindings.push_back(del.bindings[i]);
          }
        }
        del.schema = std::move(new_schema);
        del.bindings = std::move(new_bindings);
      }
      return node;
    }

    case LogicalPlanKind::INSERT: {
      BindingSet child_needed = needed_above;
      ForEachLogicalNodeExpr(*node, [&](const BoundExpr& expr) {
        CollectReferencedBindings(&expr, &child_needed);
      });
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          BindingReplacementMap dummy_subs;
          ch =
              RewriteNode(std::move(ch), child_needed, /*non_substitutable=*/{},
                          /*block_all_substitutions=*/true,
                          /*preserve_all=*/true,
                          /*parent_requires_positional_order=*/true, ctx,
                          cte_props, &dummy_subs, changed);
        }
      }
      return node;
    }

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::JSON_TABLE:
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
  return ApplyConstraintRewritesInPlan(std::move(plan), ctx, nullptr);
}

std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed) {
  if (plan == nullptr) {
    return nullptr;
  }

  // Root query output requires all root bindings in exact positional order.
  BindingSet root_needed(plan->bindings.begin(), plan->bindings.end());
  CteLogicalPropertiesMap cte_props;
  BindingReplacementMap root_subs;
  return RewriteNode(std::move(plan), root_needed, /*non_substitutable=*/{},
                     /*block_all_substitutions=*/false, /*preserve_all=*/false,
                     /*parent_requires_positional_order=*/true, ctx, &cte_props,
                     &root_subs, changed);
}

}  // namespace rocksql
