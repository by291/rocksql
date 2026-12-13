// =============================================================================
// optimizer/rewrites/dependent_join_unnest.cpp — Dependent Join Unnesting &
//                                                ASOF LATERAL Pattern Extraction
// =============================================================================
//
// Implements:
//   - Phase B dependent-join elimination (`TryFastPathUnnest`,
//     `CanUnnestDependentJoin`, `UnnestDependentJoin`) covering Case 0
//     (uncorrelated), Case 1 (zero-domain fast path), and Case 2 (N-K pushdown).
//   - `ExtractAsOfLateralPattern` for lowering `LATERAL (... LIMIT 1)`
//     inequality queries into native `PhysicalAsOfJoin`.
// =============================================================================

#include "optimizer/rewrites/decorrelate_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "optimizer/analysis/correl_analysis.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/logical_planner.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace rocksql {
namespace optimizer_detail::decorr {

// Checks whether Case 1 (Zero-Domain Fast Path) can directly pull all depth-1
// correlated predicates out of `T2` into a single `LogicalJoin`.
[[nodiscard]] bool TryFastPathUnnest(
    std::unique_ptr<LogicalDependentJoin>& dj,
    std::unique_ptr<LogicalPlanNode>* out_plan) {
  LogicalPlanNode* cur = dj->children[1].get();
  if (cur == nullptr) {
    return false;
  }

  // Optionally peel `LogicalSubquery` and/or `LogicalProjection` at the top of
  // `T2`.
  LogicalSubquery* sub_node = nullptr;
  if (cur->kind == LogicalPlanKind::SUBQUERY && !cur->children.empty()) {
    sub_node = static_cast<LogicalSubquery*>(cur);
    cur = cur->children[0].get();
  }

  LogicalProjection* proj_node = nullptr;
  if (cur != nullptr && cur->kind == LogicalPlanKind::PROJECTION &&
      !cur->children.empty()) {
    proj_node = static_cast<LogicalProjection*>(cur);
    cur = cur->children[0].get();
  }

  // Peel one or more consecutive `LogicalFilter` nodes.
  std::vector<LogicalFilter*> filters;
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER &&
         !cur->children.empty()) {
    filters.push_back(static_cast<LogicalFilter*>(cur));
    cur = cur->children[0].get();
  }

  // Everything below the peeled filters MUST have zero depth-1 outer refs.
  if (cur == nullptr || PlanHasOuterRefAtDepth(cur, /*target_depth=*/1)) {
    return false;
  }

  const bool proj_has_d1 =
      (proj_node != nullptr) &&
      std::any_of(proj_node->expressions.begin(), proj_node->expressions.end(),
                  [](const std::unique_ptr<BoundExpr>& e) {
                    return ExprHasOuterRefAtDepth(e.get(), /*target_depth=*/1);
                  });

  const JoinType jt = dj->join_type;

  // Build `OuterBindingMap` mapping depth-1 refs directly to `T1` local
  // bindings.
  OuterBindingMap t1_map;
  t1_map.reserve(dj->children[0]->bindings.size());
  for (size_t i = 0; i < dj->children[0]->bindings.size(); ++i) {
    t1_map.emplace(dj->children[0]->bindings[i],
                   ColumnRefTemplate{dj->children[0]->bindings[i],
                                     dj->children[0]->schema[i].type,
                                     dj->children[0]->schema[i].name});
  }

  // Verify every depth-1 ref in `filters` (and `proj` if `INNER`/`CROSS`)
  // resolves in `T1`.
  auto all_d1_in_t1 = [&](const BoundExpr* expr) -> bool {
    bool ok = true;
    VisitOuterRefsInExpr(
        expr, /*depth_offset=*/0,
        [&](const BoundOuterColRefExpr& oref, uint32_t rel_depth) {
          if (rel_depth == 1 && !t1_map.contains(oref.binding)) {
            ok = false;
          }
        });
    return ok;
  };

  for (LogicalFilter* f : filters) {
    if (!all_d1_in_t1(f->predicate.get())) {
      return false;
    }
  }
  if (proj_has_d1) {
    // Only `INNER`/`CROSS` can safely re-apply a correlated projection above
    // the join; `LEFT`/`SINGLE` would break NULL-padding.
    if (jt != JoinType::INNER && jt != JoinType::CROSS) {
      return false;
    }
    for (const auto& e : proj_node->expressions) {
      if (!all_d1_in_t1(e.get())) {
        return false;
      }
    }
  }

  // Validate per-join-type projection handling BEFORE mutating `dj`:
  const bool drop_proj_for_exists =
      (jt == JoinType::SEMI || jt == JoinType::ANTI ||
       (jt == JoinType::MARK && !dj->mark_null_aware)) &&
      dj->condition == nullptr && dj->mark_test_expr == nullptr;

  const bool inline_single_proj_col =
      !drop_proj_for_exists &&
      (jt == JoinType::SEMI || (jt == JoinType::MARK && dj->mark_null_aware)) &&
      proj_node != nullptr && proj_node->expressions.size() == 1 &&
      !IsUnsafeToSubstituteExpr(proj_node->expressions[0].get()) &&
      !optimizer_detail::MayRaiseRuntimeError(proj_node->expressions[0].get());

  if ((jt == JoinType::SEMI || jt == JoinType::ANTI || jt == JoinType::MARK) &&
      proj_node != nullptr && !drop_proj_for_exists &&
      !inline_single_proj_col) {
    return false;
  }

  // For `LEFT`/`SINGLE`: keeping `proj_node` BELOW the join would evaluate
  // `proj_node->expressions` on every right-table row BEFORE correlated filters
  // (`pulled_pred`) run or even when `T1` is empty. Decline Case 1 when any
  // projection expression may fault so Case 2 evaluates `proj_node` ABOVE
  // `D JOIN base`.
  if ((jt == JoinType::LEFT || jt == JoinType::SINGLE) &&
      proj_node != nullptr) {
    for (const auto& e : proj_node->expressions) {
      if (optimizer_detail::MayRaiseRuntimeError(e.get())) {
        return false;
      }
    }
  }

  // For `EXISTS`/`NOT EXISTS`/`MARK(!mark_null_aware)`: ensure dropping
  // `proj_node` cannot suppress a runtime fault in `proj_node`.
  if (drop_proj_for_exists && proj_node != nullptr) {
    for (const auto& e : proj_node->expressions) {
      if (optimizer_detail::MayRaiseRuntimeError(e.get())) {
        return false;
      }
    }
  }

  // Partition filter conjuncts into pure-inner vs depth-1 correlated.
  std::vector<std::unique_ptr<BoundExpr>> pure_inner;
  std::vector<std::unique_ptr<BoundExpr>> pulled_corr;
  for (LogicalFilter* f : filters) {
    std::vector<std::unique_ptr<BoundExpr>> conjs;
    FlattenAndConjuncts(std::move(f->predicate), &conjs);
    for (auto& c : conjs) {
      if (c == nullptr) {
        continue;
      }
      if (ExprHasOuterRefAtDepth(c.get(), /*target_depth=*/1)) {
        pulled_corr.push_back(std::move(c));
      } else {
        pure_inner.push_back(std::move(c));
      }
    }
  }

  // Extract the unwrapped `base` plan (below all peeled filters).
  std::unique_ptr<LogicalPlanNode> base;
  if (!filters.empty()) {
    base = std::move(filters.back()->children[0]);
  } else if (proj_node != nullptr) {
    base = std::move(proj_node->children[0]);
  } else if (sub_node != nullptr) {
    base = std::move(sub_node->children[0]);
  } else {
    base = std::move(dj->children[1]);
  }

  // Rebuild pure-inner filter on `base` (if any) and decrement depth >= 2.
  if (!pure_inner.empty()) {
    base = std::make_unique<LogicalFilter>(
        CombineAndConjuncts(std::move(pure_inner)), std::move(base));
  }
  DecrementOuterDepthsInPlan(base.get(), /*min_depth=*/2);

  // Rewrite pulled correlated predicates (depth-1 -> T1 local, depth>=2 -= 1).
  for (auto& c : pulled_corr) {
    RewriteOuterRefsInExpr(c, t1_map, /*decrement_deeper=*/true);
  }
  std::unique_ptr<BoundExpr> pulled_pred =
      CombineAndConjuncts(std::move(pulled_corr));

  // Case 1A: `SEMI` / `ANTI` / `MARK` — `proj` dropped or single expr inlined.
  if (jt == JoinType::SEMI || jt == JoinType::ANTI || jt == JoinType::MARK) {
    if (inline_single_proj_col) {
      const ColumnBinding exposed_b = (sub_node != nullptr)
                                          ? sub_node->bindings[0]
                                          : proj_node->bindings[0];
      std::unique_ptr<BoundExpr> expr_clone =
          proj_node->expressions[0]->Clone();
      RewriteOuterRefsInExprImpl(expr_clone, /*target_depth=*/1,
                                 /*corr_map=*/nullptr,
                                 /*decrement_deeper=*/true);
      ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> sub_map;
      sub_map.emplace(exposed_b, expr_clone.get());
      if (dj->condition != nullptr) {
        dj->condition = optimizer_detail::SubstituteColumnBindings(
            std::move(dj->condition), sub_map);
      }
      if (dj->mark_test_expr != nullptr) {
        dj->mark_test_expr = optimizer_detail::SubstituteColumnBindings(
            std::move(dj->mark_test_expr), sub_map);
      }
    }

    auto full_cond =
        CombineTwoPredicates(std::move(pulled_pred), std::move(dj->condition));
    *out_plan = std::make_unique<LogicalJoin>(
        jt, std::move(full_cond), std::move(dj->children[0]), std::move(base),
        dj->mark_binding, std::move(dj->mark_col_name),
        std::move(dj->mark_test_expr), dj->mark_null_aware);
    return true;
  }

  // Case 1B: `INNER` / `CROSS` — re-apply `proj_node` above the join!
  if (jt == JoinType::INNER || jt == JoinType::CROSS) {
    const std::vector<ColumnSchema> t1_schema = dj->children[0]->schema;
    const std::vector<ColumnBinding> t1_bindings = dj->children[0]->bindings;
    const std::vector<ColumnSchema> t2_schema = dj->children[1]->schema;
    const std::vector<ColumnBinding> t2_bindings = dj->children[1]->bindings;

    if (proj_node == nullptr && sub_node == nullptr) {
      auto full_cond = CombineTwoPredicates(std::move(pulled_pred),
                                            std::move(dj->condition));
      const JoinType out_jt =
          (full_cond != nullptr) ? JoinType::INNER : JoinType::CROSS;
      *out_plan = std::make_unique<LogicalJoin>(out_jt, std::move(full_cond),
                                                std::move(dj->children[0]),
                                                std::move(base));
      return true;
    }

    const JoinType join_jt =
        (pulled_pred != nullptr) ? JoinType::INNER : JoinType::CROSS;
    std::unique_ptr<LogicalPlanNode> joined = std::make_unique<LogicalJoin>(
        join_jt, std::move(pulled_pred), std::move(dj->children[0]),
        std::move(base));

    std::vector<std::unique_ptr<BoundExpr>> out_exprs;
    std::vector<ColumnSchema> out_schema;
    std::vector<ColumnBinding> out_bindings;
    out_exprs.reserve(t1_bindings.size() + t2_bindings.size());
    out_schema.reserve(t1_schema.size() + t2_schema.size());
    out_bindings.reserve(t1_bindings.size() + t2_bindings.size());

    for (size_t i = 0; i < t1_bindings.size(); ++i) {
      out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
          t1_bindings[i], t1_schema[i].type, t1_schema[i].name));
      out_schema.push_back(t1_schema[i]);
      out_bindings.push_back(t1_bindings[i]);
    }

    if (proj_node != nullptr) {
      for (size_t i = 0; i < proj_node->expressions.size(); ++i) {
        RewriteOuterRefsInExpr(proj_node->expressions[i], t1_map,
                               /*decrement_deeper=*/true);
        out_exprs.push_back(std::move(proj_node->expressions[i]));
        out_schema.push_back(t2_schema[i]);
        out_bindings.push_back(t2_bindings[i]);
      }
    } else {
      // Only `sub_node` wrapped `base`: pass through `base` columns under
      // `sub_node`'s original bindings.
      const auto& base_bindings = joined->children[1]->bindings;
      const auto& base_schema = joined->children[1]->schema;
      for (size_t i = 0; i < base_bindings.size(); ++i) {
        out_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
            base_bindings[i], base_schema[i].type, base_schema[i].name));
        out_schema.push_back(t2_schema[i]);
        out_bindings.push_back(t2_bindings[i]);
      }
    }

    std::unique_ptr<LogicalPlanNode> result =
        std::make_unique<LogicalProjection>(
            std::move(out_exprs), std::move(out_schema), std::move(joined),
            AllocateTableIndex(), std::move(out_bindings));

    if (dj->condition != nullptr) {
      result = std::make_unique<LogicalFilter>(std::move(dj->condition),
                                               std::move(result));
    }

    *out_plan = std::move(result);
    return true;
  }

  // Case 1C: `LEFT` / `SINGLE` — keep `proj_node` (and `sub_node`) BELOW the
  // join so NULL-padding on unmatched rows is 100% preserved even for constant
  // or `COALESCE` projections! Widen `proj_node` with any inner columns needed
  // by `pulled_pred`, then strip those extra columns above the join.
  if (jt == JoinType::LEFT || jt == JoinType::SINGLE) {
    const JoinType final_jt =
        (jt == JoinType::SINGLE && IsGuaranteedAtMostOneRowPlan(base.get()))
            ? JoinType::LEFT
            : jt;

    if (proj_node == nullptr && sub_node == nullptr) {
      auto full_cond = CombineTwoPredicates(std::move(pulled_pred),
                                            std::move(dj->condition));
      *out_plan = std::make_unique<LogicalJoin>(final_jt, std::move(full_cond),
                                                std::move(dj->children[0]),
                                                std::move(base));
      return true;
    }

    // Collect `base` bindings referenced in `pulled_pred`.
    ankerl::unordered_dense::set<ColumnBinding> base_binding_set(
        base->bindings.begin(), base->bindings.end());
    ankerl::unordered_dense::map<ColumnBinding, ColumnSchema> base_schema_map;
    for (size_t i = 0; i < base->bindings.size(); ++i) {
      base_schema_map.emplace(base->bindings[i], base->schema[i]);
    }

    ankerl::unordered_dense::set<ColumnBinding> pulled_refs;
    CollectReferencedBindings(pulled_pred.get(), &pulled_refs);

    std::vector<ColumnBinding> needed_base_cols;
    for (const ColumnBinding& b : base->bindings) {
      if (pulled_refs.contains(b)) {
        needed_base_cols.push_back(b);
      }
    }

    const std::vector<ColumnSchema> t1_schema = dj->children[0]->schema;
    const std::vector<ColumnBinding> t1_bindings = dj->children[0]->bindings;
    const std::vector<ColumnSchema> orig_t2_schema = dj->children[1]->schema;
    const std::vector<ColumnBinding> orig_t2_bindings =
        dj->children[1]->bindings;

    ankerl::unordered_dense::map<ColumnBinding, ColumnRefTemplate> inner_remap;
    bool added_extra_cols = false;

    std::unique_ptr<LogicalPlanNode> right_below;
    if (proj_node != nullptr) {
      std::vector<std::unique_ptr<BoundExpr>> new_exprs;
      std::vector<ColumnSchema> new_schema = proj_node->schema;
      std::vector<ColumnBinding> new_bindings = proj_node->bindings;
      new_exprs.reserve(proj_node->expressions.size() +
                        needed_base_cols.size());

      // Check which `needed_base_cols` are already directly exposed by `proj`.
      ankerl::unordered_dense::map<ColumnBinding, size_t> direct_exposed_pos;
      for (size_t i = 0; i < proj_node->expressions.size(); ++i) {
        RewriteOuterRefsInExprImpl(proj_node->expressions[i],
                                   /*target_depth=*/1,
                                   /*corr_map=*/nullptr,
                                   /*decrement_deeper=*/true);
        if (proj_node->expressions[i] != nullptr &&
            proj_node->expressions[i]->kind == BoundExprKind::COLUMN_REF) {
          const auto& cr = static_cast<const BoundColumnRefExpr&>(
              *proj_node->expressions[i]);
          direct_exposed_pos.try_emplace(cr.binding, i);
        }
        new_exprs.push_back(std::move(proj_node->expressions[i]));
      }

      const uint64_t extra_tbl = AllocateTableIndex();
      uint32_t next_extra = 0;
      for (const ColumnBinding& b : needed_base_cols) {
        const auto pos_it = direct_exposed_pos.find(b);
        if (pos_it != direct_exposed_pos.end()) {
          const size_t idx = pos_it->second;
          const ColumnBinding exposed_b = (sub_node != nullptr)
                                              ? sub_node->bindings[idx]
                                              : proj_node->bindings[idx];
          const ColumnSchema& exposed_s = (sub_node != nullptr)
                                              ? sub_node->schema[idx]
                                              : proj_node->schema[idx];
          inner_remap.emplace(
              b, ColumnRefTemplate{exposed_b, exposed_s.type, exposed_s.name});
        } else {
          const ColumnSchema& bs = base_schema_map.at(b);
          const ColumnBinding extra_b{extra_tbl, next_extra++};
          new_exprs.push_back(
              std::make_unique<BoundColumnRefExpr>(b, bs.type, bs.name));
          new_schema.push_back(bs);
          new_bindings.push_back(extra_b);
          inner_remap.emplace(b, ColumnRefTemplate{extra_b, bs.type, bs.name});
          added_extra_cols = true;
        }
      }

      right_below = std::make_unique<LogicalProjection>(
          std::move(new_exprs), std::move(new_schema), std::move(base),
          proj_node->table_index, std::move(new_bindings));

      if (sub_node != nullptr) {
        std::vector<ColumnSchema> sub_schema = sub_node->schema;
        std::vector<ColumnBinding> sub_bindings = sub_node->bindings;
        for (size_t i = sub_node->bindings.size();
             i < right_below->bindings.size(); ++i) {
          sub_schema.push_back(right_below->schema[i]);
          sub_bindings.push_back(right_below->bindings[i]);
        }
        right_below = std::make_unique<LogicalSubquery>(
            std::move(sub_node->alias), std::move(sub_schema),
            std::move(right_below), sub_node->table_index,
            std::move(sub_bindings));
      }
    } else {
      // Only `sub_node` wrapped `base`: `sub_node->bindings[i]` aligns 1:1
      // with `base->bindings[i]`.
      for (size_t i = 0; i < base->bindings.size(); ++i) {
        inner_remap.emplace(
            base->bindings[i],
            ColumnRefTemplate{sub_node->bindings[i], sub_node->schema[i].type,
                              sub_node->schema[i].name});
      }
      right_below = std::make_unique<LogicalSubquery>(
          std::move(sub_node->alias), sub_node->schema, std::move(base),
          sub_node->table_index, sub_node->bindings);
    }

    RewriteLocalColumnRefs(pulled_pred, inner_remap);
    auto full_cond =
        CombineTwoPredicates(std::move(pulled_pred), std::move(dj->condition));

    std::unique_ptr<LogicalPlanNode> joined = std::make_unique<LogicalJoin>(
        final_jt, std::move(full_cond), std::move(dj->children[0]),
        std::move(right_below));

    if (added_extra_cols) {
      std::vector<ColumnSchema> keep_schema = t1_schema;
      keep_schema.insert(keep_schema.end(), orig_t2_schema.begin(),
                         orig_t2_schema.end());
      std::vector<ColumnBinding> keep_bindings = t1_bindings;
      keep_bindings.insert(keep_bindings.end(), orig_t2_bindings.begin(),
                           orig_t2_bindings.end());
      joined = MakeSelectBindingsProjection(std::move(joined), keep_schema,
                                            keep_bindings);
    }

    *out_plan = std::move(joined);
    return true;
  }

  return false;
}

// Checks whether a `LogicalDependentJoin(left, right)` can be eliminated
// without mutating `left` or `right` (used by Phase A so un-unnestable
// expression subqueries stay cleanly on `SubqueryExecutor`).
[[nodiscard]] bool CanUnnestDependentJoin(const LogicalDependentJoin& dj) {
  const LogicalPlanNode* t1 = dj.children[0].get();
  const LogicalPlanNode* t2 = dj.children[1].get();
  if (t1 == nullptr || t2 == nullptr) {
    return false;
  }

  const std::vector<ColumnBinding> corr =
      CollectOrderedOuterBindingsAtDepth(t2, /*target_depth=*/1);
  if (corr.empty()) {
    return true;
  }

  ankerl::unordered_dense::set<ColumnBinding> t1_set(t1->bindings.begin(),
                                                     t1->bindings.end());
  for (const ColumnBinding& b : corr) {
    if (!t1_set.contains(b)) {
      return false;
    }
  }

  if (CanPushDependentJoin(t2, /*widened_ctes=*/{})) {
    return true;
  }

  // Even if `t2` contains an operator outside `CanPushDependentJoin` below a
  // `LogicalFilter` (e.g. an uncorrelated `TableFunc`), Case 1 Fast Path can
  // still unnest it as long as correlation is restricted to top-level filters.
  const LogicalPlanNode* cur = t2;
  if (cur->kind == LogicalPlanKind::SUBQUERY && !cur->children.empty()) {
    cur = cur->children[0].get();
  }
  if (cur != nullptr && cur->kind == LogicalPlanKind::PROJECTION &&
      !cur->children.empty()) {
    const auto* proj = static_cast<const LogicalProjection*>(cur);
    const bool proj_has_d1 = std::any_of(
        proj->expressions.begin(), proj->expressions.end(),
        [](const std::unique_ptr<BoundExpr>& e) {
          return ExprHasOuterRefAtDepth(e.get(), /*target_depth=*/1);
        });
    if (proj_has_d1 && dj.join_type != JoinType::INNER &&
        dj.join_type != JoinType::CROSS) {
      return false;
    }
    cur = cur->children[0].get();
  }
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER &&
         !cur->children.empty()) {
    cur = cur->children[0].get();
  }
  return cur != nullptr && !PlanHasOuterRefAtDepth(cur, /*target_depth=*/1);
}

// Phase B entry point: eliminates `dj` into standard relational joins (and
// optional `LogicalCteAnchor` + domain `D`), or returns `dj` untouched when
// `!CanPushDependentJoin` (so un-unnestable `LATERAL` lowers to
// `PhysicalDependentJoinNode`).
std::unique_ptr<LogicalPlanNode> UnnestDependentJoin(
    std::unique_ptr<LogicalDependentJoin> dj) {
  if (dj == nullptr || dj->children.size() < 2 || dj->children[0] == nullptr ||
      dj->children[1] == nullptr) {
    return dj;
  }

  // Recompute exact depth-1 correlated bindings from `T2` after bottom-up
  // child decorrelation.
  const std::vector<ColumnBinding> corr =
      CollectOrderedOuterBindingsAtDepth(dj->children[1].get(),
                                         /*target_depth=*/1);
  dj->correlated_bindings = corr;

  // Case 0: Zero depth-1 references to `T1` -> direct `LogicalJoin`.
  if (corr.empty()) {
    DecrementOuterDepthsInPlan(dj->children[1].get(), /*min_depth=*/2);

    JoinType final_jt = dj->join_type;
    if (final_jt == JoinType::SINGLE &&
        IsGuaranteedAtMostOneRowPlan(dj->children[1].get())) {
      final_jt = JoinType::LEFT;
    } else if (final_jt == JoinType::INNER && dj->condition == nullptr) {
      final_jt = JoinType::CROSS;
    }

    return std::make_unique<LogicalJoin>(
        final_jt, std::move(dj->condition), std::move(dj->children[0]),
        std::move(dj->children[1]), dj->mark_binding,
        std::move(dj->mark_col_name), std::move(dj->mark_test_expr),
        dj->mark_null_aware);
  }

  // Verify every depth-1 correlation binding exists in `T1->bindings`.
  ankerl::unordered_dense::map<ColumnBinding, size_t> t1_pos;
  t1_pos.reserve(dj->children[0]->bindings.size());
  for (size_t i = 0; i < dj->children[0]->bindings.size(); ++i) {
    t1_pos.emplace(dj->children[0]->bindings[i], i);
  }
  std::vector<size_t> corr_positions;
  std::vector<ColumnSchema> corr_schemas;
  corr_positions.reserve(corr.size());
  corr_schemas.reserve(corr.size());
  for (const ColumnBinding& b : corr) {
    const auto it = t1_pos.find(b);
    if (it == t1_pos.end()) {
      return dj;
    }
    corr_positions.push_back(it->second);
    corr_schemas.push_back(dj->children[0]->schema[it->second]);
  }

  // Case 1: Zero-Domain Fast Path (filter-only correlation).
  std::unique_ptr<LogicalPlanNode> fast_out;
  if (TryFastPathUnnest(dj, &fast_out)) {
    return fast_out;
  }

  // Case 1.5: Canonical PostgreSQL As-Of `LATERAL ... LIMIT 1`.
  // Keep `LogicalDependentJoin` intact (avoiding quadratic Neumann-Kemper
  // domain cross-product materialization) so `PredicatePushdown`,
  // `ColumnPruning`, and `PhysicalOptimizer::TryLowerAsOfJoin` lower it into
  // streaming O(1)-RAM `PhysicalAsOfJoinNode`.
  if (optimizer_detail::ExtractAsOfLateralPattern(*dj).has_value()) {
    return dj;
  }

  // Case 2: General Neumann-Kemper Domain Unnesting (`D = DISTINCT(corr)`).
  if (!CanPushDependentJoin(dj->children[1].get(), /*widened_ctes=*/{})) {
    // Keep as `LogicalDependentJoin` -> lowers to `PhysicalDependentJoinNode`.
    return dj;
  }

  const bool t2_at_most_one_row =
      IsGuaranteedAtMostOneRowPlan(dj->children[1].get());

  const uint64_t outer_cte_id = AllocateCteId();
  const std::string outer_cte_name =
      "__decorr_outer_" + std::to_string(outer_cte_id);

  const std::vector<ColumnSchema> t1_schema = dj->children[0]->schema;
  const std::vector<ColumnBinding> t1_bindings = dj->children[0]->bindings;
  const std::vector<ColumnSchema> t2_orig_schema = dj->children[1]->schema;
  const std::vector<ColumnBinding> t2_orig_bindings = dj->children[1]->bindings;

  auto outer_scan = std::make_unique<LogicalCteScan>(
      outer_cte_id, outer_cte_name, outer_cte_name, t1_schema,
      AllocateTableIndex(), t1_bindings);

  DomainFactory make_domain = [outer_cte_id, outer_cte_name, t1_schema,
                               corr_positions, corr_schemas]() -> DomainPlan {
    const uint64_t scan_tbl = AllocateTableIndex();
    auto cte_scan = std::make_unique<LogicalCteScan>(
        outer_cte_id, outer_cte_name, outer_cte_name, t1_schema, scan_tbl);

    std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
    proj_exprs.reserve(corr_positions.size());
    for (size_t i = 0; i < corr_positions.size(); ++i) {
      const size_t pos = corr_positions[i];
      proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
          ColumnBinding{scan_tbl, static_cast<uint32_t>(pos)},
          t1_schema[pos].type, t1_schema[pos].name));
    }

    auto proj = std::make_unique<LogicalProjection>(
        std::move(proj_exprs), corr_schemas, std::move(cte_scan),
        AllocateTableIndex());
    auto dist = std::make_unique<LogicalDistinct>(std::move(proj));
    std::vector<ColumnBinding> d_bindings = dist->bindings;
    return DomainPlan{std::move(dist), corr_schemas, std::move(d_bindings)};
  };

  PushedPlan pushed_t2 = PushDependentJoin(std::move(dj->children[1]),
                                           make_domain, corr, corr_schemas,
                                           /*cte_domains=*/{});

  auto equi_cond = BuildNotDistinctJoinCondition(
      corr, corr_schemas, pushed_t2.d_bindings, pushed_t2.d_schema);
  auto full_cond =
      CombineTwoPredicates(std::move(equi_cond), std::move(dj->condition));

  JoinType final_jt = dj->join_type;
  if (final_jt == JoinType::SINGLE && t2_at_most_one_row) {
    final_jt = JoinType::LEFT;
  } else if (final_jt == JoinType::CROSS) {
    final_jt = JoinType::INNER;
  }

  std::unique_ptr<LogicalPlanNode> consumer = std::make_unique<LogicalJoin>(
      final_jt, std::move(full_cond), std::move(outer_scan),
      std::move(pushed_t2.plan), dj->mark_binding, std::move(dj->mark_col_name),
      std::move(dj->mark_test_expr), dj->mark_null_aware);

  // Strip `d_bindings` for joins that expose right-side columns so output
  // schema & bindings match `LogicalDependentJoin` identically.
  if (final_jt == JoinType::INNER || final_jt == JoinType::LEFT ||
      final_jt == JoinType::SINGLE) {
    std::vector<ColumnSchema> keep_schema = t1_schema;
    keep_schema.insert(keep_schema.end(), t2_orig_schema.begin(),
                       t2_orig_schema.end());
    std::vector<ColumnBinding> keep_bindings = t1_bindings;
    keep_bindings.insert(keep_bindings.end(), t2_orig_bindings.begin(),
                         t2_orig_bindings.end());
    consumer = MakeSelectBindingsProjection(std::move(consumer), keep_schema,
                                            keep_bindings);
  }

  return std::make_unique<LogicalCteAnchor>(
      outer_cte_id, outer_cte_name, /*is_recursive=*/false,
      /*producer=*/std::move(dj->children[0]),
      /*consumer=*/std::move(consumer));
}

}  // namespace optimizer_detail::decorr

namespace optimizer_detail {
namespace {

bool IsAsOfOrderedType(TypeId id) noexcept {
  switch (id) {
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::TEXT:
    case TypeId::UUID:
      return true;
    default:
      return false;
  }
}

bool IsAsOfInequalityOp(BinaryOp op) noexcept {
  return op == BinaryOp::LT || op == BinaryOp::LTE || op == BinaryOp::GT ||
         op == BinaryOp::GTE;
}

BinaryOp FlipAsOfOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return op;
  }
}

bool IsConstTrueExpr(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return true;
  }
  if (expr->kind != BoundExprKind::CONSTANT) {
    return false;
  }
  const auto& lit = static_cast<const BoundConstantExpr&>(*expr);
  return !lit.value.IsNull() && lit.value.Type().id == TypeId::BOOLEAN &&
         lit.value.GetBool();
}

bool IsConstOneIntExpr(const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::CONSTANT) {
    return false;
  }
  const auto& lit = static_cast<const BoundConstantExpr&>(*expr);
  if (lit.value.IsNull()) {
    return false;
  }
  if (lit.value.Type().id == TypeId::INT4) {
    return lit.value.GetInt4() == 1;
  }
  if (lit.value.Type().id == TypeId::INT8) {
    return lit.value.GetInt8() == 1;
  }
  return false;
}

// Clones `expr` while substituting any `BoundColumnRefExpr` present in `subst`.
std::unique_ptr<BoundExpr> SubstituteProjectionBindings(
    const BoundExpr* expr,
    const ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*>&
        subst) {
  if (expr == nullptr) {
    return nullptr;
  }
  auto cloned = expr->Clone();
  if (subst.empty()) {
    return cloned;
  }
  TransformBoundExpr(cloned, [&](std::unique_ptr<BoundExpr>& slot) {
    if (slot != nullptr && slot->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*slot);
      if (const auto it = subst.find(ref.binding);
          it != subst.end() && it->second != nullptr) {
        slot = it->second->Clone();
        return VisitControl::SKIP_CHILDREN;
      }
    }
    return VisitControl::CONTINUE;
  });
  return cloned;
}

bool ExprContainsInnerColumnRef(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  bool found = false;
  VisitBoundExpr(*expr, [&](const BoundExpr& node) -> VisitControl {
    if (node.kind == BoundExprKind::COLUMN_REF) {
      found = true;
      return VisitControl::STOP;
    }
    return VisitControl::CONTINUE;
  });
  return found;
}

}  // namespace

std::optional<AsOfLateralPattern> ExtractAsOfLateralPattern(
    const LogicalDependentJoin& dj) {
  if (dj.join_type != JoinType::INNER && dj.join_type != JoinType::LEFT) {
    return std::nullopt;
  }
  if (dj.children.size() < 2 || dj.children[0] == nullptr ||
      dj.children[1] == nullptr) {
    return std::nullopt;
  }
  if (!IsConstTrueExpr(dj.condition.get())) {
    return std::nullopt;
  }

  // Build map of outer (left) column bindings for depth-1 rewriting.
  OuterBindingMap left_outer_map;
  left_outer_map.reserve(dj.children[0]->bindings.size());
  for (size_t i = 0; i < dj.children[0]->bindings.size(); ++i) {
    const ColumnBinding& b = dj.children[0]->bindings[i];
    const ColumnSchema& cs = dj.children[0]->schema[i];
    left_outer_map.emplace(b, ColumnRefTemplate{b, cs.type, cs.name});
  }

  // 1. Unwrap `LogicalSubquery* -> LogicalLimit(1, offset == null)`.
  const LogicalPlanNode* cur = dj.children[1].get();
  while (cur != nullptr && cur->kind == LogicalPlanKind::SUBQUERY) {
    if (cur->children.empty() || cur->children[0] == nullptr) {
      return std::nullopt;
    }
    cur = cur->children[0].get();
  }

  if (cur == nullptr || cur->kind != LogicalPlanKind::LIMIT) {
    return std::nullopt;
  }
  const auto& lim = static_cast<const LogicalLimit&>(*cur);
  if (!IsConstOneIntExpr(lim.limit.get()) || lim.offset != nullptr ||
      lim.children.empty() || lim.children[0] == nullptr) {
    return std::nullopt;
  }
  cur = lim.children[0].get();

  // 2. Optional `StripProjection` emitted by `BuildSelectPlan` between
  //    `LogicalLimit` and `LogicalSort` when `ORDER BY` references extra cols.
  const LogicalProjection* strip_proj = nullptr;
  if (cur->kind == LogicalPlanKind::PROJECTION) {
    strip_proj = static_cast<const LogicalProjection*>(cur);
    if (strip_proj->children.empty() || strip_proj->children[0] == nullptr) {
      return std::nullopt;
    }
    for (const auto& e : strip_proj->expressions) {
      if (e == nullptr || ExprHasOuterRefAtMinDepth(e.get(), 1) ||
          ExprHasVolatileOrSubquery(e.get())) {
        return std::nullopt;
      }
    }
    cur = strip_proj->children[0].get();
  }

  // 3. Require `LogicalSort` with non-empty `order_by` free of outer/volatile
  //    or subquery expressions.
  if (cur == nullptr || cur->kind != LogicalPlanKind::SORT) {
    return std::nullopt;
  }
  const auto& sort_node = static_cast<const LogicalSort&>(*cur);
  if (sort_node.order_by.empty() || sort_node.children.empty() ||
      sort_node.children[0] == nullptr) {
    return std::nullopt;
  }
  for (const BoundOrderByItem& ob : sort_node.order_by) {
    if (ob.expr == nullptr || ExprHasOuterRefAtMinDepth(ob.expr.get(), 1) ||
        ExprHasVolatileOrSubquery(ob.expr.get())) {
      return std::nullopt;
    }
  }
  cur = sort_node.children[0].get();

  // 4. Optional `InnerProjection` immediately below `LogicalSort`.
  const LogicalProjection* inner_proj = nullptr;
  ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*> inner_subst;
  if (cur->kind == LogicalPlanKind::PROJECTION) {
    inner_proj = static_cast<const LogicalProjection*>(cur);
    if (inner_proj->children.empty() || inner_proj->children[0] == nullptr) {
      return std::nullopt;
    }
    for (size_t i = 0; i < inner_proj->expressions.size(); ++i) {
      const BoundExpr* e = inner_proj->expressions[i].get();
      if (e == nullptr || ExprHasOuterRefAtMinDepth(e, 1) ||
          ExprHasVolatileOrSubquery(e)) {
        return std::nullopt;
      }
      if (i < inner_proj->bindings.size()) {
        inner_subst.emplace(inner_proj->bindings[i], e);
      }
    }
    cur = inner_proj->children[0].get();
  }

  // 5. Unwrap one or more stacked `LogicalFilter`s immediately below
  //    `Sort` / `InnerProjection` and collect all AND conjuncts.
  std::vector<const BoundExpr*> filter_conjuncts;
  while (cur != nullptr && cur->kind == LogicalPlanKind::FILTER) {
    const auto& flt = static_cast<const LogicalFilter&>(*cur);
    if (flt.children.empty() || flt.children[0] == nullptr) {
      return std::nullopt;
    }
    if (flt.predicate != nullptr) {
      CollectAndConjunctViews(flt.predicate.get(), &filter_conjuncts);
    }
    cur = flt.children[0].get();
  }

  if (cur == nullptr || filter_conjuncts.empty()) {
    return std::nullopt;
  }

  // Base RHS below the filters must have zero outer references at any depth
  // (`>= 1`), because `TryLowerAsOfJoin` lowers `base_rhs` directly without
  // pushing a `DelimJoin` frame onto `outer_slot_stack`.
  const LogicalPlanNode* base_rhs = cur;
  if (PlanHasOuterRefAtMinDepth(base_rhs, 1)) {
    return std::nullopt;
  }

  ankerl::unordered_dense::set<ColumnBinding> base_rhs_bindings(
      base_rhs->bindings.begin(), base_rhs->bindings.end());

  auto expr_uses_only_base_rhs = [&](const BoundExpr* expr) -> bool {
    if (expr == nullptr || ExprHasOuterRefAtMinDepth(expr, 1)) {
      return false;
    }
    ankerl::unordered_dense::set<ColumnBinding> refs;
    CollectReferencedBindings(expr, &refs);
    for (const ColumnBinding& b : refs) {
      if (!base_rhs_bindings.contains(b)) {
        return false;
      }
    }
    return !refs.empty();
  };

  auto expr_is_pure_depth1_outer = [&](const BoundExpr* expr) -> bool {
    if (expr == nullptr || !ExprHasOuterRefAtDepth(expr, 1) ||
        ExprHasOuterRefAtMinDepth(expr, 2) ||
        ExprContainsInnerColumnRef(expr)) {
      return false;
    }
    bool all_in_left = true;
    VisitOuterRefsInExpr(
        expr, 0, [&](const BoundOuterColRefExpr& oref, uint32_t rel_depth) {
          if (rel_depth != 1 || !left_outer_map.contains(oref.binding)) {
            all_in_left = false;
          }
        });
    return all_in_left;
  };

  // 6. Partition filter conjuncts into equi keys, exactly 1 As-Of inequality,
  //    and pure RHS-only filters.
  AsOfLateralPattern pat;
  pat.join_type = dj.join_type;
  pat.base_rhs = base_rhs;

  bool found_asof = false;
  for (const BoundExpr* c : filter_conjuncts) {
    if (c == nullptr) {
      continue;
    }
    if (!ExprHasOuterRefAtDepth(c, 1)) {
      // Pure RHS filters are hoisted below `Sort`/`PhysicalAsOfJoin` and
      // evaluated eagerly even when the left input is empty or fails join
      // predicates; reject volatile, subquery, or potentially faulting
      // expressions (permitting bare `$n` parameters).
      const uint32_t props = ComputeExprProperties(c);
      if (ExprHasOuterRefAtMinDepth(c, 2) ||
          HasAnyExprProp(props, kExprPropVolatile | kExprPropSubquery |
                                    kExprPropMayFaultCore)) {
        return std::nullopt;
      }
      pat.pure_rhs_filters.push_back(c->Clone());
      continue;
    }

    if (ExprHasVolatileOrSubquery(c) || c->kind != BoundExprKind::BINARY) {
      return std::nullopt;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
    if (bin.left == nullptr || bin.right == nullptr ||
        bin.left->return_type != bin.right->return_type) {
      return std::nullopt;
    }

    const BoundExpr* rhs_side = nullptr;
    const BoundExpr* outer_side = nullptr;
    BinaryOp norm_op = bin.op;

    if (expr_uses_only_base_rhs(bin.left.get()) &&
        expr_is_pure_depth1_outer(bin.right.get())) {
      rhs_side = bin.left.get();
      outer_side = bin.right.get();
      norm_op = bin.op;
    } else if (expr_is_pure_depth1_outer(bin.left.get()) &&
               expr_uses_only_base_rhs(bin.right.get())) {
      rhs_side = bin.right.get();
      outer_side = bin.left.get();
      norm_op = (bin.op == BinaryOp::EQ) ? BinaryOp::EQ : FlipAsOfOp(bin.op);
    } else {
      return std::nullopt;
    }

    auto rewritten_outer = outer_side->Clone();
    RewriteOuterRefsInExpr(rewritten_outer, left_outer_map,
                           /*decrement_deeper=*/false);

    if (norm_op == BinaryOp::EQ) {
      pat.left_equi_keys.push_back(std::move(rewritten_outer));
      pat.right_equi_keys.push_back(rhs_side->Clone());
    } else if (IsAsOfInequalityOp(norm_op) &&
               IsAsOfOrderedType(rhs_side->return_type.id)) {
      if (found_asof) {
        return std::nullopt;
      }
      found_asof = true;
      pat.asof_op = norm_op;
      pat.left_asof_key = std::move(rewritten_outer);
      pat.right_asof_key = rhs_side->Clone();
    } else {
      return std::nullopt;
    }
  }

  if (!found_asof) {
    return std::nullopt;
  }

  // 7. Resolve `LogicalSort::order_by` backward through `InnerProjection` and
  //    verify strict monotonicity between `asof_op` and `order_by[0]`:
  //      - `r.ts <= l.ts` or `r.ts < l.ts` (`preceding`)  => `ORDER BY r.ts DESC`
  //      - `r.ts >= l.ts` or `r.ts > l.ts` (`!preceding`) => `ORDER BY r.ts ASC`
  std::unique_ptr<BoundExpr> primary_sort_expr = SubstituteProjectionBindings(
      sort_node.order_by[0].expr.get(), inner_subst);
  if (primary_sort_expr == nullptr ||
      !BoundExprEquals(*primary_sort_expr, *pat.right_asof_key)) {
    return std::nullopt;
  }

  const bool preceding =
      (pat.asof_op == BinaryOp::LTE || pat.asof_op == BinaryOp::LT);
  if (preceding && !sort_node.order_by[0].is_desc) {
    return std::nullopt;
  }
  if (!preceding && sort_node.order_by[0].is_desc) {
    return std::nullopt;
  }

  for (size_t i = 1; i < sort_node.order_by.size(); ++i) {
    auto tie_expr = SubstituteProjectionBindings(
        sort_node.order_by[i].expr.get(), inner_subst);
    if (tie_expr == nullptr || ExprHasOuterRefAtMinDepth(tie_expr.get(), 1) ||
        ExprHasVolatileOrSubquery(tie_expr.get())) {
      return std::nullopt;
    }
    pat.right_tie_breakers.push_back(
        BoundOrderByItem{std::move(tie_expr), sort_node.order_by[i].is_desc,
                         sort_node.order_by[i].nulls_first});
  }

  // 8. Reconstruct final projected RHS output expressions over `base_rhs`.
  //    For `LEFT JOIN LATERAL`, any post-join `PhysicalProjectionNode` runs
  //    AFTER `PhysicalAsOfJoin` NULL-pads unmatched RHS slots; therefore every
  //    projected RHS expression MUST be a pure `BoundColumnRefExpr` (strictly
  //    null-preserving and fault-free on NULL). Non-column expressions such as
  //    constants (`1 AS v`), `COALESCE(q.px, -1)`, `q.px IS NULL`, or
  //    `10 / COALESCE(q.x, 0)` decline `PhysicalAsOfJoin` and fall back to
  //    standard decorrelation / `DependentJoin` for exact PG semantics.
  if (strip_proj != nullptr) {
    pat.needs_projection = true;
    pat.final_rhs_exprs.reserve(strip_proj->expressions.size());
    for (const auto& e : strip_proj->expressions) {
      auto resolved = SubstituteProjectionBindings(e.get(), inner_subst);
      if (resolved == nullptr) {
        return std::nullopt;
      }
      if (pat.join_type == JoinType::LEFT &&
          resolved->kind != BoundExprKind::COLUMN_REF) {
        return std::nullopt;
      }
      pat.final_rhs_exprs.push_back(std::move(resolved));
    }
  } else if (inner_proj != nullptr) {
    pat.needs_projection = true;
    pat.final_rhs_exprs.reserve(inner_proj->expressions.size());
    for (const auto& e : inner_proj->expressions) {
      if (pat.join_type == JoinType::LEFT &&
          (e == nullptr || e->kind != BoundExprKind::COLUMN_REF)) {
        return std::nullopt;
      }
      pat.final_rhs_exprs.push_back(e->Clone());
    }
  } else {
    pat.needs_projection = false;
  }

  return pat;
}

}  // namespace optimizer_detail

}  // namespace rocksql
