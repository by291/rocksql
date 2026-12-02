// =============================================================================
// optimizer/subquery_decorrelate.cpp — Subquery Decorrelation (SEMI / ANTI)
// =============================================================================
//
// Rewrites eligible top-level `LogicalFilter` conjuncts into left-preserving
// `LogicalJoin` (`JoinType::SEMI` and `JoinType::ANTI`) nodes before predicate
// pushdown and DP join ordering:
//
//   1. Uncorrelated `test_expr IN (SELECT y FROM inner)`:
//        -> `LogicalJoin(SEMI, left=current, right=inner_plan,
//                        cond=(test_expr = BoundColumnRef(left_cols)))`
//      Requires `test_expr` to reference at least one local column (keeping
//      constant `1 IN (...)` on the O(1) cached `SubqueryExecutor`) and have
//      no `BoundOuterColRefExpr` / nested `BoundSubqueryExpr`, with compatible
//      equalized types matching `inner_plan->schema[0].type`.
//
//   2. Correlated `EXISTS (SELECT ... FROM inner WHERE ...)` -> `JoinType::SEMI`
//      and `NOT EXISTS (SELECT ... FROM inner WHERE ...)` -> `JoinType::ANTI`:
//      Guarded strictly so ONLY 1-level correlated conjunctive predicates are
//      decorrelated:
//        - `inner.from_ref != nullptr`, `inner.where_expr != nullptr`
//        - NO `GROUP BY`, `aggregates`, `HAVING`, `LIMIT`, or `OFFSET`
//        - NO `BoundOuterColRefExpr` in `from_ref`, `select_list`, or `order_by`
//        - All correlated top-level `AND` conjuncts of `inner.where_expr` use
//          ONLY `outer_depth == 1` outer references (no `outer_depth > 1`, no
//          nested `BoundSubqueryExpr`), with at least one pure equi-conjunct
//          `outer_side = inner_side` so lowering produces `HashJoin [SEMI]` /
//          `HashJoin [ANTI]` (additional correlated conjuncts stay in
//          `LogicalJoin::condition` as residual predicates).
//        - Pure-inner conjuncts remain in `inner`'s filter (`right` child).
//
//   3. `NOT IN (SELECT ...)` (`BoundBoolExpr(NOT, BoundSubqueryExpr(IN_SUBQUERY))`)
//      is NEVER decorrelated into naive `ANTI` join, preserving exact SQL
//      three-valued NULL semantics (`x NOT IN (..., NULL)` -> 0 rows).
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <cstdint>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "planner/planner.hpp"

namespace rocksql {
namespace {

bool HasOuterRefInSelect(const BoundSelect& sel, uint32_t min_depth);

// Returns true if `expr` contains any `BoundOuterColRefExpr` referencing a
// scope at depth >= `min_depth` relative to `expr`'s own enclosing query.
bool HasOuterRef(const BoundExpr* expr, uint32_t min_depth) {
  if (expr == nullptr) {
    return false;
  }

  bool found = false;
  VisitBoundExpr(*expr, [&](const BoundExpr& node) -> bool {
    if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      if (static_cast<const BoundOuterColRefExpr&>(node).outer_depth >=
          min_depth) {
        found = true;
        return false;
      }
    } else if (node.kind == BoundExprKind::SUBQUERY) {
      // Nested expression subqueries increment correlation depth by 1.
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      if (sub.subquery != nullptr &&
          HasOuterRefInSelect(*sub.subquery, min_depth + 1)) {
        found = true;
        return false;
      }
    }
    return true;
  });
  return found;
}

bool HasOuterRefInSelect(const BoundSelect& sel, uint32_t min_depth) {
  bool found = false;
  VisitBoundSelectExprs(sel, [&](const BoundExpr& expr) -> bool {
    if (HasOuterRef(&expr, min_depth)) {
      found = true;
      return false;
    }
    return true;
  });
  return found;
}

// Checks every clause of `sel` EXCEPT its own top-level `where_expr` (though
// nested derived tables in `from_ref` still inspect their own `where_expr`).
bool HasOuterRefInSelectNonWhere(const BoundSelect& sel) {
  for (const auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->query != nullptr && HasOuterRefInSelect(*cte->query, 1)) {
      return true;
    }
    if (cte->anchor_query != nullptr &&
        HasOuterRefInSelect(*cte->anchor_query, 1)) {
      return true;
    }
    if (cte->recursive_query != nullptr &&
        HasOuterRefInSelect(*cte->recursive_query, 1)) {
      return true;
    }
    for (const BoundOrderByItem& ob : cte->recursive_order_by) {
      if (HasOuterRef(ob.expr.get(), 1)) {
        return true;
      }
    }
    if (HasOuterRef(cte->recursive_limit.get(), 1) ||
        HasOuterRef(cte->recursive_offset.get(), 1)) {
      return true;
    }
  }

  if (sel.set_left != nullptr && HasOuterRefInSelectNonWhere(*sel.set_left)) {
    return true;
  }
  if (sel.set_right != nullptr && HasOuterRefInSelectNonWhere(*sel.set_right)) {
    return true;
  }

  auto has_ref = [](const BoundExpr& expr) {
    return HasOuterRef(&expr, /*min_depth=*/1);
  };

  if (sel.from_ref != nullptr) {
    bool found = false;
    VisitBoundTableRefExprs(*sel.from_ref, [&](const BoundExpr& expr) -> bool {
      if (has_ref(expr)) {
        found = true;
        return false;
      }
      return true;
    });
    if (found) {
      return true;
    }
  }

  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      if (cell != nullptr && has_ref(*cell)) {
        return true;
      }
    }
  }
  for (const BoundSelectItem& item : sel.select_list) {
    if (item.expr != nullptr && has_ref(*item.expr)) {
      return true;
    }
  }
  for (const auto& gb : sel.group_by) {
    if (gb != nullptr && has_ref(*gb)) {
      return true;
    }
  }
  for (const auto& agg : sel.aggregates) {
    if (agg != nullptr && has_ref(*agg)) {
      return true;
    }
  }
  if (sel.having_expr != nullptr && has_ref(*sel.having_expr)) {
    return true;
  }
  for (const BoundOrderByItem& ob : sel.order_by) {
    if (ob.expr != nullptr && has_ref(*ob.expr)) {
      return true;
    }
  }
  return false;
}

bool ContainsSubqueryExpr(const BoundExpr* expr) {
  return expr != nullptr &&
         AnyBoundExpr(*expr, [](const BoundExpr& node) {
           return node.kind == BoundExprKind::SUBQUERY;
         });
}

struct CorrelatedExprInfo {
  bool has_inner_col = false;
  bool has_depth1_outer_ref = false;
  bool has_disallowed = false;
};

void InspectCorrelatedExpr(const BoundExpr* expr, CorrelatedExprInfo* info) {
  if (expr == nullptr || info->has_disallowed) {
    return;
  }

  VisitBoundExpr(*expr, [info](const BoundExpr& node) -> bool {
    if (node.kind == BoundExprKind::COLUMN_REF) {
      info->has_inner_col = true;
      return true;
    }

    if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(node);
      if (oref.outer_depth == 1) {
        info->has_depth1_outer_ref = true;
        return true;
      }
      info->has_disallowed = true;
      return false;
    }

    if (node.kind == BoundExprKind::SUBQUERY ||
        node.kind == BoundExprKind::AGGREGATE) {
      info->has_disallowed = true;
      return false;
    }

    return true;
  });
}

bool IsCorrelatedEquiConjunct(const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::BINARY) {
    return false;
  }
  const auto& bin = static_cast<const BoundBinaryExpr&>(*expr);
  if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
    return false;
  }

  if (bin.left->return_type != bin.right->return_type ||
      bin.left->return_type.id == TypeId::SQL_NULL ||
      bin.left->return_type.id == TypeId::INVALID) {
    return false;
  }

  CorrelatedExprInfo l_info;
  CorrelatedExprInfo r_info;
  InspectCorrelatedExpr(bin.left.get(), &l_info);
  InspectCorrelatedExpr(bin.right.get(), &r_info);
  if (l_info.has_disallowed || r_info.has_disallowed) {
    return false;
  }

  const bool l_pure_outer =
      !l_info.has_inner_col && l_info.has_depth1_outer_ref;
  const bool r_pure_inner =
      r_info.has_inner_col && !r_info.has_depth1_outer_ref;

  const bool l_pure_inner =
      l_info.has_inner_col && !l_info.has_depth1_outer_ref;
  const bool r_pure_outer =
      !r_info.has_inner_col && r_info.has_depth1_outer_ref;

  return (l_pure_outer && r_pure_inner) || (l_pure_inner && r_pure_outer);
}

// Rewrites depth-1 `BoundOuterColRefExpr(1, binding)` directly into a local
// `BoundColumnRefExpr(binding)` for the decorrelated `LogicalJoin::condition`.
// Inner `BoundColumnRefExpr` nodes already carry stable `ColumnBinding`s
// matching `right_plan->bindings`, so zero column-index shifting is required.
std::unique_ptr<BoundExpr> RewriteCorrelatedToJoinBindings(
    std::unique_ptr<BoundExpr> expr) {
  TransformBoundExpr(expr, [](std::unique_ptr<BoundExpr>& slot) {
    if (slot->kind == BoundExprKind::COLUMN_REF) {
      return VisitControl::SKIP_CHILDREN;
    }

    if (slot->kind == BoundExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*slot);
      slot = std::make_unique<BoundColumnRefExpr>(
          oref.binding, oref.return_type, oref.col_name);
      return VisitControl::SKIP_CHILDREN;
    }

    if (slot->kind == BoundExprKind::SUBQUERY) {
      return VisitControl::SKIP_CHILDREN;
    }

    return VisitControl::CONTINUE;
  });
  return expr;
}

bool TryDecorrelateUncorrelatedIn(std::unique_ptr<LogicalPlanNode>* current,
                                  BoundSubqueryExpr& sub) {
  if (sub.sub_kind != SubqueryKind::IN_SUBQUERY || sub.is_correlated ||
      !sub.outer_col_bindings.empty() || sub.test_expr == nullptr ||
      sub.subquery == nullptr || sub.subquery->select_list.size() != 1) {
    return false;
  }

  if (HasOuterRef(sub.test_expr.get(), /*min_depth=*/1) ||
      ContainsSubqueryExpr(sub.test_expr.get())) {
    return false;
  }

  std::unordered_set<ColumnBinding> test_bindings;
  CollectReferencedBindings(sub.test_expr.get(), &test_bindings);
  if (test_bindings.empty()) {
    return false;
  }

  const LogicalType lhs_type = sub.test_expr->return_type;
  if (lhs_type.id == TypeId::SQL_NULL || lhs_type.id == TypeId::INVALID) {
    return false;
  }

  auto plan_res = Planner::CreateLogicalPlan(*sub.subquery);
  if (!plan_res.ok()) {
    return false;
  }

  std::unique_ptr<LogicalPlanNode> right_plan = std::move(plan_res.value());
  if (right_plan == nullptr || right_plan->schema.size() != 1 ||
      right_plan->bindings.size() != 1 || !right_plan->bindings[0].IsValid() ||
      right_plan->schema[0].type != lhs_type) {
    return false;
  }

  // Match `Optimizer::Optimize` pass order: fold/simplify inner predicates
  // before recursively decorrelating nested subqueries in `right_plan`.
  right_plan = FoldConstantsAndSimplifyPlan(std::move(right_plan));
  right_plan = Optimizer::DecorrelateSubqueries(std::move(right_plan));

  // Reference the single output binding produced by `right_plan` directly —
  // `ColumnBinding` identity eliminates any dependence on `left_cols`.
  auto rhs_ref = std::make_unique<BoundColumnRefExpr>(
      right_plan->bindings[0], right_plan->schema[0].type,
      right_plan->schema[0].name);
  auto join_cond = std::make_unique<BoundBinaryExpr>(
      BinaryOp::EQ, LogicalType{TypeId::BOOLEAN}, std::move(sub.test_expr),
      std::move(rhs_ref));

  *current = std::make_unique<LogicalJoin>(JoinType::SEMI, std::move(join_cond),
                                           std::move(*current),
                                           std::move(right_plan));
  return true;
}

bool TryDecorrelateCorrelatedExists(std::unique_ptr<LogicalPlanNode>* current,
                                    BoundSubqueryExpr& sub,
                                    JoinType join_type) {
  if (sub.sub_kind != SubqueryKind::EXISTS || !sub.is_correlated ||
      sub.subquery == nullptr) {
    return false;
  }

  BoundSelect& inner = *sub.subquery;
  if (!inner.ctes.empty() || inner.set_op != ast::SetOpKind::NONE ||
      !inner.values_rows.empty() || inner.from_ref == nullptr ||
      inner.where_expr == nullptr || !inner.group_by.empty() ||
      !inner.grouping_sets.empty() || !inner.aggregates.empty() ||
      !inner.grouping_funcs.empty() || inner.having_expr != nullptr ||
      inner.limit != nullptr || inner.offset != nullptr) {
    return false;
  }

  if (HasOuterRefInSelectNonWhere(inner)) {
    return false;
  }

  std::vector<const BoundExpr*> where_views;
  CollectAndConjunctViews(inner.where_expr.get(), &where_views);

  std::vector<const BoundExpr*> pure_inner_views;
  std::vector<const BoundExpr*> correlated_views;
  size_t equi_count = 0;

  for (const BoundExpr* view : where_views) {
    if (view == nullptr) {
      continue;
    }
    if (!HasOuterRef(view, /*min_depth=*/1)) {
      pure_inner_views.push_back(view);
      continue;
    }

    CorrelatedExprInfo info;
    InspectCorrelatedExpr(view, &info);
    if (info.has_disallowed) {
      return false;
    }
    if (IsCorrelatedEquiConjunct(view)) {
      ++equi_count;
    }
    correlated_views.push_back(view);
  }

  // Require at least one pure equi-conjunct `outer_side = inner_side` so
  // `Planner` lowers cleanly to `HashJoin [SEMI]` / `HashJoin [ANTI]`.
  if (equi_count == 0 || correlated_views.empty()) {
    return false;
  }

  // Construct a stripped `BoundSelect` projecting a dummy constant over
  // `inner.from_ref` and `pure_inner_views`, then unwrap its top
  // `LogicalProjection` so `right_plan` emits the inner `FROM` schema directly
  // without introducing redundant projection nodes.
  BoundSelect stripped;
  stripped.table = inner.table;
  stripped.from_ref = std::move(inner.from_ref);

  if (!pure_inner_views.empty()) {
    std::vector<std::unique_ptr<BoundExpr>> pure_clones;
    pure_clones.reserve(pure_inner_views.size());
    for (const BoundExpr* v : pure_inner_views) {
      pure_clones.push_back(v->Clone());
    }
    stripped.where_expr = CombineAndConjuncts(std::move(pure_clones));
  }

  stripped.select_list.push_back(BoundSelectItem{
      "__exists", std::make_unique<BoundConstantExpr>(Value::MakeBool(true))});

  auto plan_res = Planner::CreateLogicalPlan(stripped);
  if (!plan_res.ok() || plan_res.value() == nullptr ||
      plan_res.value()->kind != LogicalPlanKind::PROJECTION ||
      plan_res.value()->children.empty() ||
      plan_res.value()->children[0] == nullptr) {
    inner.from_ref = std::move(stripped.from_ref);
    return false;
  }

  std::unique_ptr<LogicalPlanNode> right_plan =
      std::move(plan_res.value()->children[0]);
  // Match `Optimizer::Optimize` pass order: fold/simplify inner predicates
  // before recursively decorrelating nested subqueries in `right_plan`.
  right_plan = FoldConstantsAndSimplifyPlan(std::move(right_plan));
  right_plan = Optimizer::DecorrelateSubqueries(std::move(right_plan));

  std::vector<std::unique_ptr<BoundExpr>> join_conds;
  join_conds.reserve(correlated_views.size());
  for (const BoundExpr* cv : correlated_views) {
    join_conds.push_back(RewriteCorrelatedToJoinBindings(cv->Clone()));
  }

  *current = std::make_unique<LogicalJoin>(
      join_type, CombineAndConjuncts(std::move(join_conds)),
      std::move(*current), std::move(right_plan));
  return true;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> Optimizer::DecorrelateSubqueries(
    std::unique_ptr<LogicalPlanNode> plan) {
  if (plan == nullptr) {
    return nullptr;
  }

  for (auto& child : plan->children) {
    child = DecorrelateSubqueries(std::move(child));
  }

  if (plan->kind != LogicalPlanKind::FILTER) {
    return plan;
  }

  auto filter = std::unique_ptr<LogicalFilter>(
      static_cast<LogicalFilter*>(plan.release()));
  if (filter->children.empty() || filter->children[0] == nullptr ||
      filter->predicate == nullptr) {
    return filter;
  }

  std::vector<std::unique_ptr<BoundExpr>> conjuncts;
  FlattenAndConjuncts(std::move(filter->predicate), &conjuncts);

  std::unique_ptr<LogicalPlanNode> current = std::move(filter->children[0]);
  std::vector<std::unique_ptr<BoundExpr>> leftover;
  leftover.reserve(conjuncts.size());

  for (auto& conj : conjuncts) {
    if (conj == nullptr) {
      continue;
    }

    if (conj->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*conj);
      if (sub.sub_kind == SubqueryKind::IN_SUBQUERY &&
          TryDecorrelateUncorrelatedIn(&current, sub)) {
        continue;
      }
      if (sub.sub_kind == SubqueryKind::EXISTS &&
          TryDecorrelateCorrelatedExists(&current, sub, JoinType::SEMI)) {
        continue;
      }
    } else if (conj->kind == BoundExprKind::BOOL) {
      auto& b = static_cast<BoundBoolExpr&>(*conj);
      if (b.op == BoolOp::NOT && b.args.size() == 1 && b.args[0] != nullptr &&
          b.args[0]->kind == BoundExprKind::SUBQUERY) {
        auto& sub = static_cast<BoundSubqueryExpr&>(*b.args[0]);
        // Only decorrelate `NOT EXISTS` into `ANTI` join; leave `NOT IN` on
        // `SubqueryExecutor` so SQL 3-valued NULL logic is strictly preserved.
        if (sub.sub_kind == SubqueryKind::EXISTS &&
            TryDecorrelateCorrelatedExists(&current, sub, JoinType::ANTI)) {
          continue;
        }
      }
    }

    leftover.push_back(std::move(conj));
  }

  if (leftover.empty()) {
    return current;
  }

  return std::make_unique<LogicalFilter>(
      CombineAndConjuncts(std::move(leftover)), std::move(current));
}

}  // namespace rocksql
