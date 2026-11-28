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
#include <set>
#include <utility>
#include <vector>

#include "common/type.hpp"
#include "common/value.hpp"
#include "planner/planner.hpp"

namespace rocksql {
namespace {

bool HasOuterRefInTableRef(const BoundTableRef* ref, uint32_t min_depth);
bool HasOuterRefInSelect(const BoundSelect& sel, uint32_t min_depth,
                         bool include_where);

// Returns true if `expr` contains any `BoundOuterColRefExpr` referencing a
// scope at depth >= `min_depth` relative to `expr`'s own enclosing query.
bool HasOuterRef(const BoundExpr* expr, uint32_t min_depth) {
  if (expr == nullptr) {
    return false;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
      return false;

    case BoundExprKind::OUTER_COLUMN_REF:
      return static_cast<const BoundOuterColRefExpr&>(*expr).outer_depth >=
             min_depth;

    case BoundExprKind::UNARY:
      return HasOuterRef(static_cast<const BoundUnaryExpr&>(*expr).arg.get(),
                         min_depth);

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      return HasOuterRef(b.left.get(), min_depth) ||
             HasOuterRef(b.right.get(), min_depth);
    }

    case BoundExprKind::BOOL:
      for (const auto& a : static_cast<const BoundBoolExpr&>(*expr).args) {
        if (HasOuterRef(a.get(), min_depth)) {
          return true;
        }
      }
      return false;

    case BoundExprKind::NULL_TEST:
      return HasOuterRef(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get(), min_depth);

    case BoundExprKind::CAST:
      return HasOuterRef(static_cast<const BoundCastExpr&>(*expr).arg.get(),
                         min_depth);

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        if (HasOuterRef(w.cond.get(), min_depth) ||
            HasOuterRef(w.result.get(), min_depth)) {
          return true;
        }
      }
      return HasOuterRef(cs.else_expr.get(), min_depth);
    }

    case BoundExprKind::COALESCE:
      for (const auto& a :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        if (HasOuterRef(a.get(), min_depth)) {
          return true;
        }
      }
      return false;

    case BoundExprKind::SCALAR_FUNC:
      for (const auto& a :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        if (HasOuterRef(a.get(), min_depth)) {
          return true;
        }
      }
      return false;

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      return HasOuterRef(agg.arg.get(), min_depth) ||
             HasOuterRef(agg.delim.get(), min_depth);
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
      if (HasOuterRef(sub.test_expr.get(), min_depth)) {
        return true;
      }
      if (sub.subquery == nullptr) {
        return false;
      }
      return HasOuterRefInSelect(*sub.subquery, min_depth + 1,
                                 /*include_where=*/true);
    }
  }

  return false;
}

bool HasOuterRefInSelect(const BoundSelect& sel, uint32_t min_depth,
                         bool include_where) {
  if (sel.set_left != nullptr &&
      HasOuterRefInSelect(*sel.set_left, min_depth, include_where)) {
    return true;
  }
  if (sel.set_right != nullptr &&
      HasOuterRefInSelect(*sel.set_right, min_depth, include_where)) {
    return true;
  }
  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      if (HasOuterRef(cell.get(), min_depth)) {
        return true;
      }
    }
  }
  if (HasOuterRefInTableRef(sel.from_ref.get(), min_depth)) {
    return true;
  }
  if (include_where && HasOuterRef(sel.where_expr.get(), min_depth)) {
    return true;
  }
  if (HasOuterRef(sel.having_expr.get(), min_depth)) {
    return true;
  }

  for (const BoundSelectItem& item : sel.select_list) {
    if (HasOuterRef(item.expr.get(), min_depth)) {
      return true;
    }
  }
  for (const auto& gb : sel.group_by) {
    if (HasOuterRef(gb.get(), min_depth)) {
      return true;
    }
  }
  for (const auto& agg : sel.aggregates) {
    if (HasOuterRef(agg.get(), min_depth)) {
      return true;
    }
  }
  for (const BoundOrderByItem& ob : sel.order_by) {
    if (HasOuterRef(ob.expr.get(), min_depth)) {
      return true;
    }
  }
  return false;
}

bool HasOuterRefInTableRef(const BoundTableRef* ref, uint32_t min_depth) {
  if (ref == nullptr) {
    return false;
  }

  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
      return false;

    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(*ref);
      if (s.subquery == nullptr) {
        return false;
      }
      // Derived tables stay at the same correlation depth as their enclosing
      // SELECT; only expression subqueries (`BoundExprKind::SUBQUERY`) bump
      // depth.
      return HasOuterRefInSelect(*s.subquery, min_depth,
                                 /*include_where=*/true);
    }

    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      return HasOuterRefInTableRef(j.left.get(), min_depth) ||
             HasOuterRefInTableRef(j.right.get(), min_depth) ||
             HasOuterRef(j.condition.get(), min_depth);
    }

    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      for (const auto& a : tf.args) {
        if (HasOuterRef(a.get(), min_depth)) {
          return true;
        }
      }
      return false;
    }
  }

  return false;
}

bool HasOuterRefInSelectNonWhere(const BoundSelect& sel) {
  return HasOuterRefInSelect(sel, /*min_depth=*/1, /*include_where=*/false);
}

bool ContainsSubqueryExpr(const BoundExpr* expr) {
  if (expr == nullptr) {
    return false;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
      return false;

    case BoundExprKind::SUBQUERY:
      return true;

    case BoundExprKind::UNARY:
      return ContainsSubqueryExpr(
          static_cast<const BoundUnaryExpr&>(*expr).arg.get());

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      return ContainsSubqueryExpr(b.left.get()) ||
             ContainsSubqueryExpr(b.right.get());
    }

    case BoundExprKind::BOOL:
      for (const auto& a : static_cast<const BoundBoolExpr&>(*expr).args) {
        if (ContainsSubqueryExpr(a.get())) {
          return true;
        }
      }
      return false;

    case BoundExprKind::NULL_TEST:
      return ContainsSubqueryExpr(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get());

    case BoundExprKind::CAST:
      return ContainsSubqueryExpr(
          static_cast<const BoundCastExpr&>(*expr).arg.get());

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        if (ContainsSubqueryExpr(w.cond.get()) ||
            ContainsSubqueryExpr(w.result.get())) {
          return true;
        }
      }
      return ContainsSubqueryExpr(cs.else_expr.get());
    }

    case BoundExprKind::COALESCE:
      for (const auto& a :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        if (ContainsSubqueryExpr(a.get())) {
          return true;
        }
      }
      return false;

    case BoundExprKind::SCALAR_FUNC:
      for (const auto& a :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        if (ContainsSubqueryExpr(a.get())) {
          return true;
        }
      }
      return false;

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      return ContainsSubqueryExpr(agg.arg.get()) ||
             ContainsSubqueryExpr(agg.delim.get());
    }
  }

  return false;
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

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
      return;

    case BoundExprKind::COLUMN_REF:
      info->has_inner_col = true;
      return;

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*expr);
      if (oref.outer_depth == 1) {
        info->has_depth1_outer_ref = true;
      } else {
        info->has_disallowed = true;
      }
      return;
    }

    case BoundExprKind::SUBQUERY:
    case BoundExprKind::AGGREGATE:
      info->has_disallowed = true;
      return;

    case BoundExprKind::UNARY:
      InspectCorrelatedExpr(
          static_cast<const BoundUnaryExpr&>(*expr).arg.get(), info);
      return;

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      InspectCorrelatedExpr(b.left.get(), info);
      InspectCorrelatedExpr(b.right.get(), info);
      return;
    }

    case BoundExprKind::BOOL:
      for (const auto& a : static_cast<const BoundBoolExpr&>(*expr).args) {
        InspectCorrelatedExpr(a.get(), info);
      }
      return;

    case BoundExprKind::NULL_TEST:
      InspectCorrelatedExpr(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get(), info);
      return;

    case BoundExprKind::CAST:
      InspectCorrelatedExpr(
          static_cast<const BoundCastExpr&>(*expr).arg.get(), info);
      return;

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        InspectCorrelatedExpr(w.cond.get(), info);
        InspectCorrelatedExpr(w.result.get(), info);
      }
      InspectCorrelatedExpr(cs.else_expr.get(), info);
      return;
    }

    case BoundExprKind::COALESCE:
      for (const auto& a :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        InspectCorrelatedExpr(a.get(), info);
      }
      return;

    case BoundExprKind::SCALAR_FUNC:
      for (const auto& a :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        InspectCorrelatedExpr(a.get(), info);
      }
      return;
  }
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

// Rewrites depth-1 `BoundOuterColRefExpr(1, outer_idx)` -> `BoundColumnRefExpr(
// outer_idx)` and inner `BoundColumnRefExpr(inner_idx)` -> `BoundColumnRefExpr(
// left_cols + inner_idx)` in a single traversal so join conditions evaluate
// cleanly in `[left_cols..., right_cols...]` coordinates.
std::unique_ptr<BoundExpr> RewriteCorrelatedToJoinCoords(
    std::unique_ptr<BoundExpr> expr, uint32_t left_cols) {
  if (expr == nullptr) {
    return nullptr;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
      return expr;

    case BoundExprKind::COLUMN_REF: {
      auto& ref = static_cast<BoundColumnRefExpr&>(*expr);
      ref.col_idx += left_cols;
      return expr;
    }

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*expr);
      return std::make_unique<BoundColumnRefExpr>(
          oref.outer_col_idx, oref.return_type, oref.col_name);
    }

    case BoundExprKind::UNARY: {
      auto& u = static_cast<BoundUnaryExpr&>(*expr);
      u.arg = RewriteCorrelatedToJoinCoords(std::move(u.arg), left_cols);
      return expr;
    }

    case BoundExprKind::BINARY: {
      auto& b = static_cast<BoundBinaryExpr&>(*expr);
      b.left = RewriteCorrelatedToJoinCoords(std::move(b.left), left_cols);
      b.right = RewriteCorrelatedToJoinCoords(std::move(b.right), left_cols);
      return expr;
    }

    case BoundExprKind::BOOL: {
      auto& b = static_cast<BoundBoolExpr&>(*expr);
      for (auto& a : b.args) {
        a = RewriteCorrelatedToJoinCoords(std::move(a), left_cols);
      }
      return expr;
    }

    case BoundExprKind::NULL_TEST: {
      auto& nt = static_cast<BoundNullTestExpr&>(*expr);
      nt.arg = RewriteCorrelatedToJoinCoords(std::move(nt.arg), left_cols);
      return expr;
    }

    case BoundExprKind::CAST: {
      auto& c = static_cast<BoundCastExpr&>(*expr);
      c.arg = RewriteCorrelatedToJoinCoords(std::move(c.arg), left_cols);
      return expr;
    }

    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(*expr);
      for (auto& w : cs.whens) {
        w.cond = RewriteCorrelatedToJoinCoords(std::move(w.cond), left_cols);
        w.result =
            RewriteCorrelatedToJoinCoords(std::move(w.result), left_cols);
      }
      cs.else_expr =
          RewriteCorrelatedToJoinCoords(std::move(cs.else_expr), left_cols);
      return expr;
    }

    case BoundExprKind::COALESCE: {
      auto& co = static_cast<BoundCoalesceExpr&>(*expr);
      for (auto& a : co.args) {
        a = RewriteCorrelatedToJoinCoords(std::move(a), left_cols);
      }
      return expr;
    }

    case BoundExprKind::SCALAR_FUNC: {
      auto& sf = static_cast<BoundScalarFuncExpr&>(*expr);
      for (auto& a : sf.args) {
        a = RewriteCorrelatedToJoinCoords(std::move(a), left_cols);
      }
      return expr;
    }

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      agg.arg = RewriteCorrelatedToJoinCoords(std::move(agg.arg), left_cols);
      agg.delim =
          RewriteCorrelatedToJoinCoords(std::move(agg.delim), left_cols);
      return expr;
    }

    case BoundExprKind::SUBQUERY:
      return expr;
  }

  return expr;
}

bool TryDecorrelateUncorrelatedIn(std::unique_ptr<LogicalPlanNode>* current,
                                  BoundSubqueryExpr& sub) {
  if (sub.sub_kind != SubqueryKind::IN_SUBQUERY || sub.is_correlated ||
      !sub.outer_col_indices.empty() || sub.test_expr == nullptr ||
      sub.subquery == nullptr || sub.subquery->select_list.size() != 1) {
    return false;
  }

  if (HasOuterRef(sub.test_expr.get(), /*min_depth=*/1) ||
      ContainsSubqueryExpr(sub.test_expr.get())) {
    return false;
  }

  std::set<uint32_t> test_cols;
  CollectReferencedColumns(sub.test_expr.get(), &test_cols);
  if (test_cols.empty()) {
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
      right_plan->schema[0].type != lhs_type) {
    return false;
  }

  // Match `Optimizer::Optimize` pass order: fold/simplify inner predicates
  // before recursively decorrelating nested subqueries in `right_plan`.
  right_plan = FoldConstantsAndSimplifyPlan(std::move(right_plan));
  right_plan = Optimizer::DecorrelateSubqueries(std::move(right_plan));

  const uint32_t left_cols = static_cast<uint32_t>((*current)->schema.size());
  auto rhs_ref = std::make_unique<BoundColumnRefExpr>(
      left_cols, right_plan->schema[0].type, right_plan->schema[0].name);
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
  if (inner.set_op != ast::SetOpKind::NONE || !inner.values_rows.empty() ||
      inner.from_ref == nullptr || inner.where_expr == nullptr ||
      !inner.group_by.empty() || !inner.aggregates.empty() ||
      inner.having_expr != nullptr || inner.limit.has_value() ||
      inner.offset.has_value()) {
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

  const uint32_t left_cols = static_cast<uint32_t>((*current)->schema.size());
  std::vector<std::unique_ptr<BoundExpr>> join_conds;
  join_conds.reserve(correlated_views.size());
  for (const BoundExpr* cv : correlated_views) {
    join_conds.push_back(
        RewriteCorrelatedToJoinCoords(cv->Clone(), left_cols));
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
