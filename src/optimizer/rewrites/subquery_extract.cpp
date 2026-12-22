// =============================================================================
// optimizer/rewrites/subquery_extract.cpp — Phase A Expression Subquery
//                                           Extraction & Decorrelation Driver
// =============================================================================
//
// Implements:
//   - Phase A bottom-up expression subquery hoisting (`HoistSubqueriesInExpr`,
//     `ExtractFilterSubqueries`, `ExtractProjectionSubqueries`) turning
//     `EXISTS`, `IN`, `ANY`/`ALL`, scalar, and `ARRAY` subqueries into
//     `LogicalDependentJoin` nodes.
//   - Top-level `Optimizer::DecorrelateSubqueries` pass driver.
// =============================================================================

#include "optimizer/optimizer.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_utils.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/correl_analysis.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/logical_planner.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/rewrites/decorrelate_internal.hpp"

namespace rocksql {
namespace {

using namespace optimizer_detail;
using namespace optimizer_detail::decorr;

// =============================================================================
// 5. Phase A: Expression Subquery Extraction (`Filter` & `Projection`)
// =============================================================================

std::unique_ptr<LogicalPlanNode> DecorrelateBottomUp(
    std::unique_ptr<LogicalPlanNode> plan);

// Pre-pass: pushes pure `left`-only `WHERE` conjuncts into
// `LogicalDependentJoin::children[0]` BEFORE bottom-up unnesting so
// `__decorr_outer` materializes only filtered rows.
std::unique_ptr<LogicalPlanNode> PushLocalFiltersIntoDependentJoinLeft(
    std::unique_ptr<LogicalPlanNode> plan) {
  if (plan == nullptr) {
    return nullptr;
  }

  if (plan->kind == LogicalPlanKind::FILTER && !plan->children.empty() &&
      plan->children[0] != nullptr &&
      plan->children[0]->kind == LogicalPlanKind::DEPENDENT_JOIN) {
    auto filter = std::unique_ptr<LogicalFilter>(
        static_cast<LogicalFilter*>(plan.release()));
    auto* dj = static_cast<LogicalDependentJoin*>(filter->children[0].get());

    if (dj->join_type != JoinType::RIGHT && dj->join_type != JoinType::FULL &&
        !dj->children.empty() && dj->children[0] != nullptr) {
      ankerl::unordered_dense::set<ColumnBinding> left_bindings(
          dj->children[0]->bindings.begin(), dj->children[0]->bindings.end());

      std::vector<std::unique_ptr<BoundExpr>> conjs;
      FlattenAndConjuncts(std::move(filter->predicate), &conjs);

      std::vector<std::unique_ptr<BoundExpr>> push_to_left;
      std::vector<std::unique_ptr<BoundExpr>> keep_above;

      for (auto& c : conjs) {
        if (c == nullptr) {
          continue;
        }
        if (!ContainsSubqueryExpr(c.get()) &&
            !ExprHasOuterRefAtMinDepth(c.get(), /*min_depth=*/1)) {
          ankerl::unordered_dense::set<ColumnBinding> refs;
          CollectReferencedBindings(c.get(), &refs);
          if (!refs.empty() && std::all_of(refs.begin(), refs.end(),
                                           [&](const ColumnBinding& b) {
                                             return left_bindings.contains(b);
                                           })) {
            push_to_left.push_back(std::move(c));
            continue;
          }
        }
        keep_above.push_back(std::move(c));
      }

      if (!push_to_left.empty()) {
        dj->children[0] = std::make_unique<LogicalFilter>(
            CombineAndConjuncts(std::move(push_to_left)),
            std::move(dj->children[0]));
        dj->children[0] =
            PushLocalFiltersIntoDependentJoinLeft(std::move(dj->children[0]));
      }

      if (keep_above.empty()) {
        plan = std::move(filter->children[0]);
      } else {
        filter->predicate = CombineAndConjuncts(std::move(keep_above));
        plan = std::move(filter);
      }
    } else {
      plan = std::move(filter);
    }
  }

  for (auto& child : plan->children) {
    child = PushLocalFiltersIntoDependentJoinLeft(std::move(child));
  }
  return plan;
}

[[nodiscard]] bool IsLosslessCast(const BoundCastExpr& cast) noexcept {
  if (cast.arg == nullptr) {
    return false;
  }
  const TypeId src = cast.arg->return_type.id;
  const TypeId dst = cast.return_type.id;
  if (src == dst && cast.arg->return_type == cast.return_type) {
    return true;
  }
  if (src == TypeId::SQL_NULL) {
    return true;
  }
  if (dst == TypeId::TEXT) {
    return true;
  }
  if (src == TypeId::INT4 && (dst == TypeId::INT8 || dst == TypeId::FLOAT8)) {
    return true;
  }
  if (src == TypeId::INT8 && dst == TypeId::FLOAT8) {
    return true;
  }
  if (src == TypeId::DATE && dst == TypeId::TIMESTAMP) {
    return true;
  }
  return false;
}

[[nodiscard]] bool IsTotalNonFaultingScalarFunc(
    const ScalarFunction* fn) noexcept {
  if (fn == nullptr || fn->volatility == FunctionVolatility::VOLATILE) {
    return false;
  }
  const std::string_view n = fn->name;
  return n == "length" || n == "char_length" || n == "character_length" ||
         n == "octet_length" || n == "lower" || n == "upper" || n == "trim" ||
         n == "btrim" || n == "ltrim" || n == "rtrim" || n == "concat" ||
         n == "concat_ws" || n == "reverse" || n == "strpos" ||
         n == "starts_with";
}

// Like `optimizer_detail::MayRaiseRuntimeError`, except standalone bound
// `$n` parameters, lossless widening casts (e.g. `INT4 -> INT8`), and total
// non-faulting string functions (e.g. `LENGTH(text)`) cannot fault at runtime.
[[nodiscard]] bool ExprMayFaultInBuild(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  return AnyBoundExpr(*expr, [](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY) {
      return true;
    }
    if (node.kind == BoundExprKind::CAST) {
      return !IsLosslessCast(static_cast<const BoundCastExpr&>(node));
    }
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      return !IsTotalNonFaultingScalarFunc(
          static_cast<const BoundScalarFuncExpr&>(node).func);
    }
    if (node.kind == BoundExprKind::UNARY) {
      return static_cast<const BoundUnaryExpr&>(node).op == UnaryOp::MINUS;
    }
    if (node.kind == BoundExprKind::BINARY) {
      const BinaryOp op = static_cast<const BoundBinaryExpr&>(node).op;
      return op == BinaryOp::ADD || op == BinaryOp::SUB ||
             op == BinaryOp::MUL || op == BinaryOp::DIV ||
             op == BinaryOp::MOD || op == BinaryOp::REGEX_MATCH ||
             op == BinaryOp::REGEX_NOT_MATCH || op == BinaryOp::REGEX_IMATCH ||
             op == BinaryOp::REGEX_NOT_IMATCH || op == BinaryOp::JSON_PATH ||
             op == BinaryOp::JSON_PATH_TEXT ||
             op == BinaryOp::JSON_EXISTS_ANY ||
             op == BinaryOp::JSON_EXISTS_ALL ||
             op == BinaryOp::JSON_DELETE_PATH ||
             op == BinaryOp::JSON_PATH_EXISTS ||
             op == BinaryOp::JSON_PATH_MATCH;
    }
    return false;
  });
}

// Returns `true` if any expression in `sel` could execute eagerly on the Build
// side of a decorrelated join even when the outer relation `T1` (and domain
// `D`) produces 0 rows:
//   - Pure-inner (non-correlated) `WHERE` conjuncts pushed onto the base table
//   - `FROM` table functions, join `ON` clauses, or derived tables
//   - `VALUES` cells or non-constant `LIMIT`/`OFFSET`
[[nodiscard]] bool SubqueryMayRaiseInEagerBuild(const BoundSelect& sel) {
  if (sel.set_left != nullptr && SubqueryMayRaiseInEagerBuild(*sel.set_left)) {
    return true;
  }
  if (sel.set_right != nullptr &&
      SubqueryMayRaiseInEagerBuild(*sel.set_right)) {
    return true;
  }
  for (const auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->is_recursive) {
      return true;
    }
    if (cte->query != nullptr && SubqueryMayRaiseInEagerBuild(*cte->query)) {
      return true;
    }
  }
  if (TableRefHasTableFunc(sel.from_ref.get())) {
    return true;
  }
  if (sel.from_ref != nullptr) {
    bool from_faults = false;
    VisitBoundTableRefExprs(*sel.from_ref, [&](const BoundExpr& expr) -> bool {
      if (ExprMayFaultInBuild(&expr)) {
        from_faults = true;
        return false;
      }
      return true;
    });
    if (from_faults) {
      return true;
    }
  }
  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      if (ExprMayFaultInBuild(cell.get())) {
        return true;
      }
    }
  }
  if (sel.limit != nullptr &&
      !ExtractConstantNonNegativeLimit(sel.limit.get()).has_value()) {
    return true;
  }
  if (sel.offset != nullptr &&
      !ExtractConstantNonNegativeLimit(sel.offset.get()).has_value()) {
    return true;
  }
  if (sel.where_expr != nullptr) {
    std::vector<const BoundExpr*> where_views;
    CollectAndConjuncts(sel.where_expr.get(), &where_views);
    for (const BoundExpr* v : where_views) {
      if (v != nullptr && !ExprHasOuterRefAtMinDepth(v, /*min_depth=*/1) &&
          ExprMayFaultInBuild(v)) {
        return true;
      }
    }
  }
  return false;
}

// Determines whether a `BoundSubqueryExpr` is eligible and fault-safe to hoist.
[[nodiscard]] bool IsHoistSafe(const BoundSubqueryExpr& sub,
                               bool in_conditional, bool after_prior_filter) {
  if (sub.subquery == nullptr || sub.sub_kind == SubqueryKind::ARRAY ||
      sub.sub_kind == SubqueryKind::JSON_ARRAY) {
    return false;
  }

  const bool is_quantified = (sub.sub_kind == SubqueryKind::IN_SUBQUERY ||
                              sub.sub_kind == SubqueryKind::ANY_SUBQUERY ||
                              sub.sub_kind == SubqueryKind::ALL_SUBQUERY);

  if (is_quantified) {
    if (sub.test_expr == nullptr || sub.subquery->select_list.size() != 1 ||
        ContainsSubqueryExpr(sub.test_expr.get())) {
      return false;
    }
    const LogicalType lhs_type = sub.test_expr->return_type;
    if (lhs_type.id == TypeId::SQL_NULL || lhs_type.id == TypeId::INVALID) {
      return false;
    }
  } else if (sub.sub_kind == SubqueryKind::SCALAR) {
    if (sub.subquery->select_list.size() != 1) {
      return false;
    }
  }

  // Keep uncorrelated `SCALAR`, uncorrelated `EXISTS`, and constant-LHS
  // uncorrelated `IN`/`ANY`/`ALL` (e.g., `1 IN (SELECT ...)` or `WHERE id =
  // (SELECT MIN(id) FROM u)`) on the O(1) cached `InitPlan` so PK/index bounds
  // and zero-join caching are preserved.
  const bool is_uncorrelated =
      (!sub.is_correlated && sub.outer_col_bindings.empty());
  if (is_uncorrelated) {
    if (sub.sub_kind == SubqueryKind::SCALAR ||
        sub.sub_kind == SubqueryKind::EXISTS) {
      return false;
    }
    ankerl::unordered_dense::set<ColumnBinding> test_refs;
    CollectReferencedBindings(sub.test_expr.get(), &test_refs);
    if (test_refs.empty() &&
        !ExprHasOuterRefAtMinDepth(sub.test_expr.get(), /*min_depth=*/1)) {
      return false;
    }
  }

  // Row-level conditional branches (`CASE`, `COALESCE[1..]`, `OR[1..]`):
  // rows skipping the branch still flow into the hoisted join, so require full
  // fault-freedom AND static <=1-row guarantee for `SCALAR`.
  if (in_conditional) {
    if (is_quantified &&
        optimizer_detail::MayRaiseRuntimeError(sub.test_expr.get())) {
      return false;
    }
    if (SubqueryMayRaiseRuntimeError(*sub.subquery)) {
      return false;
    }
    if (sub.sub_kind == SubqueryKind::SCALAR &&
        !IsGuaranteedAtMostOneRow(*sub.subquery)) {
      return false;
    }
  } else {
    // Even outside `CASE`/`OR`, an outer table or prior `WHERE` filter may
    // yield 0 rows while an eager `HashJoin` Build pipeline still scans `right`:
    //   - Uncorrelated subqueries run their entire plan (including
    //     `select_list`) on the Build side.
    //   - Correlated subqueries may push pure-inner `WHERE` / `FROM` / `VALUES`
    //     expressions onto the Build side (while `select_list` / `agg->args`
    //     only run above `D JOIN` in Case 2 and receive 0 rows when `D` is
    //     empty).
    if (is_uncorrelated &&
        (SubqueryMayRaiseInEagerBuild(*sub.subquery) ||
         (is_quantified &&
          ExprMayFaultInBuild(sub.subquery->select_list[0].expr.get())))) {
      return false;
    }
    if (SubqueryMayRaiseInEagerBuild(*sub.subquery)) {
      return false;
    }
    (void)after_prior_filter;
  }

  return true;
}

// Plans, folds, and recursively decorrelates `sub.subquery` before unnesting.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> BuildDecorrelatedInnerPlan(
    const BoundSelect& subquery) {
  auto plan_res = LogicalPlanner::CreateLogicalPlan(subquery);
  if (!plan_res.ok() || plan_res.value() == nullptr) {
    return nullptr;
  }
  std::unique_ptr<LogicalPlanNode> right_plan = std::move(plan_res.value());
  right_plan = FoldConstantsAndSimplifyPlan(std::move(right_plan));
  right_plan = DecorrelateBottomUp(
      PushLocalFiltersIntoDependentJoinLeft(std::move(right_plan)));
  return right_plan;
}

// Attempts to hoist `dj` and immediately unnest it. If `!CanUnnestDependentJoin`,
// restores `left` untouched and returns `false` (keeping the expression
// subquery on `SubqueryExecutor`).
[[nodiscard]] bool TryCommitDependentJoin(
    std::unique_ptr<LogicalPlanNode>* current, JoinType jt,
    std::unique_ptr<BoundExpr> cond, std::unique_ptr<LogicalPlanNode> right,
    ColumnBinding mark_binding = {}, std::string mark_col_name = "__mark",
    std::unique_ptr<BoundExpr> mark_test_expr = nullptr,
    bool mark_null_aware = false) {
  auto dj = std::make_unique<LogicalDependentJoin>(
      jt, std::vector<ColumnBinding>{}, std::move(cond), std::move(*current),
      std::move(right), mark_binding, std::move(mark_col_name),
      std::move(mark_test_expr), mark_null_aware);

  if (!CanUnnestDependentJoin(*dj)) {
    *current = std::move(dj->children[0]);
    return false;
  }

  *current = UnnestDependentJoin(std::move(dj));
  return true;
}

// Recursively walks an arbitrary expression in post-order, hoisting every
// `IsHoistSafe` `BoundSubqueryExpr` into `current` (`SCALAR -> SINGLE`,
// `EXISTS -> MARK(2VL)`, `IN/ANY -> MARK(3VL)`, `ALL -> NOT MARK(3VL)`),
// replacing hoisted subqueries with `BoundColumnRefExpr`s.
void HoistSubqueriesInExpr(std::unique_ptr<BoundExpr>& expr,
                           std::unique_ptr<LogicalPlanNode>* current,
                           bool in_conditional, bool after_prior_filter) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::GAPFILL_FUNC:
      return;

    case BoundExprKind::UNARY:
      HoistSubqueriesInExpr(static_cast<BoundUnaryExpr&>(*expr).arg, current,
                            in_conditional, after_prior_filter);
      return;

    case BoundExprKind::BINARY: {
      auto& bin = static_cast<BoundBinaryExpr&>(*expr);
      HoistSubqueriesInExpr(bin.left, current, in_conditional,
                            after_prior_filter);
      HoistSubqueriesInExpr(bin.right, current, in_conditional,
                            after_prior_filter);
      return;
    }

    case BoundExprKind::NULL_TEST:
      HoistSubqueriesInExpr(static_cast<BoundNullTestExpr&>(*expr).arg, current,
                            in_conditional, after_prior_filter);
      return;

    case BoundExprKind::CAST:
      HoistSubqueriesInExpr(static_cast<BoundCastExpr&>(*expr).arg, current,
                            in_conditional, after_prior_filter);
      return;

    case BoundExprKind::BOOL: {
      auto& b = static_cast<BoundBoolExpr&>(*expr);
      if (b.op == BoolOp::NOT) {
        if (!b.args.empty()) {
          HoistSubqueriesInExpr(b.args[0], current, in_conditional,
                                after_prior_filter);
        }
        return;
      }
      // `AND` and `OR`: args `[1..]` are short-circuited conditional branches!
      for (size_t i = 0; i < b.args.size(); ++i) {
        const bool arg_cond = in_conditional || (i > 0);
        HoistSubqueriesInExpr(b.args[i], current, arg_cond, after_prior_filter);
      }
      return;
    }

    case BoundExprKind::CASE: {
      auto& c = static_cast<BoundCaseExpr&>(*expr);
      for (size_t i = 0; i < c.whens.size(); ++i) {
        HoistSubqueriesInExpr(c.whens[i].cond, current,
                              in_conditional || (i > 0), after_prior_filter);
        HoistSubqueriesInExpr(c.whens[i].result, current,
                              /*in_conditional=*/true, after_prior_filter);
      }
      HoistSubqueriesInExpr(c.else_expr, current, /*in_conditional=*/true,
                            after_prior_filter);
      return;
    }

    case BoundExprKind::COALESCE: {
      auto& coal = static_cast<BoundCoalesceExpr&>(*expr);
      for (size_t i = 0; i < coal.args.size(); ++i) {
        HoistSubqueriesInExpr(coal.args[i], current, in_conditional || (i > 0),
                              after_prior_filter);
      }
      return;
    }

    case BoundExprKind::SCALAR_FUNC: {
      auto& sf = static_cast<BoundScalarFuncExpr&>(*expr);
      for (auto& a : sf.args) {
        HoistSubqueriesInExpr(a, current, in_conditional, after_prior_filter);
      }
      return;
    }

    case BoundExprKind::JSON_EXPR: {
      auto& je = static_cast<BoundJsonExpr&>(*expr);
      HoistSubqueriesInExpr(je.context_expr, current, in_conditional,
                            after_prior_filter);
      HoistSubqueriesInExpr(je.path_expr, current, in_conditional,
                            after_prior_filter);
      for (auto& p : je.passing) {
        HoistSubqueriesInExpr(p.expr, current, in_conditional,
                              after_prior_filter);
      }
      // `on_empty_expr` / `on_error_expr` are evaluated lazily only for rows
      // hitting empty/error outcomes; always treat them as conditional.
      HoistSubqueriesInExpr(je.on_empty_expr, current, /*in_conditional=*/true,
                            after_prior_filter);
      HoistSubqueriesInExpr(je.on_error_expr, current, /*in_conditional=*/true,
                            after_prior_filter);
      return;
    }

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(*expr);
      for (auto& a : agg.args) {
        HoistSubqueriesInExpr(a, current, in_conditional, after_prior_filter);
      }
      for (BoundOrderByItem& ob : agg.order_by) {
        HoistSubqueriesInExpr(ob.expr, current, in_conditional,
                              after_prior_filter);
      }
      HoistSubqueriesInExpr(agg.filter_expr, current, in_conditional,
                            after_prior_filter);
      return;
    }

    case BoundExprKind::WINDOW: {
      auto& win = static_cast<BoundWindowExpr&>(*expr);
      for (auto& a : win.args) {
        HoistSubqueriesInExpr(a, current, in_conditional, after_prior_filter);
      }
      HoistSubqueriesInExpr(win.filter_expr, current, in_conditional,
                            after_prior_filter);
      for (auto& pb : win.partition_by) {
        HoistSubqueriesInExpr(pb, current, in_conditional, after_prior_filter);
      }
      for (BoundOrderByItem& ob : win.order_by) {
        HoistSubqueriesInExpr(ob.expr, current, in_conditional,
                              after_prior_filter);
      }
      return;
    }

    case BoundExprKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryExpr&>(*expr);

      // Post-order: first hoist any subqueries nested inside `sub.test_expr`.
      if (sub.test_expr != nullptr) {
        HoistSubqueriesInExpr(sub.test_expr, current, in_conditional,
                              after_prior_filter);
      }

      if (!IsHoistSafe(sub, in_conditional, after_prior_filter)) {
        return;
      }

      std::unique_ptr<LogicalPlanNode> right =
          BuildDecorrelatedInnerPlan(*sub.subquery);
      if (right == nullptr) {
        return;
      }

      if (sub.sub_kind == SubqueryKind::SCALAR) {
        if (right->schema.size() != 1 || right->bindings.size() != 1 ||
            !right->bindings[0].IsValid()) {
          return;
        }
        const ColumnBinding rhs_b = right->bindings[0];
        const ColumnSchema rhs_s = right->schema[0];

        if (!TryCommitDependentJoin(current, JoinType::SINGLE, nullptr,
                                    std::move(right))) {
          return;
        }

        expr =
            std::make_unique<BoundColumnRefExpr>(rhs_b, rhs_s.type, rhs_s.name);
        return;
      }

      if (sub.sub_kind == SubqueryKind::EXISTS) {
        const ColumnBinding mark_b{AllocateTableIndex(), 0};
        if (!TryCommitDependentJoin(current, JoinType::MARK, nullptr,
                                    std::move(right), mark_b, "__mark", nullptr,
                                    /*mark_null_aware=*/false)) {
          return;
        }

        expr = std::make_unique<BoundColumnRefExpr>(
            mark_b, LogicalType{TypeId::BOOLEAN}, "__mark");
        return;
      }

      // `IN_SUBQUERY` / `ANY_SUBQUERY` / `ALL_SUBQUERY`:
      if (right->schema.size() != 1 || right->bindings.size() != 1 ||
          !right->bindings[0].IsValid()) {
        return;
      }

      const bool is_all = (sub.sub_kind == SubqueryKind::ALL_SUBQUERY);
      const BinaryOp test_op =
          is_all ? NegateComparisonOp(sub.compare_op)
                 : (sub.sub_kind == SubqueryKind::IN_SUBQUERY ? BinaryOp::EQ
                                                              : sub.compare_op);

      std::unique_ptr<BoundExpr> rhs_expr =
          std::make_unique<BoundColumnRefExpr>(
              right->bindings[0], right->schema[0].type, right->schema[0].name);
      if (rhs_expr->return_type != sub.test_expr->return_type) {
        rhs_expr = std::make_unique<BoundCastExpr>(std::move(rhs_expr),
                                                   sub.test_expr->return_type);
      }
      auto mark_test = std::make_unique<BoundBinaryExpr>(
          test_op, LogicalType{TypeId::BOOLEAN}, sub.test_expr->Clone(),
          std::move(rhs_expr));

      const ColumnBinding mark_b{AllocateTableIndex(), 0};
      if (!TryCommitDependentJoin(current, JoinType::MARK, nullptr,
                                  std::move(right), mark_b, "__mark",
                                  std::move(mark_test),
                                  /*mark_null_aware=*/true)) {
        return;
      }

      std::unique_ptr<BoundExpr> mark_ref =
          std::make_unique<BoundColumnRefExpr>(
              mark_b, LogicalType{TypeId::BOOLEAN}, "__mark");
      if (is_all) {
        expr =
            std::make_unique<BoundBoolExpr>(BoolOp::NOT, std::move(mark_ref));
      } else {
        expr = std::move(mark_ref);
      }
      return;
    }
  }
}

// Attempts direct top-level `WHERE` conjunct lowering (`EXISTS -> SEMI`,
// `NOT EXISTS -> ANTI`, `x IN / op ANY -> SEMI`, `NOT (x IN / op ANY) ->
// MARK + Filter(NOT mark)`, `x op ALL -> MARK + Filter(NOT mark)`,
// `NOT (x op ALL) -> SEMI(neg_op)`).
// Returns `true` if `conj` was fully consumed into `current`.
[[nodiscard]] bool TryLowerDirectFilterConjunct(
    std::unique_ptr<BoundExpr>& conj, std::unique_ptr<LogicalPlanNode>* current,
    bool after_prior_filter) {
  bool negated = false;
  BoundSubqueryExpr* sub = nullptr;

  if (conj->kind == BoundExprKind::SUBQUERY) {
    sub = static_cast<BoundSubqueryExpr*>(conj.get());
  } else if (conj->kind == BoundExprKind::BOOL) {
    auto& b = static_cast<BoundBoolExpr&>(*conj);
    if (b.op == BoolOp::NOT && b.args.size() == 1 && b.args[0] != nullptr &&
        b.args[0]->kind == BoundExprKind::SUBQUERY) {
      negated = true;
      sub = static_cast<BoundSubqueryExpr*>(b.args[0].get());
    }
  }

  if (sub == nullptr || sub->sub_kind == SubqueryKind::SCALAR ||
      sub->sub_kind == SubqueryKind::ARRAY ||
      sub->sub_kind == SubqueryKind::JSON_ARRAY) {
    return false;
  }

  // First hoist any subqueries nested inside `sub->test_expr` (e.g.
  // `(SELECT ...) IN (SELECT ...)`).
  if (sub->test_expr != nullptr) {
    HoistSubqueriesInExpr(sub->test_expr, current, /*in_conditional=*/false,
                          after_prior_filter);
  }

  if (!IsHoistSafe(*sub, /*in_conditional=*/false, after_prior_filter)) {
    return false;
  }

  std::unique_ptr<LogicalPlanNode> right =
      BuildDecorrelatedInnerPlan(*sub->subquery);
  if (right == nullptr) {
    return false;
  }

  // `EXISTS` -> `SEMI`; `NOT EXISTS` -> `ANTI`.
  if (sub->sub_kind == SubqueryKind::EXISTS) {
    return TryCommitDependentJoin(current,
                                  negated ? JoinType::ANTI : JoinType::SEMI,
                                  nullptr, std::move(right));
  }

  // `IN_SUBQUERY` / `ANY_SUBQUERY` / `ALL_SUBQUERY`:
  if (right->schema.size() != 1 || right->bindings.size() != 1 ||
      !right->bindings[0].IsValid()) {
    return false;
  }

  auto make_cmp = [&](BinaryOp op) {
    std::unique_ptr<BoundExpr> rhs_expr = std::make_unique<BoundColumnRefExpr>(
        right->bindings[0], right->schema[0].type, right->schema[0].name);
    if (rhs_expr->return_type != sub->test_expr->return_type) {
      rhs_expr = std::make_unique<BoundCastExpr>(std::move(rhs_expr),
                                                 sub->test_expr->return_type);
    }
    return std::make_unique<BoundBinaryExpr>(op, LogicalType{TypeId::BOOLEAN},
                                             sub->test_expr->Clone(),
                                             std::move(rhs_expr));
  };

  if (sub->sub_kind == SubqueryKind::IN_SUBQUERY ||
      sub->sub_kind == SubqueryKind::ANY_SUBQUERY) {
    const BinaryOp op = (sub->sub_kind == SubqueryKind::IN_SUBQUERY)
                            ? BinaryOp::EQ
                            : sub->compare_op;
    auto cmp_expr = make_cmp(op);
    if (!negated) {
      // Positive `x IN / op ANY (sub)` in filter context -> `SEMI`.
      return TryCommitDependentJoin(current, JoinType::SEMI,
                                    std::move(cmp_expr), std::move(right));
    }

    // `NOT (x IN / op ANY (sub))` -> 3VL `MARK` + `Filter(NOT mark)`.
    const ColumnBinding mark_b{AllocateTableIndex(), 0};
    if (!TryCommitDependentJoin(current, JoinType::MARK, nullptr,
                                std::move(right), mark_b, "__mark",
                                std::move(cmp_expr),
                                /*mark_null_aware=*/true)) {
      return false;
    }

    auto not_mark = std::make_unique<BoundBoolExpr>(
        BoolOp::NOT, std::make_unique<BoundColumnRefExpr>(
                         mark_b, LogicalType{TypeId::BOOLEAN}, "__mark"));
    *current = std::make_unique<LogicalFilter>(std::move(not_mark),
                                               std::move(*current));
    return true;
  }

  // `ALL_SUBQUERY`:
  const BinaryOp neg_op = NegateComparisonOp(sub->compare_op);
  auto neg_cmp_expr = make_cmp(neg_op);
  if (negated) {
    // `NOT (x op ALL (sub))` in filter context <=> `x neg_op ANY (sub)` ->
    // `SEMI`.
    return TryCommitDependentJoin(current, JoinType::SEMI,
                                  std::move(neg_cmp_expr), std::move(right));
  }

  // `x op ALL (sub)` -> 3VL `MARK(neg_op)` + `Filter(NOT mark)`.
  const ColumnBinding mark_b{AllocateTableIndex(), 0};
  if (!TryCommitDependentJoin(current, JoinType::MARK, nullptr,
                              std::move(right), mark_b, "__mark",
                              std::move(neg_cmp_expr),
                              /*mark_null_aware=*/true)) {
    return false;
  }

  auto not_mark = std::make_unique<BoundBoolExpr>(
      BoolOp::NOT, std::make_unique<BoundColumnRefExpr>(
                       mark_b, LogicalType{TypeId::BOOLEAN}, "__mark"));
  *current =
      std::make_unique<LogicalFilter>(std::move(not_mark), std::move(*current));
  return true;
}

std::unique_ptr<LogicalPlanNode> ExtractFilterSubqueries(
    std::unique_ptr<LogicalFilter> filter) {
  if (filter == nullptr || filter->children.empty() ||
      filter->children[0] == nullptr || filter->predicate == nullptr) {
    return filter;
  }

  if (!ContainsSubqueryExpr(filter->predicate.get())) {
    return filter;
  }

  const std::vector<ColumnSchema> orig_schema = filter->children[0]->schema;
  const std::vector<ColumnBinding> orig_bindings =
      filter->children[0]->bindings;

  std::vector<std::unique_ptr<BoundExpr>> conjuncts;
  FlattenAndConjuncts(std::move(filter->predicate), &conjuncts);

  // Process conjuncts strictly left-to-right, flushing batches of local
  // conjuncts immediately before each subquery conjunct and again at the end.
  // This preserves exact short-circuit and fault-ordering semantics both when
  // a local guard precedes a subquery (`WHERE x > 0 AND EXISTS (...)`) AND
  // when a subquery guard precedes a potentially faulting or volatile local
  // predicate (`WHERE EXISTS (... FALSE) AND 10 / u.id > 1`). Safe trailing
  // local predicates are still pushed down below `SEMI`/`ANTI` joins by the
  // subsequent `PredicatePushdown` pass.
  std::unique_ptr<LogicalPlanNode> current = std::move(filter->children[0]);
  bool has_prior_filter = false;
  std::vector<std::unique_ptr<BoundExpr>> pending_local;

  auto flush_local = [&]() {
    if (!pending_local.empty()) {
      current = std::make_unique<LogicalFilter>(
          CombineAndConjuncts(std::move(pending_local)), std::move(current));
      pending_local.clear();
      has_prior_filter = true;
    }
  };

  for (auto& conj : conjuncts) {
    if (conj == nullptr) {
      continue;
    }

    if (!ContainsSubqueryExpr(conj.get())) {
      pending_local.push_back(std::move(conj));
      continue;
    }

    flush_local();

    if (TryLowerDirectFilterConjunct(conj, &current, has_prior_filter)) {
      has_prior_filter = true;
      continue;
    }

    HoistSubqueriesInExpr(conj, &current, /*in_conditional=*/false,
                          has_prior_filter);
    current =
        std::make_unique<LogicalFilter>(std::move(conj), std::move(current));
    has_prior_filter = true;
  }

  flush_local();

  // Restore exact original `(schema, bindings)` if temporary `MARK` / `SINGLE`
  // columns were introduced so upstream DML (`UPDATE`/`DELETE`), `UNION`, and
  // `DISTINCT` nodes never see widened schemas.
  if (current->bindings != orig_bindings) {
    current = MakeSelectBindingsProjection(std::move(current), orig_schema,
                                           orig_bindings);
  }

  return current;
}

std::unique_ptr<LogicalPlanNode> ExtractProjectionSubqueries(
    std::unique_ptr<LogicalProjection> proj) {
  if (proj == nullptr || proj->children.empty() ||
      proj->children[0] == nullptr) {
    return proj;
  }

  bool any_subquery = false;
  for (const auto& e : proj->expressions) {
    if (ContainsSubqueryExpr(e.get())) {
      any_subquery = true;
      break;
    }
  }
  if (!any_subquery) {
    return proj;
  }

  std::unique_ptr<LogicalPlanNode> current = std::move(proj->children[0]);
  for (auto& e : proj->expressions) {
    HoistSubqueriesInExpr(e, &current, /*in_conditional=*/false,
                          /*after_prior_filter=*/true);
  }
  proj->children[0] = std::move(current);
  return proj;
}

std::unique_ptr<LogicalPlanNode> DecorrelateBottomUp(
    std::unique_ptr<LogicalPlanNode> plan) {
  if (plan == nullptr) {
    return nullptr;
  }

  for (auto& child : plan->children) {
    child = DecorrelateBottomUp(std::move(child));
  }

  if (plan->kind == LogicalPlanKind::FILTER) {
    return ExtractFilterSubqueries(std::unique_ptr<LogicalFilter>(
        static_cast<LogicalFilter*>(plan.release())));
  }

  if (plan->kind == LogicalPlanKind::PROJECTION) {
    return ExtractProjectionSubqueries(std::unique_ptr<LogicalProjection>(
        static_cast<LogicalProjection*>(plan.release())));
  }

  if (plan->kind == LogicalPlanKind::DEPENDENT_JOIN) {
    return UnnestDependentJoin(std::unique_ptr<LogicalDependentJoin>(
        static_cast<LogicalDependentJoin*>(plan.release())));
  }

  return plan;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> Optimizer::DecorrelateSubqueries(
    std::unique_ptr<LogicalPlanNode> plan) {
  if (plan == nullptr) {
    return nullptr;
  }
  plan = PushLocalFiltersIntoDependentJoinLeft(std::move(plan));
  return DecorrelateBottomUp(std::move(plan));
}

}  // namespace rocksql
