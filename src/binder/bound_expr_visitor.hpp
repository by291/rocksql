#pragma once

// =============================================================================
// binder/bound_expr_visitor.hpp — Bound IR Visitors, Transformers & Utilities
// =============================================================================
//
// Centralizes exhaustive structural traversal over `BoundExpr`, `BoundTableRef`,
// and `BoundSelect` trees in ONE header so downstream passes (`Binder`,
// `Planner`, `RBO`, `SubqueryDecorrelate`, `JoinOrder`) never duplicate 14-arm
// `switch (expr->kind)` or 5-arm `switch (ref->kind)` boilerplate.
//
// Scope-Boundary Invariant (Preflight Ruling R-1):
//   - `ForEachChildExpr`, `ForEachChildExprMut`, `VisitBoundExpr`,
//     `VisitBoundExprMut`, `AnyBoundExpr`, and `TransformBoundExpr` visit
//     EVERY immediate child `BoundExpr` of a node (including `BoundAggExpr::args`,
//     `BoundCaseExpr::{whens, else_expr}`, and `BoundSubqueryExpr::test_expr`),
//     while INTENTIONALLY STOPPING at `BoundSubqueryExpr::subquery`.
//   - Callers that cross nested query boundaries (such as outer-reference
//     collection, depth shifting, or grouped-column validation) explicitly
//     recurse into `BoundSubqueryExpr::subquery` via `VisitBoundSelectExprs` /
//     `VisitBoundSelectExprsMut` and `VisitBoundTableRefExprs` /
//     `VisitBoundTableRefExprsMut`.
//
// Exhaustiveness Guarantee:
//   The core `ForEachChild*` and `VisitBoundTableRefExprs*` switches deliberately
//   omit `default:` labels so `-Wswitch` fails at compile time if any new
//   `BoundExprKind` or `BoundTableRefKind` is added without updating them.
// =============================================================================

#include <cstdint>
#include <memory>
#include <set>
#include <type_traits>
#include <utility>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "common/base/expr_enums.hpp"

namespace rocksql {

namespace detail {

template <typename Fn, typename Arg>
VisitControl InvokeVisitControl(Fn& fn, Arg&& arg) {
  using Ret = std::invoke_result_t<Fn&, Arg&&>;
  if constexpr (std::is_void_v<Ret>) {
    fn(std::forward<Arg>(arg));
    return VisitControl::CONTINUE;
  } else if constexpr (std::is_same_v<Ret, VisitControl>) {
    return fn(std::forward<Arg>(arg));
  } else {
    static_assert(std::is_convertible_v<Ret, bool>,
                  "Visitor callback must return void, bool, or VisitControl");
    return fn(std::forward<Arg>(arg)) ? VisitControl::CONTINUE
                                      : VisitControl::STOP;
  }
}

template <typename Fn, typename Arg>
bool InvokeChildBool(Fn& fn, Arg&& arg) {
  using Ret = std::invoke_result_t<Fn&, Arg&&>;
  if constexpr (std::is_void_v<Ret>) {
    fn(std::forward<Arg>(arg));
    return true;
  } else {
    static_assert(std::is_convertible_v<Ret, bool>,
                  "Callback must return void or bool");
    return static_cast<bool>(fn(std::forward<Arg>(arg)));
  }
}

}  // namespace detail

// -----------------------------------------------------------------------------
// Immediate Child Expression Iteration (Single Query Scope)
// -----------------------------------------------------------------------------

// Invokes `fn(const BoundExpr&)` on every non-null immediate child expression
// of `expr`, stopping at `BoundSubqueryExpr::subquery` (still visiting
// `BoundSubqueryExpr::test_expr` when present).
//
// Supports callbacks returning `void` (visits all children) or `bool` (stops on
// the first `false` and returns `false`; otherwise returns `true`).
template <typename Fn>
bool ForEachChildExpr(const BoundExpr& expr, Fn&& fn) {
  auto visit = [&](const std::unique_ptr<BoundExpr>& child) -> bool {
    if (child == nullptr) {
      return true;
    }
    return detail::InvokeChildBool(fn, *child);
  };

  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
      return true;

    case BoundExprKind::UNARY:
      return visit(static_cast<const BoundUnaryExpr&>(expr).arg);

    case BoundExprKind::BINARY: {
      const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
      return visit(bin.left) && visit(bin.right);
    }

    case BoundExprKind::BOOL:
      for (const auto& arg : static_cast<const BoundBoolExpr&>(expr).args) {
        if (!visit(arg)) {
          return false;
        }
      }
      return true;

    case BoundExprKind::NULL_TEST:
      return visit(static_cast<const BoundNullTestExpr&>(expr).arg);

    case BoundExprKind::CAST:
      return visit(static_cast<const BoundCastExpr&>(expr).arg);

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(expr);
      for (const BoundCaseWhen& w : cs.whens) {
        if (!visit(w.cond) || !visit(w.result)) {
          return false;
        }
      }
      return visit(cs.else_expr);
    }

    case BoundExprKind::COALESCE:
      for (const auto& arg : static_cast<const BoundCoalesceExpr&>(expr).args) {
        if (!visit(arg)) {
          return false;
        }
      }
      return true;

    case BoundExprKind::SCALAR_FUNC:
      for (const auto& arg :
           static_cast<const BoundScalarFuncExpr&>(expr).args) {
        if (!visit(arg)) {
          return false;
        }
      }
      return true;

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(expr);
      for (const auto& arg : agg.args) {
        if (!visit(arg)) {
          return false;
        }
      }
      for (const BoundOrderByItem& ob : agg.order_by) {
        if (!visit(ob.expr)) {
          return false;
        }
      }
      return visit(agg.filter_expr);
    }

    case BoundExprKind::GROUPING_FUNC: {
      const auto& gf = static_cast<const BoundGroupingExpr&>(expr);
      for (const auto& arg : gf.args) {
        if (!visit(arg)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::GAPFILL_FUNC:
      return visit(static_cast<const BoundGapfillExpr&>(expr).arg);

    case BoundExprKind::WINDOW: {
      const auto& w = static_cast<const BoundWindowExpr&>(expr);
      for (const auto& arg : w.args) {
        if (!visit(arg)) {
          return false;
        }
      }
      if (!visit(w.filter_expr)) {
        return false;
      }
      for (const auto& p : w.partition_by) {
        if (!visit(p)) {
          return false;
        }
      }
      for (const BoundOrderByItem& ob : w.order_by) {
        if (!visit(ob.expr)) {
          return false;
        }
      }
      return visit(w.frame.start.offset) && visit(w.frame.end.offset);
    }

    case BoundExprKind::SUBQUERY:
      // Intentionally stop at `subquery` so callers control nested-scope
      // descent explicitly, while still visiting `test_expr` in this scope.
      return visit(static_cast<const BoundSubqueryExpr&>(expr).test_expr);

    case BoundExprKind::JSON_EXPR: {
      const auto& je = static_cast<const BoundJsonExpr&>(expr);
      if (!visit(je.context_expr) || !visit(je.path_expr)) {
        return false;
      }
      for (const auto& p : je.passing) {
        if (!visit(p.expr)) {
          return false;
        }
      }
      return visit(je.on_empty_expr) && visit(je.on_error_expr);
    }
  }

  return true;
}

// Invokes `fn(std::unique_ptr<BoundExpr>&)` on every non-null immediate child
// slot of `expr`, allowing in-place mutation or subtree replacement while
// preserving the `BoundSubqueryExpr::subquery` scope boundary invariant.
//
// Supports callbacks returning `void` or `bool` (`false` stops remaining slots).
template <typename Fn>
bool ForEachChildExprMut(BoundExpr& expr, Fn&& fn) {
  auto visit = [&](std::unique_ptr<BoundExpr>& child) -> bool {
    if (child == nullptr) {
      return true;
    }
    return detail::InvokeChildBool(fn, child);
  };

  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
      return true;

    case BoundExprKind::UNARY:
      return visit(static_cast<BoundUnaryExpr&>(expr).arg);

    case BoundExprKind::BINARY: {
      auto& bin = static_cast<BoundBinaryExpr&>(expr);
      return visit(bin.left) && visit(bin.right);
    }

    case BoundExprKind::BOOL:
      for (auto& arg : static_cast<BoundBoolExpr&>(expr).args) {
        if (!visit(arg)) {
          return false;
        }
      }
      return true;

    case BoundExprKind::NULL_TEST:
      return visit(static_cast<BoundNullTestExpr&>(expr).arg);

    case BoundExprKind::CAST:
      return visit(static_cast<BoundCastExpr&>(expr).arg);

    case BoundExprKind::CASE: {
      auto& cs = static_cast<BoundCaseExpr&>(expr);
      for (BoundCaseWhen& w : cs.whens) {
        if (!visit(w.cond) || !visit(w.result)) {
          return false;
        }
      }
      return visit(cs.else_expr);
    }

    case BoundExprKind::COALESCE:
      for (auto& arg : static_cast<BoundCoalesceExpr&>(expr).args) {
        if (!visit(arg)) {
          return false;
        }
      }
      return true;

    case BoundExprKind::SCALAR_FUNC:
      for (auto& arg : static_cast<BoundScalarFuncExpr&>(expr).args) {
        if (!visit(arg)) {
          return false;
        }
      }
      return true;

    case BoundExprKind::AGGREGATE: {
      auto& agg = static_cast<BoundAggExpr&>(expr);
      for (auto& arg : agg.args) {
        if (!visit(arg)) {
          return false;
        }
      }
      for (BoundOrderByItem& ob : agg.order_by) {
        if (!visit(ob.expr)) {
          return false;
        }
      }
      return visit(agg.filter_expr);
    }

    case BoundExprKind::GROUPING_FUNC: {
      auto& gf = static_cast<BoundGroupingExpr&>(expr);
      for (auto& arg : gf.args) {
        if (!visit(arg)) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::GAPFILL_FUNC:
      return visit(static_cast<BoundGapfillExpr&>(expr).arg);

    case BoundExprKind::WINDOW: {
      auto& w = static_cast<BoundWindowExpr&>(expr);
      for (auto& arg : w.args) {
        if (!visit(arg)) {
          return false;
        }
      }
      if (!visit(w.filter_expr)) {
        return false;
      }
      for (auto& p : w.partition_by) {
        if (!visit(p)) {
          return false;
        }
      }
      for (BoundOrderByItem& ob : w.order_by) {
        if (!visit(ob.expr)) {
          return false;
        }
      }
      return visit(w.frame.start.offset) && visit(w.frame.end.offset);
    }

    case BoundExprKind::SUBQUERY:
      return visit(static_cast<BoundSubqueryExpr&>(expr).test_expr);

    case BoundExprKind::JSON_EXPR: {
      auto& je = static_cast<BoundJsonExpr&>(expr);
      if (!visit(je.context_expr) || !visit(je.path_expr)) {
        return false;
      }
      for (auto& p : je.passing) {
        if (!visit(p.expr)) {
          return false;
        }
      }
      return visit(je.on_empty_expr) && visit(je.on_error_expr);
    }
  }

  return true;
}

// -----------------------------------------------------------------------------
// Pre-Order Expression Traversal & Transformation (Single Query Scope)
// -----------------------------------------------------------------------------

// Performs a pre-order traversal of `expr` within the current query scope
// (stopping at `BoundSubqueryExpr::subquery`), invoking `pre_fn(const BoundExpr&)`
// on each node.
//
// `pre_fn` may return `void`, `bool` (`false` = `VisitControl::STOP`), or
// `VisitControl` (`CONTINUE`, `SKIP_CHILDREN`, `STOP`). Returns `false` if
// aborted via `STOP`, or `true` otherwise.
template <typename Fn>
bool VisitBoundExpr(const BoundExpr& expr, Fn&& pre_fn) {
  const VisitControl ctrl = detail::InvokeVisitControl(pre_fn, expr);
  if (ctrl == VisitControl::STOP) {
    return false;
  }
  if (ctrl == VisitControl::SKIP_CHILDREN) {
    return true;
  }

  return ForEachChildExpr(expr, [&](const BoundExpr& child) -> bool {
    return VisitBoundExpr(child, pre_fn);
  });
}

// Returns true iff `pred(const BoundExpr&)` evaluates to true for at least one
// node in `expr` within the current query scope (short-circuiting on match).
template <typename Pred>
[[nodiscard]] bool AnyBoundExpr(const BoundExpr& expr, Pred&& pred) {
  bool matched = false;
  VisitBoundExpr(expr, [&](const BoundExpr& node) -> bool {
    if (pred(node)) {
      matched = true;
      return false;
    }
    return true;
  });
  return matched;
}

// Performs a pre-order in-place mutable traversal of `expr` within the current
// query scope, invoking `pre_fn(BoundExpr&)` on each node.
//
// `pre_fn` may return `void`, `bool` (`false` = `VisitControl::STOP`), or
// `VisitControl`. Returns `false` if aborted via `STOP`, or `true` otherwise.
template <typename Fn>
bool VisitBoundExprMut(BoundExpr& expr, Fn&& pre_fn) {
  const VisitControl ctrl = detail::InvokeVisitControl(pre_fn, expr);
  if (ctrl == VisitControl::STOP) {
    return false;
  }
  if (ctrl == VisitControl::SKIP_CHILDREN) {
    return true;
  }

  return ForEachChildExprMut(expr, [&](std::unique_ptr<BoundExpr>& child) {
    return VisitBoundExprMut(*child, pre_fn);
  });
}

// Performs a pre-order slot-replacing traversal over `expr` within the current
// query scope, invoking `pre_fn(std::unique_ptr<BoundExpr>&)` on each non-null
// slot.
//
// Returning `VisitControl::SKIP_CHILDREN` after replacing a slot prevents
// descending into the newly substituted subtree while still visiting siblings.
template <typename Fn>
bool TransformBoundExpr(std::unique_ptr<BoundExpr>& expr, Fn&& pre_fn) {
  if (expr == nullptr) {
    return true;
  }

  const VisitControl ctrl = detail::InvokeVisitControl(pre_fn, expr);
  if (ctrl == VisitControl::STOP) {
    return false;
  }
  if (ctrl == VisitControl::SKIP_CHILDREN || expr == nullptr) {
    return true;
  }

  return ForEachChildExprMut(*expr, [&](std::unique_ptr<BoundExpr>& child) {
    return TransformBoundExpr(child, pre_fn);
  });
}

// -----------------------------------------------------------------------------
// BoundTableRef & BoundSelect Expression Traversal
// -----------------------------------------------------------------------------

// Invokes `fn(const BoundTableRef&)` on every immediate child `BoundTableRef`
// of `ref` (`BoundJoinRef::{left, right}`). Does not descend into
// `BoundSubqueryTableRef::subquery`.
template <typename Fn>
bool ForEachChildTableRef(const BoundTableRef& ref, Fn&& fn) {
  auto visit = [&](const std::unique_ptr<BoundTableRef>& child) -> bool {
    if (child == nullptr) {
      return true;
    }
    return detail::InvokeChildBool(fn, *child);
  };

  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::SUBQUERY:
    case BoundTableRefKind::TABLE_FUNC:
    case BoundTableRefKind::JSON_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return true;

    case BoundTableRefKind::JOIN: {
      const auto& join = static_cast<const BoundJoinRef&>(ref);
      return visit(join.left) && visit(join.right);
    }
  }

  return true;
}

// Invokes `fn(std::unique_ptr<BoundTableRef>&)` on every non-null immediate
// child `BoundTableRef` slot of `ref`.
template <typename Fn>
bool ForEachChildTableRefMut(BoundTableRef& ref, Fn&& fn) {
  auto visit = [&](std::unique_ptr<BoundTableRef>& child) -> bool {
    if (child == nullptr) {
      return true;
    }
    return detail::InvokeChildBool(fn, child);
  };

  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::SUBQUERY:
    case BoundTableRefKind::TABLE_FUNC:
    case BoundTableRefKind::JSON_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return true;

    case BoundTableRefKind::JOIN: {
      auto& join = static_cast<BoundJoinRef&>(ref);
      return visit(join.left) && visit(join.right);
    }
  }

  return true;
}

template <typename ExprFn>
bool VisitBoundSelectAtDepth(const BoundSelect& sel, uint32_t depth,
                             ExprFn&& fn);

template <typename ExprFn>
bool VisitBoundSelectAtDepthMut(BoundSelect& sel, uint32_t depth, ExprFn&& fn);

namespace detail {

template <typename Fn, typename Arg>
inline bool InvokeDepthBool(Fn&& fn, Arg&& arg, uint32_t depth) {
  if constexpr (std::is_void_v<std::invoke_result_t<Fn&, Arg&&, uint32_t>>) {
    fn(std::forward<Arg>(arg), depth);
    return true;
  } else {
    return static_cast<bool>(fn(std::forward<Arg>(arg), depth));
  }
}

}  // namespace detail

// Depth-aware counterpart to `VisitBoundTableRefExprs`. Increments `depth`
// whenever entering a `LATERAL` `BoundSubqueryTableRef::subquery` or `LATERAL`
// `BoundTableFuncRef::args` so `BoundOuterColRefExpr::outer_depth` matching
// distinguishes sibling lateral references from enclosing outer-query scopes.
template <typename ExprFn>
bool VisitBoundTableRefAtDepth(const BoundTableRef& ref, uint32_t depth,
                               ExprFn&& fn) {
  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return true;

    case BoundTableRefKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryTableRef&>(ref);
      if (sub.subquery != nullptr) {
        return VisitBoundSelectAtDepth(
            *sub.subquery, sub.is_lateral ? (depth + 1) : depth, fn);
      }
      return true;
    }

    case BoundTableRefKind::JOIN: {
      const auto& join = static_cast<const BoundJoinRef&>(ref);
      if (join.left != nullptr &&
          !VisitBoundTableRefAtDepth(*join.left, depth, fn)) {
        return false;
      }
      if (join.right != nullptr &&
          !VisitBoundTableRefAtDepth(*join.right, depth, fn)) {
        return false;
      }
      if (join.condition != nullptr &&
          !detail::InvokeDepthBool(fn, *join.condition, depth)) {
        return false;
      }
      return true;
    }

    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(ref);
      const uint32_t arg_depth = tf.is_lateral ? (depth + 1) : depth;
      for (const auto& arg : tf.args) {
        if (arg != nullptr && !detail::InvokeDepthBool(fn, *arg, arg_depth)) {
          return false;
        }
      }
      return true;
    }

    case BoundTableRefKind::JSON_TABLE: {
      const auto& jt = static_cast<const BoundJsonTableRef&>(ref);
      const uint32_t arg_depth = jt.is_lateral ? (depth + 1) : depth;
      if (jt.context_expr != nullptr &&
          !detail::InvokeDepthBool(fn, *jt.context_expr, arg_depth)) {
        return false;
      }
      for (const BoundJsonPassingArg& p : jt.passing) {
        if (p.expr != nullptr &&
            !detail::InvokeDepthBool(fn, *p.expr, arg_depth)) {
          return false;
        }
      }
      auto walk_plan = [&](auto& self,
                           const BoundJsonTablePlanNode* plan) -> bool {
        if (plan == nullptr) {
          return true;
        }
        for (const BoundJsonTableColumn& col : plan->columns) {
          if (col.on_empty_expr != nullptr &&
              !detail::InvokeDepthBool(fn, *col.on_empty_expr, arg_depth)) {
            return false;
          }
          if (col.on_error_expr != nullptr &&
              !detail::InvokeDepthBool(fn, *col.on_error_expr, arg_depth)) {
            return false;
          }
        }
        for (const auto& child : plan->nested_children) {
          if (!self(self, child.get())) {
            return false;
          }
        }
        return true;
      };
      return walk_plan(walk_plan, jt.root_plan.get());
    }
  }

  return true;
}

// Mutable counterpart to `VisitBoundTableRefAtDepth`.
template <typename ExprFn>
bool VisitBoundTableRefAtDepthMut(BoundTableRef& ref, uint32_t depth,
                                  ExprFn&& fn) {
  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return true;

    case BoundTableRefKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryTableRef&>(ref);
      if (sub.subquery != nullptr) {
        return VisitBoundSelectAtDepthMut(
            *sub.subquery, sub.is_lateral ? (depth + 1) : depth, fn);
      }
      return true;
    }

    case BoundTableRefKind::JOIN: {
      auto& join = static_cast<BoundJoinRef&>(ref);
      if (join.left != nullptr &&
          !VisitBoundTableRefAtDepthMut(*join.left, depth, fn)) {
        return false;
      }
      if (join.right != nullptr &&
          !VisitBoundTableRefAtDepthMut(*join.right, depth, fn)) {
        return false;
      }
      if (join.condition != nullptr &&
          !detail::InvokeDepthBool(fn, join.condition, depth)) {
        return false;
      }
      return true;
    }

    case BoundTableRefKind::TABLE_FUNC: {
      auto& tf = static_cast<BoundTableFuncRef&>(ref);
      const uint32_t arg_depth = tf.is_lateral ? (depth + 1) : depth;
      for (auto& arg : tf.args) {
        if (arg != nullptr && !detail::InvokeDepthBool(fn, arg, arg_depth)) {
          return false;
        }
      }
      return true;
    }

    case BoundTableRefKind::JSON_TABLE: {
      auto& jt = static_cast<BoundJsonTableRef&>(ref);
      const uint32_t arg_depth = jt.is_lateral ? (depth + 1) : depth;
      if (jt.context_expr != nullptr &&
          !detail::InvokeDepthBool(fn, jt.context_expr, arg_depth)) {
        return false;
      }
      for (BoundJsonPassingArg& p : jt.passing) {
        if (p.expr != nullptr &&
            !detail::InvokeDepthBool(fn, p.expr, arg_depth)) {
          return false;
        }
      }
      auto walk_plan = [&](auto& self, BoundJsonTablePlanNode* plan) -> bool {
        if (plan == nullptr) {
          return true;
        }
        for (BoundJsonTableColumn& col : plan->columns) {
          if (col.on_empty_expr != nullptr &&
              !detail::InvokeDepthBool(fn, col.on_empty_expr, arg_depth)) {
            return false;
          }
          if (col.on_error_expr != nullptr &&
              !detail::InvokeDepthBool(fn, col.on_error_expr, arg_depth)) {
            return false;
          }
        }
        for (auto& child : plan->nested_children) {
          if (!self(self, child.get())) {
            return false;
          }
        }
        return true;
      };
      return walk_plan(walk_plan, jt.root_plan.get());
    }
  }

  return true;
}

// Depth-aware counterpart to `VisitBoundSelectExprs`, passing
// `(const BoundExpr&, uint32_t current_depth)` to `fn` and incrementing
// `current_depth` across `LATERAL` `FROM` subqueries / table functions.
template <typename ExprFn>
bool VisitBoundSelectAtDepth(const BoundSelect& sel, uint32_t depth,
                             ExprFn&& fn) {
  auto visit = [&](const std::unique_ptr<BoundExpr>& expr) -> bool {
    if (expr == nullptr) {
      return true;
    }
    return detail::InvokeDepthBool(fn, *expr, depth);
  };

  if (sel.set_left != nullptr &&
      !VisitBoundSelectAtDepth(*sel.set_left, depth, fn)) {
    return false;
  }
  if (sel.set_right != nullptr &&
      !VisitBoundSelectAtDepth(*sel.set_right, depth, fn)) {
    return false;
  }

  for (const auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->query != nullptr &&
        !VisitBoundSelectAtDepth(*cte->query, depth, fn)) {
      return false;
    }
    if (cte->anchor_query != nullptr &&
        !VisitBoundSelectAtDepth(*cte->anchor_query, depth, fn)) {
      return false;
    }
    if (cte->recursive_query != nullptr &&
        !VisitBoundSelectAtDepth(*cte->recursive_query, depth, fn)) {
      return false;
    }
    for (const BoundOrderByItem& ob : cte->recursive_order_by) {
      if (!visit(ob.expr)) {
        return false;
      }
    }
    if (!visit(cte->recursive_limit) || !visit(cte->recursive_offset)) {
      return false;
    }
  }

  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      if (!visit(cell)) {
        return false;
      }
    }
  }

  if (sel.from_ref != nullptr &&
      !VisitBoundTableRefAtDepth(*sel.from_ref, depth, fn)) {
    return false;
  }
  if (!visit(sel.where_expr)) {
    return false;
  }

  for (const BoundSelectItem& item : sel.select_list) {
    if (!visit(item.expr)) {
      return false;
    }
  }
  for (const auto& gb : sel.group_by) {
    if (!visit(gb)) {
      return false;
    }
  }
  for (const auto& agg : sel.aggregates) {
    if (agg != nullptr && !detail::InvokeDepthBool(fn, *agg, depth)) {
      return false;
    }
  }
  for (const auto& gf : sel.grouping_funcs) {
    if (gf != nullptr && !detail::InvokeDepthBool(fn, *gf, depth)) {
      return false;
    }
  }
  if (sel.gapfill_spec.has_value()) {
    const BoundGapfillSpec& gs = *sel.gapfill_spec;
    if (!visit(gs.bucket_expr) || !visit(gs.ts_expr) || !visit(gs.width_expr) ||
        !visit(gs.start_expr) || !visit(gs.finish_expr) ||
        !visit(gs.origin_expr) || !visit(gs.offset_expr) ||
        !visit(gs.timezone_expr)) {
      return false;
    }
  }
  for (const auto& gfe : sel.gapfill_exprs) {
    if (gfe != nullptr && !detail::InvokeDepthBool(fn, *gfe, depth)) {
      return false;
    }
  }
  if (!visit(sel.having_expr)) {
    return false;
  }
  for (const auto& w : sel.windows) {
    if (w != nullptr && !detail::InvokeDepthBool(fn, *w, depth)) {
      return false;
    }
  }
  for (const BoundOrderByItem& ob : sel.order_by) {
    if (!visit(ob.expr)) {
      return false;
    }
  }

  return !static_cast<bool>(!visit(sel.limit) || !visit(sel.offset));
}

// Mutable counterpart to `VisitBoundSelectAtDepth`.
template <typename ExprFn>
bool VisitBoundSelectAtDepthMut(BoundSelect& sel, uint32_t depth, ExprFn&& fn) {
  auto visit = [&](std::unique_ptr<BoundExpr>& expr) -> bool {
    if (expr == nullptr) {
      return true;
    }
    return detail::InvokeDepthBool(fn, expr, depth);
  };

  if (sel.set_left != nullptr &&
      !VisitBoundSelectAtDepthMut(*sel.set_left, depth, fn)) {
    return false;
  }
  if (sel.set_right != nullptr &&
      !VisitBoundSelectAtDepthMut(*sel.set_right, depth, fn)) {
    return false;
  }

  for (auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->query != nullptr &&
        !VisitBoundSelectAtDepthMut(*cte->query, depth, fn)) {
      return false;
    }
    if (cte->anchor_query != nullptr &&
        !VisitBoundSelectAtDepthMut(*cte->anchor_query, depth, fn)) {
      return false;
    }
    if (cte->recursive_query != nullptr &&
        !VisitBoundSelectAtDepthMut(*cte->recursive_query, depth, fn)) {
      return false;
    }
    for (BoundOrderByItem& ob : cte->recursive_order_by) {
      if (!visit(ob.expr)) {
        return false;
      }
    }
    if (!visit(cte->recursive_limit) || !visit(cte->recursive_offset)) {
      return false;
    }
  }

  for (auto& row : sel.values_rows) {
    for (auto& cell : row) {
      if (!visit(cell)) {
        return false;
      }
    }
  }

  if (sel.from_ref != nullptr &&
      !VisitBoundTableRefAtDepthMut(*sel.from_ref, depth, fn)) {
    return false;
  }
  if (!visit(sel.where_expr)) {
    return false;
  }

  for (BoundSelectItem& item : sel.select_list) {
    if (!visit(item.expr)) {
      return false;
    }
  }
  for (auto& gb : sel.group_by) {
    if (!visit(gb)) {
      return false;
    }
  }
  for (auto& agg : sel.aggregates) {
    if (agg != nullptr) {
      for (auto& arg : agg->args) {
        if (!visit(arg)) {
          return false;
        }
      }
      if (!visit(agg->filter_expr)) {
        return false;
      }
    }
  }
  for (auto& gf : sel.grouping_funcs) {
    if (gf != nullptr) {
      for (auto& arg : gf->args) {
        if (!visit(arg)) {
          return false;
        }
      }
    }
  }
  if (sel.gapfill_spec.has_value()) {
    BoundGapfillSpec& gs = *sel.gapfill_spec;
    if (!visit(gs.bucket_expr) || !visit(gs.ts_expr) || !visit(gs.width_expr) ||
        !visit(gs.start_expr) || !visit(gs.finish_expr) ||
        !visit(gs.origin_expr) || !visit(gs.offset_expr) ||
        !visit(gs.timezone_expr)) {
      return false;
    }
  }
  for (auto& gfe : sel.gapfill_exprs) {
    if (gfe != nullptr && !visit(gfe->arg)) {
      return false;
    }
  }
  if (!visit(sel.having_expr)) {
    return false;
  }
  for (auto& w : sel.windows) {
    if (w != nullptr) {
      if (!ForEachChildExprMut(*w, [&](std::unique_ptr<BoundExpr>& child) {
            return detail::InvokeDepthBool(fn, child, depth);
          })) {
        return false;
      }
    }
  }
  for (BoundOrderByItem& ob : sel.order_by) {
    if (!visit(ob.expr)) {
      return false;
    }
  }

  return !static_cast<bool>(!visit(sel.limit) || !visit(sel.offset));
}

template <typename ExprFn>
bool VisitBoundSelectExprs(const BoundSelect& sel, ExprFn&& fn);

template <typename ExprFn>
bool VisitBoundSelectExprsMut(BoundSelect& sel, ExprFn&& fn);

// Traverses every expression attached to `ref` (`JOIN::condition`,
// `TABLE_FUNC::args`, child `JOIN` branches, and same-correlation-depth
// `SUBQUERY::subquery` derived tables), invoking `fn(const BoundExpr&)` on
// each clause-level expression.
//
// Supports callbacks returning `void` or `bool` (`false` aborts immediately).
template <typename ExprFn>
bool VisitBoundTableRefExprs(const BoundTableRef& ref, ExprFn&& fn) {
  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return true;

    case BoundTableRefKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryTableRef&>(ref);
      if (sub.subquery != nullptr) {
        return VisitBoundSelectExprs(*sub.subquery, fn);
      }
      return true;
    }

    case BoundTableRefKind::JOIN: {
      const auto& join = static_cast<const BoundJoinRef&>(ref);
      if (join.left != nullptr && !VisitBoundTableRefExprs(*join.left, fn)) {
        return false;
      }
      if (join.right != nullptr && !VisitBoundTableRefExprs(*join.right, fn)) {
        return false;
      }
      if (join.condition != nullptr &&
          !detail::InvokeChildBool(fn, *join.condition)) {
        return false;
      }
      return true;
    }

    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(ref);
      for (const auto& arg : tf.args) {
        if (arg != nullptr && !detail::InvokeChildBool(fn, *arg)) {
          return false;
        }
      }
      return true;
    }

    case BoundTableRefKind::JSON_TABLE: {
      const auto& jt = static_cast<const BoundJsonTableRef&>(ref);
      if (jt.context_expr != nullptr &&
          !detail::InvokeChildBool(fn, *jt.context_expr)) {
        return false;
      }
      for (const BoundJsonPassingArg& p : jt.passing) {
        if (p.expr != nullptr && !detail::InvokeChildBool(fn, *p.expr)) {
          return false;
        }
      }
      auto walk_plan = [&](auto& self,
                           const BoundJsonTablePlanNode* plan) -> bool {
        if (plan == nullptr) {
          return true;
        }
        for (const BoundJsonTableColumn& col : plan->columns) {
          if (col.on_empty_expr != nullptr &&
              !detail::InvokeChildBool(fn, *col.on_empty_expr)) {
            return false;
          }
          if (col.on_error_expr != nullptr &&
              !detail::InvokeChildBool(fn, *col.on_error_expr)) {
            return false;
          }
        }
        for (const auto& child : plan->nested_children) {
          if (!self(self, child.get())) {
            return false;
          }
        }
        return true;
      };
      return walk_plan(walk_plan, jt.root_plan.get());
    }
  }

  return true;
}

// Mutable counterpart to `VisitBoundTableRefExprs`, passing each non-null
// `std::unique_ptr<BoundExpr>&` slot to `fn`.
template <typename ExprFn>
bool VisitBoundTableRefExprsMut(BoundTableRef& ref, ExprFn&& fn) {
  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::CTE_SCAN:
    case BoundTableRefKind::WORK_TABLE:
      return true;

    case BoundTableRefKind::SUBQUERY: {
      auto& sub = static_cast<BoundSubqueryTableRef&>(ref);
      if (sub.subquery != nullptr) {
        return VisitBoundSelectExprsMut(*sub.subquery, fn);
      }
      return true;
    }

    case BoundTableRefKind::JOIN: {
      auto& join = static_cast<BoundJoinRef&>(ref);
      if (join.left != nullptr && !VisitBoundTableRefExprsMut(*join.left, fn)) {
        return false;
      }
      if (join.right != nullptr &&
          !VisitBoundTableRefExprsMut(*join.right, fn)) {
        return false;
      }
      if (join.condition != nullptr &&
          !detail::InvokeChildBool(fn, join.condition)) {
        return false;
      }
      return true;
    }

    case BoundTableRefKind::TABLE_FUNC: {
      auto& tf = static_cast<BoundTableFuncRef&>(ref);
      for (auto& arg : tf.args) {
        if (arg != nullptr && !detail::InvokeChildBool(fn, arg)) {
          return false;
        }
      }
      return true;
    }

    case BoundTableRefKind::JSON_TABLE: {
      auto& jt = static_cast<BoundJsonTableRef&>(ref);
      if (jt.context_expr != nullptr &&
          !detail::InvokeChildBool(fn, jt.context_expr)) {
        return false;
      }
      for (BoundJsonPassingArg& p : jt.passing) {
        if (p.expr != nullptr && !detail::InvokeChildBool(fn, p.expr)) {
          return false;
        }
      }
      auto walk_plan = [&](auto& self, BoundJsonTablePlanNode* plan) -> bool {
        if (plan == nullptr) {
          return true;
        }
        for (BoundJsonTableColumn& col : plan->columns) {
          if (col.on_empty_expr != nullptr &&
              !detail::InvokeChildBool(fn, col.on_empty_expr)) {
            return false;
          }
          if (col.on_error_expr != nullptr &&
              !detail::InvokeChildBool(fn, col.on_error_expr)) {
            return false;
          }
        }
        for (auto& child : plan->nested_children) {
          if (!self(self, child.get())) {
            return false;
          }
        }
        return true;
      };
      return walk_plan(walk_plan, jt.root_plan.get());
    }
  }

  return true;
}

// Traverses every expression slot across `sel` (`set_left`, `set_right`,
// `values_rows`, `from_ref` joins/subqueries/table_funcs, `where_expr`,
// `select_list`, `group_by`, `aggregates`, `having_expr`, `order_by`,
// `limit`, and `offset`), invoking `fn(const BoundExpr&)` on each clause-level
// expression.
//
// Callers may descend into `BoundSubqueryExpr::subquery` from within `fn`
// (incrementing correlation depth) while derived tables in `from_ref` stay at
// the same correlation depth automatically.
template <typename ExprFn>
bool VisitBoundSelectExprs(const BoundSelect& sel, ExprFn&& fn) {
  auto visit = [&](const std::unique_ptr<BoundExpr>& expr) -> bool {
    if (expr == nullptr) {
      return true;
    }
    return detail::InvokeChildBool(fn, *expr);
  };

  if (sel.set_left != nullptr && !VisitBoundSelectExprs(*sel.set_left, fn)) {
    return false;
  }
  if (sel.set_right != nullptr && !VisitBoundSelectExprs(*sel.set_right, fn)) {
    return false;
  }

  for (const auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->query != nullptr && !VisitBoundSelectExprs(*cte->query, fn)) {
      return false;
    }
    if (cte->anchor_query != nullptr &&
        !VisitBoundSelectExprs(*cte->anchor_query, fn)) {
      return false;
    }
    if (cte->recursive_query != nullptr &&
        !VisitBoundSelectExprs(*cte->recursive_query, fn)) {
      return false;
    }
    for (const BoundOrderByItem& ob : cte->recursive_order_by) {
      if (!visit(ob.expr)) {
        return false;
      }
    }
    if (!visit(cte->recursive_limit) || !visit(cte->recursive_offset)) {
      return false;
    }
  }

  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      if (!visit(cell)) {
        return false;
      }
    }
  }

  if (sel.from_ref != nullptr && !VisitBoundTableRefExprs(*sel.from_ref, fn)) {
    return false;
  }
  if (!visit(sel.where_expr)) {
    return false;
  }

  for (const BoundSelectItem& item : sel.select_list) {
    if (!visit(item.expr)) {
      return false;
    }
  }
  for (const auto& gb : sel.group_by) {
    if (!visit(gb)) {
      return false;
    }
  }
  for (const auto& agg : sel.aggregates) {
    if (agg != nullptr && !detail::InvokeChildBool(fn, *agg)) {
      return false;
    }
  }
  for (const auto& gf : sel.grouping_funcs) {
    if (gf != nullptr && !detail::InvokeChildBool(fn, *gf)) {
      return false;
    }
  }
  if (sel.gapfill_spec.has_value()) {
    const BoundGapfillSpec& gs = *sel.gapfill_spec;
    if (!visit(gs.bucket_expr) || !visit(gs.ts_expr) || !visit(gs.width_expr) ||
        !visit(gs.start_expr) || !visit(gs.finish_expr) ||
        !visit(gs.origin_expr) || !visit(gs.offset_expr) ||
        !visit(gs.timezone_expr)) {
      return false;
    }
  }
  for (const auto& gfe : sel.gapfill_exprs) {
    if (gfe != nullptr && !detail::InvokeChildBool(fn, *gfe)) {
      return false;
    }
  }
  if (!visit(sel.having_expr)) {
    return false;
  }
  for (const auto& w : sel.windows) {
    if (w != nullptr && !detail::InvokeChildBool(fn, *w)) {
      return false;
    }
  }
  for (const BoundOrderByItem& ob : sel.order_by) {
    if (!visit(ob.expr)) {
      return false;
    }
  }

  return !static_cast<bool>(!visit(sel.limit) || !visit(sel.offset));
}

// Mutable counterpart to `VisitBoundSelectExprs`, passing every replaceable
// `std::unique_ptr<BoundExpr>&` slot across `sel` to `fn`.
//
// Note: Because `sel.aggregates` stores `std::unique_ptr<BoundAggExpr>`
// (whose slots cannot be replaced by arbitrary `BoundExpr` kinds), this helper
// invokes `fn` on each aggregate's `args` expression slots directly.
template <typename ExprFn>
bool VisitBoundSelectExprsMut(BoundSelect& sel, ExprFn&& fn) {
  auto visit = [&](std::unique_ptr<BoundExpr>& expr) -> bool {
    if (expr == nullptr) {
      return true;
    }
    return detail::InvokeChildBool(fn, expr);
  };

  if (sel.set_left != nullptr && !VisitBoundSelectExprsMut(*sel.set_left, fn)) {
    return false;
  }
  if (sel.set_right != nullptr &&
      !VisitBoundSelectExprsMut(*sel.set_right, fn)) {
    return false;
  }

  for (auto& cte : sel.ctes) {
    if (cte == nullptr) {
      continue;
    }
    if (cte->query != nullptr && !VisitBoundSelectExprsMut(*cte->query, fn)) {
      return false;
    }
    if (cte->anchor_query != nullptr &&
        !VisitBoundSelectExprsMut(*cte->anchor_query, fn)) {
      return false;
    }
    if (cte->recursive_query != nullptr &&
        !VisitBoundSelectExprsMut(*cte->recursive_query, fn)) {
      return false;
    }
    for (BoundOrderByItem& ob : cte->recursive_order_by) {
      if (!visit(ob.expr)) {
        return false;
      }
    }
    if (!visit(cte->recursive_limit) || !visit(cte->recursive_offset)) {
      return false;
    }
  }

  for (auto& row : sel.values_rows) {
    for (auto& cell : row) {
      if (!visit(cell)) {
        return false;
      }
    }
  }

  if (sel.from_ref != nullptr &&
      !VisitBoundTableRefExprsMut(*sel.from_ref, fn)) {
    return false;
  }
  if (!visit(sel.where_expr)) {
    return false;
  }

  for (BoundSelectItem& item : sel.select_list) {
    if (!visit(item.expr)) {
      return false;
    }
  }
  for (auto& gb : sel.group_by) {
    if (!visit(gb)) {
      return false;
    }
  }
  for (auto& agg : sel.aggregates) {
    if (agg != nullptr) {
      for (auto& arg : agg->args) {
        if (!visit(arg)) {
          return false;
        }
      }
      if (!visit(agg->filter_expr)) {
        return false;
      }
    }
  }
  for (auto& gf : sel.grouping_funcs) {
    if (gf != nullptr) {
      for (auto& arg : gf->args) {
        if (!visit(arg)) {
          return false;
        }
      }
    }
  }
  if (sel.gapfill_spec.has_value()) {
    BoundGapfillSpec& gs = *sel.gapfill_spec;
    if (!visit(gs.bucket_expr) || !visit(gs.ts_expr) || !visit(gs.width_expr) ||
        !visit(gs.start_expr) || !visit(gs.finish_expr) ||
        !visit(gs.origin_expr) || !visit(gs.offset_expr) ||
        !visit(gs.timezone_expr)) {
      return false;
    }
  }
  for (auto& gfe : sel.gapfill_exprs) {
    if (gfe != nullptr && !visit(gfe->arg)) {
      return false;
    }
  }
  if (!visit(sel.having_expr)) {
    return false;
  }
  for (auto& w : sel.windows) {
    if (w != nullptr) {
      if (!ForEachChildExprMut(*w, fn)) {
        return false;
      }
    }
  }
  for (BoundOrderByItem& ob : sel.order_by) {
    if (!visit(ob.expr)) {
      return false;
    }
  }

  return !static_cast<bool>(!visit(sel.limit) || !visit(sel.offset));
}

// -----------------------------------------------------------------------------
// Canonical Equality, Cloning & Outer-Reference Collection Utilities
// -----------------------------------------------------------------------------

// Structural equality over two `BoundExpr` trees (handling `NaN == NaN` for
// `FLOAT8`, ignoring cosmetic `col_name` and `subquery_id`, and comparing
// nested `BoundSubqueryExpr::subquery` via `BoundSelectEquals`).
[[nodiscard]] bool BoundExprEquals(const BoundExpr& a,
                                   const BoundExpr& b) noexcept;

// Structural equality over two nullable `BoundTableRef` trees.
[[nodiscard]] bool BoundTableRefEquals(const BoundTableRef* a,
                                       const BoundTableRef* b) noexcept;

// Structural equality over two `BoundSelect` trees.
[[nodiscard]] bool BoundSelectEquals(const BoundSelect& a,
                                     const BoundSelect& b) noexcept;

// Deep-copies a `BoundTableRef` tree (including nested derived-table selects).
[[nodiscard]] std::unique_ptr<BoundTableRef> CloneBoundTableRef(
    const BoundTableRef& ref);

// Deep-copies a `BoundSelect` tree (used by `BoundSubqueryExpr::Clone` and
// derived-table cloning).
[[nodiscard]] std::unique_ptr<BoundSelect> CloneBoundSelect(
    const BoundSelect& src);

// Collects all logical `BoundOuterColRefExpr::binding` values pointing at
// `target_depth` relative to `sel` into `*out_bindings`, and sets
// `*out_any_outer_ref = true` if ANY outer reference at depth `>= target_depth`
// exists anywhere inside `sel` (including nested subqueries).
void CollectSelectOuterBindings(const BoundSelect& sel, uint32_t target_depth,
                                std::set<ColumnBinding>* out_bindings,
                                bool* out_any_outer_ref);

// Recomputes `BoundSubqueryExpr::outer_col_bindings` (depth-1 outer refs in
// the immediate enclosing scope) and `is_correlated` from `sub->subquery`.
void RefreshSubqueryOuterRefs(BoundSubqueryExpr* sub);

// Returns true if `expr` or any same-scope descendant is an unresolved
// `BoundParamExpr` (`return_type.id == TypeId::SQL_NULL`). Used by aggregate
// binders and `BindFuncCall` to defer type rejection / `collected_aggs`
// recording during pass 1 of `Binder::BindWithParams` even when `$n` is wrapped
// in a scalar operator such as `SUM(-$1)` or `BOOL_AND(NOT $1)`.
[[nodiscard]] inline bool ContainsUnresolvedParam(const BoundExpr& expr) {
  return AnyBoundExpr(expr, [](const BoundExpr& node) {
    return node.kind == BoundExprKind::PARAM &&
           node.return_type.id == TypeId::SQL_NULL;
  });
}

}  // namespace rocksql
