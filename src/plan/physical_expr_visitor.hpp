#pragma once

// =============================================================================
// plan/physical_expr_visitor.hpp — Exhaustive PhysicalExpr Visitors
// =============================================================================
//
// Centralizes exhaustive 13-arm structural traversal over `PhysicalExpr` trees
// in `rocksql_plan` (zero `binder/` or `parser/` includes).
//
// Exhaustiveness Guarantee:
//   `ForEachPhysicalChildExpr` and `ForEachPhysicalChildExprMut` intentionally
//   omit `default:` labels so `-Wswitch` fails at compile time if any new
//   `PhysicalExprKind` is added without updating them.
//
// Scope-Boundary Invariant:
//   All visitors descend into `PhysicalSubqueryExpr::test_expr` and STOP at
//   `PhysicalSubqueryExpr::compiled_plan` (callers walking nested physical
//   subplans explicitly inspect `sub.compiled_plan`).
// =============================================================================

#include <memory>
#include <type_traits>
#include <utility>

#include "common/base/expr_enums.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql {

namespace physical_expr_detail {

template <typename Fn, typename Arg>
[[nodiscard]] VisitControl InvokePhysicalVisitControl(Fn& fn, Arg&& arg) {
  using Ret = std::invoke_result_t<Fn&, Arg&&>;
  if constexpr (std::is_void_v<Ret>) {
    fn(std::forward<Arg>(arg));
    return VisitControl::CONTINUE;
  } else if constexpr (std::is_same_v<Ret, bool>) {
    return fn(std::forward<Arg>(arg)) ? VisitControl::CONTINUE
                                      : VisitControl::STOP;
  } else {
    static_assert(std::is_same_v<Ret, VisitControl>,
                  "Visitor callback must return void, bool, or VisitControl");
    return fn(std::forward<Arg>(arg));
  }
}

}  // namespace physical_expr_detail

// -----------------------------------------------------------------------------
// Exhaustive Immediate-Child Iteration (Const & Mutable)
// -----------------------------------------------------------------------------

// Invokes `fn(const PhysicalExpr&)` on every non-null immediate child of `expr`.
// Returns `false` if `fn` requested `VisitControl::STOP`, `true` otherwise.
template <typename Fn>
bool ForEachPhysicalChildExpr(const PhysicalExpr& expr, Fn&& fn) {
  auto invoke = [&fn](const PhysicalExpr* child) -> bool {
    if (child == nullptr) {
      return true;
    }
    return physical_expr_detail::InvokePhysicalVisitControl(fn, *child) !=
           VisitControl::STOP;
  };

  switch (expr.kind) {
    case PhysicalExprKind::CONSTANT:
    case PhysicalExprKind::PARAM:
    case PhysicalExprKind::COLUMN_REF:
    case PhysicalExprKind::OUTER_COLUMN_REF:
      return true;

    case PhysicalExprKind::UNARY:
      return invoke(static_cast<const PhysicalUnaryExpr&>(expr).arg.get());

    case PhysicalExprKind::BINARY: {
      const auto& bin = static_cast<const PhysicalBinaryExpr&>(expr);
      return invoke(bin.left.get()) && invoke(bin.right.get());
    }

    case PhysicalExprKind::BOOL: {
      const auto& b = static_cast<const PhysicalBoolExpr&>(expr);
      for (const auto& arg : b.args) {
        if (!invoke(arg.get())) {
          return false;
        }
      }
      return true;
    }

    case PhysicalExprKind::NULL_TEST:
      return invoke(static_cast<const PhysicalNullTestExpr&>(expr).arg.get());

    case PhysicalExprKind::CAST:
      return invoke(static_cast<const PhysicalCastExpr&>(expr).arg.get());

    case PhysicalExprKind::CASE: {
      const auto& c = static_cast<const PhysicalCaseExpr&>(expr);
      for (const PhysicalCaseWhen& w : c.whens) {
        if (!invoke(w.cond.get()) || !invoke(w.result.get())) {
          return false;
        }
      }
      return invoke(c.else_expr.get());
    }

    case PhysicalExprKind::COALESCE: {
      const auto& c = static_cast<const PhysicalCoalesceExpr&>(expr);
      for (const auto& arg : c.args) {
        if (!invoke(arg.get())) {
          return false;
        }
      }
      return true;
    }

    case PhysicalExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(expr);
      for (const auto& arg : sf.args) {
        if (!invoke(arg.get())) {
          return false;
        }
      }
      return true;
    }

    case PhysicalExprKind::SUBQUERY:
      return invoke(
          static_cast<const PhysicalSubqueryExpr&>(expr).test_expr.get());

    case PhysicalExprKind::JSON_EXPR: {
      const auto& je = static_cast<const PhysicalJsonExpr&>(expr);
      if (!invoke(je.context_expr.get()) || !invoke(je.path_expr.get())) {
        return false;
      }
      for (const auto& p : je.passing) {
        if (!invoke(p.expr.get())) {
          return false;
        }
      }
      return invoke(je.on_empty_expr.get()) && invoke(je.on_error_expr.get());
    }
  }

  return true;
}

// Invokes `fn(std::unique_ptr<PhysicalExpr>&)` on every immediate child slot of
// `expr` (including null slots so transformers may inspect or replace them).
template <typename Fn>
bool ForEachPhysicalChildExprMut(PhysicalExpr& expr, Fn&& fn) {
  auto invoke = [&fn](std::unique_ptr<PhysicalExpr>& slot) -> bool {
    return physical_expr_detail::InvokePhysicalVisitControl(fn, slot) !=
           VisitControl::STOP;
  };

  switch (expr.kind) {
    case PhysicalExprKind::CONSTANT:
    case PhysicalExprKind::PARAM:
    case PhysicalExprKind::COLUMN_REF:
    case PhysicalExprKind::OUTER_COLUMN_REF:
      return true;

    case PhysicalExprKind::UNARY:
      return invoke(static_cast<PhysicalUnaryExpr&>(expr).arg);

    case PhysicalExprKind::BINARY: {
      auto& bin = static_cast<PhysicalBinaryExpr&>(expr);
      return invoke(bin.left) && invoke(bin.right);
    }

    case PhysicalExprKind::BOOL: {
      auto& b = static_cast<PhysicalBoolExpr&>(expr);
      for (auto& arg : b.args) {
        if (!invoke(arg)) {
          return false;
        }
      }
      return true;
    }

    case PhysicalExprKind::NULL_TEST:
      return invoke(static_cast<PhysicalNullTestExpr&>(expr).arg);

    case PhysicalExprKind::CAST:
      return invoke(static_cast<PhysicalCastExpr&>(expr).arg);

    case PhysicalExprKind::CASE: {
      auto& c = static_cast<PhysicalCaseExpr&>(expr);
      for (PhysicalCaseWhen& w : c.whens) {
        if (!invoke(w.cond) || !invoke(w.result)) {
          return false;
        }
      }
      return invoke(c.else_expr);
    }

    case PhysicalExprKind::COALESCE: {
      auto& c = static_cast<PhysicalCoalesceExpr&>(expr);
      for (auto& arg : c.args) {
        if (!invoke(arg)) {
          return false;
        }
      }
      return true;
    }

    case PhysicalExprKind::SCALAR_FUNC: {
      auto& sf = static_cast<PhysicalScalarFuncExpr&>(expr);
      for (auto& arg : sf.args) {
        if (!invoke(arg)) {
          return false;
        }
      }
      return true;
    }

    case PhysicalExprKind::SUBQUERY:
      return invoke(static_cast<PhysicalSubqueryExpr&>(expr).test_expr);

    case PhysicalExprKind::JSON_EXPR: {
      auto& je = static_cast<PhysicalJsonExpr&>(expr);
      if (!invoke(je.context_expr) || !invoke(je.path_expr)) {
        return false;
      }
      for (auto& p : je.passing) {
        if (!invoke(p.expr)) {
          return false;
        }
      }
      return invoke(je.on_empty_expr) && invoke(je.on_error_expr);
    }
  }

  return true;
}

// -----------------------------------------------------------------------------
// Pre-Order Tree Visitors, Predicates & Bottom-Up Transformers
// -----------------------------------------------------------------------------

// Pre-order traversal over `expr` and all same-scope descendants.
// Returns `false` if short-circuited via `VisitControl::STOP` / `false`.
template <typename Fn>
bool VisitPhysicalExpr(const PhysicalExpr& expr, Fn&& fn) {
  const VisitControl ctrl =
      physical_expr_detail::InvokePhysicalVisitControl(fn, expr);
  if (ctrl == VisitControl::STOP) {
    return false;
  }
  if (ctrl == VisitControl::SKIP_CHILDREN) {
    return true;
  }

  return ForEachPhysicalChildExpr(expr, [&fn](const PhysicalExpr& child) {
    return VisitPhysicalExpr(child, fn);
  });
}

// Mutable pre-order traversal over `expr` and all same-scope descendants.
template <typename Fn>
bool VisitPhysicalExprMut(PhysicalExpr& expr, Fn&& fn) {
  const VisitControl ctrl =
      physical_expr_detail::InvokePhysicalVisitControl(fn, expr);
  if (ctrl == VisitControl::STOP) {
    return false;
  }
  if (ctrl == VisitControl::SKIP_CHILDREN) {
    return true;
  }

  return ForEachPhysicalChildExprMut(
      expr, [&fn](std::unique_ptr<PhysicalExpr>& child) {
        if (child == nullptr) {
          return true;
        }
        return VisitPhysicalExprMut(*child, fn);
      });
}

// Returns `true` iff `pred(const PhysicalExpr&)` returns `true` for `expr` or
// any same-scope descendant (short-circuits immediately on first match).
template <typename Pred>
[[nodiscard]] bool AnyPhysicalExpr(const PhysicalExpr& expr, Pred&& pred) {
  bool found = false;
  VisitPhysicalExpr(expr, [&](const PhysicalExpr& node) -> bool {
    if (pred(node)) {
      found = true;
      return false;
    }
    return true;
  });
  return found;
}

// Bottom-up ownership-preserving transformer: transforms every child first,
// then invokes `fn(std::unique_ptr<PhysicalExpr>) -> std::unique_ptr<PhysicalExpr>`
// on the parent node.
template <typename Fn>
[[nodiscard]] std::unique_ptr<PhysicalExpr> TransformPhysicalExpr(
    std::unique_ptr<PhysicalExpr> expr, Fn&& fn) {
  if (expr == nullptr) {
    return nullptr;
  }

  ForEachPhysicalChildExprMut(*expr, [&fn](std::unique_ptr<PhysicalExpr>& ch) {
    if (ch != nullptr) {
      ch = TransformPhysicalExpr(std::move(ch), fn);
    }
  });
  return fn(std::move(expr));
}

}  // namespace rocksql
