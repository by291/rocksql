#pragma once

// =============================================================================
// parser/ast_visitor.hpp — Generic Child Iteration & Pre-Order AST Expr Walkers
// =============================================================================
//
// Centralizes exhaustive traversal over RockSQL's 15 `ast::ExprKind` node
// variants so callers in `binder/`, `ddl/`, and `server/` never duplicate
// 15-arm `switch (expr.kind)` ladders:
//
//   - `ForEachChildExpr(const Expr&, Fn&&)` / `ForEachChildExpr(Expr&, Fn&&)`:
//     Invokes `fn(child_ptr)` for every direct non-null child `ast::Expr`
//     (including `CASE` arms, `FUNC_CALL` args / `FILTER` / `OVER` partition,
//     order-by, and frame offset expressions, and `SUBQUERY` `test_expr`).
//     Does NOT descend into `SubqueryExpr::subquery` (`SelectStmt`) because
//     callers handle subquery scoping/CTEs differently.
//
//   - `WalkExprPreOrder(const Expr*, Fn&&)` / `WalkExprPreOrder(Expr*, Fn&&)`:
//     Null-safe pre-order recursion visiting each node and then its direct
//     children. When `fn` returns `bool`, returning `false` short-circuits
//     both sibling iteration and recursion immediately.
// =============================================================================

#include <type_traits>
#include <utility>

#include "parser/ast.hpp"

namespace rocksql::ast {

namespace detail {

// Invokes `fn(ptr)` only when `ptr != nullptr`, normalizing `void`-returning
// and `bool`-returning callbacks into a unified continuation boolean.
template <typename ExprPtr, typename Fn>
[[nodiscard]] bool InvokeChild(ExprPtr ptr, Fn& fn) {
  if (ptr == nullptr) {
    return true;
  }
  if constexpr (std::is_same_v<std::invoke_result_t<Fn&, ExprPtr>, bool>) {
    return fn(ptr);
  } else {
    fn(ptr);
    return true;
  }
}

template <typename ExprRef, typename Fn>
bool ForEachChildExprImpl(ExprRef& expr, Fn& fn) {
  constexpr bool kIsConst = std::is_const_v<ExprRef>;
  using UnaryT = std::conditional_t<kIsConst, const UnaryOpExpr, UnaryOpExpr>;
  using BinaryT =
      std::conditional_t<kIsConst, const BinaryOpExpr, BinaryOpExpr>;
  using BoolT = std::conditional_t<kIsConst, const BoolOpExpr, BoolOpExpr>;
  using NullTestT =
      std::conditional_t<kIsConst, const NullTestExpr, NullTestExpr>;
  using TypeCastT =
      std::conditional_t<kIsConst, const TypeCastExpr, TypeCastExpr>;
  using CaseT = std::conditional_t<kIsConst, const CaseExpr, CaseExpr>;
  using CoalesceT =
      std::conditional_t<kIsConst, const CoalesceExpr, CoalesceExpr>;
  using FuncCallT =
      std::conditional_t<kIsConst, const FuncCallExpr, FuncCallExpr>;
  using GroupingT =
      std::conditional_t<kIsConst, const GroupingFuncExpr, GroupingFuncExpr>;
  using SubqueryT =
      std::conditional_t<kIsConst, const SubqueryExpr, SubqueryExpr>;
  using JsonQueryT =
      std::conditional_t<kIsConst, const JsonQueryExpr, JsonQueryExpr>;
  using JsonObjectT =
      std::conditional_t<kIsConst, const JsonObjectExpr, JsonObjectExpr>;
  using JsonArrayT =
      std::conditional_t<kIsConst, const JsonArrayExpr, JsonArrayExpr>;
  using JsonParseT =
      std::conditional_t<kIsConst, const JsonParseExpr, JsonParseExpr>;
  using JsonScalarT =
      std::conditional_t<kIsConst, const JsonScalarExpr, JsonScalarExpr>;
  using JsonSerializeT =
      std::conditional_t<kIsConst, const JsonSerializeExpr, JsonSerializeExpr>;
  using JsonIsPredT = std::conditional_t<kIsConst, const JsonIsPredicateExpr,
                                         JsonIsPredicateExpr>;
  using JsonObjectAggT =
      std::conditional_t<kIsConst, const JsonObjectAggExpr, JsonObjectAggExpr>;
  using JsonArrayAggT =
      std::conditional_t<kIsConst, const JsonArrayAggExpr, JsonArrayAggExpr>;

  switch (expr.kind) {
    case ExprKind::LITERAL:
    case ExprKind::PARAM:
    case ExprKind::COLUMN_REF:
    case ExprKind::STAR:
    case ExprKind::DEFAULT_VALUE:
      return true;

    case ExprKind::UNARY_OP:
      return InvokeChild(static_cast<UnaryT&>(expr).arg.get(), fn);

    case ExprKind::BINARY_OP: {
      auto& bin = static_cast<BinaryT&>(expr);
      return InvokeChild(bin.left.get(), fn) &&
             InvokeChild(bin.right.get(), fn);
    }

    case ExprKind::BOOL_OP: {
      auto& bo = static_cast<BoolT&>(expr);
      for (const auto& arg : bo.args) {
        if (!InvokeChild(arg.get(), fn)) {
          return false;
        }
      }
      return true;
    }

    case ExprKind::NULL_TEST:
      return InvokeChild(static_cast<NullTestT&>(expr).arg.get(), fn);

    case ExprKind::TYPE_CAST:
      return InvokeChild(static_cast<TypeCastT&>(expr).arg.get(), fn);

    case ExprKind::CASE: {
      auto& cs = static_cast<CaseT&>(expr);
      if (!InvokeChild(cs.arg.get(), fn)) {
        return false;
      }
      for (const auto& w : cs.whens) {
        if (!InvokeChild(w.cond.get(), fn) ||
            !InvokeChild(w.result.get(), fn)) {
          return false;
        }
      }
      return InvokeChild(cs.else_expr.get(), fn);
    }

    case ExprKind::COALESCE: {
      auto& co = static_cast<CoalesceT&>(expr);
      for (const auto& arg : co.args) {
        if (!InvokeChild(arg.get(), fn)) {
          return false;
        }
      }
      return true;
    }

    case ExprKind::FUNC_CALL: {
      auto& fc = static_cast<FuncCallT&>(expr);
      for (const auto& arg : fc.args) {
        if (!InvokeChild(arg.get(), fn)) {
          return false;
        }
      }
      for (const auto& ob : fc.agg_order) {
        if (!InvokeChild(ob.expr.get(), fn)) {
          return false;
        }
      }
      if (!InvokeChild(fc.agg_filter.get(), fn)) {
        return false;
      }
      if (fc.over != nullptr) {
        for (const auto& p : fc.over->partition_by) {
          if (!InvokeChild(p.get(), fn)) {
            return false;
          }
        }
        for (const auto& ob : fc.over->order_by) {
          if (!InvokeChild(ob.expr.get(), fn)) {
            return false;
          }
        }
        if (fc.over->frame.has_value()) {
          if (!InvokeChild(fc.over->frame->start.offset.get(), fn) ||
              !InvokeChild(fc.over->frame->end.offset.get(), fn)) {
            return false;
          }
        }
      }
      return true;
    }

    case ExprKind::GROUPING_FUNC: {
      auto& gf = static_cast<GroupingT&>(expr);
      for (const auto& arg : gf.args) {
        if (!InvokeChild(arg.get(), fn)) {
          return false;
        }
      }
      return true;
    }

    case ExprKind::SUBQUERY:
      return InvokeChild(static_cast<SubqueryT&>(expr).test_expr.get(), fn);

    case ExprKind::JSON_QUERY: {
      auto& jq = static_cast<JsonQueryT&>(expr);
      if (!InvokeChild(jq.context_expr.get(), fn) ||
          !InvokeChild(jq.path_expr.get(), fn)) {
        return false;
      }
      for (const auto& p : jq.passing) {
        if (!InvokeChild(p.expr.get(), fn)) {
          return false;
        }
      }
      return InvokeChild(jq.on_empty.default_expr.get(), fn) &&
             InvokeChild(jq.on_error.default_expr.get(), fn);
    }

    case ExprKind::JSON_OBJECT: {
      auto& jo = static_cast<JsonObjectT&>(expr);
      for (const auto& kv : jo.pairs) {
        if (!InvokeChild(kv.key_expr.get(), fn) ||
            !InvokeChild(kv.val_expr.get(), fn)) {
          return false;
        }
      }
      return true;
    }

    case ExprKind::JSON_ARRAY: {
      auto& ja = static_cast<JsonArrayT&>(expr);
      for (const auto& el : ja.elems) {
        if (!InvokeChild(el.expr.get(), fn)) {
          return false;
        }
      }
      return true;
    }

    case ExprKind::JSON_PARSE:
      return InvokeChild(static_cast<JsonParseT&>(expr).expr.get(), fn);

    case ExprKind::JSON_SCALAR:
      return InvokeChild(static_cast<JsonScalarT&>(expr).expr.get(), fn);

    case ExprKind::JSON_SERIALIZE:
      return InvokeChild(static_cast<JsonSerializeT&>(expr).expr.get(), fn);

    case ExprKind::JSON_IS_PREDICATE:
      return InvokeChild(static_cast<JsonIsPredT&>(expr).expr.get(), fn);

    case ExprKind::JSON_OBJECTAGG: {
      auto& oa = static_cast<JsonObjectAggT&>(expr);
      if (!InvokeChild(oa.key_expr.get(), fn) ||
          !InvokeChild(oa.val_expr.get(), fn)) {
        return false;
      }
      for (const auto& ob : oa.agg_order) {
        if (!InvokeChild(ob.expr.get(), fn)) {
          return false;
        }
      }
      return InvokeChild(oa.agg_filter.get(), fn);
    }

    case ExprKind::JSON_ARRAYAGG: {
      auto& aa = static_cast<JsonArrayAggT&>(expr);
      if (!InvokeChild(aa.arg_expr.get(), fn)) {
        return false;
      }
      for (const auto& ob : aa.agg_order) {
        if (!InvokeChild(ob.expr.get(), fn)) {
          return false;
        }
      }
      return InvokeChild(aa.agg_filter.get(), fn);
    }
  }

  return true;
}

template <typename ExprPtr, typename Fn>
bool WalkExprPreOrderImpl(ExprPtr expr, Fn& fn) {
  if (expr == nullptr) {
    return true;
  }

  if constexpr (std::is_same_v<std::invoke_result_t<Fn&, decltype(*expr)>,
                               bool>) {
    if (!fn(*expr)) {
      return false;
    }
  } else {
    fn(*expr);
  }

  auto visit_child = [&](ExprPtr child) -> bool {
    return WalkExprPreOrderImpl(child, fn);
  };
  return ForEachChildExprImpl(*expr, visit_child);
}

}  // namespace detail

// Visits every direct non-null child `const ast::Expr*` of `expr`. Returns
// `false` iff a `bool`-returning `fn` short-circuited iteration.
template <typename Fn>
bool ForEachChildExpr(const Expr& expr, Fn&& fn) {
  return detail::ForEachChildExprImpl(expr, fn);
}

// Mutable overload visiting every direct non-null child `ast::Expr*` of `expr`.
template <typename Fn>
bool ForEachChildExpr(Expr& expr, Fn&& fn) {
  return detail::ForEachChildExprImpl(expr, fn);
}

// Pre-order recursive walk over `expr` and its direct expression descendants
// (does not cross into `SubqueryExpr::subquery`). Returns `false` iff a
// `bool`-returning `fn` short-circuited traversal.
template <typename Fn>
bool WalkExprPreOrder(const Expr* expr, Fn&& fn) {
  return detail::WalkExprPreOrderImpl(expr, fn);
}

// Mutable pre-order recursive walk over `expr` and its expression descendants.
template <typename Fn>
bool WalkExprPreOrder(Expr* expr, Fn&& fn) {
  return detail::WalkExprPreOrderImpl(expr, fn);
}

}  // namespace rocksql::ast
