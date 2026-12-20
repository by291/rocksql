// =============================================================================
// binder/expr_canonicalizer.cpp — Canonical Expression Normalization
// =============================================================================

#include "binder/expr_canonicalizer.hpp"

#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"

namespace rocksql {
namespace {

// Returns the flipped comparison operator when swapping `(const <op> expr)` ->
// `(expr <flipped> const)`, or `std::nullopt` for non-flippable operators.
std::optional<BinaryOp> FlipComparisonOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return BinaryOp::EQ;
    case BinaryOp::NEQ:
      return BinaryOp::NEQ;
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    case BinaryOp::IS_DISTINCT_FROM:
      return BinaryOp::IS_DISTINCT_FROM;
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return BinaryOp::IS_NOT_DISTINCT_FROM;
    default:
      return std::nullopt;
  }
}

// Returns true iff `expr` is a literal constant (used to push constants onto
// the RHS of comparisons consistently).
bool IsPureConstant(const BoundExpr& expr) noexcept {
  return expr.kind == BoundExprKind::CONSTANT;
}

// Returns true iff `sv` parses cleanly as a base-10 `int64_t` under the exact
// `std::from_chars` rule used by `EvalJsonbSubscriptRow` when indexing JSONB
// arrays with TEXT subscripts. Such keys are NOT equivalent to type-strict
// `BinaryOp::JSON_GET` (`->`) on mixed JSONB array/object columns.
bool IsInt64DecimalString(std::string_view sv) noexcept {
  if (sv.empty()) {
    return false;
  }
  int64_t parsed = 0;
  auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
  return ec == std::errc{} && ptr == sv.data() + sv.size();
}

}  // namespace

std::unique_ptr<BoundExpr> CanonicalizeExprForIndexMatch(
    const BoundExpr& expr) {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::AGGREGATE:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::GAPFILL_FUNC:
    case BoundExprKind::WINDOW:
    case BoundExprKind::SUBQUERY:
      return expr.Clone();

    case BoundExprKind::CAST: {
      const auto& cast = static_cast<const BoundCastExpr&>(expr);
      auto child = CanonicalizeExprForIndexMatch(*cast.arg);
      // Strip redundant identity casts (`CAST(x AS T)` where `x` already has
      // exact type `T`).
      if (child != nullptr && child->return_type == cast.return_type) {
        return child;
      }
      return std::make_unique<BoundCastExpr>(std::move(child),
                                             cast.return_type);
    }

    case BoundExprKind::UNARY: {
      const auto& un = static_cast<const BoundUnaryExpr&>(expr);
      auto arg = CanonicalizeExprForIndexMatch(*un.arg);
      if (un.op == UnaryOp::PLUS && arg != nullptr &&
          arg->return_type == un.return_type) {
        return arg;
      }
      return std::make_unique<BoundUnaryExpr>(un.op, un.return_type,
                                              std::move(arg));
    }

    case BoundExprKind::BINARY: {
      const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
      auto lhs = CanonicalizeExprForIndexMatch(*bin.left);
      auto rhs = CanonicalizeExprForIndexMatch(*bin.right);

      // Normalize `const <cmp> non_const` -> `non_const <flipped> const`.
      if (lhs != nullptr && rhs != nullptr && IsPureConstant(*lhs) &&
          !IsPureConstant(*rhs)) {
        if (const auto flipped = FlipComparisonOp(bin.op);
            flipped.has_value()) {
          return std::make_unique<BoundBinaryExpr>(*flipped, bin.return_type,
                                                   std::move(rhs),
                                                   std::move(lhs));
        }
      }

      return std::make_unique<BoundBinaryExpr>(bin.op, bin.return_type,
                                               std::move(lhs), std::move(rhs));
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(b.args.size());
      for (const auto& a : b.args) {
        args.push_back(CanonicalizeExprForIndexMatch(*a));
      }
      return std::make_unique<BoundBoolExpr>(b.op, std::move(args));
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(expr);
      return std::make_unique<BoundNullTestExpr>(
          nt.op, CanonicalizeExprForIndexMatch(*nt.arg));
    }

    case BoundExprKind::CASE: {
      const auto& c = static_cast<const BoundCaseExpr&>(expr);
      std::vector<BoundCaseWhen> whens;
      whens.reserve(c.whens.size());
      for (const BoundCaseWhen& w : c.whens) {
        whens.push_back(BoundCaseWhen{
            CanonicalizeExprForIndexMatch(*w.cond),
            CanonicalizeExprForIndexMatch(*w.result),
        });
      }
      std::unique_ptr<BoundExpr> else_e =
          c.else_expr ? CanonicalizeExprForIndexMatch(*c.else_expr) : nullptr;
      return std::make_unique<BoundCaseExpr>(c.return_type, std::move(whens),
                                             std::move(else_e));
    }

    case BoundExprKind::COALESCE: {
      const auto& c = static_cast<const BoundCoalesceExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(c.args.size());
      for (const auto& a : c.args) {
        args.push_back(CanonicalizeExprForIndexMatch(*a));
      }
      return std::make_unique<BoundCoalesceExpr>(c.return_type,
                                                 std::move(args));
    }

    case BoundExprKind::JSON_EXPR: {
      const auto& je = static_cast<const BoundJsonExpr&>(expr);
      std::vector<BoundJsonPassingArg> canon_passing;
      canon_passing.reserve(je.passing.size());
      for (const auto& p : je.passing) {
        canon_passing.push_back(BoundJsonPassingArg{
            .name = p.name,
            .expr = p.expr ? CanonicalizeExprForIndexMatch(*p.expr) : nullptr,
            .format = p.format,
        });
      }
      return std::make_unique<BoundJsonExpr>(
          je.op, je.return_type,
          je.context_expr ? CanonicalizeExprForIndexMatch(*je.context_expr)
                          : nullptr,
          je.context_format,
          je.path_expr ? CanonicalizeExprForIndexMatch(*je.path_expr) : nullptr,
          std::move(canon_passing), je.wrapper, je.quotes, je.on_empty,
          je.on_empty_expr ? CanonicalizeExprForIndexMatch(*je.on_empty_expr)
                           : nullptr,
          je.on_error,
          je.on_error_expr ? CanonicalizeExprForIndexMatch(*je.on_error_expr)
                           : nullptr);
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(fn.args.size());
      for (const auto& a : fn.args) {
        args.push_back(CanonicalizeExprForIndexMatch(*a));
      }

      // Normalize Stage 1 JSONB subscript read `__jsonb_subscript(doc, key)` to
      // `BinaryOp::JSON_GET(doc, key)` ONLY when `key` is a non-NULL constant
      // `TEXT` string that is NOT an integer decimal (matching
      // `EvalJsonbSubscriptRow`'s `std::from_chars` rule). Non-numeric TEXT
      // keys have identical semantics under `doc['k']` and `doc -> 'k'` across
      // all JSONB value tags (objects look up `"k"`, arrays/scalars return
      // NULL), whereas `INT4`, dynamic, or integer-formatted `TEXT` keys (e.g.
      // `doc['0']`, `doc[0]`) cross-coerce between arrays and objects under
      // subscripting and MUST NOT be conflated with type-strict `->`.
      if (fn.func != nullptr && fn.func->name == "__jsonb_subscript" &&
          args.size() == 2u && args[0]->return_type.id == TypeId::JSONB &&
          args[1]->kind == BoundExprKind::CONSTANT) {
        const auto& key_const =
            static_cast<const BoundConstantExpr&>(*args[1]);
        if (!key_const.value.IsNull() &&
            key_const.value.Type().id == TypeId::TEXT &&
            !IsInt64DecimalString(key_const.value.GetText())) {
          return std::make_unique<BoundBinaryExpr>(
              BinaryOp::JSON_GET, LogicalType{TypeId::JSONB},
              std::move(args[0]), std::move(args[1]));
        }
      }

      return std::make_unique<BoundScalarFuncExpr>(
          fn.func, fn.return_type, std::move(args), fn.referenced_table_ids);
    }
  }

  return expr.Clone();
}

}  // namespace rocksql
