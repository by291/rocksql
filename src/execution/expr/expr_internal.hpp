#pragma once

// =============================================================================
// execution/expr/expr_internal.hpp — Private Expression Executor Helpers
// =============================================================================
//
// Declares internal scalar helpers and cross-translation-unit entry points
// shared strictly among the expression evaluation files in `src/execution/`:
//   - `expression_executor.cpp`      (core `Evaluate` / `Select` dispatch,
//                                     unary/binary/bool/null/cast/CASE/COALESCE
//                                     and `ScalarFunction` dispatch)
//   - `expr/vector_kernels.hpp`      (SIMD-friendly templated unary/binary/
//                                     distinct & fused selection kernels)
//   - `expr/vector_cast.cpp`         (unboxed vectorized `CAST` engine)
//   - `expr/numeric_ops.cpp`         (128-bit/256-bit fixed-point `NUMERIC` ops)
//   - `expr/subquery_executor.cpp`   (`BoundOuterColRefExpr` and
//                                     `BoundSubqueryExpr` execution/caching)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/execution/expression_executor.hpp`
//   or any file outside `src/execution/`. External consumers depend solely on
//   `execution/expression_executor.hpp`.
// =============================================================================

#include <cmath>
#include <string_view>

#include "binder/bound_expr.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/vector.hpp"

namespace rocksql::expr_detail {

// -----------------------------------------------------------------------------
// Inline Comparison & Constant Vector Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr bool IsComparisonOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::EQ:
    case BinaryOp::NEQ:
    case BinaryOp::LT:
    case BinaryOp::LTE:
    case BinaryOp::GT:
    case BinaryOp::GTE:
      return true;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
    case BinaryOp::JSON_GET:
    case BinaryOp::JSON_GET_TEXT:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
      return false;
  }
  return false;
}

[[nodiscard]] constexpr bool IsDistinctOp(BinaryOp op) noexcept {
  return op == BinaryOp::IS_DISTINCT_FROM ||
         op == BinaryOp::IS_NOT_DISTINCT_FROM;
}

// Implements PostgreSQL's total ordering over IEEE-754 doubles:
//   -Inf < finite < +Inf < NaN, with -0.0 == +0.0 and NaN == NaN.
[[nodiscard]] inline int CompareFloat8Pg(double a, double b) noexcept {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan && b_nan) {
    return 0;
  }
  if (a_nan) {
    return 1;
  }
  if (b_nan) {
    return -1;
  }
  if (a < b) {
    return -1;
  }
  if (a > b) {
    return 1;
  }
  return 0;
}

template <typename T>
[[nodiscard]] bool ApplyComparison(BinaryOp op, const T& lhs,
                                   const T& rhs) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return lhs == rhs;
    case BinaryOp::NEQ:
      return lhs != rhs;
    case BinaryOp::LT:
      return lhs < rhs;
    case BinaryOp::LTE:
      return lhs <= rhs;
    case BinaryOp::GT:
      return lhs > rhs;
    case BinaryOp::GTE:
      return lhs >= rhs;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
    case BinaryOp::JSON_GET:
    case BinaryOp::JSON_GET_TEXT:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
      return false;
  }
  return false;
}

[[nodiscard]] inline bool ApplyFloat8Comparison(BinaryOp op, double lhs,
                                                double rhs) noexcept {
  const int cmp = CompareFloat8Pg(lhs, rhs);
  switch (op) {
    case BinaryOp::EQ:
      return cmp == 0;
    case BinaryOp::NEQ:
      return cmp != 0;
    case BinaryOp::LT:
      return cmp < 0;
    case BinaryOp::LTE:
      return cmp <= 0;
    case BinaryOp::GT:
      return cmp > 0;
    case BinaryOp::GTE:
      return cmp >= 0;
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::CONCAT:
    case BinaryOp::LIKE:
    case BinaryOp::ILIKE:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::IS_DISTINCT_FROM:
    case BinaryOp::IS_NOT_DISTINCT_FROM:
    case BinaryOp::JSON_GET:
    case BinaryOp::JSON_GET_TEXT:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_CONTAINS:
    case BinaryOp::JSON_CONTAINED_BY:
    case BinaryOp::JSON_EXISTS:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
      return false;
  }
  return false;
}

// Broadcasts a scalar `Value` into `out`, preserving `out->type()` when `val`
// is an untyped SQL NULL (`SQL_NULL`) inside a typed expression context.
inline void SetConstantPreservingType(Vector* out, const Value& val) {
  if (val.IsNull()) {
    if (out->type().id != TypeId::SQL_NULL) {
      out->SetConstant(Value::Null(out->type()));
    } else {
      out->SetConstant(Value::Null());
    }
    return;
  }
  out->SetConstant(val);
}

// -----------------------------------------------------------------------------
// Fixed-Point NUMERIC Arithmetic (`src/execution/expr/numeric_ops.cpp`)
// -----------------------------------------------------------------------------

// Evaluates exact fixed-point `NUMERIC(p, s)` arithmetic (`+`, `-`, `*`, `/`,
// `%`) or comparison on non-NULL operands `l` and `r`, enforcing PostgreSQL
// overflow (`22003`) and division-by-zero (`22012`) semantics.
[[nodiscard]] Status EvalNumericBinaryOp(BinaryOp op, LogicalType lhs_type,
                                         LogicalType rhs_type,
                                         LogicalType out_type, Int128 l,
                                         Int128 r, bool* out_bool,
                                         Int128* out_num);

// Evaluates a batch of `NUMERIC(p, s)` binary arithmetic or comparison
// operations across `count` rows, hoisting `NormalizeNumericSpec` and layout
// dispatch outside the loop while preserving full `(precision, scale)`
// enforcement and NULL-before-error semantics.
[[nodiscard]] Status EvalNumericBinaryBatch(
    BinaryOp op, const Vector& left_vec, const Vector& right_vec, size_t count,
    UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt, Vector* out);

// Evaluates a `NUMERIC(p, s)` comparison predicate directly into `sel`,
// appending every logical row index `i in [0, count)` where both operands are
// non-NULL and `lhs <op> rhs` is true.
[[nodiscard]] Status SelectNumericComparisonBatch(
    BinaryOp op, const Vector& left_vec, const Vector& right_vec, size_t count,
    UnifiedVectorFormat* left_fmt, UnifiedVectorFormat* right_fmt,
    SelectionVector* sel);

// -----------------------------------------------------------------------------
// Correlated Outer References & Subqueries (`src/execution/expr/subquery_executor.cpp`)
// -----------------------------------------------------------------------------

// Resolves a `BoundOuterColRefExpr` against `ctx->state.outer_rows`, rescaling
// `NUMERIC` modifiers if needed and broadcasting the outer scalar value.
[[nodiscard]] Status EvalOuterColumnRef(const BoundOuterColRefExpr& outer,
                                        const DataChunk& chunk, Vector* out,
                                        const ExecContext* ctx);

// Evaluates `EXISTS`, `IN_SUBQUERY`, `SCALAR`, and `ARRAY` subqueries using
// statement-cached compiled plans and uncorrelated result caching when safe.
// When `pre_eval_test_vec` is non-null, reuses the caller's stateful evaluation
// of `sub.test_expr` instead of allocating and evaluating a transient `Vector`.
[[nodiscard]] Status EvalSubquery(const BoundSubqueryExpr& sub,
                                  const DataChunk& chunk, Vector* out,
                                  const ExecContext* ctx,
                                  const Vector* pre_eval_test_vec = nullptr);

// -----------------------------------------------------------------------------
// Vectorized Unboxed `CAST` Engine (`src/execution/expr/vector_cast.cpp`)
// -----------------------------------------------------------------------------

// Evaluates `CAST(src AS target)` across `count` rows without per-row `Value`
// boxing for all hot scalar type pairs (numeric widenings/narrowings, `NUMERIC`
// rescaling/rounding, timezone-hoisted temporal casts, scalar `-> TEXT`, and
// `TEXT ->` scalar parsing), normalizing unparameterized `NUMERIC(0, 0)` to
// `NUMERIC(18, 6)` and delegating cold/composite casts to `Value::CastTo`.
[[nodiscard]] Status EvalCastVectorized(const Vector& src, LogicalType target,
                                        size_t count, UnifiedVectorFormat* fmt,
                                        Vector* out,
                                        const TimeZoneSpec* tz = nullptr);

}  // namespace rocksql::expr_detail
