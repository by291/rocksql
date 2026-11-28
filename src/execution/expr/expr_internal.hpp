#pragma once

// =============================================================================
// execution/expr/expr_internal.hpp — Private Expression Executor Helpers
// =============================================================================
//
// Declares internal scalar helpers and cross-translation-unit entry points
// shared strictly among the expression evaluation files in `src/execution/`:
//   - `expression_executor.cpp`      (core `Evaluate` / `Select` dispatch,
//                                     unary/binary/bool/null/cast/CASE/COALESCE)
//   - `expr/numeric_ops.cpp`         (128-bit/256-bit fixed-point `NUMERIC` ops)
//   - `expr/scalar_functions.cpp`    (LIKE/regex, PG array text parse/format,
//                                     and declarative `ScalarFuncKind` table)
//   - `expr/subquery_executor.cpp`   (`BoundOuterColRefExpr` and
//                                     `BoundSubqueryExpr` execution/caching)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/execution/expression_executor.hpp`
//   or any file outside `src/execution/`. External consumers depend solely on
//   `execution/expression_executor.hpp`.
// =============================================================================

#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "binder/bound_expr.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/vector.hpp"

namespace rocksql::expr_detail {

// -----------------------------------------------------------------------------
// Inline ASCII, Comparison & Constant Vector Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr char ToLowerAscii(char ch) noexcept {
  return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

[[nodiscard]] constexpr char ToUpperAscii(char ch) noexcept {
  return (ch >= 'a' && ch <= 'z') ? static_cast<char>(ch - 'a' + 'A') : ch;
}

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

// -----------------------------------------------------------------------------
// Pattern, Array & Scalar Function Helpers (`src/execution/expr/scalar_functions.cpp`)
// -----------------------------------------------------------------------------

// Iterative two-pointer SQL `LIKE` / `ILIKE` wildcard matcher supporting `%`
// (0+ chars), `_` (1 UTF-8 code point), and `\` literal escapes in O(|text| *
// |pattern|) worst-case time and O(1) space.
[[nodiscard]] bool MatchLike(std::string_view text, std::string_view pattern,
                             bool case_insensitive) noexcept;

// Evaluates POSIX ERE text regex operators (`~`, `!~`, `~*`, `!~*`), mapping
// invalid patterns (`std::regex_error`) to SQLSTATE `2201B`.
[[nodiscard]] Status EvalTextRegex(BinaryOp op, std::string_view text,
                                   std::string_view pattern_sv,
                                   bool* out_matched);

// Parses PostgreSQL text array literals (`{a,b,"c"}` or `{}`) as well as
// space-delimited `int2vector`/`oidvector` strings (`1 2`). Sets `*out_braced`
// to true when enclosed in `{...}` (1-based SQL array indexing).
void ParsePgArrayText(std::string_view raw,
                      std::vector<std::optional<std::string>>* out,
                      bool* out_braced = nullptr);

// Appends a single non-NULL scalar element formatted for PostgreSQL `{...}`
// array text output, quoting and escaping empty strings, `"null"`, and
// delimiter/whitespace/backslash characters.
void FormatPgArrayElement(std::string_view elem, std::string* out);

// Evaluates a `BoundScalarFuncExpr` across `chunk` via the declarative scalar
// function dispatch table (looking up the handler once per chunk).
[[nodiscard]] Status EvalScalarFunc(const BoundScalarFuncExpr& sf,
                                    const DataChunk& chunk, Vector* out,
                                    const ExecContext* ctx);

// -----------------------------------------------------------------------------
// Correlated Outer References & Subqueries (`src/execution/expr/subquery_executor.cpp`)
// -----------------------------------------------------------------------------

// Resolves a `BoundOuterColRefExpr` against `ctx->outer_rows`, rescaling
// `NUMERIC` modifiers if needed and broadcasting the outer scalar value.
[[nodiscard]] Status EvalOuterColumnRef(const BoundOuterColRefExpr& outer,
                                        const DataChunk& chunk, Vector* out,
                                        const ExecContext* ctx);

// Evaluates `EXISTS`, `IN_SUBQUERY`, `SCALAR`, and `ARRAY` subqueries using
// statement-cached compiled plans and uncorrelated result caching when safe.
[[nodiscard]] Status EvalSubquery(const BoundSubqueryExpr& sub,
                                  const DataChunk& chunk, Vector* out,
                                  const ExecContext* ctx);

}  // namespace rocksql::expr_detail
