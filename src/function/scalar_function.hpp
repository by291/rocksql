#pragma once

// =============================================================================
// function/scalar_function.hpp — Self-Contained Scalar Function Descriptor
// =============================================================================
//
// Defines the lightweight metadata and callback contract (`ScalarFunction`)
// describing every built-in SQL scalar function in RockSQL.
//
// Architecture:
//   - `BoundScalarFuncExpr` holds a non-owning `const ScalarFunction*` into the
//     immutable process-wide `FunctionRegistry`, eliminating the old monolithic
//     `ScalarFuncKind` enum and all downstream switch statements in Binder,
//     Planner EXPLAIN, Optimizer constant folding, and ExpressionExecutor.
//   - This header forward-declares AST, Binder, and Execution types so core IR
//     headers (`binder/bound_expr.hpp`) incur zero transitive include bloat.
// =============================================================================

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/function_bind.hpp"

namespace rocksql {

namespace ast {
struct FuncCallExpr;
}  // namespace ast

namespace binder_detail {
struct BindContext;
}  // namespace binder_detail

struct BoundExpr;
struct FunctionContext;
struct ScalarFunction;
class Vector;

// -----------------------------------------------------------------------------
// Function Volatility (Constant-Folding Eligibility)
// -----------------------------------------------------------------------------

// Classifies whether a scalar function may be safely constant-folded during
// stateless rule-based optimization (where `ExecContext::catalog` is absent and
// query-time volatility must be preserved).
enum class FunctionVolatility {
  // Pure deterministic function of its arguments — safe to constant-fold.
  IMMUTABLE,

  // Constant within a single statement/transaction or dependent on session
  // settings such as `TimeZone` (`now()`, `current_date`, `date_trunc` on
  // `TIMESTAMPTZ`) — must NOT be constant-folded during stateless RBO.
  STABLE,

  // Reads live metadata from `ExecContext::catalog` — must NOT be folded in
  // stateless RBO (e.g. `pg_get_indexdef`, `pg_relation_is_publishable`).
  CATALOG_DEPENDENT,

  // Non-deterministic or side-effectful (`random()`, `clock_timestamp()`,
  // `gen_random_uuid()`, `nextval()`) — must NEVER be constant-folded.
  VOLATILE,
};

// Returns true iff a scalar function with volatility `v` is eligible for
// compile-time constant folding during stateless RBO.
[[nodiscard]] constexpr bool IsConstantFoldable(FunctionVolatility v) noexcept {
  return v == FunctionVolatility::IMMUTABLE;
}

// -----------------------------------------------------------------------------
// Bind & Vectorized Execution Callback Signatures
// -----------------------------------------------------------------------------

// Validates arguments, inserts any implicit casts, resolves return type, and
// constructs a `BoundScalarFuncExpr` referencing `self`.
using ScalarFuncBindFn = Result<std::unique_ptr<BoundExpr>> (*)(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type);

// Evaluates a scalar function across `count` rows whose argument expressions
// have already been evaluated into `arg_vecs`.
// Passing `return_type` and `FunctionContext` decouples all scalar evaluators
// from `BoundExpr`, `PhysicalExpr`, and `ExecContext`.
// When `all_const` is true, each argument vector is `VectorType::CONSTANT` and
// the evaluator should emit a single `VectorType::CONSTANT` result when valid.
using ScalarFuncEvalFn = Status (*)(LogicalType return_type,
                                    const std::vector<Vector>& arg_vecs,
                                    bool all_const, size_t count, Vector* out,
                                    const FunctionContext* ctx);

// -----------------------------------------------------------------------------
// Scalar Function Descriptor
// -----------------------------------------------------------------------------

// Immutable descriptor pairing a built-in scalar function's identity, EXPLAIN
// label, aliases, arity bounds, volatility, binder callback, and vectorized
// evaluator in one self-contained record.
struct ScalarFunction {
  // Canonical lowercase SQL name registered in `FunctionRegistry` (e.g. "abs").
  std::string_view name;

  // Display label rendered by `EXPLAIN` (e.g. "ABS", "LENGTH", "format_type").
  std::string_view explain_name;

  // Additional lowercase SQL aliases resolving to this exact descriptor
  // (e.g. {"char_length", "character_length"} for "length").
  std::vector<std::string_view> aliases;

  // Inclusive allowed argument count bounds verified at execution time.
  size_t min_args = 0;
  size_t max_args = 0;

  // Controls stateless RBO constant-folding eligibility.
  FunctionVolatility volatility = FunctionVolatility::IMMUTABLE;

  // Transitional legacy bind callback (removed once all categories migrate to
  // `resolve`).
  ScalarFuncBindFn bind = nullptr;

  // Optional pre-bind argument hint callback and AST-free type resolution
  // callback invoked by `Binder::BindFuncCall`.
  FuncArgHintFn arg_hint = nullptr;
  ScalarFuncResolveFn resolve = nullptr;

  // Non-null vectorized chunk evaluator invoked by `ExpressionExecutor`.
  ScalarFuncEvalFn eval = nullptr;

  // Marks parser-synthesized internal helper operators (`__array_subscript`,
  // `__array_op_any`, `__array_op_all`) that cannot be invoked directly by name
  // in user SQL queries.
  bool is_internal = false;

  // Strict NULL-propagation allowlist flag (`default = false` for safety):
  // set `true` ONLY when passing SQL `NULL` for ANY argument is guaranteed to
  // evaluate to SQL `NULL` (never `TRUE`, `FALSE`, or a non-NULL value).
  // Used by Outer Join Simplification's 3VL null-rejection analyzer.
  bool is_strict = false;
};

}  // namespace rocksql
