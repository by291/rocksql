#pragma once

// =============================================================================
// function/scalar_function.hpp — Self-Contained Scalar Function Descriptor
// =============================================================================
//
// Defines the lightweight, parser/binder/execution-free metadata and callback
// contract (`ScalarFunction`) describing every built-in SQL scalar function in
// RockSQL.
//
// Architecture:
//   - `BoundScalarFuncExpr` and `PhysicalScalarFuncExpr` hold a non-owning
//     `const ScalarFunction*` into the immutable process-wide
//     `FunctionRegistry`, eliminating monolithic enum switches in Binder,
//     EXPLAIN, Optimizer constant folding, and ExpressionExecutor.
//   - Each built-in defines its metadata, optional pre-bind `arg_hint`,
//     AST-free `resolve`, and vectorized `eval` together in one file under
//     `src/function/builtins/`.
// =============================================================================

#include <cstddef>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/function_bind.hpp"

namespace rocksql {

struct FunctionContext;
struct ScalarFunction;
class Vector;

// -----------------------------------------------------------------------------
// Function Volatility (Constant-Folding Eligibility)
// -----------------------------------------------------------------------------

// Classifies whether a scalar function may be safely constant-folded during
// stateless rule-based optimization (where `FunctionContext::catalog` is absent
// and query-time volatility must be preserved).
enum class FunctionVolatility {
  // Pure deterministic function of its arguments — safe to constant-fold.
  IMMUTABLE,

  // Constant within a single statement/transaction or dependent on session
  // settings such as `TimeZone` (`now()`, `current_date`, `date_trunc` on
  // `TIMESTAMPTZ`) — must NOT be constant-folded during stateless RBO.
  STABLE,

  // Reads live metadata from `FunctionContext::catalog` — must NOT be folded in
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
// Vectorized Execution Callback Signature
// -----------------------------------------------------------------------------

// Evaluates a scalar function across `count` rows whose argument expressions
// have already been evaluated into `arg_vecs`.
// Passing `return_type` and `FunctionContext` decouples all scalar evaluators
// from `BoundExpr`, `PhysicalExpr`, and `ExecContext`.
// When `all_const` is true, each argument vector is `VectorType::CONSTANT` and
// the evaluator should emit a single `VectorType::CONSTANT` result when valid.
using ScalarFuncEvalFn = Status (*)(const LogicalType& return_type,
                                    const std::vector<Vector>& arg_vecs,
                                    bool all_const, size_t count, Vector* out,
                                    const FunctionContext* ctx);

// -----------------------------------------------------------------------------
// Scalar Function Descriptor
// -----------------------------------------------------------------------------

// Immutable descriptor pairing a built-in scalar function's identity, EXPLAIN
// label, aliases, arity bounds, volatility, AST-free signature resolver, and
// vectorized evaluator in one self-contained record.
struct ScalarFunction {
  // Canonical lowercase SQL name registered in `FunctionRegistry` (e.g. "abs").
  std::string_view name;

  // Display label rendered by `EXPLAIN` (e.g. "ABS", "LENGTH", "format_type").
  std::string_view explain_name;

  // Additional lowercase SQL aliases resolving to this exact descriptor
  // (e.g. {"char_length", "character_length"} for "length").
  std::vector<std::string_view> aliases;

  // Inclusive allowed argument count bounds verified at bind and eval time.
  size_t min_args = 0;
  size_t max_args = 0;

  // Controls stateless RBO constant-folding eligibility.
  FunctionVolatility volatility = FunctionVolatility::IMMUTABLE;

  // Optional pre-bind argument hint callback and non-null AST-free type
  // resolution callback invoked by `Binder::BindFuncCall`.
  FuncArgHintFn arg_hint = nullptr;
  ScalarFuncResolveFn resolve = nullptr;

  // Non-null vectorized chunk evaluator invoked by `ExpressionExecutor`.
  ScalarFuncEvalFn eval = nullptr;

  // When true, `Binder` binds arguments in reverse index order (`n - 1 .. 0`)
  // so `arg_hint` for argument `0` can inspect already-bound later arguments
  // (e.g. `array_prepend(elem, arr)` derives `elem` hint from `arr`).
  bool bind_args_reverse = false;

  // Marks parser-synthesized internal helper operators (`__array_subscript`,
  // `__array_op_any`, `__array_op_all`) that cannot be invoked directly by name
  // in user SQL queries.
  bool is_internal = false;

  // Strict NULL-propagation allowlist flag (`default = false` for safety):
  // set `true` ONLY when passing SQL `NULL` for ANY argument is guaranteed to
  // evaluate to SQL `NULL` (never `TRUE`, `FALSE`, or a non-NULL value).
  // Used by Outer Join Simplification's 3VL null-rejection analyzer.
  bool is_strict = false;

  // Opt-in flag allowing PostgreSQL named-argument syntax (`name => expr` /
  // `name := expr`) for this scalar function. Functions leaving this `false`
  // reject named arguments cleanly at bind time with `0A000`.
  bool accepts_named_args = false;
};

}  // namespace rocksql
