#pragma once

// =============================================================================
// function/function_bind.hpp — AST-Free Function Signature Resolution Contract
// =============================================================================
//
// Defines the lightweight, parser/binder-free data types and reusable helpers
// that let every built-in SQL function validate arguments, request implicit
// casts or `$n` parameter type propagation, and determine its return type
// directly inside `src/function/builtins/` with ZERO `parser/` or `binder/`
// includes:
//   - `FuncArgHintFn`: optional pre-bind contextual type hint callback invoked
//     by `Binder` before binding each argument (can inspect `expected_type` and
//     types of already-bound earlier arguments `bound_so_far`).
//   - `FunctionBindInput`: bound argument types plus lightweight metadata
//     (`is_string_literal`, `has_unresolved_param`, `const_value`, `arg_name`).
//   - `FunctionBindResult`: resolved return type, per-argument coercion/rewrite
//     actions (`BoundArgAction`), and optional `redirect_scalar` target.
// =============================================================================

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

struct AggregateFunction;
class CatalogView;
struct ScalarFunction;

// Per-argument type and syntactic metadata collected by `Binder` after binding
// each argument expression, without exposing `ast::Expr` or `BoundExpr` to
// `src/function/`.
struct BoundArgInfo {
  // Resolved `LogicalType` of the bound argument expression.
  LogicalType type{TypeId::INVALID};

  // True iff the original AST argument was a bare SQL `'...'` string literal
  // (acts like PostgreSQL `unknown` in implicit coercion).
  bool is_string_literal = false;

  // True iff the bound argument expression contains an unresolved `$n` param.
  bool has_unresolved_param = false;

  // Populated when the argument is a compile-time constant expression (literal,
  // unary `+/-` constant, or cast-wrapped constant), enabling functions like
  // `round(v, 2)` and `__struct_field_by_name(s, 'f')` to inspect constants
  // without depending on `BoundExpr` or `ast::LiteralExpr`.
  std::optional<Value> const_value;

  // Optional named-argument label (`key := value`, used by `struct_pack`).
  std::string_view arg_name;
};

// One resolved column definition from a table function's `AS alias(c1 t1, ...)`
// column definition list (`coldeflist`).
struct BoundColDef {
  std::string name;
  LogicalType type;
};

// Complete AST-free input passed by `Binder` to a built-in function's
// `resolve` callback.
struct FunctionBindInput {
  // User-written SQL function name (for PostgreSQL-compatible error messages).
  std::string_view func_name;

  // Bound argument descriptors in positional order (`0 .. args.size() - 1`).
  std::vector<BoundArgInfo> args;

  // Optional outer contextual type hint (e.g. from `INSERT`, `CAST`, or
  // comparison peer).
  LogicalType expected_type{TypeId::INVALID};

  // True for aggregate `func(*)` invocations (e.g. `COUNT(*)`).
  bool is_star = false;

  // Optional non-owning catalog snapshot view supplied by `Binder` so
  // catalog-aware functions (e.g., index-backed table/scalar functions) can
  // resolve schema objects and polymorphic return types at bind time.
  const CatalogView* catalog = nullptr;

  // Optional resolved column definition list supplied to record-returning
  // table functions (`FROM jsonb_to_record(j) AS t(id int, name text)`).
  std::vector<BoundColDef> col_defs;
};

// Coercion or constant-replacement instruction returned for a single argument
// position by `FunctionBindResult`.
struct BoundArgAction {
  // Target `LogicalType` to cast this argument to (`INVALID` or `SQL_NULL` =
  // leave argument untouched).
  LogicalType target_type{TypeId::INVALID};

  // When true (and `target_type` is concrete), `Binder` invokes
  // `PropagateParamType` on the bound argument before `EnsureCast`.
  bool propagate_param = false;

  // Controls `allow_widen` when `propagate_param` is true (`false` for narrow
  // inference like `x = ANY($1)` / `jsonb_set`; `true` for common-branch
  // unification like `COALESCE` / `GREATEST` / `ARRAY[...]`).
  bool allow_param_widen = false;

  // When set, replaces the entire bound argument expression with a
  // `BoundConstantExpr(*replace_const)` (used e.g. by `__struct_field_by_name`
  // lowering `(s, 'field')` -> `__struct_field(s, idx)`).
  std::optional<Value> replace_const;

  [[nodiscard]] static BoundArgAction Keep() noexcept {
    return BoundArgAction{};
  }

  [[nodiscard]] static BoundArgAction Cast(LogicalType target) noexcept {
    BoundArgAction a;
    a.target_type = std::move(target);
    return a;
  }

  [[nodiscard]] static BoundArgAction CastAndPropagate(
      LogicalType target, bool allow_widen = false) noexcept {
    BoundArgAction a;
    a.target_type = std::move(target);
    a.propagate_param = true;
    a.allow_param_widen = allow_widen;
    return a;
  }

  [[nodiscard]] static BoundArgAction ReplaceConst(Value val) noexcept {
    BoundArgAction a;
    a.replace_const = std::move(val);
    return a;
  }
};

// Resolution output returned by `ScalarFuncResolveFn` and `AggFuncResolveFn`.
struct FunctionBindResult {
  // Resolved return type of the bound function expression.
  LogicalType return_type{TypeId::INVALID};

  // Per-argument actions (empty means keep all arguments as bound; otherwise
  // must have the same length as `input.args`).
  std::vector<BoundArgAction> arg_actions;

  // Optional canonical argument reordering applied by `Binder` AFTER
  // `arg_actions` (empty = identity). When non-empty, its length MUST equal
  // `input.args.size()` and `new_args[i]` is taken from
  // `old_args[arg_permutation[i]]`, letting functions with named arguments
  // (`time_bucket`, `date_bin`, etc.) normalize arguments into canonical
  // positional slots before `ExpressionExecutor` evaluation and optimization.
  std::vector<size_t> arg_permutation;

  // Optional canonical scalar function name in `FunctionRegistry` to construct
  // the `BoundScalarFuncExpr` against instead of `self` (e.g., `struct_pack`
  // -> `__make_struct`, `__struct_field_by_name` -> `__struct_field`).
  std::optional<std::string_view> redirect_scalar;

  // Optional catalog table IDs resolved during `resolve` that this function
  // invocation depends on (propagated automatically into `CREATE VIEW`
  // `dep_table_ids` and `PlanCacheManager` invalidation dependencies).
  std::vector<uint32_t> referenced_table_ids;
};

// Optional pre-bind callback invoked by `Binder` before binding argument
// `arg_idx` (out of `total_args`). `bound_so_far` is pre-sized to `total_args`
// with every positional `arg_name` pre-populated; already-bound positions carry
// their resolved `type` while not-yet-bound positions have `TypeId::INVALID`.
// Returns the contextual `expected_type` hint to pass to `BindExpr` (`INVALID`
// / `SQL_NULL` = none).
using FuncArgHintFn =
    LogicalType (*)(size_t arg_idx, size_t total_args,
                    const std::vector<BoundArgInfo>& bound_so_far,
                    const LogicalType& expected_type);

// Validates argument types, specifies any required implicit casts or param
// propagation, and resolves the return type of a scalar function.
using ScalarFuncResolveFn = Result<FunctionBindResult> (*)(
    const ScalarFunction& self, const FunctionBindInput& input);

// Validates argument types, specifies any required implicit casts, and
// resolves the return type of an aggregate function.
using AggFuncResolveFn = Result<FunctionBindResult> (*)(
    const AggregateFunction& self, const FunctionBindInput& input);

namespace function_detail {

// -----------------------------------------------------------------------------
// Reusable Pre-Bind Argument Hint Helpers
// -----------------------------------------------------------------------------

// Hints `TEXT` for every argument position.
[[nodiscard]] LogicalType HintAllText(
    size_t arg_idx, size_t total_args,
    const std::vector<BoundArgInfo>& bound_so_far,
    const LogicalType& expected_type) noexcept;

// Hints `INT4` for every argument position.
[[nodiscard]] LogicalType HintAllInt4(
    size_t arg_idx, size_t total_args,
    const std::vector<BoundArgInfo>& bound_so_far,
    const LogicalType& expected_type) noexcept;

// Hints `INT8` for every argument position.
[[nodiscard]] LogicalType HintAllInt8(
    size_t arg_idx, size_t total_args,
    const std::vector<BoundArgInfo>& bound_so_far,
    const LogicalType& expected_type) noexcept;

// Hints `FLOAT8` for every argument position.
[[nodiscard]] LogicalType HintAllFloat8(
    size_t arg_idx, size_t total_args,
    const std::vector<BoundArgInfo>& bound_so_far,
    const LogicalType& expected_type) noexcept;

// Hints `BOOLEAN` for every argument position.
[[nodiscard]] LogicalType HintAllBool(
    size_t arg_idx, size_t total_args,
    const std::vector<BoundArgInfo>& bound_so_far,
    const LogicalType& expected_type) noexcept;

// Hints `JSONB` for argument 0 only.
[[nodiscard]] LogicalType HintJsonbArg0(
    size_t arg_idx, size_t total_args,
    const std::vector<BoundArgInfo>& bound_so_far,
    const LogicalType& expected_type) noexcept;

// -----------------------------------------------------------------------------
// Reusable Per-Argument Validation & Coercion Helpers
// -----------------------------------------------------------------------------

// Validates an argument expected to be `TEXT` (or untyped `SQL_NULL`),
// returning a `Cast(TEXT)` action or `42883 UNDEFINED_FUNCTION`.
[[nodiscard]] Result<BoundArgAction> CheckTextArg(std::string_view func_name,
                                                  const BoundArgInfo& arg);

// Validates an integer argument (`INT4`, `INT8`, bare string literal, or
// `SQL_NULL`) coerced to `target` (`INT4` or `INT8`).
[[nodiscard]] Result<BoundArgAction> CheckIntArg(std::string_view func_name,
                                                 const BoundArgInfo& arg,
                                                 const LogicalType& target);

// Validates a boolean argument (`BOOLEAN`, bare string literal, or `SQL_NULL`)
// coerced to `BOOLEAN`.
[[nodiscard]] Result<BoundArgAction> CheckBoolArg(std::string_view func_name,
                                                  const BoundArgInfo& arg);

// Validates a numeric/float argument (`IsNumeric()`, bare string literal, or
// `SQL_NULL`) coerced to `FLOAT8`.
[[nodiscard]] Result<BoundArgAction> CheckFloat8Arg(std::string_view func_name,
                                                    const BoundArgInfo& arg);

// Pure `LogicalType` common-branch type resolver shared by `COALESCE`,
// `GREATEST`, `LEAST`, and `ARRAY[...]`. Computes the narrowest common
// supertype across `args`, treating bare string literals as PostgreSQL
// `unknown` and falling back to `fallback_expected` / `TEXT` when needed.
[[nodiscard]] Result<LogicalType> ResolveCommonType(
    std::span<const BoundArgInfo> args, std::string_view construct_name,
    const LogicalType& fallback_expected = LogicalType{TypeId::SQL_NULL});

// -----------------------------------------------------------------------------
// Reusable Whole-Function Resolution Templates
// -----------------------------------------------------------------------------

// Resolves a unary `TEXT` function returning `ReturnTypeId` (e.g., `LOWER`,
// `UPPER`, `BTRIM`, `ASCII`).
template <TypeId ReturnTypeId>
Result<FunctionBindResult> ResolveUnaryText(const ScalarFunction& /*self*/,
                                            const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  auto act_res = CheckTextArg(input.func_name, input.args[0]);
  if (!act_res.ok()) {
    return act_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{ReturnTypeId},
      .arg_actions = {std::move(act_res.value())},
  };
}

// Resolves a zero-argument function returning `TEXT` (e.g., `version()`,
// `current_schema()`, `current_database()`).
[[nodiscard]] Result<FunctionBindResult> ResolveZeroArgText(
    const ScalarFunction& self, const FunctionBindInput& input);

// Resolves a unary `OID` (`INT8`) `pg_catalog` helper returning `ReturnTypeId`.
template <TypeId ReturnTypeId>
Result<FunctionBindResult> ResolveUnaryOid(const ScalarFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }

  auto act_res =
      CheckIntArg(input.func_name, input.args[0], LogicalType{TypeId::INT8});
  if (!act_res.ok()) {
    return act_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{ReturnTypeId},
      .arg_actions = {std::move(act_res.value())},
  };
}

}  // namespace function_detail
}  // namespace rocksql
