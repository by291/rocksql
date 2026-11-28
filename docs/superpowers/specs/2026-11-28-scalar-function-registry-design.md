# Scalar Function Registry & Category Modules Design

## 1. Intent & Why

Built-in SQL scalar functions are naturally independent units, yet RockSQL currently scatters every scalar function across five central files:

1. `src/binder/bound_expr.hpp` (`enum class ScalarFuncKind` — editing it recompiles most of the engine)
2. `src/binder/bind_functions.cpp` (all bind handlers piled into one file)
3. `src/execution/expr/scalar_functions.cpp` (all execution handlers piled into one file)
4. `src/planner/explain.cpp` (`ScalarFuncName` switch)
5. `src/optimizer/constant_folding.cpp` (hardcoded exclusion list for catalog-dependent functions)

As RockSQL grows to dozens of math, string, date/time, JSON, and array functions, both `bind_functions.cpp` and `scalar_functions.cpp` will bloat again, and adding each function remains a multi-file shotgun edit.

This refactor introduces a self-contained `ScalarFunction` descriptor and central `FunctionRegistry` under `src/function/`, organized by domain category. Adding a new built-in scalar function becomes a single-file addition in its category module, with zero edits to `bound_expr.hpp`, `explain.cpp`, `constant_folding.cpp`, or `expression_executor.cpp`.

## 2. Scope, Non-Goals & Constraints

### Goals
- Replace `enum class ScalarFuncKind` with `const ScalarFunction*` on `BoundScalarFuncExpr`.
- Co-locate each scalar function's metadata (`name`, `explain_name`, `aliases`, `[min_args, max_args]`, `volatility`), bind callback, and vectorized evaluation callback in its category file under `src/function/`.
- Eliminate the central `ScalarFuncName` switch in `explain.cpp`, the hardcoded catalog-dependent exclusion in `constant_folding.cpp`, and the monolithic `src/execution/expr/scalar_functions.cpp`.
- Preserve 100% of existing SQL semantics, error messages, SQLSTATEs, `EXPLAIN` output strings, constant-folding behavior, and zero-overhead per-row vectorized execution.
- Follow RockSQL's coding style: clean C++20, logical blank lines separating conceptual blocks, thorough explanatory comments, and 0 compiler warnings under `-Wall -Wextra -Wpedantic`.

### Non-Goals
- **Aggregate functions (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `STRING_AGG`)** remain in `src/binder/bind_functions.cpp` and `src/execution/operators/hash_agg.cpp`. There are only six aggregates and they are tightly coupled to `HashAggAccumulator`; they can adopt a similar registry later if needed.
- **`NULLIF`** remains a bind-time desugaring to `BoundCaseExpr` in `src/binder/bind_functions.cpp` (just like `COALESCE` / `CASE` are special forms). This preserves the strong invariant that every `ScalarFunction` in `FunctionRegistry` has a non-null `eval` callback.
- **No user-defined functions (`CREATE FUNCTION`)** and no dynamic plugin loading in this pass.

### Anti-Goals
- **No static-initialization-order fiasco**: do not use global static constructors or linker-section magic across translation units. `FunctionRegistry` registers each category explicitly inside its singleton constructor.
- **No per-row dispatch overhead**: `BoundScalarFuncExpr` carries `const ScalarFunction*` directly (no runtime name/map lookup during execution), and each function compiles a flat per-row loop via `RunScalarRowLoop<RowFn>`.
- **No circular header includes** across `common/`, `binder/`, `function/`, and `execution/`.

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **Option A (Chosen)** | Self-contained `ScalarFunction` + `FunctionRegistry` + category files under `src/function/`, removing `ScalarFuncKind` enum | Small one-time wiring update across `BoundScalarFuncExpr`, `Binder`, `Explain`, `ConstantFolding`, `ExpressionExecutor`; every future scalar function is a self-contained single-file addition with zero central enum/switch edits | **Selected** |
| **Option B** | Split `bind_functions.cpp` and `scalar_functions.cpp` by category while keeping `ScalarFuncKind` enum | Minimal IR churn, but every new function still requires editing 4–5 central files and recompiling `bound_expr.hpp` | Rejected |

## 4. Architecture & File Layout

### 4.1 Stateless Text / Pattern / Array Utilities (`src/common/text_utils.{hpp,cpp}`)
To keep clean module boundaries (without leaking `src/execution/expr/expr_internal.hpp` into `src/function/`), extract the stateless text/pattern/array helpers currently living in `scalar_functions.cpp` into `src/common/text_utils.{hpp,cpp}`:
- `ToLowerAscii`, `ToUpperAscii`, `Utf8CharLen`
- `MatchLike(text, pattern, case_insensitive)`
- `EvalPosixRegex(text, pattern, case_insensitive, negated, out_matched)`
- `ParsePgArrayText(raw, out, out_braced)` & `FormatPgArrayElement(elem, out)`

Depends only on `common/status.hpp` and the C++ standard library. Shared cleanly by `expression_executor.cpp`, `subquery_executor.cpp`, `string_functions.cpp`, and `array_functions.cpp`.

### 4.2 Public Descriptor (`src/function/scalar_function.hpp`)
Lightweight header included by `bound_expr.hpp`, `constant_folding.cpp`, `explain.cpp`, `bind_functions.cpp`, and `expression_executor.cpp`. Forward-declares AST, Binder, and Execution types to avoid heavy transitive includes:

```cpp
enum class FunctionVolatility {
  IMMUTABLE,          // Pure deterministic function — eligible for RBO constant folding
  CATALOG_DEPENDENT,  // Reads ExecContext::catalog — not folded in stateless RBO
  VOLATILE,           // Non-deterministic / side-effectful — never constant-folded
};

constexpr bool IsConstantFoldable(FunctionVolatility v) noexcept {
  return v == FunctionVolatility::IMMUTABLE;
}

using ScalarFuncBindFn = Result<std::unique_ptr<BoundExpr>> (*)(
    const ScalarFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type);

using ScalarFuncEvalFn = Status (*)(
    const BoundScalarFuncExpr& sf, const std::vector<Vector>& arg_vecs,
    bool all_const, size_t count, Vector* out, const ExecContext* ctx);

struct ScalarFunction {
  std::string_view name;                  // Canonical lowercase SQL name
  std::string_view explain_name;          // Display label in EXPLAIN output
  std::vector<std::string_view> aliases;  // Additional lowercase SQL aliases
  size_t min_args = 0;
  size_t max_args = 0;
  FunctionVolatility volatility = FunctionVolatility::IMMUTABLE;
  ScalarFuncBindFn bind = nullptr;
  ScalarFuncEvalFn eval = nullptr;
};
```

### 4.3 Central Registry (`src/function/function_registry.{hpp,cpp}`)
- `FunctionRegistry::Instance()` returns a process-wide immutable singleton initialized once via C++11 thread-safe static local initialization.
- Its constructor calls explicit category registrars in deterministic order:
  - `RegisterMathFunctions(*this)`
  - `RegisterStringFunctions(*this)`
  - `RegisterArrayFunctions(*this)`
  - `RegisterPgCatalogFunctions(*this)`
- `RegisterScalar(ScalarFunction fn)`:
  - Asserts invariants (`!name.empty()`, `!explain_name.empty()`, `min_args <= max_args`, `bind != nullptr`, `eval != nullptr`, no duplicate name or alias).
  - Stores `std::unique_ptr<ScalarFunction>` in `std::vector<std::unique_ptr<ScalarFunction>>` for stable pointer identity across the process lifetime.
  - Indexes `fn.name` and each alias in `std::unordered_map<std::string_view, const ScalarFunction*>`.
- Exposes `LookupScalar(std::string_view name) const noexcept` and `AllScalars() const noexcept`.

### 4.4 Shared Authoring Helpers (`src/function/function_helpers.{hpp,cpp}`)
Private header for `src/function/*_functions.cpp` providing reusable building blocks so simple functions take only a few lines:
- Bind helpers: `MakeScalarFunc`, `BindTextArg`, `BindIntArg`, `BindBoolArg`, `BindUnaryTextFunc<ReturnTypeId>`, `BindZeroArgTextFunc`, `BindUnaryOidFunc<ReturnTypeId>`.
- Eval helpers: `RunScalarRowLoop<RowFn>`, `EvalAlwaysNullRow`, `EvalConstMetadataRow<kText>`.

### 4.5 Category Implementation Modules (`src/function/`)
Each module co-locates bind + eval + registration for its domain:
- `src/function/math_functions.cpp`: `abs`
- `src/function/string_functions.cpp`: `lower`, `upper`, `length` (aliases: `char_length`, `character_length`)
- `src/function/array_functions.cpp`: `array_upper`, `array_to_string`, `__array_subscript`, `__array_op_any`, `__array_op_all`
- `src/function/pg_catalog_functions.cpp`: `current_schema`, `current_database`, `version`, `pg_get_userbyid`, `pg_table_is_visible`, `format_type`, `pg_get_expr`, `pg_get_indexdef` (`CATALOG_DEPENDENT`), `pg_get_constraintdef`, `pg_partition_ancestors`, `pg_get_statisticsobjdef_columns`, `pg_relation_is_publishable` (`CATALOG_DEPENDENT`)

### 4.6 Downstream Wiring
- **`src/binder/bound_expr.hpp`**: remove `enum class ScalarFuncKind`; `BoundScalarFuncExpr` stores `const ScalarFunction* func`.
- **`src/binder/bound_expr_utils.cpp`**: `BoundExprEquals` compares `sa.func == sb.func || (sa.func && sb.func && sa.func->name == sb.func->name)`.
- **`src/binder/bind_functions.cpp`**: shrinks to aggregate binding + `NULLIF` desugaring + `FunctionRegistry::Instance().LookupScalar(fc.func_name)` dispatch.
- **`src/planner/explain.cpp`**: delete `ScalarFuncName` switch; emit `sf.func ? sf.func->explain_name : "UNKNOWN"`.
- **`src/optimizer/constant_folding.cpp`**: replace hardcoded function exclusions with `sf.func != nullptr && IsConstantFoldable(sf.func->volatility)`.
- **`src/execution/expression_executor.cpp`**: delete `src/execution/expr/scalar_functions.cpp`; evaluate `BoundScalarFuncExpr` directly via `sf.func->eval(...)` after validating `sf.func != nullptr`, `sf.func->eval != nullptr`, and `[min_args, max_args]`.

## 5. Verification Strategy

1. Add a dedicated unit test `tests/unit/function_registry_test.cpp` (`function_registry_test` CTest target) validating:
   - All 21 built-in scalar functions and aliases (`char_length`, `character_length`) resolve via `FunctionRegistry::Instance().LookupScalar(...)`.
   - Every registered entry satisfies non-empty `name`/`explain_name`, `min_args <= max_args`, `bind != nullptr`, `eval != nullptr`.
   - `pg_get_indexdef` and `pg_relation_is_publishable` carry `FunctionVolatility::CATALOG_DEPENDENT`, while pure built-ins carry `IMMUTABLE`.
   - Alias pointers resolve to the exact same `const ScalarFunction*` as their canonical name (`length` == `char_length` == `character_length`).
2. Build all targets with 0 warnings under `-Wall -Wextra -Wpedantic`.
3. Run all 35/35 CTest suites (31 non-loopback + 4 live `psql` 18 E2E) and confirm 100% pass.
