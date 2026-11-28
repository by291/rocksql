# Scalar Function Registry & Category Modules Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the central `ScalarFuncKind` enum and monolithic scalar function files with a self-contained `ScalarFunction` descriptor, `FunctionRegistry`, and category modules under `src/function/` so future built-in scalar functions can be added in a single category file with zero edits to core IR, binder dispatch, planner `EXPLAIN`, optimizer constant folding, or executor wiring.

**Architecture:** Extract stateless text/pattern/array helpers into `src/common/text_utils.{hpp,cpp}` to guarantee acyclic headers across `common/`, `binder/`, `function/`, and `execution/`. Introduce `src/function/scalar_function.hpp`, `src/function/function_registry.{hpp,cpp}`, `src/function/function_helpers.{hpp,cpp}`, and four domain modules (`math_functions.cpp`, `string_functions.cpp`, `array_functions.cpp`, `pg_catalog_functions.cpp`) that co-locate metadata, bind callbacks, and compile-time templated vectorized chunk evaluators, then replace `BoundScalarFuncExpr::func` with `const ScalarFunction*`.

**Tech Stack:** C++20, CMake + Ninja + vcpkg (`--preset default`), GoogleTest (`GTest::gtest_main`), CTest (`35` suites total including `psql` 18 E2E).

**Spec:** `docs/superpowers/specs/2026-11-28-scalar-function-registry-design.md`

## Global Constraints

- C++20, zero compiler warnings under `-Wall -Wextra -Wpedantic` across all targets.
- Mandatory coding style (explicit user requirement): clean, readable code with **logical blank lines** separating conceptual blocks and **rich, thorough explanatory comments** throughout every new and modified file.
- Work directly on `main` (no worktree / feature branch).
- Zero SQL/wire/EXPLAIN/error-message behavior changes across all 34 existing CTest suites.
- No static-initialization-order-fiasco registration hacks (explicit deterministic registration inside `FunctionRegistry`'s constructor).
- No per-row virtual dispatch or hash-map lookup during vectorized execution (`BoundScalarFuncExpr` holds `const ScalarFunction*` directly and evaluators use `RunScalarRowLoop<RowFn>`).
- Keep aggregate functions (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `STRING_AGG`) and `NULLIF` desugaring in `src/binder/bind_functions.cpp` so every registered `ScalarFunction` strictly satisfies `eval != nullptr`.
- No raw C++ exceptions crossing engine boundaries (catch `std::regex_error` inside `EvalPosixRegex` and return `SqlState::INVALID_REGULAR_EXPRESSION`).
- Never use bare `__int128` outside `src/common/type.hpp` (always use `Int128` / `UInt128`).

## Review Focus

1. **Alias pointer identity & `BoundExprEquals`**: `length`, `char_length`, and `character_length` must resolve to the exact same `const ScalarFunction*` so `BoundExprEquals`, deduplication, and `EXPLAIN` (`LENGTH`) behave identically across aliases.
2. **Null-pointer defensive guards**: `BoundExprEquals`, `Explain`, `ConstantFolding`, and `ExpressionExecutor` must safely guard `sf.func == nullptr` (and `sf.func->eval == nullptr`) without UB.
3. **Volatility / constant-folding fidelity**: `pg_get_indexdef` and `pg_relation_is_publishable` must be `FunctionVolatility::CATALOG_DEPENDENT` (never folded in stateless RBO), while pure `IMMUTABLE` functions (`abs`, `lower`, `upper`, `length`, `current_database`, `version`, etc.) still constant-fold.
4. **Diagnostic & SQLSTATE preservation**: arity mismatches, unknown functions, `INT32_MIN`/`INT64_MIN` overflow (`22003`), and invalid POSIX regex (`2201B`) must preserve exact SQLSTATE and error message compatibility.
5. **Constant-vector & empty-chunk execution**: `RunScalarRowLoop` must preserve `VectorType::CONSTANT` when `all_const == true` (including 0-arg metadata functions) and handle `chunk.size() == 0` cleanly.

---

### Task 1: Extract Stateless Text, Pattern & Array Utilities into `src/common/text_utils.{hpp,cpp}`

**Files:**
- Create: `src/common/text_utils.hpp`
- Create: `src/common/text_utils.cpp`
- Modify: `src/execution/expr/expr_internal.hpp:39-50,204-236`
- Modify: `src/execution/expr/scalar_functions.cpp:17-155,720-924`
- Modify: `src/execution/expression_executor.cpp:318-335`
- Modify: `src/execution/expr/subquery_executor.cpp:175-185`
- Modify: `CMakeLists.txt:16-55`
- Test: `tests/unit/common_test.cpp`

**Interfaces:**
- Consumes: `common/status.hpp` (`Status`, `SqlState`)
- Produces (`namespace rocksql::text_utils` in `src/common/text_utils.hpp`):
  - `[[nodiscard]] constexpr char ToLowerAscii(char ch) noexcept`
  - `[[nodiscard]] constexpr char ToUpperAscii(char ch) noexcept`
  - `[[nodiscard]] size_t Utf8CharLen(std::string_view sv, size_t pos) noexcept`
  - `[[nodiscard]] bool MatchLike(std::string_view text, std::string_view pattern, bool case_insensitive) noexcept`
  - `[[nodiscard]] Status EvalPosixRegex(std::string_view text, std::string_view pattern, bool case_insensitive, bool negated, bool* out_matched)`
  - `void ParsePgArrayText(std::string_view raw, std::vector<std::optional<std::string>>* out, bool* out_braced = nullptr)`
  - `void FormatPgArrayElement(std::string_view elem, std::string* out)`

- [ ] **Step 1: Add unit tests for `text_utils` in `tests/unit/common_test.cpp`**

Add tests in `tests/unit/common_test.cpp` covering `text_utils`:
- `TextUtilsTest.LikeAndUtf8`: verifies `Utf8CharLen` on ASCII + 2/3/4-byte UTF-8 + truncated trailing byte, and `MatchLike` with `%`, `_` (single UTF-8 codepoint), `\` literal escape, and `case_insensitive = true/false`.
- `TextUtilsTest.PosixRegex`: verifies `EvalPosixRegex` for match, negated match, case-insensitive match, and invalid regex (`"[unclosed"`) returning `SqlState::INVALID_REGULAR_EXPRESSION`.
- `TextUtilsTest.PgArrayTextRoundTrip`: verifies `ParsePgArrayText` on `{a,"b,c",NULL,"d\"e"}` (`out_braced == true`, `std::nullopt` for unquoted `NULL`), empty `{}`, space-delimited `1 2 3` (`out_braced == false`), and `FormatPgArrayElement` quoting empty strings, `"null"`, commas, spaces, quotes, and backslashes.

- [ ] **Step 2: Run build to confirm the new tests fail before `text_utils` exists**

Run: `cmake --build --preset default --target common_test`
Expected: FAIL with missing header `"common/text_utils.hpp"`.

- [ ] **Step 3: Implement `src/common/text_utils.hpp` and `src/common/text_utils.cpp`**

Create both files with clear banner comments, logical blank lines separating sections (UTF-8/ASCII helpers, `LIKE`/`ILIKE` matcher, POSIX ERE regex evaluator, PostgreSQL array literal parser/formatter), and zero dependencies on `binder/` or `execution/`. Move the exact algorithms from `src/execution/expr/scalar_functions.cpp` verbatim so behavior is 100% unchanged. Register `src/common/text_utils.cpp` in `CMakeLists.txt` right after `src/common/value.cpp`.

- [ ] **Step 4: Rewire `expression_executor.cpp`, `subquery_executor.cpp`, `scalar_functions.cpp`, and `expr_internal.hpp`**

- Replace `expr_detail::MatchLike`, `expr_detail::EvalTextRegex`, `expr_detail::ParsePgArrayText`, `expr_detail::FormatPgArrayElement`, and duplicate `ToLowerAscii`/`ToUpperAscii` definitions with calls to `rocksql::text_utils::*` (including `"common/text_utils.hpp"` where needed).
- Remove the moved helper declarations from `src/execution/expr/expr_internal.hpp` and moved definitions from `src/execution/expr/scalar_functions.cpp`.

- [ ] **Step 5: Build and run `common_test` + non-loopback CTest suites**

Run:
- `cmake --build --preset default` (expect 0 warnings under `-Wall -Wextra -Wpedantic`)
- `ctest --preset default -R '^(common_test|m3_expressions_test|m4_pg_catalog_test)$' --timeout 30 --output-on-failure` (expect 3/3 PASS)

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt src/common/text_utils.hpp src/common/text_utils.cpp src/execution/expr/expr_internal.hpp src/execution/expr/scalar_functions.cpp src/execution/expression_executor.cpp src/execution/expr/subquery_executor.cpp tests/unit/common_test.cpp
git commit -m "refactor(common): extract stateless text, pattern, and array utilities into text_utils"
```

---

### Task 2: Introduce `src/function/` Registry & Category Modules and Replace `ScalarFuncKind`

**Files:**
- Create: `src/function/scalar_function.hpp`
- Create: `src/function/function_registry.hpp`
- Create: `src/function/function_registry.cpp`
- Create: `src/function/function_helpers.hpp`
- Create: `src/function/function_helpers.cpp`
- Create: `src/function/math_functions.cpp`
- Create: `src/function/string_functions.cpp`
- Create: `src/function/array_functions.cpp`
- Create: `src/function/pg_catalog_functions.cpp`
- Create: `tests/unit/function_registry_test.cpp`
- Delete: `src/execution/expr/scalar_functions.cpp`
- Modify: `CMakeLists.txt`
- Modify: `src/binder/bound_expr.hpp:88-116,394-415`
- Modify: `src/binder/bound_expr_utils.cpp:436-449`
- Modify: `src/binder/bind_functions.cpp`
- Modify: `src/planner/explain.cpp:108-156,392-404`
- Modify: `src/optimizer/constant_folding.cpp:804-823`
- Modify: `src/execution/expr/expr_internal.hpp:1-25,204-237`
- Modify: `src/execution/expression_executor.cpp:1268-1271`

**Interfaces:**
- Consumes:
  - `common/text_utils.hpp` (Task 1)
  - `binder/binder_internal.hpp` (`BindContext`, `BindExpr`, `EnsureCast`, `IsStringLiteral`)
  - `catalog/pg_catalog_virtual.hpp` (`FormatPgTypeName`, `FormatPgIndexDef`, `detail::IsPgRelationPublishable`)
  - `execution/vector.hpp`, `execution/exec_context.hpp`, `execution/expression_executor.hpp`
- Produces:
  - `src/function/scalar_function.hpp`:
    - `enum class FunctionVolatility { IMMUTABLE, CATALOG_DEPENDENT, VOLATILE }`
    - `[[nodiscard]] constexpr bool IsConstantFoldable(FunctionVolatility v) noexcept`
    - `using ScalarFuncBindFn = Result<std::unique_ptr<BoundExpr>> (*)(const ScalarFunction& self, const ast::FuncCallExpr& fc, const binder_detail::BindContext& ctx, LogicalType expected_type)`
    - `using ScalarFuncEvalFn = Status (*)(const BoundScalarFuncExpr& sf, const std::vector<Vector>& arg_vecs, bool all_const, size_t count, Vector* out, const ExecContext* ctx)`
    - `struct ScalarFunction { std::string_view name; std::string_view explain_name; std::vector<std::string_view> aliases; size_t min_args = 0; size_t max_args = 0; FunctionVolatility volatility = FunctionVolatility::IMMUTABLE; ScalarFuncBindFn bind = nullptr; ScalarFuncEvalFn eval = nullptr; }`
  - `src/function/function_registry.hpp`:
    - `class FunctionRegistry`: `static const FunctionRegistry& Instance()`, `void RegisterScalar(ScalarFunction fn)`, `[[nodiscard]] const ScalarFunction* LookupScalar(std::string_view name) const noexcept`, `[[nodiscard]] const std::vector<std::unique_ptr<ScalarFunction>>& AllScalars() const noexcept`
    - Category registrars declared in `namespace rocksql::function_detail`: `RegisterMathFunctions`, `RegisterStringFunctions`, `RegisterArrayFunctions`, `RegisterPgCatalogFunctions`
  - `src/binder/bound_expr.hpp`:
    - `struct BoundScalarFuncExpr` stores `const ScalarFunction* func` (with `enum class ScalarFuncKind` removed).

- [ ] **Step 1: Write `tests/unit/function_registry_test.cpp` and register `function_registry_test` in `CMakeLists.txt`**

Create `tests/unit/function_registry_test.cpp` covering every item in Review Focus:
- `FunctionRegistryTest.AllBuiltinsRegisteredAndValid`: asserts `AllScalars().size() == 21`; iterates every entry confirming `!name.empty()`, `!explain_name.empty()`, `min_args <= max_args`, `bind != nullptr`, `eval != nullptr`, and `LookupScalar(entry->name) == entry.get()`.
- `FunctionRegistryTest.AliasPointerIdentity`: asserts `LookupScalar("length") != nullptr`, `LookupScalar("char_length") == LookupScalar("length")`, `LookupScalar("character_length") == LookupScalar("length")`, and `explain_name == "LENGTH"`.
- `FunctionRegistryTest.VolatilityClassification`: asserts `pg_get_indexdef` and `pg_relation_is_publishable` have `FunctionVolatility::CATALOG_DEPENDENT` (`!IsConstantFoldable(...)`), while `abs`, `lower`, `upper`, `length`, `array_upper`, `array_to_string`, `current_schema`, `current_database`, `version`, `format_type`, `pg_get_userbyid`, `pg_table_is_visible` have `FunctionVolatility::IMMUTABLE` (`IsConstantFoldable(...)`).
- `FunctionRegistryTest.UnknownLookupReturnsNull`: asserts `LookupScalar("nonexistent_fn") == nullptr`, `LookupScalar("nullif") == nullptr`, `LookupScalar("count") == nullptr`.
- `FunctionRegistryTest.BoundExprEqualsAndNullSafety`: verifies `BoundExprEquals` treats two `BoundScalarFuncExpr` nodes with the same `ScalarFunction*` (including bound via `length` vs `char_length`) as equal, different functions as unequal, and `sf.func == nullptr` safely returns false / `ExpressionExecutor::Evaluate` returns `SqlState::INTERNAL_ERROR` without crashing.

- [ ] **Step 2: Create `src/function/` core headers & implementation**

Implement with clear file banners, logical blank lines, and thorough comments:
1. `src/function/scalar_function.hpp` — forward declarations + `FunctionVolatility` + `IsConstantFoldable` + `ScalarFuncBindFn` + `ScalarFuncEvalFn` + `ScalarFunction`.
2. `src/function/function_registry.hpp` & `src/function/function_registry.cpp` — `FunctionRegistry` singleton calling `RegisterMathFunctions`, `RegisterStringFunctions`, `RegisterArrayFunctions`, `RegisterPgCatalogFunctions` in deterministic order; `RegisterScalar` asserting non-empty names, valid arity, non-null callbacks, and no duplicate name/alias registrations.
3. `src/function/function_helpers.hpp` & `src/function/function_helpers.cpp` — shared bind helpers (`MakeScalarFunc`, `BindTextArg`, `BindIntArg`, `BindBoolArg`, `BindUnaryTextFunc<ReturnTypeId>`, `BindZeroArgTextFunc`, `BindUnaryOidFunc<ReturnTypeId>`) and vectorized evaluation helpers (`RunScalarRowLoop<RowFn>`, `EvalAlwaysNullRow`, `EvalConstMetadataRow<kText>`).

- [ ] **Step 3: Create the four category modules under `src/function/`**

Move both bind and eval logic for each scalar function into its domain file (keeping exact SQL error messages, SQLSTATEs, `explain_name`, arity bounds, and volatility):
1. `src/function/math_functions.cpp`: `abs` (`explain_name = "ABS"`, arity `[1, 1]`, `IMMUTABLE`, preserves `INT32_MIN`/`INT64_MIN`/`Int128` min overflow checks).
2. `src/function/string_functions.cpp`: `lower` (`"LOWER"`), `upper` (`"UPPER"`), `length` (`"LENGTH"`, aliases `{"char_length", "character_length"}`), all arity `[1, 1]`, `IMMUTABLE`.
3. `src/function/array_functions.cpp`: `array_upper` (`"array_upper"`, `[2, 2]`), `array_to_string` (`"array_to_string"`, `[2, 3]`), `__array_subscript` (`"array_subscript"`, `[2, 2]`), `__array_op_any` (`"array_op_any"`, `[3, 3]`), `__array_op_all` (`"array_op_all"`, `[3, 3]`), all `IMMUTABLE`, using `rocksql::text_utils::ParsePgArrayText`, `rocksql::text_utils::EvalPosixRegex`, and `rocksql::CompareNonNullPgValues` from `execution/tuple_utils.hpp` (never including `execution/expr/expr_internal.hpp`).
4. `src/function/pg_catalog_functions.cpp`: `current_schema`, `current_database`, `version` (`[0, 0]`, `IMMUTABLE`), `pg_get_userbyid`, `pg_table_is_visible`, `format_type`, `pg_get_expr`, `pg_get_indexdef` (`[1, 3]`, `CATALOG_DEPENDENT`), `pg_get_constraintdef`, `pg_partition_ancestors`, `pg_get_statisticsobjdef_columns`, `pg_relation_is_publishable` (`[1, 1]`, `CATALOG_DEPENDENT`).

- [ ] **Step 4: Replace `ScalarFuncKind` across IR, Binder, Explain, ConstantFolding, and ExpressionExecutor**

1. `src/binder/bound_expr.hpp`: include `"function/scalar_function.hpp"`, remove `enum class ScalarFuncKind`, change `BoundScalarFuncExpr::func` to `const ScalarFunction*`.
2. `src/binder/bound_expr_utils.cpp`: update `BoundExprEquals` for `BoundExprKind::SCALAR_FUNC` to check `(sa.func == sb.func) || (sa.func != nullptr && sb.func != nullptr && sa.func->name == sb.func->name)`.
3. `src/binder/bind_functions.cpp`: remove all migrated scalar bind handlers and helpers; keep only the 6 aggregates + `BindNullIf` + `BindFuncCall` (looking up aggregates/`nullif` first, then `FunctionRegistry::Instance().LookupScalar(fc.func_name)`, preserving exact unknown-function error messages and `agg_star` checks).
4. `src/planner/explain.cpp`: delete `ScalarFuncName` switch; emit `(sf.func != nullptr) ? sf.func->explain_name : std::string_view{"UNKNOWN"}`.
5. `src/optimizer/constant_folding.cpp`: replace hardcoded `PG_GET_INDEXDEF`/`PG_RELATION_IS_PUBLISHABLE` checks with `sf.func != nullptr && IsConstantFoldable(sf.func->volatility)`.
6. `src/execution/expression_executor.cpp` & `src/execution/expr/expr_internal.hpp`: delete `src/execution/expr/scalar_functions.cpp` and remove `EvalScalarFunc` from `expr_internal.hpp`; add a compact local `EvalScalarFunc` helper in `expression_executor.cpp` validating `sf.func != nullptr && sf.func->eval != nullptr` and `[min_args, max_args]`, evaluating `sf.args`, and invoking `sf.func->eval(...)`.
7. `CMakeLists.txt`: replace `src/execution/expr/scalar_functions.cpp` with the new `src/function/*.cpp` sources and add `function_registry_test`.

- [ ] **Step 5: Build and run full 35-suite verification**

Run:
- `cmake --build --preset default` (expect 0 compiler warnings under `-Wall -Wextra -Wpedantic`)
- `ctest --preset default -E 'psql_.*_test' --timeout 30 --output-on-failure` (expect 31/31 PASS)
- `ctest --preset default -R 'psql_.*_test' --timeout 30 --output-on-failure` (expect 4/4 PASS)

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt src/function/ src/binder/ src/planner/explain.cpp src/optimizer/constant_folding.cpp src/execution/ tests/unit/function_registry_test.cpp
git commit -m "refactor(function): add ScalarFunction registry and category modules, remove ScalarFuncKind enum"
```
