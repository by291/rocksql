# Phase 1.3 (`R5-a`) Aggregate & Table Function Registries Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend `FunctionRegistry` to manage built-in `AggregateFunction` and `TableFunction` descriptors alongside `ScalarFunction`, eliminate `AggFuncKind` and hardcoded `"generate_series"` paths across Parser/Binder/Planner/Optimizer/Explain/Execution, introduce an aligned RAII `Init/Update/Combine/Finalize/Destroy` aggregate state engine in `HashAgg`, and add `bool_and` (alias `every`) and `bool_or` end-to-end.

**Architecture:** We execute in 4 compilable, TDD-verified tasks: (1) define `AggregateFunction` & `TableFunction` contracts and extend `FunctionRegistry` with atomic cross-category validation and unit tests; (2) migrate all 6 existing aggregates (`count`, `sum`, `avg`, `min`, `max`, `string_agg`) + add `bool_and`/`every`/`bool_or` into `src/function/aggregate_functions.cpp`, upgrade `BoundAggExpr` (removing `AggFuncKind`), and rewrite `HashAgg` onto aligned per-group RAII state buffers; (3) migrate `generate_series` into `src/function/table_functions.cpp`, remove `Parser` hardcoding & support multi-column aliases, and generalize `BoundTableFuncRef`/`LogicalTableFunc`/`PhysicalTableFuncNode`/`PhysicalTableFuncSource`; (4) add end-to-end SQL & PG wire E2E tests, check off Phase 1 Item 3 in the roadmap, and pass full CTest + E2E verification.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake + Ninja (`build/`), GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), `sqllogictest_suite`, `pytest` (`e2e_pytest`).

**Spec:** [2026-11-29-p1-3-aggregate-and-table-function-registries-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-p1-3-aggregate-and-table-function-registries-design.md)

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic` (zero compiler warnings).
- Maintain clean code style with logical blank lines and detailed explanatory comments across all modified/added files.
- Preserve 100% existing SQL semantics, SQLSTATE error codes, and `EXPLAIN` output for all existing aggregates (`COUNT(*)`, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `STRING_AGG`) and `generate_series`.
- Guarantee strict over-aligned allocation (`std::align_val_t`) for per-group aggregate state buffers (handling `alignof(__uint128_t) == 16 > alignof(std::max_align_t) == 8` on macOS arm64) and deterministic RAII `Destroy` on all non-trivial aggregate states (even on early error return).
- 100% pass across all unit, integration, sqllogictest, and E2E suites.

## Review Focus

1. **Over-aligned aggregate state buffer & RAII destruction on error**: `HashAggGroupState` / `AggStateBuffer` must align every aggregate slot to `fn->state_align` (including 16-byte `Int128`/`UInt128` on arm64) and invoke `destroy` on every initialized non-trivial state (`MinMaxState`, `StringAggState`) even if `Consume()` or `Finalize()` exits early with `22003` overflow (pinned in Task 2).
2. **Cross-category name collision & atomic rollback in `FunctionRegistry`**: `TryRegisterScalar` / `TryRegisterAggregate` must reject cross-category collisions (`scalar` vs `aggregate`) without partially mutating registry maps; invalid `state_size == 0`, non-power-of-two `state_align`, or null callbacks must be rejected atomically in all build modes (pinned in Task 1).
3. **Associative `Combine` correctness across all 8 built-in aggregates**: `count`, `sum` (`INT8`/`FLOAT8`/`NUMERIC` incl. overflow), `avg` (128-bit integer & 256-bit `NUMERIC` exact division), `min`/`max` (`FLOAT8` `NaN`/`-0.0`, `TEXT`), `string_agg` (delimiter preservation across partial states), and `bool_and`/`every`/`bool_or` (NULL ignoring, empty → `NULL`) must produce identical results whether updated serially or split + combined (pinned in Task 2).
4. **Deferred recording of unresolved-parameter aggregates (`SUM($1)` / `AVG($1)`) & `MIN(NULL)`**: `BindFuncCall` must record normal aggregates into `ctx.collected_aggs` automatically while deferring recording when an aggregate's return type is still `SQL_NULL` due to an unresolved `BoundParamExpr`, without dropping `MIN(NULL)` / `MAX(NULL)` (pinned in Task 2).
5. **Multi-column table function extensibility & unknown table function handling**: `Parser` must parse arbitrary `FROM fn(args...) AS alias(c1, c2, ...)`, `Binder` must reject unknown table functions with `0A000` and excess column aliases with `42601`, and `PhysicalTableFuncSource` must execute a custom multi-column registered `TableFunction` cleanly with zero edits to core engine code (pinned in Task 3).

---

### Task 1: `AggregateFunction` & `TableFunction` Contracts and Extended `FunctionRegistry`

**Files:**
- Create: `src/function/aggregate_function.hpp` (`AggregateExecSpec`, `AggregateFunction`, lifecycle typedefs)
- Create: `src/function/table_function.hpp` (`TableFuncBindData`, `TableFuncState`, `TableFuncColumn`, `TableFuncBindResult`, `TableFunction`)
- Modify: `src/function/function_registry.hpp` (add `TryRegisterAggregate`/`RegisterAggregate`/`LookupAggregate`/`AllAggregates` and `TryRegisterTable`/`RegisterTable`/`LookupTable`/`AllTables` + registrar forward declarations)
- Modify: `src/function/function_registry.cpp` (implement atomic validation, cross-category scalar/aggregate collision checks, and lookups; call `RegisterAggregateFunctions` and `RegisterTableFunctions` stub/real registrars)
- Create: `src/function/aggregate_functions.cpp` (initially empty registrar stub filled in Task 2; registered in `CMakeLists.txt`)
- Create: `src/function/table_functions.cpp` (initially empty registrar stub filled in Task 3; registered in `CMakeLists.txt`)
- Modify: `CMakeLists.txt` (add `src/function/aggregate_functions.cpp`, `src/function/table_functions.cpp`, and `tests/unit/p1_3_agg_table_registry_test.cpp`)
- Create: `tests/unit/p1_3_agg_table_registry_test.cpp`

**Interfaces:**
- Produces: Stable `AggregateFunction` & `TableFunction` descriptors and extended `FunctionRegistry` registration/lookup APIs.

- [ ] **Step 1: Register new source/test files in `CMakeLists.txt` and write failing `FunctionRegistry` contract tests in `tests/unit/p1_3_agg_table_registry_test.cpp`**

Add `P13AggTableRegistryTest` tests *(Review Focus #2)*:
- `AggregateAndTableRegistryValidationAndAtomicity`: test isolated `FunctionRegistry` rejecting empty names/explain_names, `min_args > max_args`, `state_size == 0`, non-power-of-two `state_align`, null callbacks, duplicate aliases, and cross-category `scalar` ↔ `aggregate` name/alias collisions, verifying failed registrations leave the registry completely unmodified.
- `CustomMockAggregateAndTableRegistration`: verify custom aggregate and table descriptors with aliases register atomically and return pointer-identical descriptors across canonical name and alias lookups.

- [ ] **Step 2: Build `rocksql_unit_tests` to confirm RED**

Run: `cmake --build build --target rocksql_unit_tests -j`
Expected: FAIL to compile (`aggregate_function.hpp` / `table_function.hpp` / new registry APIs do not exist yet).

- [ ] **Step 3: Implement `aggregate_function.hpp`, `table_function.hpp`, extended `FunctionRegistry`, and registrar stubs**

- Author `src/function/aggregate_function.hpp` and `src/function/table_function.hpp` with clean forward declarations (zero transitive include bloat for `bound_expr.hpp` / `bound_stmt.hpp`).
- Extend `FunctionRegistry` in `src/function/function_registry.{hpp,cpp}` with release-safe atomic validation and cross-category `scalar_by_name_` / `aggregate_by_name_` collision enforcement.
- Add `src/function/aggregate_functions.cpp` and `src/function/table_functions.cpp` stubs.

- [ ] **Step 4: Build all targets and run unit + non-E2E CTest suite**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 compiler warnings, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/function/ tests/unit/p1_3_agg_table_registry_test.cpp
git commit -m "feat(function): add AggregateFunction and TableFunction contracts to FunctionRegistry"
```

---

### Task 2: Built-In Aggregates, `BoundAggExpr` Generalization & Aligned RAII `HashAgg`

**Files:**
- Modify: `src/function/aggregate_functions.cpp` (implement & register `count`, `sum`, `avg`, `min`, `max`, `string_agg`, `bool_and` [alias `every`], `bool_or` with `Init`/`Update`/`Combine`/`Finalize`/`Destroy`)
- Modify: `src/binder/bound_expr.hpp` (remove `AggFuncKind`; upgrade `BoundAggExpr` to `const AggregateFunction* func`, `std::vector<std::unique_ptr<BoundExpr>> args`, `bool is_star`)
- Modify: `src/binder/bound_expr_visitor.hpp` (`ForEachChildExpr`/`Mut` and `VisitBoundSelectExprsMut` loop over `agg.args`)
- Modify: `src/binder/bound_expr_utils.cpp` (`BoundExprEqualsImpl` compares `BoundAggExpr` via `func` identity, `is_star`, and `args`)
- Modify: `src/binder/bind_functions.cpp` (remove hardcoded `GetAggBindRegistry()`; dispatch Tier 1 via `FunctionRegistry::Instance().LookupAggregate` and centralize `RecordUniqueAggregate` with unresolved-param guard)
- Modify: `src/optimizer/constant_folding.cpp` (`LogicalPlanKind::AGGREGATE` folds every `arg` in `agg->args`)
- Modify: `src/planner/logical_planner.cpp` (`InferAggLabel` uses `agg.func->explain_name`, `agg.is_star`, `agg.args` with zero switches)
- Modify: `src/planner/explain.cpp` (remove `AggFuncName`; format `BoundAggExpr` directly via `agg.func->explain_name`, `agg.is_star`, and `agg.args`)
- Modify: `src/execution/analytics_operators.hpp` & `src/execution/operators/hash_agg.cpp` (replace `HashAggAccumulator` & switches with over-aligned RAII `AggStateBuffer` + `AggregateExecSpec` callback dispatch)
- Modify: `tests/unit/m3_parser_binder_test.cpp` (update `AggFuncKind` assertions on lines 131-133 to check `func->name` & `is_star`)
- Modify: `tests/unit/p1_3_agg_table_registry_test.cpp` (add built-in aggregate registry, `Combine` associativity, RAII error-path destruction, and `bool_and`/`every`/`bool_or` tests)

**Interfaces:**
- Consumes: `AggregateFunction` and `FunctionRegistry::LookupAggregate` from Task 1.
- Produces: Registry-driven `BoundAggExpr`, aligned RAII `HashAgg` state engine, 8 built-in aggregates with verified `Combine`.

- [ ] **Step 1: Add failing aggregate registry, `Combine`, RAII, and `bool_and`/`every`/`bool_or` tests to `tests/unit/p1_3_agg_table_registry_test.cpp`**

Add tests *(Review Focus #1, #3, #4)*:
- `AllBuiltinAggregatesRegisteredAndValid`: verify all 8 built-in aggregates (`count`, `sum`, `avg`, `min`, `max`, `string_agg`, `bool_and` [alias `every`], `bool_or`) are registered with valid layout & non-null callbacks; verify `every` points to `bool_and` with `explain_name == "BOOL_AND"`.
- `BuiltinAggregateCombineAssociativity`: directly drive `Init` → `Update` on split partitions → `Combine` → `Finalize` → `Destroy` for every built-in aggregate (`COUNT(*)`, `COUNT`, `SUM` INT8/FLOAT8/NUMERIC, `AVG` INT8/FLOAT8/NUMERIC, `MIN`/`MAX` INT4/FLOAT8-NaN/TEXT, `STRING_AGG` with per-row delimiters, `BOOL_AND`, `BOOL_OR`), including empty-state combines and `SUM` overflow propagation.
- `BoolAndEveryBoolOrEndToEndSql`: execute `BOOL_AND`, `EVERY`, `BOOL_OR` over grouped, ungrouped, all-NULL, mixed-NULL, and 0-row tables (plus `HAVING`, `ORDER BY`, `EXPLAIN`, and type error `BOOL_AND(1)` → `42883`).
- `HashAggOverflowDestroysNonTrivialStatesCleanly` *(Review Focus #1)*: run a query mixing `STRING_AGG` + `MIN` + overflowing `SUM` (`INT8` overflow) so `HashAggSink::Consume` aborts mid-batch and `HashAggState` tears down cleanly without leaks.

- [ ] **Step 2: Build and run targeted tests to confirm RED**

Run: `cmake --build build --target rocksql_unit_tests -j && ./build/rocksql_unit_tests --gtest_filter="P13AggTableRegistryTest.*"`
Expected: FAIL (built-in aggregates not registered yet; `bool_and`/`every`/`bool_or` fail to bind).

- [ ] **Step 3: Implement built-in aggregates, upgrade `BoundAggExpr`, and rewrite `HashAgg` onto aligned RAII state buffers**

- Implement all 8 aggregates in `src/function/aggregate_functions.cpp` (extracting the 256-bit `NUMERIC` `AVG` arithmetic cleanly from `hash_agg.cpp`).
- Remove `AggFuncKind` and update `BoundAggExpr`, visitor, utils, `bind_functions.cpp`, `constant_folding.cpp`, `logical_planner.cpp`, `explain.cpp`, `analytics_operators.hpp`, and `hash_agg.cpp`.
- Update `tests/unit/m3_parser_binder_test.cpp:131-133`.

- [ ] **Step 4: Build all targets and run unit + integration + SLT suites**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 compiler warnings, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ tests/
git commit -m "feat(sql): migrate aggregates to FunctionRegistry, aligned RAII HashAgg, and add bool_and/bool_or"
```

---

### Task 3: `TableFunction` Migration (`generate_series`), Multi-Column Support & Generic `PhysicalTableFuncSource`

**Files:**
- Modify: `src/function/table_functions.cpp` (implement & register `generate_series` with `TableFuncBindData` / `TableFuncState`, `bind`/`init`/`scan`)
- Modify: `src/parser/ast.hpp` (`ast::TableFuncExpr::col_aliases` → `std::vector<std::string>`)
- Modify: `src/parser/parse_stmt.cpp` (remove hardcoded `"generate_series"` check and 1-column alias cap in `ParseRangeFunction`)
- Modify: `src/parser/parse_expr.cpp` (update `CloneTableExpr` for `col_aliases`)
- Modify: `src/binder/bound_stmt.hpp` (`BoundTableFuncRef` carries `const TableFunction* func`, `bind_data`, `std::vector<TableFuncColumn> columns`)
- Modify: `src/binder/bound_expr_utils.cpp` (update `CloneBoundTableRef` & `BoundTableRefEqualsImpl` for `BoundTableFuncRef`)
- Modify: `src/binder/bind_select.cpp` (`BindTableFuncExpr` dispatches via `FunctionRegistry::Instance().LookupTable`, validates multi-column aliases `42601`, binds all returned columns)
- Modify: `src/planner/logical_plan.hpp` & `src/planner/physical_plan.hpp` (`LogicalTableFunc` & `PhysicalTableFuncNode` carry `const TableFunction* func` + `std::shared_ptr<const TableFuncBindData> bind_data`)
- Modify: `src/planner/logical_planner.cpp`, `src/planner/physical_planner.cpp`, `src/planner/explain.cpp` (thread `func` & `bind_data`; emit `FunctionScan on <func->name>`)
- Modify: `src/execution/scan_operators.hpp`, `src/execution/operators/union_table_func.cpp`, `src/execution/pipeline.cpp` (replace `generate_series`-specific fields with generic `func_->init` + `func_->scan` driver)
- Modify: `tests/unit/p1_3_agg_table_registry_test.cpp` (add `generate_series` registry, unknown table function, alias arity error, and multi-column custom `TableFunction` execution tests)

**Interfaces:**
- Consumes: `TableFunction` and `FunctionRegistry::LookupTable` from Task 1.
- Produces: Zero-hardcoding Parser/Binder/Planner/Executor table-valued function pipeline supporting multi-column outputs.

- [ ] **Step 1: Add failing table-function registry & multi-column extensibility tests to `tests/unit/p1_3_agg_table_registry_test.cpp`**

Add tests *(Review Focus #5)*:
- `GenerateSeriesRegisteredAndUnknownTableFuncRejectedAtBind`: verify `FunctionRegistry::Instance().LookupTable("generate_series")` is non-null; verify `Parser::Parse("SELECT * FROM unknown_tvf(1, 2) AS t(a, b)")` succeeds at parse time and fails at bind time with `SqlState::FEATURE_NOT_SUPPORTED`; verify `SELECT * FROM generate_series(1, 3) AS g(a, b)` fails at bind time with `SqlState::SYNTAX_ERROR` (`42601`).
- `CustomMultiColumnTableFunctionExecutesViaPhysicalSource`: construct a 2-column mock `TableFunction` (`(idx INT4, label TEXT)`), execute it through `PhysicalTableFuncSource` across multiple batches, and verify exact multi-column rows and clean termination.

- [ ] **Step 2: Build and run targeted tests to confirm RED**

Run: `cmake --build build --target rocksql_unit_tests -j && ./build/rocksql_unit_tests --gtest_filter="P13AggTableRegistryTest.*"`
Expected: FAIL (`Parser` still rejects unknown table functions and multi-column aliases; `LookupTable("generate_series")` returns `nullptr`).

- [ ] **Step 3: Implement `generate_series` in `table_functions.cpp` and generalize Parser/Binder/Planner/Executor**

- Implement `RegisterTableFunctions` with `generate_series` in `src/function/table_functions.cpp`.
- Remove hardcoded `"generate_series"` and 1-column alias checks in `src/parser/parse_stmt.cpp`; update `ast::TableFuncExpr` & `CloneTableExpr`.
- Update `BoundTableFuncRef`, `BindTableFuncExpr`, `LogicalTableFunc`, `PhysicalTableFuncNode`, `ExplainFormatter`, `PipelineBuilder`, and `PhysicalTableFuncSource`.

- [ ] **Step 4: Build all targets and run unit + integration + SLT suites**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 compiler warnings, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ tests/
git commit -m "feat(sql): migrate table functions to FunctionRegistry with multi-column support"
```

---

### Task 4: Wire E2E Verification, Roadmap Checkoff & Full Suite Gate

**Files:**
- Modify: `tests/e2e/test_m4_ecosystem.py` (add live PG wire `psycopg` E2E test for `bool_and`, `every`, `bool_or`, `generate_series`, `EXPLAIN`, and unknown table function / bad alias recovery)
- Modify: `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` (check off Phase 1 Item 3 `[x] **R5-a**`)

**Interfaces:**
- Consumes: Complete Phase 1.3 aggregate & table function registry stack from Tasks 1–3.
- Produces: Live PG wire E2E coverage and updated Phase 1 roadmap.

- [ ] **Step 1: Add live PG wire E2E test in `tests/e2e/test_m4_ecosystem.py`**

Verify over real TCP `psycopg3`:
- `SELECT grp, bool_and(flag), every(flag), bool_or(flag) FROM ... GROUP BY grp ORDER BY grp` including all-true, mixed, all-false, all-NULL groups, and 0-row ungrouped query returning `(None, None, None)`.
- `EXPLAIN` renders `BOOL_AND(flag)` and `BOOL_OR(flag)` and `FunctionScan on generate_series`.
- `SELECT * FROM generate_series(%t, %t, %t) AS g(v)` parameterized execution over wire.
- `SELECT * FROM unknown_tvf(1)` raises `FeatureNotSupported` (`0A000`) and leaves the live connection healthy.

- [ ] **Step 2: Run full verification suite (Build + Unit + Integration + SLT + E2E)**

Run:
1. `cmake --build build -j`
2. `ctest --test-dir build -LE e2e --output-on-failure -j4`
3. `ctest --test-dir build -L e2e --output-on-failure`

Expected: 0 compiler warnings, 100% PASS across all tiers.

- [ ] **Step 3: Check off Phase 1 Item 3 in roadmap and commit**

Update `[ ] **R5-a**` → `[x] **R5-a**` in `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md`, then commit:

```bash
git add tests/e2e/test_m4_ecosystem.py docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md
git commit -m "test(e2e): add wire tests for aggregate/table function registries, check off P1.3"
```
