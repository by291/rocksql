# Phase 1.4 (`R6-b`): Planner-Time Subquery Pre-Planning & Nested `EXPLAIN [ANALYZE]` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move all non-decorrelated expression subquery planning out of runtime `SubqueryExecutor` into `Planner::CreatePhysicalPlan`, sever the `src/execution/ -> planner/planner.hpp` reverse dependency completely, attach immutable `std::shared_ptr<const PhysicalPlanNode> compiled_plan` onto `BoundSubqueryExpr`, and render nested `InitPlan` / `SubPlan` physical trees with `loops` / `(never executed)` telemetry in `EXPLAIN [ANALYZE]`.

**Architecture:** We execute in 3 compilable, TDD-verified tasks: (1) attach `compiled_plan` to `BoundSubqueryExpr`, add `snapshot_read_ts` to `Planner::CreatePhysicalPlan` and eagerly pre-plan all expression subqueries top-down (including multi-level correlated & `test_expr` subqueries), remove `#include "planner/planner.hpp"` / `GetOrCompileSubqueryPlan` / `SubqueryExecCache::compiled_plans` from `src/execution/`, and add unit tests; (2) add exhaustive `ForEachPhysicalNodeExpr` in `physical_plan.hpp`, extend `OperatorTelemetry` with `loops` and shared `PipelineTelemetryTable*` propagation across nested `InitPlan`/`SubPlan` runs, and update `Planner::FormatExplain` to render indented `InitPlan N` / `SubPlan N` trees with `actual rows / time / loops` and `(never executed)`; (3) add wire E2E tests in `tests/e2e/test_m4_ecosystem.py`, update `tests/unit/p1_2_expr_bounds_limit_test.cpp` (if desired) or verify full compatibility, check off Phase 1 Item 4 (`R6-b`) in the roadmap, and pass full CTest + E2E verification.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake + Ninja (`build/`), GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), `sqllogictest_suite`, `pytest` (`e2e_pytest`).

**Spec:** [2026-11-29-p1-4-planner-subquery-preplanning-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-p1-4-planner-subquery-preplanning-design.md)

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic` (zero compiler warnings).
- Maintain clean code style with logical blank lines and detailed explanatory comments across all modified/added files.
- Strict acyclic dependency: zero `#include "planner/planner.hpp"` and zero `Planner::` references anywhere under `src/execution/`, and zero `#include "planner/..."` under `src/binder/`.
- Preserve 100% existing SQL semantics, SQLSTATE error codes, and top-level `EXPLAIN` / `EXPLAIN ANALYZE` format compatibility.
- 100% pass across all unit, integration, sqllogictest, and E2E suites.

## Review Focus

1. **Zero `execution -> planner` runtime dependency & fail-fast on uncompiled `BoundSubqueryExpr`**: `src/execution/expr/subquery_executor.cpp` must not include `planner/planner.hpp` or call `Planner::*`, `SubqueryExecCache::compiled_plans` must be removed, and `EvalSubquery` must return `SqlState::INTERNAL_ERROR` if `sub.compiled_plan == nullptr` (pinned in Task 1).
2. **Multi-level & grandparent-skipping correlated outer-slot resolution ordering**: `ResolvePhysicalExpr` must run `ResolveSubqueryOuterSlots(..., target_depth=1, input_slots)` across `sub.subquery` BEFORE recursively calling `CreateLogicalPlan` -> `OptimizeLogicalPlan` -> `CreatePhysicalPlan` on `sub.subquery`, and must also pre-plan nested subqueries inside `sub.test_expr`, forwarding `snapshot_read_ts` throughout (pinned in Task 1).
3. **Pointer identity & lifetime across `BoundSubqueryExpr::Clone()` and `PipelineExecutor` telemetry**: `BoundSubqueryExpr::Clone()` must share `compiled_plan` (O(1)) so `PipelineTelemetryTable` node addresses match `FormatExplain`, and `PipelineExecutor` must declare `telemetry_` BEFORE `exec_ctx_` and `pipelines_` so borrowed telemetry pointers never dangle during teardown (pinned in Tasks 1 & 2).
4. **Exhaustive `ForEachPhysicalNodeExpr` & EPQ deduplication in `EXPLAIN`**: `ForEachPhysicalNodeExpr` must cover all 18 `PhysicalPlanKind` variants without `default:`, excluding hidden EPQ shadow predicates (`LockRows::epq_filter_predicate`, `Update::where_predicate`, `Delete::where_predicate`) from `EXPLAIN` so `EXPLAIN UPDATE/DELETE/FOR UPDATE` never emits duplicate subplan blocks, while still pre-planning them during `CreatePhysicalPlan` (pinned in Task 2).
5. **Accurate `EXPLAIN ANALYZE` `loops` & `(never executed)` accounting**: Uncorrelated `InitPlan` cached after 1 run must report `loops=1`, correlated `SubPlan` over `N` outer rows must report `loops=N` with summed `actual rows` and `time`, short-circuited or 0-outer-row subplans must report `(never executed)`, nested 2-level subplans must accumulate their own independent loop counts, and top-level operators must preserve `(actual rows=X time=Y.YYms)` without regressions (pinned in Task 2).

---

### Task 1: Eager Subquery Pre-Planning in `Planner::CreatePhysicalPlan` & Sever `execution -> planner`

**Files:**
- Modify: `src/binder/bound_expr.hpp` (forward-declare `struct PhysicalPlanNode;`, add `std::shared_ptr<const PhysicalPlanNode> compiled_plan;` to `BoundSubqueryExpr` and constructor overload/parameter)
- Modify: `src/binder/bound_expr_utils.cpp` (preserve shared `compiled_plan` in `BoundSubqueryExpr` ctor and `Clone()`)
- Modify: `src/planner/planner.hpp` (add optional `uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max()` to `Planner::CreatePhysicalPlan`)
- Modify: `src/planner/physical_planner.cpp` (thread `snapshot_read_ts` through `LowerLogicalNode` / `ResolvePhysicalExpr`; eagerly compile `sub.subquery` into `sub.compiled_plan` after `ResolveSubqueryOuterSlots`)
- Modify: `src/server/session.cpp` (`session_detail::BuildPhysicalPlan` forwards `snapshot_read_ts` to `Planner::CreatePhysicalPlan`)
- Modify: `src/execution/exec_context.hpp` (remove `SubqueryExecCache::compiled_plans` and stale comments; keep `uncorrelated_results`)
- Modify: `src/execution/expr/subquery_executor.cpp` (remove `#include "planner/planner.hpp"` and `GetOrCompileSubqueryPlan`; execute `sub.compiled_plan` directly and fail fast with `INTERNAL_ERROR` if null)
- Modify: `CMakeLists.txt` (add `tests/unit/p1_4_planner_subquery_plan_test.cpp`)
- Create: `tests/unit/p1_4_planner_subquery_plan_test.cpp`

**Interfaces:**
- Produces: Precompiled immutable `BoundSubqueryExpr::compiled_plan` on every lowered `PhysicalPlanNode` tree; zero `planner/planner.hpp` includes in `src/execution/`.

- [ ] **Step 1: Register `tests/unit/p1_4_planner_subquery_plan_test.cpp` in `CMakeLists.txt` and write failing Task 1 tests**

Add `P14PlannerSubqueryPlanTest` tests *(Review Focus #1, #2, #3)*:
- `CreatePhysicalPlanPrecompilesAllSubqueryKindsAndClonesSharePlan`: verify `EXISTS`, `IN`, `NOT IN`, `SCALAR`, `ARRAY`, `LIMIT (SELECT ...)`, `WHERE id = (SELECT ...)`, and `(SELECT a) IN (SELECT b)` (`test_expr` subquery) all have non-null `compiled_plan` immediately after `Planner::CreatePhysicalPlan`, and `Clone()` preserves exact `compiled_plan.get()` pointer identity.
- `MultiLevelAndGrandparentCorrelatedSubqueriesPreplanAndExecute`: verify 2-level correlated subquery and grandparent-skipping correlated subquery pre-plan inner PK `IndexScan` with resolved `outer_col_idx` and execute with exact results.
- `SubqueryExecutorRejectsUncompiledBoundSubqueryExpr`: directly invoke `ExpressionExecutor::Evaluate` on a `BoundSubqueryExpr` with `compiled_plan == nullptr` and assert `SqlState::INTERNAL_ERROR`.

- [ ] **Step 2: Build `rocksql_unit_tests` to confirm RED**

Run: `cmake --build build --target rocksql_unit_tests -j`
Expected: FAIL to compile (`BoundSubqueryExpr::compiled_plan` does not exist yet).

- [ ] **Step 3: Implement Task 1 changes across `binder`, `planner`, `server`, and `execution`**

- Add `std::shared_ptr<const PhysicalPlanNode> compiled_plan` to `BoundSubqueryExpr` (`bound_expr.hpp`, `bound_expr_utils.cpp`).
- Add optional `snapshot_read_ts` to `Planner::CreatePhysicalPlan`, eagerly pre-plan `sub.subquery` inside `ResolvePhysicalExpr` after `ResolveSubqueryOuterSlots` (`physical_planner.cpp`), and forward `snapshot_read_ts` in `session.cpp`.
- Remove `#include "planner/planner.hpp"`, `GetOrCompileSubqueryPlan`, and `SubqueryExecCache::compiled_plans` from `subquery_executor.cpp` and `exec_context.hpp`.

- [ ] **Step 4: Build all targets, verify zero `planner/planner.hpp` in `src/execution/`, and run non-E2E CTest**

Run: `cmake --build build -j`, `rg "planner/planner\.hpp|Planner::" src/execution/` (expect no matches), and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 warnings, 0 matches in `src/execution/`, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/ tests/unit/p1_4_planner_subquery_plan_test.cpp
git commit -m "feat(planner): pre-plan expression subqueries in CreatePhysicalPlan and decouple execution"
```

---

### Task 2: Nested `EXPLAIN` (`InitPlan` / `SubPlan`) & `EXPLAIN ANALYZE` Shared Telemetry (`loops`)

**Files:**
- Modify: `src/planner/physical_plan.hpp` (add `uint64_t loops = 0;` to `OperatorTelemetry`; add exhaustive `ForEachPhysicalNodeExpr` helper covering all 18 `PhysicalPlanKind` variants)
- Modify: `src/execution/exec_context.hpp` (forward-declare `namespace detail { struct PipelineTelemetryTable; }` and add non-owning `detail::PipelineTelemetryTable* telemetry = nullptr;` to `ExecContext`)
- Modify: `src/execution/pipeline.hpp` (add `IncrementLoops` to `PipelineTelemetryTable`; reorder `PipelineExecutor` members so `telemetry_` is declared BEFORE `exec_ctx_` and `pipelines_` and add `active_telemetry_` pointer)
- Modify: `src/execution/pipeline.cpp` (extend `RegisterPlanTelemetry` to walk into nested `compiled_plan` subtrees with `loops = 0`; propagate `effective_ctx->telemetry` and support borrowing `caller_ctx->telemetry` with `IncrementPlanLoops` in `PipelineBuilder::BuildExecutor`)
- Modify: `src/execution/expr/subquery_executor.cpp` (propagate `ctx->telemetry` into `uncorr_ctx` and `row_ctx` and pass `collect_telemetry = (ctx->telemetry != nullptr)` to `RunSubqueryPlan`)
- Modify: `src/planner/explain.cpp` (collect visible `BoundSubqueryExpr`s per node via `ForEachPhysicalNodeExpr(..., /*include_epq_predicates=*/false)`, assign `InitPlan N` / `SubPlan N` labels, format inline references as `EXISTS(SubPlan N)` / `x IN(InitPlan N)` / `SCALAR(SubPlan N)` / `ARRAY(InitPlan N)`, emit indented subplan trees, and render `(actual rows=X time=Y.YYms loops=N)` / `(never executed)` on nested subplan nodes while keeping top-level format intact)
- Modify: `tests/unit/p1_4_planner_subquery_plan_test.cpp` (add comprehensive `EXPLAIN` and `EXPLAIN ANALYZE` tests)

**Interfaces:**
- Consumes: `BoundSubqueryExpr::compiled_plan` from Task 1.
- Produces: Full nested `EXPLAIN` and `EXPLAIN ANALYZE` visibility for `InitPlan` and `SubPlan` trees.

- [ ] **Step 1: Add failing `EXPLAIN` & `EXPLAIN ANALYZE` tests to `tests/unit/p1_4_planner_subquery_plan_test.cpp`**

Add tests *(Review Focus #3, #4, #5)*:
- `ExplainDisplaysInitPlanSubPlanInnerIndexScanAndDeduplicatesEpq`:
  - Verify correlated scalar subquery `EXPLAIN` directly contains `SCALAR(SubPlan 1)`, `SubPlan 1`, and `IndexScan on u using PRIMARY (cols=[v], cond=[id = outer#ref_id])`.
  - Verify uncorrelated `IN` / `LIMIT (SELECT ...)` / `WHERE id = (SELECT ...)` show `InitPlan` with inner physical nodes.
  - Verify `EXPLAIN UPDATE t SET v = v + 1 WHERE EXISTS (...)` and `EXPLAIN SELECT * FROM t WHERE EXISTS (...) FOR UPDATE` show exactly ONE `SubPlan 1` (no duplicate EPQ block).
  - Verify 2-level nested correlated subquery shows `SubPlan 1` containing `SubPlan 2` with both inner plans expanded.
- `ExplainAnalyzeAccumulatesSubplanLoopsAndReportsNeverExecuted`:
  - Verify uncorrelated `InitPlan 1` reports `loops=1` (even over multi-row outer table, proving cache prevents re-execution).
  - Verify correlated `SubPlan 1` over 4 outer rows reports `loops=4` and summed `actual rows=2`.
  - Verify correlated `SubPlan` on an empty outer table and short-circuited `WHERE FALSE AND EXISTS (...)` report `(never executed)`.
  - Verify 2-level correlated subquery reports outer `SubPlan 1` `loops=N` and inner `SubPlan 2` `loops=M` independently.

- [ ] **Step 2: Build and run targeted tests to confirm RED**

Run: `cmake --build build --target rocksql_unit_tests -j && ./build/rocksql_unit_tests '--gtest_filter=P14PlannerSubqueryPlanTest.*'`
Expected: FAIL (`EXPLAIN` does not emit `SubPlan 1` / `InitPlan 1` or `loops=` / `(never executed)` yet).

- [ ] **Step 3: Implement `ForEachPhysicalNodeExpr`, shared `PipelineTelemetryTable`, and nested `EXPLAIN [ANALYZE]`**

- Update `physical_plan.hpp`, `exec_context.hpp`, `pipeline.hpp`, `pipeline.cpp`, `subquery_executor.cpp`, and `explain.cpp`.

- [ ] **Step 4: Build all targets and run unit + integration + SLT suites**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 compiler warnings, 100% tests PASS (including existing `m4_subquery_exec_test`, `m4_decorrelate_test`, `p1_2_expr_bounds_limit_test`).

- [ ] **Step 5: Commit**

```bash
git add src/ tests/unit/p1_4_planner_subquery_plan_test.cpp
git commit -m "feat(explain): render nested InitPlan/SubPlan trees and loops telemetry in EXPLAIN ANALYZE"
```

---

### Task 3: Wire E2E Verification, Roadmap Checkoff & Full Suite Gate

**Files:**
- Modify: `tests/e2e/test_m4_ecosystem.py` (add `test_p1_4_planner_subquery_preplanning_and_nested_explain`)
- Modify: `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` (check off Phase 1 Item 4 `[x] **R6-b**`)

**Interfaces:**
- Consumes: Pre-planned subqueries and nested `EXPLAIN [ANALYZE]` from Tasks 1 & 2.
- Produces: End-to-end PG wire coverage and completed Phase 1 roadmap sign-off.

- [ ] **Step 1: Add wire E2E test `test_p1_4_planner_subquery_preplanning_and_nested_explain` to `tests/e2e/test_m4_ecosystem.py`**

Verify over live TCP (`psycopg3`):
- `EXPLAIN` on correlated scalar subquery shows `SCALAR(SubPlan 1)`, `SubPlan 1`, and inner `IndexScan on ... using PRIMARY (cols=[...], cond=[id = outer#...])`.
- `EXPLAIN ANALYZE` on correlated scalar subquery shows `loops=4` and actual row counts.
- `EXPLAIN ANALYZE` on uncorrelated `NOT IN` / `InitPlan` shows `InitPlan 1` with `loops=1`.
- `EXPLAIN ANALYZE` on empty outer table shows `(never executed)` inside `SubPlan 1`.
- Parameterized correlated subquery (`%t`) executes cleanly over extended query protocol.

- [ ] **Step 2: Check off Phase 1 Item 4 (`R6-b`) in `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md`**

Change `- [ ] **R6-b**` → `- [x] **R6-b**` on line 95.

- [ ] **Step 3: Run full verification suite (build + all non-E2E CTest + all wire E2E pytest)**

Run:
1. `cmake --build build -j` (verify 0 warnings)
2. `ctest --test-dir build -LE e2e --output-on-failure -j4`
3. `ctest --test-dir build -L e2e --output-on-failure`
Expected: 100% PASS across every test suite.

- [ ] **Step 4: Commit**

```bash
git add tests/e2e/test_m4_ecosystem.py docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md
git commit -m "test(e2e): add wire tests for pre-planned subqueries and nested EXPLAIN, check off P1.4"
```
