# P1.2 (`R2-a` / `R6-a`) Expressionized `IndexScanSpec` & `LIMIT / OFFSET` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `IndexScanSpec` bounds and `LIMIT / OFFSET` clauses from compile-time constants (`Value` / `std::optional<int64_t>`) to `std::unique_ptr<BoundExpr>`, enabling indexed execution for parameterized predicates (`WHERE pk = $1`, `WHERE k >= $1 AND k <= $2`, correlated subquery inner lookups) and dynamic `LIMIT $1 OFFSET $2` while preserving 100% existing SQL and `EXPLAIN` compatibility.

**Architecture:** We execute in 4 compilable, TDD-verified tasks: (1) expressionize `LIMIT / OFFSET` end-to-end across `Binder`, `LogicalPlan`, `Optimizer`, `CostModel`, `PhysicalPlan`, `PipelineBuilder`, and `Explain`; (2) expressionize `IndexKeyBound` / `IndexScanSpec` (move-only + explicit `Clone()`) and add `ExecContext*` runtime bound evaluation to `PhysicalIndexScan`; (3) generalize `IndexSelection` and `CostModel` to accept scan-invariant `BoundExpr` index bounds (params, arithmetic/casts, `BoundOuterColRefExpr`, uncorrelated scalar subqueries, excluding local refs and `VOLATILE` functions) with sound residual-filter fallback for multi-bound dynamic predicates; (4) add extended-query & wire E2E tests, check off Phase 1 Item 2 in the roadmap, and run full CTest + E2E verification.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake + Ninja (`build/`), GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), `sqllogictest_suite`, `pytest` (`e2e_pytest`).

**Spec:** [2026-11-29-p1-2-expr-index-bounds-and-limit-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-p1-2-expr-index-bounds-and-limit-design.md)

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic` (zero compiler warnings).
- Maintain clean code style with logical blank lines and detailed explanatory comments across all modified/added files.
- Keep `EXPLAIN` output 100% backwards-compatible for constant index bounds (`cond=[id = 42]`) and constant `LIMIT / OFFSET` (`limit=10, offset=2`).
- Preserve existing bind-time error codes for invalid `LIMIT / OFFSET` (`0A000` for column refs, `42883` for non-integer types, `22003` for negative constant literals).
- Dynamic `LIMIT $1` / `OFFSET $2` MUST evaluate before pulling source rows so negative values fail with `22003` even on 0-row tables, `NULL` maps to unlimited / 0 offset, and `0` short-circuits immediately.
- 100% pass across all unit, integration, sqllogictest, and E2E suites.

## Review Focus

1. **Empty-table negative dynamic `LIMIT $1` / `OFFSET $2`**: `SELECT * FROM empty_t LIMIT $1` with `$1 = -1` (and `OFFSET $1` with `-1`) must raise `SqlState::NUMERIC_OUT_OF_RANGE` (`22003`) before pulling rows, never silently returning 0 rows (pinned in Task 1 & Task 4).
2. **`NULL` runtime index bound short-circuit**: `WHERE pk = $1`, `WHERE k >= $1`, and correlated `WHERE u.id = outer.id` with a `NULL` runtime value must immediately yield 0 rows without encoding NULL into non-NULL key prefixes or crashing `KeyCodec` (pinned in Task 2 & Task 3).
3. **Volatile function exclusion & multi-bound dynamic residual preservation**: `WHERE pk = random()` must NOT use an index scan; `WHERE k >= $1 AND k >= $2` and `WHERE pk = $1 AND pk = $2` must keep extra dynamic conjuncts in a residual `LogicalFilter` above `LogicalIndexScan` so results are exact for all parameter combinations (pinned in Task 3).
4. **Correlated subquery inner index lookup (`BoundOuterColRefExpr`)**: `SELECT t.id, (SELECT u.v FROM u WHERE u.id = t.id) FROM t` must select `IndexScan` on `u` using `outer#id`, re-evaluate `outer_rows` accurately on each outer row (including `NULL`), and match sequential-scan results (pinned in Task 3 & Task 4).
5. **Composite `DESC` & unique-index dual-partition (`0x00`/`0x01`) scans with dynamic range bounds**: Parameterized range bounds on `DESC` secondary indexes and partial-prefix unique indexes must translate SQL bounds to exact RocksDB byte ranges at runtime (pinned in Task 3 & Task 4).

---

### Task 1: `LIMIT / OFFSET` Expressionization (`R6-a`)

**Files:**
- Modify: `src/binder/bound_stmt.hpp` (`BoundSelect::limit`, `offset` → `std::unique_ptr<BoundExpr>`)
- Modify: `src/binder/bound_expr_visitor.hpp` (visit `sel.limit` / `sel.offset` in `VisitBoundSelectExprs` / `Mut`)
- Modify: `src/binder/bound_expr_utils.cpp` (clone & alpha-equate `limit` / `offset` in `CloneBoundSelect` / `BoundSelectEqualsImpl`)
- Modify: `src/binder/bind_select.cpp` (`BindLimitOrOffset` returning `Result<std::unique_ptr<BoundExpr>>`, inferring `$n` as `INT8`)
- Modify: `src/planner/logical_plan.hpp` (`LogicalLimit::limit`, `offset` → `std::unique_ptr<BoundExpr>`)
- Modify: `src/planner/logical_planner.cpp` (clone `sel.limit` / `sel.offset` into `LogicalLimit`; check `!= nullptr` for `single_row_streaming`)
- Modify: `src/optimizer/constant_folding.cpp` (fold `LogicalLimit::limit` / `offset`)
- Modify: `src/optimizer/subquery_decorrelate.cpp` (check `inner.limit != nullptr || inner.offset != nullptr`)
- Modify: `src/optimizer/cost_model.cpp` (extract const `int64_t` from `LogicalLimit` / `PhysicalLimitNode` exprs with dynamic fallback)
- Modify: `src/planner/physical_plan.hpp` (`PhysicalLimitNode::limit`, `offset` → `std::unique_ptr<BoundExpr>`)
- Modify: `src/planner/physical_planner.cpp` (clone & resolve `LogicalLimit::limit` / `offset` against empty `SlotMap{}`)
- Modify: `src/planner/explain.cpp` (format `BoundSelect` & `PhysicalLimitNode` `limit` / `offset` via `FormatBoundExpr`)
- Modify: `src/execution/pipeline.cpp` (evaluate `PhysicalLimitNode::limit` / `offset` via `ExpressionExecutor` + `exec_ctx` before constructing `PhysicalLimit`)
- Modify: `tests/unit/m3_parser_binder_test.cpp`, `tests/unit/m3_optimizer_test.cpp` (update constant limit/offset assertions to inspect `BoundConstantExpr`)
- Create: `tests/unit/p1_2_expr_bounds_limit_test.cpp` (register in `CMakeLists.txt`)

**Interfaces:**
- Produces: `BoundSelect::limit/offset`, `LogicalLimit::limit/offset`, `PhysicalLimitNode::limit/offset` as `std::unique_ptr<BoundExpr>`, and `PipelineBuilder` startup evaluation of dynamic `LIMIT/OFFSET`.

- [ ] **Step 1: Register `tests/unit/p1_2_expr_bounds_limit_test.cpp` in `CMakeLists.txt` and add failing `LIMIT / OFFSET` expression tests**

Add `P12ExprBoundsLimitTest` tests:
- `ParameterizedLimitOffsetBindAndExecute`: bind `SELECT id FROM t ORDER BY id LIMIT $1 OFFSET $2` via `Binder::BindWithParams`, verify `$1` and `$2` infer `TypeId::INT8`; execute via `Session::Parse/Bind/ExecutePortal` with `(2, 1)`, `(0, 0)`, `(NULL, 1)`, `(2, NULL)` and verify exact rows.
- `DynamicLimitNegativeOnEmptyTableFails` *(Review Focus #1)*: execute `SELECT id FROM empty_t LIMIT $1` with `$1 = -1` and `OFFSET $1` with `$1 = -1`, verify `SqlState::NUMERIC_OUT_OF_RANGE`.
- `ScalarExprAndSubqueryInLimitOffset`: execute `SELECT id FROM t ORDER BY id LIMIT COALESCE($1, 2)` and `SELECT id FROM t ORDER BY id LIMIT (SELECT MAX(n) FROM cfg)` and verify exact rows, plus `EXPLAIN` output for `LIMIT $1 OFFSET $2`.

- [ ] **Step 2: Build and run targeted tests to verify RED**

Run: `cmake --build build --target rocksql_unit_tests -j && ./build/rocksql_unit_tests --gtest_filter="P12ExprBoundsLimitTest.*"`
Expected: FAIL (`Binder` rejects `$1` in `LIMIT` with `FEATURE_NOT_SUPPORTED`).

- [ ] **Step 3: Implement `LIMIT / OFFSET` expressionization across `Binder`, `Planner`, `Optimizer`, `CostModel`, `Explain`, and `PipelineBuilder`**

- Update IR fields (`BoundSelect`, `LogicalLimit`, `PhysicalLimitNode`) and visitor/clone/equals utilities.
- Update `BindLimitOrOffset`: bind with `expected_type = LogicalType{TypeId::INT8}`, reject local/outer column refs (`0A000`) and non-integer types (`42883`), keep compile-time constant folding/validation (`NULL` → `nullptr`, `< 0` → `22003`, `>= 0` → `BoundConstantExpr(INT8)`), and coerce non-constant integer expressions to `INT8`.
- Update `FoldConstantsAndSimplifyPlan`, `SubqueryDecorrelate`, `CostModel`, `PhysicalPlanner`, `ExplainFormatter`, and `PipelineBuilder` startup `EvaluateLimitOrOffsetExpr`.
- Update existing constant-limit assertions in `m3_parser_binder_test.cpp` and `m3_optimizer_test.cpp`.

- [ ] **Step 4: Build all targets and run unit + integration + SLT suites**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 compiler warnings, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/ tests/
git commit -m "feat(sql): expressionize LIMIT and OFFSET across Binder, Planner, Optimizer, and Pipeline"
```

---

### Task 2: `IndexScanSpec` / `IndexKeyBound` Expressionization & `PhysicalIndexScan` Runtime Evaluation

**Files:**
- Modify: `src/planner/logical_plan.hpp` (`IndexKeyBound::expr`, `IndexScanSpec::eq_prefix_exprs`, explicit `Clone()`, move-only)
- Modify: `src/planner/physical_plan.hpp` (`PhysicalIndexScanNode` move-constructs `IndexScanSpec`)
- Modify: `src/optimizer/constant_folding.cpp` (fold `LogicalIndexScan::spec` expressions)
- Modify: `src/optimizer/index_selection.cpp` (populate `IndexKeyBound::expr` and `eq_prefix_exprs` with `BoundConstantExpr` clones during Task 2)
- Modify: `src/optimizer/cost_model.cpp` (`EstimateIndexSpecSelectivity` reads `BoundConstantExpr` from `IndexScanSpec`)
- Modify: `src/planner/physical_planner.cpp` (clone `scan.spec` and run `ResolvePhysicalExpr` on every bound expr with empty `SlotMap{}`)
- Modify: `src/planner/explain.cpp` (`FormatIndexConditions` formats `BoundExpr`s via `FormatBoundExpr`)
- Modify: `src/execution/scan_operators.hpp`, `src/execution/operators/index_scan.cpp`, `src/execution/pipeline.cpp` (`PhysicalIndexScan` accepts `const ExecContext* exec_ctx = nullptr`, evaluates `spec_` once in `EnsureBoundsEvaluated()`, short-circuits on `NULL` bound, propagates eval errors)
- Modify: `tests/unit/m2_planner_explain_test.cpp`, `tests/unit/binder_planner_test.cpp` (update `eq_prefix_values` assertions to inspect `eq_prefix_exprs`)
- Modify: `tests/unit/p1_2_expr_bounds_limit_test.cpp` (add `PhysicalIndexScan` runtime expression bound tests)

**Interfaces:**
- Consumes: `ExpressionExecutor::Evaluate`, `ExecContext`.
- Produces: Move-only `IndexKeyBound` / `IndexScanSpec` holding `std::unique_ptr<BoundExpr>` + `Clone()`, and `PhysicalIndexScan` runtime bound evaluation with `NULL` short-circuit.

- [ ] **Step 1: Add failing `PhysicalIndexScan` runtime expression bound tests to `tests/unit/p1_2_expr_bounds_limit_test.cpp`**

Add tests:
- `PhysicalIndexScanEvaluatesParamAndNullShortCircuit` *(Review Focus #2)*: construct `PhysicalIndexScan` directly with a `BoundParamExpr(1)` PK equality bound, execute with `$1 = 2` (returns matching row), `$1 = 999` (returns 0 rows), and `$1 = NULL` (short-circuits to 0 rows cleanly without `KeyCodec` error).
- `PhysicalIndexScanPropagatesBoundEvalError`: construct `PhysicalIndexScan` with a failing runtime bound (`1 / $1` with `$1 = 0`), verify `GetData` returns `SqlState::DIVISION_BY_ZERO`.

- [ ] **Step 2: Build to confirm RED before `IndexScanSpec` IR cutover**

Run: `cmake --build build --target rocksql_unit_tests -j`
Expected: FAIL to compile (`eq_prefix_exprs` / `exec_ctx` ctor not yet implemented).

- [ ] **Step 3: Refactor `IndexKeyBound` / `IndexScanSpec`, `PhysicalIndexScan`, `PipelineBuilder`, `CostModel`, `Explain`, and `PhysicalPlanner`**

- Convert `IndexKeyBound` & `IndexScanSpec` to `std::unique_ptr<BoundExpr>` with `Clone()`.
- Implement `EnsureBoundsEvaluated()` in `PhysicalIndexScan`, wiring `exec_ctx` from `PipelineBuilder`.
- Update `LogicalIndexScan` / `PhysicalIndexScanNode` / `ExplainFormatter` / `CostModel` / `ConstantFolding` / `IndexSelection` and existing `eq_prefix_values` unit tests.

- [ ] **Step 4: Build all targets and run unit + integration + SLT suites**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 compiler warnings, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ tests/
git commit -m "feat(planner,execution): expressionize IndexScanSpec bounds and evaluate at PhysicalIndexScan init"
```

---

### Task 3: Scan-Invariant `IndexSelection` & Parameterized `CostModel` Selectivity (`R2-a`)

**Files:**
- Modify: `src/optimizer/index_selection.cpp` (generalize `TryExtractColComparison`, `EvaluateIndexCandidate`, `TightenLowerBound`, `TightenUpperBound` for scan-invariant `BoundExpr` bounds)
- Modify: `src/optimizer/cost_model.cpp` (stats-aware selectivity for dynamic equality `col = <non-col expr>` and dynamic range bounds in `EstimateLogicalSingleComparisonSelectivity`, `EstimateSingleComparisonSelectivity`, `EstimateIndexSpecSelectivity`)
- Modify: `tests/unit/p1_2_expr_bounds_limit_test.cpp` (add full optimizer + execution tests for Review Focus #2, #3, #4, #5)

**Interfaces:**
- Consumes: Expressionized `IndexScanSpec` & `PhysicalIndexScan` from Task 2.
- Produces: Automatic index selection for `WHERE pk = $1`, `WHERE k >= $1 AND k <= $2`, `WHERE pk = $1 + 1`, `WHERE pk = (SELECT ...)`, and correlated subquery inner lookups `WHERE u.id = outer.id`.

- [ ] **Step 1: Add failing optimizer & execution tests to `tests/unit/p1_2_expr_bounds_limit_test.cpp`**

Add tests:
- `ParameterizedPkAndSecondaryIndexSelection`: verify `WHERE pk = $1`, `WHERE pk = $1 + 1`, `WHERE val = $1` (covering & non-covering), `WHERE k >= $1 AND k <= $2` (ASC & DESC composite & partial-prefix unique index) all select `PhysicalIndexScanNode` (even with `TableStats` populated!) and format `EXPLAIN` cleanly (`cond=[id = $1]`).
- `VolatileFunctionRejectedAndDynamicMultiBoundPreservesResidual` *(Review Focus #3)*: verify `WHERE pk = random()::int` stays `SeqScan`, and `WHERE k >= $1 AND k >= $2` / `WHERE pk = $1 AND pk = $2` keep unconsumed dynamic conjuncts in residual `PhysicalFilterNode` and return exact rows for all parameter orders.
- `CorrelatedSubqueryUsesInnerIndexLookup` *(Review Focus #4)*: verify `SELECT t.id, (SELECT u.v FROM u WHERE u.id = t.id) FROM t ORDER BY t.id` selects `PhysicalIndexScanNode` on `u` using `outer#id` and returns exact rows including `NULL` outer keys.
- `CompositeDescAndUniquePartialPrefixDynamicRange` *(Review Focus #5)*: execute parameterized range queries on a `DESC` secondary index and a composite `UNIQUE` index with NULL trailing columns across multiple parameter bindings.

- [ ] **Step 2: Build and run targeted tests to confirm RED**

Run: `cmake --build build --target rocksql_unit_tests -j && ./build/rocksql_unit_tests --gtest_filter="P12ExprBoundsLimitTest.ParameterizedPkAndSecondaryIndexSelection"`
Expected: FAIL (`IndexSelection` currently only extracts `BoundConstantExpr`).

- [ ] **Step 3: Generalize `IndexSelection` and `CostModel` for scan-invariant `BoundExpr` bounds**

- Implement `IsScanInvariantIndexBound(const BoundExpr&)` checking: no `COLUMN_REF`, no `AGGREGATE`, no `VOLATILE` `SCALAR_FUNC`, no correlated `SUBQUERY`.
- Update `TryExtractColComparison` to accept any scan-invariant non-null-constant RHS matching `col_ref->return_type`.
- Update `EvaluateIndexCandidate`:
  - Equality prefix: consume first equality + identical constant/alpha-equivalent duplicates; leave extra conflicting/distinct dynamic equalities in residual `LogicalFilter`.
  - Range bounds: tighten constant-vs-constant at plan time; leave extra dynamic same-side conjuncts in residual `LogicalFilter`.
- Update `CostModel` selectivity helpers so `col = <dynamic expr>` uses `non_null / ndv` and dynamic range bounds use `non_null * kDefaultRangeSelectivity`.

- [ ] **Step 4: Build all targets and run unit + integration + SLT suites**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 compiler warnings, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/optimizer/index_selection.cpp src/optimizer/cost_model.cpp tests/unit/p1_2_expr_bounds_limit_test.cpp
git commit -m "feat(optimizer): support scan-invariant BoundExpr index bounds and parameterized CBO selectivity"
```

---

### Task 4: Wire E2E Verification, Roadmap Update & Full Suite Gate

**Files:**
- Modify: `tests/e2e/test_m4_ecosystem.py` (add live PG wire `psycopg` extended-query tests for parameterized `IndexScan` + `EXPLAIN` + `LIMIT $1 OFFSET $2` + negative dynamic `LIMIT` error + correlated subquery index scan)
- Modify: `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` (check off Phase 1 Item 2 `[x] **R2-a / R6-a**`)

**Interfaces:**
- Consumes: Complete P1.2 `IndexScanSpec` & `LIMIT / OFFSET` expressionization from Tasks 1–3.
- Produces: Live PostgreSQL wire protocol E2E coverage and updated Phase 1 roadmap.

- [ ] **Step 1: Add live PG wire E2E tests in `tests/e2e/test_m4_ecosystem.py`**

Cover over real TCP `psycopg` prepared/parameterized execution:
- `EXPLAIN SELECT val FROM ... WHERE id = %s` confirms `IndexScan` with `$1`
- Repeated execution of `WHERE id = %s` with hit, miss, and `None` (`NULL`)
- Parameterized range + `LIMIT %s OFFSET %s` (normal slice, `LIMIT 0`, `LIMIT None`, `OFFSET None`, negative `LIMIT -1` on empty table raising `DataError` / `22003`)
- Correlated scalar subquery hitting inner PK index scan over wire

- [ ] **Step 2: Run full verification suite (Build + Unit + Integration + SLT + E2E)**

Run:
1. `cmake --build build -j`
2. `ctest --test-dir build -LE e2e --output-on-failure -j4`
3. `ctest --test-dir build -L e2e --output-on-failure`

Expected: 0 compiler warnings, 100% PASS across all tiers.

- [ ] **Step 3: Check off Phase 1 Item 2 in roadmap and commit**

Update `[ ] **R2-a / R6-a**` → `[x] **R2-a / R6-a**` in `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md`, then commit:

```bash
git add tests/e2e/test_m4_ecosystem.py docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md
git commit -m "test(e2e): add wire tests for parameterized index scans and LIMIT/OFFSET, check off P1.2"
```
