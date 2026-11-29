# Phase 2.1a: `INSERT ... SELECT` & `INSERT / UPDATE / DELETE ... RETURNING` (`R4`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `INSERT ... SELECT` (including `WITH` CTE, `UNION`, `ORDER BY`/`LIMIT`, and Halloween-safe self-insert) and `INSERT / UPDATE / DELETE ... RETURNING` via `R4` columnar DML output streaming (`DmlReturningState` + `DmlReturningSource -> PhysicalProjection`), with full `EXPLAIN [ANALYZE]`, MDL, and PG v3 Simple + Extended Query (`Describe` / `Portal`) support.

**Architecture:** We execute in 4 compilable, TDD-verified tasks: (1) implement `INSERT ... SELECT` (incl. `WITH` CTEs, column alignment/coercion, `$n` inference, Optimizer `IndexScan` & column pruning on `INSERT` child, MDL extraction for read source tables, and Halloween-safe self-insert); (2) add `RETURNING` parsing, binding (`BindReturningClause` with `*`/`alias.*`, aggregate `42803` rejection, expression/subquery support), logical/physical plan lowering (`LogicalProjection` above `LogicalInsert`/`Update`/`Delete`), Optimizer barrier preservation, and `EXPLAIN` formatting; (3) implement `R4` columnar `DmlReturningState` / `DmlReturningSource`, wire `PhysicalInsert` / `PhysicalUpdate` (fast path + slow-path PK/UNIQUE shifting) / `PhysicalDelete` + `PipelineBuilder` + `Session` / `SessionExtended` (`Describe`, `ExecutePortal`, authentic `INSERT 0 N` / `UPDATE N` / `DELETE N` tags) with comprehensive integration tests (including concurrent EPQ); (4) add live PG wire E2E tests in `tests/e2e/test_m4_ecosystem.py` and pass full CTest + E2E verification.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake + Ninja (`build/`), GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), `sqllogictest_suite`, `pytest` (`e2e_pytest`).

**Spec:** [2026-11-29-p2-1a-insert-select-and-dml-returning-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-p2-1a-insert-select-and-dml-returning-design.md)

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic` (zero compiler warnings).
- Maintain clean code style with logical blank lines and detailed explanatory comments across all modified/added files.
- Keep `INSERT` / `UPDATE` / `DELETE` without `RETURNING` 100% zero-overhead and backward-compatible (`schema = {}`, unchanged `EXPLAIN` output and command tags).
- Preserve MVCC Halloween safety, `READ COMMITTED` EPQ semantics, and spillable `PhysicalUpdate` slow-path uniqueness & memory bounds under `RETURNING`.
- 100% pass across all unit, integration, sqllogictest, and E2E suites.

## Review Focus

1. **`INSERT ... SELECT` column alignment, type coercion, `$n` inference & Optimizer integration**: Reordered columns, omitted nullable columns (filled with typed NULLs), implicit assignment casts, `42804` type mismatch, `42601` arity mismatch, `WITH` CTEs, `UNION`/`ORDER BY`/`LIMIT`, `$n` parameter inference, `IndexSelection` and `ColumnPruning` recursing into `LogicalInsert`'s child, and `MDL` locking all read source tables (pinned in Task 1).
2. **`RETURNING` binder scoping, hidden `_rowid` exclusion & aggregate rejection**: `RETURNING *` and `alias.*` must expand only user columns (never exposing hidden `_rowid`), reject aggregate functions with `42803`, support arbitrary scalar expressions + correlated/uncorrelated subqueries, and bind `INSERT` target aliases (`INSERT INTO t AS x ... RETURNING x.id`) (pinned in Task 2).
3. **Columnar `DmlReturningState` & `PhysicalUpdate` slow-path PK-shifting `RETURNING`**: `DmlReturningState` must store columnar `DataChunk`s (no row-oriented `Value` vector degradation), `PhysicalUpdate` slow path must populate `returning_state_` strictly in Step C2 AFTER uniqueness checks pass (decoding `new_encoded_row` before `std::move` into `BufferPut`), and `PhysicalDelete`/`PhysicalUpdate` under `READ COMMITTED` EPQ must emit refreshed rows and omit skipped rows (pinned in Task 3).
4. **Pipeline telemetry, `EXPLAIN [ANALYZE]`, and DML command tags**: `EXPLAIN` must preserve exact format when `has_returning == false` and render `Projection (...) -> Insert/Update/Delete (... returning=true)` when `has_returning == true`; `EXPLAIN ANALYZE` must report exact `actual rows` on both DML and `RETURNING` projection; `Session` and `ExecutePortal` must emit authentic `INSERT 0 N` / `UPDATE N` / `DELETE N` command tags together with `RowDescription` + `DataRow`s and `PortalSuspended` cursor slicing (pinned in Task 3).
5. **MDL extraction & read-only transaction guard for `INSERT ... SELECT` and `RETURNING` subqueries**: `MdlExtractor` must walk `InsertStmt::{ctes, query, returning}`, `UpdateStmt::returning`, and `DeleteStmt::returning` so all read relations acquire `SHARE` MDL in canonical deadlock-free order (pinned in Tasks 1 & 2).

---

### Task 1: `INSERT ... SELECT` (Parser, MDL, Binder, Planner, Optimizer)

**Files:**
- Modify: `src/parser/ast.hpp` (add `alias`, `ctes`, `query` to `ast::InsertStmt`; add `returning` field ready for Task 2)
- Modify: `src/parser/parse_stmt.cpp` (`ParseInsertStmt`: support `INSERT ... SELECT`, `WITH ... INSERT`, `VALUES ... ORDER BY/LIMIT`, `UNION`, and target table alias `INSERT INTO t AS x`)
- Modify: `src/server/mdl_extractor.cpp` (`StmtKind::INSERT`: walk `s.ctes` and `s.query` to acquire `SHARE` MDL on all read source tables)
- Modify: `src/binder/bound_stmt.hpp` (add `table_index` and `std::unique_ptr<BoundSelect> source_query` to `BoundInsert`)
- Modify: `src/binder/binder.cpp` (`BindInsert`: bind `stmt.query` with optional `stmt.ctes`, validate arity `42601` & assignment coercibility `42804`, infer `$n` parameter types for bare `BoundParamExpr` select items)
- Modify: `src/planner/logical_planner.cpp` (`BuildInsertPlan`: build `source_query` logical plan wrapped in column-alignment + cast `LogicalProjection` matching `PhysicalInsert`'s user-column layout)
- Modify: `src/optimizer/index_selection.cpp` (`LogicalPlanKind::INSERT`: recurse into `children[0]` with `preserve_all = false` so `INSERT ... SELECT ... WHERE pk = ...` selects `IndexScan`)
- Modify: `src/optimizer/column_pruning.cpp` (`LogicalPlanKind::INSERT`: recurse into `children[0]` with `child->bindings` and `preserve_all = false` to prune unused source columns)
- Modify: `CMakeLists.txt` (register `tests/integration/p2_1a_insert_select_returning_test.cpp` in `rocksql_integration_tests`)
- Create: `tests/integration/p2_1a_insert_select_returning_test.cpp`

**Interfaces:**
- Produces: Full `INSERT ... SELECT` (including `WITH`, `UNION`, `ORDER BY`/`LIMIT`, `$n`, self-insert, `IndexScan`, column pruning, MDL).

- [ ] **Step 1: Register `tests/integration/p2_1a_insert_select_returning_test.cpp` in `CMakeLists.txt` and write failing `INSERT ... SELECT` tests**

Add `P21aInsertSelectReturningTest` tests *(Review Focus #1, #5)*:
- `InsertSelectBasicReorderedOmittedCastsAndErrors`: full-column, reordered columns, omitted nullable columns (filled with NULL), NOT NULL violation (`23502`), implicit `INT4 -> INT8` / `INT4 -> NUMERIC` casts, `42804` incompatible type rejection, `42601` column-count mismatch, `WITH` CTE source, `UNION` + `ORDER BY` + `LIMIT`, and parameterized `INSERT INTO dst (id, v) SELECT id, $1 FROM src`.
- `InsertSelectSelfHalloweenSafetyOptimizerAndMdl`: Halloween-safe `INSERT INTO t SELECT id + 100, v FROM t`, `EXPLAIN` confirming `IndexScan` + pruned source columns on `INSERT INTO dst SELECT a FROM wide_src WHERE id = 2`, and `ExtractStatementMdlTargets` confirming both target and source tables are locked in canonical order.

- [ ] **Step 2: Build and run targeted tests to confirm RED**

Run: `cmake --build build --target rocksql_integration_tests -j && ./build/rocksql_integration_tests '--gtest_filter=P21aInsertSelectReturningTest.*'`
Expected: FAIL (`feature not supported: INSERT ... SELECT`).

- [ ] **Step 3: Implement `INSERT ... SELECT` across Parser, MDL, Binder, Planner, and Optimizer**

- Update `ast.hpp`, `parse_stmt.cpp`, `mdl_extractor.cpp`, `bound_stmt.hpp`, `binder.cpp`, `logical_planner.cpp`, `index_selection.cpp`, and `column_pruning.cpp`.

- [ ] **Step 4: Build all targets and run targeted + full non-E2E CTest**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/ tests/integration/p2_1a_insert_select_returning_test.cpp
git commit -m "feat(sql): implement INSERT ... SELECT with WITH, alignment casts, and optimizer support"
```

---

### Task 2: `RETURNING` Parser, Binder, Logical/Physical Plan & `EXPLAIN` Support

**Files:**
- Modify: `src/parser/ast.hpp` (add `returning` to `ast::UpdateStmt` and `ast::DeleteStmt`, already on `ast::InsertStmt`)
- Modify: `src/parser/parse_stmt.cpp` (parse `returning_clause` in `ParseInsertStmt`, `ParseUpdateStmt`, `ParseDeleteStmt`)
- Modify: `src/server/mdl_extractor.cpp` (walk `returning` target expressions in `INSERT`, `UPDATE`, `DELETE`)
- Modify: `src/binder/bound_stmt.hpp` (add `std::vector<BoundSelectItem> returning_list` to `BoundInsert`, `BoundUpdate`, `BoundDelete`)
- Modify: `src/binder/binder.cpp` (implement `BindReturningClause` handling `*`, `alias.*`, expressions, subqueries, and `42803` aggregate rejection; call from `BindInsert`, `BindUpdate`, `BindDelete`)
- Modify: `src/planner/logical_plan.hpp` (add `has_returning`, `table_index`, and optional output schema/bindings to `LogicalInsert`, `LogicalUpdate`, `LogicalDelete`)
- Modify: `src/planner/logical_planner.cpp` (wrap DML nodes in `LogicalProjection(returning_exprs)` when `returning_list` is non-empty)
- Modify: `src/planner/physical_plan.hpp` (add `has_returning` and output `schema` to `PhysicalInsertNode`, `PhysicalUpdateNode`, `PhysicalDeleteNode`)
- Modify: `src/planner/physical_planner.cpp` (lower `has_returning` and `schema` on `INSERT`/`UPDATE`/`DELETE`)
- Modify: `src/optimizer/cost_model.cpp` (ensure `ResolvePhysicalColumnSources` and physical/logical estimates handle non-empty DML `schema` cleanly when `has_returning == true`)
- Modify: `src/optimizer/predicate_pushdown.cpp` (ensure `INSERT`/`UPDATE`/`DELETE` wrap any incoming predicates above the barrier if non-empty)
- Modify: `src/planner/explain.cpp` (render `returning=true` on `Insert`/`Update`/`Delete` lines only when `has_returning == true`)
- Modify: `tests/integration/p2_1a_insert_select_returning_test.cpp` (add parser/binder/planner/`EXPLAIN` tests for `RETURNING`)

**Interfaces:**
- Consumes: `INSERT ... SELECT` AST/Binder/Planner from Task 1.
- Produces: Complete bound, optimized, physical-planned `Projection(returning) -> Insert/Update/Delete (returning=true)` trees ready for Task 3 execution.

- [ ] **Step 1: Add failing `RETURNING` binder, planner & `EXPLAIN` tests to `tests/integration/p2_1a_insert_select_returning_test.cpp`**

Add test `ReturningBindPlanExplainAndValidation` *(Review Focus #2, #4, #5)*:
- Verify `EXPLAIN` for `INSERT ... RETURNING *`, `UPDATE ... RETURNING id, v + 1 AS next_v`, `DELETE ... RETURNING id`, and `INSERT INTO t AS x ... RETURNING x.id, (SELECT COUNT(*) FROM u)` renders `Projection (...) -> Insert/Update/Delete (... returning=true)` plus pre-planned `InitPlan` when a subquery is in `RETURNING`.
- Verify keyless table `RETURNING *` excludes hidden `_rowid`.
- Verify `RETURNING COUNT(*)` fails at bind time with SQLSTATE `42803`.
- Verify `ExtractStatementMdlTargets` locks tables read inside `RETURNING (SELECT ... FROM other)`.

- [ ] **Step 2: Build and run targeted test to confirm RED**

Run: `cmake --build build --target rocksql_integration_tests -j && ./build/rocksql_integration_tests '--gtest_filter=P21aInsertSelectReturningTest.ReturningBindPlanExplainAndValidation'`
Expected: FAIL (`feature not supported: RETURNING in INSERT`).

- [ ] **Step 3: Implement `RETURNING` across Parser, MDL, Binder, Planner, Optimizer, and `EXPLAIN`**

- Update all files listed above cleanly with detailed explanatory comments and logical blank lines.

- [ ] **Step 4: Build all targets and run targeted + full non-E2E CTest**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ tests/integration/p2_1a_insert_select_returning_test.cpp
git commit -m "feat(sql): add Parser, Binder, Planner, and EXPLAIN support for DML RETURNING"
```

---

### Task 3: `R4` Columnar DML Output Streaming Execution, Session & Extended Query `RETURNING`

**Files:**
- Modify: `src/execution/dml_operators.hpp` (define columnar `DmlReturningState` and `DmlReturningSource`; add optional `std::shared_ptr<DmlReturningState>` parameter to `PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete`)
- Modify: `src/execution/operators/insert.cpp` (append inserted user rows to `returning_state_` and finalize; implement `DmlReturningState` & `DmlReturningSource` methods)
- Modify: `src/execution/operators/update.cpp` (append updated user rows to `returning_state_` on BOTH fast path and slow path Step C2 after uniqueness checks succeed, decoding `new_encoded_row` before moving into `BufferPut`; finalize)
- Modify: `src/execution/operators/delete.cpp` (append authoritative deleted user rows to `returning_state_` and finalize)
- Modify: `src/execution/pipeline.cpp` (handle `PhysicalPlanKind::INSERT`/`UPDATE`/`DELETE` inside `BuildPipelineChain` as `DmlSink -> DmlReturningSource` breaker feeding downstream `PhysicalProjection(returning) -> QueryResultSink`, with telemetry attached to `&node`)
- Modify: `src/server/session.cpp` (`ExecutePlanInTxn`: derive `INSERT 0 N` / `UPDATE N` / `DELETE N` command tags from `bound.kind` and populate `result.columns` + `result.rows` + `result.rows_affected` when `RETURNING` is present)
- Modify: `src/server/session_extended.cpp` (`Session::Parse`: set `entry.returns_rows = true` and `entry.columns` for DML statements with non-empty `returning_list`)
- Modify: `tests/integration/p2_1a_insert_select_returning_test.cpp` (add comprehensive execution, slow-path PK update, EPQ concurrency, `EXPLAIN ANALYZE`, and Extended Query `Describe` / `Portal` pagination tests)

**Interfaces:**
- Consumes: `PhysicalInsertNode` / `PhysicalUpdateNode` / `PhysicalDeleteNode` with `has_returning` from Task 2.
- Produces: Full end-to-end execution of `INSERT / UPDATE / DELETE ... RETURNING` over Simple and Extended Query protocols.

- [ ] **Step 1: Add failing `RETURNING` execution, slow-path, EPQ, `EXPLAIN ANALYZE`, and Extended Query tests**

Add tests *(Review Focus #3, #4)*:
- `InsertUpdateDeleteReturningEndToEndAndSlowPathPkShift`:
  - `INSERT VALUES ... RETURNING *`, `INSERT ... SELECT ... RETURNING alias.id, v * 2 AS doubled`, keyless table `INSERT/UPDATE/DELETE ... RETURNING *` (no `_rowid`), `INSERT ... RETURNING (SELECT ...)`, `UPDATE` fast-path & slow-path PK-shifting `UPDATE t SET id = id + 1 RETURNING id, v` (and verify slow-path `23505` failure aborts cleanly without returning rows), `DELETE ... RETURNING id, v` (incl. 0-row delete returning empty rows + `DELETE 0`), and `EXPLAIN ANALYZE` asserting exact `actual rows` on both DML node and `Projection`.
- `ReturningExtendedQueryDescribePortalPaginationAndConcurrentEpq`:
  - Extended Query `Parse` -> `DescribeStatement` (`returns_rows == true`, exact `columns` + `param_types`) -> `Bind` -> `ExecutePortal(max_rows=2)` (`suspended == true`) -> `ExecutePortal(max_rows=10)` (`suspended == false`, authentic `INSERT 0 3` / `UPDATE 3` / `DELETE 3` command tags).
  - Concurrent `READ COMMITTED` EPQ `UPDATE ... RETURNING` (returns fresh post-EPQ row) and `DELETE ... RETURNING` (skips concurrently deleted row and returns only actually deleted rows).

- [ ] **Step 2: Build and run targeted tests to confirm RED**

Run: `cmake --build build --target rocksql_integration_tests -j && ./build/rocksql_integration_tests '--gtest_filter=P21aInsertSelectReturningTest.*'`
Expected: FAIL (`PipelineBuilder` rejects DML inside `BuildPipelineChain`).

- [ ] **Step 3: Implement `DmlReturningState`, `DmlReturningSource`, DML capture, `PipelineBuilder`, and `Session` / `SessionExtended`**

- Implement columnar `DmlReturningState` + `DmlReturningSource`, update `PhysicalInsert`/`PhysicalUpdate`/`PhysicalDelete`, `PipelineBuilder::BuildPipelineChain`, `Session::ExecutePlanInTxn`, and `Session::Parse`.

- [ ] **Step 4: Build all targets and run targeted + full non-E2E CTest**

Run: `cmake --build build -j` and `ctest --test-dir build -LE e2e --output-on-failure -j4`
Expected: 0 warnings, 100% tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ tests/integration/p2_1a_insert_select_returning_test.cpp
git commit -m "feat(exec): stream DML RETURNING rows via columnar DmlReturningState across Simple and Extended Query"
```

---

### Task 4: Wire E2E Verification & Full Suite Gate

**Files:**
- Modify: `tests/e2e/test_m4_ecosystem.py` (add `test_p2_1a_insert_select_and_dml_returning`)

**Interfaces:**
- Consumes: Complete `INSERT ... SELECT` and `INSERT/UPDATE/DELETE ... RETURNING` from Tasks 1–3.
- Produces: Live TCP `psycopg3` wire protocol verification across Simple & Extended queries.

- [ ] **Step 1: Add wire E2E test `test_p2_1a_insert_select_and_dml_returning` to `tests/e2e/test_m4_ecosystem.py`**

Verify over live TCP (`psycopg3`):
- `INSERT INTO dst (id, label) SELECT id, label FROM src WHERE id >= %t RETURNING id, label` (verifies rows, column names, `cur.statusmessage == "INSERT 0 2"`).
- Halloween-safe self-insert `INSERT INTO dst SELECT id + 10, label FROM dst RETURNING id`.
- Fast-path and slow-path PK-shifting `UPDATE dst SET id = id + 100, label = label || '!' WHERE id < %t RETURNING id, label` (`cur.statusmessage == "UPDATE ..."`).
- `DELETE FROM dst WHERE id > %t RETURNING id` (`cur.statusmessage == "DELETE ..."`).
- `EXPLAIN ANALYZE INSERT ... RETURNING *` showing `Insert into ... (returning=true)` and `actual rows=`.
- `RETURNING COUNT(*)` raises `psycopg.errors.GroupingError` (`42803`) leaving connection healthy.

- [ ] **Step 2: Run full verification suite (build + all non-E2E CTest + all wire E2E pytest)**

Run:
1. `cmake --build build -j` (verify 0 warnings)
2. `ctest --test-dir build -LE e2e --output-on-failure -j4`
3. `ctest --test-dir build -L e2e --output-on-failure`
Expected: 100% PASS across every test suite.

- [ ] **Step 3: Commit**

```bash
git add tests/e2e/test_m4_ecosystem.py
git commit -m "test(e2e): add wire tests for P2.1a INSERT ... SELECT and DML RETURNING"
```
