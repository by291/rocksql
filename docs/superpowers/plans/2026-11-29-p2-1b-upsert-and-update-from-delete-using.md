# Phase 2.1b: `INSERT ... ON CONFLICT (UPSERT)`, `UPDATE ... FROM`, `DELETE ... USING` & `WITH ... UPDATE / DELETE` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement PostgreSQL-compatible `INSERT ... ON CONFLICT DO NOTHING / DO UPDATE` (across PK and UNIQUE secondary indexes with `EXCLUDED`, `WHERE`, `RETURNING`, and lock-serialized `READ COMMITTED` / `REPEATABLE READ` concurrency), `UPDATE ... FROM` / `DELETE ... USING` (reusing standard `LogicalJoin` + Optimizer `HashJoin`/`IndexScan`/`ColumnPruning` + `RETURNING` target & joined columns), and top-level non-recursive `WITH` CTEs on `UPDATE` / `DELETE`, completing Phase 2 Item 1 on the roadmap.

**Architecture:** We execute in 5 compilable, TDD-verified tasks: (1) `ON CONFLICT` Parser/AST, `42P10` SqlState, MDL, Binder (`BoundOnConflict`, arbiter matching, `EXCLUDED` scope), Logical/Physical Plan, `ConstantFolding`, `ForEachPhysicalNodeExpr`, and `EXPLAIN`; (2) `PhysicalInsert` `ON CONFLICT` execution (`DO NOTHING` / `DO UPDATE`, canonical arbiter locking, `Get` + `GetLatestCommittedRow` RC concurrent conflict probe, `stmt_touched_pks_` + `stmt_vacated_keys_`, `21000` double-affect guard, PK + unique index value maintenance, and `RETURNING`); (3) `UPDATE ... FROM` / `DELETE ... USING` + `WITH ... UPDATE / DELETE` across Parser, MDL, Binder, Logical Plan (`LogicalJoin(CROSS)`), Optimizer (`ColumnPruning` / `IndexSelection`), and Physical Lowering (`target_col_slots` + `extra_returning_col_slots`); (4) `PhysicalUpdate` / `PhysicalDelete` execution with slot-based target extraction, `seen_target_pks_` deduplication, full-width `fast_chunk` slicing, and `UpdatePlanBuffer::returning_extra_encoded` slow-path `RETURNING` + `PipelineBuilder` wiring; (5) live `psycopg3` wire E2E tests, full suite verification, and Roadmap Phase 2 Item 1 checkoff.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), CMake + Ninja (`build/`), GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), `sqllogictest_suite`, `pytest` (`e2e_pytest`).

**Spec:** [2026-11-29-p2-1b-upsert-and-update-from-delete-using-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-p2-1b-upsert-and-update-from-delete-using-design.md)

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic` (zero compiler warnings).
- Maintain clean code style with logical blank lines and detailed explanatory comments across all modified/added files.
- Keep `INSERT` without `ON CONFLICT` and single-table `UPDATE`/`DELETE` without `FROM`/`USING` 100% zero-overhead and backward-compatible (unchanged `EXPLAIN` output, zero extra row locks or hash sets).
- Preserve MVCC Halloween safety, `SERIALIZABLE` SSI point-read tracking (`txn_->Get`), canonical lock ordering (`unique idx keys -> pk_key`), and spillable `PhysicalUpdate` slow-path memory bounds.
- 100% pass across all unit, integration, `sqllogictest`, and E2E suites.

## Review Focus

1. **`ON CONFLICT` arbiter resolution, `EXCLUDED` scoping & `EXPLAIN` / subquery pre-planning**: Order-insensitive column-list matching (`42P10` on mismatch), `ON CONSTRAINT` matching (`42704` on unknown), `DO UPDATE` requiring an arbiter (`42601`), `EXCLUDED` vs target table scoping (`42702` on ambiguous unqualified ref, `42712` if target aliased `excluded`, `EXCLUDED` excluded from `RETURNING`), `ForEachPhysicalNodeExpr` pre-planning subqueries inside `DO UPDATE SET / WHERE`, and `MdlExtractor` walking `ON CONFLICT` expressions (pinned in Task 1).
2. **`PhysicalInsert` `ON CONFLICT` execution, concurrency & index integrity**: `DO NOTHING` (omitted / PK / unique index arbiter, NULL distinctness, intra-statement skip), `DO UPDATE` (`21000` on same-statement double-affect, `stmt_vacated_keys_` distinguishing vacated tombstones from live statement writes, `WHERE` skip, keyless `_rowid` preservation & deferred allocation, PK change rewriting unchanged non-NULL unique index values, canonical lock ordering `unique idx -> pk` with pre-loop `row_lock_mark`, `Get` + `GetLatestCommittedRow` concurrent RC upsert & tombstone handling, `REPEATABLE READ` `40001`, and `RETURNING` emitting only inserted/updated rows) (pinned in Task 2).
3. **`UPDATE ... FROM` / `DELETE ... USING` & `WITH ... UPDATE / DELETE` planning & optimization**: Standard `LogicalJoin(CROSS, target, from_plan) -> Filter` child tree, `PredicatePushdown` + `JoinOrder` + `IndexSelection` + `ColumnPruning` (preserving all target columns including `_rowid` while pruning/indexing `FROM`/`USING` tables and tightening `RETURNING`'s `from`-column suffix to `needed ∩ child->bindings`), `42712` duplicate alias check, and `MdlExtractor` walking `WITH` CTEs + `FROM`/`USING` + `RETURNING` (pinned in Task 3).
4. **Multi-table DML execution, deduplication & spilled `RETURNING`**: `target_col_slots` / `extra_returning_col_slots` bounds-checked slot extraction allowing arbitrary `JoinOrder` swap, `seen_target_pks_` deduplicating multi-match target rows, `PhysicalUpdate::Consume` `fast_chunk` slicing ALL `chunk.types()` columns when rows are skipped, `UpdatePlanBuffer::returning_extra_encoded` surviving slow-path PK shifts and spill (`ComputePlanMemBytes` accounted), and `allow_single_table_epq = false` (`40001` on concurrent update) (pinned in Task 4).
5. **PG Wire E2E & Roadmap Closure**: Live `psycopg3` tests covering `ON CONFLICT` (Simple + Extended `%t`), `UPDATE ... FROM ... RETURNING`, `DELETE ... USING ... RETURNING`, `WITH ... UPDATE`, authentic command tags (`INSERT 0 N`, `UPDATE N`, `DELETE N`), error recovery (`42P10`, `21000`), and Phase 2 Item 1 checked off in roadmap (pinned in Task 5).

---

### Task 1: `INSERT ... ON CONFLICT` — `42P10`, Parser, MDL, Binder, Planner & `EXPLAIN`

**Files:**
- Modify: `src/common/status.hpp` (add `SqlState::INVALID_COLUMN_REFERENCE` -> `"42P10"`)
- Modify: `src/parser/ast.hpp` (add `OnConflictAction`, `OnConflictClause`, attach `std::optional<OnConflictClause> on_conflict` to `InsertStmt`)
- Modify: `src/parser/parse_stmt.cpp` (implement `ParseOnConflictClause`, wire into `ParseInsertStmt`, reject partial index / expression / collation / opclass arbiters with `0A000`)
- Modify: `src/server/mdl_extractor.cpp` (walk `s.on_conflict->assignments` and `where_clause` in `StmtKind::INSERT`)
- Modify: `src/binder/bound_stmt.hpp` (add `OnConflictArbiterKind`, `BoundOnConflict`, attach `std::optional<BoundOnConflict> on_conflict` to `BoundInsert`)
- Modify: `src/binder/binder.cpp` (resolve PK / UNIQUE index / `ON CONSTRAINT` arbiters, build `conflict_ctx` with target + `EXCLUDED`, bind `DO UPDATE SET ... [WHERE ...]`)
- Modify: `src/planner/logical_plan.hpp` (add `std::optional<BoundOnConflict> on_conflict` to `LogicalInsert`)
- Modify: `src/planner/logical_planner.cpp` (clone `BoundOnConflict` into `LogicalInsert`)
- Modify: `src/optimizer/constant_folding.cpp` (fold expressions inside `LogicalInsert::on_conflict`)
- Modify: `src/planner/physical_plan.hpp` (add `std::optional<BoundOnConflict> on_conflict` to `PhysicalInsertNode` and visit it in `ForEachPhysicalNodeExpr`)
- Modify: `src/planner/physical_planner.cpp` (lower `on_conflict` expressions against combined `[existing || excluded]` `SlotMap`)
- Modify: `src/planner/explain.cpp` (render `on_conflict=DO NOTHING` / `DO UPDATE` metadata alongside `returning=true`)
- Modify: `CMakeLists.txt` (register `tests/integration/p2_1b_upsert_and_join_dml_test.cpp`)
- Create: `tests/integration/p2_1b_upsert_and_join_dml_test.cpp`
- Modify: `tests/unit/parser_test.cpp` (remove now-supported `"INSERT INTO t VALUES (1) ON CONFLICT DO NOTHING"` from unsupported list)

- [ ] **Step 1: Register `tests/integration/p2_1b_upsert_and_join_dml_test.cpp` in `CMakeLists.txt` and add failing test `OnConflictParseBindPlanExplainAndValidation`** *(Review Focus #1)*
  - Verify `EXPLAIN` for `ON CONFLICT DO NOTHING`, `ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v + t.v WHERE t.v < 100 RETURNING *`, `ON CONFLICT (email) DO UPDATE` (unique index), `ON CONFLICT ON CONSTRAINT ...`, and subquery inside `DO UPDATE` showing `InitPlan`.
  - Verify errors: `42P10` (non-unique column arbiter), `42704` (unknown constraint name), `42601` (`DO UPDATE` without arbiter), `42702` (ambiguous unqualified column in `DO UPDATE`), `42712` (target aliased `excluded`), `42703` (`EXCLUDED` referenced in `RETURNING`), and `0A000` (partial index predicate in arbiter).
  - Verify `ExtractMdlTargets` locks tables referenced inside `DO UPDATE SET / WHERE` subqueries.
- [ ] **Step 2: Build and run targeted test to confirm RED**
- [ ] **Step 3: Implement `ON CONFLICT` across Status, Parser, MDL, Binder, Logical/Physical Plan, ConstantFolding & `EXPLAIN`**
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
- [ ] **Step 5: Commit**
  ```bash
  git add CMakeLists.txt src/ tests/unit/parser_test.cpp tests/integration/p2_1b_upsert_and_join_dml_test.cpp
  git commit -m "feat(sql): add Parser, Binder, Planner, and EXPLAIN support for INSERT ON CONFLICT"
  ```

---

### Task 2: `INSERT ... ON CONFLICT` Execution & Concurrency (`PhysicalInsert`)

**Files:**
- Modify: `src/execution/dml_operators.hpp` (add `on_conflict`, `exec_ctx`, `stmt_touched_pks_`, `stmt_vacated_keys_`, `conflict_chunk_` to `PhysicalInsert`)
- Modify: `src/execution/operators/insert.cpp` (implement `ON CONFLICT DO NOTHING` / `DO UPDATE` execution with canonical arbiter locking, `Get` + `GetLatestCommittedRow` RC probe, `CheckPostLockRow`, `21000` double-affect guard, PK + unique index value maintenance, keyless `_rowid` preservation, and `RETURNING`)
- Modify: `src/execution/pipeline.cpp` (forward `on_conflict` and `exec_ctx` to `PhysicalInsert` in BOTH `BuildPipelineChain` and `BuildRootComponents`)
- Modify: `tests/integration/p2_1b_upsert_and_join_dml_test.cpp` (add end-to-end execution and concurrency tests)

- [ ] **Step 1: Add failing execution tests `OnConflictDoNothingAndDoUpdateExecutionAndReturning` and `OnConflictConcurrentReadCommittedAndRepeatableRead`** *(Review Focus #2)*
  - `DO NOTHING`: omitted arbiter, PK arbiter, unique secondary index arbiter, `ON CONSTRAINT`, NULL distinctness in unique index (multiple NULLs all insert), intra-statement duplicate skip, `INSERT ... SELECT ... ON CONFLICT DO NOTHING RETURNING *`.
  - `DO UPDATE`: PK arbiter, unique secondary index arbiter, `ON CONSTRAINT`, `EXCLUDED` + target expressions & subqueries, `WHERE` skip (no write, not counted in `INSERT 0 N`, not emitted in `RETURNING`), keyless table with unique secondary index preserving `_rowid`, PK change inside `DO UPDATE` updating unchanged non-NULL unique index value (verified via subsequent index scan!), `21000` same-statement double-affect, `23505` non-arbiter unique conflict, and intra-statement vacated key reuse (`Row 1` shifts PK `1 -> 10`, `Row 2` inserts `1`).
  - Concurrency: `READ COMMITTED` concurrent `INSERT ... ON CONFLICT (id) DO UPDATE` serializing cleanly (final `v` accumulates both txns, no `23505`), concurrent `READ COMMITTED` `DELETE` followed by `INSERT ... ON CONFLICT DO NOTHING` inserting cleanly instead of dropping, and `REPEATABLE READ` concurrent conflict raising `40001`.
- [ ] **Step 2: Build and run targeted tests to confirm RED**
- [ ] **Step 3: Implement `PhysicalInsert` `ON CONFLICT` execution and wire `PipelineBuilder`**
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
- [ ] **Step 5: Commit**
  ```bash
  git add src/ tests/integration/p2_1b_upsert_and_join_dml_test.cpp
  git commit -m "feat(exec): implement INSERT ON CONFLICT DO NOTHING and DO UPDATE execution with MVCC locking"
  ```

---

### Task 3: `UPDATE ... FROM`, `DELETE ... USING` & `WITH ... UPDATE / DELETE` — Parser, MDL, Binder, Planner & Optimizer

**Files:**
- Modify: `src/parser/ast.hpp` (add `ctes` + `from_expr` to `UpdateStmt`, `ctes` + `using_expr` to `DeleteStmt`)
- Modify: `src/parser/parse_stmt.cpp` (parse `with_clause` + `from_clause` in `ParseUpdateStmt`, `with_clause` + `using_clause` in `ParseDeleteStmt`)
- Modify: `src/server/mdl_extractor.cpp` (walk `ctes`, `from_expr`/`using_expr`, `assignments`, `where_clause`, `returning` in `UPDATE` & `DELETE`)
- Modify: `src/binder/bound_stmt.hpp` (add `from_ref` to `BoundUpdate`, `using_ref` to `BoundDelete`)
- Modify: `src/binder/binder.cpp` (bind `ctes` + `from_expr`/`using_expr`, merge `from_ctx` into `ctx` with `42712` duplicate check and preserved `JOIN ... USING` columns, bind `SET`/`WHERE`/`RETURNING`)
- Modify: `src/planner/logical_plan.hpp` (add `has_from_clause` + optional `from` output schema/bindings to `LogicalUpdate` and `LogicalDelete`)
- Modify: `src/planner/logical_planner.cpp` (return `Result` from `BuildUpdatePlan`/`BuildDeletePlan`, build `LogicalJoin(CROSS, target, from_plan)` when `from_ref`/`using_ref` present)
- Modify: `src/optimizer/column_pruning.cpp` (prune unused `FROM`/`USING` columns while preserving all target columns + tightening `RETURNING` `from`-column suffix to `needed ∩ child->bindings`)
- Modify: `src/optimizer/index_selection.cpp` (allow `IndexScan` on `FROM`/`USING` and target tables while keeping target full-width)
- Modify: `src/planner/physical_plan.hpp` (add `has_from_clause`, `target_col_slots`, `extra_returning_col_slots` to `PhysicalUpdateNode` and `PhysicalDeleteNode`)
- Modify: `src/planner/physical_planner.cpp` (lower `target_col_slots` and `extra_returning_col_slots` from `ColumnBinding`)
- Modify: `tests/unit/m2_parser_binder_test.cpp` (remove now-supported `UPDATE ... FROM`, `DELETE ... USING`, `WITH ... UPDATE`, `WITH ... DELETE` from unsupported list)
- Modify: `tests/integration/p2_1b_upsert_and_join_dml_test.cpp` (add plan/optimizer/MDL/validation test)

- [ ] **Step 1: Add failing test `UpdateFromDeleteUsingWithCtePlanOptimizerAndMdl`** *(Review Focus #3)*
  - Verify `EXPLAIN` on `UPDATE big_t SET v = s.v FROM small_s WHERE big_t.id = s.id` shows `HashJoin` (not `NestedLoopJoin`), pruned `small_s` columns, and `IndexScan` when selective predicate is on `small_s`.
  - Verify `EXPLAIN` on `DELETE FROM t USING s WHERE t.id = s.id RETURNING t.id, s.tag` and `WITH cte AS (...) UPDATE t SET ... FROM cte WHERE ...`.
  - Verify `42712` on duplicate table/alias between target and `FROM`/`USING`, and `ExtractMdlTargets` locking target + `FROM`/`USING` + `WITH` CTE tables in canonical order.
- [ ] **Step 2: Build and run targeted test to confirm RED**
- [ ] **Step 3: Implement `UPDATE ... FROM`, `DELETE ... USING`, and `WITH ... UPDATE / DELETE` through Parser, MDL, Binder, Planner, Optimizer & Physical Lowering**
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
- [ ] **Step 5: Commit**
  ```bash
  git add src/ tests/unit/m2_parser_binder_test.cpp tests/integration/p2_1b_upsert_and_join_dml_test.cpp
  git commit -m "feat(sql): add Parser, Binder, Planner, and Optimizer support for UPDATE FROM, DELETE USING, and WITH DML"
  ```

---

### Task 4: `UPDATE ... FROM` & `DELETE ... USING` Execution (`PhysicalUpdate`, `PhysicalDelete`, `UpdatePlanBuffer`, `PipelineBuilder`)

**Files:**
- Modify: `src/execution/dml_operators.hpp` (add `has_from_clause`, `target_col_slots`, `extra_returning_col_slots`, `seen_target_pks_`, `extra_returning_types_`, `extra_returning_indices_` to `PhysicalUpdate` and `PhysicalDelete`)
- Modify: `src/execution/operators/update_plan_buffer.hpp` & `src/execution/operators/update_plan_buffer.cpp` (add `returning_extra_encoded` to `RowMutationPlan`, pass `extra_returning_vals` to `Append`, serialize/deserialize in `EncodePlan`/`DecodePlan`, include in `ComputePlanMemBytes`)
- Modify: `src/execution/operators/update.cpp` (slot-based target extraction, `seen_target_pks_` dedup, `fast_chunk` full-width `chunk.types()` slicing, `allow_single_table_epq = !has_from_clause_`, fast-path & slow-path `RETURNING` with `FROM` columns)
- Modify: `src/execution/operators/delete.cpp` (slot-based target extraction, `seen_target_pks_` dedup, `allow_single_table_epq = !has_from_clause_`, `RETURNING` with `USING` columns)
- Modify: `src/execution/pipeline.cpp` (wire `has_from_clause`, `target_col_slots`, `extra_returning_col_slots` in BOTH `BuildPipelineChain` and `BuildRootComponents`)
- Modify: `tests/integration/p2_1b_upsert_and_join_dml_test.cpp` (add comprehensive execution, dedup, slow-path PK shift + `RETURNING`, `WITH`, and concurrency tests)

- [ ] **Step 1: Add failing test `UpdateFromDeleteUsingExecutionDedupSlowPathReturningAndConcurrency`** *(Review Focus #4)*
  - `UPDATE ... FROM` updating matched rows with `JoinOrder` swap (target on probe side, small `FROM` table on build side), `RETURNING t.*, s.tag` (and `RETURNING *`), and multi-match `FROM` join verifying target row is updated at most once (`seen_target_pks_` dedup + `fast_chunk` full-width slicing!).
  - Slow-path PK-shifting `UPDATE ... FROM` (`SET id = s.new_id`) with `RETURNING t.id, s.tag` (both in-memory and verifying spill buffer compatibility).
  - `DELETE ... USING` deleting matched rows, multi-match `USING` dedup (exact `DELETE N` count without double-delete), `RETURNING t.id, s.tag`, and keyless table `UPDATE ... FROM` / `DELETE ... USING`.
  - `WITH cte AS (...) UPDATE ... FROM cte ... RETURNING ...` and `WITH cte AS (...) DELETE ... USING cte ... RETURNING ...`.
  - Concurrent modification of a target row during `UPDATE ... FROM` / `DELETE ... USING` raising `40001`.
- [ ] **Step 2: Build and run targeted tests to confirm RED**
- [ ] **Step 3: Implement `PhysicalUpdate`, `UpdatePlanBuffer`, `PhysicalDelete`, and `PipelineBuilder` wiring**
- [ ] **Step 4: Build all targets (0 warnings) and run targeted + full `-LE e2e` CTest**
- [ ] **Step 5: Commit**
  ```bash
  git add src/ tests/integration/p2_1b_upsert_and_join_dml_test.cpp
  git commit -m "feat(exec): implement UPDATE FROM and DELETE USING execution with dedup and joined RETURNING"
  ```

---

### Task 5: Wire E2E Tests, Full Suite Gate & Roadmap Closure

**Files:**
- Modify: `tests/e2e/test_m4_ecosystem.py` (add `test_p2_1b_upsert_and_update_from_delete_using`)
- Modify: `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` (check off Phase 2 Item 1 once all tests pass)

- [ ] **Step 1: Add wire E2E test `test_p2_1b_upsert_and_update_from_delete_using` to `tests/e2e/test_m4_ecosystem.py`** *(Review Focus #5)*
  - Live `psycopg3` verification of `INSERT ... ON CONFLICT DO NOTHING` & `DO UPDATE ... RETURNING` (PK & unique secondary index, Simple + Extended `%t`), `UPDATE ... FROM ... RETURNING`, `DELETE ... USING ... RETURNING`, `WITH ... UPDATE`, authentic `statusmessage`, and `42P10` / `21000` error recovery.
- [ ] **Step 2: Run full verification suite (`cmake --build build -j`, `ctest -LE e2e`, `ctest -L e2e`)**
- [ ] **Step 3: Check off Phase 2 Item 1 in `docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md` and commit**
  ```bash
  git add tests/e2e/test_m4_ecosystem.py docs/superpowers/specs/2026-11-29-sql-module-roadmap-and-refactoring.md
  git commit -m "test(e2e): add wire tests for P2.1b UPSERT and UPDATE FROM / DELETE USING"
  ```
