# Phase 2.1 Implementation Plan: Row-Level Lock Manager, `SELECT ... FOR UPDATE / FOR SHARE`, `lock_timeout`, Deadlock Detection & `pg_locks`

> **For agentic workers:** REQUIRED SUB-SKILL: Use `subagent-driven-development` to implement this plan task-by-task directly on `main` (do not create a separate git branch). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a zero-polling pessimistic row-level `LockManager` with immediate Wait-For-Graph deadlock detection (`40P01`), unified row locking across `SELECT ... FOR UPDATE / FOR NO KEY UPDATE / FOR SHARE / FOR KEY SHARE` (`NOWAIT` / `SKIP LOCKED`) and `UPDATE` / `DELETE`, post-lock `REPEATABLE READ` (`40001`) and single-table `READ COMMITTED` mini-EvalPlanQual re-read/re-evaluation, statement-rollback & savepoint-scoped lock release, `lock_timeout` GUC (`55P03`) on both row & schema locks, and live `pg_catalog.pg_locks`.

**Architecture:**
- `LockManager` (`src/txn/lock_manager.{hpp,cpp}`) holds synchronization state in `std::shared_ptr<State>` so cancel callbacks capture `std::weak_ptr<State>` safely, matching Phase 1.3's zero-polling `SharedGate` pattern (zero nested locks, zero lost wakeups, 0% idle CPU).
- `TxnManager` owns `std::shared_ptr<LockManager>` shared with every `Transaction` (ensuring `~Transaction()` can safely release locks even out-of-order) and exposed via `Catalog::SetLockManager(...)` for `pg_catalog.pg_locks`.
- `LogicalLockRows` / `PhysicalLockRows` sits above `Sort`/`Filter` and below `Top Projection`/`Limit`, streaming 1 row per `Execute()` call via `HAVE_MORE_OUTPUT` whenever `LIMIT` is present above it so `LIMIT 1 FOR UPDATE SKIP LOCKED` locks strictly 1 row.
- `PhysicalUpdate` & `PhysicalDelete` acquire `EXCLUSIVE` row locks in `Consume()` (and on changed destination PKs in `PhysicalUpdate::Finalize()`), performing `REPEATABLE READ` `40001` or single-table `READ COMMITTED` EPQ re-read + `WHERE`/`SET`/index re-evaluation.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`, zero warnings), RocksDB 11.8.1, libpg_query, GoogleTest, CTest, Python `pytest` + `psycopg` + `ruff`.

**Style Requirement (User Explicit Preference):** Clean logical blank lines separating distinct logical blocks/phases AND detailed educational comments explaining *why* (lock compatibility, Wait-For-Graph cycle detection, lost-wakeup freedom, non-nested lock ordering, Commit publish-before-unlock invariant, EPQ semantics).

**Build, Lint & Test Rules:**
- `cmake --build build`: `BypassSandbox: true`, `NotificationTimeoutSeconds: 120` (0 compiler warnings).
- `git add` / `git commit`: standalone with `BypassSandbox: true`.
- `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure`: sandboxed (`BypassSandbox: false`), `NotificationTimeoutSeconds: 60`.
- `ctest --test-dir build -L e2e --timeout 60 --output-on-failure`: unsandboxed (`BypassSandbox: true`), `NotificationTimeoutSeconds: 90`.
- `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e`: sandboxed whenever `tests/e2e/` changes.

---

## Task 1: SQLSTATEs (`40P01`, `55P03`), Zero-Polling `LockManager` + Deadlock Detection, `SharedGate` `lock_timeout`, and `TxnManager`/`Transaction` Integration

**Files:**
- Modify: `src/common/status.hpp`, `tests/unit/common_test.cpp`
- Modify: `src/common/shared_gate.hpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Create: `src/txn/lock_manager.hpp`, `src/txn/lock_manager.cpp`
- Modify: `src/txn/txn_write_buffer.hpp`, `src/txn/txn_write_buffer.cpp`
- Modify: `src/txn/txn.hpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`
- Modify: `CMakeLists.txt` (add `src/txn/lock_manager.cpp` to `rocksql_core` and `tests/unit/lock_manager_test.cpp` to `rocksql_unit_tests`)
- Create: `tests/unit/lock_manager_test.cpp`

- [ ] **Step 1: Add `DEADLOCK_DETECTED` (`40P01`) and `LOCK_NOT_AVAILABLE` (`55P03`) to `src/common/status.hpp` (and `tests/unit/common_test.cpp`)**

- [ ] **Step 2: Add `lock_timeout_ms` support to `SharedGate` & `Catalog`**
  - Update `SharedGate::LockSharedInterruptible(SessionActivity* activity, uint64_t lock_timeout_ms = 0)` and `LockExclusiveInterruptible(SessionActivity* activity, uint64_t lock_timeout_ms = 0)` (`src/common/shared_gate.hpp`):
    - Compute `lock_deadline_ns` when `lock_timeout_ms > 0`; sleep until `min(lock_deadline_ns, stmt_deadline_ns)` (zero polling!).
    - On wakeup, check `activity->CheckCancelled()` first (`57P01` / `57014`), then `lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns` -> `Status::Error(SqlState::LOCK_NOT_AVAILABLE, "canceling statement due to lock timeout")` (`55P03`).
    - Also works even when `activity == nullptr && lock_timeout_ms > 0`!
  - Update `Catalog::TryAcquireSchemaSharedLock(SessionActivity* activity, uint64_t lock_timeout_ms = 0)` and `TryAcquireSchemaExclusiveLock(...)` to forward `lock_timeout_ms`, and add `Catalog::SetLockManager(LockManager*)` / `lock_manager()`.

- [ ] **Step 3: Create `src/txn/lock_manager.{hpp,cpp}`**
  - Define `RowLockMode` (`SHARE`, `EXCLUSIVE`), `LockWaitPolicy` (`BLOCK`, `NOWAIT`, `SKIP_LOCKED`), `LockAcquireOutcome` (`ACQUIRED`, `SKIPPED`), `LockSnapshotEntry`.
  - Implement `LockManager` with `std::shared_ptr<State> state_` (`mu`, `cv`, `table_`, `txns_`, `wait_for_`):
    - Compatibility & writer-fair queueing (`CanGrantLocked`), re-entrancy, solo & contended `SHARE -> EXCLUSIVE` upgrades.
    - Immediate DFS `HasCycleLocked` Wait-For-Graph deadlock detection (`40P01`), including upgrade deadlocks and dynamic blocker re-checks on wakeup!
    - Zero-polling `cv.wait` / `cv.wait_until(min(lock_deadline, stmt_deadline))` with `ScopedWaitCancelCallback` capturing `std::weak_ptr<State>` strictly outside `state_->mu`.
    - Error precedence: `57P01`/`57014` (cancel/terminate/statement_timeout) > `55P03` (`lock_timeout`), waking queued `SHARE` waiters if an `EXCLUSIVE` waiter exits with error.
    - Per-txn undo log (`undo_log`, `stmt_undo_mark`, `savepoint_undo_marks`) supporting `CommitStatement`, `RollbackStatement`, `Savepoint`, `RollbackToSavepoint`, `ReleaseSavepoint`, `RollbackUncommittedLock`, `ReleaseAll`, and `Snapshot()`.

- [ ] **Step 4: Wire `LockManager` & EPQ helpers into `TxnWriteBuffer`, `Transaction`, and `TxnManager`**
  - In `TxnWriteBuffer`: add `RecordReadCommittedConflictTs(std::string_view logical_key, uint64_t conflict_ts)` (merges per-key `std::max` floor into `stmt_conflict_ts_overrides_` applied during `CommitStatement(stmt_read_ts, iso)` and cleared on `RollbackStatement()`).
  - In `TxnManager`: own `std::shared_ptr<LockManager> lock_manager_`, expose `lock_manager()`, pass into `Transaction`, and release locks in `Commit` (**strictly AFTER** `global_ts_.store(commit_ts, release)` on read-write path, and on read-only path!) and `Abort`.
  - In `Transaction`:
    - Hold `std::shared_ptr<LockManager> lock_manager_` and call `lock_manager_->ReleaseAll(txn_id_)` in `~Transaction()`.
    - Wire `CommitStatement`, `RollbackStatement`, `Savepoint`, `RollbackToSavepoint`, `ReleaseSavepoint` to `lock_manager_`.
    - Expose `AcquireRowLock`, `ReleaseLastRowLockIfNew`, `GetLatestCommittedRow`, `HasLocalWrite`, and `RecordReadCommittedConflictTs`.

- [ ] **Step 5: Add unit tests (`tests/unit/lock_manager_test.cpp`), build, test, and commit Task 1**
  - Test `SHARE`/`EXCLUSIVE` compatibility, re-entrancy, upgrade, `NOWAIT` (`55P03`), `SKIP_LOCKED`, 2-txn & 3-txn & upgrade deadlocks (`40P01`), zero-polling `lock_timeout`/`statement_timeout`/`RequestCancel`/`RequestTerminate`, cancelled writer unblocking `SHARE` waiters, `RollbackStatement`, `Savepoint`/`RollbackToSavepoint`/`ReleaseSavepoint`, `Snapshot()`, `SharedGate` `lock_timeout` (`55P03`), and `Transaction` publish-before-unlock visibility.
  - Build (`cmake --build build`, 0 warnings) + `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed).
  - Commit (`BypassSandbox: true`): `feat(txn): add zero-polling LockManager with Wait-For-Graph deadlock detection and Txn lifecycle hooks`.

---

## Task 2: `lock_timeout` GUC (`DbConfig`, CLI, `Session`) & Live `pg_catalog.pg_locks`

**Files:**
- Modify: `src/common/config.hpp`, `src/server/cli_config.cpp`
- Modify: `src/execution/exec_context.hpp`, `src/execution/pipeline.cpp`, `src/execution/expr/subquery_executor.cpp`
- Modify: `src/server/database.cpp`, `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`
- Modify: `src/catalog/pg_catalog/live_tables.cpp`
- Modify: `tests/unit/common_test.cpp`, `tests/unit/logging_cli_test.cpp`, `tests/unit/virtual_catalog_test.cpp`

- [ ] **Step 1: Add `lock_timeout_ms` to `DbConfig`, CLI/TOML, `ExecContext`, and `Session`**
  - Add `uint64_t lock_timeout_ms = 0;` to `DbConfig` (`--lock-timeout-ms`, `ROCKSQL_LOCK_TIMEOUT_MS`, `CLI::Range(uint64_t{0}, kMaxPgTimeoutMs)`).
  - Add `uint64_t lock_timeout_ms = 0;` to `ExecContext` (propagated in `MakeEffectiveExecContext` and `EvalSubquery`).
  - Add `lock_timeout_ms` to `SessionGucs` (`reset_gucs_`, `SET [SESSION|LOCAL] lock_timeout`, `SHOW lock_timeout`, `RESET lock_timeout`, `RESET ALL`), thread `gucs_.effective.lock_timeout_ms` into `Catalog::TryAcquireSchema*Lock(...)` and `ExecContext::lock_timeout_ms`.

- [ ] **Step 2: Register live `pg_catalog.pg_locks` and wire `Database::Open` & `IsLockFreeAdminSelect`**
  - In `Database::Open`: call `catalog->SetLockManager(txn_manager->lock_manager());`.
  - In `src/catalog/pg_catalog/live_tables.cpp`: register `pg_locks` with 8 columns (`locktype TEXT`, `database INT8`, `relation INT8` = `PgTableOid(table_id)`, `transactionid INT8`, `pid INT4`, `mode TEXT`, `granted BOOLEAN`, `waitstart TIMESTAMP`), backed by `catalog->lock_manager()->Snapshot()`.
  - In `Session::IsLockFreeTableRef` (`src/server/session.cpp`): allow explicitly schema-qualified `pg_catalog.pg_locks` alongside `pg_catalog.pg_stat_activity`.
  - Update unit tests (`common_test.cpp`, `logging_cli_test.cpp`, `virtual_catalog_test.cpp`).

- [ ] **Step 3: Build, test, and commit Task 2**
  - Build (`cmake --build build`, 0 warnings) + `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed).
  - Commit (`BypassSandbox: true`): `feat(server,catalog): add lock_timeout GUC and live pg_catalog.pg_locks view`.

---

## Task 3: Parser, Binder, Planner, and Optimizer Support for `SELECT ... FOR UPDATE / FOR SHARE` & DML EPQ Predicates

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`
- Modify: `src/binder/bound_stmt.hpp`, `src/binder/bind_select.cpp`
- Modify: `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/planner/logical_planner.cpp`, `src/planner/physical_planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/optimizer/column_pruning.cpp`, `src/optimizer/predicate_pushdown.cpp`, `src/optimizer/index_selection.cpp`, `src/optimizer/cost_model.cpp`, `src/optimizer/join_order.cpp`, `src/optimizer/constant_folding.cpp`, `src/optimizer/subquery_decorrelate.cpp`
- Modify: `src/server/session.cpp` (`CheckReadOnlyReject` for `FOR UPDATE/SHARE` -> `25006`)
- Modify: `src/execution/pipeline.cpp` (temporary placeholder `0A000` for `PhysicalPlanKind::LOCK_ROWS` until Task 4 so `-Wswitch` stays 0 warnings!)
- Modify: `tests/unit/m2_parser_binder_test.cpp`, `tests/unit/m2_planner_explain_test.cpp`

- [ ] **Step 1: Parser (`ast.hpp`, `parse_stmt.cpp`)**
  - Add `ast::LockingClause` (`RowLockMode mode`, `LockWaitPolicy wait_policy`, `std::vector<std::string> locked_rels`) to `ast::SelectStmt`.
  - Add `bool allow_locking_clause = true` to `ParseSelectStmtNode`: allow on top-level non-`UNION` `SELECT`, reject with `0A000` on ALL nested `SelectStmt`s (`WITH` CTEs, `FROM (...)` derived tables, `SubLink` expression subqueries, `INSERT ... SELECT`, and `UNION` branches).
  - Parse `FOR UPDATE`, `FOR NO KEY UPDATE`, `FOR SHARE`, `FOR KEY SHARE`, `OF ...`, `NOWAIT`, `SKIP LOCKED`.

- [ ] **Step 2: Binder (`bound_stmt.hpp`, `bind_select.cpp`) & `Session::CheckReadOnlyReject`**
  - Add `BoundRowLockTarget` & `std::vector<BoundRowLockTarget> row_locks;` to `BoundSelect`.
  - Validate in `BindSelect`: reject `GROUP BY`/`HAVING`/`DISTINCT`/aggregates/`UNION`/no-`FROM`/non-base-tables/nullable outer-join side with `0A000`; missing `OF <name>` with `42P01`; allow `OF <non_nullable_side>` on `LEFT`/`RIGHT` join; merge duplicate clauses on same target taking stronger mode & strictest policy.
  - Reject `SELECT ... FOR UPDATE/SHARE` in `READ ONLY` transactions with `25006` in `Session::CheckReadOnlyReject`.

- [ ] **Step 3: Planner & Optimizer (`LogicalLockRows`, `PhysicalLockRowsNode`, DML `where_predicate`)**
  - Add `RowLockPlanTarget`, `LogicalLockRows`, `PhysicalLockRowsNode` (`targets`, `single_base_table_epq` strictly iff `from_ref->kind == BASE_TABLE`, `base_col_positions`, `epq_filter_predicate`, `single_row_streaming` iff `LIMIT` sits above `LockRows`).
  - Place `LogicalLockRows` above `Sort`/`Filter` and below `Top Projection`/`Limit` in `logical_planner.cpp` (carrying PK / base columns cleanly through pre-lock projections & sorts when needed!).
  - Thread optional `where_predicate` (bound in full-table coordinates `[0..ncols-1]`) on `LogicalUpdate`/`PhysicalUpdateNode` and `LogicalDelete`/`PhysicalDeleteNode` so Task 4 can run `READ COMMITTED` EPQ `WHERE` re-evaluation.
  - Handle `LogicalPlanKind::LOCK_ROWS` / `PhysicalPlanKind::LOCK_ROWS` across all optimizer passes (`ColumnPruning` retains & remaps `pk_col_positions` and `base_col_positions`; `PredicatePushdown`, `IndexSelection`, `CostModel`, `JoinOrder`, `ConstantFolding`, `SubqueryDecorrelate`, `Explain`).
  - Add unit tests in `m2_parser_binder_test.cpp` and `m2_planner_explain_test.cpp` verifying AST parsing, outer-join/aggregate/nested rejections, `ColumnPruning` PK preservation, `single_row_streaming` under `LIMIT`, and `EXPLAIN` output.

- [ ] **Step 4: Build, test, and commit Task 3**
  - Build (`cmake --build build`, 0 warnings) + `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed).
  - Commit (`BypassSandbox: true`): `feat(planner): add FOR UPDATE/SHARE parsing, binding, LogicalLockRows, and optimizer support`.

---

## Task 4: Implement `PhysicalLockRows`, Pessimistic `UPDATE`/`DELETE` Locking & Single-Table EPQ

**Files:**
- Create: `src/execution/operators/lock_rows.cpp`
- Modify: `src/execution/operator.hpp`, `src/execution/pipeline.cpp`
- Modify: `src/execution/operators/update.cpp`, `src/execution/operators/delete.cpp`
- Modify: `CMakeLists.txt` (add `src/execution/operators/lock_rows.cpp` to `rocksql_core`)
- Modify: `tests/unit/logging_cli_test.cpp`, `tests/integration/m2_txn_concurrency_test.cpp`, `tests/integration/txn_savepoint_readonly_test.cpp`, `tests/sqllogictest/suites/txn_savepoint_readonly.test` (update the 4 single-threaded interleaved `UPDATE`-vs-`UPDATE` OCC tests to PostgreSQL pessimistic row-locking semantics)

- [ ] **Step 1: Implement `PhysicalLockRows` (`src/execution/operators/lock_rows.cpp`) and wire into `PipelineBuilder`**
  - Stateful streaming `PhysicalOperator` (`HAVE_MORE_OUTPUT`):
    - Checks `exec_ctx_->CheckCancelled()`.
    - Locks all `targets_` for each candidate row; on `SKIP_LOCKED` skips row (rolling back any earlier join-table locks acquired on that row via `ReleaseLastRowLockIfNew`).
    - Post-lock version check (`GetLatestCommittedRow` when `!HasLocalWrite`):
      - `latest.commit_ts > txn_->read_ts()`:
        - `REPEATABLE READ` -> returns `40001`.
        - `READ COMMITTED` -> tombstone skips & releases newly acquired lock; `single_base_table_epq_` decodes `fresh_row`, re-evaluates `epq_filter_predicate_`, skips & releases lock if false/NULL, otherwise refreshes output columns from `fresh_row` and records `RecordReadCommittedConflictTs`; join (`!single_base_table_epq_`) returns `40001`.
    - When `single_row_streaming_ == true` (i.e. `LIMIT` above `LockRows`), emits **1 row per `Execute()`** via `HAVE_MORE_OUTPUT` so `LIMIT 1 FOR UPDATE SKIP LOCKED` locks strictly 1 row!

- [ ] **Step 2: Wire pessimistic row locking & single-table EPQ into `PhysicalUpdate` & `PhysicalDelete`**
  - In `PhysicalUpdate::Consume`: lock each `old_pk_key` (`EXCLUSIVE`, `BLOCK`), check `GetLatestCommittedRow`:
    - Unchanged -> fast-path vectorized `SET` evaluation.
    - Modified concurrently -> `REPEATABLE READ` returns `40001`; `READ COMMITTED` skips tombstones (releasing newly acquired lock), re-decodes `fresh_row`, re-checks `where_predicate_`, re-evaluates `SET` on a 1-row `DataChunk`, checks `NOT NULL`, records `RecordReadCommittedConflictTs` on `old_pk_key` and fresh index keys, and stages `(fresh_row, new_row)`.
  - In `PhysicalUpdate::Finalize`: when `new_pk_key != old_pk_key`, acquire `EXCLUSIVE` lock on `new_pk_key` (serializing concurrent destination-PK writers) while keeping existing `txn_->Get(new_pk_key)` + `Commit()` `WriteIntent::INSERT` `23505` validation intact!
  - In `PhysicalDelete::Consume`: lock each `old_pk_key` (`EXCLUSIVE`, `BLOCK`), check `GetLatestCommittedRow`:
    - `REPEATABLE READ` concurrent update -> `40001`.
    - `READ COMMITTED` concurrent update -> tombstone skips & releases newly acquired lock; live `fresh_row` re-checks `where_predicate_` and buffers tombstones for `old_pk_key` AND `fresh_row`'s current index keys (recording `RecordReadCommittedConflictTs`)!

- [ ] **Step 3: Update the 4 pre-existing single-threaded `40001` tests for PostgreSQL pessimistic locking, build, test, and commit Task 4**
  - Update `logging_cli_test.cpp`, `m2_txn_concurrency_test.cpp`, `txn_savepoint_readonly_test.cpp`, and `txn_savepoint_readonly.test` cleanly (no single-thread self-deadlock on conflicting uncommitted `UPDATE`s!).
  - Build (`cmake --build build`, 0 warnings) + `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed) + `ctest --test-dir build -L e2e --timeout 60 --output-on-failure` (`BypassSandbox: true`).
  - Commit (`BypassSandbox: true`): `feat(execution): implement PhysicalLockRows, pessimistic DML row locking, and READ COMMITTED EPQ`.

---

## Task 5: Comprehensive Integration, SLT, and Live TCP E2E Test Suites + Full Regression

**Files:**
- Create: `tests/integration/row_locks_deadlock_test.cpp` (register in `CMakeLists.txt`)
- Create: `tests/sqllogictest/suites/row_locks_for_update.test`
- Create: `tests/e2e/test_row_locks.py`

- [ ] **Step 1: Add embedded integration suite `tests/integration/row_locks_deadlock_test.cpp`**
  - Cover:
    1. `FOR UPDATE` / `FOR SHARE` / `FOR NO KEY UPDATE` / `FOR KEY SHARE` / `OF tbl` / `NOWAIT` (`55P03`) / `SKIP LOCKED` (`LIMIT 1` job queue across 3 sessions locking 3 distinct rows with zero overlap!).
    2. `READ COMMITTED` EPQ: concurrent `UPDATE acct SET bal = bal + 10` (`100 -> 110 -> 120`, zero lost update!), concurrent `UPDATE` moving row out of `WHERE` (skipped), concurrent `DELETE` (skipped), concurrent `UPDATE` of indexed column followed by `DELETE` (tombstones the NEW index key, verified via `IndexScan`!), and `SELECT ... FOR UPDATE` refreshing updated value!
    3. `REPEATABLE READ` concurrent update (`40001`) on waiting `FOR UPDATE`, `UPDATE`, and `DELETE`.
    4. Deadlock detection (`40P01`) on concurrent AB-BA `UPDATE`/`FOR UPDATE` and dual `SHARE -> EXCLUSIVE` upgrade, verifying one session aborts with `40P01` and releases its failing statement's locks while the other commits cleanly!
    5. Savepoint `ROLLBACK TO` releasing post-savepoint row locks and downgrading `SHARE -> EXCLUSIVE` back to `SHARE`.
    6. `lock_timeout` (`55P03`) on both row locks and `Catalog::schema_lock_` DDL waits, plus transactional `SET [SESSION|LOCAL]` / `SHOW` / `RESET` / `RESET ALL`.
    7. `pg_catalog.pg_locks` JOIN `pg_catalog.pg_class` JOIN `pg_catalog.pg_stat_activity` showing `granted = true` holder and `granted = false` waiter live!

- [ ] **Step 2: Add SLT suite `tests/sqllogictest/suites/row_locks_for_update.test`**
  - Cover `READ ONLY` (`25006`), `GROUP BY`/`DISTINCT`/`UNION`/outer-join nullable side (`0A000`), missing `OF` (`42P01`), `NOWAIT` (`55P03`), `SKIP LOCKED` single-thread multi-connection job queue, `lock_timeout` GUC, `EXPLAIN`, and `pg_catalog.pg_locks`.

- [ ] **Step 3: Add live TCP E2E suite `tests/e2e/test_row_locks.py` (`ruff` clean)**
  - Real multi-connection `psycopg` tests for:
    1. `FOR UPDATE` blocking + `READ COMMITTED` `bal = bal + 10` lost-update prevention.
    2. `ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED` job queue across 3 connections.
    3. Live TCP AB-BA deadlock (`DeadlockDetected` / `40P01`).
    4. Live `lock_timeout` (`LockNotAvailable` / `55P03`) and `CancelRequest` (`conn.cancel()` -> `57014`) interrupting a blocked `FOR UPDATE` waiter.
    5. Live `pg_catalog.pg_locks JOIN pg_catalog.pg_stat_activity` showing holder + blocked waiter!
  - Run `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e`.

- [ ] **Step 4: Full Verification & Commit Task 5**
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - `ctest --test-dir build -L e2e --timeout 60 --output-on-failure` (`BypassSandbox: true`, 100% pass).
  - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (clean).
  - Commit (`BypassSandbox: true`): `test(txn,e2e): add Phase 2.1 row locking, EPQ, deadlock, and pg_locks test suites`.
