# Phase 2.1 Design: Row-Level Lock Manager, `SELECT ... FOR UPDATE / FOR SHARE`, `lock_timeout`, Deadlock Detection & `pg_locks`

**Date:** 2026-11-28  
**Status:** Draft (Builder-Checked — Pending User Approval)  
**Scope:** Introduce a zero-polling pessimistic row-level `LockManager` with immediate Wait-For-Graph deadlock detection (`40P01`), unified row locking across `SELECT ... FOR UPDATE / FOR NO KEY UPDATE / FOR SHARE / FOR KEY SHARE` (`NOWAIT` / `SKIP LOCKED`) and `UPDATE` / `DELETE`, post-lock `REPEATABLE READ` (`40001`) and single-table `READ COMMITTED` re-read/re-evaluation (mini-EvalPlanQual), statement-rollback & savepoint-scoped lock release, `lock_timeout` GUC (`55P03`) on both row and schema locks, and live `pg_catalog.pg_locks`.

---

## 1. Intent & Why

RockSQL currently relies purely on optimistic concurrency control (OCC) validated at `TxnManager::Commit()`. While simple, pure OCC has four major gaps compared to PostgreSQL in OLTP workloads:
1. **No explicit row locking (`SELECT ... FOR UPDATE / FOR SHARE`)**: Clients cannot serialize read-modify-write workflows, prevent concurrent modifications to read rows, or implement lock-free job queues with `FOR UPDATE SKIP LOCKED` / `NOWAIT`.
2. **Wasted work under hotspot contention**: Concurrent `UPDATE` / `DELETE` transactions on the same row run to completion and only fail at `COMMIT` with `40001`, causing retry storms on hot rows instead of queuing orderly behind the holder.
3. **No `READ COMMITTED` lost-update prevention on hot rows**: Under `READ COMMITTED`, two concurrent `UPDATE acct SET bal = bal + 10 WHERE id = 1` statements should serialize on the row lock and re-evaluate `SET` against the newly committed row (`100 -> 110 -> 120`), rather than aborting with `40001`.
4. **No `lock_timeout`, deadlock detection (`40P01`), or lock observability (`pg_locks`)**: Operators cannot bound lock wait durations or join `pg_locks` with `pg_stat_activity` to inspect blocking chains.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Zero-Polling Pessimistic Row-Level `LockManager` (`src/txn/lock_manager.{hpp,cpp}`)**:
  - Locks individual table rows keyed by their clustered MemComparable logical key (`KeyCodec::EncodeTableLogicalKey(table_id, pk_vals)`).
  - Supports two core compatibility modes (`RowLockMode::SHARE` and `RowLockMode::EXCLUSIVE`), mapping PostgreSQL's 4 SQL strengths cleanly:
    - `FOR UPDATE` & `FOR NO KEY UPDATE` (plus DML `UPDATE`/`DELETE`) -> `RowLockMode::EXCLUSIVE`
    - `FOR SHARE` & `FOR KEY SHARE` -> `RowLockMode::SHARE`
  - Supports re-entrant acquisition (same `txn_id` re-acquiring same or weaker mode is an immediate no-op) and atomic lock upgrade (`SHARE -> EXCLUSIVE`, waiting on other `SHARE` holders if present).
  - Supports all 3 PostgreSQL wait policies:
    - `LockWaitPolicy::BLOCK` (default): zero-polling event-driven `cv_.wait` / `cv_.wait_until(min(lock_deadline, stmt_deadline))` using Phase 1.3's `ScopedWaitCancelCallback` + `std::weak_ptr<State>` so `lock_timeout` (`55P03`), `statement_timeout` (`57014`), `CancelRequest` (`57014`), `pg_cancel_backend` (`57014`), `pg_terminate_backend` (`57P01`), and `PgServer::Stop()` ALL wake lock waiters instantaneously with 0% idle CPU.
    - `LockWaitPolicy::NOWAIT`: immediately fails with SQLSTATE `55P03` (`LOCK_NOT_AVAILABLE`) when any conflicting holder exists.
    - `LockWaitPolicy::SKIP_LOCKED`: immediately returns `LockAcquireOutcome::SKIPPED` without waiting or erroring when any conflicting holder exists.
- **Immediate Wait-For-Graph Deadlock Detection (`40P01`)**:
  - Tracks active wait edges `waiter_txn_id -> {blocking_holder_txn_ids}` inside `LockManager`.
  - Before a transaction sleeps on a lock (including `SHARE -> EXCLUSIVE` upgrade contention), runs cycle detection (DFS) from the conflicting holders looking for `waiter_txn_id`.
  - If a cycle exists, immediately aborts the wait without sleeping and returns SQLSTATE `40P01` (`DEADLOCK_DETECTED`: `"deadlock detected"`).
- **Statement-Rollback, Savepoint & Transaction Lifecycle Integration**:
  - `LockManager` maintains a per-transaction lock undo log (`undo_log`, `stmt_undo_mark`, `savepoint_undo_marks`) parallel to `TxnWriteBuffer`:
    - `BeginStatement` / `CommitStatement` advance `stmt_undo_mark = undo_log.size()`.
    - `RollbackStatement()` (when a multi-row statement fails mid-flight inside `IN_TXN` with `40P01`/`55P03`/`40001`/`23505`/`22012`) immediately undoes any row locks/upgrades acquired by that failing statement back to `stmt_undo_mark` and wakes waiters, while retaining locks from earlier committed statements in the same transaction.
    - `SAVEPOINT` records current `undo_log.size()`; `ROLLBACK TO SAVEPOINT` releases locks newly acquired after that savepoint and downgrades `SHARE -> EXCLUSIVE` upgrades back to `SHARE`, waking waiters immediately; `RELEASE SAVEPOINT` folds undo entries into the outer scope.
  - `TxnManager::Commit()` persists & publishes `global_ts_` **before** calling `LockManager::ReleaseAll(txn_id)` so every woken waiter immediately observes the newly committed version in RocksDB.
  - `TxnManager::Abort()` and `Transaction::~Transaction()` unconditionally call `LockManager::ReleaseAll(txn_id)`.
- **Unified Row Locking Across `SELECT ... FOR UPDATE / FOR SHARE` and `UPDATE` / `DELETE`**:
  - **Parser / Binder / Planner / Optimizer / Execution**:
    - Parse `LockingClause` (`FOR UPDATE`, `FOR NO KEY UPDATE`, `FOR SHARE`, `FOR KEY SHARE`, optional `OF tbl [, ...]`, optional `NOWAIT` / `SKIP LOCKED`).
    - Reject `FOR UPDATE / FOR SHARE` in `READ ONLY` transactions with `25006` (`READ_ONLY_SQL_TRANSACTION`), and reject with `0A000` when combined with `GROUP BY`, `HAVING`, `DISTINCT`, aggregates, `UNION`, or non-base-table targets (virtual tables, subqueries, table functions).
    - Introduce `LogicalLockRows` / `PhysicalLockRows` placed **above `Sort`/`Filter`** and **below `Top Projection`/`Limit`**.
    - Preserve PK columns (and for single-table `READ COMMITTED` EPQ re-read, referenced columns) through `ColumnPruning` so `PhysicalLockRows` can compute exact row keys and refresh rows.
    - **1-Row-Per-Push Streaming Under `LIMIT`**: When a `LIMIT` sits above `PhysicalLockRows`, `PhysicalLockRows` emits 1 locked row per `Execute()` call via `OperatorResult::HAVE_MORE_OUTPUT`, so `SELECT ... ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED` locks **strictly 1 row** instead of a full 1024-row chunk!
  - **Post-Lock Concurrency & Mini-EvalPlanQual (EPQ)**:
    - After acquiring a row lock on `K`, check the latest committed version in RocksDB (`latest_commit_ts`):
      - If `latest_commit_ts > txn->read_ts()` (row was updated/deleted after snapshot start):
        - Under **`REPEATABLE READ`**: immediately return SQLSTATE `40001` (`SERIALIZATION_FAILURE`: `"could not serialize access due to concurrent update"`).
        - Under **`READ COMMITTED`**:
          - If newest version is a tombstone (deleted): release the newly acquired lock (if not held before this statement) and skip the row.
          - If newest version is live (`fresh_row`): re-evaluate the statement's `WHERE` predicate (if any) on `fresh_row`; if false/NULL, release newly acquired lock and skip the row; if true, emit/re-compute `SET` assignments (for `UPDATE`) or index tombstones (for `DELETE`) from `fresh_row` and advance `txn`'s per-key `conflict_ts` to `latest_commit_ts` so `Commit()` succeeds cleanly with zero lost updates!
- **`lock_timeout` GUC (`55P03`)**:
  - Add `lock_timeout_ms` to `DbConfig` (`--lock-timeout-ms`, `ROCKSQL_LOCK_TIMEOUT_MS`, default `0`), `SessionGucs` (`SET [SESSION|LOCAL] lock_timeout = ...`, `SHOW lock_timeout`, `RESET lock_timeout`, `RESET ALL`), and `ExecContext`.
  - Enforced on BOTH row lock waits (`LockManager`) AND `Catalog::schema_lock_` waits (`SharedGate::Lock*Interruptible`), returning SQLSTATE `55P03` (`LOCK_NOT_AVAILABLE`: `"canceling statement due to lock timeout"`).
- **Live `pg_catalog.pg_locks` View**:
  - Register `pg_locks` in `VirtualCatalogRegistry` (`live_tables.cpp`) with 8 standard columns (`locktype`, `database`, `relation`, `transactionid`, `pid`, `mode`, `granted`, `waitstart`), backed by `LockManager::Snapshot()`.
  - Allow explicitly schema-qualified `pg_catalog.pg_locks` in `IsLockFreeAdminSelect` alongside `pg_catalog.pg_stat_activity`.

### Non-Goals
- Full 4-way PostgreSQL tuple lock matrix differentiating `FOR NO KEY UPDATE` vs `FOR UPDATE` on non-key columns (Phase 2.1 maps `FOR NO KEY UPDATE` -> `EXCLUSIVE` and `FOR KEY SHARE` -> `SHARE`, which is strictly safer/stronger and avoids spurious anomalies).
- Multi-table `READ COMMITTED` join EPQ re-evaluation across arbitrary N-way joins (Phase 2.1 supports full single-table EPQ re-read & `WHERE` re-check on `SELECT ... FOR UPDATE/SHARE`, `UPDATE`, and `DELETE`; for multi-table joins under `READ COMMITTED`, if a locked base row was modified concurrently while waiting, re-check the base row's liveness/update and if updated return `40001` cleanly or refresh single-table columns — see Section 4.4!).
- Predicate / gap locking for phantom prevention (belongs to Phase 2.2 `SERIALIZABLE` SSI).
- Table-level `LOCK TABLE ... IN ... MODE` DDL syntax.

### Anti-Goals
- Do **not** poll in `LockManager` wait loops — use zero-polling `cv.wait` / `cv.wait_until` with `ScopedWaitCancelCallback`.
- Do **not** nest `LockManager::State::mu` with `SessionActivity::mu_` or `TxnManager::commit_mutex_`.
- Do **not** release locks BEFORE `TxnManager::Commit()` publishes `global_ts_` (would cause woken waiters to miss the just-committed version!).
- Do **not** let `SELECT ... LIMIT 1 FOR UPDATE SKIP LOCKED` lock more than 1 row due to vectorized chunk batching.

---

## 3. Constraints

- C++20 with `-Wall -Wextra -Wpedantic`, zero compiler warnings across all targets.
- Preserve module dependency DAG (`common` <- `storage` / `txn` / `catalog` / `execution` / `function` <- `server`); zero circular includes.
- Preserve strict lock hierarchy: `Catalog::schema_lock_` -> `Catalog::cache_mu_` -> `{TxnManager::commit_mutex_, Catalog::seq_mu_}`; `LockManager::State::mu`, `ActiveTxnRegistry::mu`, and `SessionActivity::mu_` are strict leaf locks (never nested with each other!).
- Keep all unit, integration, and SLT suites (`ctest -LE e2e`) 100% sandbox-safe (no TCP `bind()`).
- Existing single-threaded tests that intentionally interleaved two uncommitted `UPDATE`s on the same row from one thread (`m2_txn_concurrency_test.cpp`, `logging_cli_test.cpp`, `txn_savepoint_readonly_test.cpp`, `txn_savepoint_readonly.test`) must be updated cleanly to reflect PostgreSQL pessimistic row locking (concurrent `std::thread` where blocking is tested, or sequential commit-then-update where `40001` is tested).

---

## 4. Detailed Design

### 4.1 New SQLSTATE Codes (`src/common/status.hpp`)

Add 2 standard PostgreSQL SQLSTATE codes:
- `DEADLOCK_DETECTED` -> `"40P01"` (`deadlock_detected`)
- `LOCK_NOT_AVAILABLE` -> `"55P03"` (`lock_not_available` — used by both `NOWAIT` and `lock_timeout` in PostgreSQL!)

### 4.2 Zero-Polling `LockManager` & Wait-For-Graph Deadlock Detection (`src/txn/lock_manager.{hpp,cpp}`)

1. **Types**:
   - `enum class RowLockMode : uint8_t { SHARE = 1, EXCLUSIVE = 2 };`
   - `enum class LockWaitPolicy : uint8_t { BLOCK = 0, NOWAIT = 1, SKIP_LOCKED = 2 };`
   - `enum class LockAcquireOutcome : uint8_t { ACQUIRED = 0, SKIPPED = 1 };`
   - `struct LockSnapshotEntry`: `{ uint32_t table_id; uint64_t txn_id; uint32_t session_pid; RowLockMode mode; bool granted; std::optional<int64_t> wait_start_pg_usecs; }`.
2. **Internal State (`std::shared_ptr<State> state_` for `std::weak_ptr<State>` cancel callbacks)**:
   - `std::mutex mu;`
   - `std::condition_variable cv;`
   - Per-row `LockBucket`:
     - `uint32_t table_id = 0;`
     - `std::unordered_map<uint64_t, RowLockMode> holders;` (`txn_id -> held mode`)
     - `struct WaitEntry { uint64_t txn_id; uint32_t session_pid; RowLockMode requested_mode; int64_t wait_start_pg_usecs; };`
     - `std::vector<WaitEntry> waiters;` (FIFO queue; also prevents writer starvation when an `EXCLUSIVE` waiter is queued ahead of incoming new `SHARE` requests from non-holders!)
   - `std::unordered_map<std::string, LockBucket> table_;` (keyed by clustered row `logical_key`)
   - Per-transaction tracking (`TxnLockState`):
     - `uint32_t session_pid = 0;`
     - `std::unordered_map<std::string, RowLockMode> held_locks;` (O(1) release on `Commit`/`Abort`)
     - `struct LockUndoEntry { std::string key; std::optional<RowLockMode> prev_mode; };` (records every newly acquired lock `prev_mode = nullopt` or `SHARE -> EXCLUSIVE` upgrade `prev_mode = SHARE` for savepoint rollback!)
     - `std::vector<LockUndoEntry> undo_log;`
     - `std::vector<size_t> savepoint_undo_marks;` (pushed on `Savepoint()`, rolled back on `RollbackToSavepoint()`, shrunk on `ReleaseSavepoint()`)
   - `std::unordered_map<uint64_t, TxnLockState> txns_;`
   - **Wait-For Graph (`wait_for_`)**:
     - `std::unordered_map<uint64_t, std::unordered_set<uint64_t>> wait_for_;` (`waiter_txn_id -> set of blocker txn_ids`).
     - Recomputed whenever a waiter begins waiting or wakes up to re-check blockers: blockers for `(waiter, key, requested_mode)` are all `holder_txn_id != waiter` in `bucket.holders` that conflict with `requested_mode`, PLUS any earlier queued conflicting waiter `w` ahead of `waiter` in `bucket.waiters` (catching wait-queue deadlocks too!).
     - `HasCycleLocked(uint64_t start_waiter, const std::unordered_set<uint64_t>& direct_blockers)`: iterative DFS over `wait_for_` starting from `direct_blockers`; returns `true` iff `start_waiter` is reachable -> immediate `40P01` (`DEADLOCK_DETECTED`)!
3. **Acquisition Flow (`LockManager::Acquire(uint64_t txn_id, uint32_t session_pid, uint32_t table_id, std::string_view logical_key, RowLockMode mode, LockWaitPolicy wait_policy, SessionActivity* activity, uint64_t lock_timeout_ms)`)**:
   - Fast path (already holds `>= mode`): return `LockAcquireOutcome::ACQUIRED` (no undo entry needed).
   - Check compatibility (`CanGrantLocked(bucket, txn_id, mode, is_head_or_upgrade)`):
     - If `mode == SHARE`: grantable iff no other `txn_id` holds `EXCLUSIVE`, AND (either `txn_id` already holds a lock OR no `EXCLUSIVE` waiter is queued ahead).
     - If `mode == EXCLUSIVE`: grantable iff `holders` is empty OR `holders.size() == 1 && holders.contains(txn_id)`.
   - If grantable immediately: insert/upgrade in `bucket.holders` and `txns_[txn_id]`, append `LockUndoEntry`, return `ACQUIRED`.
   - If not grantable:
     - If `wait_policy == NOWAIT`: return `Status::Error(SqlState::LOCK_NOT_AVAILABLE, "could not obtain lock on row")` (`55P03`).
     - If `wait_policy == SKIP_LOCKED`: return `LockAcquireOutcome::SKIPPED`.
     - If `wait_policy == BLOCK`:
       - Compute `lock_deadline_ns` (if `lock_timeout_ms > 0`: `NowSteadyNs() + lock_timeout_ms * 1'000'000LL`, else `0`).
       - Register `ScopedWaitCancelCallback` on `activity` BEFORE locking `state_->mu` (using `std::weak_ptr<State>(state_)` -> zero nested locks, zero lost wakeups!).
       - Under `state_->mu`: re-check `CanGrantLocked` -> if still blocked, compute `direct_blockers`, check `HasCycleLocked(txn_id, direct_blockers)` -> if cycle, return `40P01` immediately!
       - Add `WaitEntry` to `bucket.waiters` and edges to `wait_for_[txn_id]`.
       - Loop until `CanGrantLocked` OR cancelled/terminated OR `lock_timeout` expired:
         - Recompute `wait_for_[txn_id]` on wakeup (blockers may have changed, e.g., another holder upgraded — re-check `HasCycleLocked` so dynamic upgrade deadlocks are ALSO caught immediately!).
         - Compute effective `wait_deadline = min(lock_deadline_ns, activity->StatementDeadlineNs())` (ignoring `0`s).
         - Sleep via `state_->cv.wait(lk)` or `state_->cv.wait_until(lk, effective_deadline)`.
       - On exit (granted or error): remove `WaitEntry` from `bucket.waiters`, erase `wait_for_[txn_id]`, erase empty `LockBucket` if unused, and if exiting with error while an `EXCLUSIVE` waiter leaves, call `cv.notify_all()` after unlock so queued `SHARE` waiters are never starved!
       - **Error precedence on exit**: if `activity->CheckCancelled()` failed (`57P01` or `57014`), return that; if `lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns`, return `Status::Error(SqlState::LOCK_NOT_AVAILABLE, "canceling statement due to lock timeout")` (`55P03`)!
- **Statement, Savepoint & Release Methods**:
  - `CommitStatement(uint64_t txn_id)` -> sets `stmt_undo_mark = undo_log.size()`.
  - `RollbackStatement(uint64_t txn_id)` -> rolls back `undo_log` to `stmt_undo_mark`, removing/downgrading locks acquired during the failing statement, then calls `cv.notify_all()` outside `mu`.
  - `Savepoint(uint64_t txn_id)` -> pushes `undo_log.size()` onto `savepoint_undo_marks`.
  - `RollbackToSavepoint(uint64_t txn_id, size_t target_depth)` -> pops undo entries back to `savepoint_undo_marks[target_depth]` (keeping `savepoint_undo_marks[target_depth]` active, shrinking inner marks, updating `stmt_undo_mark = undo_log.size()`), removing/downgrading locks in `table_` & `held_locks`, then calls `cv.notify_all()` outside `mu`!
  - `ReleaseSavepoint(uint64_t txn_id, size_t target_depth)` -> shrinks `savepoint_undo_marks` to `target_depth` without releasing any locks!
  - `RollbackUncommittedLock(uint64_t txn_id, std::string_view logical_key)` (helper for EPQ skip: if the very last undo entry in `undo_log` above `stmt_undo_mark` is for `logical_key`, undo it cleanly!).
  - `ReleaseAll(uint64_t txn_id)` -> removes all `held_locks` from `table_` (erasing empty buckets), erases `txns_[txn_id]` and `wait_for_[txn_id]`, then calls `cv.notify_all()` outside `mu`!

### 4.3 `SharedGate` `lock_timeout` Support (`src/common/shared_gate.hpp`, `src/catalog/catalog.{hpp,cpp}`)

- Extend `SharedGate::LockSharedInterruptible(SessionActivity* activity, uint64_t lock_timeout_ms = 0)` and `LockExclusiveInterruptible(SessionActivity* activity, uint64_t lock_timeout_ms = 0)`:
  - Compute `lock_deadline_ns = (lock_timeout_ms > 0) ? SaturatedAdd(NowSteadyNs(), lock_timeout_ms * 1'000'000LL) : 0`.
  - Compute effective `wait_deadline = min(lock_deadline_ns, activity->StatementDeadlineNs())` (ignoring `0`s).
  - If `lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns` (and not already cancelled/terminated by `activity`), return `Status::Error(SqlState::LOCK_NOT_AVAILABLE, "canceling statement due to lock timeout")` (`55P03`)!
- Pass `gucs_.effective.lock_timeout_ms` from `Session` into `Catalog::TryAcquireSchemaSharedLock(activity_.get(), gucs_.effective.lock_timeout_ms)` and `TryAcquireSchemaExclusiveLock(...)`.

### 4.4 `Transaction` & `TxnManager` Integration (`src/txn/txn.hpp`, `src/txn/txn_manager.{hpp,cpp}`, `src/txn/txn_write_buffer.{hpp,cpp}`)

- `Database` owns `std::unique_ptr<LockManager> lock_manager_;` (declared BEFORE `txn_manager_` and `catalog_`), passed into `TxnManager` (or owned by `TxnManager` and exposed via `TxnManager::lock_manager()` — owning `std::shared_ptr<LockManager>` inside `TxnManager` and sharing it with `Transaction` is EVEN SAFER because `Transaction::~Transaction()` can call `lock_manager_->ReleaseAll(txn_id_)` even if `Transaction` outlives `TxnManager` in unit tests! And `Database::Open` calls `catalog->SetLockManager(txn_manager->lock_manager())`!).
- Add methods on `Transaction`:
  - `[[nodiscard]] Result<LockAcquireOutcome> AcquireRowLock(std::string_view logical_key, uint32_t table_id, RowLockMode mode, LockWaitPolicy wait_policy, SessionActivity* activity = nullptr, uint64_t lock_timeout_ms = 0);`
  - `void ReleaseLastRowLockIfNew(std::string_view logical_key);` (used when EPQ skips a concurrently deleted/filter-failed row).
  - `struct LatestCommittedRow { bool exists = false; bool is_tombstone = false; uint64_t commit_ts = 0; std::string value; };`
  - `[[nodiscard]] Result<LatestCommittedRow> GetLatestCommittedRow(std::string_view logical_key) const;` (seeks `KeyCodec::EncodeMvccKey(logical_key, UINT64_MAX)` on `cf_data` to inspect the newest committed RocksDB version regardless of `read_ts_`).
  - `[[nodiscard]] bool HasLocalWrite(std::string_view logical_key) const;` (checks `write_buffer_.FindCommitted(logical_key) != nullptr` — if this txn already modified the row earlier in the same txn, we already hold its `EXCLUSIVE` lock and no concurrent txn could have modified it since!).
  - `void RecordReadCommittedConflictTs(std::string_view logical_key, uint64_t conflict_ts);` (stores per-key floor `conflict_ts` in `TxnWriteBuffer` so `CommitStatement()` uses `std::max(stmt_read_ts, recorded_floor)` for that key!).
- Statement & Savepoint lifecycle in `Transaction`:
  - `CommitStatement()`: calls `write_buffer_.CommitStatement(...)` AND `lock_manager_->CommitStatement(txn_id_)`.
  - `RollbackStatement()`: calls `write_buffer_.RollbackStatement()` AND `lock_manager_->RollbackStatement(txn_id_)`.
  - `Savepoint(name)`: calls `write_buffer_.Savepoint(name)` AND `lock_manager_->Savepoint(txn_id_)`.
  - `RollbackToSavepoint(name)`: finds `idx = FindSavepointIndex(name)`, calls `write_buffer_.RollbackToSavepoint(name)` AND `lock_manager_->RollbackToSavepoint(txn_id_, *idx)`.
  - `ReleaseSavepoint(name)`: finds `idx`, calls `write_buffer_.ReleaseSavepoint(name)` AND `lock_manager_->ReleaseSavepoint(txn_id_, *idx)`.
- Commit & Abort in `TxnManager` & `~Transaction`:
  - `TxnManager::Commit()` (both read-only and read-write paths): on read-write path, persist `WriteBatch` and store `global_ts_.store(commit_ts, release)` **FIRST**, then call `lock_manager_->ReleaseAll(txn->txn_id_)` (and `registry_->OnCommit(...)`), so woken waiters ALWAYS observe `commit_ts` in RocksDB! On read-only fast path (e.g. `SELECT ... FOR UPDATE` with no writes), call `lock_manager_->ReleaseAll(txn->txn_id_)` on `Commit`!
  - `TxnManager::Abort()` & `Transaction::~Transaction()`: call `lock_manager_->ReleaseAll(txn_id_)` before unregistering!

### 4.5 Parser, Binder, Planner, Optimizer & Execution for `SELECT ... FOR UPDATE / FOR SHARE`

1. **Parser (`src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`)**:
   - Add `struct LockingClause { RowLockMode mode; LockWaitPolicy wait_policy; std::vector<std::string> locked_rels; };` on `ast::SelectStmt` (`std::vector<LockingClause> locking_clauses;`).
   - Add `bool allow_locking_clause = true` parameter to `ParseSelectStmtNode`:
     - Top-level `SELECT` passes `allow_locking_clause = true` (unless `set_op != NONE`, in which case both `UNION` branches and outer `UNION` reject any `locking_clause` with `0A000`).
     - **All non-top-level `SelectStmt` contexts** (`WITH` CTEs, `FROM (...)` derived tables, `SubLink` expression subqueries, `INSERT ... SELECT`, and `UNION` branches) pass `allow_locking_clause = false` and reject any `locking_clause` immediately with `0A000` (`FEATURE_NOT_SUPPORTED`).
   - Parse `stmt.locking_clause` (`LCS_FORUPDATE` / `LCS_FORNOKEYUPDATE` -> `EXCLUSIVE`, `LCS_FORSHARE` / `LCS_FORKEYSHARE` -> `SHARE`; `LockWaitBlock` -> `BLOCK`, `LockWaitError` -> `NOWAIT`, `LockWaitSkip` -> `SKIP_LOCKED`; extract `locked_rels` lowercase table/alias names from `RangeVar` list).
2. **Binder (`src/binder/bound_stmt.hpp`, `src/binder/bind_select.cpp`)**:
   - Add `struct BoundRowLockTarget { std::shared_ptr<const TableCatalogEntry> table; uint32_t col_offset = 0; RowLockMode mode; LockWaitPolicy wait_policy; };` and `std::vector<BoundRowLockTarget> row_locks;` on `BoundSelect`.
   - Validate in `BindSelect`:
     - If `!stmt.locking_clauses.empty()`:
       - Reject if `has_group_by || has_aggregates || has_having || is_distinct || set_op != NONE` with `0A000` (`"FOR UPDATE/SHARE is not allowed with GROUP BY, HAVING, DISTINCT, aggregates, or UNION"`).
       - Reject if no `FROM` clause (`from_ref == nullptr`) with `0A000`.
       - Walk `from_ref` tracking whether each `BoundBaseTableRef` lies on the **nullable side of an outer join** (`LEFT` -> right subtree nullable; `RIGHT` -> left subtree nullable; `FULL` -> both subtrees nullable). Reject locking any nullable-side table with `0A000` (`"FOR UPDATE/SHARE cannot be applied to the nullable side of an outer join"`, matching PostgreSQL!).
       - Resolve `locked_rels` against all base tables in `from_ref`:
         - If `locked_rels` is empty: lock ALL `BoundBaseTableRef`s in `from_ref` (reject with `0A000` if any non-base-table like `VIRTUAL_TABLE`/`SUBQUERY`/`TABLE_FUNC` is present, or if any base table is on the nullable side of an outer join).
         - If `locked_rels` is non-empty: resolve each name against base table alias/name in `from_ref` (missing name -> `42P01` `UNDEFINED_TABLE`; non-base-table or nullable outer-join side -> `0A000`; locking ONLY the non-nullable side of a `LEFT JOIN` via `OF left_tbl` is allowed!).
         - If multiple `locking_clauses` target the same table, take the stronger `RowLockMode` (`EXCLUSIVE` > `SHARE`) and strictest wait policy.
     - Note: in `Session::CheckReadOnlyReject`, reject `SELECT` with `!sel.locking_clauses.empty()` in `READ_ONLY` mode with `25006` (`READ_ONLY_SQL_TRANSACTION`: `"cannot execute SELECT FOR UPDATE/SHARE in a read-only transaction"`).
3. **Planner & Optimizer (`logical_plan.hpp`, `physical_plan.hpp`, `logical_planner.cpp`, `physical_planner.cpp`, `explain.cpp`, `column_pruning.cpp`, `predicate_pushdown.cpp`, `index_selection.cpp`, `cost_model.cpp`)**:
   - Add `LogicalPlanKind::LOCK_ROWS` (`LogicalLockRows`) & `PhysicalPlanKind::LOCK_ROWS` (`PhysicalLockRowsNode`):
     - Carries `std::vector<RowLockPlanTarget> targets` (`table`, `pk_col_positions` in child schema, `mode`, `wait_policy`), `bool single_base_table_epq` (`true` **ONLY** when `BoundSelect::from_ref->kind == BoundTableRefKind::BASE_TABLE`, never on joins even with `OF <single_table>`!), and when `single_base_table_epq == true`: `base_col_positions` mapping child schema positions -> table column indices AND optional cloned `epq_filter_predicate` bound in full-table coordinates so `PhysicalLockRows` can re-check `WHERE` and refresh output columns from `fresh_row`!
     - Carries `bool single_row_streaming = false;` (set `true` whenever `LIMIT` is present above `LockRows`!).
   - Plan shape for `SELECT ... FOR UPDATE`:
     - `Scan/Join -> [Filter(WHERE)] -> [Sort] -> LogicalLockRows -> Top Projection -> [Limit]`
     - In `ColumnPruning`: `LogicalLockRows` marks all `targets[i].pk_col_positions` (and any `base_col_positions`) in `needed_positions` before recursing into its child, then remaps those positions via `old_to_new`!
     - In `PredicatePushdown` / `IndexSelection` / `CostModel` / `Explain`: handle `LOCK_ROWS` transparently (`LockRows (mode=FOR UPDATE[ NOWAIT| SKIP LOCKED])` in `EXPLAIN`!).
4. **`PhysicalLockRows` Operator (`src/execution/operators/lock_rows.cpp`, `src/execution/pipeline.cpp`)**:
   - Stateful `PhysicalOperator` supporting `HAVE_MORE_OUTPUT` (tracks `input_cursor_`).
   - For each candidate input row:
     - Check `exec_ctx_->CheckCancelled()`.
     - For each target table in `targets_`:
       - Extract PK values from `input` using `pk_col_positions`, encode `logical_key`.
       - Call `txn_->AcquireRowLock(logical_key, table->table_id, mode, wait_policy, activity, lock_timeout_ms)`.
       - If `SKIPPED` (`SKIP LOCKED`): skip this row (rolling back any locks acquired on earlier join tables for this same row via `ReleaseLastRowLockIfNew`!).
       - If `!txn_->HasLocalWrite(logical_key)`: call `txn_->GetLatestCommittedRow(logical_key)`:
         - If `latest.exists && latest.commit_ts > txn_->read_ts()` (concurrently modified after snapshot!):
           - If `REPEATABLE READ`: return `SqlState::SERIALIZATION_FAILURE` (`40001`).
           - If `READ COMMITTED`:
             - If `latest.is_tombstone`: release newly acquired lock(s) for this row and skip row!
             - If `single_base_table_epq_ == true`: decode `fresh_row`, re-evaluate `epq_filter_predicate_` on `fresh_row` (if false/NULL -> release newly acquired lock and skip row!), overwrite output columns for this row from `fresh_row`, and record `txn_->RecordReadCommittedConflictTs(logical_key, latest.commit_ts)`!
             - If `single_base_table_epq_ == false` (any `JOIN`, including `OF <single_table>` on a join): return `40001` cleanly (documented Non-Goal: multi-table join EPQ deferred; single-table EPQ is 100% complete!).
     - Emit the surviving row into `output`!
     - If `single_row_streaming_ == true` (i.e. `LIMIT` sits above `LockRows`): return `OperatorResult::HAVE_MORE_OUTPUT` immediately after emitting **1 row** so `PhysicalLimit` stops locking as soon as `LIMIT N` is satisfied!
5. **`PhysicalUpdate` & `PhysicalDelete` Pessimistic Row Locking + Single-Table EPQ (`src/execution/operators/update.cpp`, `src/execution/operators/delete.cpp`)**:
   - Pass optional cloned `where_predicate_` (bound in full-table column indices `[0..ncols-1]`) from `BoundUpdate` / `BoundDelete` through `LogicalUpdate`/`PhysicalUpdateNode` and `LogicalDelete`/`PhysicalDeleteNode` into `PhysicalUpdate` and `PhysicalDelete`!
   - In `PhysicalUpdate::Consume` & `PhysicalDelete::Consume`:
     - Before buffering any write, acquire `EXCLUSIVE` lock on `old_pk_key` via `txn_->AcquireRowLock(..., LockWaitPolicy::BLOCK, exec_ctx_->activity, exec_ctx_->lock_timeout_ms)`!
     - Check `GetLatestCommittedRow(old_pk_key)` (when `!txn_->HasLocalWrite(old_pk_key)`):
       - `latest.commit_ts > txn_->read_ts()`:
         - `REPEATABLE READ` -> return `40001` immediately!
         - `READ COMMITTED` -> if tombstone, release newly acquired lock and skip row; else decode `fresh_row`, re-evaluate `where_predicate_` on `fresh_row` (if false/NULL -> release lock & skip row!), re-evaluate `SET` assignments on `fresh_row` (for `UPDATE`), check `NOT NULL`, record `txn_->RecordReadCommittedConflictTs(old_pk_key, latest.commit_ts)` (and for index keys derived from `fresh_row`), and buffer writes using `fresh_row`!
   - **Changed-PK handling in `PhysicalUpdate::Finalize()` (`new_pk_key != old_pk_key`)**:
     - Acquire `EXCLUSIVE` lock on `new_pk_key` via `txn_->AcquireRowLock(...)` to serialize concurrent writers targeting the same destination PK (with full deadlock/timeout support).
     - Leave `new_pk_key` duplicate-key validation to the existing `txn_->Get(new_pk_key)` check + `TxnManager::Commit()`'s `WriteIntent::INSERT` check (preserving `23505` on concurrent `INSERT` and allowing re-insertion over a concurrently deleted tombstone — keeping `tests/integration/m2_dml_index_test.cpp` 100% consistent and unchanged!).
   - Note on `PhysicalUpdate`: evaluate `SET` expressions on the original `chunk` fast-path when no row needed EPQ refresh, and re-evaluate on a 1-row `DataChunk` ONLY for rows that actually experienced a concurrent `READ COMMITTED` update while waiting (zero overhead in the uncontended case!).

### 4.6 `lock_timeout` GUC & Live `pg_catalog.pg_locks`

1. **`lock_timeout` GUC**:
   - `DbConfig::lock_timeout_ms = 0`, `--lock-timeout-ms` (`ROCKSQL_LOCK_TIMEOUT_MS`, `[0, kMaxPgTimeoutMs]`).
   - `SessionGucs::lock_timeout_ms` integrated into `SET [SESSION|LOCAL] lock_timeout`, `SHOW lock_timeout`, `RESET lock_timeout`, `RESET ALL`, savepoints, and `ExecContext::lock_timeout_ms`.
   - `Session` passes `gucs_.effective.lock_timeout_ms` to `Catalog::TryAcquireSchema*Lock` AND `ExecContext::lock_timeout_ms`.
2. **`pg_catalog.pg_locks` (`src/catalog/pg_catalog/live_tables.cpp`, `src/server/session.cpp`)**:
   - Exposes active & waiting row locks from `LockManager::Snapshot()` only (`Catalog::schema_lock_` is not tracked in `pg_locks` in Phase 2.1).
   - 8 standard columns:
     1. `locktype` (`TEXT`: `"tuple"`)
     2. `database` (`INT8`: `16384`, matching `pg_stat_activity.datid`)
     3. `relation` (`INT8`: `PgTableOid(table_id)` = `16384 + table_id`, matching `pg_class.oid` and `'t'::regclass`)
     4. `transactionid` (`INT8`: `txn_id`)
     5. `pid` (`INT4`: owner session `pid`, `NULL` if `0`)
     6. `mode` (`TEXT`: `"ShareLock"` / `"ExclusiveLock"`)
     7. `granted` (`BOOLEAN`)
     8. `waitstart` (`TIMESTAMP`: `NULL` when granted, PG 2000-epoch timestamp when waiting)
   - Allow explicitly schema-qualified `pg_catalog.pg_locks` in `Session::IsLockFreeAdminSelect` alongside `pg_catalog.pg_stat_activity`.

---

## 5. What Is Left to the Builder

- Exact helper factoring for single-row `DataChunk` EPQ predicate/assignment re-evaluation shared between `lock_rows.cpp`, `update.cpp`, and `delete.cpp`.
- Exact adjustments to the 4 pre-existing single-threaded `40001` tests (`logging_cli_test.cpp`, `m2_txn_concurrency_test.cpp`, `txn_savepoint_readonly_test.cpp`, `txn_savepoint_readonly.test`) to match PostgreSQL pessimistic row locking semantics.
- Exact `EXPLAIN` formatting string for `LockRows`.

---

## 6. Verification Plan

1. **Unit Tests (`tests/unit/lock_manager_test.cpp`)**:
   - `SHARE`/`SHARE` coexistence, `SHARE`/`EXCLUSIVE` and `EXCLUSIVE`/`EXCLUSIVE` blocking, re-entrancy, `SHARE -> EXCLUSIVE` upgrade (solo & contended).
   - `NOWAIT` (`55P03`) and `SKIP_LOCKED` (`SKIPPED`).
   - Immediate Wait-For-Graph deadlock detection (`40P01`): 2-txn cycle, 3-txn cycle, and dual `SHARE -> EXCLUSIVE` upgrade deadlock!
   - Zero-polling `lock_timeout` (`55P03`), `statement_timeout` (`57014`), `RequestCancel` (`57014`), `RequestTerminate` (`57P01`), and cancelled `EXCLUSIVE` waiter unblocking queued `SHARE` waiters without starvation.
   - Savepoint `ROLLBACK TO` releasing post-savepoint locks & reverting `SHARE -> EXCLUSIVE` upgrades back to `SHARE`, while `RELEASE SAVEPOINT` retains locks.
   - `SharedGate` `lock_timeout` (`55P03`) unit test.
2. **Integration Tests (`tests/integration/row_locks_deadlock_test.cpp`)**:
   - `SELECT ... FOR UPDATE` / `FOR SHARE` / `FOR NO KEY UPDATE` / `FOR KEY SHARE` (`NOWAIT` / `SKIP LOCKED` / `OF tbl`) across `SeqScan`, `IndexScan`, `Sort`, `LIMIT`, and `JOIN`.
   - **`LIMIT 1 FOR UPDATE SKIP LOCKED` Job Queue Test**: 3 concurrent sessions claiming 3 distinct jobs from a 3-row table with zero overlap and zero blocking!
   - **`READ COMMITTED` Lost-Update Prevention (EPQ)**: Concurrent `UPDATE acct SET bal = bal + 10 WHERE id = 1` produces `100 -> 110 -> 120`; concurrent `UPDATE` moving a row out of `WHERE` causes waiting `UPDATE`/`DELETE`/`FOR UPDATE` to skip cleanly; concurrent `DELETE` causes waiting `FOR UPDATE`/`UPDATE`/`DELETE` to skip cleanly; concurrent `UPDATE` changing an indexed column followed by `DELETE` tombstones the NEW index key!
   - **`REPEATABLE READ` Concurrent Update (`40001`)**: Waiting `FOR UPDATE`, `UPDATE`, and `DELETE` immediately return `40001` when holder commits!
   - **Deadlock Detection (`40P01`)**: Concurrent `UPDATE`/`FOR UPDATE` AB-BA cycle raises `40P01` on one session while the other commits cleanly!
   - **`lock_timeout` (`55P03`)**: Both row-lock `lock_timeout` and DDL `schema_lock_` `lock_timeout`, plus `SET [SESSION|LOCAL]` / `SHOW` / `RESET` / `RESET ALL` transactional rollback.
   - **`pg_catalog.pg_locks`**: Live inspection of `granted = true` holder and `granted = false` waiter joined with `pg_catalog.pg_stat_activity`!
3. **SLT Suite (`tests/sqllogictest/suites/row_locks_for_update.test`)**:
   - Syntax/planner/error validation (`READ ONLY` `25006`, `GROUP BY`/`DISTINCT`/`UNION` `0A000`, `OF missing` `42P01`), `NOWAIT` (`55P03`), `SKIP LOCKED` single-thread multi-connection job-queue test, `lock_timeout` GUC, `EXPLAIN`, and `pg_catalog.pg_locks`.
4. **Live TCP E2E Suite (`tests/e2e/test_row_locks.py`, `ruff` clean)**:
   - Real multi-connection `psycopg` `FOR UPDATE` blocking + `READ COMMITTED` `bal = bal + 10` lost-update prevention, `FOR UPDATE SKIP LOCKED` job queue, live `40P01` deadlock detection, `lock_timeout` (`55P03`), `CancelRequest` interrupting a blocked `FOR UPDATE` waiter (`57014`), and `pg_locks JOIN pg_stat_activity`!
5. **Full Regression**:
   - `cmake --build build` (0 warnings under `-Wall -Wextra -Wpedantic`).
   - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (100% pass).
   - `ctest --test-dir build -L e2e --timeout 60 --output-on-failure` (100% pass).
   - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (clean).
