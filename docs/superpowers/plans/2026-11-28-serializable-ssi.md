# Phase 2.2: `SERIALIZABLE` Isolation Level (SSI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement PostgreSQL-compatible `SERIALIZABLE` isolation level using Serializable Snapshot Isolation (SSI) with byte-range `SIRead` predicate locks, `rw-antidependency` dangerous-structure detection (`40001`), zero-polling `READ ONLY DEFERRABLE` safe snapshots, and live `SIReadLock` observability in `pg_catalog.pg_locks`.

**Architecture:** A new `SsiManager` owned via `std::shared_ptr` by `TxnManager` tracks active and recently committed `SERIALIZABLE` transactions, recording point and half-open `[start_key, end_key)` byte-range `SIRead` locks directly from RockSQL's universal MVCC read funnel (`Transaction::Get` and `Transaction::ScanRange`) with per-table escalation at 256 locks. On reads and inside `TxnManager::Commit()`'s `commit_mutex_` (two-phase validate before RocksDB `WriteBatch`, publish `global_ts_` then finalize before releasing row locks), `SsiManager` detects all dangerous structures (`T1 --rw--> T2 --rw--> T3`, including 2-txn Write Skew and 3-txn Read-Only Anomalies) and prunes committed records once no active `SERIALIZABLE` transaction overlaps them.

**Tech Stack:** C++20, RocksDB 11.8.1, `libpg-query`, GoogleTest, SQLLogicTest, Python `pytest` + `psycopg3` + `ruff`.

**Spec:** `docs/superpowers/specs/2026-11-28-serializable-ssi-design.md`

## Global Constraints

- **Direct execution on `main`**; clean git commits after each task.
- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic` across all CMake targets.
- **Code style**: clear logical blank lines separating logical blocks/phases AND detailed educational comments explaining *why* (especially lock ordering, dangerous-structure proofs, retention watermarks, and safe-snapshot invariants).
- **Zero polling**: `READ ONLY DEFERRABLE` waiting uses `SsiManager::State::cv` + `ScopedWaitCancelCallback` (never `sleep_for` loops).
- **Strict lock hierarchy (DAG — zero nesting cycles)**:
  `Catalog::schema_lock_` -> `TxnManager::commit_mutex_` -> `SsiManager::State::mu` -> `ActiveTxnRegistry::mu` (leaf); `LockManager::State::mu` never nested with `SsiManager::State::mu` or `SessionActivity::mu_` (leaf).
- **Zero SSI overhead for non-`SERIALIZABLE` transactions**: `READ COMMITTED` and `REPEATABLE READ` never invoke `SsiManager`.
- **Savepoint & statement rollback**: SIRead locks are NEVER released on `RollbackStatement()` or `RollbackToSavepoint()`.
- **Exact error SQLSTATEs**: `40001` (`SqlState::SERIALIZATION_FAILURE`), `57014` (`SqlState::QUERY_CANCELED`), `57P01` (`SqlState::ADMIN_SHUTDOWN`), `0A000` (`SqlState::FEATURE_NOT_SUPPORTED` for `READ UNCOMMITTED`).
- **Sandbox execution rules**: run `cmake --build build`, `ctest -L e2e`, and `git add`/`git commit` standalone with `BypassSandbox: true`; run `ctest -LE e2e` and `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` inside sandbox (`BypassSandbox: false`).

## Review Focus

1. **Commit/Begin race on `global_ts_` vs `FinalizeCommit`:** `global_ts_.store(commit_ts, release)` MUST precede `FinalizeCommit`, and `Begin(SERIALIZABLE)` / `SetTransactionCharacteristics` entering `SERIALIZABLE` MUST sample `global_ts_` under `SsiManager::State::mu -> ActiveTxnRegistry::mu` (tested in Task 1 & Task 2).
2. **Pre-query `READ ONLY -> READ WRITE` switch in `SERIALIZABLE`:** Switching `READ_ONLY -> READ_WRITE` before the first query MUST refresh `read_ts_` under `SsiManager::State::mu -> ActiveTxnRegistry::mu` so a transaction skipped by a `DEFERRABLE` reader's `wait_set` cannot carry a stale `read_ts < S`, while `REPEATABLE_READ` keeps existing `txn_m1_test.cpp` behavior (tested in Task 2).
3. **`DEFERRABLE` wait retry when a waited-on RW txn commits with an unsafe outgoing conflict:** `AcquireSafeSnapshot` must retry with a new `S` rather than erroneously marking `safe_snapshot_exempt = true` (tested in Task 1 & Task 4).
4. **Lock-free admin queries under `SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE`:** `SELECT * FROM pg_catalog.pg_locks` / `pg_stat_activity` (`IsLockFreeAdminSelect`) MUST skip `EnsureSafeSnapshot()` so operators can inspect/cancel active sessions without blocking behind RW `SERIALIZABLE` transactions (tested in Task 3 & Task 4).
5. **Failed `ValidateCommit` (`40001`) must not pollute peer `SsiTxn` conflict edges or doom peers:** Two-phase check-then-apply ensures a rejected commit leaves zero mutated edges on surviving peers (tested in Task 1).

---

### Task 1: Core `SsiManager`, `IsolationLevel::SERIALIZABLE`, `TxnCharacteristics::deferrable`, & Unit Tests

**Files:**
- Modify: `src/txn/txn_write_buffer.hpp:40-66`
- Create: `src/txn/ssi_manager.hpp`
- Create: `src/txn/ssi_manager.cpp`
- Modify: `CMakeLists.txt` (add `src/txn/ssi_manager.cpp` to `rocksql_core`; add `tests/unit/ssi_manager_test.cpp` to `rocksql_unit_tests`)
- Create: `tests/unit/ssi_manager_test.cpp`

**Interfaces:**
- Consumes: `Status` / `SqlState` (`src/common/status.hpp`), `SessionActivity` / `ScopedWaitCancelCallback` (`src/common/session_activity.hpp`), `KeyCodec::kTablePrefix` / `kIndexPrefix` / `EncodeTablePrefix` / `PrefixUpperBound` (`src/storage/key_codec.hpp`).
- Produces:
  - `IsolationLevel::SERIALIZABLE`, `TxnCharacteristics::deferrable = false` (`src/txn/txn_write_buffer.hpp`).
  - `struct SsiLockSnapshotEntry { uint64_t txn_id; uint32_t session_pid; uint32_t table_id; bool is_tuple_granularity; };`
  - `struct SsiPreparedCommit { std::vector<uint64_t> new_in_conflicts; std::vector<uint64_t> txns_to_doom; };`
  - `class SsiManager`:
    - `explicit SsiManager(size_t max_pred_locks_per_table = 256);`
    - `static uint32_t DecodeKeyTableId(std::string_view logical_key) noexcept;`
    - `void RegisterTxn(uint64_t txn_id, uint32_t session_pid, uint64_t read_ts, bool declared_read_only, bool deferrable);`
    - `void RegisterTxnWithSnapshot(uint64_t txn_id, uint32_t session_pid, bool declared_read_only, bool deferrable, const std::function<uint64_t()>& sample_read_ts_fn);` (runs `sample_read_ts_fn()` strictly while holding `state_->mu` to enforce atomic `state_->mu -> registry_->mu` registration)
    - `void UpdateTxnModes(uint64_t txn_id, bool declared_read_only, bool deferrable, const std::function<uint64_t()>* refresh_read_ts_fn = nullptr);` (runs optional `refresh_read_ts_fn()` strictly under `state_->mu` for `READ_ONLY -> READ_WRITE` upgrade; notifies `cv` when transitioning `READ_WRITE -> READ_ONLY`)
    - `[[nodiscard]] Status OnReadPoint(uint64_t txn_id, std::string_view logical_key);`
    - `[[nodiscard]] Status OnReadRange(uint64_t txn_id, std::string_view start_key, std::string_view end_key);`
    - `[[nodiscard]] Status OnReadOnlyCommit(uint64_t txn_id, uint64_t current_global_ts);`
    - `[[nodiscard]] Status ValidateCommit(uint64_t txn_id, uint64_t candidate_commit_ts, const std::unordered_map<uint32_t, std::vector<std::string>>& written_keys_by_table, SsiPreparedCommit* prepared);`
    - `void FinalizeCommit(uint64_t txn_id, uint64_t commit_ts, std::unordered_map<uint32_t, std::vector<std::string>> written_keys_by_table, const SsiPreparedCommit& prepared);`
    - `void OnAbort(uint64_t txn_id);`
    - `[[nodiscard]] Status AcquireSafeSnapshot(uint64_t txn_id, SessionActivity* activity, const std::function<uint64_t()>& pin_snapshot_fn);` (samples & pins `S` via `pin_snapshot_fn()` under `state_->mu`, waits zero-polling on `state_->cv`, retries if any waited-on RW txn committed with `min_committed_out_ts <= S`, marks exempt & removes `txn_id` when safe)
    - `[[nodiscard]] std::vector<SsiLockSnapshotEntry> Snapshot() const;`
    - `[[nodiscard]] size_t TrackedTxnCount() const;` (for unit tests verifying pruning back to `0`)

- [ ] **Step 1: Extend `IsolationLevel` & `TxnCharacteristics` in `src/txn/txn_write_buffer.hpp` and create `src/txn/ssi_manager.hpp` + `src/txn/ssi_manager.cpp`**
  - Implement all `SsiManager` methods per Spec Section 4.2 & 4.3, with `struct State` held via `std::shared_ptr<State>`, per-table escalation at `max_pred_locks_per_table_`, `IsFullTablePrefixRange` fast path, Patterns A/B/C with read-only `read_ts < t3_commit_ts` skip, pure two-phase `ValidateCommit` -> `FinalizeCommit`, `CleanupCommittedLocked`, zero-polling `AcquireSafeSnapshot` with `ScopedWaitCancelCallback`, and `Snapshot()` (1 row per held point/range lock, 1 row per escalated table lock, `pid = 0` for post-commit retained txns, skipping `table_id == 0`).
  - Register `src/txn/ssi_manager.cpp` in `CMakeLists.txt` under `rocksql_core`.

- [ ] **Step 2: Write comprehensive unit tests in `tests/unit/ssi_manager_test.cpp` and register in `CMakeLists.txt`**
  - Cover:
    1. Point/range SIRead matching, empty-lookup phantom detection, disjoint-key non-conflict, `IsFullTablePrefixRange` table lock, and escalation (`max_pred_locks_per_table = 4` collapsing 4 tuple entries into 1 relation entry in `Snapshot()`).
    2. 2-txn Write Skew (both commit orders) -> first commits, second fails `ValidateCommit` with `40001` without polluting peer edges (Review Focus #5).
    3. 3-txn cycles across commit orderings (Pattern A pivot-last, Pattern B read-after-two-commits immediate `40001`, Pattern C pivot-first committing `T2` -> `T3` dooming active `T1` OR aborting `T3` when `T1` already committed).
    4. 3-txn Read-Only Anomaly (both `T_ro` commits first -> `T2` aborts `40001`, and `T2` commits first -> `T_ro` aborts `40001`), PLUS negative test proving read-only txn with `T_ro.read_ts < T3.commit_ts` does NOT falsely trigger `40001`.
    5. Post-commit retention while overlapping active `SERIALIZABLE` txn exists, followed by automatic pruning (`TrackedTxnCount() == 0` and `Snapshot().empty()`) once all active `SERIALIZABLE` txns finish.
    6. Zero-polling `AcquireSafeSnapshot`: blocks behind active RW txn until commit/abort, retries when waited-on RW txn commits with `min_committed_out_ts <= S` (Review Focus #3), wakes instantly on `RequestCancel` (`57014`), `statement_timeout` (`57014`), and `RequestTerminate` (`57P01`), and wakes immediately on `UpdateTxnModes(READ_WRITE -> READ_ONLY)`.
    7. `Snapshot()` ordering & multiplicity (`"tuple"` vs `"relation"`, active `pid` vs retained committed `pid == 0`).

- [ ] **Step 3: Build, verify, and commit Task 1**
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - Commit (`BypassSandbox: true`): `feat(txn): implement SsiManager with byte-range SIRead locks, rw-conflict detection, and safe snapshots`.

---

### Task 2: `TxnManager` / `Transaction` / `TxnIterator` SSI Integration, `CheckPostLockRow`, & `pg_catalog.pg_locks` `SIReadLock` View

**Files:**
- Modify: `src/txn/txn_iterator.hpp`, `src/txn/txn_iterator.cpp`
- Modify: `src/txn/txn.hpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`
- Modify: `src/execution/operators/lock_rows.cpp:137-146`
- Modify: `src/catalog/catalog.hpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/server/database.cpp`
- Modify: `tests/unit/txn_m1_test.cpp`

**Interfaces:**
- Consumes: `SsiManager` from Task 1.
- Produces:
  - `TxnIterator::FromError(Status err)` (`src/txn/txn_iterator.hpp`).
  - `Transaction::is_deferrable() const noexcept`, `Transaction::safe_snapshot_exempt() const noexcept` (`src/txn/txn.hpp`).
  - `TxnManager::Begin(IsolationLevel iso = REPEATABLE_READ, AccessMode mode = READ_WRITE, bool deferrable = false, uint32_t session_pid = 0)`.
  - `TxnManager::SetTransactionCharacteristics(Transaction* txn, std::optional<IsolationLevel> iso, std::optional<AccessMode> mode, std::optional<bool> deferrable = std::nullopt)`.
  - `TxnManager::AcquireSafeSnapshot(Transaction* txn, SessionActivity* activity = nullptr) -> Status`.
  - `TxnManager::ssi_manager() const noexcept -> SsiManager*`.
  - `Catalog::SetSsiManager(SsiManager*)` / `Catalog::ssi_manager() const noexcept`.

- [ ] **Step 1: Add `TxnIterator::FromError(Status)` in `src/txn/txn_iterator.{hpp,cpp}`**
  - Constructs a non-valid `TxnIterator` (`source_ = Source::NONE`) holding `status_ = std::move(err)` without allocating a RocksDB iterator.

- [ ] **Step 2: Wire `SsiManager` into `TxnManager` and `Transaction` (`src/txn/txn.hpp`, `src/txn/txn_manager.{hpp,cpp}`)**
  - `TxnManager` constructs `ssi_manager_ = std::make_shared<SsiManager>()` and passes it to `Transaction`.
  - `Begin(...)`: for `SERIALIZABLE`, use `ssi_manager_->RegisterTxnWithSnapshot(...)` so `global_ts_` sampling + `registry_->active_read_ts` insertion run atomically under `SsiManager::State::mu -> ActiveTxnRegistry::mu` (Review Focus #1). For `REPEATABLE_READ`/`READ_COMMITTED`, skip `SsiManager` completely (zero overhead).
  - `SetTransactionCharacteristics(...)`: handle switching into `SERIALIZABLE` (atomic snapshot refresh via `RegisterTxnWithSnapshot`), out of `SERIALIZABLE` (`OnAbort` + existing `registry_->mu` refresh), `READ_ONLY -> READ_WRITE` upgrade inside `SERIALIZABLE` (atomic refresh via `UpdateTxnModes` with refresh callback — Review Focus #2, leaving `REPEATABLE_READ` unchanged!), and `deferrable`/`READ_WRITE -> READ_ONLY` updates.
  - `AcquireSafeSnapshot(txn, activity)`: no-op if `txn` is not `SERIALIZABLE && READ_ONLY && deferrable` or already `safe_snapshot_exempt_`; otherwise calls `ssi_manager_->AcquireSafeSnapshot(...)` with a pin callback that updates `txn->read_ts_` & `registry_->active_read_ts[txn_id]` under `registry_->mu`, and sets `txn->safe_snapshot_exempt_ = true` on `Status::Ok()`.
  - `Transaction::Get` & `Transaction::ScanRange`: when `isolation_level_ == SERIALIZABLE && !safe_snapshot_exempt_ && ssi_manager_`, call `OnReadPoint` / `OnReadRange` and immediately propagate `40001` (via `Status` in `Get`, via `TxnIterator::FromError` in `ScanRange`).
  - `TxnManager::Commit`:
    - Read-only fast path (`write_buffer_.Empty()`): for `SERIALIZABLE && !safe_snapshot_exempt_`, call `ssi_manager_->OnReadOnlyCommit(txn->txn_id_, global_ts_.load(acquire))`; on `40001` return error without marking `COMMITTED`.
    - Read-write path inside `commit_mutex_`:
      1. Existing MVCC First-Committer-Wins / `23505` check.
      2. If `SERIALIZABLE && !safe_snapshot_exempt_`, group `write_buffer_` committed keys by `SsiManager::DecodeKeyTableId(logical_key)` and call `ssi_manager_->ValidateCommit(txn_id, candidate_commit_ts, written_keys_by_table, &prepared)`. If `!ok()`, return `40001` before writing RocksDB!
      3. Persist `WriteBatch` to RocksDB.
      4. `global_ts_.store(commit_ts, std::memory_order_release)` (strictly BEFORE `FinalizeCommit` — Review Focus #1!).
      5. If `SERIALIZABLE && !safe_snapshot_exempt_`, call `ssi_manager_->FinalizeCommit(txn_id, commit_ts, std::move(written_keys_by_table), prepared)`.
      6. `lock_manager_->ReleaseAll(txn_id)` -> `registry_->OnCommit(txn_id, commit_ts)`.
  - `TxnManager::Abort` and `Transaction::~Transaction`: call `ssi_manager_->OnAbort(txn_id)` when `isolation_level_ == SERIALIZABLE && !safe_snapshot_exempt_`.

- [ ] **Step 3: Update `CheckPostLockRow` (`src/execution/operators/lock_rows.cpp:141`) and `pg_catalog.pg_locks` (`src/catalog/catalog.hpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/server/database.cpp`)**
  - In `lock_rows.cpp:141`: change `txn->isolation_level() == IsolationLevel::REPEATABLE_READ` -> `txn->isolation_level() != IsolationLevel::READ_COMMITTED` (updating comment to note both `REPEATABLE READ` and `SERIALIZABLE`).
  - Wire `Catalog::SetSsiManager(txn_manager->ssi_manager())` in `Database::Open()`.
  - Extend `EstimatePgLocksRows` and `MaterializePgLocks` in `src/catalog/pg_catalog/live_tables.cpp` to append `SsiManager::Snapshot()` rows (`mode = "SIReadLock"`, `granted = true`, `locktype = "tuple"` / `"relation"`, `waitstart = NULL`, `pid = NULL` when `session_pid == 0`).

- [ ] **Step 4: Add unit tests in `tests/unit/txn_m1_test.cpp`, build, verify, and commit Task 2**
  - Add unit tests in `tests/unit/txn_m1_test.cpp` verifying `TxnManager` `SERIALIZABLE` write skew (`40001`), range scan phantom (`40001`), disjoint keys succeeding, `SetTransactionCharacteristics` switching into/out of `SERIALIZABLE` & `READ_ONLY -> READ_WRITE` `read_ts_` refresh (while preserving existing `REPEATABLE_READ` test at line 497), `AcquireSafeSnapshot`, and `SIReadLock` rows in `pg_catalog.pg_locks`.
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - Commit (`BypassSandbox: true`): `feat(txn,catalog): wire SSI into TxnManager, CheckPostLockRow, and pg_catalog.pg_locks`.

---

### Task 3: Parser, Binder, & `Session` Support for `SERIALIZABLE`, `[NOT] DEFERRABLE`, GUCs, & Legacy Parser Test Updates

**Files:**
- Modify: `src/parser/ast.hpp:612-695`, `src/parser/parse_stmt.cpp:1120-1285,1445-1475`
- Modify: `src/binder/bound_stmt.hpp:290-375`, `src/binder/binder.cpp:670-715`
- Modify: `src/server/session.hpp`, `src/server/session.cpp`
- Modify: `tests/unit/m2_parser_binder_test.cpp`

**Interfaces:**
- Consumes: `IsolationLevel::SERIALIZABLE`, `TxnCharacteristics::deferrable`, `TxnManager::Begin(..., deferrable, session_pid)`, `TxnManager::SetTransactionCharacteristics(..., deferrable)`, `TxnManager::AcquireSafeSnapshot(txn, activity)` from Tasks 1–2.
- Produces: Full SQL support for `SERIALIZABLE` and `[NOT] DEFERRABLE` across `BEGIN` / `START TRANSACTION` / `SET TRANSACTION` / `SET SESSION CHARACTERISTICS` / `COMMIT|ROLLBACK AND CHAIN`, `SHOW [default_]transaction_deferrable`, `SHOW [default_]transaction_isolation` -> `"serializable"`, and automatic `EnsureSafeSnapshot()` gating in `Session`.

- [ ] **Step 1: Extend Parser & Binder (`src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`, `src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`)**
  - Add `std::optional<bool> deferrable` to `BeginStmt`, `SetTransactionStmt`, `SetSessionCharacteristicsStmt`, and `BoundBegin`, `BoundSetTransaction`, `BoundSetSessionCharacteristics`.
  - Update `ParseTxnModeOptions` to parse `"serializable"` -> `IsolationLevel::SERIALIZABLE` and `transaction_deferrable` -> `bool` (`DEFERRABLE` -> `true`, `NOT DEFERRABLE` -> `false`), while still rejecting `"read uncommitted"` and unknown options with `0A000`.
  - Forward `deferrable` in `Binder::Bind`.

- [ ] **Step 2: Wire `SERIALIZABLE`, `DEFERRABLE`, GUCs, and `EnsureSafeSnapshot()` into `Session` (`src/server/session.{hpp,cpp}`)**
  - Update `IsolationLevelName` (`"serializable"`), `PgIsolationDisplay` (`"serializable"`), add `PgDeferrableDisplay` (`"on"` / `"off"`).
  - Add `"transaction_deferrable"` and `"default_transaction_deferrable"` to `IsReadOnlyGuc()` and `ExecuteShowGuc()`; reset `deferrable = false` in `RESET ALL`.
  - Propagate `deferrable` and `conn_id_` in `ExecuteInIdleState` (`BEGIN` and autocommit `txn_mgr->Begin`), `ExecuteInActiveTxnState` (`SET TRANSACTION`, `SET SESSION CHARACTERISTICS`), `BeginChainedTxn`, `ApplySessionCharacteristics`, and `ExecuteExplain` (`owned_txn`).
  - Add `Session::EnsureSafeSnapshot(Transaction* txn) -> Status`:
    - If `txn != nullptr && txn->isolation_level() == IsolationLevel::SERIALIZABLE && txn->is_read_only() && txn->is_deferrable() && !txn->safe_snapshot_exempt()`, call `db_->txn_manager()->AcquireSafeSnapshot(txn, activity_.get())`.
    - Invoke `EnsureSafeSnapshot` right before `MarkQueryExecuted()` / `ExecutePlanInTxn` in:
      1. `ExecuteInActiveTxnState` (before DML/`SELECT`, skipping `SET`/`SHOW`/`SAVEPOINT`)
      2. `ExecuteInIdleState` (autocommit queries, **skipping `IsLockFreeAdminSelect`** — Review Focus #4!)
      3. `ExecuteExplain` (only when `analyze == true`!)
    - Handle `ADMIN_SHUTDOWN` (`57P01`) via `AbortForTermination()` and `QUERY_CANCELED` (`57014`) cleanly via `FailInTxn()` in `IN_TXN` state.

- [ ] **Step 3: Update `tests/unit/m2_parser_binder_test.cpp` (and add GUC/session tests), build, verify, and commit Task 3**
  - Update lines 220, 222, 389, 390 of `tests/unit/m2_parser_binder_test.cpp` to assert `BEGIN ISOLATION LEVEL SERIALIZABLE`, `BEGIN DEFERRABLE`, `SET TRANSACTION ISOLATION LEVEL SERIALIZABLE`, `SET TRANSACTION DEFERRABLE`, `SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE` parse and bind cleanly, while `READ UNCOMMITTED` still returns `0A000`.
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - Commit (`BypassSandbox: true`): `feat(parser,session): support SERIALIZABLE, DEFERRABLE, and transaction_deferrable GUCs`.

---

### Task 4: Comprehensive Integration, SQLLogicTest, and Live TCP E2E (`ruff` clean) Test Suites + Full Regression

**Files:**
- Create: `tests/integration/serializable_ssi_test.cpp` (register in `CMakeLists.txt` under `rocksql_integration_tests`)
- Create: `tests/sqllogictest/suites/serializable_ssi.test`
- Create: `tests/e2e/test_serializable_ssi.py`

**Interfaces:**
- Consumes: Full Phase 2.2 SQL, `SsiManager`, `TxnManager`, `Session`, and `pg_catalog.pg_locks` stack from Tasks 1–3.

- [ ] **Step 1: Add embedded integration suite `tests/integration/serializable_ssi_test.cpp` (register in `CMakeLists.txt`)**
  - Cover with deterministic synchronization (`pg_locks` / `pg_stat_activity` polling or `std::promise` barriers, zero blind sleeps):
    1. **Write Skew (Doctor-on-Call)** — two `SERIALIZABLE` sessions read both rows, each updates a disjoint row -> first commits, second fails with `40001` and table invariant holds.
    2. **Fine-Grained Non-Conflict** — concurrent `SERIALIZABLE` transactions touching disjoint PKs AND disjoint secondary-index ranges on the SAME table BOTH commit cleanly.
    3. **Phantom Write Skew** across all 4 scan paths: empty PK point lookup (`WHERE id = 99`), PK range scan (`BETWEEN 10 AND 20`), secondary index range scan (`WHERE dept = 'eng'`, while disjoint `dept = 'sales'` commits cleanly!), and full `SeqScan` (`SELECT COUNT(*)`).
    4. **3-Transaction Fekete Read-Only Anomaly** — both commit orderings (`T_ro` commits before `T2` -> `T2` fails `40001`; `T2` commits before `T_ro` finishes reading -> `T_ro` fails `40001`) + non-conflicting `READ ONLY` txn started before `T3` commits.
    5. **`SERIALIZABLE READ ONLY DEFERRABLE`** — blocks on first query behind active RW `SERIALIZABLE` txn, unblocks cleanly on RW commit/abort and completes exempt from `40001`; retries when waited-on RW txn commits with unsafe outgoing conflict (Review Focus #3); honors `statement_timeout` (`57014`) and `pg_cancel_backend` (`57014`); lock-free admin `SELECT * FROM pg_catalog.pg_locks` under session-default `SERIALIZABLE READ ONLY DEFERRABLE` does NOT block (Review Focus #4); works via Extended Query (`Parse`/`Bind`/`Execute`).
    6. **Savepoint SIRead Retention & `FOR UPDATE` in `SERIALIZABLE`** — `ROLLBACK TO SAVEPOINT` retains SIRead locks (write skew still caught with `40001`), and `SELECT ... FOR UPDATE` in `SERIALIZABLE` raises `40001` on concurrent update (no EPQ).
    7. **Live `pg_catalog.pg_locks` `SIReadLock` & Escalation** — verifies `"tuple"` vs `"relation"` `SIReadLock` rows joined with `pg_class` & `pg_stat_activity`, `pid IS NULL` for post-commit retained SIRead locks, automatic escalation (`> 256` point lookups collapsing to 1 `"relation"` row), and 0 rows once all overlapping `SERIALIZABLE` txns finish.

- [ ] **Step 2: Add SQLLogicTest suite `tests/sqllogictest/suites/serializable_ssi.test`**
  - Cover multi-connection deterministic Write Skew (`40001`), index-range & PK-range phantom skew, disjoint-key concurrent commits, 3-txn Read-Only Anomaly, `SET TRANSACTION` / `SET SESSION CHARACTERISTICS` / `COMMIT AND CHAIN` / `ROLLBACK AND CHAIN` with `SERIALIZABLE` & `[NOT] DEFERRABLE`, `SHOW [default_]transaction_isolation` & `SHOW [default_]transaction_deferrable`, `RESET ALL`, `SAVEPOINT` SIRead retention, `READ UNCOMMITTED` `0A000`, and `pg_catalog.pg_locks` `SIReadLock` visibility.

- [ ] **Step 3: Add live TCP E2E suite `tests/e2e/test_serializable_ssi.py` (`ruff` clean)**
  - Follow `tests/e2e/test_row_locks.py` conventions (`%t` text format, `with` teardown, deterministic polling):
    1. Live multi-connection Write Skew (`psycopg.errors.SerializationFailure` / `40001`) + disjoint index-range concurrent commits.
    2. Live 3-connection Fekete Read-Only Anomaly (`40001`).
    3. Live `SERIALIZABLE READ ONLY DEFERRABLE` blocking behind an active RW `SERIALIZABLE` txn, unblocking cleanly on commit, AND wire `CancelRequest` (`conn.cancel()` -> `57014`) interrupting a waiting `DEFERRABLE` reader.
    4. Live `pg_catalog.pg_locks JOIN pg_catalog.pg_class JOIN pg_catalog.pg_stat_activity` observing `SIReadLock` (`tuple` & `relation`) and disappearing after commit.

- [ ] **Step 4: Full Verification & Commit Task 4**
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (sandboxed, clean).
  - `ctest --test-dir build -L e2e --timeout 60 --output-on-failure` (`BypassSandbox: true`, 100% pass).
  - Commit (`BypassSandbox: true`): `test(txn,e2e): add Phase 2.2 SERIALIZABLE SSI integration, SLT, and E2E test suites`.
