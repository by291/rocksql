# Phase 2.3: Transactional DDL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable PostgreSQL-compatible transactional `CREATE TABLE`, `DROP TABLE`, `CREATE [UNIQUE] INDEX`, and `DROP INDEX` inside explicit `BEGIN ... COMMIT` blocks with full `ROLLBACK`, `SAVEPOINT`/`ROLLBACK TO`, crash-atomic single-`WriteBatch` persistence, live `pg_class`/`pg_attribute`/`pg_index` visibility, and deadlock-safe `SharedGate` lock upgrades.

**Architecture:** `SharedGate` gains zero-polling shared-to-exclusive upgrade (`UpgradeSharedToExclusiveInterruptible`) with dual-upgrade (`40P01`) and `LockManager`-assisted cross-lock (`40P01`) deadlock detection. `Catalog` hosts an exclusive-schema-lock-protected delta `TxnCatalogOverlay` (with savepoint snapshot stack and in-memory keyless `_rowid` staging) automatically visible to all `Catalog` readers (`Binder`, `Optimizer`, `pg_class`/`pg_attribute`/`pg_index`) with zero signature churn, and `TxnManager::Commit()` flushes all surviving `cf_data` writes, dropped-object `DeleteRange`s, `cf_meta` mutations, and `meta:last_commit_ts` in one single atomic WAL `WriteBatch`.

**Tech Stack:** C++20, RocksDB 11.8.1, `libpg-query`, GoogleTest, SQLLogicTest, Python `pytest` + `psycopg3` + `ruff`.

**Spec:** `docs/superpowers/specs/2026-11-28-transactional-ddl-design.md`

## Global Constraints

- **Direct execution on `main`**; clean git commits after each task.
- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic` across all CMake targets.
- **Code style**: clear logical blank lines separating logical blocks/phases AND detailed educational comments explaining *why* (especially lock upgrade, cross-lock deadlock detection, lock ordering at `Commit()`, and delta overlay savepoints).
- **Zero polling**: `SharedGate::UpgradeSharedToExclusiveInterruptible` uses `state_->cv` + `ScopedWaitCancelCallback` + `NotifyWaiters()` (never `sleep_for` loops).
- **Strict lock hierarchy (DAG — zero nesting cycles)**:
  `Catalog::schema_lock_` -> `Catalog::cache_mu_` -> `TxnManager::commit_mutex_` -> `SsiManager::State::mu` -> `ActiveTxnRegistry::mu` (leaf); `Catalog::cache_mu_` -> `Catalog::seq_mu_` (leaf); `SharedGate::State::mu`, `LockManager::State::mu`, and `SessionActivity::mu_` are NEVER nested with each other.
- **Zero RocksDB writes before `COMMIT`** during uncommitted transactional DDL (including `seq:rowid:<tid>` for uncommitted keyless tables).
- **Monotonic IDs**: `table_id`, `index_id`, and `_rowid` are never reused in-process after `ROLLBACK TO SAVEPOINT` or `DROP`.
- **Standalone `Catalog` APIs preserved**: `Catalog::CreateTable` / `DropTable` / `CreateIndex` / `DropIndex` remain intact for unit tests and autocommit `IDLE` DDL.
- **Sandbox execution rules**: run `cmake --build build`, `ctest -L e2e`, and `git add`/`git commit` standalone with `BypassSandbox: true`; run `ctest -LE e2e` and `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` inside sandbox (`BypassSandbox: false`).

## Review Focus

1. **`REPEATABLE READ` / `SERIALIZABLE` `CREATE [UNIQUE] INDEX` against concurrent DML committed after `BEGIN`:** `CreateIndexInTxn` MUST check RocksDB `cf_data` over `[table_prefix, table_upper)` for any committed entry with `commit_ts > txn->read_ts()` on pre-existing tables and fail with `40001` instead of building a corrupt/stale index (tested in Task 2 & Task 4).
2. **`SERIALIZABLE READ ONLY DEFERRABLE` + concurrent `SERIALIZABLE` DDL:** `EnsureSafeSnapshot()` MUST release/defer shared `schema_lock_` while waiting on `SsiManager::State::cv` (and `ExecuteRollbackToSavepoint` must re-acquire shared `txn_schema_lock_` if recovering from a cancelled safe-snapshot wait) so both transactions succeed without cross-subsystem deadlock (tested in Task 3 & Task 4).
3. **Pure-metadata `SERIALIZABLE` DDL (`CREATE TABLE` / `DROP INDEX`) SSI validation strictly BEFORE `WriteBatch`:** A doomed `SERIALIZABLE` transaction executing pure DDL MUST abort with `40001` BEFORE writing `cf_meta` to RocksDB (zero metadata residue on reopen), and `DROP TABLE` must conflict with any retained point/range/table `SIReadLock` on `dropped_tid` (tested in Task 2 & Task 4).
4. **Same-txn `DROP` filtering + `DeleteRange` ordering:** Buffered writes for tables/indexes dropped later in the same transaction MUST be skipped during `Commit()` validation & `WriteBatch` (never writing a `Put` after `DeleteRange` or leaving orphan keys for created-then-dropped tables), while `ROLLBACK TO SAVEPOINT` before `DROP TABLE` preserves earlier DML writes (tested in Task 2 & Task 4).
5. **Lock-order preservation in `TxnManager::Commit()`:** `PrepareTxnOverlayCommit` MUST run before acquiring `commit_mutex_`, and `ApplyTxnOverlayCommit` MUST run strictly AFTER releasing `commit_mutex_` (while `Session` still holds exclusive `schema_lock_`) so `cache_mu_` is never acquired inside `commit_mutex_` (verified in Task 2 & Task 3).

---

### Task 1: `SharedGate` Upgrade + `LockManager` Cross-Lock Deadlock Hooks + Unit Tests

**Files:**
- Modify: `src/common/shared_gate.hpp`
- Modify: `src/txn/lock_manager.hpp`, `src/txn/lock_manager.cpp`
- Modify: `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Modify: `tests/unit/session_activity_test.cpp`, `tests/unit/lock_manager_test.cpp`

**Interfaces:**
- Consumes: `SessionActivity`, `ScopedWaitCancelCallback`, `SqlState::DEADLOCK_DETECTED` (`40P01`), `SqlState::LOCK_NOT_AVAILABLE` (`55P03`).
- Produces:
  - `SharedGate::NotifyWaiters()`
  - `SharedGate::UpgradeSharedToExclusiveInterruptible(SessionActivity* activity, uint64_t lock_timeout_ms = 0, std::function<bool()> deadlock_check = {}) -> Status`
  - `LockManager::HasWaiterForHolder(uint64_t holder_txn_id) const -> bool`
  - `LockManager::SetOnWaiterBlockedCallback(std::function<void()> cb)`
  - `Catalog::~Catalog()` (unregisters `LockManager` callback safely)
  - `Catalog::TryUpgradeSchemaLockToExclusive(std::shared_lock<SharedGate>& held_shared, SessionActivity* activity, uint64_t lock_timeout_ms, std::function<bool()> deadlock_check, std::unique_lock<SharedGate>* out_exclusive) -> Status`

- [ ] **Step 1: Extend `SharedGate` (`src/common/shared_gate.hpp`)**
  - Add `bool upgrader_active = false;` and `uint64_t wakeup_gen = 0;` to `SharedGate::State`.
  - Update `unlock_shared()` to notify when `(active_readers == 0 && waiting_writers > 0) || (active_readers == 1 && upgrader_active)`.
  - Update `lock()` and `LockExclusiveInterruptible()` to require `!state_->writer_active && !state_->upgrader_active && state_->active_readers == 0`.
  - Scope `{ std::lock_guard<std::mutex> g(s->mu); }` before `s->cv.notify_all();` in `ScopedWaitCancelCallback` lambdas.
  - Implement `NotifyWaiters()` (increments `wakeup_gen` under `state_->mu`, then calls `cv.notify_all()` outside `mu`) and `UpgradeSharedToExclusiveInterruptible(...)` per Spec Section 4.1 (fast path at `active_readers == 1`, immediate `40P01` if `upgrader_active` already true, temporarily unlocks `lk` around `deadlock_check()` to guarantee zero lock nesting, preserves caller's shared hold on any error).

- [ ] **Step 2: Extend `LockManager` (`src/txn/lock_manager.{hpp,cpp}`) & `Catalog` (`src/catalog/catalog.{hpp,cpp}`)**
  - Implement `LockManager::HasWaiterForHolder(uint64_t holder_txn_id) const`: under `state_->mu`, checks whether any blocked waiter in `state_->txns` has a direct or transitive Wait-For-Graph path reaching `holder_txn_id`.
  - Implement `LockManager::SetOnWaiterBlockedCallback(std::function<void()> cb)`: stores callback in `state_`; in `LockManager::Acquire` right before a waiter sleeps on `cv`, copies callback under `state_->mu`, unlocks `lk`, invokes callback, then re-locks `lk` (re-checking grant/cancel before sleeping!).
  - In `Catalog::SetLockManager(LockManager*)` & `Catalog::~Catalog()`: wire `lock_manager_->SetOnWaiterBlockedCallback` to call `schema_lock_.NotifyWaiters()` safely (and clear the callback in `~Catalog()` and when replacing `lock_manager_`!).
  - Implement `Catalog::TryUpgradeSchemaLockToExclusive(...)`: calls `schema_lock_.UpgradeSharedToExclusiveInterruptible(...)`, and on `Status::Ok()` calls `held_shared.release()` and assigns `*out_exclusive = std::unique_lock<SharedGate>(schema_lock_, std::adopt_lock)`.

- [ ] **Step 3: Add unit tests in `tests/unit/session_activity_test.cpp` & `tests/unit/lock_manager_test.cpp`, build, verify, and commit Task 1**
  - Test `SharedGate` upgrade: solo instant upgrade, reader-drain `2 -> 1` wakeup, dual-upgrader `40P01` preserving shared hold, `lock_timeout` `55P03`, cancel `57014`, terminate `57P01`, external writer yielding priority to upgrader, and `deadlock_check` + `NotifyWaiters()` cross-lock `40P01`.
  - Test `LockManager::HasWaiterForHolder` (direct waiter, 2-hop transitive `T3 -> T2 -> T1`, cleared on release/cancel) and `SetOnWaiterBlockedCallback` firing outside `state_->mu` to wake a waiting `SharedGate` upgrader.
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - Commit (`BypassSandbox: true`): `feat(common,txn): add SharedGate exclusive upgrade and cross-lock deadlock hooks`.

---

### Task 2: `Catalog` Transactional Overlay + `TxnManager::Commit` / `SsiManager` Single-`WriteBatch` Integration + Unit Tests

**Files:**
- Modify: `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Modify: `src/txn/ssi_manager.hpp`, `src/txn/ssi_manager.cpp`
- Modify: `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`
- Modify: `tests/unit/catalog_test.cpp`, `tests/unit/ssi_manager_test.cpp`

**Interfaces:**
- Consumes: `SharedGate` upgrade from Task 1, `SsiManager`, `TxnWriteBuffer`, `KeyCodec`.
- Produces:
  - `struct CatalogCommitPlan` (`src/catalog/catalog.hpp`)
  - `Catalog::CreateTableInTxn(const CreateTableRequest& req, uint64_t txn_id, size_t savepoint_depth) -> Result<std::shared_ptr<const TableCatalogEntry>>`
  - `Catalog::DropTableInTxn(std::string_view schema, std::string_view name, bool if_exists, uint64_t txn_id, size_t savepoint_depth) -> Status`
  - `Catalog::CreateIndexInTxn(const CreateIndexRequest& req, Transaction* txn, size_t savepoint_depth) -> Result<IndexCatalogEntry>`
  - `Catalog::DropIndexInTxn(std::string_view schema, std::string_view index_name, bool if_exists, uint64_t txn_id, size_t savepoint_depth) -> Status`
  - `Catalog::OnTxnSavepoint(uint64_t txn_id)`, `OnTxnRollbackToSavepoint(uint64_t txn_id, size_t sp_idx)`, `OnTxnReleaseSavepoint(uint64_t txn_id, size_t sp_idx)`
  - `Catalog::HasActiveTxnOverlay(uint64_t txn_id) const -> bool`
  - `Catalog::PrepareTxnOverlayCommit(uint64_t txn_id) const -> Result<CatalogCommitPlan>`
  - `Catalog::ApplyTxnOverlayCommit(uint64_t txn_id)`
  - `Catalog::AbortTxnOverlay(uint64_t txn_id)`
  - `SsiManager::ValidateCommit(..., const std::unordered_set<uint32_t>& dropped_table_ids = {})` and `FinalizeCommit(..., const std::unordered_set<uint32_t>& dropped_table_ids = {})`
  - `TxnManager::Commit(Transaction* txn, Catalog* catalog = nullptr) -> Status`

- [ ] **Step 1: Implement `CatalogCommitPlan` & `TxnCatalogOverlay` in `src/catalog/catalog.{hpp,cpp}`**
  - Implement delta `OverlayState`, monotonic non-rollbackable `next_table_id`/`next_index_id`/`staged_rowid_next`, `savepoint_states` (pre-padded to `savepoint_depth` on first DDL), and overlay-aware `GetTable`, `GetTableById`, `ListTables`, `GetIndex`, `GetTableStats`, and `AllocateRowId` (in-memory only for uncommitted created tables!).
  - Implement `CreateTableInTxn`, `DropTableInTxn`, `CreateIndexInTxn` (including the `REPEATABLE READ`/`SERIALIZABLE` `cf_data` scan rejecting `commit_ts > txn->read_ts()` on pre-existing tables with `40001` — Review Focus #1 — and `txn->ScanPrefix` backfill outside `cache_mu_` into `txn->BufferPut` + `CommitStatement()`), `DropIndexInTxn`, savepoint hooks, `PrepareTxnOverlayCommit`, `ApplyTxnOverlayCommit` (with `NotifyDataRangeDeleted()` when `has_delete_range`), and `AbortTxnOverlay`.
  - Keep standalone `CreateTable` / `DropTable` / `CreateIndex` / `DropIndex` intact (sharing validation/encoding helpers).

- [ ] **Step 2: Extend `SsiManager` & `TxnManager::Commit` (`src/txn/ssi_manager.{hpp,cpp}`, `src/txn/txn_manager.{hpp,cpp}`)**
  - In `SsiManager`: accept optional `const std::unordered_set<uint32_t>& dropped_table_ids = {}` in `ValidateCommit` & `FinalizeCommit` (treating any `tid` in `dropped_table_ids` as overlapping ANY non-empty `pred_locks[tid]` — point, range, or table — AND recording `dropped_table_ids` in `SsiTxn` so later reads/commits see the conflict too! Also carry `pending_dropped_table_ids` across `ValidateCommit -> FinalizeCommit` for `OnReadOnlyCommit`).
  - In `TxnManager::Commit(Transaction* txn, Catalog* catalog = nullptr)`:
    - Follow Spec Section 4.3 strictly: `PrepareTxnOverlayCommit` BEFORE `commit_mutex_` (Review Focus #5); `is_key_dropped` filtering (Review Focus #4); `ValidateCommit` strictly BEFORE `WriteBatch` for ALL `has_surviving_data_writes || plan.has_ddl_changes` (Review Focus #3); single WAL `WriteBatch` (`DeleteRange` + surviving `cf_data` puts + `cf_meta` deletes/puts + `meta:last_commit_ts`); publish `global_ts_` -> `FinalizeCommit` -> **unlock `commit_mutex_`** -> `ApplyTxnOverlayCommit` -> `LockManager::ReleaseAll` -> `registry_->OnCommit`/`Unregister`.

- [ ] **Step 3: Add unit tests in `tests/unit/catalog_test.cpp` & `tests/unit/ssi_manager_test.cpp`, build, verify, and commit Task 2**
  - Test `Catalog` transactional overlay (create/drop/index/same-name recreate/savepoints/keyless `_rowid` zero-disk-before-commit/commit + reopen durability/abort zero-residue), `CreateIndexInTxn` `40001` on concurrent `REPEATABLE READ` write (Review Focus #1), `TxnManager::Commit` atomic multi-CF batch + dropped-table write filtering (Review Focus #4), and `SsiManager` `dropped_table_ids` conflict + doomed pure-DDL `40001` before `WriteBatch` (Review Focus #3).
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - Commit (`BypassSandbox: true`): `feat(catalog,txn): implement Catalog transactional overlay and atomic multi-CF Commit`.

---

### Task 3: `Session` Transactional DDL Execution, `DEFERRABLE` Lock Release Around `AcquireSafeSnapshot`, & Legacy Test Updates

**Files:**
- Modify: `src/server/session.hpp`, `src/server/session.cpp`
- Modify: `tests/integration/m2_txn_concurrency_test.cpp:168-174,395-406`

**Interfaces:**
- Consumes: `Catalog::TryUpgradeSchemaLockToExclusive`, `CreateTableInTxn`/`DropTableInTxn`/`CreateIndexInTxn`/`DropIndexInTxn`, `OnTxnSavepoint`/`OnTxnRollbackToSavepoint`/`OnTxnReleaseSavepoint`, `AbortTxnOverlay`, `TxnManager::Commit(txn, catalog)` from Tasks 1–2.
- Produces: Full end-to-end SQL Transactional DDL inside `Session` (`BEGIN ... COMMIT`, `ROLLBACK`, `SAVEPOINT`, `AND CHAIN`, `READ ONLY`, `DEFERRABLE` non-deadlocking).

- [ ] **Step 1: Wire schema lock upgrade, transactional DDL execution, overlay lifecycle, and `DEFERRABLE` lock release into `Session` (`src/server/session.{hpp,cpp}`)**
  - Add `std::unique_lock<SharedGate> txn_schema_excl_lock_` directly after `txn_schema_lock_` (before `active_txn_`), plus helpers `UnlockTxnSchemaLocks()`, `UpgradeTxnSchemaLockToExclusive()`, `ExecuteDdlInTxn(const ast::Statement&)`.
  - In `ExecuteInActiveTxnState`: keep `VACUUM` and `ANALYZE` rejected with `0A000`; route `IsDdlStmt(stmt.kind)` through `CheckReadOnlyReject` (`25006`) -> `UpgradeTxnSchemaLockToExclusive()` -> `MarkQueryExecuted()` -> `BeginStatement()` -> `ExecuteDdlInTxn()` (`RollbackStatement()` on failure).
  - Wire `Catalog::OnTxnSavepoint`, `OnTxnRollbackToSavepoint`, `OnTxnReleaseSavepoint`, `TxnManager::Commit(active_txn_.get(), db_->catalog())`, and `Catalog::AbortTxnOverlay` (strictly before `UnlockTxnSchemaLocks()`) across `COMMIT`, `ROLLBACK`, `AND CHAIN`, `AbortForTermination`, `OnIdleInTransactionTimeout`, and `~Session()`.
  - Update `EnsureSafeSnapshot` + `ExecuteInIdleState` / `ExecuteInActiveTxnState` / `ExecuteExplain` / `ExecuteRollbackToSavepoint` per Spec Section 4.4 #3 (Review Focus #2: release/defer shared `schema_lock_` while sleeping in `AcquireSafeSnapshot`, re-acquire immediately after, and re-acquire on `ROLLBACK TO SAVEPOINT` if recovering from a cancelled safe-snapshot wait).
  - Also pass `conn_id_` in `Session::ExecuteAnalyze`'s `txn_mgr->Begin` (uniformity polish from Phase 2.2 Task 3 review).

- [ ] **Step 2: Update the 2 legacy `0A000` assertions in `tests/integration/m2_txn_concurrency_test.cpp`, build, verify, and commit Task 3**
  - Update `m2_txn_concurrency_test.cpp:171` (`CREATE TABLE bad` -> `VACUUM`) and `m2_txn_concurrency_test.cpp:400` (`CREATE INDEX bad` -> `ANALYZE counters`) so `0A000` / `'E'` / `25P02` / non-deadlock invariants remain tested for maintenance commands while DDL now runs transactionally.
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - Commit (`BypassSandbox: true`): `feat(session): enable transactional DDL with lock upgrade, savepoints, and deferrable safety`.

---

### Task 4: Comprehensive Integration, SQLLogicTest, and Live TCP E2E (`ruff` clean) Test Suites + Full Regression

**Files:**
- Create: `tests/integration/transactional_ddl_test.cpp` (register in `CMakeLists.txt` under `rocksql_integration_tests`)
- Create: `tests/sqllogictest/suites/transactional_ddl.test`
- Create: `tests/e2e/test_transactional_ddl.py`

**Interfaces:**
- Consumes: Full Phase 2.3 Transactional DDL stack from Tasks 1–3.

- [ ] **Step 1: Create `tests/integration/transactional_ddl_test.cpp` (register in `CMakeLists.txt`)**
  - Cover all scenarios from Spec Section 5 with deterministic synchronization (zero blind sleeps):
    1. Atomic `CREATE TABLE` + `INSERT` + `CREATE [UNIQUE] INDEX` + `IndexScan` `SELECT` + `COMMIT` + DB close & reopen durability.
    2. Full `ROLLBACK` of `CREATE TABLE`/`INSERT`/`CREATE INDEX`/`DROP TABLE`/`DROP INDEX` with zero RocksDB residue across reopen.
    3. Nested & shadowed `SAVEPOINT`/`ROLLBACK TO`/`RELEASE` across mixed DDL + DML (including `UPDATE` -> `SAVEPOINT` -> `DROP TABLE` -> `ROLLBACK TO` -> `COMMIT` preserving the `UPDATE`, and `CREATE UNIQUE INDEX` `23505` recovery via `ROLLBACK TO`).
    4. Same-name `DROP TABLE` + `CREATE TABLE` (new schema), same-name `DROP INDEX` + `CREATE INDEX`, and `CREATE TABLE tmp; INSERT; DROP TABLE tmp; COMMIT;` (verifying zero orphan keys in `cf_data`), plus keyless `_rowid` table savepoint/commit/reopen monotonicity.
    5. Live transactional `pg_catalog.pg_class` / `pg_attribute` / `pg_index` / `'t'::regclass` / `pg_get_indexdef` visibility inside `BEGIN` and invisibility after `ROLLBACK` / `ROLLBACK TO SAVEPOINT`.
    6. Concurrency & deadlocks: schema-lock upgrade waiting for existing reader & blocking new readers (while `pg_stat_activity`/`pg_locks` stay lock-free!), dual-session upgrade deadlock (`40P01`), cross-lock `RowLock <-> SchemaLock` deadlock (`40P01` in BOTH orders!), `lock_timeout` (`55P03`), and `pg_cancel_backend` (`57014`).
    7. Isolation & edge cases: `READ ONLY` (`25006`) without upgrading `schema_lock_`, `SET TRANSACTION` after DDL (`25001`), `REPEATABLE READ` `CREATE INDEX` after concurrent DML (`40001` — Review Focus #1), `SERIALIZABLE` `DROP TABLE` conflict (`40001`) & doomed pure-DDL `40001` with zero persisted metadata on reopen (Review Focus #3), `SERIALIZABLE READ ONLY DEFERRABLE` + concurrent `SERIALIZABLE` DDL both succeeding without deadlock (Review Focus #2), `COMMIT/ROLLBACK AND CHAIN`, and `VACUUM`/`ANALYZE` (`0A000`).

- [ ] **Step 2: Create `tests/sqllogictest/suites/transactional_ddl.test`**
  - Cover transactional `CREATE/DROP TABLE` & `CREATE/DROP INDEX`, `ROLLBACK`, `SAVEPOINT`/`ROLLBACK TO`/`RELEASE`, same-name recreate, `CREATE UNIQUE INDEX` `23505` + savepoint recovery, `pg_class`/`pg_attribute`/`pg_index` visibility, `READ ONLY` (`25006`), `SET TRANSACTION` after DDL (`25001`), `COMMIT/ROLLBACK AND CHAIN`, and `VACUUM`/`ANALYZE` (`0A000`).

- [ ] **Step 3: Create `tests/e2e/test_transactional_ddl.py` (`ruff` clean)**
  - Follow `tests/e2e/test_serializable_ssi.py` conventions (`%t` text format, `with` teardown, deterministic polling):
    1. Live transactional `CREATE TABLE` + `INSERT` + `CREATE INDEX` + `COMMIT` (plus `ROLLBACK` invisibility & server restart durability).
    2. Live `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` across mixed DDL & DML.
    3. Live dual-connection schema-lock upgrade deadlock (`40P01`) and cross-lock row-vs-schema deadlock (`40P01`).
    4. Live `CancelRequest` (`conn.cancel()` -> `57014`) interrupting a blocked schema-lock upgrade while `pg_stat_activity` remains observable, plus `SERIALIZABLE READ ONLY DEFERRABLE` + concurrent `SERIALIZABLE` DDL both succeeding.

- [ ] **Step 4: Full Verification & Commit Task 4**
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (sandboxed, clean).
  - `ctest --test-dir build -L e2e -V --timeout 60 --output-on-failure` (`BypassSandbox: true`, 100% pass).
  - Commit (`BypassSandbox: true`): `test(ddl,e2e): add Phase 2.3 transactional DDL integration, SLT, and E2E test suites`.
