# Phase 3.3: Table-Level MDL & Deferred Physical Drop Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate whole-database head-of-line blocking and synchronous DDL `DeleteRange` by replacing `Catalog::schema_lock_` with `LockManager`-backed Table-Level MDL, upgrading `Catalog` to per-transaction concurrent DDL overlays with PostgreSQL-style `IndexCatalogEntry::created_commit_ts` visibility, and persisting deferred physical drop ranges (`cf_meta["gc_drop:..."]`) reclaimed safely by `VACUUM` / background GC once `safe_gc_ts >= drop_ts`.

**Architecture:** Extend `LockManager` with `LockResourceKind` (`TUPLE`, `RELATION`, `OBJECT`) and disjoint `\x00`-prefixed MDL keys so row locks and table/index MDL share one Wait-For Graph (`40P01`), one savepoint undo log, `lock_timeout`/`Cancel`/`ScopedBlockingWait`, and `pg_catalog.pg_locks`. Add a pure-memory `MdlExtractor` AST walker that emits canonically sorted `(kind, schema, name, mode)` targets before binding. Upgrade `Catalog` from singleton `active_txn_overlay_` to per-transaction `txn_overlays_` paired with `ScopedCatalogTxnView`, add monotonic persisted ID watermarks and `IndexCatalogEntry::created_commit_ts` checked by `IndexSelection`, and replace synchronous `DropTable`/`DropIndex` `cf_data` `DeleteRange` with atomic `cf_meta["gc_drop:<20-digit-id>"]` records carrying `drop_ts` (advancing `global_ts`) reclaimed in `Database::RunVacuumInternal()` prior to `MvccGc::RunOnce()`.

**Tech Stack:** C++20, RocksDB 11.8.1, nlohmann::json, GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), sqllogictest (`sqllogictest_suite`), pytest + psycopg3 (`e2e_pytest`), ruff.

**Spec:** [2026-11-29-table-mdl-deferred-drop-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-table-mdl-deferred-drop-design.md)

## Global Constraints

- Work directly on `main`; do not switch branches.
- Compile with `-Wall -Wextra -Wpedantic` producing **0 warnings** across all targets.
- Code style: separate logical phases/blocks with clean blank lines and write detailed educational comments explaining *why* (lock hierarchy, disjoint MDL namespace, monotonic ID persistence across out-of-order commits, `created_commit_ts` snapshot safety, deferred drop crash-recovery & watermark gating).
- Strict global lock DAG: `LockManager::State::mu` (independent leaf, nests ONLY `WorkerPool::mu_` via `ScopedBlockingWait`) acquired by `Session` strictly BEFORE `Catalog::cache_mu_` or `TxnManager`'s commit pipeline, and released strictly AFTER `Catalog::ApplyTxnOverlayCommit()` / `Catalog::AbortTxnOverlay()`; `Catalog::cache_mu_` -> `Catalog::seq_mu_` (leaf); `Catalog::cache_mu_` -> `[TxnManager Active Leader Role]` -> `{SsiManager::State::mu -> ActiveTxnRegistry::mu, CommitWatermarkTracker::mu_}`. `Catalog` methods NEVER acquire MDL internally, and `Catalog::ReclaimDeferredDrops()` NEVER holds `cache_mu_` across `RocksEngine::WriteBatch()`.
- Option 1 index-backfill conflict rule: `SELECT` skips indexes with `created_commit_ts > snapshot_read_ts`, `INSERT` and `READ COMMITTED` DML succeed, and older `REPEATABLE READ`/`SERIALIZABLE` `UPDATE`/`DELETE` hitting a concurrently backfilled index key raises standard OCC `40001` (zero extra state in `TxnWriteBuffer` / `ValidateTxnMvccWrites`).
- `DROP TABLE` / `DROP INDEX` MUST advance `global_ts` (`CommitExternalBatch` for `IDLE` when `txn_mgr != nullptr`; `bump_global_ts = true` in `ExecuteBarrierDdlCommit` when `!plan.deferred_drop_ranges.empty()`) so `safe_gc_ts < drop_ts` holds while any pre-existing snapshot remains open.
- `MdlExtractor` skips ONLY `pg_catalog` (and unqualified virtual `pg_catalog` tables not shadowed in `"public"`); `information_schema` is NOT skipped.
- `Session::Parse` NEVER takes `EXCLUSIVE` DDL locks: downgrades targets to `SHARE`, releasing transiently on exit (`CaptureUndoMark`/`RollbackToUndoMark` in `IN_TXN`, temporary `owner_id` in `IDLE`).
- Both `IN_TXN` and `IDLE` `SERIALIZABLE READ ONLY DEFERRABLE` run `EnsureSafeSnapshot()` BEFORE acquiring table MDL (zero MDL held while sleeping on `SsiManager::AcquireSafeSnapshot`).
- Keep `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure`, `ctest --test-dir build -L e2e -V --timeout 60 --output-on-failure`, and `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` 100% green.

## Review Focus

- **Out-of-order concurrent DDL commit ID persistence:** If `T1` allocates `table_id = 10` and `T2` allocates `table_id = 11`, and `T2` commits before `T1`, `cf_meta["seq:next_table_id"]` must NEVER regress from `12` back to `11` when `T1` commits (pinned in Task 2 & Task 4).
- **`DROP INDEX` peek-sort-lock-verify race:** `DropIndexStmt` discovers the owning table via `Catalog::GetIndex`, acquires `{RELATION, tbl}` + `{OBJECT, idx}` in the exact canonical order as `CreateIndexStmt`, and re-verifies ownership after acquiring MDL (retrying on concurrent drop/recreate without leaking locks) (pinned in Task 3 & Task 4).
- **`Session::Parse` inside `IN_TXN` `DEFERRABLE` and `Parse("DROP TABLE t")`:** Must take transient `SHARE` MDL and roll back strictly to `CaptureUndoMark()` on return without releasing pre-existing `active_txn_` locks or holding MDL into `EnsureSafeSnapshot()` (pinned in Task 3 & existing `serializable_ssi_test.cpp`).
- **Deferred drop watermark gating & crash recovery:** `DROP TABLE` while an older snapshot on an unrelated table is open must keep `PendingDeferredDropCount() == 1` across `VACUUM` AND across DB restart (`Catalog::Load()`), then reclaim cleanly to `0` (physically removing `cf_data` SST keys) once `safe_gc_ts >= drop_ts` (pinned in Task 2 & Task 4).
- **CTE shadowing real table names in `MdlExtractor`:** `WITH t1 AS (SELECT 1) SELECT * FROM t1` must NOT acquire MDL on base table `"public"."t1"`, whereas `WITH cte AS (SELECT * FROM t1) SELECT * FROM cte` MUST acquire `SHARE` MDL on `"public"."t1"` (pinned in Task 1).

---

### Task 1: Unified `LockManager` MDL Support, `pg_locks` Relation/Object Rendering & `MdlExtractor`

**Files:**
- Modify: `src/txn/lock_manager.hpp:65-215`
- Modify: `src/txn/lock_manager.cpp:20-50,350-650,820-900`
- Modify: `src/catalog/pg_catalog/live_tables.cpp:540-585`
- Create: `src/server/mdl_extractor.hpp`
- Create: `src/server/mdl_extractor.cpp`
- Modify: `CMakeLists.txt:88-99,150-175`
- Test: `tests/unit/lock_manager_test.cpp` (modify)
- Test: `tests/unit/mdl_extractor_test.cpp` (create)

**Interfaces:**
- Consumes: `ast::Statement` and AST expression/table-ref nodes in `src/parser/ast.hpp`, `Catalog::GetTable` / `Catalog::ListTables` in `src/catalog/catalog.hpp`, `LookupVirtualCatalogTable` in `src/catalog/pg_catalog_virtual.hpp`.
- Produces:
  - `enum class rocksql::LockResourceKind : uint8_t { TUPLE = 0, RELATION = 1, OBJECT = 2 };`
  - `LockSnapshotEntry::kind` (`LockResourceKind::TUPLE` default)
  - `LockManager::EncodeTableMdlKey(std::string_view norm_schema, std::string_view table_name)` and `EncodeIndexMdlKey(std::string_view norm_schema, std::string_view index_name)`
  - `LockManager::Acquire(..., LockResourceKind kind = LockResourceKind::TUPLE)` (upgrading `bucket.table_id` from `0` to non-zero on grant) and `LockManager::HasWaiterOnKey(std::string_view logical_key) const`
  - `pg_catalog.pg_locks` rendering `RELATION` (`"relation"`, `"AccessShareLock"`/`"AccessExclusiveLock"`, `NULL` relation when `table_id == 0`) and `OBJECT` (`"object"`, `"AccessShareLock"`/`"AccessExclusiveLock"`)
  - `struct rocksql::MdlLockTarget { LockResourceKind kind; std::string schema; std::string name; RowLockMode mode; };` and `ExtractMdlTargets(const ast::Statement& stmt, const Catalog* catalog = nullptr)` in `src/server/mdl_extractor.hpp`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/lock_manager_test.cpp` and `tests/unit/mdl_extractor_test.cpp`**
  - Register `src/server/mdl_extractor.cpp` and `tests/unit/mdl_extractor_test.cpp` in `CMakeLists.txt`.
  - In `tests/unit/lock_manager_test.cpp`, add tests covering:
    - `MdlKeysAreDisjointFromTupleKeysAndUpgradeTableIdInSnapshot`: `\x00mdl:tbl:` / `\x00mdl:idx:` never collide with `0x01`/`0x02` row keys; `table_id` transitions `0 -> non-zero`; `Snapshot()` sorts deterministically by `(txn_id, kind, table_id, !granted)`.
    - `MdlAbBaCrossTableAndDualUpgradeDeadlocks`: AB-BA cross-table MDL cycle (`40P01`), same-table dual `SHARE -> EXCLUSIVE` upgrade deadlock (`40P01`), and 2-hop/3-hop `MDL <-> RowLock` mixed cycles (`40P01`).
    - `MdlSavepointRollbackReleasesPostSavepointMdlAndPgLocksRendersRelationModes`: `Savepoint` / `RollbackToSavepoint` releases post-savepoint `AccessExclusiveLock` while retaining pre-savepoint `AccessShareLock`; `MaterializeVirtualTableRows` on `pg_locks` emits `relation`/`AccessShareLock`/`AccessExclusiveLock` (including `NULL` `relation` when `table_id == 0`) and `object`.
  - Create `tests/unit/mdl_extractor_test.cpp` covering `SELECT` (joins, CTE shadowing real table vs CTE referencing base table, `WHERE`/`SELECT`/scalar/`IN`/`EXISTS` subqueries, `UNION`), `INSERT`/`UPDATE`/`DELETE`, `EXPLAIN`, named & bare `ANALYZE`, `CREATE/DROP TABLE|INDEX`, `pg_catalog` bypass vs `information_schema` NOT bypassed, deduplication + `EXCLUSIVE > SHARE` merge, and canonical `(kind, schema, name)` ordering.

- [ ] **Step 2: Verify compilation fails before implementation (RED)**
  - Run `cmake --build build --target rocksql_unit_tests` and confirm failure on missing `LockResourceKind` and `mdl_extractor.hpp`.

- [ ] **Step 3: Implement `LockManager` MDL support, `pg_locks` rendering, and `MdlExtractor`**
  - Implement `LockResourceKind`, key encoders, `Acquire` trailing `kind`, `table_id` refresh on grant, `HasWaiterOnKey`, and deterministic `Snapshot()` sorting in `src/txn/lock_manager.{hpp,cpp}`.
  - Update `MaterializePgLocks` in `src/catalog/pg_catalog/live_tables.cpp` per Spec Section 4.1.
  - Implement `src/server/mdl_extractor.{hpp,cpp}` per Spec Section 4.2 (handling all `ast::Statement` and expression/table-ref variants cleanly; skipping `pg_catalog` and unshadowed virtual `pg_catalog` tables; NOT skipping `information_schema`).

- [ ] **Step 4: Build and run targeted + non-E2E tests**
  - `cmake --build build` (0 warnings).
  - `ctest --test-dir build -R "LockManagerTest|MdlExtractorTest|VirtualCatalogTest" --timeout 30 --output-on-failure` (100% PASS).

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/txn/lock_manager.hpp src/txn/lock_manager.cpp src/catalog/pg_catalog/live_tables.cpp src/server/mdl_extractor.hpp src/server/mdl_extractor.cpp tests/unit/lock_manager_test.cpp tests/unit/mdl_extractor_test.cpp`
  - `git commit -m "feat(lock): add unified LockManager MDL support, pg_locks relation rendering, and MdlExtractor"`

---

### Task 2: Multi-Txn `Catalog` Overlays, `created_commit_ts` Index Visibility, and Persistent Deferred Drop Queue

**Files:**
- Modify: `src/catalog/catalog_types.hpp:56-140`
- Modify: `src/catalog/catalog_codec.hpp`
- Modify: `src/catalog/catalog_codec.cpp:50-140,680-726`
- Modify: `src/catalog/catalog.hpp:83-481`
- Modify: `src/catalog/catalog.cpp:385-2192`
- Modify: `src/txn/txn_manager.hpp:60-178`
- Modify: `src/txn/txn_manager.cpp:550-720,1335-1690`
- Modify: `src/optimizer/optimizer.hpp`
- Modify: `src/optimizer/optimizer.cpp`
- Modify: `src/optimizer/index_selection.hpp`
- Modify: `src/optimizer/index_selection.cpp:390-455,660-705`
- Modify: `src/server/database.cpp:120-190`
- Test: `tests/unit/catalog_test.cpp` (modify)
- Test: `tests/unit/catalog_index_test.cpp` (modify if needed)

**Interfaces:**
- Consumes: `RocksEngine`, `CommitWatermarkTracker`, `SsiManager`, `LockManager` from existing codebase.
- Produces:
  - `IndexCatalogEntry::created_commit_ts = 0` and `struct DeferredDropEntry { uint64_t drop_id = 0; uint64_t drop_ts = 0; std::vector<std::pair<std::string, std::string>> data_delete_ranges; };`
  - `SerializeDeferredDropJson` / `DeserializeDeferredDropJson` in `src/catalog/catalog_codec.{hpp,cpp}`
  - `class ScopedCatalogTxnView` (RAII `thread_local uint64_t` viewer ID) in `src/catalog/catalog.{hpp,cpp}`
  - Multi-txn `Catalog::txn_overlays_` + monotonic persisted ID helpers (`ComputeMonotonicNextTableIdToPersist`, `ComputeMonotonicNextIndexIdToPersist`)
  - `Catalog::DropTable(schema, name, if_exists, TxnManager* txn_mgr = nullptr)` and `Catalog::DropIndex(schema, index_name, if_exists, TxnManager* txn_mgr = nullptr)`
  - `Catalog::AllocateDeferredDropId()`, `Catalog::ReclaimDeferredDrops(uint64_t safe_gc_ts)`, `Catalog::PendingDeferredDropCount()`, `Catalog::HasReclaimableDeferredDrops(uint64_t safe_gc_ts)`
  - `Catalog::ApplyTxnOverlayCommit(uint64_t txn_id, uint64_t commit_ts = 0, std::optional<DeferredDropEntry> committed_drop = std::nullopt)`
  - `TxnManager::AllocateLockOwnerId()` and `TxnManager::Begin(..., std::optional<uint64_t> preallocated_txn_id = std::nullopt)`
  - `Optimizer::Optimize(..., uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max())` and `IndexSelection::Run(..., uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max())`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/catalog_test.cpp`**
  - `ConcurrentPerTxnOverlaysIsolateViewsAndPersistMonotonicIdsOutOfOrder`: `T1` creates `t1` (`tid=1`), `T2` creates `t2` (`tid=2`); verify `ScopedCatalogTxnView(T1)` sees `t1` and NOT `t2`, `ScopedCatalogTxnView(T2)` sees `t2` and NOT `t1`, viewer `0` sees neither; commit `T2` BEFORE `T1`, reopen `Catalog::Load()`, and verify `seq:next_table_id` did NOT regress (next created table gets `tid=3`!).
  - `IndexCreatedCommitTsJsonRoundTripAndOptimizerVisibility`: verify `created_commit_ts` persists through `Catalog::Load()` (and legacy JSON without `"created_commit_ts"` defaults to `0`), `Catalog::CreateIndex` stamps `created_commit_ts == commit_ts`, and `Optimizer::Optimize` skips the index when `snapshot_read_ts < created_commit_ts` while selecting it when `snapshot_read_ts >= created_commit_ts`.
  - `DeferredDropPersistsAcrossRestartAndReclaimsAtWatermark`: drop a populated table via `Catalog::DropTable(..., txn_mgr)` while an older transaction `T1` (`read_ts < drop_ts`) is active; verify `cf_meta["gc_drop:..."]` exists, `PendingDeferredDropCount() == 1`, `ReclaimDeferredDrops(T1.read_ts)` returns `0` (`PendingDeferredDropCount()` stays `1`), reopen `Catalog::Load()` recovers `PendingDeferredDropCount() == 1`, then `ReclaimDeferredDrops(txn_mgr.CurrentTimestamp())` returns `1` (`PendingDeferredDropCount() == 0`) and `CompactData()` purges all physical `cf_data` keys!
  - Update any existing `catalog_test.cpp` assertion that expected `DropTable` / `DropIndex` / transactional `DROP` to immediately erase `cf_data` before `ReclaimDeferredDrops` / `VACUUM` so it explicitly asserts deferred drop creation + reclamation!

- [ ] **Step 2: Verify compilation fails before implementation (RED)**
  - Run `cmake --build build --target rocksql_unit_tests` and confirm missing `ScopedCatalogTxnView`, `DeferredDropEntry`, `created_commit_ts`, and `ReclaimDeferredDrops`.

- [ ] **Step 3: Implement Task 2 across `Catalog`, `catalog_codec`, `TxnManager`, `Optimizer`, and `Database`**
  - Implement `created_commit_ts` + `DeferredDropEntry` + JSON codec (hex-encoded ranges, 20-digit zero-padded `"gc_drop:"` keys).
  - Upgrade `Catalog` to `txn_overlays_` + `ScopedCatalogTxnView` + global monotonic `next_table_id_`/`next_index_id_` + atomic `persisted_next_table_id_`/`persisted_next_index_id_` + deferred drop persistence, `Catalog::Load()` recovery, and lock-free-I/O `ReclaimDeferredDrops(safe_gc_ts)`.
  - Update `TxnManager` with `AllocateLockOwnerId()`, optional `preallocated_txn_id` on `Begin`, and updated `ExecuteBarrierDdlCommit` (forcing `bump_global_ts = true` when `!plan.deferred_drop_ranges.empty()`, stamping `created_commit_ts`, writing monotonic `seq:next_*_id`, writing `gc_drop:<id>` instead of `cf_data` `DeleteRange`, passing `effective_commit_ts` + `committed_drop` to `ApplyTxnOverlayCommit`).
  - Thread `snapshot_read_ts` through `Optimizer::Optimize` -> `IndexSelection::Run` -> `SelectBestIndexForGetFilter`.
  - Update `Database::RunVacuumInternal()` to check `!catalog_->HasReclaimableDeferredDrops(safe_gc_ts)` and call `catalog_->ReclaimDeferredDrops(safe_gc_ts)` strictly BEFORE `MvccGc::RunOnce(...)`.
  - Note: Keep `Catalog::schema_lock_` temporarily compiling in Task 2 so `Session` compiles cleanly until Task 3 swaps `Session` and removes `schema_lock_`.

- [ ] **Step 4: Build and run full non-E2E test suite**
  - `cmake --build build` (0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (100% PASS).

- [ ] **Step 5: Commit**
  - `git add src/catalog/catalog_types.hpp src/catalog/catalog_codec.hpp src/catalog/catalog_codec.cpp src/catalog/catalog.hpp src/catalog/catalog.cpp src/txn/txn_manager.hpp src/txn/txn_manager.cpp src/optimizer/optimizer.hpp src/optimizer/optimizer.cpp src/optimizer/index_selection.hpp src/optimizer/index_selection.cpp src/server/database.cpp tests/unit/catalog_test.cpp tests/unit/catalog_index_test.cpp`
  - `git commit -m "feat(catalog): add per-txn overlays, index created_commit_ts visibility, and persistent deferred drop GC"`

---

### Task 3: Replace Global `schema_lock_` in `Session` / `SessionExtended` / `Catalog` with Table-Level MDL & Align Existing Tests

**Files:**
- Modify: `src/catalog/catalog.hpp` & `src/catalog/catalog.cpp` (remove global `schema_lock_`, `TryAcquireSchema*`, `TryUpgradeSchema*`, `HasActiveSchemaLockUpgrader`, and `SetOnWaiterBlockedCallback`/`AliveToken` wiring)
- Modify: `src/txn/lock_manager.hpp` & `src/txn/lock_manager.cpp` (remove unused `SetOnWaiterBlockedCallback` / `AliveToken` if no longer referenced)
- Modify: `src/server/session.hpp`
- Modify: `src/server/session.cpp`
- Modify: `src/server/session_extended.cpp`
- Modify existing tests that relied on global `schema_lock_` or tuple-only `pg_locks`:
  - `tests/unit/catalog_test.cpp`
  - `tests/unit/lock_manager_test.cpp`
  - `tests/unit/session_activity_test.cpp` (only `CatalogTryAcquireSchemaLocksAndRegistry` — keep `SharedGateInterruptibleTest` intact!)
  - `tests/integration/row_locks_deadlock_test.cpp`
  - `tests/integration/serializable_ssi_test.cpp`
  - `tests/integration/session_timeouts_activity_test.cpp`
  - `tests/integration/transactional_ddl_test.cpp`
  - `tests/e2e/test_row_locks.py`
  - `tests/e2e/test_serializable_ssi.py`
  - `tests/e2e/test_session_control.py`
  - `tests/e2e/test_transactional_ddl.py`
  - `tests/e2e/test_worker_starvation.py`

**Interfaces:**
- Consumes: `ExtractMdlTargets` (Task 1), `LockManager::Acquire` with `LockResourceKind` + `EncodeTableMdlKey`/`EncodeIndexMdlKey` (Task 1), `ScopedCatalogTxnView` + `Catalog::DropTable/DropIndex(..., txn_mgr)` (Task 2), `TxnManager::AllocateLockOwnerId()` + `Begin(..., preallocated_txn_id)` (Task 2), `Optimizer::Optimize(..., snapshot_read_ts)` (Task 2).
- Produces: Complete Table-Level MDL execution across `Session` and `SessionExtended` with zero global `Catalog::schema_lock_` remaining.

- [ ] **Step 1: Replace global `schema_lock_` in `Session` and `SessionExtended` with Table-Level MDL, and remove `Catalog::schema_lock_`**
  - In `src/server/session.{hpp,cpp}`:
    - Remove `txn_schema_lock_`, `txn_schema_excl_lock_`, `HoldsAnyTxnSchemaLock`, `UnlockTxnSchemaLocks`, `UpgradeTxnSchemaLockToExclusive`, and temporary lock release/re-acquire inside `EnsureSafeSnapshot`.
    - Add `AcquireMdlTargets(uint64_t owner_id, const std::vector<MdlLockTarget>& targets)` and `AcquireDropIndexMdl(uint64_t owner_id, const ast::DropIndexStmt& stmt)` (peek-sort-lock-verify retry loop, bounded to 8 retries returning `40001` on pathological churn, unwinding via `CaptureUndoMark`/`RollbackToUndoMark` on retry!).
    - Add RAII `ScopedLockOwnerGuard` releasing `owner_id` on exit unless disarmed when transferred to `Transaction`.
    - `ExecuteBegin`: zero MDL acquired at `BEGIN` time!
    - `ExecuteInActiveTxn`: install `ScopedCatalogTxnView(active_txn_->txn_id())`; run `EnsureSafeSnapshot` BEFORE MDL for `DEFERRABLE`; acquire MDL under `active_txn_->txn_id()` (calling `CommitStatement()` after DDL inside `IN_TXN` too so acquired `AccessExclusiveLock` is promoted past `stmt_undo_mark`, and `RollbackStatement()` on failure!).
    - `ExecuteInIdleState` & `ExecuteExplain` (`IDLE`):
      - Two-phase `IDLE` `DEFERRABLE` branch (`Begin(..., owner_id)` -> `EnsureSafeSnapshot` -> acquire MDL under `owner_id` -> bind/optimize/execute).
      - All other `IDLE` DML/SELECT/EXPLAIN ANALYZE: acquire MDL under `owner_id` BEFORE `Begin(..., owner_id)` so `read_ts_` observes all committed DDL on those tables.
      - `IDLE` DDL (`CREATE/DROP TABLE|INDEX`), `ANALYZE`, `EXPLAIN`: acquire MDL under temporary `owner_id` with `ScopedLockOwnerGuard`; pass `db_->txn_manager()` to `Catalog::DropTable` / `Catalog::DropIndex`.
    - Pass `txn->read_ts()` (or `txn_mgr->CurrentTimestamp()` for non-`ANALYZE` `EXPLAIN`) into `Optimizer::Optimize`.
  - In `src/server/session_extended.cpp`:
    - `Session::Parse`: install `ScopedCatalogTxnView` when `IN_TXN`, downgrade extracted MDL targets to `SHARE`, acquire transiently (under `active_txn_->txn_id()` guarded by `CaptureUndoMark`/`RollbackToUndoMark` in `IN_TXN`, or temporary `owner_id` in `IDLE`) so `Parse` NEVER holds `EXCLUSIVE` locks or leaks locks into `EnsureSafeSnapshot()`.
    - `Session::ExecutePortal`: install `ScopedCatalogTxnView` when `IN_TXN`, handle `DEFERRABLE` before MDL, acquire full MDL targets, pass `read_ts` to `Optimizer::Optimize`, and promote/rollback statement locks properly.
  - Remove `Catalog::schema_lock_` and its obsolete `TryAcquireSchema*`/`TryUpgradeSchema*`/`HasActiveSchemaLockUpgrader` methods from `src/catalog/catalog.{hpp,cpp}`, and clean up obsolete `SetOnWaiterBlockedCallback`/`AliveToken` in `LockManager`.

- [ ] **Step 2: Align existing tests to Table-Level MDL and `pg_locks` `relation`/`object` entries**
  - Update existing tests that specifically used unrelated-table `CREATE TABLE` to force blocking on global `schema_lock_` so they run DDL on the **held table** (`DROP TABLE <held_tbl>` or `CREATE INDEX ... ON <held_tbl>`).
  - Update existing `pg_locks` queries that asserted tuple-only counts/rows to filter `WHERE locktype = 'tuple'` (or assert both `'relation'` and `'tuple'` rows cleanly).
  - Replace obsolete `Catalog::TryAcquireSchema*` / `HasActiveSchemaLockUpgrader` unit tests with `LockManager` MDL equivalents (keeping `SharedGate` primitive tests in `session_activity_test.cpp` intact!).

- [ ] **Step 3: Build, lint, and verify ALL existing unit, integration, SLT, and E2E tests pass 100%**
  - `cmake --build build` (0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (100% PASS).
  - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (clean).
  - `ctest --test-dir build -L e2e -V --timeout 60 --output-on-failure` (100% PASS).

- [ ] **Step 4: Commit**
  - `git add src/ tests/`
  - `git commit -m "feat(txn): replace global Catalog::schema_lock_ with unified Table-Level MDL"`

---

### Task 4: Dedicated Phase 3.3 Integration & Live TCP E2E Test Suites

**Files:**
- Create: `tests/integration/table_mdl_deferred_drop_test.cpp`
- Modify: `CMakeLists.txt:185-205`
- Create: `tests/e2e/test_table_mdl.py`

**Interfaces:**
- Consumes: `Database`, `Session`, `Catalog::PendingDeferredDropCount()`, `Catalog::ReclaimDeferredDrops()`, `pg_catalog.pg_locks`, `rocksql-server`, `tests/e2e/conftest.py` (`server_factory`).
- Produces: Dedicated Tier 1b integration suite (`TableMdlDeferredDropTest`) and Tier 3 live TCP E2E suite (`tests/e2e/test_table_mdl.py`).

- [ ] **Step 1: Write `tests/integration/table_mdl_deferred_drop_test.cpp` and register it in `CMakeLists.txt`**
  - `LongTxnOnTable1DoesNotBlockDdlOnTable2OrDmlOnTable3`: Session 1 opens `BEGIN; SELECT * FROM t1;`; Session 2 runs `CREATE TABLE t2`, `INSERT INTO t2`, `CREATE INDEX idx_t2 ON t2(v)`, `DROP INDEX idx_t2`, and `DROP TABLE t2` immediately with zero blocking; Session 3 concurrently executes `INSERT`/`SELECT` on `t3` (verifying zero head-of-line blocking!).
  - `ConcurrentDisjointTransactionalDdlIsIsolatedAndAtomic`: Session 1 (`BEGIN; CREATE TABLE tx_a ...; INSERT INTO tx_a ...`) and Session 2 (`BEGIN; CREATE TABLE tx_b ...; INSERT INTO tx_b ...`) run concurrently; verify neither sees the other's uncommitted table via `SELECT` or `pg_class`, commit `tx_b` BEFORE `tx_a`, verify both survive reopen and monotonic `seq:next_table_id` holds.
  - `SameTableMdlBlockingAbBaDeadlockAndCrossLayerRowLockDeadlock`:
    - Shared MDL on `t1` blocks `DROP TABLE t1` (visible in `pg_locks` as `locktype = 'relation'`, `AccessExclusiveLock`, `granted = false`) until Session 1 commits.
    - Cross-table AB-BA MDL deadlock (`T1` holds `t1` SHARE, requests `t2` EXCLUSIVE; `T2` holds `t2` SHARE, requests `t1` EXCLUSIVE -> strictly one `40P01`).
    - Multi-hop `MDL <-> RowLock` deadlock (`T1` holds row lock on `t1.id=1` and requests `t2` EXCLUSIVE MDL; `T2` holds `t2` SHARE MDL and waits on row lock `t1.id=1` -> strictly one `40P01`).
    - Concurrent `CREATE INDEX` / `DROP INDEX` on the same table serializes cleanly without deadlock or catalog corruption.
  - `OlderSnapshotSkipsNewIndexCreatedCommitTsAndRaises40001OnBackfillUpdate`:
    - `T1` (`REPEATABLE READ`) begins on `t1` (`read_ts = R`); `T2` runs `CREATE INDEX idx_t2_v ON t2(v)` (`created_commit_ts > R`).
    - Verify `T1`'s `EXPLAIN SELECT * FROM t2 WHERE v = 20` chooses `SeqScan` (NOT `IndexScan`) and returns the exact pre-index row; `T1`'s `INSERT INTO t2` of a new key succeeds; an older `REPEATABLE READ` `T1b` attempting `UPDATE`/`DELETE` on an existing row indexed at `created_commit_ts > T1b.read_ts` raises standard OCC `40001` (Option 1); meanwhile fresh `T3` (`read_ts >= created_commit_ts`) chooses `IndexScan` on `idx_t2_v` and `READ COMMITTED` `UPDATE` succeeds!
  - `DeferredDropWatermarkGatingCrashRecoveryAndPhysicalReclamation`:
    - Populate `t2` with rows + secondary index; open `T1` (`BEGIN; SELECT * FROM t1;`) pinning `OldestActiveReadTs() < drop_ts`; `T2` runs `DROP TABLE t2` (instant, `PendingDeferredDropCount() == 1`).
    - Run `VACUUM` while `T1` is open -> `PendingDeferredDropCount()` stays `1` (physical `cf_data` keys still present).
    - Close and reopen `Database` (simulating crash before GC) -> `PendingDeferredDropCount() == 1` recovered cleanly from `cf_meta["gc_drop:..."]`.
    - Run `VACUUM` after reopen (no older snapshot) -> `PendingDeferredDropCount() == 0` and direct RocksDB `NewDataIterator` scan over `t2`'s prefix confirms **0** physical keys remain!

- [ ] **Step 2: Write `tests/e2e/test_table_mdl.py`**
  - `test_table_mdl_zero_head_of_line_blocking_and_pg_locks`: 3 live TCP `psycopg` connections proving long `BEGIN` on `t1` + concurrent `CREATE/DROP TABLE|INDEX` on `t2` + DML on `t3` run concurrently with zero stall, and `pg_locks` displays `locktype = 'relation'` with `AccessShareLock` / `AccessExclusiveLock` joined with `pg_class`.
  - `test_table_mdl_abba_and_cross_layer_deadlocks_over_wire`: live TCP AB-BA cross-table MDL deadlock (`40P01`) and `MDL <-> RowLock` deadlock (`40P01`) with deadlock-free `try/finally` cleanup.
  - `test_table_mdl_index_visibility_and_deferred_drop_restart_vacuum`: live TCP verification of `CREATE INDEX` `created_commit_ts` `SeqScan` fallback for older `REPEATABLE READ` snapshot + `IndexScan` for newer snapshot, and `DROP TABLE` surviving `server.restart()` followed by `VACUUM` cleanup.

- [ ] **Step 3: Full 3-tier verification & lint**
  - `cmake --build build` (0 warnings).
  - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (clean).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (100% PASS).
  - `ctest --test-dir build -L e2e -V --timeout 60 --output-on-failure` (100% PASS).

- [ ] **Step 4: Commit**
  - `git add CMakeLists.txt tests/integration/table_mdl_deferred_drop_test.cpp tests/e2e/test_table_mdl.py`
  - `git commit -m "test(txn): add Table-Level MDL and deferred physical drop integration and E2E tests"`
