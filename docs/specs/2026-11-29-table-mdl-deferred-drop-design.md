# Phase 3.3: Table-Level MDL (Metadata Lock) & Deferred Physical Drop Cleanup Design

**Date:** 2026-11-29
**Status:** Ready for User Approval (Builder Check Passed & All 5 Points Resolved)
**Scope:** Replace `Catalog`'s global `schema_lock_` (`SharedGate`) with table-level Metadata Locks (MDL) unified inside `LockManager`, upgrade `Catalog`'s transactional DDL overlay to per-transaction isolation (`txn_overlays_`), enforce PostgreSQL-style index snapshot visibility (`IndexCatalogEntry::created_commit_ts`), and decouple logical `DropTable`/`DropIndex` metadata removal from physical `DeleteRange` + compaction via a crash-safe persistent deferred drop queue (`cf_meta["gc_drop:..."]`).

---

## 1. Intent & Why

Today `Catalog` coordinates DDL vs DML using a single database-wide `SharedGate schema_lock_` and a singleton `active_txn_overlay_`:
1. **Whole-database head-of-line blocking:** `BEGIN;` eagerly acquires global shared `schema_lock_`. If Session A holds a long transaction touching only table `t1`, Session B running `CREATE TABLE t2`, `DROP TABLE t2`, `CREATE INDEX ... ON t2`, or `DROP INDEX ...` blocks on Session A. Because `SharedGate` is writer-preferring, Session C querying unrelated table `t3` then stalls behind Session B — freezing the entire database.
2. **Serialized transactional DDL across unrelated tables:** Two transactions running `BEGIN; CREATE TABLE t1 ...` and `BEGIN; CREATE TABLE t2 ...` cannot run concurrently because of the global exclusive lock and singleton `active_txn_overlay_`.
3. **Synchronous `DeleteRange` inside DDL commits:** `DropTable` / `DropIndex` immediately write `cf_data` `WriteBatch::DeleteRange` tombstones in the DDL commit path, coupling drop latency to keyspace range deletion and risking range tombstones beneath older snapshots if global blocking were relaxed.

### Goals
- **Eliminate cross-table head-of-line blocking:** A long transaction on `t1` must never block DDL (`CREATE/DROP TABLE|INDEX`) on unrelated table `t2`, nor stall DML/SELECT on `t3`.
- **Concurrent transactional DDL on disjoint tables:** Support concurrent `BEGIN ... CREATE/DROP TABLE|INDEX ... COMMIT` across unrelated tables via per-transaction `TxnCatalogOverlay` isolation (`ScopedCatalogTxnView`), with zero uncommitted DDL leakage between sessions.
- **Unified deadlock detection & `pg_locks` observability:** Unify table/index-level MDL into `LockManager` so `MDL <-> MDL` (AB-BA across tables), dual same-table `SHARE -> EXCLUSIVE` upgrades, and multi-hop `MDL <-> RowLock` cycles are all detected instantaneously (`40P01`) by one Wait-For Graph, and exposed live in `pg_catalog.pg_locks` (`locktype = 'relation'` / `'object'`, `mode = 'AccessShareLock'` / `'AccessExclusiveLock'`).
- **Exact MVCC index snapshot safety (`created_commit_ts`):** Prevent older active snapshots (`read_ts < idx.created_commit_ts`) from scanning an index backfilled after their snapshot started (automatically falling back to `SeqScan`). `SELECT`, `INSERT` (new keys), and `READ COMMITTED` DML succeed cleanly; `REPEATABLE READ` / `SERIALIZABLE` `UPDATE`/`DELETE` on an existing row whose index entry was just backfilled at `created_commit_ts > read_ts` naturally raises standard OCC `40001` (`SERIALIZATION_FAILURE`, confirmed Option 1 — zero extra state in `TxnWriteBuffer` or `ValidateTxnMvccWrites`).
- **Crash-safe deferred physical drop cleanup (`cf_meta["gc_drop:<id>"]`):** `DropTable` / `DropIndex` (both autocommit and transactional) allocate a monotonic commit timestamp (`drop_ts`) advancing `global_ts` so any pre-existing active snapshot satisfies `safe_gc_ts < drop_ts`, atomically remove metadata, and persist a deferred drop record containing `drop_ts` and half-open `cf_data` ranges; `Database::RunVacuum()` and background `GcLoop()` physically issue `DeleteRange` + `CompactData()` once `safe_gc_ts >= drop_ts`, surviving crashes without leaking orphan data.

### Non-Goals
- **No `ALTER TABLE` or `LOCK TABLE` SQL syntax:** DDL scope remains `CREATE/DROP TABLE` and `CREATE/DROP [UNIQUE] INDEX`.
- **No online non-blocking `CREATE INDEX CONCURRENTLY`:** `CREATE INDEX` acquires `AccessExclusiveLock` on its target table (concurrent operations on *other* tables remain unblocked).
- **No multi-schema `CREATE SCHEMA` / `DROP SCHEMA` MDL:** Normalized schema defaults to `"public"` (and skips virtual `pg_catalog` only; `information_schema` is NOT skipped because `Binder` permits ordinary persistent user tables there).

### Anti-Goals
- Never leak uncommitted transactional DDL from one transaction's overlay to another concurrent session.
- Never allow `seq:next_table_id` or `seq:next_index_id` persisted in `cf_meta` to move backwards when concurrent DDL transactions commit out of ID-allocation order.
- Never allow a deferred `DeleteRange` to execute while any active snapshot could still be older than `drop_ts` (`safe_gc_ts < drop_ts`).
- Never block `pg_catalog.pg_stat_activity`, `pg_catalog.pg_locks`, or `pg_catalog.pg_class` admin reads behind user-table MDL writers.

---

## 2. Approaches Considered

### Approach A: Unified `LockManager`-Backed Table-Level MDL + Per-Txn `TxnCatalogOverlay` + Persistent Deferred Drop Queue *(Selected)*
- Add `LockResourceKind` (`TUPLE`, `RELATION`, `OBJECT`) and disjoint `\x00`-prefixed MDL key namespaces to existing `LockManager`.
- Extract canonical sorted `(kind, schema, name, mode)` targets from each parsed SQL AST before binding (`MdlExtractor`), acquiring MDL on demand and holding it across the statement (`IDLE`) or transaction (`IN_TXN`, with savepoint undo via `LockManager`).
- Upgrade `Catalog`'s singleton `active_txn_overlay_` to `std::unordered_map<uint64_t, std::unique_ptr<TxnCatalogOverlay>>` paired with `ScopedCatalogTxnView` (`thread_local` viewer `txn_id`).
- Add `IndexCatalogEntry::created_commit_ts` enforced by `IndexSelection`.
- Persist deferred physical drop records in `cf_meta["gc_drop:<20-digit-id>"]`, recovered on `Catalog::Load()` and reclaimed by `Catalog::ReclaimDeferredDrops(safe_gc_ts)` inside `Database::RunVacuumInternal()` prior to `MvccGc::RunOnce()`.
- **Trade-off:** Adds a lightweight pure-memory AST walk prior to `Binder::Bind()` and upgrades `Catalog`'s overlay map + updates existing tests that assumed global `schema_lock_` blocking or tuple-only `pg_locks`. In return, we get complete multi-hop deadlock detection across MDL and row locks, standard PostgreSQL `pg_locks` output, concurrent disjoint transactional DDL, and crash-safe deferred physical cleanup with zero lock-manager duplication.

### Approach B: Standalone Per-Table `SharedGate` Map (`MdlManager`) *(Rejected)*
- Maintain a map of per-table `SharedGate` instances inside `Catalog` separate from `LockManager`.
- **Why rejected:** Cannot detect cross-table `MDL <-> MDL` AB-BA deadlocks or multi-hop `MDL <-> RowLock` cycles, and cannot expose relation locks in `pg_locks` without re-implementing a duplicate WFG, wait table, savepoint undo log, and snapshot exporter alongside `LockManager`.

### Approach C: Keep Global `schema_lock_` + Deferred Drop Cleanup Only *(Rejected)*
- Move `DeleteRange` to background GC while retaining global `schema_lock_`.
- **Why rejected:** Leaves the primary bottleneck completely unsolved — a long transaction on `t1` plus DDL on `t2` still stalls the entire database.

---

## 3. Global Lock Hierarchy & Concurrency Invariants

Phase 3.3 **removes `Catalog::schema_lock_` (`SharedGate`)** and its cross-module `SetOnWaiterBlockedCallback` / `AliveToken` bridge, yielding an even cleaner strict acyclic lock DAG:

```text
1. Unified Lock Acquisition (`LockManager::State::mu` — independent leaf mutex):
     - Acquired by `Session` strictly BEFORE binding/executing statements or
       locking `Catalog::cache_mu_` / entering `TxnManager`'s commit pipeline.
     - `LockManager::Acquire` NEVER holds `Catalog::cache_mu_` or `TxnManager`
       locks; its only nested mutex is `WorkerPool::mu_` via `ScopedBlockingWait`.
     - Released strictly AFTER `Catalog::ApplyTxnOverlayCommit()` (on commit) or
       `Catalog::AbortTxnOverlay()` (on rollback/abort) so woken MDL waiters
       ALWAYS observe finalized catalog metadata AND durable RocksDB state.

2. Catalog & Commit Pipeline:
     - `Catalog::cache_mu_` -> `Catalog::seq_mu_` (leaf)
     - `Catalog::cache_mu_` -> `[TxnManager Active Leader Role]` (`CreateIndex`
       `CommitExternalBatch`)
     - `[TxnManager Active Leader Role]` -> `SsiManager::State::mu`
                                         -> `ActiveTxnRegistry::mu` (leaf)
     - `[TxnManager Active Leader Role]` -> `CommitWatermarkTracker::mu_` (leaf)
     - `Catalog::pending_drops_mu_` (leaf, never nested with `cache_mu_` or
       `LockManager::State::mu`, or protected under `cache_mu_` strictly before
       releasing `cache_mu_` prior to RocksDB `WriteBatch` in `ReclaimDeferredDrops`).
```

**Critical ordering invariants:**
1. **`Catalog` methods still NEVER acquire MDL internally** (preserving zero self-deadlock and allowing standalone unit tests to call `Catalog` directly).
2. **`PrepareTxnOverlayCommit(txn_id)` runs BEFORE entering `TxnManager`'s commit pipeline**; **`ApplyTxnOverlayCommit(txn_id, commit_ts)` runs AFTER releasing the Active Leader role and BEFORE `LockManager::ReleaseAll(txn_id)`**.
3. **`AbortTxnOverlay(txn_id)` runs BEFORE `TxnManager::Abort()` -> `LockManager::ReleaseAll(txn_id)`**.
4. **In `Database::RunVacuumInternal()`:** `ReclaimDeferredDrops(safe_gc_ts)` acquires `gc_run_mu_` (outermost GC mutex), snapshots eligible entries under `Catalog::cache_mu_` (unlocking `cache_mu_` BEFORE calling `engine_->WriteBatch(...)`), and removes reclaimed entries under `cache_mu_` ONLY after `WriteBatch` succeeds — never holding `cache_mu_` across disk I/O!

---

## 4. Detailed Component Design

### 4.1 Unified MDL Support in `LockManager` (`src/txn/lock_manager.{hpp,cpp}`) & `pg_locks` (`src/catalog/pg_catalog/live_tables.cpp`)

1. **Extend `LockManager` types:**
   ```cpp
   enum class LockResourceKind : uint8_t {
     TUPLE = 0,     // Row lock: pg_locks locktype='tuple', mode='ShareLock'/'ExclusiveLock'
     RELATION = 1,  // Table MDL: pg_locks locktype='relation', mode='AccessShareLock'/'AccessExclusiveLock'
     OBJECT = 2,    // Index-name MDL: pg_locks locktype='object', mode='AccessShareLock'/'AccessExclusiveLock'
   };
   ```
   - Add `LockResourceKind kind = LockResourceKind::TUPLE;` to `LockSnapshotEntry` and `LockBucket`.
   - Add canonical disjoint key encoders (leading `\x00` byte guarantees zero collision with `KeyCodec::kTablePrefix (0x01)` and `KeyCodec::kIndexPrefix (0x02)`):
     - `static std::string EncodeTableMdlKey(std::string_view norm_schema, std::string_view table_name);` → `"\x00mdl:tbl:" + norm_schema + "\x00" + table_name`
     - `static std::string EncodeIndexMdlKey(std::string_view norm_schema, std::string_view index_name);` → `"\x00mdl:idx:" + norm_schema + "\x00" + index_name`
   - Extend `LockManager::Acquire` with trailing defaulted parameter `LockResourceKind kind = LockResourceKind::TUPLE`:
     - When `bucket.holders.empty() && bucket.waiters.empty()`, set `bucket.kind = kind` and `bucket.table_id = table_id`.
     - When `bucket.table_id == 0 && table_id != 0`, upgrade `bucket.table_id = table_id` on grant so `pg_locks` resolves `relation` OID as soon as a known table ID touches the bucket.
   - Add convenience observability helper `[[nodiscard]] bool HasWaiterOnKey(std::string_view logical_key) const;` (and `HasWaitingRequest(uint32_t table_id, LockResourceKind kind)` if helpful) for deterministic concurrency tests without sleeps.
   - Remove obsolete `SetOnWaiterBlockedCallback` and `AliveToken` bridge (no longer needed once `SharedGate` is gone; keep `HasWaiterForHolder` if retained by unit tests, or clean up cleanly).

2. **`pg_catalog.pg_locks` Rendering (`src/catalog/pg_catalog/live_tables.cpp`):**
   - For `entry.kind == LockResourceKind::TUPLE`:
     - `locktype = "tuple"`, `relation = PgTableOid(entry.table_id)`, `mode = EXCLUSIVE ? "ExclusiveLock" : "ShareLock"`. (100% unchanged!)
   - For `entry.kind == LockResourceKind::RELATION`:
     - `locktype = "relation"`, `relation = (entry.table_id != 0) ? PgTableOid(entry.table_id) : NULL`, `mode = EXCLUSIVE ? "AccessExclusiveLock" : "AccessShareLock"`.
   - For `entry.kind == LockResourceKind::OBJECT`:
     - `locktype = "object"`, `relation = (entry.table_id != 0) ? PgTableOid(entry.table_id) : NULL`, `mode = EXCLUSIVE ? "AccessExclusiveLock" : "AccessShareLock"`.
   - `SsiManager` `SIReadLock` rows remain unchanged (`locktype = "tuple" | "relation"`, `mode = "SIReadLock"`).
   - Sorting in `LockManager::Snapshot()`: sort deterministically by `(txn_id, kind, table_id, !granted)`.

3. **Standalone Lock-Owner IDs for `IDLE` Statements (`TxnManager::AllocateLockOwnerId()`):**
   - Add `[[nodiscard]] uint64_t AllocateLockOwnerId() noexcept { return next_txn_id_.fetch_add(1, std::memory_order_relaxed); }` on `TxnManager`.
   - For `IN_TXN` statements, MDL locks are acquired under `active_txn_->txn_id()` (sharing the exact same `txn_id` in `LockManager` as row locks, so `MDL <-> RowLock` deadlocks form a single cycle on `txn_id`!).
   - For `IDLE` autocommit DML/SELECT: allocate a lock owner ID OR pass `explicit_txn_id` into `TxnManager::BeginWithTxnId(...)` (so `IDLE` autocommit MDL acquired BEFORE `Begin()` shares the exact same `txn_id` as the auto-commit transaction's row locks — eliminating any chance of an `IDLE` autocommit statement self-conflicting or hiding an `MDL <-> RowLock` cycle!).
   - For `IDLE` DDL (`CREATE/DROP TABLE|INDEX`), `ANALYZE`, `EXPLAIN`, and `IDLE` `Parse`: allocate a temporary `owner_id = txn_mgr->AllocateLockOwnerId()` owned by an RAII `ScopedLockOwner` guard that calls `lock_manager->ReleaseAll(owner_id)` on scope exit!
   - **Important:** When `Begin()` is given a pre-allocated `txn_id` (via `Begin(..., std::optional<uint64_t> preallocated_txn_id = std::nullopt)`), `~Transaction()` / `Commit()` / `Abort()` automatically call `lock_manager_->ReleaseAll(txn_id)` on exit (and if `Begin()` is never reached due to an error, the RAII guard releases `owner_id` cleanly!).

### 4.2 AST Target Extractor (`src/server/mdl_extractor.hpp`, `.cpp`)

```cpp
struct MdlLockTarget {
  LockResourceKind kind = LockResourceKind::RELATION;
  std::string schema;  // Normalized: empty -> "public"
  std::string name;
  RowLockMode mode = RowLockMode::SHARE;
};

// Recursively walks `stmt` and returns deduplicated, mode-merged (`EXCLUSIVE >
// SHARE`), canonically sorted `(kind, schema, name)` MDL targets.
// Skips `pg_catalog` system schema and unqualified virtual pg_catalog table
// names when no user table shadows them in `catalog`. (`information_schema` is
// NOT skipped because `Binder` permits persistent user tables in it.)
[[nodiscard]] std::vector<MdlLockTarget> ExtractMdlTargets(
    const ast::Statement& stmt, const Catalog* catalog = nullptr);
```

**Extraction rules:**
- `CreateTableStmt` → `{RELATION, norm(schema), table_name, EXCLUSIVE}`.
- `DropTableStmt` → `{RELATION, norm(schema), table_name, EXCLUSIVE}`.
- `CreateIndexStmt` → `{RELATION, norm(schema), table_name, EXCLUSIVE}` + `{OBJECT, norm(schema), index_name, EXCLUSIVE}`.
- `DropIndexStmt` → handled by `Session::AcquireDropIndexMdl(...)` using the peek-sort-lock-verify retry loop:
  1. Peek `Catalog::GetIndex(schema, index_name)` (respecting current `ScopedCatalogTxnView`) to find owning `(tbl_schema, tbl_name, table_id)`.
  2. Build targets `{OBJECT, norm(schema), index_name, EXCLUSIVE}` + (if found) `{RELATION, tbl_schema, tbl_name, EXCLUSIVE}`, sort canonically `(kind, schema, name)` (matching `CreateIndexStmt` order!), and acquire under statement undo mark.
  3. Re-verify `Catalog::GetIndex(schema, index_name)`: if it still matches the same `(tbl_schema, tbl_name, table_id)` (or both absent), done! Otherwise unwind to the pre-step undo mark and retry (bounded retries, e.g., up to 8, failing with `40001` if pathological infinite churn).
- `SelectStmt` → track in-scope CTE names (`with_clause`, supporting nested CTEs without misclassifying CTE references as base tables); walk `from_clause` (`TableRef`, `JoinExpr`, `SubqueryRef`), `where_clause`, `select_list`, `group_by`, `having_clause`, `order_by`, `set_op` branches, and all nested subquery expressions (`SubqueryExpr`, `ExistsExpr`, `InSubqueryExpr`, `AnyAllExpr` if present). All base tables receive `SHARE`.
- `InsertStmt` → target table (`SHARE`) + recurse into `source` `SelectStmt` / `values` subqueries.
- `UpdateStmt` / `DeleteStmt` → target table (`SHARE`) + recurse into `assignments` / `where_clause` subqueries.
- `ExplainStmt` → recurse into inner `stmt`.
- `AnalyzeStmt` → if `table.has_value()`, `{RELATION, norm(schema), table_name, SHARE}`; if bare `ANALYZE;`, enumerate `catalog->ListTables()` and emit `{RELATION, tbl->schema_name, tbl->table_name, SHARE}` for each.
- `BeginStmt`, `CommitStmt`, `RollbackStmt`, `SavepointStmt`, `RollbackToSavepointStmt`, `ReleaseSavepointStmt`, `SetGucStmt`, `SetSessionCharacteristicsStmt`, `ShowGucStmt`, `VacuumStmt` → empty vector (0 MDL locks!).
- **Virtual table bypass:** If `schema == "pg_catalog"`, skip. If `schema.empty()` and `LookupVirtualCatalogTable(name) != nullptr` and `catalog != nullptr && !catalog->GetTable("public", name).ok()`, skip so admin queries (`SELECT * FROM pg_stat_activity`, `SELECT * FROM pg_locks`, `SELECT * FROM pg_class`) NEVER acquire user-table MDL! Do NOT skip `information_schema`, because `Binder` permits ordinary persistent user tables there.

### 4.3 Multi-Transaction `TxnCatalogOverlay`, `ScopedCatalogTxnView` & Monotonic ID Persistence (`src/catalog/catalog.{hpp,cpp}`)

1. **`ScopedCatalogTxnView` (`src/catalog/catalog.hpp`, `.cpp`):**
   - Lightweight `thread_local uint64_t tls_catalog_viewer_txn_id = 0` RAII guard restoring the previous value on exit.
   - `Catalog::GetTable`, `GetTableById`, `ListTables`, `GetIndex`, `GetTableStats`, `AllocateRowId` resolve the active viewer overlay via `txn_overlays_.find(CurrentCatalogViewerTxnId())`.
   - When `viewer_txn_id == 0` (or has no entry in `txn_overlays_`), lookups read ONLY committed global maps (`tables_by_name_`, `tables_by_id_`, `indexes_by_name_`, `stats_by_table_id_`) — zero uncommitted DDL leakage across sessions!
2. **Per-Transaction `txn_overlays_` Map:**
   - Replace `std::unique_ptr<TxnCatalogOverlay> active_txn_overlay_;` with `std::unordered_map<uint64_t, std::unique_ptr<TxnCatalogOverlay>> txn_overlays_;`.
   - Remove the `if (active_txn_overlay_ != nullptr) return INTERNAL_ERROR;` rejection from `Catalog::CreateTable`, `DropTable`, `CreateIndex`, and `DropIndex` so `IDLE` DDL on `t2` executes concurrently alongside an uncommitted transactional DDL overlay on `t1`.
   - **Global monotonic ID allocation under `cache_mu_`:**
     - `CreateTableInTxn`: allocates `assigned_id = next_table_id_++` directly from `Catalog::next_table_id_` under unique `cache_mu_`, and records `ov.min_next_table_id = std::max(ov.min_next_table_id, next_table_id_)`.
     - `CreateIndexInTxn`: allocates `assigned_id = next_index_id_++` directly from `Catalog::next_index_id_` under unique `cache_mu_`, and records `ov.min_next_index_id = std::max(ov.min_next_index_id, next_index_id_)`.
     - Add atomic persisted-ID watermarks on `Catalog` (`std::atomic<uint32_t> persisted_next_table_id_`, `std::atomic<uint32_t> persisted_next_index_id_`, initialized from `cf_meta` in `Catalog::Load()`, updated via lock-free CAS in `Catalog::ComputeMonotonicNextTableIdToPersist(uint32_t min_val)` / `ComputeMonotonicNextIndexIdToPersist(uint32_t min_val)`):
       - Used inside `TxnManager::ExecuteBarrierDdlCommit` (which runs solo as Active Leader) AND inside `Catalog::CreateTable` / `CreateIndex` so `cf_meta["seq:next_table_id"]` and `cf_meta["seq:next_index_id"]` are **guaranteed strictly monotonic on disk** even when concurrent DDL transactions commit out of allocation order!
   - **Savepoint & abort cleanup:**
     - `OnTxnSavepoint(txn_id)`, `OnTxnRollbackToSavepoint(txn_id, sp_idx)`, `OnTxnReleaseSavepoint(txn_id, sp_idx)`, `HasActiveTxnOverlay(txn_id)`, `PrepareTxnOverlayCommit(txn_id)`, `ApplyTxnOverlayCommit(txn_id, commit_ts)`, and `AbortTxnOverlay(txn_id)` all operate strictly on `txn_overlays_[txn_id]`.
     - On `ApplyTxnOverlayCommit(txn_id, commit_ts)`: stamp `idx.created_commit_ts = commit_ts` on every index created in this transaction (`st.created_index_keys`) before publishing the surviving `TableCatalogEntry` into global `tables_by_id_` / `tables_by_name_`!

### 4.4 Index Snapshot Visibility Guard (`IndexCatalogEntry::created_commit_ts`)

1. **`src/catalog/catalog_types.hpp`:**
   - Add `uint64_t created_commit_ts = 0;` as a trailing defaulted field on `IndexCatalogEntry` (preserving aggregate initialization for existing tests!).
2. **`src/catalog/catalog_codec.cpp`:**
   - Serialize `"created_commit_ts": idx.created_commit_ts` in `SerializeTableJson`.
   - Deserialize optional `"created_commit_ts"` in `DeserializeIndexJson` (defaulting to `0` if absent in older JSON metadata).
3. **`Catalog::CreateIndex` & Transactional `CreateIndexInTxn`:**
   - `Catalog::CreateIndex`: inside `txn_mgr->CommitExternalBatch([&](uint64_t commit_ts, rocksdb::WriteBatch* batch) { ... })`, stamp `updated_table.indexes.back().created_commit_ts = commit_ts`, serialize `updated_table`, and put into `batch`. After commit succeeds, publish `updated_table` (with `created_commit_ts = commit_ts`) into memory!
   - `Catalog::CreateIndexInTxn`: while staged in overlay, keep `created_commit_ts = 0` so the creating transaction itself can use its own index immediately; in `CatalogCommitPlan`, record `std::unordered_set<uint64_t> created_index_keys;` and surviving table structs (or re-serialize surviving tables with newly created indexes stamped with `commit_ts` inside `TxnManager::ExecuteBarrierDdlCommit` — clean helper `Catalog::BuildDdlCommitBatchMeta(...)` that requires zero locks!).
     - Let's double check that! Inside `CatalogCommitPlan`, store `std::vector<std::shared_ptr<const TableCatalogEntry>> surviving_tables_with_new_indexes` (or simply `surviving_tables` + `created_index_keys`). Inside `TxnManager::ExecuteBarrierDdlCommit`, once `commit_ts` is assigned (and `bump_global_ts` is true whenever `has_surviving_data_writes || !plan.created_index_keys.empty() || (SERIALIZABLE && has_ddl_changes)` — wait: **CHECK THAT!** If a `REPEATABLE READ` txn runs `CREATE INDEX` on an **empty** table, `has_surviving_data_writes` is false, so `created_index_keys` being non-empty needs `bump_global_ts` OR `created_commit_ts = CurrentTimestamp()`! Stamping `created_commit_ts = bump_global_ts ? commit_ts : CurrentTimestamp()` is always exact: on an empty table, there are 0 rows to miss anyway, and on a non-empty table, backfill wrote `cf_data` entries so `has_surviving_data_writes == true` and `bump_global_ts == true`!).
     - Even cleaner: `CatalogCommitPlan` stores `std::vector<std::pair<uint32_t, std::shared_ptr<const TableCatalogEntry>>> tables_needing_commit_ts_stamp` (only non-empty when `created_index_keys` is non-empty!). Inside `ExecuteBarrierDdlCommit`, stamp `created_commit_ts = effective_ts`, serialize to `batch`, and pass `effective_ts` to `ApplyTxnOverlayCommit(txn_id, effective_ts)`!
4. **Optimizer (`src/optimizer/optimizer.{hpp,cpp}`, `src/optimizer/index_selection.{hpp,cpp}`, `src/server/session.cpp`, `src/server/session_extended.cpp`):**
   - Add `uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max()` optional parameter to `Optimizer::Optimize(...)` and `IndexSelection::Run(...)`.
   - In `SelectBestIndexForGetFilter`, skip any secondary index with `idx.created_commit_ts > snapshot_read_ts`.
   - `Session` passes `txn->read_ts()` when optimizing DML / `SELECT` / `EXPLAIN ANALYZE` / Extended Query portals (and `txn_mgr->CurrentTimestamp()` for non-`ANALYZE` `EXPLAIN` when `IDLE`).

### 4.5 Persistent Deferred Physical Drop Queue (`cf_meta["gc_drop:..."]`)

1. **Data Model (`src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.{hpp,cpp}`):**
   ```cpp
   struct DeferredDropEntry {
     uint64_t drop_id = 0;
     uint64_t drop_ts = 0;
     std::vector<std::pair<std::string, std::string>> data_delete_ranges;
   };
   ```
   - Meta key format: `Catalog::kGcDropKeyPrefix = "gc_drop:"`, formatted as `"gc_drop:" + 20-digit zero-padded drop_id` (e.g., `"gc_drop:00000000000000000001"`).
   - Codec functions in `src/catalog/catalog_codec.{hpp,cpp}`:
     - `Result<std::string> SerializeDeferredDropJson(const DeferredDropEntry& entry);` (hex-encodes `start` and `end` byte strings)
     - `Result<DeferredDropEntry> DeserializeDeferredDropJson(std::string_view json_text);`
2. **Enqueuing Deferred Drops (`Catalog::DropTable`, `Catalog::DropIndex`, `PrepareTxnOverlayCommit` / `ExecuteBarrierDdlCommit`):**
   - Update `Catalog::DropTable(..., TxnManager* txn_mgr = nullptr)` and `Catalog::DropIndex(..., TxnManager* txn_mgr = nullptr)` (default `nullptr` preserves 100% backward compatibility for standalone unit tests without a `TxnManager`, using `drop_ts = 0` directly via `engine_->WriteBatch`):
     - When `txn_mgr != nullptr` (all `Session` `IDLE` DDL paths): commit via `txn_mgr->CommitExternalBatch([&](uint64_t commit_ts, rocksdb::WriteBatch* batch) { ... })`! Inside the callback, allocate `drop_id`, build `DeferredDropEntry{drop_id, /*drop_ts=*/commit_ts, delete_ranges}`, serialize to JSON, and put `batch->Put(engine_->cf_meta(), GcDropMetaKey(drop_id), json)` in the **same atomic `WriteBatch`** as the `cf_meta` table/index metadata removal and `meta:last_commit_ts`!
     - Why advance `global_ts` on `DROP`? Any pre-existing active transaction `T1` satisfies `T1.read_ts < commit_ts == drop_ts`, so `safe_gc_ts = OldestActiveReadTs() < drop_ts` strictly defers physical `DeleteRange` while `T1` is open — even with zero intervening DML writes — and the moment `T1` closes, `safe_gc_ts = VisibleTs() >= drop_ts` immediately unlocks reclamation on the next `VACUUM` or `GcLoop` tick!
     - After commit succeeds, insert `DeferredDropEntry` into `pending_drops_` (sorted map keyed by `drop_id`) and call `engine_->NotifyDataRangeDeleted()`.
   - For Transactional DDL (`DROP TABLE` / `DROP INDEX` inside `BEGIN ... COMMIT`):
     - `PrepareTxnOverlayCommit` populates `plan.deferred_drop_ranges` (same `data_delete_ranges` vector) instead of writing `DeleteRange` directly to `cf_data`.
     - Inside `TxnManager::ExecuteBarrierDdlCommit`: whenever `!plan.deferred_drop_ranges.empty()`, force `bump_global_ts = true` (even for pure-metadata `READ COMMITTED` / `REPEATABLE READ` `DROP TABLE`/`DROP INDEX`!), allocate `drop_id` via `catalog->AllocateDeferredDropId()`, stamp `drop_ts = commit_ts`, serialize `DeferredDropEntry`, and add `batch.Put(engine_->cf_meta(), GcDropMetaKey(drop_id), json)` into the single atomic commit `WriteBatch`!
     - On `WriteBatch` success, pass the committed `std::optional<DeferredDropEntry>` into `catalog->ApplyTxnOverlayCommit(txn_id, effective_commit_ts, std::move(committed_drop))`, which adds it to `pending_drops_` and calls `engine_->NotifyDataRangeDeleted()`.
3. **Crash Recovery (`Catalog::Load`):**
   - Scan `cf_meta` keys starting with `"gc_drop:"`, deserialize each `DeferredDropEntry` into `pending_drops_`, set `next_gc_drop_id_ = max_drop_id + 1`, and if `!pending_drops_.empty()`, call `engine_->NotifyDataRangeDeleted()` so background GC wakes up after restart!
4. **Reclamation in `Catalog::ReclaimDeferredDrops(uint64_t safe_gc_ts)` & `Database::RunVacuumInternal()`:**
   - `Catalog::ReclaimDeferredDrops(uint64_t safe_gc_ts)` returns `Result<size_t>` (number of deferred drop entries reclaimed):
     1. Under shared `cache_mu_`, collect all entries in `pending_drops_` with `entry.drop_ts <= safe_gc_ts`. If empty, return `0`.
     2. Unlock `cache_mu_`! Assemble ONE `rocksdb::WriteBatch` containing every `batch.DeleteRange(engine_->cf_data(), start, end)` and `batch.Delete(engine_->cf_meta(), GcDropMetaKey(entry.drop_id))`, and execute `engine_->WriteBatch(&batch, /*sync_wal=*/false)` (Wait: use `sync_wal_` or `false`? Using `sync_wal_` ensures that if the server crashes right after `DeleteRange`, `"gc_drop:<id>"` isn't resurrected or lost inconsistently; actually in RocksDB, both `DeleteRange(cf_data)` and `Delete(cf_meta)` are in the SAME atomic `WriteBatch`, so even with `sync_wal = false` they either both replay or neither replays on WAL recovery — using `sync_wal = false` matches `MvccGc::RunOnce`'s no-fsync GC policy!).
     3. Under unique `cache_mu_`, erase the reclaimed `drop_id`s from `pending_drops_` and return `reclaimed.size()`.
   - Add observability helpers on `Catalog`:
     - `[[nodiscard]] size_t PendingDeferredDropCount() const;`
     - `[[nodiscard]] bool HasReclaimableDeferredDrops(uint64_t safe_gc_ts) const;`
   - In `Database::RunVacuumInternal()` ([src/server/database.cpp](file:///Users/by291/devel/cpp/rocksql/src/server/database.cpp)):
     - Update the idle-zero-I/O skip check to also require `!catalog_->HasReclaimableDeferredDrops(safe_gc_ts)` (so a drop that was deferred while an older snapshot was open is guaranteed to be reclaimed on the very next background GC tick once that snapshot ends!).
     - Call `auto drop_reclaim = catalog_->ReclaimDeferredDrops(safe_gc_ts);` strictly BEFORE `MvccGc::RunOnce(engine_.get(), safe_gc_ts, /*sync_wal=*/false)` so `RocksEngine::CompactData()` immediately compacts away the newly written `DeleteRange` tombstones!

### 4.6 `Session` & `SessionExtended` Integration (`src/server/session.{hpp,cpp}`, `src/server/session_extended.cpp`)

1. Remove `txn_schema_lock_`, `txn_schema_excl_lock_`, `HoldsAnyTxnSchemaLock()`, `UnlockTxnSchemaLocks()`, `UpgradeTxnSchemaLockToExclusive()`, and `EnsureSafeSnapshot`'s temporary unlock/re-lock of `txn_schema_lock_`.
2. **`BEGIN;` (`ExecuteBegin`):**
   - No longer acquires any MDL lock! Simply begins `active_txn_` via `txn_mgr->Begin(...)` (or `AND CHAIN`), leaving MDL acquisition entirely lazy per statement.
3. **Statement execution inside `IN_TXN`:**
   - Construct `ScopedCatalogTxnView catalog_view(active_txn_->txn_id());`.
   - For `SERIALIZABLE READ ONLY DEFERRABLE` before first query: call `EnsureSafeSnapshot(active_txn_.get())` **BEFORE** acquiring MDL (zero MDL held while sleeping!).
   - Extract targets via `ExtractMdlTargets(*stmt, catalog)` (or `AcquireDropIndexMdl` for `DropIndexStmt`), acquire them under `active_txn_->txn_id()` via `LockManager::Acquire(..., LockWaitPolicy::BLOCK, activity_.get(), gucs_.effective.lock_timeout_ms)`.
   - On failure (`40P01`, `55P03`, `57014`, `57P01`): roll back statement locks (`active_txn_->RollbackStatement()`), transition to `FAILED_TXN`.
   - On statement success: `active_txn_->CommitStatement()` promotes both MDL locks and row locks past `stmt_undo_mark`! (Note: for DDL statements inside `IN_TXN` that didn't write `TxnWriteBuffer`, still call `active_txn_->CommitStatement()` so newly acquired `AccessExclusiveLock` MDL is committed past `stmt_undo_mark` and retained until `COMMIT` / `ROLLBACK` / `ROLLBACK TO SAVEPOINT`!).
4. **Statement execution when `IDLE` (autocommit):**
   - Parse AST -> `ExtractMdlTargets(*stmt, catalog)`.
   - For DML / `SELECT` / `EXPLAIN ANALYZE`:
     - Allocate `owner_id = txn_mgr->AllocateLockOwnerId()`, wrap in RAII `ScopedLockOwnerGuard` (calls `ReleaseAll(owner_id)` unless disarmed when transferred to `Transaction`).
     - **Two-phase `IDLE` `DEFERRABLE` branch (`SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE`):** Matching existing `ExecuteInIdleState` / `ExecuteExplain`, when `is_deferrable_ro` is true, call `txn_mgr->BeginWithTxnId(owner_id, ...)` FIRST -> `EnsureSafeSnapshot(txn)` (holding ZERO MDL while sleeping on `SsiManager::AcquireSafeSnapshot`!) -> acquire extracted `SHARE` MDL targets under `owner_id` -> bind/optimize (with `IndexSelection` respecting `created_commit_ts > read_ts`) -> execute!
     - **All other `IDLE` modes:** Acquire all extracted MDL targets under `owner_id` BEFORE calling `txn_mgr->BeginWithTxnId(owner_id, ...)` so `read_ts_` observes all committed DDL on those tables AND row locks share `owner_id`!
   - For `IDLE` DDL (`CREATE/DROP TABLE|INDEX`), `ANALYZE`, `EXPLAIN`, `Parse`:
     - Acquire extracted MDL targets under temporary `owner_id` with RAII `ScopedLockOwnerGuard` releasing on exit.
     - Pass `db_->txn_manager()` to `Catalog::DropTable` / `Catalog::DropIndex` so `drop_ts` advances `global_ts` atomically.
5. **Extended Query (`src/server/session_extended.cpp`):**
   - **`Session::Parse` (both `IDLE` and `IN_TXN`):** `Parse` only validates/binds metadata and `ExecutePortal` re-parses and re-binds on first execution. Therefore `Parse` NEVER takes `EXCLUSIVE` DDL locks at prepare time: downgrade any extracted MDL targets to `SHARE` during `Parse`, acquire them transiently (under temporary `owner_id` when `IDLE`, or under `active_txn_->txn_id()` wrapped in `CaptureUndoMark` / `RollbackToUndoMark` when `IN_TXN` so pre-existing `active_txn_` locks are untouched while `Parse`-only locks release immediately upon `Parse` return!). This guarantees `BEGIN ... DEFERRABLE; Parse("SELECT ..."); ExecutePortal(...)` holds ZERO MDL while sleeping in `EnsureSafeSnapshot()`, and `Parse("DROP TABLE t")` does not take `AccessExclusiveLock` before `Execute`.
   - **`Session::ExecutePortal`:** Uses `ScopedCatalogTxnView` when `IN_TXN`, runs `EnsureSafeSnapshot` before MDL for `DEFERRABLE` (both `IN_TXN` and `IDLE`), extracts full MDL targets (`SHARE` or `EXCLUSIVE`) from the re-parsed AST, acquires under `active_txn_->txn_id()` (`IN_TXN`) or `owner_id` (`IDLE`), passes `read_ts` into `Optimizer::Optimize`, and calls `CommitStatement()` on success / `RollbackStatement()` on error.

---

## 5. Verification Strategy

1. **Existing Test Alignment:**
   - Update existing `pg_locks` assertions that assumed tuple-only rows (adding `WHERE locktype = 'tuple'` or verifying both `'relation'` and `'tuple'` entries).
   - Update existing DDL-blocking tests in `test_session_control.py`, `session_timeouts_activity_test.cpp`, `transactional_ddl_test.cpp`, `test_transactional_ddl.py`, and `test_worker_starvation.py` that previously used unrelated-table `CREATE TABLE` to block on global `schema_lock_` so they target the **same table** (`DROP TABLE <held_tbl>` or `CREATE INDEX ... ON <held_tbl>`), and update `catalog_test.cpp` / `lock_manager_test.cpp` for removed global `Catalog::schema_lock_`.
2. **Unit Tests (`rocksql_unit_tests`):**
   - Extend `tests/unit/lock_manager_test.cpp`: `RELATION` / `OBJECT` MDL keys disjoint from `TUPLE` keys, AB-BA cross-table MDL deadlock (`40P01`), same-table dual-upgrade MDL deadlock (`40P01`), 2-hop & 3-hop `MDL <-> RowLock` mixed deadlock (`40P01`), savepoint rollback releasing post-savepoint MDL while retaining pre-savepoint MDL, `pg_locks` `AccessShareLock` / `AccessExclusiveLock` rendering.
   - New `tests/unit/mdl_extractor_test.cpp`: verifies `ExtractMdlTargets` across `SELECT` (joins, CTEs shadowing real table names, subqueries, `UNION`), `INSERT`/`UPDATE`/`DELETE`, `EXPLAIN`, `ANALYZE`, `CREATE/DROP TABLE|INDEX`, `pg_catalog` bypass, deduplication + mode upgrade (`EXCLUSIVE > SHARE`), and deterministic canonical sorting.
   - Extend `tests/unit/catalog_test.cpp`: concurrent per-txn `TxnCatalogOverlay` isolation (`T1` & `T2` creating/dropping disjoint tables concurrently with zero cross-visibility + out-of-order commit monotonic `seq:next_table_id` / `seq:next_index_id`), `IndexCatalogEntry::created_commit_ts` JSON round-trip & backward compatibility, and persistent `DeferredDropEntry` (`cf_meta["gc_drop:..."]`) enqueue, crash-reopen recovery, watermark gating (`safe_gc_ts < drop_ts` retains, `safe_gc_ts >= drop_ts` reclaims), and `CompactData` physical purge.
3. **Integration Tests (`rocksql_integration_tests`):**
   - New `tests/integration/table_mdl_deferred_drop_test.cpp`:
     - **Zero head-of-line blocking:** Session 1 holds long `BEGIN; SELECT * FROM t1;`, Session 2 runs `CREATE TABLE t2` / `CREATE INDEX idx_t2 ON t2(v)` / `DROP INDEX idx_t2` / `DROP TABLE t2` immediately with zero blocking, and Session 3 runs `INSERT`/`SELECT` on `t3` concurrently.
     - **Concurrent disjoint transactional DDL:** Session 1 (`BEGIN; CREATE TABLE tx_a ...`) and Session 2 (`BEGIN; CREATE TABLE tx_b ...`) run, insert, query (verifying neither sees the other's uncommitted table), and commit/rollback independently.
     - **Same-table blocking & multi-hop deadlocks:** `t1` shared MDL blocks `DROP TABLE t1` until commit; cross-table AB-BA MDL deadlock (`40P01`); `MDL <-> RowLock` mixed deadlock (`40P01`); `DROP INDEX` concurrent with `CREATE INDEX` / DML on owning table.
     - **Index visibility (`created_commit_ts`):** `T1` starts `BEGIN` (`REPEATABLE READ`, `read_ts = 5`), `T2` runs `CREATE INDEX idx_v ON t2(v)` (`created_commit_ts > 5`), verify `T1`'s `EXPLAIN` & `SELECT ... WHERE v = ...` skips `idx_v` (`SeqScan`) and sees exact pre-index MVCC rows, while `T3` (`read_ts >= created_commit_ts`) uses `IndexScan` on `idx_v`!
     - **Deferred drop GC lifecycle & crash recovery:** `T1` holds older snapshot on `t1`; `T2` runs `DROP TABLE t2` (instant, `PendingDeferredDropCount() == 1`); `VACUUM` while `T1` is open leaves `PendingDeferredDropCount() == 1`; reopen DB verifies `PendingDeferredDropCount() == 1` recovered from `cf_meta`; `VACUUM` after reopen reclaims `PendingDeferredDropCount() == 0` and physically purges `t2`'s `cf_data` SST keys!
4. **Live TCP E2E Tests (`tests/e2e/test_table_mdl.py`):**
   - Concurrent multi-connection `psycopg` E2E verifying:
     1. Long `BEGIN` on `t1` + concurrent `CREATE/DROP TABLE|INDEX` on `t2` + DML on `t3` with zero stall, plus `pg_locks` showing `locktype = 'relation'` (`AccessShareLock` / `AccessExclusiveLock`).
     2. Cross-table AB-BA MDL deadlock (`40P01`) and `MDL <-> RowLock` deadlock (`40P01`) over TCP.
     3. Concurrent `CREATE INDEX` + older `REPEATABLE READ` snapshot fallback + `DROP TABLE` deferred cleanup surviving server restart and reclaimed via `VACUUM`.

---

## 6. Left to the Builder

- Exact file placement of `MdlExtractor` (`src/server/mdl_extractor.{hpp,cpp}` or `src/binder/mdl_extractor.{hpp,cpp}`).
- Exact internal helper names for `Catalog::BuildTableMetaWithStampedIndexes` and `Session::ScopedLockOwnerGuard`.
- Whether `Catalog::HasWaiterForHolder` stays on `LockManager` for existing unit tests or is consolidated.
