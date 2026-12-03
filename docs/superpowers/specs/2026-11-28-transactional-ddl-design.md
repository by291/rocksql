# Phase 2.3 Design: Transactional DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX` Inside Transactions)

**Date:** 2026-11-28
**Status:** Approved
**Branch:** `main` (direct execution)

---

## 1. Intent & Why

RockSQL currently rejects all DDL statements (`CREATE TABLE`, `DROP TABLE`, `CREATE [UNIQUE] INDEX`, `DROP INDEX`) inside explicit `BEGIN ... COMMIT` blocks with SQLSTATE `0A000` (`FEATURE_NOT_SUPPORTED`) because:
1. `Session` acquires shared `Catalog::schema_lock_` (`SharedGate`) at `BEGIN`, so calling `ExecuteDdl` (which requests exclusive `schema_lock_`) would self-deadlock.
2. `Catalog::CreateTable`, `DropTable`, `CreateIndex`, and `DropIndex` write directly to RocksDB `cf_meta`/`cf_data` (including `DeleteRange`) and mutate `Catalog`'s global in-memory maps immediately, making them impossible to roll back on `ROLLBACK`, `ROLLBACK TO SAVEPOINT`, or crash, and impossible to commit atomically with DML mutations from the same transaction.

Phase 2.3 delivers full PostgreSQL-compatible **Transactional DDL** for `CREATE TABLE`, `DROP TABLE`, `CREATE [UNIQUE] INDEX`, and `DROP INDEX`:
- Any combination of DDL and DML inside `BEGIN ... COMMIT` commits in **one single atomic RocksDB WAL `WriteBatch`** (`cf_data` row/index puts & tombstones + `cf_data` `DeleteRange` for dropped pre-existing objects + `cf_meta` table/sequence/stats updates + `meta:last_commit_ts`).
- Full support for `ROLLBACK`, `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RELEASE SAVEPOINT`, `READ ONLY` rejection (`25006`), same-name `DROP` + `CREATE` in the same transaction, `CREATE INDEX` backfilling uncommitted rows inserted/updated in the same transaction, live `pg_catalog.pg_class` / `pg_attribute` / `pg_index` visibility inside the DDL transaction, and crash-atomic recovery with zero orphaned metadata or data.
- Safe, deadlock-free shared-to-exclusive upgrade on `SharedGate` (`UpgradeSharedToExclusiveInterruptible`) with immediate upgrade-deadlock (`40P01`) and cross-lock `RowLock <-> SchemaLock` deadlock detection (`40P01`), zero polling, and full `lock_timeout` (`55P03`) / `statement_timeout` (`57014`) / `CancelRequest` (`57014`) / `Terminate` (`57P01`) support.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **All 4 DDL Statements Inside Explicit Transactions:**
   - `CREATE TABLE [IF NOT EXISTS]`, `DROP TABLE [IF EXISTS]`, `CREATE [UNIQUE] INDEX [IF NOT EXISTS]`, and `DROP INDEX [IF EXISTS]` execute cleanly inside `BEGIN ... COMMIT` (including `COMMIT/ROLLBACK AND CHAIN`).
   - `READ ONLY` transactions reject all 4 DDL statements with `25006` (`READ_ONLY_SQL_TRANSACTION`) *before* upgrading `schema_lock_`.
   - Running DDL inside `BEGIN` marks `active_txn_->MarkQueryExecuted()` (forbidding subsequent `SET TRANSACTION` with `25001`) and refreshes `READ COMMITTED` snapshot via `BeginStatement()` before `CREATE INDEX` backfill.
2. **Crash-Atomic Single-`WriteBatch` Commit & Clean Rollback:**
   - Zero bytes written to RocksDB (`cf_meta` or `cf_data`, including keyless `_rowid` sequence allocations for uncommitted tables) until `COMMIT`.
   - On `COMMIT`, `TxnManager::Commit()` writes all surviving `TxnWriteBuffer` entries (`cf_data`), `DeleteRange` tombstones for dropped pre-existing committed tables/indexes (`cf_data`), `cf_meta` updates (`table:<id>`, `stats:<id>`, `seq:rowid:<id>`, `seq:next_table_id`, `seq:next_index_id`), and `meta:last_commit_ts` in **one single atomic WAL `rocksdb::WriteBatch`**.
   - On `ROLLBACK`, failed `COMMIT`, disconnect, or crash before `COMMIT`, the transaction's catalog overlay is discarded with zero persisted side effects.
3. **Full `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RELEASE SAVEPOINT` Support:**
   - Nested, shadowed, and repeated `ROLLBACK TO SAVEPOINT` cleanly unwind both DDL catalog changes (`CatalogOverlay`) and DML / index-backfill writes (`TxnWriteBuffer`), while keeping allocated `table_id` / `index_id` / `_rowid` strictly monotonic (never reused).
   - Dropping a pre-existing table after earlier DML in the same transaction and then rolling back to a savepoint before `DROP TABLE` preserves the earlier DML writes cleanly.
4. **Live Transactional Catalog Visibility (Zero Plumbing Churn):**
   - Inside a DDL transaction, `Binder`, `Optimizer`, `IndexSelection`, `CostModel`, `PhysicalPlanner`, `'t'::regclass`, `pg_get_indexdef`, and `pg_catalog.pg_class` / `pg_attribute` / `pg_index` automatically observe the transaction's uncommitted tables, indexes, and drops.
   - Lock-free admin views (`pg_catalog.pg_stat_activity`, `pg_catalog.pg_locks`) remain readable even while a DDL transaction holds or awaits exclusive `schema_lock_`.
5. **Safe Schema Lock Upgrade & Deadlock Detection:**
   - `SharedGate::UpgradeSharedToExclusiveInterruptible(...)` upgrades a held shared `txn_schema_lock_` to exclusive `txn_schema_excl_lock_` (held until `COMMIT`/`ROLLBACK`, matching PostgreSQL DDL lock retention).
   - Two sessions holding shared `schema_lock_` that both attempt DDL immediately raise `40P01` (`DEADLOCK_DETECTED`) on the second upgrader (preserving its shared lock until `ROLLBACK`).
   - Cross-lock deadlock (`T1` holds row lock & attempts DDL upgrade; `T2` holds shared `schema_lock_` & blocks in `LockManager` on `T1`'s row lock) raises `40P01` immediately in **both** chronological orders, with zero polling and zero lock nesting.
6. **Discard Writes for Same-Txn Dropped Objects:**
   - If a transaction creates and drops a table/index in the same transaction (`CREATE TABLE t; INSERT ...; DROP TABLE t; COMMIT;`) or inserts into an existing table and later drops it, `COMMIT` skips buffered writes for dropped `table_id` / `(table_id, index_id)` (never leaving orphan keys in `cf_data`) and only emits `DeleteRange` for pre-existing committed objects.

### Non-Goals
- **`VACUUM` and `ANALYZE` inside transactions:** Remain forbidden inside transaction blocks with `0A000` (matching existing behavior and `m3_stats_analyze_test.cpp`).
- **New DDL statements (`ALTER TABLE`, `TRUNCATE`, `CREATE SCHEMA`):** Out of scope for Phase 2.3.
- **Per-table concurrent DDL locks (Approach B):** Transactions that execute DDL hold exclusive `Catalog::schema_lock_` until `COMMIT`/`ROLLBACK`, serializing other sessions' user-table queries until commit/rollback.

### Anti-Goals
- **Never write to RocksDB `cf_meta` or `cf_data` during uncommitted DDL** (including `seq:rowid:<tid>` for uncommitted keyless tables).
- **Never emit `Put` after `DeleteRange` for the same dropped table/index in the commit `WriteBatch`.**
- **Never nest `SharedGate::State::mu` with `LockManager::State::mu` or `SessionActivity::mu_`.**
- **Never reuse a `table_id`, `index_id`, or `_rowid` within the same process after `ROLLBACK TO SAVEPOINT` or `DROP`.**
- **Never break standalone `Catalog::CreateTable` / `DropTable` / `CreateIndex` / `DropIndex` APIs** used directly by unit tests and autocommit `IDLE` DDL.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. `CatalogOverlay` Staging + `SharedGate` Upgrade to Exclusive + Single-`WriteBatch` Commit** | Stage transactional DDL in a `Catalog`-owned `TxnCatalogOverlay` guarded by exclusive `schema_lock_` (automatically visible to all `Catalog` readers with zero binder/optimizer/pg_catalog signature churn), support savepoint snapshots, and flush `cf_data` + `DeleteRange` + `cf_meta` atomically in `TxnManager::Commit()`. | 100% compatible with existing `MvccGc` / `DeleteRange` / `Catalog` readers, crash-atomic, clean savepoint rollback, minimal risk; blocks other sessions' user-table queries while uncommitted DDL txn stays open. | **Selected (User Approved)** |
| **B. Per-Table AccessExclusive Locks + Deferred Physical `DeleteRange` GC** | Keep `schema_lock_` shared and add per-table/table-name DDL locks integrated into `LockManager` WFG plus deferred GC cleanup for dropped tables/indexes. | Allows concurrent DML on unrelated tables while DDL txn is open, but multiplies complexity across `LockManager`, `MvccGc`, and `Catalog` by 2–3x. | Rejected |

---

## 4. Detailed Architecture & Design

### 4.1 `SharedGate` Shared-to-Exclusive Upgrade & Cross-Lock Deadlock Detection (`src/common/shared_gate.hpp`, `src/txn/lock_manager.{hpp,cpp}`)

1. **Extend `SharedGate::State` (`src/common/shared_gate.hpp`):**
   ```cpp
   struct State {
     std::mutex mu;
     std::condition_variable cv;
     size_t active_readers = 0;
     size_t waiting_writers = 0;
     bool writer_active = false;
     bool upgrader_active = false;  // At most one shared->exclusive upgrader at a time
   };
   ```
   - **Update `unlock_shared()`:**
     ```cpp
     notify_writers =
         (state_->active_readers == 0 && state_->waiting_writers > 0) ||
         (state_->active_readers == 1 && state_->upgrader_active);
     ```
     *(Crucial: when an upgrader is waiting, the target reader count is `1` — the upgrader's own shared hold — NOT `0`!)*
   - **Update `lock()` and `LockExclusiveInterruptible()`:**
     Wait condition becomes `!state_->writer_active && !state_->upgrader_active && state_->active_readers == 0` so an active upgrader always has priority over a fresh external writer.
   - **Add `SharedGate::NotifyWaiters()`:**
     Acquires `{ std::lock_guard<std::mutex> g(state_->mu); }` then calls `state_->cv.notify_all()` strictly outside `state_->mu` (used by `LockManager` hook to wake an upgrader immediately if a cross-lock deadlock develops).
   - **Add `SharedGate::UpgradeSharedToExclusiveInterruptible(SessionActivity* activity, uint64_t lock_timeout_ms = 0, std::function<bool()> deadlock_check = {}) -> Status`:**
     - **Precondition:** Caller holds exactly 1 shared lock on this `SharedGate`.
     - **Postcondition:**
       - On `Status::Ok()`: Caller's shared hold has been atomically converted into exclusive ownership (`active_readers` decremented from `1` to `0`, `writer_active = true`); caller MUST `.release()` its `std::shared_lock<SharedGate>` and adopt the exclusive lock in `std::unique_lock<SharedGate>(gate, std::adopt_lock)`.
       - On error (`40P01`, `55P03`, `57014`, `57P01`): Caller's shared hold is **completely preserved** (`active_readers` unchanged, `upgrader_active = false`, `waiting_writers` decremented, waiters notified outside `mu`).
     - **Algorithm (zero polling, zero nested locks):**
       1. Register `ScopedWaitCancelCallback` on `activity` (capturing `std::weak_ptr<State>`) strictly BEFORE locking `state_->mu`.
       2. Check `activity->CheckCancelled()` first (`57P01` > `57014`).
       3. Lock `state_->mu`:
          - Assert `state_->active_readers >= 1 && !state_->writer_active`.
          - If `state_->upgrader_active`: **immediate dual-upgrade deadlock -> return `Status::Error(SqlState::DEADLOCK_DETECTED, "deadlock detected while upgrading schema lock")` (`40P01`)!**
          - Fast path: if `state_->active_readers == 1`:
            `--state_->active_readers; state_->writer_active = true; return Status::Ok();`
          - Otherwise: set `state_->upgrader_active = true; ++state_->waiting_writers;`.
       4. Wait loop (holding `lk` on `state_->mu`):
          - Check `activity->CheckCancelled()` -> clean up (`upgrader_active = false`, `--waiting_writers`), unlock, `notify_all()`, return status.
          - Check `state_->active_readers == 1` -> `--state_->active_readers; --state_->waiting_writers; state_->upgrader_active = false; state_->writer_active = true; return Status::Ok();`.
          - If `deadlock_check` is set: **temporarily unlock `lk`**, call `const bool deadlocked = deadlock_check();`, **re-lock `lk`**!
            *(Unlocking `lk` before calling `deadlock_check()` preserves strict zero-lock-nesting between `SharedGate::State::mu` and `LockManager::State::mu`! While unlocked, `upgrader_active == true` and `waiting_writers >= 1` remain reserved so no second upgrader or external writer can steal the slot, and we immediately re-check `active_readers == 1` / cancel after re-locking!)*
            - If `deadlocked`: clean up (`upgrader_active = false`, `--waiting_writers`), unlock, `notify_all()`, return `Status::Error(SqlState::DEADLOCK_DETECTED, "deadlock detected between row lock and schema lock")` (`40P01`)!
          - Check `lock_deadline_ns` -> clean up, unlock, `notify_all()`, return `55P03`.
          - Sleep on `state_->cv.wait` / `wait_until(wait_deadline_ns)` with a generation counter `state_->wakeup_gen` (bumped in `NotifyWaiters()` so a `deadlock_check` wakeup from `LockManager` always breaks out of `cv.wait` cleanly!).
       5. Wait: check `ScopedWaitCancelCallback` lambda in `SharedGate` — scope `{ std::lock_guard<std::mutex> g(s->mu); }` before `s->cv.notify_all();`!

2. **Cross-Lock Deadlock Hook on `LockManager` (`src/txn/lock_manager.{hpp,cpp}`):**
   - Add `bool LockManager::HasWaiterForHolder(uint64_t holder_txn_id) const`:
     - Under `state_->mu`, returns `true` iff any currently blocked waiter in `state_->txns` has a direct or transitive Wait-For-Graph path reaching `holder_txn_id` (reusing iterative DFS over `waiting_key` -> `blockers`!).
     - Why transitive? Suppose `T1` holds row `A`, `T2` waits on `A` and holds row `B`, `T3` waits on `B`; even just checking whether ANY waiter's blocker set transitively reaches `holder_txn_id` is O(|waiters|) and exact!
   - Add `void LockManager::SetOnWaiterBlockedCallback(std::function<void()> cb)`:
     - Stored in `LockManager::State` (protected by `state_->mu`, copied out and invoked **strictly AFTER releasing `state_->mu`** right before a waiter sleeps on `cv` in `LockManager::Acquire`!).
     - Wired in `Catalog::SetLockManager(LockManager*)` (which already receives `txn_manager->lock_manager()` in `Database::Open()`!) to invoke `schema_lock_.NotifyWaiters()` (capturing a `std::weak_ptr` to `SharedGate::State` or checking lifetime safely — since `Database` destroys `catalog_` before `txn_manager_`, `Catalog::~Catalog()` clears the callback via `lock_manager_->SetOnWaiterBlockedCallback({})` so there is ZERO dangling pointer on teardown!).
   - **Result:** Cross-lock `RowLock <-> SchemaLock` deadlock is detected instantaneously in **both** chronological orders with ZERO polling and ZERO mutex nesting!

---

### 4.2 `TxnCatalogOverlay` & `Catalog` Transactional Staging (`src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`)

#### 4.2.1 Overlay Data Model
Inside `Catalog` (`private`, or a small header `src/catalog/catalog_overlay.hpp` if cleaner for `TxnManager` commit hook):

```cpp
// Prepared RocksDB mutations extracted from `Catalog`'s active transactional
// overlay for atomic inclusion in `TxnManager::Commit()`'s single WAL WriteBatch.
struct CatalogCommitPlan {
  bool has_ddl_changes = false;
  bool has_delete_range = false;

  // All `table_id`s dropped in this transaction (both pre-existing dropped
  // tables AND created-then-dropped tables) so `TxnManager::Commit()` filters
  // out their stale buffered `cf_data` writes from `TxnWriteBuffer`.
  std::unordered_set<uint32_t> dropped_table_ids;

  // All pre-existing committed `table_id`s dropped in this transaction (used
  // to emit `DeleteRange` and to notify `SsiManager` of table-level conflict).
  std::unordered_set<uint32_t> dropped_committed_table_ids;

  // All dropped `(table_id, index_id)` pairs (for filtering `TxnWriteBuffer`).
  // Encoded as `(uint64_t{table_id} << 32) | index_id`.
  std::unordered_set<uint64_t> dropped_index_keys;

  // Half-open `cf_data` `[start, end)` ranges to wipe via `WriteBatch::DeleteRange`
  // (strictly for pre-existing committed tables/indexes dropped in this txn).
  std::vector<std::pair<std::string, std::string>> data_delete_ranges;

  // `cf_meta` puts (`table:<id>`, `seq:rowid:<id>`, `seq:next_table_id`,
  // `seq:next_index_id`) and deletes (`table:<id>`, `stats:<id>`, `seq:rowid:<id>`).
  std::vector<std::pair<std::string, std::string>> meta_puts;
  std::vector<std::string> meta_deletes;
};
```

Inside `TxnCatalogOverlay` (owned as `std::unique_ptr<TxnCatalogOverlay> active_txn_overlay_` on `Catalog`, non-null ONLY while one transaction holds exclusive `schema_lock_` and has executed at least one DDL):
- **Core Rollbackable State (`struct OverlayState` — snapshotted per savepoint!):**
  - `std::map<SchemaObjectKey, std::shared_ptr<const TableCatalogEntry>, SchemaObjectLess> tables_by_name;`
  - `std::unordered_map<uint32_t, std::shared_ptr<const TableCatalogEntry>> tables_by_id;`
  - `std::map<SchemaObjectKey, IndexLocation, SchemaObjectLess> indexes_by_name_;`
  - `std::unordered_set<uint32_t> dropped_stats_table_ids;` (tracks pre-existing tables dropped so `GetTableStats` returns `std::nullopt`!)
  - `std::unordered_set<uint32_t> created_table_ids;` (tables first created inside this txn)
  - `std::unordered_set<uint32_t> dropped_committed_table_ids;` (pre-existing committed tables dropped inside this txn)
  - `std::unordered_set<uint64_t> created_index_keys;` (`(tid << 32) | iid` created inside this txn)
  - `std::unordered_set<uint64_t> dropped_committed_index_keys;` (pre-existing committed indexes dropped inside this txn — either via `DROP INDEX` or via `DROP TABLE`)
  - `std::unordered_set<uint32_t> touched_table_ids;` (pre-existing tables whose `TableCatalogEntry` JSON was modified, e.g., via `CREATE INDEX` / `DROP INDEX`)
  - *Wait:* Initialize `OverlayState` cleanly! Instead of copying all existing catalog tables on first DDL (which could be O(N) if there are 1,000 tables), store ONLY **deltas** OR copy maps?
    - Look at how clean a **delta-based `OverlayState`** is (O(|DDL ops in txn|) memory & O(1) savepoint snapshot!):
      - `std::unordered_map<uint32_t, std::shared_ptr<const TableCatalogEntry>> upserted_tables;` (created or index-modified tables)
      - `std::unordered_set<uint32_t> deleted_table_ids;` (dropped tables — both committed and created-then-dropped)
      - `std::map<SchemaObjectKey, std::optional<uint32_t>, SchemaObjectLess> name_overrides;` (`table_id` if created/re-created, `std::nullopt` if dropped!)
      - `std::map<SchemaObjectKey, std::optional<IndexLocation>, SchemaObjectLess> index_name_overrides;` (`IndexLocation` if created/re-created, `std::nullopt` if dropped!)
      - `std::unordered_set<uint32_t> created_table_ids;` (to distinguish created-in-txn vs pre-existing committed!)
      - `std::unordered_set<uint64_t> created_index_keys;` (to distinguish created-in-txn vs pre-existing committed!)
      - `std::unordered_set<uint64_t> dropped_index_keys;` (dropped indexes on surviving tables)
    - **Check every lookup with Delta `OverlayState`:**
      - `GetTable(schema, name)`: check `overlay->state.name_overrides.find({schema, name})` first:
        - Found `std::nullopt` -> return `42P01` (`UNDEFINED_TABLE`).
        - Found `tid` -> return `ResolveTableByIdLocked(tid)`.
        - Not in `name_overrides` -> look up global `tables_by_name_`, then check `ResolveTableByIdLocked(global_tid)` (returns `upserted_tables[tid]` if updated by `CREATE/DROP INDEX`, or global entry!).
      - `GetTableById(tid)`: if `deleted_table_ids.contains(tid)` -> `42P01`; if `upserted_tables.contains(tid)` -> return it; else global `tables_by_id_`.
      - `ListTables()`: iterate global `tables_by_id_` (skipping `deleted_table_ids`, substituting `upserted_tables[tid]` if present), then append any `upserted_tables` entries not in global `tables_by_id_` (skipping `deleted_table_ids`), sort by `table_id`!
      - `GetIndex(schema, idx_name)`: check `index_name_overrides` first (`std::nullopt` -> `42704`, `loc` -> resolve on `GetTableById(loc.table_id)`), else global `indexes_by_name_` -> resolve on `GetTableById(loc.table_id)` (checking index still exists on that table!).
      - `GetTableStats(tid)`: if `deleted_table_ids.contains(tid)` or `created_table_ids.contains(tid)` -> `std::nullopt`; else global `stats_by_table_id_`.
    - **NON-ROLLBACKABLE Monotonic Allocators on `TxnCatalogOverlay` (outside `OverlayState`, survive `ROLLBACK TO SAVEPOINT`!):**
      - `uint32_t next_table_id;` (initialized from `Catalog::next_table_id_` when overlay starts; incremented on each `CreateTableInTxn`; NEVER rolled back on `ROLLBACK TO SAVEPOINT`!)
      - `uint32_t next_index_id;` (initialized from `Catalog::next_index_id_` when overlay starts; incremented on each `CreateIndexInTxn`; NEVER rolled back!)
      - `std::unordered_map<uint32_t, int64_t> staged_rowid_next;` (in-memory `_rowid` counter starting at `1` for tables in `created_table_ids`, NEVER touches `cf_meta` before `COMMIT`, NEVER rolled back on `ROLLBACK TO SAVEPOINT`!)
      - `std::unordered_set<uint32_t> all_ever_created_table_ids;` (records EVERY `table_id` created in this txn — even if later rolled back by `SAVEPOINT` or dropped — so `Commit()` filters out any stray `TxnWriteBuffer` keys and knows whether `next_table_id` advanced!)
      - `std::unordered_set<uint64_t> all_ever_created_index_keys;` (same for `index_id`!)
      - `std::vector<OverlayState> savepoint_states;` (strictly parallel to `active_txn_->savepoint_depth()`! Note: if `SAVEPOINT sp1` ran BEFORE the first DDL in the transaction, `Session` tracks `savepoint_depth` and `Catalog::EnsureTxnOverlay(savepoint_depth)` pre-fills `savepoint_depth` empty `OverlayState` snapshots so `ROLLBACK TO sp1` cleanly rolls back ALL post-`sp1` DDLs to an empty overlay!).

#### 4.2.2 Transactional DDL Operations on `Catalog`
All 4 methods require the caller (`Session`) to hold exclusive `Catalog::schema_lock_` and own `active_txn_`:
1. **`Catalog::CreateTableInTxn(const CreateTableRequest& req, uint64_t txn_id, size_t savepoint_depth)`:**
   - Validates `req` via existing `BuildValidatedTableEntry`.
   - Under unique `cache_mu_`, ensures `active_txn_overlay_` exists (pre-padded with `savepoint_depth` empty frames).
   - Resolves `(schema, name)` through overlay + global catalog (`42P07` if exists and `!if_not_exists`; returns existing entry if `if_not_exists`).
   - Assigns `assigned_id = overlay.next_table_id++`, validates `SerializeTableJson(new_entry)` eagerly (catches serialization errors before mutating overlay!), records in `overlay.state` (`upserted_tables`, `name_overrides`, `created_table_ids`, `all_ever_created_table_ids`), returns `entry_ptr`. Zero RocksDB writes!
2. **`Catalog::DropTableInTxn(std::string_view schema, std::string_view name, bool if_exists, uint64_t txn_id, size_t savepoint_depth)`:**
   - Under unique `cache_mu_`, ensures `active_txn_overlay_` exists.
   - Resolves `(schema, name)` through overlay + global catalog (`42P01` if missing and `!if_exists`; `Status::Ok()` if `if_exists`).
   - Marks `entry->table_id` in `deleted_table_ids`, sets `name_overrides[{schema, name}] = std::nullopt`, sets `index_name_overrides[{idx.schema, idx.name}] = std::nullopt` for every index currently attached to `entry`, erases `upserted_tables[tid]`. Zero RocksDB writes!
3. **`Catalog::CreateIndexInTxn(const CreateIndexRequest& req, Transaction* txn, size_t savepoint_depth)`:**
   - Validates `req`, resolves target table & checks duplicate index name (`42710`, or returns existing if `if_not_exists`) & validates key columns (`ValidateIndexKeyColumns`) under unique `cache_mu_`.
   - **Concurrent-DML Snapshot Safety Under `REPEATABLE READ` / `SERIALIZABLE` (Engineering Call — Prevents Silent Index Corruption):**
     - When `txn->isolation_level() != IsolationLevel::READ_COMMITTED` and the target `table_id` is a **pre-existing committed table** (not in `overlay.state.created_table_ids`), BEFORE scanning rows at `txn->read_ts()`, inspect RocksDB `cf_data` across `[table_prefix, table_upper)` (outside `cache_mu_`, while holding exclusive `schema_lock_`) to check whether any committed MVCC entry on `table_id` has `commit_ts > txn->read_ts()`.
     - Because `OldestActiveReadTs() <= txn->read_ts()`, MVCC GC cannot have purged any version with `commit_ts > txn->read_ts()`.
     - If any such entry exists, immediately return `Status::Error(SqlState::SERIALIZATION_FAILURE, "could not serialize access due to concurrent update on table during CREATE INDEX")` (`40001`). This guarantees `CREATE INDEX` never omits post-snapshot inserts, never indexes stale updated values, and never creates dangling index entries for post-snapshot deletes.
     - Under `READ COMMITTED`, `Session` calls `txn_mgr->BeginStatement(active_txn_)` **after** `UpgradeTxnSchemaLockToExclusive()`, so `txn->read_ts() == global_ts_` and no committed version can exceed `read_ts_`!
   - Assigns `assigned_index_id = overlay.next_index_id++` (only after validation and the concurrency check pass!).
   - **Backfills via `txn->ScanPrefix(table_prefix)`** (strictly OUTSIDE `cache_mu_`, avoiding any lock nesting with `SsiManager::State::mu`; re-acquire `cache_mu_` afterwards to publish into `overlay`):
     - Scans EVERY live row visible to `txn` (BOTH all latest committed rows AND uncommitted rows inserted/updated earlier in THIS SAME transaction!).
     - Enforces PostgreSQL `UNIQUE` non-NULL uniqueness (`23505`) across all visible live rows!
     - Buffers every index entry via `txn->BufferPut(idx_key, idx_val, WriteIntent::INSERT)`!
     - If any error (`23505`, `40001` from SSI, decode error) occurs during backfill, returns the error BEFORE updating `overlay`, and `Session` calls `txn->RollbackStatement()` to discard all buffered index entries cleanly!
   - On backfill success: calls `txn->CommitStatement()`, updates `overlay.state` (`upserted_tables[tid]` with `new_index` appended, `index_name_overrides[{schema, idx_name}] = IndexLocation{tid, assigned_index_id}`, `created_index_keys`, `all_ever_created_index_keys`) under unique `cache_mu_`, and returns `new_index`.
4. **`Catalog::DropIndexInTxn(std::string_view schema, std::string_view index_name, bool if_exists, uint64_t txn_id, size_t savepoint_depth)`:**
   - Under unique `cache_mu_`, ensures `active_txn_overlay_` exists.
   - Resolves index via overlay + global catalog (`42704` if missing and `!if_exists`; `Status::Ok()` if `if_exists`).
   - Copies owning `TableCatalogEntry`, removes `index_id`, validates `SerializeTableJson(updated_table)`, stores in `upserted_tables[tid]`, sets `index_name_overrides[{schema, idx_name}] = std::nullopt`, inserts `(tid << 32) | iid` into `dropped_index_keys`. Zero RocksDB writes!

5. **Overlay Savepoint & Lifecycle Hooks on `Catalog`:**
   - `Catalog::OnTxnSavepoint(uint64_t txn_id)`: if `active_txn_overlay_` matches `txn_id`, pushes a copy of `overlay.state` onto `overlay.savepoint_states`.
   - `Catalog::OnTxnRollbackToSavepoint(uint64_t txn_id, size_t sp_idx)`: if `active_txn_overlay_` matches `txn_id` and `sp_idx < savepoint_states.size()`, restores `overlay.state = savepoint_states[sp_idx]` and resizes `savepoint_states` to `sp_idx + 1` (keeping `sp_idx` alive for idempotent repeated rollbacks, matching `savepoint_gucs_`!).
   - `Catalog::OnTxnReleaseSavepoint(uint64_t txn_id, size_t sp_idx)`: resizes `savepoint_states` to `sp_idx`.
   - `Catalog::HasActiveTxnOverlay(uint64_t txn_id) const -> bool`: returns true iff `active_txn_overlay_ != nullptr && active_txn_overlay_->txn_id == txn_id`.
   - `Catalog::PrepareTxnOverlayCommit(uint64_t txn_id) -> Result<CatalogCommitPlan>`:
     Computes exact `CatalogCommitPlan` under shared `cache_mu_`:
     - **`dropped_table_ids`**: every `tid` in `deleted_table_ids` PLUS every `tid` in `all_ever_created_table_ids` that is NOT currently surviving in `upserted_tables` (e.g., created inside a rolled-back savepoint!).
     - **`dropped_committed_table_ids`**: every `tid` in `deleted_table_ids` that exists in global `tables_by_id_`. For each:
       - Add `[EncodeTablePrefix(tid), PrefixUpperBound(...))` to `data_delete_ranges`.
       - For every **pre-existing committed** index on global `tables_by_id_[tid]`: add `[EncodeIndexPrefix(tid, iid), PrefixUpperBound(...))` to `data_delete_ranges` and `(tid << 32) | iid` to `dropped_index_keys`.
       - Add `meta_deletes`: `"table:<tid>"`, `"stats:<tid>"`, `"seq:rowid:<tid>"`.
     - **`dropped_index_keys`**: every `(tid << 32) | iid` in `dropped_index_keys` (plus any index in `all_ever_created_index_keys` not currently surviving on its table). For each pre-existing committed index on a **surviving** table that is no longer in `upserted_tables[tid]->indexes`:
       - Add `[EncodeIndexPrefix(tid, iid), PrefixUpperBound(...))` to `data_delete_ranges`.
     - **Surviving upserted tables (`upserted_tables`):** for each `(tid, entry_ptr)` not in `deleted_table_ids`:
       - Serialize `entry_ptr` -> `meta_puts.emplace_back("table:<tid>", json)`.
       - If `created_table_ids.contains(tid)` and `staged_rowid_next[tid] > 1`: round up to `kRowIdChunkSize` multiple (or exact `next_id - 1` / `next_id + kRowIdChunkSize - 1`) -> `meta_puts.emplace_back("seq:rowid:<tid>", std::to_string(hwm))`.
     - **Sequences:**
       - If `overlay.next_table_id > Catalog::next_table_id_`: `meta_puts.emplace_back("seq:next_table_id", std::to_string(overlay.next_table_id))`.
       - If `overlay.next_index_id > Catalog::next_index_id_`: `meta_puts.emplace_back("seq:next_index_id", std::to_string(overlay.next_index_id))`.
     - `has_ddl_changes = !data_delete_ranges.empty() || !meta_puts.empty() || !meta_deletes.empty()`.
     - `has_delete_range = !data_delete_ranges.empty()`.
   - `Catalog::ApplyTxnOverlayCommit(uint64_t txn_id)`:
     Called strictly AFTER `TxnManager::Commit()`'s single WAL `WriteBatch` succeeds (under unique `cache_mu_` -> `seq_mu_`):
     - Applies all `deleted_table_ids` removals from `tables_by_name_`, `tables_by_id_`, `indexes_by_name_`, `stats_by_table_id_`, `rowid_seqs_`.
     - Applies all surviving `upserted_tables` and `name_overrides` / `index_name_overrides` into global maps, populating `rowid_seqs_[tid]` from `staged_rowid_next` for surviving new keyless tables.
     - Advances `next_table_id_ = std::max(next_table_id_, overlay.next_table_id)` and `next_index_id_ = std::max(next_index_id_, overlay.next_index_id)`.
     - Calls `engine_->NotifyDataRangeDeleted()` if `has_delete_range`!
     - Resets `active_txn_overlay_.reset()`.
   - `Catalog::AbortTxnOverlay(uint64_t txn_id)`:
     Under unique `cache_mu_`:
     - Advances in-process `next_table_id_ = std::max(next_table_id_, overlay.next_table_id)` and `next_index_id_ = std::max(next_index_id_, overlay.next_index_id)` (never persisted to RocksDB on abort, never reused in-process!).
     - Resets `active_txn_overlay_.reset()`.

6. **`Catalog::AllocateRowId(uint32_t table_id)` with Overlay:**
   - Under shared `cache_mu_`, check if `active_txn_overlay_` owns `table_id` in `created_table_ids`:
     - If YES: lock `seq_mu_`, increment and return `active_txn_overlay_->staged_rowid_next[table_id]++` **purely in memory** (zero `cf_meta` writes before `COMMIT`!).
     - If `deleted_table_ids.contains(table_id)`: return `42P01`.
     - Otherwise (pre-existing committed table): run the existing chunked `cf_meta` allocator unchanged!

---

### 4.3 `TxnManager::Commit()` Atomic Multi-CF `WriteBatch` Integration (`src/txn/txn_manager.{hpp,cpp}`)

Extend `TxnManager::Commit(Transaction* txn, Catalog* catalog = nullptr)` (default `nullptr` preserves 100% backward compatibility for all standalone `TxnManager` unit tests!):

1. **Detect Active DDL Overlay:**
   - Check `const bool has_overlay = (catalog != nullptr && catalog->HasActiveTxnOverlay(txn->txn_id_));`
   - If `has_overlay`, call `auto plan_res = catalog->PrepareTxnOverlayCommit(txn->txn_id_);` (strictly BEFORE acquiring `commit_mutex_` so lock order `schema_lock_ -> cache_mu_ -> commit_mutex_` is preserved!).
2. **Filter Helper for Dropped Tables / Indexes:**
   ```cpp
   auto is_key_dropped = [&](std::string_view lk) -> bool {
     if (!has_overlay) return false;
     const uint32_t tid = SsiManager::DecodeKeyTableId(lk);
     if (plan.dropped_table_ids.contains(tid)) return true;
     if (lk.size() >= 9 && static_cast<uint8_t>(lk[0]) == KeyCodec::kIndexPrefix) {
       const uint32_t iid = DecodeUint32BE(lk.substr(5, 4));
       const uint64_t idx_key = (static_cast<uint64_t>(tid) << 32) | iid;
       if (plan.dropped_index_keys.contains(idx_key)) return true;
     }
     return false;
   };
   ```
3. **Read-Only Fast Path Guard:**
   - Take the read-only fast path ONLY when `txn->write_buffer_.Empty() && (!has_overlay || !plan.has_ddl_changes)`!
   - If `has_overlay && !plan.has_ddl_changes` (e.g., `CREATE TABLE t; DROP TABLE t; COMMIT;` or `CREATE TABLE t; ROLLBACK TO sp; COMMIT;` where all DDLs cancelled out to zero net disk changes):
     - Run `ssi_manager_->OnReadOnlyCommit(...)` FIRST (if `SERIALIZABLE && !safe_snapshot_exempt_`); if it returns `40001`, return immediately before touching overlay/locks.
     - Otherwise call `catalog->ApplyTxnOverlayCommit(txn->txn_id_)` (clears overlay & advances in-process sequences), release row locks, unregister!
4. **Atomic Commit Path (under `commit_mutex_` — whenever `!txn->write_buffer_.Empty() || (has_overlay && plan.has_ddl_changes)`):**
   - Count surviving `cf_data` writes (`has_surviving_data_writes`) while running Step 1 MVCC validation (skipping keys where `is_key_dropped(logical_key)`!).
   - If `!has_surviving_data_writes && (!has_overlay || !plan.has_ddl_changes)` (all buffered writes belonged to objects dropped in the same txn AND no committed objects were modified/dropped):
     - Release `commit_mutex_` and fall through to the read-only fast path above (`OnReadOnlyCommit` before `ApplyTxnOverlayCommit`, zero RocksDB writes!).
   - **Step 1.5 — SSI `ValidateCommit` Strictly BEFORE `WriteBatch` (Engineering Call):**
     - Any `SERIALIZABLE` transaction with `has_surviving_data_writes || (has_overlay && plan.has_ddl_changes)` persists durable state (data and/or catalog metadata) and is treated as SSI read-write — NEVER as read-only post-`WriteBatch`!
     - Allocate `candidate_commit_ts = global_ts_.load(relaxed) + 1`.
     - Collect `written_keys_by_table` for surviving `cf_data` writes, AND pass `plan.dropped_committed_table_ids` into `SsiManager::ValidateCommit(...)` so any retained `SIReadLock` (point, range, or table-level) on a dropped committed `table_id` triggers a `R --rw--> T` conflict.
     - If `ValidateCommit` returns `40001`, return immediately **before** writing RocksDB (zero persisted DDL residue on aborted commit!).
   - **Step 2 — Build ONE single atomic `rocksdb::WriteBatch`:**
     - **2a.** Emit all `plan.data_delete_ranges` via `batch.DeleteRange(engine_->cf_data(), start, end)`.
     - **2b.** Emit every surviving `write_buffer_` entry (`!is_key_dropped(lk)`) at `KeyCodec::EncodeMvccKey(lk, commit_ts)`.
     - **2c.** Emit all `plan.meta_deletes` via `batch.Delete(engine_->cf_meta(), key)` and all `plan.meta_puts` via `batch.Put(engine_->cf_meta(), key, val)`.
     - **2d.** Whenever `has_surviving_data_writes || (txn->isolation_level_ == IsolationLevel::SERIALIZABLE && has_overlay && plan.has_ddl_changes)`, emit `batch.Put(engine_->cf_meta(), kLastCommitTsMetaKey, EncodeUint64BE(commit_ts))` (`bump_global_ts = true`).
   - **Step 3 — `engine_->WriteBatch(&batch, sync_wal_)`:**
     - On I/O failure: call `ssi_manager_->OnAbort(txn->txn_id_)` if SSI validated, return error (caller calls `Abort()` which aborts overlay!).
   - **Step 4 — Publish strictly in order:**
     - If `bump_global_ts`: `global_ts_.store(commit_ts, std::memory_order_release)`.
     - If `SERIALIZABLE && !safe_snapshot_exempt_`: call `ssi_manager_->FinalizeCommit(txn->txn_id_, commit_ts, std::move(written_keys_by_table), prepared)` (always succeeds — validation already passed in Step 1.5 before `WriteBatch`!).
     - Unlock `commit_mutex_` BEFORE calling `catalog->ApplyTxnOverlayCommit(txn->txn_id_)`!
       *(CRITICAL LOCK ORDER CHECK: Global lock hierarchy is `schema_lock_ -> cache_mu_ -> commit_mutex_`! Therefore `ApplyTxnOverlayCommit` (which acquires `cache_mu_`) MUST run strictly AFTER `commit_mutex_` is unlocked — and still strictly BEFORE `Session` releases exclusive `schema_lock_`! Since `Session` holds exclusive `schema_lock_` throughout `Commit()`, zero concurrent readers can observe `Catalog` between `WriteBatch` and `ApplyTxnOverlayCommit`!)*
     - Release `lock_manager_->ReleaseAll(txn->txn_id_)` and call `registry_->OnCommit` / `Unregister`.

---

### 4.4 `Session` Integration (`src/server/session.hpp`, `src/server/session.cpp`)

1. **Schema Lock Ownership in `Session` (`src/server/session.hpp`):**
   Keep `txn_schema_lock_` (`std::shared_lock<SharedGate>`) AND add `txn_schema_excl_lock_` (`std::unique_lock<SharedGate>`), declared immediately before `active_txn_` so RAII teardown always destroys `active_txn_` BEFORE unlocking either schema lock!
   - Add helper `Session::UnlockTxnSchemaLocks()` (unlocks whichever of `txn_schema_lock_` / `txn_schema_excl_lock_` owns a lock).
   - Add helper `Session::UpgradeTxnSchemaLockToExclusive() -> Status`:
     - If `txn_schema_excl_lock_.owns_lock()` -> already upgraded, return `Status::Ok()` immediately!
     - Otherwise assert `txn_schema_lock_.owns_lock()`.
     - Build `deadlock_check` lambda calling `db_->txn_manager()->lock_manager()->HasWaiterForHolder(active_txn_->txn_id())`.
     - Call `Status st = db_->catalog()->TryUpgradeSchemaLockToExclusive(txn_schema_lock_, activity_.get(), gucs_.effective.lock_timeout_ms, deadlock_check, &txn_schema_excl_lock_)`:
       - On `Status::Ok()`: `txn_schema_lock_` is released (non-unlocking `.release()`) and `txn_schema_excl_lock_` adopts exclusive ownership!
       - On error (`40P01`, `55P03`, `57014`, `57P01`): `txn_schema_lock_` remains owned intact!
2. **Executing DDL Inside `IN_TXN` (`Session::ExecuteInActiveTxnState`):**
   - Keep `VACUUM` and `ANALYZE` rejected with `0A000` (`FEATURE_NOT_SUPPORTED`).
   - When `IsDdlStmt(stmt.kind)`:
     1. Check `CheckReadOnlyReject(stmt, active_txn_->access_mode())` -> `25006` (`FailInTxn`) BEFORE touching `schema_lock_`!
     2. Upgrade schema lock: `Status up_st = UpgradeTxnSchemaLockToExclusive();`
        - On `ADMIN_SHUTDOWN` (`57P01`): `AbortForTermination()`, return `up_st`.
        - On any other error (`40P01`, `55P03`, `57014`): `FailInTxn(up_st)`.
     3. Mark `active_txn_->MarkQueryExecuted()` and `txn_mgr->BeginStatement(active_txn_.get())`.
     4. Call `ExecuteDdlInTxn(stmt)`:
        - `Binder::Bind(stmt, *catalog)` (sees `active_txn_overlay_` automatically!).
        - Dispatch to `catalog->CreateTableInTxn`, `DropTableInTxn`, `CreateIndexInTxn(req, active_txn_.get(), savepoint_depth)`, or `DropIndexInTxn`.
        - On failure: call `active_txn_->RollbackStatement()` (clears any partial `CREATE INDEX` backfill writes!), transition to `FAILED_TXN` (`'E'`), return error!
        - On success: return `QueryResult{.command_tag = "CREATE TABLE" | "DROP TABLE" | "CREATE INDEX" | "DROP INDEX"}`!
3. **Deadlock-Free `READ ONLY DEFERRABLE` Safe-Snapshot Waiting vs Schema Lock Upgrade (Engineering Call):**
   - `EnsureSafeSnapshot(txn)` only runs on a `SERIALIZABLE READ ONLY DEFERRABLE` transaction strictly **before** its first snapshot-consuming query has bound or read any table (`!txn->query_executed() && !txn->safe_snapshot_exempt()`).
   - If a `DEFERRABLE` reader held shared `schema_lock_` while sleeping on `SsiManager::State::cv` waiting for an active `SERIALIZABLE READ WRITE` transaction `T1`, and `T1` tried to upgrade `schema_lock_` for DDL, the two would deadlock across `SharedGate` and `SsiManager`.
   - **Resolution:** Release / defer shared `schema_lock_` around `AcquireSafeSnapshot`:
     - In `ExecuteInIdleState` (autocommit) and `ExecuteExplain` (`owned_txn`): acquire the safe snapshot BEFORE acquiring temporary `schema_lock` (or release temporary `schema_lock` around `EnsureSafeSnapshot` and re-acquire via `TryAcquireSchemaSharedLock`).
     - In `ExecuteInActiveTxnState` / `ExecuteExplain` (with `active_txn_`): temporarily `txn_schema_lock_.unlock()` strictly around `AcquireSafeSnapshot(active_txn_.get(), activity_.get())`, then immediately re-acquire `txn_schema_lock_` via `catalog->TryAcquireSchemaSharedLock(activity_.get(), gucs_.effective.lock_timeout_ms)`!
     - If `EnsureSafeSnapshot` fails with a non-`57P01` error (e.g., `57014`) leaving `txn_schema_lock_` unlocked in `FAILED_TXN`, `ExecuteRollbackToSavepoint` re-acquires shared `txn_schema_lock_` before recovering to `IN_TXN` (when `!txn_schema_lock_.owns_lock() && !txn_schema_excl_lock_.owns_lock()`).
   - Result: `T1`'s DDL upgrades `schema_lock_` and commits cleanly without blocking on `T2`, `T2` wakes from `AcquireSafeSnapshot`, re-acquires shared `schema_lock_`, and BOTH transactions succeed with zero deadlock!

4. **Savepoints, Commit & Abort Wiring in `Session`:**
   - `SAVEPOINT`: after `active_txn_->Savepoint(name)`, call `db_->catalog()->OnTxnSavepoint(active_txn_->txn_id())`.
   - `ROLLBACK TO SAVEPOINT`: after `active_txn_->RollbackToSavepoint(name)`, call `db_->catalog()->OnTxnRollbackToSavepoint(active_txn_->txn_id(), *target_idx)`.
   - `RELEASE SAVEPOINT`: after `active_txn_->ReleaseSavepoint(name)`, call `db_->catalog()->OnTxnReleaseSavepoint(active_txn_->txn_id(), *target_idx)`.
   - `COMMIT`: call `txn_mgr->Commit(active_txn_.get(), db_->catalog())`; on failure, `AbortAndResetExplicitTxn("commit_failed")` calls `db_->catalog()->AbortTxnOverlay(txn_id)` BEFORE unlocking `txn_schema_excl_lock_`!
   - `AbortAndResetExplicitTxn`:
     1. `catalog->AbortTxnOverlay(active_txn_->txn_id())` (while exclusive `schema_lock_` is still held!).
     2. `txn_mgr->Abort(active_txn_.get())`, `active_txn_.reset()`.
     3. `UnlockTxnSchemaLocks()` (releases `txn_schema_excl_lock_` or `txn_schema_lock_`).
   - `BeginChainedTxn`: unlocks previous locks via `UnlockTxnSchemaLocks()`, then acquires fresh **shared** `txn_schema_lock_` for the new chained transaction!
   - `~Session()`: calls `AbortAndResetExplicitTxn("session_close")` -> aborts overlay, aborts txn, unlocks schema lock!

---

### 4.5 Explicit Edge-Case Checklist

1. **`CREATE TABLE IF NOT EXISTS` / `DROP TABLE IF EXISTS` / `CREATE INDEX IF NOT EXISTS` / `DROP INDEX IF EXISTS` inside `BEGIN`:**
   - No-op branches return `Status::Ok()` with appropriate command tag without modifying overlay.
2. **Same-name `DROP TABLE t; CREATE TABLE t (...);` & `DROP INDEX idx; CREATE INDEX idx ...;` inside `BEGIN`:**
   - Fresh `table_id` / `index_id` allocated monotonically; old committed object gets `DeleteRange` on `COMMIT`, new object gets fresh prefix; `ROLLBACK` restores old object completely untouched.
3. **Keyless table (`has_hidden_rowid`) created inside `BEGIN`, inserted into, rolled back to savepoint, inserted again, committed & restarted:**
   - In-memory `staged_rowid_next` produces strictly monotonic `_rowid`s, flushes `seq:rowid:<tid>` in the atomic `COMMIT` `WriteBatch`, and survives restart without `_rowid` collision; on `ROLLBACK`, zero `seq:rowid:<tid>` key is written to `cf_meta`.
4. **Rollback after `CREATE TABLE` + `INSERT` + `CREATE INDEX`:**
   - Zero tables in `Catalog`, zero keys in `cf_meta`, zero rows/index entries in `cf_data`, even across DB close & reopen!
5. **`m2_txn_concurrency_test.cpp` legacy `0A000` assertions (lines 171 & 400):**
   - Update those two assertions to use `VACUUM` and `ANALYZE counters` (which remain forbidden inside `BEGIN` with `0A000`), preserving their exact failed-txn `'E'` / `25P02` / non-deadlocking coverage.
6. **Code Style:**
   - Clear logical blank lines separating phases/blocks + detailed educational comments explaining *why* (lock upgrade, cross-lock deadlock detection, lock-order preservation at `Commit()`, delta overlay savepoint snapshots).
   - Zero compiler warnings (`-Wall -Wextra -Wpedantic`), `ruff` clean for Python E2E.

---

## 5. Testing Strategy

1. **Unit Tests (`tests/unit/shared_gate_upgrade_test.cpp` or `session_activity_test.cpp`, `tests/unit/catalog_test.cpp`, `tests/unit/lock_manager_test.cpp`):**
   - `SharedGate::UpgradeSharedToExclusiveInterruptible`: solo instant upgrade, waiting for other readers (`active_readers: 2 -> 1` wakeup!), dual-upgrader immediate `40P01`, `lock_timeout` (`55P03`), `RequestCancel` (`57014`), `RequestTerminate` (`57P01`) all preserving caller's shared hold on failure, plus `deadlock_check` callback + `NotifyWaiters()` cross-lock deadlock wakeup (`40P01`).
   - `LockManager::HasWaiterForHolder`: direct waiter, transitive 2-hop waiter (`T3 -> T2 -> T1`), cleared after cancel/release, and `SetOnWaiterBlockedCallback` fired outside `state_->mu`.
   - `Catalog` transactional overlay unit tests: `CreateTableInTxn`/`DropTableInTxn`/`CreateIndexInTxn`/`DropIndexInTxn`, savepoint snapshot/rollback/release, `PrepareTxnOverlayCommit` + `ApplyTxnOverlayCommit` vs `AbortTxnOverlay`, keyless `AllocateRowId` staging.
2. **Integration Tests (`tests/integration/transactional_ddl_test.cpp`):**
   - Atomic `BEGIN; CREATE TABLE; INSERT; CREATE [UNIQUE] INDEX; SELECT (IndexScan); COMMIT;` + DB close & reopen durability check.
   - Full `ROLLBACK` of `CREATE TABLE` + `INSERT` + `CREATE INDEX` + `DROP TABLE` + `DROP INDEX` verifying zero disk residue in RocksDB & clean reopen.
   - Nested & shadowed `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RELEASE SAVEPOINT` across mixed DDL + DML (including `UPDATE` -> `SAVEPOINT sp` -> `DROP TABLE` -> `ROLLBACK TO sp` -> `COMMIT` preserving the `UPDATE`!, and `CREATE TABLE` -> `INSERT` -> `SAVEPOINT sp` -> `CREATE UNIQUE INDEX` -> `ROLLBACK TO sp` -> `COMMIT`).
   - Same-name `DROP TABLE t; CREATE TABLE t (different schema); INSERT; COMMIT;` AND `DROP INDEX idx; CREATE INDEX idx ...; COMMIT;` AND `CREATE TABLE tmp; INSERT; DROP TABLE tmp; COMMIT;` (verifying zero orphan keys in `cf_data`).
   - Keyless table (`CREATE TABLE keyless (a INT)`) created inside `BEGIN`, inserted, savepoint rolled back, inserted again, committed, reopened, and inserted again without `_rowid` collision.
   - `CREATE UNIQUE INDEX` inside `BEGIN` catching duplicate in uncommitted rows (`23505`), transitioning to `'E'`, rolling back statement cleanly, and recovering via `ROLLBACK TO SAVEPOINT`.
   - Transactional `pg_catalog.pg_class` / `pg_attribute` / `pg_index` / `'t'::regclass` visibility inside `BEGIN`, disappearing on `ROLLBACK` / `ROLLBACK TO SAVEPOINT`.
   - Concurrency & Deadlocks:
     - DDL transaction upgrades `schema_lock_` waiting for an existing reader to finish, then blocks new readers until `COMMIT`/`ROLLBACK` (while lock-free `pg_catalog.pg_stat_activity` / `pg_locks` stay unblocked!).
     - Dual-session upgrade deadlock (`s1` & `s2` both `BEGIN`, both run `CREATE TABLE` -> second gets `40P01`, rolls back, first succeeds!).
     - Cross-lock `RowLock <-> SchemaLock` deadlock (`s1` holds row lock, `s2` waits on `s1`'s row lock, `s1` runs `CREATE TABLE` -> immediate `40P01` in BOTH orders!).
     - `lock_timeout` (`55P03`) and `pg_cancel_backend` (`57014`) on blocked schema-lock upgrade.
   - `READ ONLY` rejects transactional DDL with `25006` without upgrading `schema_lock_`; `SET TRANSACTION` after DDL returns `25001`; `CREATE INDEX` in `REPEATABLE READ` / `SERIALIZABLE` returns `40001` if another transaction committed rows on that table after `BEGIN` (preventing silent index corruption); `SERIALIZABLE` `DROP TABLE` conflicts with retained SIRead locks (`40001`), and a doomed `SERIALIZABLE` pure-DDL commit (`CREATE TABLE`) returns `40001` with zero persisted metadata on reopen; a waiting `SERIALIZABLE READ ONLY DEFERRABLE` reader does not deadlock a concurrent `SERIALIZABLE` DDL transaction (both succeed!).
   - `VACUUM` and `ANALYZE` remain rejected inside `BEGIN` with `0A000`.
3. **SQLLogicTest (`tests/sqllogictest/suites/transactional_ddl.test`):**
   - Multi-statement transactional `CREATE/DROP TABLE` & `CREATE/DROP INDEX`, `ROLLBACK`, `SAVEPOINT`/`ROLLBACK TO`/`RELEASE`, same-name recreate, `CREATE UNIQUE INDEX` duplicate error + savepoint recovery, `pg_class`/`pg_attribute`/`pg_index` visibility, `READ ONLY` (`25006`), `SET TRANSACTION` after DDL (`25001`), `COMMIT/ROLLBACK AND CHAIN`, and `VACUUM`/`ANALYZE` (`0A000`).
4. **Live TCP E2E (`tests/e2e/test_transactional_ddl.py`, `ruff` clean):**
   - Live `psycopg3` transactional `CREATE TABLE` + `INSERT` + `CREATE INDEX` + `COMMIT` (and `ROLLBACK` invisibility across connections + server restart durability!).
   - Live `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` across mixed DDL & DML.
   - Live dual-connection schema-lock upgrade deadlock (`DeadlockDetected` / `40P01`) and cross-lock row-vs-schema deadlock (`40P01`), plus `CancelRequest` (`57014`) interrupting a blocked schema-lock upgrade while `pg_stat_activity` stays observable!

---

## 6. Left to the Builder

- Exact placement of `CatalogCommitPlan` / `TxnCatalogOverlay` (inline in `catalog.hpp`/`catalog.cpp` or a dedicated `src/catalog/catalog_overlay.{hpp,cpp}`).
- Exact wording of `40P01` error messages for schema-lock upgrade deadlocks.
- Helper decomposition inside `catalog.cpp` to share validation & index-key encoding between standalone and in-transaction DDL without duplicating logic.
