# Partitioning Stage 1C Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement automatic `RANGE` interval partitioning (temporal and integer), TTL `retention` reclamation, online `ALTER TABLE parent SET/RESET (...)`, and the unified `PartitionLifecycleWorker` background engine with deadlock-free autonomous on-demand partition creation and full `REPEATABLE READ` RYOW semantics.

**Architecture:** Build bottom-up respecting RockSQL's acyclic 6-library compile firewall: (1) pure bucket math & 63-byte naming in `src/catalog/partition_interval_math.{hpp,cpp}`, (2) delegated WFG deadlock detection + atomic `DowngradeAndCoGrant` in `src/txn/lock_manager.{hpp,cpp}`, (3) adopted auto-partition tracking in `Transaction` + `CatalogStore::VisibleSnapshot` overlay + `pg_class.reloptions`, (4) binder & DDL policy validation + parent-only reloption filtering, (5) `txn_`-scoped execution routing + `PartitionLifecycleManager::EnsureAutoPartitionForRow`, and (6) `PartitionLifecycleWorker` integrated into `ResourceScheduler` & `Database` with injectable `PartitionClockFn` and `RunPartitionMaintenanceNow()`.

**Tech Stack:** C++20, RocksDB UDT, Protobuf, GoogleTest, Ninja, `scripts/check_layer_deps.py`, ASan+UBSan, TSan.

**Spec:** `docs/superpowers/specs/2026-12-20-partitioning-stage-1c-auto-interval-ttl-lifecycle-design.md`

## Global Constraints

- Strict 6-library compile firewall (`python3 scripts/check_layer_deps.py` must exit 0 with 0 errors, 0 SCCs, 0 new `>2,500`-LOC warnings, `txn/lock_manager.hpp` <= 8.0% fan-in, `txn/txn.hpp` <= 20.0% fan-in).
- Zero `-Wall -Wextra -Wpedantic` warnings on all touched/created files; zero `dynamic_cast<...>`; zero new `thread_local`.
- RockSQL C++20 style: logical blank lines, detailed comments, braced control flow, sorted `src/`-relative includes.
- Group commits per logical task using Conventional Commits; no meaningless `phasexxx` names or commit messages.
- Public `datetime_utils` in `src/common/types/value.hpp` only (never include private `value_internal.hpp`).
- `TxnManager::Commit` automatically invokes `SidecarCoordinator::OnDdlOpsCommitted(journal.sidecar_ops(), commit_ts)` — never manually invoke sidecar activation/retirement from `PartitionLifecycleManager`.

## Review Focus

1. **Cross-owner FIFO deadlock under autocommit**: `Txn A` holds `RE(parent)`, `Txn B` (`DROP/ALTER TABLE parent`) queues for `AE(parent)`, `Txn A` spawns `auto_owner_id` requesting `SUE(parent)` — must fail immediately with `40P01` via `delegating_owner_id` WFG check (zero hang).
2. **Truncated `child_name < parent_name` alphabetical inversion**: 55+-byte parent name where `<parent_prefix>_<hash>__p_<tag>` sorts lexicographically before `parent_name` under concurrent `INSERT` + `DROP/ALTER TABLE parent` — must never AB-BA deadlock (proven by canonical MDL sort + `DowngradeAndCoGrant`).
3. **Second auto-partition adoption inside one `REPEATABLE READ` transaction**: inserting into bucket 1, reading it back, inserting into bucket 2, reading both back — `CatalogStore::RyowCacheEntry` must key on `adopted_partition_epoch` so bucket 2 is immediately visible, and `HasMetaWrites()` must stay `false`.
4. **Mixed `ALTER TABLE parent SET (partition_interval = ..., toast_threshold = ...)` and pure `ALTER TABLE parent SET/RESET (partition_interval = ...)` with existing children**: parent-only options must be stripped before child propagation so existing children never fail with `22023`, while child-applicable options still propagate.
5. **`INT64_MIN` / `INT32_MAX` overflow / BC dates / `MAXVALUE` / `DEFAULT` boundary safety**: negative integer tags use unsigned `uint64_t{0} - static_cast<uint64_t>(lo)` (zero UBSan), overflow returns `22003`, BC dates produce identifier-safe `bcYYYY...` tags, and `DEFAULT` / `MAXVALUE` partitions never expire under TTL `retention`.

---

### Task 1: Canonical Partition Interval & Bucket Alignment Math

**Files:**
- Create: `src/catalog/partition_interval_math.hpp`
- Create: `src/catalog/partition_interval_math.cpp`
- Modify: `CMakeLists.txt` (add `src/catalog/partition_interval_math.cpp` to `rocksql_storage` and `tests/unit/partition_interval_math_test.cpp` to `rocksql_storage_txn_tests`)
- Test: `tests/unit/partition_interval_math_test.cpp`

**Interfaces:**
- Consumes: `PartitionIntervalValue`, `PartitionBoundSpec` (`src/catalog/catalog_types.hpp`), `datetime_utils::{CivilFromPgDays, PgDaysFromCivil, FloorDivTimestamp, CurrentUtcPgUsecs, AddIntervalToTimestamp, NegateInterval}` (`src/common/types/value.hpp`), `KeyCodec::EncodeValueAsc` (`src/storage/key_codec.hpp`), `XXH3_64bits` (`src/common/base/hash_utils.hpp`).
- Produces:
  - `struct ComputedPartitionBucket` (`lower_val`, `upper_val`, `bound_spec`, `canonical_tag`)
  - `ParsePartitionIntervalOption(std::string_view raw, LogicalType key_type) -> Result<PartitionIntervalValue>`
  - `ParseTemporalPolicyIntervalOption(std::string_view raw, LogicalType key_type, std::string_view option_name) -> Result<PartitionIntervalValue>`
  - `FormatPartitionIntervalValue(const PartitionIntervalValue& iv) -> std::string`
  - `ComputePartitionBucket(const Value& key_val, LogicalType key_type, const PartitionIntervalValue& interval) -> Result<ComputedPartitionBucket>`
  - `ComputeLookaheadBucket(int64_t now_pg_usecs_utc, LogicalType key_type, const PartitionIntervalValue& interval, uint32_t bucket_offset) -> Result<ComputedPartitionBucket>`
  - `IsPartitionExpiredByRetention(const PartitionBoundSpec& bound, LogicalType key_type, const PartitionIntervalValue& retention, int64_t now_pg_usecs_utc) -> Result<bool>`
  - `BuildAutoPartitionTableName(std::string_view parent_name, std::string_view canonical_tag, uint32_t collision_suffix = 0) -> std::string`

- [ ] **Step 1: Write unit tests in `tests/unit/partition_interval_math_test.cpp`**
  Cover `DATE` / `TIMESTAMP` / `TIMESTAMPTZ` (fixed hours/days/weeks + calendar months/years + leap years + pre-2000 + BC dates), `INT4` / `INT8` (positive, zero, negative, `INT64_MIN` UBSan safety, `INT32_MAX`/`INT64_MAX` `22003` overflow), mixed-interval `22023` rejection, `DATE` sub-day `22023` rejection, `BuildAutoPartitionTableName` 63-byte cap & `XXH3` hash stability + collision suffix, `FormatPartitionIntervalValue`, and `IsPartitionExpiredByRetention` exact boundary (`upper == cutoff` expires, `upper > cutoff` retained, `DEFAULT` / `MAXVALUE` never expire).
- [ ] **Step 2: Implement `src/catalog/partition_interval_math.{hpp,cpp}` and wire into `CMakeLists.txt`**
  Use `__int128` `FloorDivI128`, unsigned magnitude for negative integer tags, `bcYYYY` for `year <= 0`, and strictly public `datetime_utils`.
- [ ] **Step 3: Build and run `rocksql_storage_txn_tests --gtest_filter=PartitionIntervalMathTest.*`**
  Expected: 100% PASS, 0 compiler warnings.
- [ ] **Step 4: Commit**
  `feat(catalog): add canonical partition interval and bucket alignment math`

---

### Task 2: LockManager Delegated WFG Deadlock Guard & Atomic Lock Handoff

**Files:**
- Modify: `src/txn/lock_manager.hpp`
- Modify: `src/txn/lock_manager.cpp`
- Test: `tests/unit/lock_manager_test.cpp`

**Interfaces:**
- Consumes: Existing `LockManager::Acquire`, `TxnShard::fp_slots_`, `TxnShard::held_locks`, `HasCycleLocked`, `KeyShard::table`, `wfg_mu_`.
- Produces:
  - `LockManager::Acquire(..., uint64_t delegating_owner_id = 0)` — WFG cycle detection treats `delegating_owner_id -> txn_id` as an active edge and checks reachability of both `txn_id` and `delegating_owner_id`.
  - `LockManager::OwnerHoldsConflictingMode(uint64_t owner_id, LockResourceKind kind, std::string_view logical_key, RowLockMode requested_mode) const -> bool` — inspects BOTH `fp_slots_` and `held_locks` under `TxnShard::mu`.
  - `LockManager::DowngradeAndCoGrant(uint64_t from_owner_id, uint64_t to_owner_id, uint32_t to_session_pid, uint32_t table_id, LockResourceKind kind, std::string_view logical_key, RowLockMode co_mode) -> Status` — atomically downgrades `from_owner_id`'s `ACCESS_EXCLUSIVE` lock to `co_mode` and co-grants `co_mode` to `to_owner_id` (updating both `TxnShard`s in ascending shard order, `KeyShard`, `undo_log` on `to_owner_id`, and `strong_lock_counts_` cleanly, then waking any compatible waiters on `KeyShard`).

- [ ] **Step 1: Add unit tests to `tests/unit/lock_manager_test.cpp`**
  Test: (a) `OwnerHoldsConflictingMode` detects conflicts for both fast-path weak locks (`RE`/`AS` in `fp_slots_`) and strong locks (`held_locks`); (b) `Acquire` with `delegating_owner_id` detects both direct self-conflict and 3-way cross-owner FIFO deadlock (`Txn A` holds `RE`, `Txn B` waits for `AE`, `auto_owner` delegated by `Txn A` requests `SUE` -> returns `40P01` immediately); (c) `DowngradeAndCoGrant` atomically downgrades `from_owner` `AE -> RE` and grants `RE` to `to_owner`, blocks concurrent `AE` even after `ReleaseAll(from_owner)`, and allows `RollbackToUndoMark` on `to_owner` to release cleanly.
- [ ] **Step 2: Implement the 3 primitives in `src/txn/lock_manager.{hpp,cpp}`**
  Strictly preserve `wfg_mu (L0) -> TxnShard[0..63] (L1, asc) -> KeyShard[0..63] (L2, asc)` lock ordering (when `DowngradeAndCoGrant` touches two different `TxnShard`s, lock `min(s1, s2)` then `max(s1, s2)`, or single lock when `s1 == s2`, then `KeyShard`).
- [ ] **Step 3: Build and run `rocksql_storage_txn_tests --gtest_filter=LockManagerTest.*`**
  Expected: 100% PASS, 0 compiler warnings.
- [ ] **Step 4: Commit**
  `feat(txn): add delegated WFG cycle detection and atomic lock handoff`

---

### Task 3: Adopted Auto-Partition RYOW Overlay, `auto_created_partition` Plumbing & `pg_class.reloptions`

**Files:**
- Modify: `src/txn/txn.hpp`
- Modify: `src/catalog/catalog_types.hpp`
- Modify: `src/catalog/catalog_ddl_table.cpp`
- Modify: `src/catalog/catalog_store.hpp`
- Modify: `src/catalog/catalog_store.cpp`
- Modify: `src/catalog/pg_catalog/pg_live_catalog_tables.cpp`
- Test: `tests/unit/catalog_partition_epoch_test.cpp`

**Interfaces:**
- Consumes: `FormatPartitionIntervalValue` (Task 1), `CatalogSnapshot::ApplyIncrementalMetaDelta` (`src/catalog/catalog_snapshot.cpp`).
- Produces:
  - `Transaction::RecordAdoptedAutoPartition(uint32_t child_tid)`, `HasAdoptedAutoPartitions() const`, `adopted_auto_partition_ids() const`, `AdoptedPartitionEpoch() const` (zero effect on `HasMetaWrites()`).
  - `CreateTableRequest::auto_created_partition = false` copied into `TableCatalogEntry::auto_created_partition` in `BuildValidatedTableEntry`.
  - `CatalogStore::RyowCacheEntry::adopted_partition_epoch` and `CatalogStore::VisibleAndCommittedSnapshots` / `BuildRyowSnapshot` adopted auto-partition overlay (including drop+recreate `(schema, name)` collision cleanup for both table and indexes).
  - `MakeTableRelOptionsArray` exposing `partition_interval`, `retention`, and `partition_precreate` in `pg_class.reloptions`.

- [ ] **Step 1: Add unit tests to `tests/unit/catalog_partition_epoch_test.cpp`**
  Test: (a) `CreateTableRequest::auto_created_partition = true` persists and survives snapshot reload; (b) `REPEATABLE READ` `Transaction` adopting 1st and 2nd post-snapshot partitions sees both via `VisibleSnapshot` / `GetPartitionDirectory(parent, txn)` while `HasMetaWrites() == false`; (c) drop+recreate collision where `old_tid` existed at `read_ts()` and a new `adopted_tid` reuses the same `(schema, table_name)` overlays cleanly without duplicate-name errors.
- [ ] **Step 2: Implement changes in `txn.hpp`, `catalog_types.hpp`, `catalog_ddl_table.cpp`, `catalog_store.{hpp,cpp}`, and `pg_live_catalog_tables.cpp`**
  Keep `BuildRyowSnapshot` clean: when `txn.HasAdoptedAutoPartitions()`, pull adopted tables from `latest` committed snapshot, emit delete `ObjectDelta`s for any stale `base` table/index colliding by `(schema, name)` that no longer exists in `latest`, emit put `ObjectDelta`s for adopted tables, then overlay any uncommitted `txn` meta writes.
- [ ] **Step 3: Build and run `rocksql_storage_txn_tests --gtest_filter="CatalogPartitionEpochTest.*:PartitionDirectoryTest.*"`**
  Expected: 100% PASS, 0 compiler warnings.
- [ ] **Step 4: Commit**
  `feat(catalog): support adopted auto-partition RYOW overlay and policy reloptions`

---

### Task 4: Partition Policy Storage Options, Binder Validation & Online `ALTER TABLE`

**Files:**
- Modify: `src/binder/bound_stmt.hpp`
- Modify: `src/binder/bind_ddl_alter.cpp`
- Modify: `src/binder/bind_ddl_partition.cpp`
- Modify: `src/ddl/ddl_partition_executor.cpp`
- Modify: `src/ddl/alter_table_executor.cpp`
- Test: `tests/unit/partition_binder_test.cpp`

**Interfaces:**
- Consumes: `ParsePartitionIntervalOption`, `ParseTemporalPolicyIntervalOption` (Task 1).
- Produces:
  - `BoundTableStorageOptions::{partition_interval, retention, partition_precreate}`
  - `CreateTableRequest::partition_policy` populated on `CREATE TABLE ... PARTITION BY RANGE (...) WITH (...)`
  - Bidirectional `DEFAULT` partition vs `partition_interval` mutual exclusion (`22023`) in both binder and DDL execution
  - Online parent-only `ALTER TABLE parent SET/RESET (partition_interval, retention, partition_precreate)` in `ExecuteAlterParentRelOptionsInTxn` (strips parent-only keys before `apply_to_child`, skips `apply_to_child` when empty, allowed inside explicit `BEGIN ... COMMIT` transactions, bumps `replica_epoch` only)
  - Rejection (`22023`) of partition policy options on concrete/non-parent tables in `HandleSetOrResetRelOptions`.

- [ ] **Step 1: Expand `tests/unit/partition_binder_test.cpp`**
  Cover: valid `partition_interval` (string & integer forms for `INT4`/`INT8`, fixed & calendar intervals for `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`), `retention` (with or without `partition_interval`), `partition_precreate` (`0..32`), all `22023` error cases (non-partitioned, `LIST`/`HASH`, multi-col `RANGE`, unsupported types `TEXT`/`FLOAT8`/`NUMERIC`/`UUID`, mixed intervals, sub-day on `DATE`, negative/zero, `INT4 > INT32_MAX`, `precreate > 32` or `< 0`), and `DEFAULT` partition mutual exclusion in both directions.
- [ ] **Step 2: Implement binder and DDL executor updates**
  Update `bound_stmt.hpp`, `bind_ddl_alter.cpp`, `bind_ddl_partition.cpp`, `ddl_partition_executor.cpp`, and `alter_table_executor.cpp`.
- [ ] **Step 3: Build and run `rocksql_frontend_opt_tests --gtest_filter="PartitionBinderTest.*:PartitionParserTest.*"`**
  Expected: 100% PASS, 0 compiler warnings.
- [ ] **Step 4: Commit**
  `feat(ddl): enable partition lifecycle policy options and online parent reconfiguration`

---

### Task 5: Snapshot-Consistent Execution Routing & Autonomous On-Demand Partition Creation

**Files:**
- Create: `src/server/partition_lifecycle_manager.hpp`
- Create: `src/server/partition_lifecycle_manager.cpp`
- Modify: `CMakeLists.txt` (add `src/server/partition_lifecycle_manager.cpp` to `rocksql_server`)
- Modify: `src/execution/exec_context.hpp`
- Modify: `src/execution/operators/partition_dml.cpp`
- Modify: `src/execution/operators/partition_update.cpp`
- Modify: `src/server/database.hpp`
- Modify: `src/server/database.cpp`
- Modify: `src/server/session.cpp`

**Interfaces:**
- Consumes: `ComputePartitionBucket`, `BuildAutoPartitionTableName` (Task 1); `LockManager::Acquire(..., delegating_owner_id)`, `OwnerHoldsConflictingMode`, `DowngradeAndCoGrant` (Task 2); `Transaction::RecordAdoptedAutoPartition`, `CreateTableRequest::auto_created_partition` (Task 3); `ddl::ExecuteCreatePartitionChildInTxn`, `CanonicalizeMdlTargets`.
- Produces:
  - `ExecCallbacks::ensure_auto_partition(uint32_t parent_table_id, const std::vector<Value>& key_vals, Transaction* caller_txn) -> Result<uint32_t>`
  - `PartitionLifecycleManager::EnsureAutoPartitionForRow(uint32_t parent_table_id, const std::vector<Value>& key_vals, Transaction* caller_txn, uint32_t session_pid, uint64_t lock_timeout_ms, SessionActivity* activity) -> Result<uint32_t>`
  - `Database::partition_lifecycle_manager() const`
  - `PhysicalPartitionInsert` & `PhysicalPartitionUpdate` routing against `txn_` (`GetPartitionDirectory(..., txn_)`, `GetTableById(..., CatalogReadContext{txn_})`).

- [ ] **Step 1: Update `src/execution/exec_context.hpp`, `partition_dml.cpp`, and `partition_update.cpp`**
  Extend `ensure_auto_partition` callback to pass `txn_`, and switch all `GetPartitionDirectory` / `GetTableById` lookups in `partition_dml.cpp` and `partition_update.cpp` to pass `txn_` / `CatalogReadContext{txn_}` so post-snapshot partitions always route through adoption (`RE(child)` + `RecordAdoptedAutoPartition`).
- [ ] **Step 2: Create `src/server/partition_lifecycle_manager.{hpp,cpp}` implementing `EnsureAutoPartitionForRow`**
  Keep header fan-in clean (forward-declare `Catalog`, `Database`, `LockManager`, `Transaction`, `TxnManager`). Implement direct self-conflict `55000` check, canonical sorted MDL (`SCHEMA(AS)`, `TABLE(parent, SUE)`, `TABLE(child_name, AE)`, outgoing FK `ref_table(SRE)`, parent & cloned child `INDEX(AE)`), delegated WFG `Acquire`, double-checked idempotency (peer-created adoption path with `RE(existing_child)` + retry on concurrent drop), full child inheritance parity (`preserve_column_ids`, `initial_next_col_id`, cleared `IDENTITY`, PK, CHECK, FK, toast, columnar, `auto_created_partition = true`), `DowngradeAndCoGrant` before `Commit`, rollback cleanup on error, `RecordAdoptedAutoPartition`, and structured log `partition_auto_created`.
- [ ] **Step 3: Wire `PartitionLifecycleManager` into `Database` and `Session::BuildExecContext`**
  Inject `ensure_auto_partition` in `Session::BuildExecContext` (`src/server/session.cpp`).
- [ ] **Step 4: Build `rocksql_integration_tests` and verify existing partition tests pass (`PartitionDmlTest.*`, `PartitionDdlTest.*`, `PartitionQueryTest.*`)**
  Expected: 100% PASS, 0 compiler warnings, `python3 scripts/check_layer_deps.py` exit 0.
- [ ] **Step 5: Commit**
  `feat(server): implement autonomous on-demand range partition creation`

---

### Task 6: Unified `PartitionLifecycleWorker`, Lookahead Pre-Creation, TTL Retention Drop & Injectable Clock

**Files:**
- Modify: `src/common/base/config.hpp`
- Modify: `src/server/concurrency_policy.hpp`
- Modify: `src/server/guc_registry.cpp`
- Modify: `src/server/resource_scheduler.hpp`
- Modify: `src/server/resource_scheduler.cpp`
- Modify: `src/server/partition_lifecycle_manager.hpp`
- Modify: `src/server/partition_lifecycle_manager.cpp`
- Modify: `src/server/database.hpp`
- Modify: `src/server/database.cpp`

**Interfaces:**
- Consumes: `ComputeLookaheadBucket`, `IsPartitionExpiredByRetention` (Task 1); `PartitionLifecycleManager` child creation helpers (Task 5); `Catalog::ListReferencingForeignKeys`, `Catalog::ListDependentViewsOfTable`, `Catalog::ListOwnedSequences`, `Catalog::DropTableInTxn`.
- Produces:
  - `DbConfig::partition_maintenance_interval_ms = 10000`
  - `ConcurrencyPolicy::partition_maintenance_interval_ms = 10000` & `POSTMASTER_RO` GUC `partition_maintenance_interval_ms`
  - `using PartitionClockFn = std::function<int64_t()>;`
  - `struct PartitionMaintenanceStats` (`parents_scanned`, `partitions_precreated`, `partitions_dropped_ttl`, `partitions_skipped_locked`, `partitions_skipped_fk`, `partitions_skipped_views`, `partitions_sealed`, `errors`)
  - `PartitionLifecycleManager::RunMaintenancePass(const std::atomic<bool>* stop_flag = nullptr) -> PartitionMaintenanceStats`
  - `ResourceScheduler::StartMaintenance(..., partition_maint_tick_fn)` + `RunPartitionMaintenanceSerialized(...)` + clean shutdown strictly before `scheduler_->Stop()`
  - `Database::SetPartitionClockForTest(PartitionClockFn fn)` + `Database::RunPartitionMaintenanceNow() -> Result<PartitionMaintenanceStats>`

- [ ] **Step 1: Add `partition_maintenance_interval_ms` config, `ConcurrencyPolicy` field, and `GucRegistry` entry**
- [ ] **Step 2: Integrate `partition_maint_thread_` and `RunPartitionMaintenanceSerialized` into `ResourceScheduler`**
  Mirror `AutoAnalyzeLoop()` / `StopAutoAnalyzeThread()` 1-to-1; dispatch ticks at `WorkloadTier::L2_OLAP`; join `partition_maint_thread_` strictly before `scheduler_->Stop()`; expose `partition_maintenance_thread_running` in `ResourceSchedulerSnapshot`.
- [ ] **Step 3: Implement `PartitionLifecycleManager::RunMaintenancePass` (3-phase pipeline)**
  Phase 1: temporal lookahead pre-creation (`0..auto_create_lookahead`, lock-free pre-check, canonical `NOWAIT` MDL). Phase 2: TTL `retention` drop (`range_upper <= now() - retention`, incoming-FK + dependent-view guards, full canonical `NOWAIT` MDL including child indexes/sequences/extended stats, TOCTOU re-verify under MDL, `DropTableInTxn` -> O(1) `DeferredDropQueue` + automatic post-commit sidecar retirement). Phase 3: reserved Stage 2B tiering slot (`partitions_sealed`). Emit structured audit logs (`partition_auto_created`, `partition_ttl_dropped`, `partition_ttl_skipped_referencing_fk`, `partition_ttl_skipped_dependent_view`, `partition_lifecycle_tick`).
- [ ] **Step 4: Wire `SetPartitionClockForTest`, `RunPartitionMaintenanceNow`, and `StartMaintenance` callback in `Database`**
- [ ] **Step 5: Build and verify `rocksql_server_wire_tests` and `check_layer_deps.py`**
  Expected: 100% PASS, 0 compiler warnings, `check_layer_deps.py` exit 0.
- [ ] **Step 6: Commit**
  `feat(server): add unified partition lifecycle worker for lookahead and TTL retention`

---

### Task 7: Comprehensive Integration, Deadlock, Concurrency, Restart & Sanitizer Verification

**Files:**
- Create: `tests/integration/partition_lifecycle_test.cpp`
- Modify: `CMakeLists.txt` (add `tests/integration/partition_lifecycle_test.cpp` to `rocksql_integration_tests`)

**Interfaces:**
- Tests all Stage 1C end-to-end capabilities and all 5 Review Focus scenarios.

- [ ] **Step 1: Write `tests/integration/partition_lifecycle_test.cpp`**
  Cover:
  1. On-demand auto-creation via `INSERT`, `COPY FROM`, `ON CONFLICT DO UPDATE` cross-partition move, and `UPDATE` cross-partition move (temporal `DATE`/`TIMESTAMP`/`TIMESTAMPTZ` + integer `INT4`/`INT8`, inherited B-Tree/unique/sidecar indexes, outgoing FKs, `columnar_mode = 'replica'`).
  2. Explicit `BEGIN ... COMMIT` + `REPEATABLE READ` RYOW across multiple newly created partitions (insert bucket 1 -> select -> insert bucket 2 -> select -> update -> commit), `ROLLBACK` cleanup, `LOCK TABLE parent` self-deadlock fast-fail (`55000`), and concurrent `DROP TABLE parent` FIFO deadlock fast-fail (`40P01`, zero hang).
  3. 55+-byte parent name (`child_name < parent_name`) under concurrent `INSERT` + `DROP/ALTER TABLE parent` (zero AB-BA deadlock).
  4. Lookahead pre-creation (`auto_create_lookahead = 2` and `0`) via `SetPartitionClockForTest` + `RunPartitionMaintenanceNow()`.
  5. TTL `retention` reclamation: exact boundary `range_upper <= now() - retention`, `DEFAULT`/`MAXVALUE` preserved, `NOWAIT` skip under active `SELECT`, drop once `SELECT` finishes, incoming-FK skip, dependent-view skip, `DeferredDropQueue` physical reclamation, `PlanCache` refresh, and `pg_class.reloptions`.
  6. Online `ALTER TABLE parent SET/RESET (partition_interval, retention, partition_precreate)` (both pure and mixed with `toast_threshold`, both autocommit and explicit txn, with existing children, verifying zero `40001` aborts on concurrent `REPEATABLE READ` writers).
  7. Multi-threaded 16-writer midnight rollover + background lookahead + TTL drop stress test.
  8. Restart persistence (`Database::Close()` + `Database::Open()`) preserving `partition_policy` and `auto_created_partition`.
- [ ] **Step 2: Run full test matrix (Default + ASan+UBSan + TSan + `check_layer_deps.py`)**
  Verify zero warnings, zero leaks, zero data races, 100% tests pass.
- [ ] **Step 3: Commit tests**
  `test(partition): add integration, concurrency, and TTL lifecycle tests`
- [ ] **Step 4: Dispatch fresh `research` subagent for whole-branch Stage 1C code review, fix any findings, re-verify Default + ASan+UBSan + TSan + `check_layer_deps.py`, and commit hardening fixes (if any).**
