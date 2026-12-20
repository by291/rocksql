# Columnar Storage Stage 2B (`TIERED` Hot/Cold Storage Engine & Lightweight Patch Overlay) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (or superpowers:subagent-driven-development) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver RockSQL's `columnar_mode = 'tiered'` hot/cold partitioned storage engine with non-blocking two-phase online `HOT <-> COLD` sealing/thawing, lightweight `S_patch` overlay + 2-byte cold-tombstone sentinel (`{0x00, 0x00}`), unified `LookupColdRowByPk()` with lazy Blocked PK Bloom cache, `ColumnarScanSession::OpenTieredCold()` with O(1)-RAM streaming fallback, outgoing cold `FOREIGN KEY` enforcement, and Phase 3 background `columnar_tier_after` auto-tiering.

**Architecture:** `RowCodec::kColdPatchTombstoneBytes` (`src/storage/row_codec.hpp`) and `WriteIntent::COLD_DELETE` / `COLD_DELETE_NEW` (`src/txn/`) give `S_patch` zero-overhead MVCC/RYOW/EPQ/FCW parity without adding bytes to `WriteEntry`. `ColumnarManager::LookupColdRowByPk()` and `ColumnarScanSession::OpenTieredCold()` (`rocksql_execution`) provide fail-closed authoritative cold reads & point lookups, while `TieredStorageManager` (`src/server/tiered_storage_manager.{hpp,cpp}`) coordinates non-blocking Phase 1 prebuild + brief canonical-MDL Phase 2 switchover for manual `ALTER TABLE <child> SET (columnar_tier = 'cold'|'hot')` (intercepted before `TxnStatementScope` in `Session`), bare `VACUUM;`, and `PartitionLifecycleManager` Phase 3.

**Tech Stack:** C++20, RocksDB UDT 5-CF (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`, `cf_blob`), Protobuf v3, XXH3-64, GoogleTest, Ninja (`build`, `build-asan`, `build-tsan`).

**Spec:** `docs/superpowers/specs/2026-12-20-columnar-stage-2b-tiered-storage-design.md`

## Global Constraints

- `python3 scripts/check_layer_deps.py` MUST exit `0` with 0 errors, 0 cycles, and 0 new >2,500-LOC TU warnings after every commit (`src/execution/fk_enforcer_cold.cpp` splits out cold FK logic so `fk_enforcer.cpp` does not grow).
- `src/columnar/` stays strictly inside `rocksql_execution` (zero includes from `storage/`, `txn/`, `catalog/`, `plan/`, `parser/`, `binder/`, `optimizer/`). `src/ddl/` never includes `src/server/`.
- `sizeof(LogicalType)` remains 24 bytes; `WriteEntry` layout stays zero-expansion (`WriteIntent` fits in existing `uint8_t`).
- 0 compiler warnings on every touched translation unit across Default, ASan+UBSan, and TSan builds.
- Strict RockSQL C++20 style: logical blank lines, detailed comments, grouped Conventional Commits (no `phasexxx` messages).
- Every task must pass Default build + targeted tests + `check_layer_deps.py` before committing; final gate passes Default + ASan+UBSan + TSan + whole-branch adversarial code review (`git diff 3c75e318..HEAD`).

## Review Focus

1. **Same-txn & same-statement cold-tombstone algebra**: `DELETE -> INSERT`, `INSERT -> DELETE` (on both never-existed PK and previously-cold-deleted PK so old cold `.pax` row is NEVER resurrected and `net_row_delta == 0`), `UPDATE cold_t SET pk = pk + 1`, and `0x01`-only prefix gating so `0x02` index values never collide with `{0x00, 0x00}` — pinned by Task 1 & Task 7 tests.
2. **TOAST blob re-externalization across `storage_id` swaps**: tail-replayed rows in `(t0, switch_ts]` during Seal / Re-Compact / Thaw carrying external `0x04[S_old]` TOAST pointers MUST re-toast under `0x04[S_new]` before `DeferredDropQueue` reclaims `0x04[S_old]` — pinned by Task 6 & Task 7 TOAST + GC tests.
3. **`FullHistoryTsLow()` & GC pinning across Phase 1 -> Phase 2 gap**: `pin_txn` (`REPEATABLE_READ`, `READ_ONLY` at `t0`) MUST remain alive through Phase 2's `ForEachRawDataDeltaInRange(..., t0 + 1, switch_ts)` and abort strictly before `switch_txn` commits — pinned by Task 6 & Task 7 concurrent GC + seal/thaw tests.
4. **All `PhysicalIndexScanNode` & DDL scan bypasses on `COLD` partitions**: `PointExecutor`, `PointPlanner` point `UPDATE`/`DELETE`, `INLJ`, `PhysicalOrderedAgg`, `StatsAnalyzer`, `HasAnyLiveRow`, `ScanConcreteTableRows`, `StreamValidateTableRows`, and `FkEnforcer` reverse scans MUST NEVER silently scan `cf_data` (`S_patch` only) when `table.IsTieredCold()` — pinned by Task 3, Task 4 & Task 7 oracle-equivalence tests.
5. **Pre-`TxnStatementScope` `Session` interception & `thaw_staging:<S_hot>` `SIGKILL` hygiene**: manual `ALTER TABLE child SET (columnar_tier = ...)` must reject inside `BEGIN ... COMMIT` (`25001`), never self-deadlock on MDL, and `SIGKILL` mid-Phase-1 Thaw must sweep `0x01[S_hot]` + `0x04[S_hot]` via `cf_sys["thaw_staging:<S_hot>"]` on reopen — pinned by Task 6 & Task 7 `SIGKILL` tests.

---

### Task 1: Cold-Tombstone Storage/Txn Foundation & Tiered Catalog Lifecycle Hooks

**Files:**
- Modify: `src/storage/row_codec.hpp`
- Modify: `src/txn/txn_write_buffer.hpp`, `src/txn/txn_write_buffer.cpp`, `src/txn/txn_ddl_journal.hpp`, `src/txn/txn_commit_pipeline.cpp`
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.cpp`, `src/catalog/catalog_ddl_table.cpp`, `src/catalog/catalog_ddl_commit.cpp`, `src/catalog/catalog.cpp`
- Test: `tests/unit/txn_pax_write_buffer_test.cpp`, `tests/unit/pax_segment_ledger_test.cpp`

**Interfaces:**
- Produces:
  - `RowCodec::kColdPatchTombstoneBytes`, `RowCodec::ColdPatchTombstoneView()`, `RowCodec::IsColdPatchTombstone(std::string_view)`
  - `WriteIntent::COLD_DELETE`, `WriteIntent::COLD_DELETE_NEW`, `IsColdDeleteIntent(WriteIntent)`
  - `TxnDdlJournal::RecordSysDelete(std::string key)` & `sys_deletes()`
  - `TableCatalogEntry::IsTieredCold()`, `TableCatalogEntry::IsAuthoritativePax()`
  - `Catalog::kThawStagingKeyPrefix = "thaw_staging:"` and startup sweep in `Catalog::Load()`

- [ ] **Step 1: Add `RowCodec` cold-tombstone sentinel & `WriteIntent::COLD_DELETE*` + `TxnDdlJournal::RecordSysDelete`**
  - Add 2-byte `{0x00, 0x00}` sentinel helpers to `RowCodec`.
  - Add `COLD_DELETE`, `COLD_DELETE_NEW` to `WriteIntent`; update `TxnWriteBuffer::MergeStatementEntry()` and `GetPendingStatementWriteState()` for exact cold-tombstone algebra (`DELETE->INSERT => UPDATE`, `INSERT->COLD_DELETE => COLD_DELETE_NEW`, `COLD_DELETE_NEW->INSERT => INSERT`, pending state => `PendingWriteKind::DELETE`).
  - Update `TxnManager::StageAndValidateTxnWrites()` (`0x01`-gated `IsTableColdPatchTombstone`, rare collision-path `GetAtTimestamp` check on `WriteIntent::INSERT`, `pending_in_batch_updates` tombstone flag, exact `net_row_delta` for `COLD_DELETE` / `COLD_DELETE_NEW`).
- [ ] **Step 2: Add `TableCatalogEntry` tiered helpers, codec config-only `replica_id == 0` allowance, `DropTableInTxn`/`TruncateTableInTxn` ledger retirement, `sys_deletes` staging, and `thaw_staging:` startup cleanup**
  - Allow `!is_partitioned && replica_id == 0` in `catalog_codec.cpp` when `columnar_mode == TIERED`.
  - In `DropTableInTxn`: retire `pax_ledger_artifact_id` segments via `BuildRetireAllOpsForArtifact` and enqueue `RetiredSidecarArtifact{COLUMNAR_REPLICA, pax_ledger_artifact_id}` into `DeferredDropQueue`.
  - In `TruncateTableInTxn`: retire `pax_ledger_artifact_id` segments and reset `storage_tier = HOT` (re-allocating/activating empty hot replica when `hot_replica == true`).
  - In `CatalogStore::ValidateStageAndCommitDdl()`: emit `batch->DeleteSys(k)` for `ddl_journal.sys_deletes()`.
  - In `Catalog::Load()`: scan `cf_sys["thaw_staging:*"]`, `DeleteRangeUdt` (`0x01[sid]` and `0x04[sid]`) + delete staging key for any crashed Phase-1 thaw.
- [ ] **Step 3: Add unit tests covering cold-tombstone FCW, same-txn `DELETE->INSERT` & `INSERT->DELETE` (`net_row_delta == 0`), same-statement pending state, and `thaw_staging:` recovery**
- [ ] **Step 4: Build & verify (`rocksql_storage_txn_tests` + `check_layer_deps.py`), then commit (`feat(txn): add cold-patch tombstone intent, FCW handling, and tiered catalog lifecycle hooks`)**

---

### Task 2: Lazy Blocked PK Bloom Cache & Unified `ColumnarManager::LookupColdRowByPk()`

**Files:**
- Create: `src/columnar/pax_pk_bloom.hpp`, `src/columnar/pax_pk_bloom.cpp`
- Modify: `CMakeLists.txt`, `src/columnar/pax_segment_reader.hpp`, `src/columnar/pax_segment_reader.cpp`, `src/columnar/columnar_manager.hpp`, `src/columnar/columnar_manager.cpp`
- Create Test: `tests/unit/pax_pk_bloom_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`RowCodec::IsColdPatchTombstone`, `TableCatalogEntry::IsTieredCold`)
- Produces:
  - `PaxPkBloomFilter` (`Build`, `MayContain`, `MemoryBytes`, 10 bits/key, 64-byte cache-line blocks, `XXH3-64`)
  - `PaxSegmentReader::PkRange()`, `PaxSegmentReader::LookupRowByPk(...)` (PK ZoneMap -> lazy Blocked Bloom under `COLUMNAR_CACHE` -> Mini-Block binary/linear search -> single-row column decode with `RowVersionLayout` evolution)
  - `ColdPkLookupStatus`, `ColdPkLookupResult`, `ColumnarManager::LookupColdRowByPk(...)`
  - `ColumnarManager::BuildColdSegmentsFromRowStore(...)` and `BuildColdSegmentsFromColdMerged(...)` (streaming PK order when `order_by` unset; `PaxClusteringSorter` when `order_by` set; segment split at configurable `target_segment_rows`/`target_segment_bytes`; `fsync` + atomic rename + dir `fsync`)

- [ ] **Step 1: Implement `PaxPkBloomFilter` and register in `CMakeLists.txt` (`rocksql_execution`)**
- [ ] **Step 2: Add segment-level `kSystemPkColId` ZoneMap `[min_pk, max_pk]`, lazy Bloom cache (`std::call_once` + `ScopedMemoryReservation` on `COLUMNAR_CACHE`, graceful degradation on budget denial), and `LookupRowByPk()` to `PaxSegmentReader`**
- [ ] **Step 3: Implement `ColumnarManager::LookupColdRowByPk()` (RYOW + `S_patch` first -> `TOMBSTONED_IN_PATCH` short-circuit -> cold `.pax` ZoneMap + Bloom + Mini-Block probe) and cold segment builder helpers**
- [ ] **Step 4: Write `tests/unit/pax_pk_bloom_test.cpp` (0% FN on 100K keys, `<2%` FP, memory accounting, budget denial fallback, `LookupColdRowByPk` parity), verify PASS + `check_layer_deps.py`, and commit (`feat(columnar): add lazy blocked PK bloom cache and unified cold-row lookup`)**

---

### Task 3: `ColumnarScanSession::OpenTieredCold()`, Optimizer Cold Routing, `PointExecutor` & `PhysicalIndexScan` Point Lookup

**Files:**
- Modify: `src/execution/scan/table_scan_session.hpp`, `src/execution/scan/columnar_scan_session.hpp`, `src/execution/scan/columnar_scan_session.cpp`, `src/execution/operators/seq_scan.cpp`, `src/execution/pipeline_telemetry.hpp`, `src/plan/explain.cpp`
- Modify: `src/optimizer/physical/physical_scan_candidates.cpp`, `src/optimizer/physical/physical_join_lowering.cpp`, `src/optimizer/physical/physical_ordered_agg.cpp`
- Modify: `src/execution/point_executor.cpp`, `src/execution/operators/index_scan.cpp`
- Test: `tests/unit/columnar_manager_test.cpp`

**Interfaces:**
- Consumes: Task 1, Task 2 (`LookupColdRowByPk`)
- Produces:
  - `ColumnarScanSession::OpenTieredCold()` (fast path when `S_patch`+RYOW empty, `OperatorMemoryPool`-bounded in-memory merge, O(1)-RAM streaming fallback with `RecommendedWorkers() == 1` when budget exceeded, `patch_rows_merged` & `cold_tombstones_applied` telemetry)
  - `TableScanTelemetry::{patch_rows_merged, cold_tombstones_applied}` rendered in `EXPLAIN ANALYZE`
  - Cold-safe optimizer lowering & `PointExecutor` / `PhysicalIndexScan` single-PK cold point lookup

- [ ] **Step 1: Add `patch_rows_merged` & `cold_tombstones_applied` telemetry to `TableScanTelemetry`, `OperatorTelemetry`, `seq_scan.cpp`, and `explain.cpp`**
- [ ] **Step 2: Implement `ColumnarScanSession::OpenTieredCold()` (SSI range lock -> `PinLedgerSegments` -> `NewScanIterator` fast/in-memory/O(1)-RAM streaming fallback -> `MorselKind::PATCH_OVERLAY` with `RowVersionLayout` + `TxnToastResolver`)**
- [ ] **Step 3: Update optimizer (`physical_scan_candidates.cpp`, `physical_join_lowering.cpp`, `physical_ordered_agg.cpp`) and point executors (`point_executor.cpp`, `index_scan.cpp` point-lookup mode) for `table->IsTieredCold()`**
- [ ] **Step 4: Add unit tests in `tests/unit/columnar_manager_test.cpp` covering fast path, in-memory patch merge, cold tombstones, RYOW, and forced streaming fallback; verify PASS + `check_layer_deps.py`; commit (`feat(execution): add tiered cold scan merge, streaming patch fallback, and cold optimizer routing`)**

---

### Task 4: Cold DML, EPQ, Outgoing `FkEnforcer` (`fk_enforcer_cold.cpp`), `ANALYZE` & Cold Validation Scans

**Files:**
- Create: `src/execution/fk_enforcer_cold.cpp`
- Modify: `CMakeLists.txt`, `src/execution/fk_enforcer.hpp`, `src/execution/fk_enforcer.cpp`
- Modify: `src/execution/operators/lock_rows.cpp`, `src/execution/operators/insert.cpp`, `src/execution/operators/delete.cpp`, `src/execution/operators/update.cpp`, `src/execution/operators/update_plan_buffer.cpp`, `src/execution/operators/partition_update.cpp`
- Modify: `src/execution/stats/stats_analyzer.cpp`, `src/ddl/alter_table_rewrite.cpp`, `src/ddl/ddl_partition_executor.cpp`

**Interfaces:**
- Consumes: Task 1 (`WriteIntent::COLD_DELETE`, `RowCodec::IsColdPatchTombstone`), Task 2 (`LookupColdRowByPk`), Task 3 (`OpenTieredCold`)
- Produces: Full cold-partition `INSERT`/`ON CONFLICT`/`UPDATE`/`DELETE`/`FOR UPDATE`/outgoing `FOREIGN KEY` cascades/`ANALYZE`/`ADD CHECK`/`SET NOT NULL` parity

- [ ] **Step 1: Update `CheckPostLockRow()` in `lock_rows.cpp` to treat `RowCodec::IsColdPatchTombstone(latest.value)` as deleted (`SKIP_ROW`) and handle `PhysicalLockRows` cold rows**
- [ ] **Step 2: Update `PhysicalInsert` (cold PK uniqueness + `ON CONFLICT` via `LookupColdRowByPk`), `PhysicalDelete` (`WriteIntent::COLD_DELETE` + skip `cf_blob` cleanup on cold tombstone), `PhysicalUpdate` / `UpdatePlanBuffer` / `PhysicalPartitionUpdate` (same-PK patch put, PK-change cold tombstone + cold uniqueness check, cross-partition `COLD<->HOT`/`COLD->COLD`)**
- [ ] **Step 3: Create `src/execution/fk_enforcer_cold.cpp` (registered in `CMakeLists.txt`) implementing cold child reverse scan via `ColumnarScanSession`, cold post-lock verification via `LookupColdRowByPk`, and `RESTRICT` / `ON DELETE CASCADE` (`COLD_DELETE`) / `ON UPDATE CASCADE | SET NULL | SET DEFAULT`; wire from `fk_enforcer.cpp`**
- [ ] **Step 4: Route `StatsAnalyzer` (`ANALYZE`) and `HasAnyLiveRow`/`ScanConcreteTableRows`/`StreamValidateTableRows` (`alter_table_rewrite.cpp`, `ddl_partition_executor.cpp`) through `ColumnarScanSession` when `table.IsTieredCold()`**
- [ ] **Step 5: Build & verify (`rocksql_execution_tests` + `rocksql_engine_unit_tests` + `check_layer_deps.py`), then commit (`feat(execution): enable cold-partition DML, EPQ, outgoing FK cascades, ANALYZE, and DDL validation scans`)**

---

### Task 5: `TIERED` DDL Binding, Mode-Family Guards, `ATTACH`/`DETACH`, GUCs & Telemetry Views

**Files:**
- Modify: `src/binder/bind_ddl_alter.cpp`, `src/binder/bind_ddl_partition.cpp`
- Modify: `src/ddl/alter_table_executor.cpp`, `src/ddl/alter_table_columns.cpp`, `src/ddl/ddl_partition_executor.cpp`
- Modify: `src/common/base/config.hpp`, `src/server/session_config.hpp`, `src/server/guc_registry.cpp`
- Modify: `src/common/obs/engine_telemetry.hpp`, `src/catalog/pg_catalog/pg_live_catalog_tables.cpp`, `src/catalog/pg_catalog/rocksql_telemetry_views.cpp`, `src/server/database.cpp`
- Test: `tests/unit/partition_binder_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`IsTieredCold`, `replica_id == 0` codec support)
- Produces:
  - Full `TIERED` DDL binding (`columnar_mode = 'tiered'`, `columnar_tier_after`, `columnar_hot_replica`, `columnar_tier`, `retention >= tier_after`, index/non-PK `UNIQUE` bans, row-rewrite bans on `COLD`, `ATTACH`/`DETACH` rules)
  - GUCs `rocksql.tiered_patch_compact_rows` (default `8192`) & `rocksql.tiered_patch_compact_bytes` (default `8 MiB`)
  - `pg_catalog.rocksql_columnar_tables` (13 columns) + `pg_class.reloptions` tiered rendering

- [ ] **Step 1: Lift Stage 2B `0A000` gates in `bind_ddl_alter.cpp` & `bind_ddl_partition.cpp` and enforce the full §3.2 validation matrix (including `CREATE INDEX` / non-PK `UNIQUE` rejection on `TIERED` tables)**
- [ ] **Step 2: Update `alter_table_executor.cpp`, `alter_table_columns.cpp`, and `ddl_partition_executor.cpp` for `TIERED` child inheritance (allocating `pax_ledger_artifact_id` at child creation/attach), mode transitions (`NONE`/`REPLICA` <-> `TIERED`), `columnar_hot_replica` toggling, `ATTACH`/`DETACH` (`25001` when attaching non-replica to `hot_replica = on` parent in txn, `0A000` detaching `COLD` child), and row-rewrite `0A000` guards when any child is `COLD`**
- [ ] **Step 3: Add GUCs, `pg_class.reloptions` rendering, and `pg_catalog.rocksql_columnar_tables` telemetry view**
- [ ] **Step 4: Extend `tests/unit/partition_binder_test.cpp` with comprehensive `TIERED` error matrix tests; verify PASS + `check_layer_deps.py`; commit (`feat(ddl): enable tiered storage DDL, mode-family guards, GUCs, and columnar tables telemetry`)**

---

### Task 6: `TieredStorageManager`, Pre-Scope `Session` Interception, `VACUUM;` & `PartitionLifecycleManager` Phase 3

**Files:**
- Create: `src/server/tiered_storage_manager.hpp`, `src/server/tiered_storage_manager.cpp`
- Modify: `CMakeLists.txt`, `src/server/database.hpp`, `src/server/database.cpp`, `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_utility.cpp`, `src/server/partition_lifecycle_manager.cpp`, `src/catalog/stats_manager.hpp`, `src/catalog/stats_manager.cpp`

**Interfaces:**
- Consumes: Task 1–Task 5
- Produces:
  - `TieredStorageManager::{SealPartitionToCold, CompactColdPartitionPatches, ThawPartitionToHot, CompactAllEligibleColdPartitions}`
  - Pre-`TxnStatementScope` interception in `Session::ExecuteInIdleState()` for `ALTER TABLE <child> SET (columnar_tier = 'cold' | 'hot')`
  - `PartitionLifecycleManager` Phase 3 auto-tiering (`columnar_tier_after`) + automatic `S_patch` re-compaction trigger + bare `VACUUM;` cold compaction

- [ ] **Step 1: Implement `TieredStorageManager` (Phase 1 `pin_txn` kept alive across Phase 2 tail replay, `ForEachRawDataDeltaInRange`, TOAST blob re-externalization under `S_patch`/`S_hot`, `thaw_staging:<S_hot>` crash marker + `RecordSysDelete`, canonical sorted MDL, `L2_OLAP` & cancellation checks, `hot_replica` detach on seal / async backfill on thaw)**
- [ ] **Step 2: Register `TieredStorageManager` on `Database`, add pre-`TxnStatementScope` interception in `Session::ExecuteInIdleState()` (`25001` in txn, `0A000` on combined actions/options, O(1) no-op if already in target tier), and wire into `Database::RunVacuumBody()`**
- [ ] **Step 3: Track cold `S_patch` committed write/byte counters in `StatsManager` (reset on `storage_id` swap) and wire `PartitionLifecycleManager` Phase 3 auto-tiering (`columnar_tier_after`) + automatic `S_patch` re-compaction**
- [ ] **Step 4: Build all binaries (`rocksql_server` + unit & integration binaries) + `check_layer_deps.py`, verify 0 warnings & existing suites PASS, commit (`feat(server): add TieredStorageManager online seal, patch compaction, thaw, and auto-tiering`)**

---

### Task 7: Comprehensive Stage 2B Integration, Concurrency, FK, Oracle-Equivalence & `SIGKILL` Crash-Recovery Tests

**Files:**
- Create: `tests/integration/columnar_stage2b_test.cpp`
- Modify: `CMakeLists.txt`

- [ ] **Step 1: Implement `ColumnarStage2BTest` covering:**
  1. `TieredDdlModeTransitionsAttachDetachTruncateDropAndTelemetry`
  2. `ColdPartitionDmlPointSelectToastAnalyzeCheckAndOracleEquivalence` (including `pk = pk + 1`, `DELETE -> INSERT`, `INSERT -> DELETE`, cross-partition moves, `ON CONFLICT`, `FOR UPDATE`, `VACUUM;` patch re-compaction, `THAW`)
  3. `OutgoingForeignKeyCascadesSnapshotIsolationEpqAndStreamingPatchFallback`
  4. `AutoTieringPhase3DeterministicClockAndPatchCompactionThreshold`
  5. `SigkillCrashRecoverySealPatchAndThawStagingCleanup` (real `fork() + execve()` `SIGKILL` across Phase 1 Seal, Post-Phase-2 Seal + `S_patch`, Phase 1 Thaw `thaw_staging:` cleanup, and Post-Phase-2 Thaw)
- [ ] **Step 2: Build & run `./build/rocksql_integration_tests --gtest_filter="ColumnarStage2BTest.*:Columnar*.*:Partition*.*"`, verify 100% PASS + `check_layer_deps.py`, commit (`test(columnar): add Stage 2B tiered storage, cold DML, FK cascade, and SIGKILL crash tests`)**

---

### Task 8: Full Default + ASan+UBSan + TSan Verification & Adversarial Whole-Branch Code Review

- [ ] **Step 1: Run full regression suites on Default, ASan+UBSan (`ASAN_OPTIONS=detect_container_overflow=0`), and TSan across storage/txn, execution, frontend/opt, engine unit, and columnar/partition integration suites**
- [ ] **Step 2: Dispatch fresh `research` subagent (`Whole-Branch Stage 2B Code Reviewer`) on `git diff 3c75e318..HEAD` against `docs/superpowers/specs/2026-12-20-columnar-stage-2b-tiered-storage-design.md`**
- [ ] **Step 3: Fix every Critical & Important review finding, add regression tests, re-verify `check_layer_deps.py` + Default + ASan+UBSan + TSan, and commit hardening fixes cleanly**
