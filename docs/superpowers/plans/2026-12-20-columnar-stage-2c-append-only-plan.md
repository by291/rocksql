# Columnar Storage Stage 2C (`APPEND_ONLY` / `USING pax`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement pure-columnar `APPEND_ONLY` (`CREATE TABLE ... USING pax` / `columnar_mode = 'append_only'`) storage for standalone and partitioned tables with adaptive dual-path ingestion (Direct-to-PAX + `S_stage`), 3-layer MVCC/RYOW/SSI reads, online background `S_stage` flushing and `L2_OLAP` segment compaction, targeted `VACUUM [schema.]table;`, telemetry, and crash-safe `SIGKILL` recovery.

**Architecture:** `PhysicalInsert` delegates `APPEND_ONLY` rows to a dedicated `AppendOnlyWriteBuffer` that buffers small inserts for `S_stage` (`Catalog::CurrentActiveStorageId`) and automatically promotes bulk statements (`>= rocksql.pax_direct_write_min_rows`, default `4,096`) to streaming Direct-to-PAX encoding registered via non-barrier `TxnPaxWriteBuffer`. `ColumnarScanSession::OpenAppendOnly` merges committed + RYOW `.pax` segments with snapshot `S_stage` and cross-swap same-txn RYOW writes, while a dedicated `AppendOnlyStorageManager` (driven by `ResourceScheduler` and `VACUUM`) performs two-phase online `S_stage` flushes (`storage_gen_epoch`-only swaps) and `L2_OLAP` multi-segment compactions.

**Tech Stack:** C++20, RocksDB UDT MVCC, PAX v2 columnar format, Protobuf (`catalog.proto`, `columnar.proto`), `libpg_query`, GoogleTest, ASan+UBSan, TSan.

**Spec:** [docs/superpowers/specs/2026-12-20-columnar-stage-2c-append-only-design.md](../specs/2026-12-20-columnar-stage-2c-append-only-design.md)

## Global Constraints
- `python3 scripts/check_layer_deps.py` MUST exit `0` after every task (0 module cycles, 0 compile-firewall violations, 0 new >2,500-LOC TU warnings — specifically `src/execution/operators/insert.cpp` is currently 2,466 LOC and MUST stay `<= 2,500` LOC).
- Zero compiler warnings (`-Wall -Wextra -Wpedantic`) on all touched translation units.
- Follow RockSQL C++20 style: logical blank lines, detailed doc comments, canonical `src/`-relative includes, zero `Phase[0-9]` test names (Rule 2w).
- Group Conventional Commits cleanly per task (never hoard diffs, never use meaningless `phasexxx` commit messages).
- Verify on Default (`build`), ASan+UBSan (`build-asan`, `ASAN_OPTIONS=detect_container_overflow=0`), and TSan (`build-tsan`) before claiming completion.

## Review Focus
1. **Stale `REPEATABLE READ` writer landing in rotated `S_stage`**: A `REPEATABLE READ` txn starting before `FlushStagingToPax` rotates `S_old -> S_new` (bumping only `storage_gen_epoch`) MUST write into `S_new` (`CurrentActiveStorageId`), commit without `40001`, and observe both pre-flush committed rows from `S_old` and its own RYOW rows from `S_new` without seeing other txns' future rows in `S_new` (pinned in Tasks 3, 4, 7).
2. **Same-transaction `INSERT (Direct-to-PAX)` + `TRUNCATE` + `INSERT (Direct-to-PAX)`**: `TRUNCATE` MUST retire committed `.pax` segments, strip pre-truncate RYOW `.pax` segments (`op.storage_id == old_storage_id`), and preserve post-truncate RYOW `.pax` segments (`op.storage_id == new_storage_id`) both during same-txn `SELECT` and at `COMMIT` (pinned in Tasks 1, 2, 7).
3. **Post-restart stranded `S_stage` rows**: Rows committed to `S_stage` right before a clean restart or `SIGKILL` MUST be detected on startup and automatically flushed within `pax_staging_flush_interval_ms` even with zero subsequent writes (pinned in Tasks 6, 7).
4. **High-fanout partitioned `COPY` / `INSERT` memory bound & `S_stage` vs Direct-to-PAX threshold**: Buffering across many target `APPEND_ONLY` child partitions MUST stay bounded under `OperatorMemoryPool` and flush gracefully without OOM (pinned in Tasks 3, 7).
5. **Empty `APPEND_ONLY` table `SERIALIZABLE` phantom detection**: A `SERIALIZABLE` transaction scanning an empty `APPEND_ONLY` table MUST still record a table-level `SIRead` lock so a concurrent Direct-to-PAX `INSERT` raises `40001` (pinned in Tasks 4, 7).

---

### Task 1: Txn, Catalog & Stats Foundation for `APPEND_ONLY`

**Files:**
- Modify: `src/common/base/table_stats_delta.hpp`
- Modify: `src/txn/txn_write_buffer.hpp`, `src/txn/txn_write_buffer.cpp`
- Modify: `src/txn/txn.hpp`, `src/txn/txn.cpp`
- Modify: `src/txn/txn_commit_pipeline.cpp`, `src/txn/txn_commit_barrier.cpp`
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Modify: `src/catalog/catalog_ddl_table.cpp`
- Modify: `src/catalog/sequence_manager.hpp`, `src/catalog/sequence_manager.cpp`
- Modify: `src/catalog/stats_manager.hpp`, `src/catalog/stats_manager.cpp`
- Modify: `src/catalog/pg_catalog/pg_live_catalog_tables.cpp`
- Test: `tests/unit/txn_write_buffer_test.cpp`, `tests/unit/txn_pax_write_buffer_test.cpp`

**Interfaces:**
- Produces:
  - `TableCommitStatsDelta::pax_direct_rows` (`uint64_t = 0`)
  - `Status TxnWriteBuffer::ForEachCommittedInPrefix(std::string_view prefix, const std::function<Status(std::string_view key, const WriteEntry& entry)>& cb) const`
  - `Status Transaction::ForEachCommittedLocalWriteInPrefix(std::string_view prefix, const std::function<Status(std::string_view key, std::string_view value)>& cb) const`
  - `std::vector<uint32_t> Transaction::GetWrittenStorageIdsForTable(uint32_t table_id) const`
  - `bool TableCatalogEntry::IsAppendOnly() const noexcept`
  - `TableOverlayMutationFlags::storage_gen_only` (`bool = false`)
  - `uint32_t Catalog::CurrentActiveStorageId(uint32_t table_id) const noexcept`
  - `Result<int64_t> Catalog::AllocateRowIdRange(uint32_t table_id, uint64_t count, Transaction* txn)`
  - `uint64_t StatsManager::GetFirstStageWriteSteadyNs(uint32_t table_id) const noexcept` & `void StatsManager::SeedStageWriteIfUnset(uint32_t table_id, uint64_t writes, uint64_t now_steady_ns)` (forwarded on `Catalog`)

- [ ] **Step 1: Add unit tests for `ForEachCommittedInPrefix` (in-memory & spilled) and `TRUNCATE` `op.storage_id` filtering**
  - In `tests/unit/txn_write_buffer_test.cpp`: add `ForEachCommittedInPrefixInMemorySavepointAndSpilled` verifying committed writes are yielded, `stmt_write_set_` writes are excluded (Halloween immunity), savepoint rollbacks hide rolled-back keys, and spilled runs yield exact committed entries.
  - In `tests/unit/txn_pax_write_buffer_test.cpp`: verify `ExecuteBarrierDdlCommit` drops `REGISTER_SEGMENT` with `op.storage_id == old_storage_id` on `TRUNCATE` while keeping `op.storage_id == new_storage_id`.

- [ ] **Step 2: Implement Txn & `TableCommitStatsDelta` extensions**
  - Add `uint64_t pax_direct_rows = 0` to `TableCommitStatsDelta` (`Empty()` & `MergeFrom()`).
  - Add `TxnWriteBuffer::ForEachCommittedInPrefix(...)` (iterating in-memory `committed_` + any spilled `committed_runs_` with key dedup, strictly excluding `stmt_write_set_`).
  - Add `Transaction::ForEachCommittedLocalWriteInPrefix(...)` and `Transaction::GetWrittenStorageIdsForTable(uint32_t table_id)` (collecting distinct `storage_id`s mapped to `table_id` in `storage_to_table_id_`).
  - In `txn_commit_pipeline.cpp` (`ExecuteDmlGroupBatch`) and `txn_commit_barrier.cpp` (`ExecuteLargeTxnChunkedCommit` & `ExecuteBarrierDdlCommit`):
    - Accumulate `pax_direct_rows += op.row_count` strictly from `txn->pax_write_buffer_.CommittedOps()` (NEVER from `journal.pax_segment_ops()`!).
    - In `ExecuteBarrierDdlCommit` (`txn_commit_barrier.cpp:1116-1143`), filter unwound `REGISTER_SEGMENT` ops by `dropped_table_prefix_ids.contains(op.storage_id)` (for `TRUNCATE`) plus `dropped_committed_table_ids.contains(op.table_id) || deleted_meta_table_ids.contains(op.table_id)` (for `DROP TABLE`).

- [ ] **Step 3: Implement Catalog, `SequenceManager`, `StatsManager`, and `pg_class.reloptions` extensions**
  - Add `TableCatalogEntry::IsAppendOnly()` and `TableOverlayMutationFlags::storage_gen_only = false` in `catalog_types.hpp`.
  - Update `CatalogStore::StageTableMutationInTxn` (`catalog_ddl_table.cpp:1263-1267`): when `flags.storage_gen_only`, record `schema_mutated = false, replica_mutated = false, topology_mutated = false, storage_gen_mutated = true`.
  - Update `CatalogStore::CreateTableInTxn` (`catalog_ddl_table.cpp:301-351`): allocate `pax_ledger_artifact_id = AllocateColumnarReplicaId()` (and keep `replica_id = 0`) for non-partitioned `APPEND_ONLY` tables (both standalone and partition children).
  - Update `CatalogStore::TruncateTableInTxn` (`catalog_ddl_table.cpp:883-892`): retire all ledger segments for `TIERED || APPEND_ONLY` and reset staging counters.
  - Add `Catalog::CurrentActiveStorageId(uint32_t table_id)` and `Catalog::AllocateRowIdRange(uint32_t table_id, uint64_t count, Transaction* txn)` backed by `SequenceManager::AllocateRowIdRange(...)`.
  - In `StatsManager`: add `std::atomic<uint64_t> first_stage_write_steady_ns{0}` on `AtomicTableMutationSlot`, separate `delta.pax_direct_rows` (increments `total_modifications` + `live_row_delta` ONLY) from `delta.total_modifications` (`cf_data` writes that also increment `writes_since_storage_swap` and stamp `first_stage_write_steady_ns` on `0 -> >0`), clear/refresh `first_stage_write_steady_ns` in `ResetColdPatchCounters` & `SubtractColdPatchCounters`, and add `GetFirstStageWriteSteadyNs` + `SeedStageWriteIfUnset` (+ `Catalog` forwarding wrappers).
  - In `src/catalog/pg_catalog/pg_live_catalog_tables.cpp:312-324`: emit `columnar_mode=append_only` in `pg_class.reloptions` when `EffectiveColumnarMode() == APPEND_ONLY`.

- [ ] **Step 4: Build & verify**
  - Build `rocksql_storage_txn_tests` and run:
    - `./build/rocksql_storage_txn_tests --gtest_filter="CommonTest.*:TxnWriteBufferTest.*:TxnPaxWriteBufferTest.*:PaxSegmentLedgerTest.*"`
    - `python3 scripts/check_layer_deps.py`
  - Expected: 100% PASS, 0 warnings, `check_layer_deps.py` exit `0`.

- [ ] **Step 5: Commit**
  - `git commit -m "feat(catalog): add append-only catalog hooks, batched rowids, staging stats, and truncate ledger fixes"`

---

### Task 2: Columnar Direct-to-PAX Streaming Handle, Multi-Segment Compaction & RYOW Truncate Filter

**Files:**
- Modify: `src/columnar/columnar_manager.hpp`, `src/columnar/columnar_manager.cpp`
- Modify: `src/columnar/columnar_manager_cold.cpp`
- Test: `tests/unit/columnar_manager_test.cpp`

**Interfaces:**
- Consumes: `Catalog::AllocatePaxSegmentId()`, `PaxClusteringSorter`, `ColdSegmentStreamBuilder`
- Produces:
  - `class AppendOnlySegmentStream` (PIMPL / opaque handle declared in `columnar_manager.hpp` so `src/execution/` NEVER includes `pax_segment_writer.hpp`, preserving Rule 3c!):
    - `Result<std::unique_ptr<AppendOnlySegmentStream>> ColumnarManager::OpenAppendOnlySegmentStream(std::shared_ptr<const TableCatalogEntry> table, uint64_t artifact_id, RootMemoryPool* memory_pool, const ColdSegmentBuildOptions& opts = {})`
    - `Status AppendOnlySegmentStream::AppendRow(std::string_view rowid_pk_bytes, std::span<const Value> full_row)`
    - `Result<std::vector<BuiltColdSegment>> AppendOnlySegmentStream::FinishAll()`
    - `void AppendOnlySegmentStream::AbortAndUnlinkAll() noexcept`
  - `Result<std::vector<BuiltColdSegment>> ColumnarManager::BuildCompactedSegmentsFromSegmentIds(std::shared_ptr<const TableCatalogEntry> table, uint64_t artifact_id, std::span<const uint64_t> source_segment_ids, uint64_t snapshot_ts, const ColdSegmentBuildOptions& opts = {})`

- [ ] **Step 1: Implement RYOW truncate filtering in `ColumnarManager::PinLedgerSegments`**
  - In `src/columnar/columnar_manager.cpp:1303-1317`: collect `dropped_prefixes` from `txn->ddl_journal().dropped_data_prefixes()` and dropped table IDs from `txn->ddl_journal()`; skip any `pax_write_buffer()` op whose `op.storage_id` is in `dropped_prefixes` or whose `op.table_id` is dropped.

- [ ] **Step 2: Expose `AppendOnlySegmentStream` and `BuildCompactedSegmentsFromSegmentIds`**
  - In `src/columnar/columnar_manager_cold.cpp`:
    - Implement `AppendOnlySegmentStream` wrapping `ColdSegmentStreamBuilder` + optional `PaxClusteringSorter` (when `table->columnar_replica` has `order_by_col_ids`), flushing sorted/unsorted segments (`uses_ledger_commit_ts = true`, `fsync_on_finish = true`) at `target_segment_rows` (`4 * row_group_target_rows`, default `262,144`) or `target_segment_bytes` (`64 MiB`), and `FsyncDirectoryBestEffort` on `FinishAll()`.
    - Implement `BuildCompactedSegmentsFromSegmentIds`: pins strictly the requested `source_segment_ids` (verifying every requested ID is active at `snapshot_ts`), streams all rows through `PaxClusteringSorter` (if `order_by_col_ids` is set) into `ColdSegmentStreamBuilder` (`uses_ledger_commit_ts = true`), and fsyncs the artifact directory.

- [ ] **Step 3: Add unit tests in `tests/unit/columnar_manager_test.cpp`**
  - Test `AppendOnlySegmentStream` (unsorted & `columnar_order_by` sorted, multi-segment split, `AbortAndUnlinkAll()` cleanup), `BuildCompactedSegmentsFromSegmentIds` (3 small segments compacted into 1 sorted segment), and `PinLedgerSegments` filtering truncated RYOW segments.

- [ ] **Step 4: Build & verify**
  - Build `rocksql_engine_unit_tests` and run:
    - `./build/rocksql_engine_unit_tests --gtest_filter="ColumnarManagerTest.*"`
    - `python3 scripts/check_layer_deps.py`
  - Expected: 100% PASS, 0 warnings, `check_layer_deps.py` exit `0`.

- [ ] **Step 5: Commit**
  - `git commit -m "feat(columnar): add streaming append-only PAX writer, selective compaction, and truncate RYOW filter"`

---

### Task 3: Adaptive Dual-Path Write Buffer (`AppendOnlyWriteBuffer` + `PhysicalInsert` / `PhysicalPartitionInsert`)

**Files:**
- Create: `src/execution/operators/append_only_write_buffer.hpp`, `src/execution/operators/append_only_write_buffer.cpp`
- Modify: `CMakeLists.txt` (register `src/execution/operators/append_only_write_buffer.cpp`)
- Modify: `src/execution/exec_context.hpp` (add `uint64_t pax_direct_write_min_rows = kDefaultPaxDirectWriteMinRows;` to `ExecConfig`)
- Modify: `src/execution/operators/dml_operators.hpp` (forward-declare `AppendOnlyWriteBuffer`, add `std::unique_ptr<AppendOnlyWriteBuffer> append_only_buf_;` member on `PhysicalInsert` and `FlushAppendOnlyBufferIfPressured()` helper)
- Modify: `src/execution/operators/insert.cpp` (strictly `<= 25` lines added so `insert.cpp` stays `< 2,500` LOC!)
- Modify: `src/execution/operators/partition_dml.cpp` (pass memory-pressure flush callback across child `PhysicalInsert`s when many `APPEND_ONLY` children buffer concurrently)

**Interfaces:**
- Consumes: `ColumnarManager::OpenAppendOnlySegmentStream`, `Catalog::CurrentActiveStorageId`, `Catalog::AllocateRowIdRange`, `Transaction::StagePaxSegmentOp`, `Transaction::BufferPut`, `ToastCodec::EncodeRowWithToast`
- Produces:
  - `class AppendOnlyWriteBuffer` with `AppendValidatedRow(std::span<const Value> user_row)`, `FlushToStageIfBuffering()`, `Finalize()`, `Abort() noexcept`, `uint64_t buffered_bytes() const noexcept`, `bool promoted_to_direct_pax() const noexcept`

- [ ] **Step 1: Implement `AppendOnlyWriteBuffer` (`append_only_write_buffer.{hpp,cpp}`)**
  - Tracks buffered rows under `OperatorMemoryPool` (`MakeOperatorPool(exec_ctx, ...)`).
  - Stays in `BUFFERING` while `total_rows < direct_write_min_rows` (from `exec_ctx->config.pax_direct_write_min_rows`, default `4,096`); once `>= direct_write_min_rows`, allocates `_rowid` range via `catalog->AllocateRowIdRange`, opens `col_mgr->OpenAppendOnlySegmentStream(...)`, drains buffered rows, and streams all subsequent rows directly into `.pax` segments staged via `txn->StagePaxSegmentOp(...)` (with `op.storage_id = ResolveAppendOnlyStageStorageId(...)`, `uses_ledger_commit_ts = true`).
  - On `Finalize()` while still `BUFFERING` (or on `FlushToStageIfBuffering()` under memory pressure): resolves `write_sid = ResolveAppendOnlyStageStorageId(catalog, *table, txn)` (`CurrentActiveStorageId` when committed, else `table->effective_storage_id()`), calls `txn->RecordStorageTableMapping(write_sid, table->table_id)`, allocates `_rowid` range, encodes with `ToastCodec::EncodeRowWithToast` under `write_sid`, and buffers `WriteIntent::INSERT` puts into `txn` with zero row locks.
  - Supports deterministic fault injection `ROCKSQL_TEST_APPEND_ONLY_CRASH_POINT="direct_pax_before_commit"` right after `FinishAll()` + `StagePaxSegmentOp()` so `SIGKILL` tests can kill before WAL commit!

- [ ] **Step 2: Wire `AppendOnlyWriteBuffer` into `PhysicalInsert` (`insert.cpp`, `<= 25` LOC delta) and `PhysicalPartitionInsert` (`partition_dml.cpp`)**
  - In `PhysicalInsert::Consume()`:
    - Run `CheckTableWriteCompatible` (`schema_epoch`).
    - When `table_->IsAppendOnly()`: skip the heap-only `effective_storage_id_for_read_ts != effective_storage_id` abort check at `insert.cpp:1794`; after evaluating `GENERATED STORED`, `NOT NULL`, `CHECK`, `partition_bound`, and appending to `returning_state_`, delegate each validated user row to `append_only_buf_->AppendValidatedRow(user_row)` (zero PK checks, zero row locks, zero index puts).
  - In `PhysicalInsert::Finalize()`: call `append_only_buf_->Finalize()` before `returning_state_->MarkFinalized(...)`; on error, `append_only_buf_->Abort()`.
  - In `PhysicalPartitionInsert`: bound aggregate buffered bytes across active `APPEND_ONLY` child buffers (flushing the largest child buffer if total exceeds `work_mem` / `8 MiB`).

- [ ] **Step 3: Build & verify**
  - Build `rocksql_execution_tests` and `rocksql_engine_unit_tests`; run `python3 scripts/check_layer_deps.py` and confirm `insert.cpp` has **no** >2,500-LOC warning!

- [ ] **Step 4: Commit**
  - `git commit -m "feat(execution): add adaptive dual-path AppendOnlyWriteBuffer for direct PAX and staging inserts"`

---

### Task 4: Unified 3-Layer Authoritative Read Path (`OpenAppendOnly`), `ANALYZE` & `EXPLAIN ANALYZE`

**Files:**
- Modify: `src/execution/scan/columnar_scan_session.hpp`, `src/execution/scan/columnar_scan_session.cpp`
- Modify: `src/execution/stats/stats_analyzer.cpp:1767`
- Modify: `src/plan/explain.cpp`
- Test: `tests/unit/columnar_manager_test.cpp`

**Interfaces:**
- Consumes: `ColumnarManager::PinLedgerSegments`, `TableCatalogEntry::effective_storage_id_for_read_ts`, `Transaction::GetWrittenStorageIdsForTable`, `Transaction::ForEachCommittedLocalWriteInPrefix`
- Produces:
  - `ColumnarScanSession::OpenAppendOnly(const TableScanRequest& req)`
  - `ColumnarScanTelemetry::stage_rows_scanned` surfaced as `stage_rows=<N>` in `EXPLAIN ANALYZE`

- [ ] **Step 1: Write unit test `ColumnarManagerTest.AppendOnlyThreeLayerScanRyowCrossSwapAndHalloween`**
  - Exercises: (a) committed `.pax` + RYOW `.pax` segments, (b) `S_stage_snap` committed rows + RYOW rows, (c) simulated background `storage_id` swap (`S_old -> S_new`) with same-txn RYOW written to `S_new` while another txn commits future rows into `S_new` (verifying `T1` sees `S_old` committed + `T1`'s own `S_new` RYOW and ZERO future rows from `T2`!), (d) `stmt_write_set_` exclusion (Halloween immunity), and (e) `O(1)` fast path when `S_stage` is empty (`stage_rows_scanned == 0`).

- [ ] **Step 2: Implement `ColumnarScanSession::OpenAppendOnly()`**
  - In `ColumnarScanSession::Open()`: dispatch `if (table_->IsAppendOnly()) return OpenAppendOnly(req);`.
  - Layer 1: `PinLedgerSegments` -> emit parallel `MorselKind::ROW_GROUP` morsels (failing closed on missing/corrupt committed `.pax`).
  - SSI: when `txn_->isolation_level() == IsolationLevel::SERIALIZABLE`, always record table-level `SIRead` predicate lock on `table_->table_id` (even if 0 segments and 0 `S_stage` rows!).
  - Layer 2 + Layer 3: check if `snap_sid = table_->effective_storage_id_for_read_ts(read_ts_)` has any visible rows in RocksDB/`TxnWriteBuffer` OR if `txn_->GetWrittenStorageIdsForTable(table_->table_id)` has any `extra_sid != snap_sid` with committed local writes. If empty -> zero stage morsels (pure parallel PAX!). Otherwise emit one `MorselKind::STAGE_SCAN` morsel that streams:
    - `TxnIterator` over `0x01[snap_sid]` (`read_ts_`, `include_statement = false`), then
    - `txn_->ForEachCommittedLocalWriteInPrefix(0x01[extra_sid])` for each `extra_sid != snap_sid` (ZERO RocksDB reads!),
    evaluating `pushed_predicates_` & `pushed_rfs_` vectorized and incrementing `stage_rows_scanned`.

- [ ] **Step 3: Wire `ANALYZE` & `EXPLAIN ANALYZE`**
  - In `src/execution/stats/stats_analyzer.cpp:1767`: change `if (table.IsTieredCold())` -> `if (table.IsAuthoritativePax())`.
  - In `src/plan/explain.cpp`: render `stage_rows=<N>` when `stage_rows_scanned > 0`.

- [ ] **Step 4: Build & verify**
  - Build `rocksql_engine_unit_tests` and run:
    - `./build/rocksql_engine_unit_tests --gtest_filter="ColumnarManagerTest.*"`
    - `python3 scripts/check_layer_deps.py`
  - Expected: 100% PASS, 0 warnings, `check_layer_deps.py` exit `0`.

- [ ] **Step 5: Commit**
  - `git commit -m "feat(execution): add append-only three-layer columnar scan, ANALYZE, and EXPLAIN telemetry"`

---

### Task 5: `APPEND_ONLY` DDL/DML Guards, Targeted `VACUUM [schema.]table;` Parser/MDL, GUCs & Telemetry

**Files:**
- Modify: `src/common/base/config.hpp`
- Modify: `src/parser/ast.hpp`, `src/parser/parse_utility.cpp`
- Modify: `src/binder/bind_ddl_partition.cpp`, `src/binder/bind_ddl_alter.cpp`, `src/binder/bind_ddl.cpp`, `src/binder/bind_ddl_index.cpp`, `src/binder/bind_dml.cpp`, `src/binder/bind_select.cpp`
- Modify: `src/ddl/alter_table_helpers.cpp`, `src/ddl/alter_table_executor.cpp`, `src/ddl/alter_table_rewrite.cpp`, `src/ddl/ddl_partition_executor.cpp`
- Modify: `src/server/session_config.hpp`, `src/server/guc_registry.hpp`, `src/server/guc_registry.cpp`, `src/server/database.hpp`, `src/server/database.cpp`, `src/server/session.cpp`, `src/server/mdl_extractor.cpp`
- Test: `tests/unit/partition_binder_test.cpp`, `tests/unit/dml_index_parser_binder_test.cpp`

**Interfaces:**
- Produces:
  - `ast::VacuumStmt::{target_schema, target_table}`
  - All 5 Stage 2C GUCs (`rocksql.pax_direct_write_min_rows`, `rocksql.pax_staging_flush_rows`, `rocksql.pax_staging_flush_bytes`, `rocksql.pax_staging_flush_interval_ms`, `rocksql.pax_compaction_min_segments`) + `DbConfig::append_only_maintenance_interval_ms` + live atomic accessors on `Database`

- [ ] **Step 1: Lift Stage 2C gate & enforce complete §3.2 Binder + DDL validation matrix**
  - `bind_ddl_partition.cpp` & `bind_ddl_alter.cpp`: remove Stage 2C `0A000` gate; map `USING pax` -> `ColumnarStorageMode::APPEND_ONLY`; reject `USING heap` + `columnar_mode = 'append_only'` (`22023`); reject `columnar_tier` / `columnar_tier_after` / `columnar_hot_replica` / `columnar_replica` on `APPEND_ONLY` (`22023`); reject `PK`, `UNIQUE`, `FOREIGN KEY` (outgoing and incoming `REFERENCES ao_t`) on `CREATE TABLE` / `ALTER TABLE` (`0A000`); reject `CREATE INDEX` on `APPEND_ONLY` (`0A000` in `bind_ddl_index.cpp`).
  - `bind_dml.cpp` & `bind_select.cpp`: reject `UPDATE`, `DELETE`, `INSERT ... ON CONFLICT`, and `SELECT ... FOR UPDATE/NO KEY UPDATE/SHARE/KEY SHARE` on any `APPEND_ONLY` table (standalone, parent, or child) with `0A000`.
  - `alter_table_helpers.cpp`: extend `CheckNoColdPartitionsForRowRewrite` -> `CheckNoAuthoritativePaxForRowRewrite` to reject row-rewriting DDL on `APPEND_ONLY` tables (`0A000`).
  - `alter_table_executor.cpp` & `ddl_partition_executor.cpp`: reject cross-family `columnar_mode` transitions to/from `APPEND_ONLY` (`0A000`); handle `SET/RESET (columnar_compression | columnar_row_group_rows | columnar_order_by)` on `APPEND_ONLY` via O(1) metadata-only update (never calling `columnar_replica.reset()`!); support zero-copy `ATTACH PARTITION` (verifying child is `APPEND_ONLY` with zero indexes/constraints, preserving child's explicit `columnar_replica` or remapping parent's `order_by_col_ids` by column name) and zero-copy `DETACH PARTITION` (keeping detached child as standalone `APPEND_ONLY`).
  - `alter_table_rewrite.cpp:54, 115` & `ddl_partition_executor.cpp:147`: switch `IsTieredCold()` -> `IsAuthoritativePax()`.

- [ ] **Step 2: Implement targeted `VACUUM [schema.]table;` parser & MDL extraction**
  - Extend `ast::VacuumStmt` with `std::string target_schema; std::string target_table;`.
  - In `src/parser/parse_utility.cpp:739`: accept 0 or 1 relation target (`VACUUM;` or `VACUUM [schema.]table;`); continue rejecting multi-table `VACUUM t1, t2;` and unsupported PG options (`FULL`/`ANALYZE`/etc.) with `0A000`.
  - Update `tests/unit/dml_index_parser_binder_test.cpp:234` to assert `"VACUUM t"` parses with `target_table == "t"` and `"VACUUM t1, t2"` rejects with `0A000`.
  - In `src/server/mdl_extractor.cpp`: `VACUUM` executes its own Phase 1/2 MDL inside `AppendOnlyStorageManager` / `TieredStorageManager`, so keep pre-bind MDL empty (matching `ALTER TABLE <child> SET (columnar_tier = ...)`).

- [ ] **Step 3: Add Stage 2C GUCs & update `rocksql_columnar_tables` telemetry**
  - Add `pax_direct_write_min_rows` (`USERSET`, forwarded into `ExecContext::config`), plus `GLOBAL_ADMIN` `pax_staging_flush_rows`, `pax_staging_flush_bytes`, `pax_staging_flush_interval_ms`, and `pax_compaction_min_segments` in `config.hpp`, `session_config.hpp`, `guc_registry.{hpp,cpp}`, `database.{hpp,cpp}`, `session.cpp`.
  - In `Database::GetColumnarTableStats()` (`src/server/database.cpp:902-971`): set `storage_tier` ONLY when `EffectiveColumnarMode() == TIERED && !is_partitioned`, and switch `if (tbl->IsTieredCold() ...)` -> `if (tbl->IsAuthoritativePax() ...)` so `APPEND_ONLY` tables report exact `ledger_segments`, `total_rows`, `pax_disk_bytes`, and `patch_rows` (= `S_stage` live rows).

- [ ] **Step 4: Extend unit tests, build & verify**
  - Extend `tests/unit/partition_binder_test.cpp` with comprehensive `APPEND_ONLY` validation cases (`USING pax`, `PK`/`UNIQUE`/`FK`/`INDEX`/`UPDATE`/`DELETE`/`FOR UPDATE`/`ON CONFLICT`, `ATTACH`/`DETACH`, `columnar_order_by`, `retention`).
  - Build `rocksql_frontend_opt_tests` and run:
    - `./build/rocksql_frontend_opt_tests --gtest_filter="Partition*.*:DmlIndexParserBinderTest.*"`
    - `python3 scripts/check_layer_deps.py`
  - Expected: 100% PASS, 0 warnings, `check_layer_deps.py` exit `0`.

- [ ] **Step 5: Commit**
  - `git commit -m "feat(ddl): enable append-only DDL/DML guards, targeted VACUUM parser, GUCs, and telemetry"`

---

### Task 6: `AppendOnlyStorageManager`, `ResourceScheduler` Periodic Worker & `VACUUM` Execution

**Files:**
- Create: `src/server/append_only_storage_manager.hpp`, `src/server/append_only_storage_manager.cpp`
- Modify: `CMakeLists.txt` (register `src/server/append_only_storage_manager.cpp`)
- Modify: `src/server/resource_scheduler.hpp`, `src/server/resource_scheduler.cpp`
- Modify: `src/server/database.hpp`, `src/server/database.cpp`
- Modify: `src/server/session.cpp` (targeted `VACUUM [schema.]table;` dispatch + `25001` in-txn guard)

**Interfaces:**
- Consumes: `ColumnarManager::BuildColdSegmentsFromRowStore`, `ColumnarManager::BuildCompactedSegmentsFromSegmentIds`, `Catalog::StageTableMutationInTxn` (`storage_gen_only = true`), `StatsManager::GetFirstStageWriteSteadyNs` / `SeedStageWriteIfUnset` / `SubtractColdPatchCounters`
- Produces:
  - `AppendOnlyStorageManager::{FlushStagingToPax, CompactAppendOnlySegments, MaintainAllAppendOnlyTables, SetClockForTest, SetPhase1CompleteHookForTest}`
  - `Database::append_only_storage()` & `Database::RunAppendOnlyMaintenanceNow()` & `Database::RunVacuumTable(schema, table, ...)`

- [ ] **Step 1: Implement `AppendOnlyStorageManager` (`append_only_storage_manager.{hpp,cpp}`)**
  - **Startup Recovery Seed (`SeedNonEmptyStagesOnStartup`)**: Runs once lazily on `Database::Open()` / first maintenance pass; for each committed `APPEND_ONLY` table with `writes_since_storage_swap == 0`, performs O(1) prefix seek on `0x01[storage_id]` and calls `catalog->SeedStageWriteIfUnset(tid, 1, now_ns)` if non-empty.
  - **`FlushStagingToPax(table_id, force, non_blocking_mdl, ...)`**:
    - O(1) pre-check (`writes >= flush_rows || bytes >= flush_bytes || (writes > 0 && age >= flush_interval_ms)` when `!force`).
    - Phase 1 (`SUE` MDL + `pin_txn` at `t0`, sampling `pre_t0_counters` before `pin_txn`): streams `0x01[s_stage_old]` via `BuildColdSegmentsFromRowStore` (sorted by `columnar_order_by` if set, `uses_ledger_commit_ts = true`, `fsync` + dir `fsync`). Releases `SUE` MDL, invokes `MaybeTriggerTestCrashPoint("stage_flush_phase1_before_commit")` + `InvokePhase1CompleteHookIfSet("stage_flush")`.
    - Phase 2 (`ACCESS_EXCLUSIVE` MDL): validates preconditions, allocates `s_stage_new`, replays `(t0, switch_ts]` tail deltas into `0x01[s_stage_new]` (re-externalizing TOAST blobs under `s_stage_new`, `WriteIntent::UPDATE_OR_DELETE`), calls `switch_txn->CommitStatement()` if `tail_deltas > 0`, aborts `pin_txn` before commit, stages `REGISTER_SEGMENT` + `StageTableMutationInTxn(..., {.storage_gen_only = true})` + `DeferredDrop(s_stage_old)`, commits atomically, and calls `SubtractColdPatchCounters(tid, pre_writes, pre_bytes)`.
  - **`CompactAppendOnlySegments(table_id, force, non_blocking_mdl, ...)`**:
    - Selects eligible active segments (stale `columnar_order_by`, or `force && count >= 2`, or small-segment window with `>= pax_compaction_min_segments` capped at `64` segments / `512 MiB`).
    - Phase 1 (`SUE` MDL + `pin_txn` at `t0`): calls `col_mgr->BuildCompactedSegmentsFromSegmentIds(...)` (`uses_ledger_commit_ts = true`, `fsync` + dir `fsync`). Releases `SUE` MDL, invokes `MaybeTriggerTestCrashPoint("compaction_phase1_before_commit")` + `InvokePhase1CompleteHookIfSet("compact")`.
    - Phase 2 (`ACCESS_EXCLUSIVE` MDL): verifies all `source_segment_ids` are still active (`retired_commit_ts == 0`), aborts `pin_txn`, stages `RETIRE_SEGMENT(source_segment_ids)` + `REGISTER_SEGMENT(built_segments)` in `ddl_journal()` (zero `TableCatalogEntry` mutation, zero `schema_epoch` bump!), commits atomically.
  - **`MaintainAllAppendOnlyTables(force_flush, force_compact, non_blocking_mdl, stop_flag)`**: Iterates all committed `APPEND_ONLY` tables (standalone + partition children), runs `FlushStagingToPax` then `CompactAppendOnlySegments`, returning `AppendOnlyMaintenanceStats`.

- [ ] **Step 2: Wire `ResourceScheduler`, `Database`, and `Session` `VACUUM`**
  - Add `append_only_maint_thread_` + `append_only_maint_stop_` + `append_only_maint_run_mu_` to `ResourceScheduler` (spawned in `StartMaintenance` when `append_only_maintenance_interval_ms > 0`, joined strictly BEFORE `scheduler_->Stop()`).
  - Own `std::unique_ptr<AppendOnlyStorageManager> append_only_storage_;` on `Database`; wire `RunAppendOnlyMaintenanceNow()`; update bare `VACUUM;` (`RunVacuumBody`) to invoke `MaintainAllAppendOnlyTables(/*force_flush=*/true, /*force_compact=*/true, /*non_blocking_mdl=*/true)` before MVCC GC; implement `Database::RunVacuumTable(...)` for targeted `VACUUM [schema.]table;` (cascading partitioned parents, rejecting missing table `42P01` and non-table `42809`).
  - In `Session` (`session.cpp:1200`): reject targeted `VACUUM [schema.]table;` inside explicit `BEGIN ... COMMIT` with `25001`, dispatch targeted `VACUUM` to `db_->RunVacuumTable(...)`, and bare `VACUUM;` to `db_->RunVacuum()`.

- [ ] **Step 3: Build & verify**
  - Build all 5 test binaries and run:
    - `./build/rocksql_integration_tests --gtest_filter="Columnar*.*:Partition*.*"`
    - `python3 scripts/check_layer_deps.py`
  - Expected: 100% PASS, 0 warnings, `check_layer_deps.py` exit `0`.

- [ ] **Step 4: Commit**
  - `git commit -m "feat(server): add AppendOnlyStorageManager, background staging flush, L2 compaction, and targeted VACUUM"`

---

### Task 7: Comprehensive Stage 2C Integration, Concurrency & Real `SIGKILL` Crash Recovery Tests

**Files:**
- Create: `tests/integration/columnar_stage2c_test.cpp`
- Modify: `CMakeLists.txt` (register `tests/integration/columnar_stage2c_test.cpp`)

- [ ] **Step 1: Implement `tests/integration/columnar_stage2c_test.cpp` (5 comprehensive tests, zero `Phase[0-9]` names)**
  1. `AppendOnlyDdlLifecyclePartitioningAttachDetachMetadataAndTelemetry`:
     - Standalone & partitioned `CREATE TABLE ... USING pax` & `columnar_mode = 'append_only'`, `pg_am`, `pg_class.relam == 3301`, `pg_class.reloptions`, `rocksql_columnar_tables` (`storage_tier IS NULL`, `ledger_segments`, `total_rows`, `patch_rows`).
     - All rejections (`UPDATE`, `DELETE`, `FOR UPDATE`, `ON CONFLICT`, `PK`, `UNIQUE`, `FK` in/out, `CREATE INDEX`, cross-family `ALTER`, row-rewriting `ALTER`).
     - Stage 1C auto-interval creation + TTL `retention` drop on partitioned `APPEND_ONLY`, zero-copy `ATTACH`/`DETACH` (with shifted `col_id`s), O(1) `ADD`/`DROP COLUMN`, `ADD CHECK`, `SET NOT NULL`, `ALTER TABLE SET (columnar_compression / columnar_order_by)`, `TRUNCATE`, `DROP`, and all 5 Stage 2C GUCs (`GLOBAL_ADMIN` `SET LOCAL` `55P02`).
  2. `DualPathWriteOracleEquivalenceCopyToastHalloweenSavepointAndTruncate`:
     - Flat heap oracle equivalence across: small `INSERT`s (`< 4096` -> `S_stage`), bulk `INSERT ... SELECT` (`>= 4096` -> Direct-to-PAX verifying **zero `0x01[S_stage]` keys written in RocksDB!**), `COPY FROM` (both small & bulk) and `COPY TO`, `INSERT ... RETURNING`, `INSERT INTO ao_t SELECT * FROM ao_t` (Halloween), incompressible 6–7 KB TOAST blobs on both paths, `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` verifying immediate orphan `.pax` unlink, same-txn `BEGIN; INSERT (Direct-to-PAX); TRUNCATE ao_t; SELECT COUNT(*)=0; INSERT (Direct-to-PAX); COMMIT;`, and cross-table atomic OLTP + `APPEND_ONLY` commit & rollback.
  3. `ConcurrentStagingFlushNo40001CrossSwapRyowSsiAndCompaction`:
     - `REPEATABLE READ` transaction `T1` opens before background `FlushStagingToPax` rotates `S_old -> S_new`, then inserts small rows into `ao_t` (zero `40001`!), verifies `T1` sees pre-flush rows + its own RYOW rows (and ZERO future rows from `T2`), and verifies post-commit rows survive MVCC GC of `S_old`.
     - `SERIALIZABLE` SSI phantom detection (`40001`) on both empty and non-empty `APPEND_ONLY` tables across Direct-to-PAX and `S_stage`.
     - Deterministic `SetPhase1CompleteHookForTest` injecting concurrent tail `INSERT`s (with incompressible TOAST) during `FlushStagingToPax` AND concurrent Direct-to-PAX commits during `CompactAppendOnlySegments` (verifying zero lost writes and zero retired-segment corruption).
  4. `DeterministicBackgroundStagingFlushCompactionAndTargetedVacuum`:
     - Deterministic clock testing all 3 `FlushStagingToPax` triggers (row threshold, byte threshold, 5s age threshold) + post-restart `Database::Open()` startup seed flushing stranded `S_stage` rows without new writes.
     - `CompactAppendOnlySegments` triggering at `>= 8` segments and on stale `columnar_order_by` re-clustering.
     - Targeted `VACUUM ao_t;`, `VACUUM ao_parent;`, bare `VACUUM;`, `25001` inside `BEGIN ... COMMIT`, `42P01` missing table, and `42809` on view.
  5. `SigkillCrashRecoveryDirectPaxStageFlushAndCompaction`:
     - Real `fork() + execve()` `SIGKILL` crash harness verifying all 4 crash boundaries (`direct_pax_before_commit`, `direct_pax_after_commit`, `stage_flush_phase1_before_commit`, `compaction_phase1_before_commit` + post-Phase-2 retirement sweep) with zero orphan `.pax` files and 100% atomic recovery.

- [ ] **Step 2: Build & verify**
  - Build `rocksql_integration_tests` and run:
    - `./build/rocksql_integration_tests --gtest_filter="ColumnarStage2CTest.*:Columnar*.*:Partition*.*"`
    - `python3 scripts/check_layer_deps.py`
  - Expected: 100% PASS, 0 warnings, `check_layer_deps.py` exit `0`.

- [ ] **Step 3: Commit**
  - `git commit -m "test(columnar): add append-only dual-path, concurrency, VACUUM, and SIGKILL crash tests"`

---

### Task 8: Triple-Sanitizer Verification & Adversarial Whole-Branch Code Review

**Files:**
- Audit diff: `git diff ffb8a457..HEAD`

- [ ] **Step 1: Run full regression suites across Default (`build`), ASan+UBSan (`build-asan`), and TSan (`build-tsan`)**
  - Targets: `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_engine_unit_tests`, `rocksql_integration_tests` (`Columnar*.*:Partition*.*:DmlIndexParserBinderTest.*`).
  - Run `python3 scripts/check_layer_deps.py`.

- [ ] **Step 2: Dispatch fresh `research` subagent (`Whole-Branch Stage 2C Code Reviewer`)**
  - Review `git diff ffb8a457..HEAD` adversarially against [2026-12-20-columnar-stage-2c-append-only-design.md](../specs/2026-12-20-columnar-stage-2c-append-only-design.md) covering MVCC/RYOW/SSI/Halloween, `TRUNCATE` + `TxnPaxWriteBuffer`, TOAST re-externalization, `FlushStagingToPax` / `CompactAppendOnlySegments` races & crash safety, memory bounds, and TU hygiene.

- [ ] **Step 3: Fix every Critical & Important review finding + add regression tests, re-verify triple-green (Default + ASan/UBSan + TSan + `check_layer_deps.py`), and commit cleanly**
  - `git commit -m "fix(columnar): harden append-only review findings"` (if any fixes were needed).
