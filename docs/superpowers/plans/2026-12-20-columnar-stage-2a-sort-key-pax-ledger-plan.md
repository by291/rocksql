# Columnar Storage Stage 2A: PAX Clustering Sort Key & `cf_sys` PAX Segment Ledger Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver Stage 2A of RockSQL's three-mode columnar architecture: memory-bounded spillable `columnar_order_by` PAX clustering sort (with `PaxSegmentFooterPb` tags `10..13`, `uses_ledger_commit_ts`, and segment-level pruning) and the `cf_sys` `PaxSegmentLedger` with three-path linearizable `TxnManager` commits, fail-closed `SIGKILL` recovery, and MVCC GC reclamation.

**Architecture:** `src/txn/txn_pax_write_buffer.hpp` introduces pure-POD `StagedPaxSegmentOp` / `TxnPaxWriteBuffer` integrated across `TxnManager`'s coalesced DML Group Commit, Barrier DDL Commit, and Spilled Large-Txn Chunked Commit paths (always publishing `PaxSegmentLedger` strictly before `watermark_->Complete()`). `src/catalog/pax_segment_ledger.{hpp,cpp}` owns the 64-stripe leaf-locked `cf_sys["pax_seg:..."]` ledger (serialized in `catalog_codec_partition.cpp` with `seq:next_pax_segment_id` in `SequenceManager`). `src/columnar/` remains isolated inside `rocksql_execution`, adding `PaxClusteringSorter`, `.pax` footer tags `10..13`, `ColumnarManager` ledger reader cache + fail-closed `RecoverOnOpen()`, and `ColumnarScanSession::OpenLedger()` + segment-level pruning.

**Tech Stack:** C++20, RocksDB 5-CF UDT (`cf_sys`), Protobuf (`catalog.proto`, `columnar.proto`), `ankerl::unordered_dense`, `SortedSpillFile` / `SpillMergeCursor`, `RootMemoryPool`, `CooperativeScheduler`, GTest (`build`, `build-asan`, `build-tsan`).

**Spec:** `docs/superpowers/specs/2026-12-20-columnar-stage-2a-sort-key-pax-ledger-design.md`

## Global Constraints

- `python3 scripts/check_layer_deps.py` MUST exit 0 with 0 cycles and 0 new `>2,500`-LOC translation-unit warnings after every task.
- `src/columnar/` stays strictly in `rocksql_execution` (never included by `storage/`, `txn/`, `catalog/`, `plan/`, `parser/`, `binder/`, `optimizer/`).
- `src/txn/` has ZERO includes from `src/catalog/` or `src/columnar/`.
- `.pb.h` confinement (Rule 2g): `PaxLedgerEntryPb` codec lives strictly in `src/catalog/catalog_codec_partition.cpp`; `PaxSegmentFooterPb` tags `10..13` live strictly in `src/columnar/pax_encoder.cpp`.
- `sizeof(LogicalType)` remains strictly 24 bytes; use `Int128` / `UInt128` (zero bare `__int128`), zero `dynamic_cast`, zero warnings on touched TUs (`-Wall -Wextra -Wpedantic`).
- Lock hierarchy DAG: `publish_mu_ -> PaxSegmentLedger::stripes_[i].mu` (strictly ascending stripe index, pure leaf lock, zero disk I/O); `ColumnarManager::ledger_readers_mu_` never held across `PaxSegmentReader::Open()`.
- RockSQL C++20 style: logical blank lines, detailed doc comments, grouped Conventional Commits (no `phasexxx` commit messages).

## Review Focus

1. **Online `ALTER TABLE SET (columnar_order_by = 'col_b')` followed by pre-open ledger pruning**: must check `PaxLedgerEntry::order_by_col_id` (tag `15`), never the table's mutated live `order_by_col_ids[0]` -> pinned in Tasks 2, 3, and 6.
2. **Mid-compaction concurrent `DELETE`s during sorted `ColumnarReplica::Compact()`**: `PaxClusteringSorter` must carry `PaxSortRowOrigin{src_seg_idx, src_gid}` through both in-memory and spilled runs so `old_to_new` remaps concurrent deletes to exact post-sort `new_gid`s -> pinned in Tasks 3, 4, and 6.
3. **Transaction mixing `TxnPaxWriteBuffer` + DDL (`cf_meta`) or spilled large DML (`ExecuteLargeTxnChunkedCommit`)**: Path 2 (Barrier) must merge both `pax_write_buffer_` and `ddl_journal_.pax_segment_ops()` (filtering dropped tables), and Path 3 (Chunked) must stage `pax_write_buffer_` into the final atomic chunk -> pinned in Tasks 1 and 2.
4. **Savepoint / statement rollback / `Abort()` / WAL-sync failure**: unwound `REGISTER_SEGMENT` files must be unlinked immediately without touching committed segments or leaking into `PaxSegmentLedger` -> pinned in Tasks 1, 2, and 6.
5. **Startup `RecoverOnOpen()` directory sweep & fail-closed verification**: `live_ledger_artifact_ids` must never be deleted by the unowned `r_<id>` sweep, retired pre-crash segments must be purged immediately, and any missing/corrupt committed authoritative `.pax` file must fail `Database::Open()` with `DATA_CORRUPTED` -> pinned in Tasks 4 and 6.

---

### Task 1: `TxnPaxWriteBuffer`, `TxnDdlJournal` PAX Ops & `TxnManager` Three-Path Commit Hooks

**Files:**
- Create: `src/txn/txn_pax_write_buffer.hpp`
- Modify: `src/txn/txn_ddl_journal.hpp`, `src/txn/txn.hpp`, `src/txn/txn.cpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`, `src/txn/txn_commit_pipeline.cpp`, `src/txn/txn_commit_barrier.cpp`, `src/txn/txn_commit_participant.hpp`
- Test: `tests/unit/txn_pax_write_buffer_test.cpp` (register in `CMakeLists.txt` under `rocksql_storage_txn_tests`)

**Interfaces:**
- Produces:
  - `PaxLedgerOpKind`, `StagedPaxSegmentOp`, `TxnPaxWriteBuffer` (`StageOp`, `CommitStatement`, `RollbackStatement`, `Savepoint`, `ReleaseSavepoint`, `RollbackToSavepoint`, `CommittedOps`, `TakeAllUncommittedOrphanPaths`, `Empty`)
  - `Transaction::StagePaxSegmentOp`, `Transaction::pax_write_buffer()`
  - `TxnDdlJournal::RecordPaxSegmentOp`, `TxnDdlJournal::pax_segment_ops()`
  - `TxnManager::SetPaxLedgerCallbacks(stage_cb, publish_cb)` and `TxnManager::SetPaxOrphanCleanupCallback(cb)`
  - `TxnCommitParticipant::ValidateStageAndCommitDdl(..., const std::vector<StagedPaxSegmentOp>& merged_pax_ops, ...)` (or via `ddl_journal` + `pax_write_buffer` span)

- [ ] **Step 1:** Create `src/txn/txn_pax_write_buffer.hpp` with two-tier statement/committed staging, savepoint watermarks, and orphan path collection.
- [ ] **Step 2:** Extend `TxnDdlJournal`, `Transaction`, and `TxnCommitParticipant` so `RollbackStatement`, `RollbackToSavepoint`, `Abort`, and `~Transaction` immediately collect & unlink unwound `REGISTER_SEGMENT` `staging_file_path`s via `PaxOrphanCleanupCallback` (defaulting to best-effort `std::filesystem::remove`).
- [ ] **Step 3:** Wire all three commit paths in `TxnManager`:
  - Reject `READ_ONLY` (`25006`) and disable net-empty fast-path when `!pax_write_buffer_.Empty()`.
  - Path 1 (`ExecuteDmlGroupBatch`): keep `has_ddl = false`, stage via `stage_pax_ledger_cb_` in Stage 1, record `batch_written_table_max_ts` & `escalated_write_tables` (for `SERIALIZABLE` SSI), and invoke `publish_pax_ledger_cb_` in Stage 3 strictly BEFORE `watermark_->Complete()`.
  - Path 2 (`ExecuteBarrierDdlCommit`): merge `pax_write_buffer_` + `ddl_journal_.pax_segment_ops()` (filtering dropped table IDs into post-commit orphan cleanup), stage via participant, invoke `publish_pax_ledger_cb_` strictly BEFORE `watermark_->Complete()`.
  - Path 3 (`ExecuteLargeTxnChunkedCommit`): stage `pax_write_buffer_` into the final atomic chunk alongside `meta:last_commit_ts` and publish strictly BEFORE `watermark_->Complete()`.
- [ ] **Step 4:** Write and run `tests/unit/txn_pax_write_buffer_test.cpp` verifying statement/savepoint/abort orphan unlink, non-barrier Group Commit coalescing (`barrier_batches == 0 && coalesced_batches > 0`), mixed DDL+PAX barrier merge, spilled large-txn chunked commit, `READ_ONLY` `25006`, and WAL-sync-failure non-publication.
- [ ] **Step 5:** Run `python3 scripts/check_layer_deps.py` and commit (`feat(txn): add TxnPaxWriteBuffer and three-path PAX ledger commit hooks`).

---

### Task 2: `cf_sys` `PaxSegmentLedger`, `PaxLedgerEntryPb` & `seq:next_pax_segment_id` Allocator

**Files:**
- Create: `src/catalog/pax_segment_ledger.hpp`, `src/catalog/pax_segment_ledger.cpp`
- Modify: `src/catalog/proto/catalog.proto`, `src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.hpp`, `src/catalog/catalog_codec_partition.cpp`, `src/catalog/sequence_manager.hpp`, `src/catalog/sequence_manager.cpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`, `src/catalog/catalog_store.hpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog_ddl_commit.cpp`
- Test: `tests/unit/pax_segment_ledger_test.cpp` (register in `CMakeLists.txt` under `rocksql_storage_txn_tests`)

**Interfaces:**
- Consumes: `StagedPaxSegmentOp`, `TxnPaxWriteBuffer`, `TxnManager::SetPaxLedgerCallbacks` (Task 1)
- Produces:
  - `PaxLedgerEntry` (`src/catalog/catalog_types.hpp`)
  - `EncodePaxLedgerEntry` / `DecodePaxLedgerEntry` (`src/catalog/catalog_codec_partition.cpp`)
  - `SequenceManager::AllocatePaxSegmentId()` & `Catalog::AllocatePaxSegmentId()`
  - `PaxSegmentLedger` (`Load`, `GetActiveSegments`, `GetAllEntries`, `GetAllArtifactIds`, `ActiveSegmentCount`, `StageOpsIntoBatch`, `PublishCommittedOps`, `ReclaimRetiredSegments`, `BuildRetireAllOpsForArtifact`)
  - `Catalog::pax_segment_ledger()`

- [ ] **Step 1:** Add `PaxLedgerEntryPb` (tags `1..15`, including `uses_ledger_commit_ts = 14` and `order_by_col_id = 15`) to `src/catalog/proto/catalog.proto`, `PaxLedgerEntry` POD struct to `src/catalog/catalog_types.hpp`, and `EncodePaxLedgerEntry` / `DecodePaxLedgerEntry` to `src/catalog/catalog_codec_partition.cpp`.
- [ ] **Step 2:** Add `kNextPaxSegmentIdKey = "seq:next_pax_segment_id"` (`uint64_t` chunk-64 allocator) to `SequenceManager` and expose `Catalog::AllocatePaxSegmentId()`.
- [ ] **Step 3:** Implement `src/catalog/pax_segment_ledger.{hpp,cpp}` with 64 cache-line-aligned stripes, `"pax_seg:%020llu:%020llu"` keys, `RETIRE_SEGMENT` optimistic concurrency check (`40001` on double-retire), intra-txn `REGISTER+RETIRE` cancellation, and crash-safe `ReclaimRetiredSegments`.
- [ ] **Step 4:** Wire `PaxSegmentLedger` into `Catalog` (`Load()`), `CatalogStore::ValidateStageAndCommitDdl()` (barrier staging), and write comprehensive `tests/unit/pax_segment_ledger_test.cpp` (codec, monotonic allocator across reopen, MVCC visibility boundaries, 8-way non-barrier Group Commit coalescing, cross-table OLTP+PAX atomicity, `SERIALIZABLE` SSI rw-antidependency `40001`, double-retire `40001`, and MVCC GC retirement reclamation).
- [ ] **Step 5:** Run `rocksql_storage_txn_tests` + `check_layer_deps.py` and commit (`feat(catalog): add cf_sys PaxSegmentLedger engine and monotonic segment ID allocator`).

---

### Task 3: `.pax` Footer Tags `10..13`, `uses_ledger_commit_ts` & Spillable `PaxClusteringSorter`

**Files:**
- Create: `src/columnar/pax_clustering_sorter.hpp`, `src/columnar/pax_clustering_sorter.cpp`
- Modify: `src/columnar/proto/columnar.proto`, `src/columnar/pax_format.hpp`, `src/columnar/pax_encoder.cpp`, `src/columnar/pax_segment_writer.hpp`, `src/columnar/pax_segment_writer.cpp`, `src/columnar/pax_segment_reader.hpp`, `src/columnar/pax_segment_reader.cpp`
- Test: `tests/unit/pax_clustering_sorter_test.cpp` (register in `CMakeLists.txt` under `rocksql_execution_tests`)

**Interfaces:**
- Produces:
  - `PaxSegmentFooter::{order_by_col_ids, order_by_desc, is_sorted, uses_ledger_commit_ts}`
  - `PaxWriterOptions::{order_by_col_ids, order_by_desc, is_sorted, uses_ledger_commit_ts}`
  - `PaxSegmentMeta::{is_sorted, order_by_col_id, min_order_key, max_order_key}`
  - `PaxSegmentReader::DecodeMiniBlockCommitTs(..., uint64_t ledger_commit_ts = 0)`
  - `PaxSegmentReader::CanPruneSegment(...)` and static `CanPruneSortedSegmentByLedgerBounds(...)`
  - `PaxClusteringSorter` (`Init`, `AppendRow`, `AppendBatch`, `DrainTo`, `Reset`, `total_rows`, `did_spill`) with `PaxSortRowOrigin`

- [ ] **Step 1:** Extend `src/columnar/proto/columnar.proto` (`PaxSegmentFooterPb` tags `10..13`), `pax_format.hpp`, and `pax_encoder.cpp` (validating `order_by_col_ids.size() == order_by_desc.size()`).
- [ ] **Step 2:** Extend `PaxSegmentWriter` to support `uses_ledger_commit_ts = true` (omitting `kSystemCommitTsColId`, 0 bytes on disk) and compute segment-wide `order_by_col_id`, `min_order_key`, `max_order_key` in `Finish()`.
- [ ] **Step 3:** Extend `PaxSegmentReader` with zero-I/O `uses_ledger_commit_ts` `DecodeMiniBlockCommitTs`, `CanPruneSegment`, and `CanPruneSortedSegmentByLedgerBounds` (with strict NULL safety).
- [ ] **Step 4:** Implement `src/columnar/pax_clustering_sorter.{hpp,cpp}` using MemComparable composite sort keys (`EncodeValueAsc` / `EncodeValueDesc` + `pk_bytes` + monotonic `seq_no` tie-breaker), `RowCodec` compact payload, `RootMemoryPool::COLUMNAR_CACHE` accounting, `SortedSpillFile` + `SpillMergeCursor` external merge fallback, and `PaxSortRowOrigin` -> `new_gid` emission callback.
- [ ] **Step 5:** Write and run `tests/unit/pax_clustering_sorter_test.cpp` (multi-col ASC/DESC, NULLs, forced 4 KiB spill parity with in-memory sort, `COLUMNAR_CACHE` returns to 0, `PaxSortRowOrigin` remapping, `uses_ledger_commit_ts` round-trip, segment ZoneMap pruning + NULL safety). Run `check_layer_deps.py` and commit (`feat(columnar): add PAX sort/ledger footer metadata and spillable PaxClusteringSorter`).

---

### Task 4: `ColumnarReplica` Clustering, `ColumnarManager` Ledger Cache / Recovery & `ColumnarScanSession` Ledger Mode

**Files:**
- Modify: `src/columnar/columnar_replica.hpp`, `src/columnar/columnar_replica.cpp`, `src/columnar/columnar_manager.hpp`, `src/columnar/columnar_manager.cpp`, `src/execution/scan/table_scan_session.hpp`, `src/execution/scan/columnar_scan_session.hpp`, `src/execution/scan/columnar_scan_session.cpp`, `src/execution/explain.cpp`, `src/server/database.cpp`, `src/server/sidecar_coordinator.cpp`, `src/common/obs/engine_telemetry.hpp`

**Interfaces:**
- Consumes: `PaxClusteringSorter`, `CanPruneSegment`, `CanPruneSortedSegmentByLedgerBounds` (Task 3); `PaxSegmentLedger` (Task 2); `TxnManager::SetPaxLedgerCallbacks` (Task 1)
- Produces:
  - `ColumnarReplica::IsCompactionEligible(..., const ColumnarReplicaSpec* live_spec = nullptr)` (stale-`order_by` / unsorted detection)
  - `ColumnarManager::{OpenOrGetLedgerReader, PinLedgerSegments, EvictLedgerReader}` + fail-closed ledger `RecoverOnOpen()`
  - `ColumnarScanSession::OpenLedger()` + `TableScanTelemetry::segments_pruned` + `EXPLAIN ANALYZE` `Segments Pruned`
  - `Database` wiring of `TxnManager` PAX ledger callbacks + orphan cleanup callback, and `SidecarCoordinator::RunMaintenancePass` `ReclaimRetiredSegments` GC

- [ ] **Step 1:** Integrate `PaxClusteringSorter` into `ColumnarReplica::{FlushDelta, BuildSegmentsFromStorage, Compact}` (reading live `table->columnar_replica` and remapping concurrent Phase-2 deletes via `PaxSortRowOrigin` -> `old_to_new`), and add stale-`order_by` / unsorted check to `IsCompactionEligible()` + `sorted_segments` / `order_by` / `ledger_segments` in `ColumnarReplicaTelemetryRow`.
- [ ] **Step 2:** Add `ledger_readers_` cache (`OpenOrGetLedgerReader`, `PinLedgerSegments`, `EvictLedgerReader`) and fail-closed authoritative ledger recovery (Steps A–D: purge pre-crash retired, verify active segments `DATA_CORRUPTED`, sweep orphan `.pax`/`.tmp*`, preserve `live_ledger_artifact_ids` in global sweep) to `ColumnarManager`.
- [ ] **Step 3:** Upgrade `ColumnarScanSession` with segment-level pruning (`segments_pruned` in `TableScanTelemetry` + `explain.cpp`) and `OpenLedger()` authoritative ledger scan mode (`table_->pax_ledger_artifact_id != 0 && !table_->HasReadyColumnarReplica()`, SSI range lock, `PinLedgerSegments` committed + uncommitted RYOW, `uses_ledger_commit_ts` O(1) short-circuit, fail-closed `DATA_CORRUPTED`).
- [ ] **Step 4:** Wire `TxnManager` PAX ledger stage/publish/orphan callbacks in `Database::Open()` and `ReclaimRetiredSegments` in `SidecarCoordinator::RunMaintenancePass()` / `Database::RunMvccGc()`.
- [ ] **Step 5:** Build & run existing `Columnar*` unit & integration tests + `check_layer_deps.py`, and commit (`feat(columnar): wire clustering sort, ledger reader cache, crash recovery, and segment pruning`).

---

### Task 5: `columnar_order_by` DDL Binding, Online `ALTER TABLE`, `DROP COLUMN` Guard & `pg_catalog` Observability

**Files:**
- Modify: `src/binder/binder.hpp`, `src/binder/bind_ddl_alter.cpp`, `src/binder/bind_ddl_partition.cpp`, `src/binder/bind_ddl.cpp`, `src/ddl/alter_table_executor.cpp`, `src/ddl/ddl_partition_executor.cpp`, `src/catalog/pg_catalog/pg_live_catalog_tables.cpp`, `src/catalog/pg_catalog/pg_live_catalog_runtime.cpp`, `src/catalog/pg_catalog/pg_catalog_schema.cpp`
- Test: `tests/unit/partition_binder_test.cpp` (and check `tests/integration/columnar_ddl_test.cpp` for `rocksql_columnar_replicas` columns)

**Interfaces:**
- Consumes: `ColumnarReplicaSpec::{order_by_col_ids, order_by_desc}`, `ColumnarReplicaTelemetryRow::{order_by, sorted_segments, ledger_segments}` (Task 4)
- Produces:
  - `Binder::ResolveColumnarOrderBySpec(...)`
  - Online O(1) `columnar_order_by`-only `ALTER TABLE SET/RESET` (explicit txn allowed, `replica_epoch` only, parent-to-child propagation; `columnar_compression` / `columnar_row_group_rows` keep existing rebuild + `25001` contract)
  - `ALTER TABLE ... DROP COLUMN` `2BP01` dependency guard
  - `pg_class.reloptions` `columnar_order_by=...` rendering & `pg_catalog.rocksql_columnar_replicas` `order_by`, `sorted_segments`, `ledger_segments` columns

- [ ] **Step 1:** Implement `Binder::ResolveColumnarOrderBySpec` (unquoted/quoted identifiers, optional `ASC`/`DESC`, `<= 32` cols, `42703` unknown, `22023` duplicate/non-orderable/malformed/mode-none) and lift the Stage 2A `0A000` gate in `bind_ddl_alter.cpp`, `bind_ddl_partition.cpp`, and `bind_ddl.cpp`.
- [ ] **Step 2:** Add the dedicated O(1) metadata-only `columnar_order_by` branch in `AlterTableExecutor::HandleSetOrResetRelOptions` and `ddl_partition_executor.cpp` (preserving `columnar_compression` / `columnar_row_group_rows` online rebuild + `25001`), plus `DROP COLUMN` `2BP01` dependency guard on standalone, child, and partitioned parent tables.
- [ ] **Step 3:** Render `columnar_order_by=...` in `pg_class.reloptions` and expose `order_by`, `sorted_segments`, `ledger_segments` in `pg_catalog.rocksql_columnar_replicas`.
- [ ] **Step 4:** Add unit tests in `tests/unit/partition_binder_test.cpp` covering the complete `columnar_order_by` validation & error matrix; run `rocksql_frontend_opt_tests` and `ColumnarDdlTest.*` + `check_layer_deps.py`.
- [ ] **Step 5:** Commit (`feat(ddl): enable columnar_order_by DDL, online reconfiguration, drop-column guard, and telemetry`).

---

### Task 6: Stage 2A Integration & Real `fork() + execve()` `SIGKILL` Crash-Recovery Suite

**Files:**
- Create: `tests/integration/columnar_stage2a_test.cpp`
- Modify: `CMakeLists.txt` (register `tests/integration/columnar_stage2a_test.cpp` in `rocksql_integration_tests`)

- [ ] **Step 1:** Implement `tests/integration/columnar_stage2a_test.cpp` covering:
  1. `ColumnarOrderByDdlOnlineAlterPartitionInheritanceAndDropGuard` (standalone & partitioned `CREATE`, online `ALTER SET/RESET` in explicit txn, `DROP COLUMN` `2BP01`, `pg_class.reloptions`, `rocksql_columnar_replicas`).
  2. `SortedReplicaFlushCompactionMidFlightDeletesAndSegmentPruning` (sorted flush, online `ALTER SET (columnar_order_by)` + bare `VACUUM;` re-clustering, mid-compaction concurrent `DELETE`s via `after_phase2_hook_for_test`, oracle equivalence, `EXPLAIN ANALYZE` `Segments Pruned`).
  3. `AuthoritativeLedgerScanRyowUsesLedgerCommitTsAndFailClosedCorruption` (`OpenLedger()`, pre-open `order_by_col_id` pruning after online `ALTER TABLE SET (columnar_order_by = other_col)`, uncommitted RYOW `.pax` segment visibility, `uses_ledger_commit_ts = true`, fail-closed `DATA_CORRUPTED` on missing/corrupt committed `.pax`).
  4. `SigkillCrashRecoveryPreWalOrphanPostWalGroupCommitAndBarrierCompaction` (real `fork() + execve()` child process killed with `SIGKILL` across pre-WAL orphan, post-WAL cross-table OLTP+PAX Group Commit, and post-WAL barrier `REGISTER + RETIRE` compaction).
- [ ] **Step 2:** Build and run `./build/rocksql_integration_tests --gtest_filter="ColumnarStage2ATest.*:Columnar*.*"`, verify 100% PASS, and commit (`test(columnar): add Stage 2A clustering, authoritative ledger, and SIGKILL crash recovery tests`).

---

### Task 7: Full Default + ASan+UBSan + TSan Verification & Whole-Branch Code Review

- [ ] **Step 1:** Run `python3 scripts/check_layer_deps.py` (0 errors, 0 SCCs, 0 new >2,500-LOC warnings).
- [ ] **Step 2:** Run Default full unit + integration regression suites (`rocksql_storage_txn_tests`, `rocksql_frontend_opt_tests`, `rocksql_execution_tests`, `Columnar*` & `Partition*` integration tests).
- [ ] **Step 3:** Build and run ASan+UBSan (`build-asan`, `ASAN_OPTIONS=detect_container_overflow=0`) and TSan (`build-tsan`) across all Stage 2A unit & integration suites (including `SIGKILL` / concurrent Group Commit / mid-compaction tests).
- [ ] **Step 4:** Dispatch a fresh `research` subagent (`Whole-Branch Stage 2A Code Reviewer`) to review `git diff <stage2a_base>..HEAD` against the Stage 2A spec; fix any Critical/Important findings, re-verify all 3 builds + `check_layer_deps.py`, and commit clean hardening fixes.
