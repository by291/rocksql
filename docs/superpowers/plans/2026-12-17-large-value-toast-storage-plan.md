# Stage 5: Large-Document & Out-of-Line Value Storage Separation (TOAST + `cf_blob` BlobDB) Implementation Plan

**Spec**: `docs/superpowers/specs/2026-12-17-large-value-toast-storage-design.md` (`5ce9b89`)  
**Goal**: Implement RockSQL's two-layer large-value storage separation — per-column TOAST (`INLINE_COMPRESSED` + 28-byte `EXTERNAL_POINTER`) in `cf_data` backed by a dedicated UDT column family `cf_blob` (`0x04`) with RocksDB 11.8.1 Integrated BlobDB, zero-scan UDT MVCC GC, O(1) `DROP TABLE`/`TRUNCATE`/`DROP COLUMN` reclamation, batched late-materialization `MultiGet` detoasting, zero-amplification DML (`UPDATE`/`DELETE`/`FK`), and full PAX/sidecar integration.

---

## Global Invariants & Constraints
- Zero new third-party dependencies in `vcpkg.json`.
- Zero `src/` compiler warnings (`-Wall -Wextra -Wpedantic`).
- Zero `scripts/check_layer_deps.py` violations or SCC cycles (`<rocksdb/...>` strictly confined to `storage/rocks_engine*.cpp` + `storage_perf.cpp`; `<lz4.h>`/`<zstd.h>` strictly confined to `storage/toast_codec.cpp` + existing allowlist; zero `dynamic_cast`; zero new `thread_local`; all touched `.cpp` TUs `<= 2,500` LOC).
- Grouped semantic commits (no `phase*` commit messages or test filenames).
- RockSQL C++20 code style with logical blank lines and detailed comments.

---

## Task 1: Storage Foundation (`cf_blob`, `KeyCodec`, `ToastCodec`, `RowCodec`, `BlobId` Lease, `StorageAccess`)
**Commit message**: `feat(storage): add cf_blob BlobDB column family, ToastCodec, and RowCodec TOAST support`
- **`src/common/base/config.hpp`**: Add `blob_file_size_bytes` (`0` -> 256 MiB default) to `DbConfig`.
- **`src/storage/key_codec.hpp` & `src/storage/key_codec.cpp`**: Add `kBlobPrefix = 0x04`, `kBlobKeyBytes = 17`, `kBlobTablePrefixBytes = 5`, `kBlobColumnPrefixBytes = 9`, `EncodeBlobKey`, `EncodeBlobTablePrefix`, `EncodeBlobColumnPrefix`, `IsBlobKey`.
- **`src/storage/toast_codec.hpp` & `src/storage/toast_codec.cpp`** (new; register in `CMakeLists.txt` under `rocksql_storage`, link `PRIVATE lz4::lz4 zstd::libzstd`, add `"storage/toast_codec.cpp"` to `lz4_zstd_allowlist` in `scripts/check_layer_deps.py`):
  - `ToastCellTag`, `ToastCompression`, `ToastStorageOptions`, `ExternalToastPointer` (28-byte encode/decode), `IsToastEligibleType`.
  - `ToastResolver` interface + `SnapshotToastResolver`.
  - `ToastCodec`: LZ4/ZSTD compress & decompress (`INLINE_COMPRESSED`, `EXTERNAL_POINTER`), 12.5% min-savings guard, `EncodeCellForToast`, `ResolveCellValue`.
  - `ToastRowEncoder` helper + `ExtractExternalToastPointers` + `ReadRawCellWithEvolution`.
- **`src/storage/row_codec.hpp` & `src/storage/row_codec.cpp`**:
  - `kMaxSchemaVersion = 0x7FFFu`, `kSchemaVersionMask = 0x7FFFu`, `kRowFlagHasToastMeta = 0x8000u`.
  - `HasToastMeta(raw_val)`, masked `ReadSchemaVersion(raw_val)` and `ForEachProjectedCellWithEvolution`.
  - `LiveRowBuilder::Begin(..., bool reserve_toast_meta = false)`, `AppendToastedCell`, auto-compact in `Finish()` when zero toast bits set.
  - `ForEachProjectedCellEx` / `ForEachProjectedCellWithEvolutionEx` passing `bool is_toasted` (keep existing 4-arg overloads delegating seamlessly for backward compatibility).
- **`src/storage/storage_access.hpp`**: Add `AllocateBlobId()`, `GetBlobAtTimestamp(...)`, `MultiGetBlobsAtTimestamp(...)`.
- **`src/storage/rocks_engine.hpp`, `rocks_engine_internal.hpp`, `rocks_engine.cpp`, `rocks_engine_io.cpp`, `rocks_engine_range.cpp`**:
  - Add `kCfBlobName = "cf_blob"`, `cf_blob` CF with UDT `BytewiseComparatorWithU64Ts`, 9B `NewFixedPrefixTransform`, Integrated BlobDB (`enable_blob_files = true`, `min_blob_size = 1024`, `blob_compression_type = kNoCompression`, `blob_cache = nullptr`, `enable_blob_garbage_collection = true`, `enable_blob_direct_write = false`), `RocksEngineOptions::{blob_file_size_bytes, sync_wal}`.
  - Wire `~Impl()`, `DataCfAndNameForKey`, `CfHandleById`, `PrefixLenForCf`, `AppendFrom::ReplayHandler::IsUdtCf`, `Open` 4-CF `ts_low` harmonization, `AdvanceFullHistoryTsLow`, `CompactData` & `CompactKeyRanges` (forced BlobDB GC `kForce` / cutoff `1.0`, non-empty `start` guard), `GetStorageStats`, `RocksEngineTestAccess`, `AllocateBlobId()` race-free CAS + `cf_sys["blob_id:next_lease"]` lease allocator, `GetBlobAtTimestamp`, `MultiGetBlobsAtTimestamp`.
- **Unit tests**: `tests/unit/toast_storage_test.cpp` (register in `rocksql_storage_txn_tests`): `ToastCodec`, `RowCodec` v2/toast round-trip & evolution, `RocksEngine` `cf_blob` UDT + `AppendFrom` + pre-Stage-5 reopen + `AllocateBlobId` crash-restart monotonicity + forced BlobDB GC compaction.

## Task 2: Transaction Layer (`TxnToastResolver`, `GetBlob`/`MultiGetBlobs`, `StageAndValidateTxnWrites`, `TxnDdlJournal`)
**Commit message**: `feat(txn): add transaction blob reads, commit routing, and DDL drop prefix tracking`
- **`src/txn/txn.hpp` & `src/txn/txn.cpp`**:
  - Add `Transaction::GetBlob`, `Transaction::MultiGetBlobs` (`bool include_statement = false`), `Transaction::storage_access()`, and `TxnToastResolver` (implementing `ToastResolver`).
  - Ensure `0x04` reads NEVER call `SsiManager::OnReadPoint`.
- **`src/txn/txn_ddl_journal.hpp`**:
  - Extend `DroppedDataPrefix` & `IsKeyDropped` so `RecordDroppedTableDataPrefix(storage_id)` matches `[0x04][storage_id]` and add `RecordDroppedBlobColumnPrefix(storage_id, col_id)` matching `[0x04][storage_id][col_id]` (with full savepoint unwind).
- **`src/txn/txn_commit_pipeline.cpp`**:
  - Fast-path `KeyCodec::IsBlobKey(logical_key)` in `StageAndValidateTxnWrites`: honor `ddl_journal->IsKeyDropped`, stage via `batch->PutUdt(logical_key, candidate_ts, entry.value)` / `batch->DeleteUdt`, bypass FCW, `SsiManager`, `TableWriteTsTracker`, `AutoAnalyze`, and `ChangeStream`.
- **Unit tests**: Extend `tests/unit/toast_storage_test.cpp` with RYOW (`include_statement=false` vs `true`), `SAVEPOINT` rollback, MVCC snapshot isolation across blob `Put`/`Delete`, `TxnDdlJournal` `0x04` filtering, chunked large txn commit, and SSI non-interference.

## Task 3: Catalog Reloptions & O(1) DDL Reclamation
**Commit message**: `feat(catalog): add TOAST storage reloptions and O(1) DDL blob reclamation`
- **`src/catalog/proto/catalog.proto`, `src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.cpp`, `src/catalog/pg_live_catalog_tables.cpp`**:
  - Add `ToastStorageOptions` (`toast_threshold`, `compression`), `TableCatalogEntry::HasToastEligibleColumn()`, protobuf persistence, `pg_class.reloptions` surfacing, and `RowCodec::kMaxSchemaVersion` validation in `DeserializeTableProto`.
- **`src/binder/bind_ddl_alter.cpp`, `src/catalog/catalog_ddl_table.cpp`, `src/catalog/catalog_ddl_commit.cpp`**:
  - Parse/validate `toast_threshold` & `toast_compression` in `Binder::BindTableStorageOptions`.
  - Generalize `TableDiffersOnlyInColumnarReplica` -> `TableDiffersOnlyInOnlineReloptions`.
  - Append `[EncodeBlobTablePrefix(storage_id), upper)` in `AppendTableAndIndexDeleteRanges`.
- **`src/ddl/alter_table_internal.hpp`, `alter_table_columns.cpp`, `alter_table_executor.cpp`, `alter_table_helpers.cpp`, `alter_table_rewrite.cpp`**:
  - Update `NextRewriteSchemaVersion` and `alter_table_columns.cpp` to cap/wrap at `RowCodec::kMaxSchemaVersion`.
  - Update `HandleSetOrResetRelOptions` to handle pure `toast_*` online updates cleanly (including inside explicit txns, without disrupting `columnar_replica`).
  - O(1) `ALTER TABLE DROP COLUMN`: enqueue `[EncodeBlobColumnPrefix(storage_id, dropped_col_id), upper)` into `DeferredDropQueue` + `RecordDroppedBlobColumnPrefix`.
  - Wire `TxnToastResolver` + `ToastRowEncoder` across `AlterTableRewrite` (`StreamRewriteNonPkTable`, `StreamRewritePkChangingTable` Stage 1 & 2) and all 4 DDL validation `DecodeTableRow` sites (`alter_table_columns.cpp:565`, `alter_table_executor.cpp:608`, `alter_table_helpers.cpp:638`, `alter_table_rewrite.cpp:98`).

## Task 4: Read Path, Batched Late-Materialization Detoasting & Telemetry
**Commit message**: `feat(execution): add batched MultiGet detoasting and EXPLAIN BUFFERS toast telemetry`
- **`src/plan/physical_plan.hpp` & `src/plan/explain.cpp` & `src/execution/pipeline.hpp`**:
  - Add `toast_fetches` and `toast_bytes_read` to `OperatorTelemetry` + `PipelineTelemetryTable::RecordToastStats` + `EXPLAIN (ANALYZE, BUFFERS)` formatting.
  - Add `std::vector<uint8_t> skip_detoast_columns;` to `PhysicalSeqScanNode`, `PhysicalIndexScanNode`, `PhysicalMultiIndexScanNode`, `PhysicalGinIndexScanNode`.
- **`src/catalog/table_row_codec.hpp` & `src/execution/tuple_utils.{hpp,cpp}`**:
  - Extend `DecodeTableRow`, `DecodeFullTableRow`, `ForEachTableRowCell` with optional `const ToastResolver*`.
  - Implement `DecodeLiveRowBatchColumnsToChunk` (deduplicated sorted `MultiGetBlobs` + `skip_detoast_columns` + telemetry recording).
- **`src/execution/scan/row_store_scan_session.{hpp,cpp}`, `src/execution/operators/{seq_scan,index_scan,index_scan_bounds,multi_index_scan,gin_index_scan,lock_rows}.cpp`, `epq_helpers.hpp`, `src/execution/point_executor.cpp`, `src/execution/sidecar_scan_helper.{hpp,cpp}`, `src/ddl/index_backfill.cpp`, `src/catalog/catalog_ddl_index_seq.cpp`, `src/execution/stats/stats_analyzer.cpp`**:
  - Wire `TxnToastResolver` / `SnapshotToastResolver(std::max(commit_ts, read_ts))` and `DecodeLiveRowBatchColumnsToChunk` across all scan, point-lookup, EPQ (`CheckPostLockRow` returning `fresh_raw_row`), backfill, and `ANALYZE` paths.

## Task 5: Zero-Amplification DML (`Insert`/`Update`/`Delete`/`FkEnforcer`) & PAX / Sidecar Integration
**Commit message**: `feat(execution): add zero-amplification TOAST DML and PAX/sidecar detoasting`
- **`src/optimizer/physical/physical_dml_lowering.cpp` & `src/optimizer/point_planner.cpp`**:
  - Compute `skip_detoast_columns` strictly for the target table scan (`upd.table_index`) across both general `UPDATE` and `BuildPointUpdatePhysicalPlan`.
- **`src/execution/operators/insert.cpp`, `update.cpp`, `update_plan_buffer.cpp`, `delete.cpp`, `src/execution/fk_enforcer.cpp`**:
  - `PhysicalInsert` (+ `ON CONFLICT` using `fresh_raw_row` & `SnapshotToastResolver` for post-snapshot checks).
  - `PhysicalUpdate` (gate unboxed fast path, verbatim pointer passthrough from `old_raw_row`, `kAbsentSlot` default encoding, `NOT NULL` validation from `old_raw_row`, `UpdatePlanBuffer` `include_statement=false` for `old_encoded_row` and `include_statement=true` for `new_encoded_row`).
  - `PhysicalDelete` (compact `old_raw_row` pointer extraction + tombstones with 0 `cf_blob` reads).
  - `FkEnforcer` (cascade delete blob tombstones, cascade update `ToastRowEncoder`, visibility-correct `include_statement` / post-snapshot `SnapshotToastResolver`).
- **`src/columnar/{columnar_replica,delta_store,columnar_scan_session,pax_encoder}.{hpp,cpp}`, `src/vector_index/`, `src/text_index/`, `src/graph_index/`**:
  - Thread `StorageAccess*` + per-`DeltaVersion::commit_ts` into `FlushDeltaLocked` / `FlushToPaxSegment` (with `FullHistoryTsLow` escape-valve handling) and `PaxEncoder` mini-block byte cap.
  - Thread `StorageAccess*` + `commit_ts` into `VectorIndex`, `TextIndex`, `GraphIndex` `ApplySingleEvent` and `ReplayDeltaTailIntoDeltaStore` with clean `RESYNC_REQUIRED` fallback on GC history gap.
- **`src/server/database.cpp`**: Forward `cfg.blob_file_size_bytes` and `cfg.sync_wal` into `RocksEngineOptions`.

## Task 6: Integration Tests, `SIGKILL` Recovery, Live Wire E2E, Verification & `pro` Code Review
**Commit message**: `test(storage): add TOAST storage integration, SIGKILL recovery, E2E suite, and docs`
- Create `tests/integration/toast_storage_test.cpp` (register in `CMakeLists.txt`), `tests/e2e/test_toast_storage.py`, update `docs/query/sql-reference.md` and `docs/storage/` docs if relevant.
- Run full verification matrix: Release build (0 `src/` warnings), full CTest (100% PASS), live wire E2E, ASan+UBSan, `python3 scripts/check_layer_deps.py`.
- Run independent whole-branch `pro` code review (`5ce9b89..HEAD`), fix all genuine Critical/Important issues via TDD, re-verify, and deliver final Chinese report with clickable `file://` links.
