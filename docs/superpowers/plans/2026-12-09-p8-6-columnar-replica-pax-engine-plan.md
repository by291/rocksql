# Stage 8.6 Implementation Plan: Vectorized `TableScanSession` Boundary & Native PAX Per-Table Columnar Replica (`rocksql_columnar`)

**Design Spec:** [2026-12-09-p8-6-columnar-replica-pax-engine-design.md](../specs/2026-12-09-p8-6-columnar-replica-pax-engine-design.md)  
**Roadmap Reference:** [2026-12-08-phase8-htap-dual-engine-roadmap.md](../specs/2026-12-08-phase8-htap-dual-engine-roadmap.md) (Stage 8.6)  
**Execution Strategy:** `subagent-driven-development` on `main` (fresh implementer subagent + fresh `Model: "pro"` code reviewer per task, followed by whole-branch review and multi-sanitizer + E2E verification).

---

## Global Engineering & Style Constraints (Mandatory for Every Task)

1. **Zero Unnecessary Dual / Parallel Mechanisms**: Delete exclusive `TableCatalogEntry::storage_format` outright; unify `table_epochs` (`TableEpochPair`) into ONE map; use `ForEachRawDataDeltaInRange` callback instead of a second iterator hierarchy; move (not copy) RowStore scan logic from `seq_scan.cpp` into `RowStoreScanSession`; reuse `ChangeStream`, `CooperativeScheduler`, `RootMemoryPool` (`COLUMNAR_CACHE`), `DeferredDropQueue`, `EngineTelemetryProvider`, and `PhysicalSeqScanNode`.
2. **Strictly Acyclic 15-Library CMake DAG (`0` SCCs)**: `rocksql_columnar` links `PUBLIC rocksql_catalog, rocksql_runtime` and `PRIVATE protobuf::libprotobuf, lz4::lz4, zstd::libzstd` (+ `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT`), with ZERO upward deps on `parser`, `binder`, `planner`, `optimizer`, `physical_plan`, `execution`, `ddl`, `server`, `<rocksdb/...>`, or `<asio/...>`. Verify `python3 scripts/check_layer_deps.py` after every task.
3. **Code Style**: Generous logical blank lines separating phases/guards/blocks; thorough doc comments on new/changed types and methods; explanatory inline comments on concurrency/MVCC/encoding invariants.
4. **Clean Codebase Naming & Grouped Semantic Commits**:
   - Small, logical, grouped conventional commits directly on `main` (never accumulate mega-batches; do NOT push to remote).
   - **NEVER** include roadmap labels (`phase8`, `p8-6`, `Stage 8.6`, `wave*`, `D6`) in C++ source comments, identifiers, test names, `scripts/check_layer_deps.py`, or git commit subjects.
5. **Build & Test Discipline**:
   - `cmake --build build` with **0 warnings** under `-Wall -Wextra -Wpedantic`.
   - Run targeted unit/integration tests before committing every group.
   - Note: `ASAN_OPTIONS=detect_container_overflow=0` is required when executing `build-asan` binaries against vcpkg prebuilt `librocksdb.a`.

---

## Task Checklist

- [x] **Task 1**: Catalog `ColumnarReplicaSpec`, Unified `TableEpochPair`, `DeferredDropQueue` Columnar Reclaim, Storage `ForEachRawDataDeltaInRange` & Txn Hooks
- [x] **Task 2**: 15th CMake Library `rocksql_columnar`, `TableScanSession`, Native PAX Codec & Segment Writer/Reader
- [x] **Task 3**: `SegmentDeleteMap`, `DeltaStore`, Atomic `ColumnarManifest`, `ColumnarManager`, `ReplicaSyncWorker`, `ColumnarScanSession`, Zero-WAL Recovery & Compactor
- [x] **Task 4**: PostgreSQL-Native Manual DDL (`CREATE TABLE ... WITH (...)`, `ALTER TABLE SET/RESET (...)`) & Full Schema Evolution / Rewrite / `TRUNCATE` / `DROP` Wiring
- [x] **Task 5**: `RowStoreScanSession`, Unified `PhysicalSeqScan`, Dual-Path `PhysicalOptimizer` / DPhyp Routing, `enable_columnar_scan` GUC & `EXPLAIN` Observability
- [x] **Task 6**: Differential MVCC/RYOW/DDL Parity Suite, `SIGKILL` Columnar Crash-Recovery Scenario, Wide-Table HTAP Benchmark Gate & Live Wire E2E Suite
- [x] **Task 7**: Final Whole-Branch Review, Multi-Sanitizer Verification (`build`/`build-asan`/`build-tsan`), Full CTest + E2E Gate & Spec/Plan/Roadmap Closure

---

## Task 1: Catalog `ColumnarReplicaSpec`, Unified `TableEpochPair`, `DeferredDropQueue` Columnar Reclaim, Storage `ForEachRawDataDeltaInRange` & Txn Hooks

### Goal
Replace exclusive `TableCatalogEntry::storage_format` with `std::optional<ColumnarReplicaSpec>`, unify schema & replica epochs into ONE `TableEpochPair` map with `PlanCacheManager` validation, extend `DeferredDropQueue` for crash-safe columnar directory drops, add RocksDB UDT delta callback `ForEachRawDataDeltaInRange`, and expose `Transaction::HasCommittedDataWrites` / `NewCommittedDataIterator` + `suppress_change_capture_tids`.

### Primary Files
- `src/catalog/proto/catalog.proto` (reserve tag `18` `storage_format`; add `ColumnarReplicaStatePb`, `ColumnarCompressionPb`, `ColumnarReplicaSpecPb` tag `21` on `TableCatalogEntryPb`; add `repeated uint64 columnar_replica_ids = 4` on `DeferredDropEntryPb`)
- `src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.cpp` (`ColumnarReplicaSpec`, `HasReadyColumnarReplica()`, remove `TableCatalogEntry::storage_format`)
- `src/catalog/catalog_store.{hpp,cpp}`, `src/catalog/catalog.{hpp,cpp}`, `src/catalog/catalog_view.{hpp,cpp}` (`TableEpochPair { schema_epoch, replica_epoch }` in single `table_epochs` map, `GetTableReplicaEpoch()`, `AllocateColumnarReplicaId()`, per-table `schema_mutated` vs `replica_only` tracking in `TxnDdlJournal`)
- `src/catalog/deferred_drop_queue.{hpp,cpp}` (`columnar_replica_ids`, post-commit reclaim callback, safe empty-`data_delete_ranges` handling, skip `NotifyDataRangeDeleted()` when no KV ranges dropped)
- `src/server/plan_cache_manager.{hpp,cpp}` (`TableEpochDep::replica_epoch` populated & validated in `ValidateDependencies`)
- `src/server/database.cpp` (reclaim deferred drops with `oldest_active_read_ts`)
- `src/storage/storage_access.hpp`, `src/storage/rocks_engine.{hpp,cpp}` (`ForEachRawDataDeltaInRange(start, end, min_ts, max_ts, cb)` using `iter_start_ts` + `<rocksdb/utilities/types_util.h>` `rocksdb::ParseEntry`, newest entry per distinct `logical_key`)
- `src/txn/txn.{hpp,cpp}`, `src/txn/txn_manager.cpp` (`HasCommittedDataWrites()` checking `live_committed_count_ > committed_meta_write_count_`, `NewCommittedDataIterator(start_key, end_key)` over `committed_mem_` + `committed_spill_`; derive `suppress_change_capture_tids` alongside `suppress_auto_analyze_tids` for `eff.mark_rewritten`)
- Existing callers/tests updated cleanly: `src/planner/explain.cpp`, `src/optimizer/cost_model_logical.cpp`, `src/optimizer/cost_model_physical.cpp`, `tests/unit/catalog_test.cpp`, `tests/unit/physical_opt_stream_agg_test.cpp`, `tests/unit/stats_cost_test.cpp`, `tests/unit/storage_codec_test.cpp`, `tests/unit/txn_mvcc_test.cpp`

### Verification & Commits
- Unit tests for `ColumnarReplicaSpec` protobuf round-trip, `TableEpochPair` isolation (`replica_only` invalidates `PlanCache` without bumping `schema_epoch` or tripping `CheckTableWriteCompatible`), `DeferredDropQueue` columnar-only drop reclamation, `ForEachRawDataDeltaInRange` newest-version put & tombstone filtering across multiple UDT versions, and `Transaction::HasCommittedDataWrites` / `NewCommittedDataIterator` (including spilled buffer & `0x03`-only DDL false-positive guard).
- 2–3 clean semantic commits on `main`, `cmake --build build` (0 warnings), `python3 scripts/check_layer_deps.py` PASS.

---

## Task 2: 15th CMake Library `rocksql_columnar`, `TableScanSession`, Native PAX Codec & Segment Writer/Reader

### Goal
Stand up the 15th strictly acyclic library `rocksql_columnar` with zero new third-party dependencies, define the format-agnostic vectorized `TableScanSession` contract, and implement the native `.pax` segment format with 64K RowGroups, 4K Mini-Blocks, adaptive encodings, ZoneMaps, checksums, and O(1) Mini-Block Late Materialization.

### Primary Files
- `CMakeLists.txt` (add `rocksql_columnar` with generated `columnar.proto`, `PUBLIC rocksql_catalog, rocksql_runtime`, `PRIVATE protobuf::libprotobuf, lz4::lz4, zstd::libzstd`, `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT`; link `PUBLIC rocksql_columnar` into `rocksql_execution`)
- `scripts/check_layer_deps.py` (add `"columnar"` to `DOMAIN_MODULES` & `rocksql_storage_txn_tests` forbidden list; Rule 2g `PROTOBUF_CPP_ALLOWLIST` for `columnar/{pax_codec,columnar_manifest}.cpp`; Rule 3c enforcing `src/columnar/` isolation, zero `TableCatalogEntry::storage_format`, and `0` SCCs)
- `src/columnar/proto/columnar.proto` (`ColumnZoneMapPb`, `MiniBlockMetaPb`, `ColumnChunkMetaPb`, `RowGroupMetaPb`, `PaxSegmentFooterPb`, `ColumnarManifestPb`)
- `src/columnar/table_scan_session.hpp` (`ScanPredOp`, `PushedColumnPredicate`, `PushedRuntimeFilter`, `TableScanRequest`, `TableScanTelemetry`, `TableScanSession`)
- `src/columnar/pax_format.hpp`, `src/columnar/pax_codec.{hpp,cpp}` (`RLE`, `DICTIONARY` with `std::bit_cast<uint64_t>` for `FLOAT8`, `FOR_BITPACK`, `DELTA_BITPACK`, `PLAIN`, validity bitmaps, `ZSTD`/`LZ4`/`NONE` outer compression, `XXH3-64` checksums, Protobuf footer encode/decode, ZoneMap 128B cap + exact `IS_NULL`/`NE` pruning)
- `src/columnar/pax_segment_writer.{hpp,cpp}`, `src/columnar/pax_segment_reader.{hpp,cpp}` (write 64K RowGroups / 4K Mini-Blocks storing `_pk_bytes`, `_commit_ts`, and ALL columns in `table.columns` including keyless `_rowid`; direct `Vector` decode with `SelectionVector` Mini-Block Late Materialization & `missing_default_value` synthesis for post-`ADD COLUMN` evolution; `RootMemoryPool::ForceReserve/Release(..., COLUMNAR_CACHE)`)
- Tests: `tests/unit/columnar_pax_test.cpp` (registered in `rocksql_engine_unit_tests`)

### Verification & Commits
- Thorough unit tests covering all 15 PG types + NULLs + `-0.0`/`+0.0`/`NaN` + keyless `_rowid` across all 5 encodings × 3 compression modes, ZoneMap pruning (`EQ`/`NE`/`LT`/`LE`/`GT`/`GE`/`BETWEEN`/`IN_LIST`/`IS_NULL`/`IS_NOT_NULL` + >128B cap), Mini-Block Late Materialization verifying wide columns are skipped, `ADD COLUMN`/`DROP COLUMN` schema evolution read parity, corrupt checksum rejection, and `RootMemoryPool` `COLUMNAR_CACHE` returning to `0` on close.
- 2–3 clean semantic commits on `main`, `cmake --build build` (0 warnings), `python3 scripts/check_layer_deps.py` PASS.

---

## Task 3: `SegmentDeleteMap`, `DeltaStore`, Atomic `ColumnarManifest`, `ColumnarManager`, `ReplicaSyncWorker`, `ColumnarScanSession`, Zero-WAL Recovery & Compactor

### Goal
Build the live transactional columnar replica runtime: timestamped per-segment delete maps, evolution-aware `DeltaStore`, atomic `manifest.pb`, cooperative `ReplicaSyncWorker` over `ChangeStream`, strong `read_ts` `ColumnarScanSession` (with SSI range lock, RYOW overlay, and fallback signal), Zero-WAL startup recovery via `ForEachRawDataDeltaInRange`, background Compactor, and `pg_catalog.rocksql_columnar_replicas`.

### Primary Files
- `src/columnar/segment_delete_map.{hpp,cpp}` (`.del` binary persistence + `XXH3-64` trailer, lazy PK hash lookup, MVCC `commit_ts <= read_ts && (not deleted || del_ts > read_ts)`)
- `src/columnar/delta_store.{hpp,cpp}` (per-PK `commit_ts`-ordered version chains, evolution-aware `TableRowCodec` decode across mixed `schema_version` payloads, `delta_override_pks`, `RootMemoryPool` `COLUMNAR_CACHE` tracking)
- `src/columnar/columnar_manifest.{hpp,cpp}` (atomic `write .tmp -> fsync -> rename -> dir fsync` `manifest.pb`)
- `src/columnar/columnar_replica.{hpp,cpp}`, `src/columnar/columnar_manager.{hpp,cpp}` (replica registry, cooperative `ReplicaSyncWorker` on `CooperativeScheduler` consuming `ChangeStream` `PUT`/`DELETE`/`TRUNCATE`/`RESYNC_REQUIRED`, `OnReplicaCommitted()` post-leader-release Dekker-fenced snapshot build, `RecoverOnOpen()` orphan cleanup + `ForEachRawDataDeltaInRange` `(applied_ts, recovered_ts]` tail replay or full rebuild, `ReclaimRetiredReplicaDir()`, cooperative `L2_OLAP` Compactor purging `deleted_at_ts <= safe_gc_ts`, `FlushAllReplicas()`, `MinDurableAppliedTs()`)
- `src/columnar/columnar_scan_session.{hpp,cpp}` (mandatory `RecordStorageTableMapping` + `RecordSsiReadRange`, bounded catch-up wait + `NeedsRowStoreFallback()`, spill-aware Halloween-safe RYOW overlay via `NewCommittedDataIterator`, parallel lock-free RowGroup morsel dispatch, ZoneMap + RF pruning, 4K Mini-Block Late Materialization, zero-col `COUNT(*)` live count)
- `src/common/engine_telemetry.hpp`, `src/catalog/pg_catalog/live_tables.cpp` (`ColumnarReplicaTelemetryRow`, 18-column `pg_catalog.rocksql_columnar_replicas`)
- `src/execution/exec_context.hpp` (`EngineServices::columnar_manager`), `src/ddl/ddl_context.hpp` (`DdlContext::columnar_manager` / `txn_mgr`), `src/server/database.{hpp,cpp}` (wire `ColumnarManager`, `RecoverOnOpen()`, `DeferredDropQueue` callback, `MvccGc` bounded watermark coordination, `RunVacuumBody()` compaction, `~Database()` clean flush & shutdown before `ChangeStream::Close()`)
- Tests: `tests/unit/columnar_manager_test.cpp`

### Verification & Commits
- Unit tests verifying timestamped delete visibility across concurrent `REPEATABLE READ` snapshots, `DeltaStore` mixed-evolution flush/read, `ChangeStream` live catch-up & `RESYNC_REQUIRED` full resync, Zero-WAL reopen recovery replaying `(applied_ts, recovered_ts]` puts + tombstones, Compactor reclaiming `deleted_at_ts <= safe_gc_ts` while keeping newer deletes intact, and `pg_catalog.rocksql_columnar_replicas`.
- 2–3 clean semantic commits on `main`, `cmake --build build` (0 warnings), `python3 scripts/check_layer_deps.py` PASS.

---

## Task 4: PostgreSQL-Native Manual DDL (`CREATE TABLE ... WITH (...)`, `ALTER TABLE SET/RESET (...)`) & Full Schema Evolution / Rewrite / `TRUNCATE` / `DROP` Wiring

### Goal
Wire standard PostgreSQL `CREATE TABLE ... WITH (columnar_replica = on, ...)` and `ALTER TABLE ... SET/RESET (columnar_replica ...)` end-to-end with non-blocking `SHARE_UPDATE_EXCLUSIVE` online backfill, zero aborts on concurrent `REPEATABLE READ` OLTP writers, and seamless integration across every DDL mutation (`ADD/DROP COLUMN`, all 5 full-table rewrite paths, `TRUNCATE`, `DROP`, rollback).

### Primary Files
- `src/parser/ast.hpp`, `src/parser/ast_format.cpp`, `src/parser/parse_ddl.cpp` (`TableStorageOptions`, `AlterTableActionKind::{SET_RELOPTIONS, RESET_RELOPTIONS}`, `CreateStmt.options`, `AT_SetRelOptions` / `AT_ResetRelOptions` handling all `DefElem.arg` node types)
- `src/binder/bind_ddl.cpp`, `src/binder/bound_stmt.hpp` (validate `columnar_replica`, `columnar_compression`, `columnar_row_group_rows` `[1024, 1048576]`, reject unknown options with `22023`)
- `src/server/mdl_extractor.cpp`, `src/server/metadata_lock_planner.cpp` (`SHARE_UPDATE_EXCLUSIVE` for pure `SET_RELOPTIONS`/`RESET_RELOPTIONS`, `ACCESS_EXCLUSIVE` if mixed with schema-altering actions)
- `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_executor.cpp`, `src/catalog/catalog_store.cpp` (`CREATE TABLE WITH (...)`, reject `ALTER TABLE SET/RESET (columnar_replica ...)` inside explicit txn block `25001`, online non-blocking backfill opening fresh `REPEATABLE_READ READ_ONLY` txn strictly after `change_stream_->Subscribe({tid})` + `ForEachRawDataDeltaInRange` fallback on `RESYNC_REQUIRED`, clean staging dir cleanup on abort, disable -> `DeferredDropQueue`, wire all 5 `PrepareFullRewriteCatalogAndFlags` callers + `TRUNCATE TABLE` + `DROP TABLE` with `suppress_change_capture_tids` + `OnReplicaCommitted()`)
- Tests: `tests/integration/transactional_ddl_test.cpp` (or dedicated columnar DDL tests in `columnar_replica_integration_test.cpp`)

### Verification & Commits
- Integration tests verifying `CREATE TABLE WITH (columnar_replica = on)` (autocommit & multi-statement `BEGIN; CREATE; INSERT; COMMIT;`), `ALTER TABLE SET/RESET (columnar_replica ...)` online backfill under concurrent `REPEATABLE READ` OLTP writes (zero `40001`!), invalid option rejection (`22023`) & in-txn rejection (`25001`), rollback cleanup of staging dirs, and all DDL lifecycle transitions (`ADD/DROP COLUMN`, `ALTER COLUMN TYPE`, `ADD/DROP PK`, `TRUNCATE`, `DROP`).
- 2 clean semantic commits on `main`, `cmake --build build` (0 warnings), `python3 scripts/check_layer_deps.py` PASS.

---

## Task 5: `RowStoreScanSession`, Unified `PhysicalSeqScan`, Dual-Path `PhysicalOptimizer` / DPhyp Routing, `enable_columnar_scan` GUC & `EXPLAIN` Observability

### Goal
Refactor `PhysicalSeqScan` onto the unified `TableScanSession` boundary (`RowStoreScanSession` in `src/execution/` + `ColumnarScanSession` in `src/columnar/`), fix `DeriveSeqScanProperties`, move `PruneColumnsInPlan` before DPhyp, wire dual-path `ROW_ROCKSDB` vs `COLUMNAR_PAX` costing & routing with `enable_columnar_scan` GUC and `LowerContext::force_row_store`, and surface rich columnar telemetry in `EXPLAIN (ANALYZE, BUFFERS)`.

### Primary Files
- `src/execution/row_store_scan_session.{hpp,cpp}` (move `PhysicalSeqScan`'s RocksDB scan, Mode A `DynamicRangeQueue`, Mode B morsels, and upgraded two-stage late materialization behind `TableScanSession`)
- `src/execution/operators/scan_operators.hpp`, `src/execution/operators/seq_scan.cpp`, `src/execution/pipeline_builder_scans.cpp`, `src/execution/pipeline.hpp` (format-agnostic `PhysicalSeqScan` coordinating `ColumnarScanSession` -> `RowStoreScanSession` fallback, `PushedColumnPredicate` + `PushedRuntimeFilter` extraction, relax `IsFilterSafeForSeqScanFusion` for `COLUMNAR_PAX`, propagate `scan.scan_format`, columnar `OperatorTelemetry` / `PipelineTelemetryTable` counters)
- `src/planner/physical_plan.hpp`, `src/planner/explain.cpp` (`PhysicalSeqScanNode::{scan_format, estimated_zonemap_skip_ratio}`, columnar `OperatorTelemetry` fields, `ColumnarScan on <table> [columnar_replica]` + ZoneMap/RF/Mini-Block/pax_bytes rendering)
- `src/optimizer/optimizer_context.hpp`, `src/server/guc_registry.cpp`, `src/server/plan_cache_manager.cpp` (`OptimizerToggles::enable_columnar_scan`, `MakeOptToggleBoolGuc`, hash `scan_format` in `ComputePhysicalPlanShapeHash`)
- `src/optimizer/physical_properties.cpp` (`DeriveSeqScanProperties(get, scan_format)` — PK order strictly for `ROW_ROCKSDB`)
- `src/optimizer/optimizer.cpp` (`PruneColumnsInPlan` before `ReorderJoinsInPlan` + post-reorder cleanup; verify `leaf.bindings.empty()` safety)
- `src/optimizer/physical_lowering_helpers.hpp`, `src/optimizer/physical_optimizer.cpp`, `src/optimizer/cost_model_logical.cpp`, `src/optimizer/cost_model_physical.cpp`, `src/optimizer/join_hypergraph.cpp`, `src/optimizer/join_order.cpp` (`LowerContext::force_row_store` for `LOCK_ROWS`/`UPDATE`/`DELETE`; Candidate 1a vs 1b competition strictly BEFORE line-384 fast-exit in `LowerGetLeaf()` via `ComputeEffectiveOrderedCost` + `!enable_seqscan` disable cost; `EstimatePhysicalNode(SEQ_SCAN)` / `EstimateLogicalPlan(GET)` / DPhyp `SeedLeaves()` dual-path costing)
- `scripts/check_layer_deps.py` (enable Rule 3c zero-decode-in-`seq_scan.cpp` assertion)
- Tests: `tests/unit/optimizer_test.cpp`, `tests/unit/stats_cost_test.cpp`

### Verification & Commits
- Unit tests verifying `PruneColumnsInPlan` before DPhyp (including 0-col cross-join/EXISTS leaf), `DeriveSeqScanProperties` emitting PK order ONLY for `ROW_ROCKSDB`, wide-table AP scans choosing `ColumnarScan` while PK point lookups & `ORDER BY pk LIMIT 10` & `UPDATE`/`DELETE`/`FOR UPDATE` stay on RowStore/IndexScan, `SET enable_columnar_scan = off` invalidating cached plans and routing to RowStore, and `EXPLAIN (ANALYZE, BUFFERS)` columnar telemetry.
- 2–3 clean semantic commits on `main`, `cmake --build build` (0 warnings), `python3 scripts/check_layer_deps.py` PASS.

---

## Task 6: Differential MVCC/RYOW/DDL Parity Suite, `SIGKILL` Columnar Crash-Recovery Scenario, Wide-Table HTAP Benchmark Gate & Live Wire E2E Suite

### Goal
Prove production-grade correctness, crash durability, and empirical HTAP performance across all isolation levels, schema evolutions, unclean `SIGKILL` crashes, wide-table concurrent OLTP+OLAP benchmarks, and live PostgreSQL wire protocol E2E tests.

### Primary Files
- `tests/integration/columnar_replica_integration_test.cpp` (randomized SQL differential parity suite `enable_columnar_scan = on` vs `off` across `READ COMMITTED`, `REPEATABLE READ`, `SERIALIZABLE` write-skew detection, RYOW + savepoints + Halloween `INSERT INTO t SELECT * FROM t`, concurrent updates/deletes, `ADD/DROP COLUMN`, `ALTER COLUMN TYPE`, `TRUNCATE`, `DROP`, `RESYNC_REQUIRED`, Compaction, and `pg_catalog.rocksql_columnar_replicas`)
- `tests/integration/sigkill_crash_recovery_test.cpp` (7th real `fork()+execve()+SIGKILL` scenario killing live `rocksql-server` mid-OLTP writes + active columnar flush/compaction, proving zero data loss and exact RowStore-vs-ColumnarReplica parity after restart)
- `tests/integration/htap_columnar_benchmark_test.cpp` (50-column wide-table mixed HTAP benchmark gate: concurrent selective wide-table AP aggregation on `ColumnarScan` + OLTP PK reads/writes with `sync_wal = true`, asserting multi-fold AP speedup & `>5x` I/O reduction over RowStore `SeqScan` while preserving bounded OLTP P99 latency)
- `tests/e2e/test_columnar_replica.py` (live PG wire E2E covering `CREATE TABLE WITH (columnar_replica = on)`, `ALTER TABLE SET/RESET`, `EXPLAIN (ANALYZE, BUFFERS)`, `pg_catalog.rocksql_columnar_replicas`, `SET enable_columnar_scan = off/on` parity, and server restart recovery)
- `CMakeLists.txt` (register new integration test files in `rocksql_integration_tests`)

### Verification & Commits
- All new integration, `SIGKILL`, benchmark, and E2E tests PASS on `build` (`0` warnings) and `python3 scripts/check_layer_deps.py` PASS.
- 2 clean semantic commits on `main`.

---

## Task 7: Final Whole-Branch Review, Multi-Sanitizer Verification & Status Closure

### Goal
Run an independent `Model: "pro"` whole-branch review over all Stage 8.6 commits, fix any findings, prove 0 warnings + 0 SCCs + 100% pass across `build`, `build-asan`, `build-tsan`, and E2E pytest, and mark the Stage 8.6 Spec, Plan, and Master Phase 8 Roadmap complete.

### Verification Gate
1. `python3 scripts/check_layer_deps.py` PASS (`0` SCCs across all 15 libraries).
2. `cmake --build build`, `cmake --build build-asan`, `cmake --build build-tsan` — **0 warnings**.
3. `ctest --test-dir build --output-on-failure -E e2e` — **100% PASS**.
4. Targeted Stage 8.6 + `sigkill_crash_recovery` suites on `build-asan` (`ASAN_OPTIONS=detect_container_overflow=0`) and `build-tsan` — **100% PASS, 0 leaks/races**.
5. `.venv/bin/pytest tests/e2e/ -v` — **100% PASS**.
6. Update Spec (`Status: Completed`), Plan (all `[x]`), and Roadmap Stage `8.6` (`[x] Complete`) and commit on `main`.
