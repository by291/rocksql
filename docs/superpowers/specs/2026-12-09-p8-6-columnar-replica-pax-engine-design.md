# Stage 8.6: Vectorized `TableScanSession` Boundary & Native PAX Per-Table Columnar Replica (`rocksql_columnar`)

**Status:** Completed  
**Date:** 2026-12-09  
**Roadmap Reference:** [Phase 8 HTAP Dual-Engine Roadmap](2026-12-08-phase8-htap-dual-engine-roadmap.md) (Stage 8.6)  
**Design Selection:** Approach `1A` (Explicit Manual PostgreSQL-Native DDL: `CREATE TABLE ... WITH (columnar_replica = on)` / `ALTER TABLE ... SET/RESET (columnar_replica ...)`) + Approach `2B` (Pure C++20 Lightweight Native PAX Columnar Engine `rocksql_columnar` — 15th strictly acyclic CMake library, zero new third-party dependencies, absorbing Vortex-style mini-block O(1) Late Materialization, lightweight encodings, ZoneMaps, timestamped `DeletionVector`, `DeltaStore`, atomic Protobuf Manifest, and Zero-WAL RocksDB UDT tail recovery).

---

## 1. Context, Codebase Audit & Guiding Principles

### 1.1 Verified Codebase Reality

Codebase inspection confirmed the exact touchpoints and legacy stubs to replace in Stage 8.6:

1. **Exclusive Either/Or `TableCatalogEntry::storage_format` Stub**:
   - `src/catalog/catalog_types.hpp:474` and `src/catalog/proto/catalog.proto:231` store a single `StorageFormat storage_format` (`ROW_ROCKSDB` vs `COLUMNAR_PAX`). Under dual-engine HTAP, a table NEVER replaces its transactional RocksDB row store — it keeps `cf_data` + `cf_index` as the authoritative primary store and optionally enables a per-table native PAX columnar replica (`std::optional<ColumnarReplicaSpec>`).
   - `src/optimizer/physical_properties.cpp:633-682` (`DeriveSeqScanProperties`) unconditionally emits PK ascending order whenever `!table.has_hidden_rowid && !table.pk_col_indices.empty()`, which is unsound for `COLUMNAR_PAX` scans (RowGroups are append/flush ordered, not PK-sorted).
   - `src/optimizer/optimizer.cpp:441-449` runs `ReorderJoinsInPlan` (DPhyp) BEFORE `PruneColumnsInPlan`, so DPhyp prices `LogicalGet` using all table columns instead of the query's pruned projection width.
   - `src/optimizer/physical_optimizer.cpp:337-396` (`LowerGetLeaf`) emits only a single `PhysicalSeqScanNode` rather than competing RowStore `SeqScan` vs ColumnarReplica `ColumnarScan` alongside `IndexScan`/`MultiIndexScan`.
2. **PostgreSQL Native `reloptions` Grammar Already in `libpg-query`**:
   - `src/parser/parse_ddl.cpp:771` already intercepts `CreateStmt.options` (`CREATE TABLE ... WITH (...)`), and `libpg-query` natively parses `ALTER TABLE t SET (key = val, ...)` (`AT_SetRelOptions`) and `ALTER TABLE t RESET (key, ...)` (`AT_ResetRelOptions`) with zero custom SQL grammar hacks.
3. **Existing Infrastructure Ready to Reuse (Zero New External Dependencies)**:
   - `vcpkg.json` already provides `lz4`, `zstd`, `protobuf`, `xxhash`, `unordered-dense`.
   - `rocksql_common` provides `MemoryPool` (already has a dedicated `ColumnarCache` bucket!), `CooperativeScheduler`, `Value`, `LogicalType`, `SessionActivity`, and `EngineTelemetryProvider`.
   - `rocksql_runtime` provides `DataChunk`, `Vector`, and `SelectionVector` covering all 15 PostgreSQL types (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `TEXT`, `BYTEA`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `JSONB`, `ARRAY`, `STRUCT`).
   - `rocksql_txn` provides Stage 8.4's zero-overhead bounded `ChangeStream` (`ChangeOp::{PUT, DELETE, TRUNCATE}`, `SubscriptionEpoch` Dekker fence, `RESYNC_REQUIRED` + `ResetCursorToLatest`).
   - `rocksql_catalog` provides `DeferredDropQueue`, `TableCatalogEntry::storage_id` / `storage_history`, `schema_version` / `schema_history`, and `EngineTelemetryProvider`-backed `pg_catalog` virtual views.

### 1.2 Guiding Principles

1. **Zero Parallel / Legacy Dual Paths**:
   - Delete exclusive `TableCatalogEntry::storage_format` outright (reserve tag `18` in `catalog.proto`).
   - Unify `PhysicalSeqScan` onto a single `TableScanSession` interface (`src/columnar/table_scan_session.hpp`): `ColumnarScanSession` lives in `rocksql_columnar` (strictly below `execution`), while `RowStoreScanSession` lives in `src/execution/row_store_scan_session.{hpp,cpp}` (where `DynamicRangeQueue`, `PhysicalExpr`, and `DecodeRowCellToVector` reside — zero `columnar -> execution` dependency cycles!). `PhysicalSeqScan` (`src/execution/operators/scan_operators.hpp` + `seq_scan.cpp`) coordinates both sessions and owns fallback from `ColumnarScanSession` to `RowStoreScanSession`.
   - Keep ONE `PhysicalSeqScanNode` with `StorageFormat scan_format` (zero duplicate scan plan/operator hierarchies).
2. **Strictly Acyclic 15-Library CMake DAG (`0` SCCs)**:
   - `rocksql_columnar` depends strictly on `PUBLIC rocksql_catalog`, `PUBLIC rocksql_runtime`, and `PRIVATE protobuf::libprotobuf`, `lz4::lz4`, `zstd::libzstd` (plus `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` matching `rocksql_catalog` for ASan/vcpkg ABI compatibility).
   - `rocksql_columnar` has **ZERO** dependencies on `parser`, `binder`, `planner`, `optimizer`, `physical_plan`, `execution`, `ddl`, `server`, or `<rocksdb/...>`.
   - `rocksql_execution` links `PUBLIC rocksql_columnar`; `rocksql_storage`, `rocksql_txn`, and `rocksql_catalog` remain 100% untouched in their downward dependency purity.
3. **Clean Codebase Naming & Style**: Generous logical blank lines, detailed doc/inline comments, small grouped semantic commits directly on `main`, and ZERO roadmap labels (`phase8`, `p8-6`, `Stage 8.6`, `wave*`, `D6`) in C++ source comments, identifiers, test names, `scripts/check_layer_deps.py`, or git commit subjects.

---

## 2. Subsystem 1: 15-Library DAG, Catalog Metadata & PostgreSQL-Native DDL (`1A`)

### 2.1 15-Library Acyclic CMake DAG & Firewall Rules (`CMakeLists.txt`, `scripts/check_layer_deps.py`)

```mermaid
flowchart TD
    COMMON["rocksql_common"]
    RUNTIME["rocksql_runtime"]
    FUNC["rocksql_function"]
    PARSER["rocksql_parser"]
    STORAGE["rocksql_storage (PRIVATE RocksDB)"]
    TXN["rocksql_txn"]
    CATALOG["rocksql_catalog (PRIVATE Protobuf)"]
    COLUMNAR["rocksql_columnar (PRIVATE Protobuf, LZ4, Zstd)"]
    PPLAN["rocksql_physical_plan"]
    EXEC["rocksql_execution"]
    BINDER["rocksql_binder"]
    PLANNER["rocksql_planner"]
    OPT["rocksql_optimizer"]
    DDL["rocksql_ddl"]
    SERVER["rocksql_server"]

    COMMON --> RUNTIME
    COMMON --> FUNC
    COMMON --> PARSER
    COMMON --> STORAGE
    STORAGE --> TXN
    TXN --> CATALOG
    CATALOG --> COLUMNAR
    RUNTIME --> COLUMNAR
    CATALOG --> PPLAN
    FUNC --> PPLAN
    PPLAN --> EXEC
    RUNTIME --> EXEC
    COLUMNAR --> EXEC
    CATALOG --> BINDER
    PARSER --> BINDER
    FUNC --> BINDER
    BINDER --> PLANNER
    PPLAN --> PLANNER
    PLANNER --> OPT
    OPT --> DDL
    EXEC --> DDL
    DDL --> SERVER
```

- Extend `scripts/check_layer_deps.py`:
  - Add `"columnar"` to `DOMAIN_MODULES` and to `rocksql_storage_txn_tests`'s forbidden module set.
  - **Rule 2g**: Add `columnar/pax_codec.cpp` and `columnar/columnar_manifest.cpp` to `PROTOBUF_CPP_ALLOWLIST` (strictly confining generated `columnar/proto/columnar.pb.h` and `<google/protobuf/...>` alongside `catalog/catalog_codec.cpp`).
  - **Rule 3c (Columnar Engine & `TableScanSession` Firewall)**:
    - Enforce `src/columnar/` has zero includes from `parser/`, `binder/`, `planner/`, `optimizer/`, `execution/`, `ddl/`, `server/`, `<rocksdb/...>`, or `<asio/...>`.
    - Enforce `src/execution/operators/seq_scan.cpp` contains zero direct `KeyCodec::Decode*` / `RowCodec::Decode*` row-decoding calls and consumes `TableScanSession` cleanly.
    - Enforce zero remaining `TableCatalogEntry::storage_format` references across `src/`.
    - Enforce `0` cross-module SCCs across all 15 libraries.

### 2.2 Per-Table `ColumnarReplicaSpec` Metadata (`src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`)

1. **Retire Exclusive `TableCatalogEntry::storage_format`**:
   - Remove `TableCatalogEntry::storage_format` from `catalog_types.hpp`.
   - In `src/catalog/proto/catalog.proto`, replace `uint32 storage_format = 18;` with `reserved 18; reserved "storage_format";` and add tag `21`:
     ```protobuf
     enum ColumnarReplicaStatePb {
       COLUMNAR_REPLICA_BACKFILLING = 0;
       COLUMNAR_REPLICA_READY = 1;
       COLUMNAR_REPLICA_DROPPING = 2;
     }

     enum ColumnarCompressionPb {
       COLUMNAR_COMPRESSION_ZSTD = 0;
       COLUMNAR_COMPRESSION_LZ4 = 1;
       COLUMNAR_COMPRESSION_NONE = 2;
     }

     message ColumnarReplicaSpecPb {
       uint64 replica_id = 1;
       ColumnarReplicaStatePb state = 2;
       uint32 row_group_target_rows = 3;
       ColumnarCompressionPb compression = 4;
       bool auto_managed = 5;
     }
     ```
   - On `TableCatalogEntry`:
     ```cpp
     struct ColumnarReplicaSpec {
       uint64_t replica_id = 0;
       ColumnarReplicaState state = ColumnarReplicaState::BACKFILLING;
       uint32_t row_group_target_rows = 65536;
       ColumnarCompression compression = ColumnarCompression::ZSTD;
       bool auto_managed = false;  // Always false in manual mode; reserved for future Auto-Advisor.
       bool operator==(const ColumnarReplicaSpec&) const = default;
     };
     ```
   - Add `std::optional<ColumnarReplicaSpec> columnar_replica;` and helper `bool HasReadyColumnarReplica() const noexcept`.
   - Add `uint64_t AllocateColumnarReplicaId()` in `Catalog` / `CatalogStore` (monotonic sequence persisted under `cf_sys["next_columnar_replica_id"]`, initialized safely above max `replica_id` found in catalog on `LoadFromDisk()`).
   - Keep `StorageFormat` (`ROW_ROCKSDB`, `COLUMNAR_PAX`) in `src/storage/storage_access.hpp` strictly as an **access-path / scan-format selector** (`StorageAccessPath::format`, `PhysicalSeqScanNode::scan_format`), NEVER as an exclusive table property!
   - **Single Unified `TableEpochPair` Map (`table_epochs`) Separating Schema vs. Replica Epochs**:
     - Consolidate `CatalogSnapshot::table_schema_epochs` into ONE map `ankerl::unordered_dense::map<uint32_t, TableEpochPair> table_epochs` where `struct TableEpochPair { uint64_t schema_epoch = 1; uint64_t replica_epoch = 1; };` (initialized to `{1u, 1u}` in `CatalogStore::LoadFromDisk()` and on table creation, exposed via `Catalog::GetTableSchemaEpoch(tid, viewer_txn)` and `Catalog::GetTableReplicaEpoch(tid, viewer_txn)` — ONE hash table, ONE lookup, zero parallel map maintenance!), and track per-table `schema_mutated` vs `replica_only` flags in `TxnDdlJournal` (so multi-action `ALTER TABLE` mixing `ADD COLUMN` + `SET (columnar_replica = on)` still bumps `schema_epoch`!).
     - Pure `SET_RELOPTIONS` / `RESET_RELOPTIONS` increments `replica_epoch` **WITHOUT** incrementing `schema_epoch`.
     - Add `uint64_t replica_epoch = 0;` to `TableEpochDep` (`src/server/plan_cache_manager.hpp:48-53`) and populate/validate it in `PlanCacheManager::BuildPlanDependencySet` & `ValidateDependencies` (`plan_cache_manager.cpp:514-517, 899-904`) so enabling/disabling a replica immediately invalidates cached plans **without** aborting concurrent in-flight `REPEATABLE READ` / `SERIALIZABLE` OLTP DML in `CatalogStore::CheckTableWriteCompatible` (`40001`) or hiding table statistics in `Catalog::IsTableStatsVisibleForTxn`!
   - **Crash-Safe Deferred Columnar Directory Drop (`DeferredDropQueue`)**:
     - Extend `DeferredDropEntryPb` (`src/catalog/proto/catalog.proto:372-376`) with `repeated uint64 columnar_replica_ids = 4;` (and allow `StageDeferredDrop` in `CatalogStore::ValidateStageAndCommitDdl` whenever `!columnar_replica_ids.empty()` even if `merged_drop_ranges.empty()` — e.g. `ALTER TABLE SET (columnar_replica = off)`!).
     - In `DeferredDropQueue::Reclaim(safe_gc_ts)` (`deferred_drop_queue.cpp:155-171`): do NOT short-circuit when `data_delete_ranges.empty()` if `columnar_replica_ids` are present; commit the `DeleteSys("gc_drop:<id>")` `WriteBatch` **first**, skip `NotifyDataRangeDeleted()` when `reclaimed_ranges.empty()`, and unlink `<data_dir>/columnar/r_<replica_id>/` strictly **after** the `WriteBatch` commits (crash-safe) via an injected callback wired from `Database::Open()` -> `ColumnarManager::ReclaimRetiredReplicaDir(replica_id)`! In `Database::RunVacuumBody()`, reclaim deferred drops using `oldest_active_read_ts` (not a columnar-lag-clamped watermark) so a slow columnar replica never blocks reclamation of unrelated dropped tables/replicas.

### 2.3 PostgreSQL-Native Manual DDL Surface (`src/parser/`, `src/binder/`, `src/ddl/`, `src/server/`)

Standard PostgreSQL `reloptions` syntax natively parsed by `libpg-query` (`PG_QUERY__ALTER_TABLE_TYPE__AT_SetRelOptions` / `AT_ResetRelOptions` and `CreateStmt.options`, handling all `DefElem.arg` node types `NODE_STRING`, `NODE_INTEGER`, `NODE_FLOAT`, `NODE_BOOLEAN`, `NODE_A_CONST`, and `arg == nullptr` on `RESET`):
Plumb `ColumnarManager*` into `EngineServices` (`src/execution/exec_context.hpp:122-130`) and `ddl::DdlContext` (`src/ddl/ddl_context.hpp:50`, alongside `TxnManager*`/`ChangeStream*` for online backfill).

1. **`CREATE TABLE t (...) WITH (columnar_replica = on [, columnar_compression = 'zstd'|'lz4'|'none'] [, columnar_row_group_rows = 65536])`**:
   - Parse `CreateStmt.options` into `ast::TableStorageOptions` (strictly validating known keys `columnar_replica`, `columnar_compression`, `columnar_row_group_rows` with bounds `[1024, 1048576]`; reject unknown options with `22023 INVALID_PARAMETER_VALUE`).
   - Stages `columnar_replica = {replica_id, state = READY, ...}` in `cf_meta`. On DDL commit (NEVER on rollback!), via `post_commit_mutation_cb_` strictly **after** `ReleaseOrHandoffLeader()` (zero commit-lock stall!), `ColumnarManager::OnReplicaCommitted(table)` calls `sub = change_stream_->Subscribe({tid})`, snapshots RocksDB `cf_data` at `build_ts = sub.attached_visible_ts()` (Dekker fence — zero missed writes between commit and subscribe, capturing 100% of same-transaction `INSERT`s for `BEGIN; CREATE TABLE ... WITH (columnar_replica = on); INSERT ...; COMMIT;`!), writes `.pax` + `manifest.pb` (`applied_ts = build_ts`), and activates the replica (while briefly building, `ColumnarScanSession` cleanly returns `NeedsRowStoreFallback()`).

2. **`ALTER TABLE t SET (columnar_replica = on | off [, columnar_compression = ...] [, columnar_row_group_rows = ...])` & `ALTER TABLE t RESET (columnar_replica [, ...])`**:
   - Add `AlterTableActionKind::SET_RELOPTIONS` and `AlterTableActionKind::RESET_RELOPTIONS` in `src/parser/ast.hpp` / `src/parser/parse_ddl.cpp`.
   - Update `src/server/mdl_extractor.cpp:363-373` (and `metadata_lock_planner.cpp`) so pure `SET_RELOPTIONS` / `RESET_RELOPTIONS` `ALTER_TABLE` statements acquire `RowLockMode::SHARE_UPDATE_EXCLUSIVE` (allowing concurrent OLTP reads & writes during backfill; upgrading to `ACCESS_EXCLUSIVE` if combined with any schema-altering action).
   - Reject `ALTER TABLE ... SET/RESET (columnar_replica ...)` inside an explicit multi-statement transaction block (`25001 ACTIVE_SQL_TRANSACTION`, matching PostgreSQL non-transactional utility rules) so `backfill_read_ts` has zero uncommitted local writes in `txn->write_buffer_`!
   - **Enable (`columnar_replica = on`) — Online Non-Blocking Backfill**:
     1. Allocate fresh `replica_id`.
     2. Subscribe `pre_backfill_sub = change_stream_->Subscribe({tid})` BEFORE opening a **fresh `REPEATABLE_READ READ_ONLY` snapshot transaction** (NOT `TxnStatementScope`'s pre-existing `scope.txn()` which started before `Subscribe`!) — this pins `OldestActiveReadTs` (`backfill_read_ts <= OldestActiveReadTs`, guaranteeing `FullHistoryTsLow() <= backfill_read_ts + 1` in RocksDB!).
     3. Stream committed rows at `backfill_read_ts` into immutable `.pax` RowGroup segments under `<data_dir>/columnar/r_<replica_id>/` (using `kOlapScanReadOptions`, enforcing `RootMemoryPool::ForceReserve(..., COLUMNAR_CACHE)` + `CheckCancelled()` + `CooperativeScheduler` yield checkpoints), write atomic `manifest.pb` with `applied_ts = backfill_read_ts`.
     4. Update `TableCatalogEntry::columnar_replica = {replica_id, state = READY, ...}` in `cf_meta` (`replica_only = true`, so `schema_epoch` is NOT bumped) and commit. After commit (`ReleaseOrHandoffLeader`), `ColumnarManager` drains `(backfill_read_ts, commit_ts]` from `pre_backfill_sub` (falling back seamlessly to `ForEachRawDataDeltaInRange` UDT tail catch-up on `(backfill_read_ts, commit_ts]` if `pre_backfill_sub` hit `RESYNC_REQUIRED` during a heavy burst — never wasting the backfill!) and activates the replica (`READY` immediately upon DDL return!). On abort/error, immediately delete the staging `<data_dir>/columnar/r_<replica_id>/` directory.
   - **Disable (`columnar_replica = off` or `RESET (columnar_replica)`)**:
     - Clears `table.columnar_replica` (`replica_only = true`), bumps `replica_epoch` (invalidating `PlanCacheManager` without aborting in-flight `REPEATABLE READ` writers), unsubscribes the old `replica_id` on commit, and persists `old_replica_id` into `DeferredDropQueue` so `<data_dir>/columnar/r_<old_replica_id>/` is reclaimed strictly when `disable_commit_ts <= safe_gc_ts`!
   - **Online Schema Evolution & Full-Table Rewrite Parity**:
     - `ALTER TABLE ADD COLUMN` (O(1) metadata-only): old `.pax` segments omit the new `col_id`; `PaxSegmentReader` synthesizes `missing_default_value` (or `NULL`) on the fly in O(1); new segments write the column natively.
     - `ALTER TABLE DROP COLUMN` (O(1) metadata-only): `PaxSegmentReader` skips dropped `col_id`s; background Compactor physically reclaims dropped columns when compacting segments.
     - **All 5 `PrepareFullRewriteCatalogAndFlags` full-table rewrite paths** (`alter_table_executor.cpp`: `HandleAddPrimaryKey`, `HandleDropConstraint`, `HandleAddColumn` including volatile/serial/identity/`is_primary_key`, `HandleDropColumn` PK cascade & `schema_version == UINT16_MAX` / `schema_history` cap wrap, and `HandleAlterColumnType`): bump `replica_id`, stage `old_replica_id` into `DeferredDropQueue`, derive `suppress_change_capture_tids` alongside `suppress_auto_analyze_tids` in `txn_manager.cpp:2320-2326` (skipping BOTH `ChangeEvent` capture AND `out->has_uncaptured_table_writes = true` so bulk rewrites never overflow the 64 MiB `ChangeStream` ring!), and after commit invoke `ColumnarManager::OnReplicaCommitted(table)` (subscribing `ChangeStream` first, snapshotting at `sub.attached_visible_ts()`, building `.pax` + `manifest.pb`, then activating!).
     - `TRUNCATE TABLE` (O(1)): bumps `replica_id` (paired with the new `storage_id`), initializes an empty replica at `applied_ts = commit_ts`, and stages `old_replica_id` into `DeferredDropQueue`.
     - `DROP TABLE`: stages `old_replica_id` into `DeferredDropQueue`.

---

## 3. Subsystem 2: Format-Agnostic Vectorized `TableScanSession` Boundary

### 3.1 `TableScanSession` Contract (`src/columnar/table_scan_session.hpp`)

```cpp
enum class ScanPredOp : uint8_t {
  EQ, NE, LT, LE, GT, GE, IS_NULL, IS_NOT_NULL, IN_LIST, BETWEEN
};

struct PushedColumnPredicate {
  uint32_t col_idx = 0;           // Logical column index in `TableCatalogEntry::columns`
  uint32_t col_id = 0;            // Immutable `ColumnDef::col_id`
  ScanPredOp op = ScanPredOp::EQ;
  Value literal;                  // Used by EQ/NE/LT/LE/GT/GE and BETWEEN lower bound
  Value literal_hi;               // Used by BETWEEN upper bound
  std::vector<Value> in_values;   // Used by IN_LIST
  // Pre-encoded MemComparable ascending bounds (`KeyCodec::EncodeValueAsc`) for O(1) ZoneMap checks.
  std::string encoded_lo;
  std::string encoded_hi;
  std::vector<std::string> encoded_in;
};

// Format-agnostic pushed RuntimeFilter hook (zero `columnar -> execution` dependency).
struct PushedRuntimeFilter {
  uint32_t col_idx = 0;           // Single-column RF target (or UINT32_MAX for composite)
  uint32_t col_id = 0;
  std::optional<std::string> encoded_min_key;  // For O(1) RowGroup ZoneMap pruning
  std::optional<std::string> encoded_max_key;
  bool always_false = false;
  // Evaluates the RF on a materialized DataChunk (mapping `output_schema` slots) into `out_sel`.
  std::function<void(const DataChunk&, SelectionVector*, uint32_t*)> eval_fn;
};

struct TableScanTelemetry {
  uint64_t rows_scanned = 0;
  uint64_t rows_filtered_pushed = 0;
  uint64_t rows_filtered_rf = 0;
  uint64_t row_groups_total = 0;
  uint64_t row_groups_pruned_zonemap = 0;
  uint64_t row_groups_pruned_rf = 0;
  uint64_t mini_blocks_total = 0;
  uint64_t mini_blocks_skipped_late_mat = 0;
  uint64_t delta_rows_merged = 0;
  uint64_t pax_bytes_read = 0;
  bool fell_back_to_row_store = false;
};
```

- `TableScanSession` abstract class:
  - `Status Open(const TableScanRequest& req)`
  - `bool SupportsParallel() const noexcept`
  - `size_t RecommendedWorkers(size_t max_workers) const noexcept`
  - `Status OpenWorker(size_t worker_id, size_t num_workers)`
  - `Status NextChunk(size_t worker_id, DataChunk* out)` (returns empty chunk when that worker's morsels are exhausted)
  - `void CloseWorker(size_t worker_id)`
  - `TableScanTelemetry Telemetry() const`
  - `void Close()`

### 3.2 `RowStoreScanSession` & `PhysicalSeqScan` Refactor (`src/execution/row_store_scan_session.{hpp,cpp}`, `src/execution/operators/scan_operators.hpp`, `src/execution/operators/seq_scan.cpp`)

- Keep `RowStoreScanSession` inside `rocksql_execution` (`src/execution/row_store_scan_session.{hpp,cpp}`), implementing `TableScanSession` cleanly over `DynamicRangeQueue` (Mode A balanced interior pre-split), Mode B range morsels, and two-stage late materialization (`DecodeRowCellToVector`, upgraded so rows rejected in Stage 1 never decode or copy unprojected wide payload columns) — zero `columnar -> execution` dependency cycles!
- `PhysicalSeqScan` (declared in `src/execution/operators/scan_operators.hpp:140`, implemented in `src/execution/operators/seq_scan.cpp`) becomes a sleek, format-agnostic scan coordinator:
  - In `pipeline_builder_scans.cpp:40-95, 200-204`: propagate `scan.scan_format` into `PhysicalSeqScan(...)` (keeping `AdaptiveInljProbeOp` at `adaptive_join.cpp:290-294` on `ROW_ROCKSDB`), AND for `COLUMNAR_PAX` scans relax the `distinct_cols < projected_col_count` guard in `IsFilterSafeForSeqScanFusion()` so single-column/zero-column OLAP queries (`SELECT a FROM t WHERE a = 5`, `SELECT COUNT(*) FROM t WHERE a = 5`) STILL fuse pushable predicates for ZoneMap & Mini-Block pruning! Handle zero-column scans (`projected_col_indices = {}`, e.g., `SELECT COUNT(*)`) cleanly in `ColumnarScanSession` by emitting exact live row counts per RowGroup/morsel without decoding user columns!
  - When `scan_format == COLUMNAR_PAX` (and NOT under `PhysicalLockRows` / `UPDATE` / `DELETE`, which ALWAYS remain `ROW_ROCKSDB`): attempts `ColumnarScanSession::Open(req)`. If `ColumnarScanSession` reports `NeedsRowStoreFallback()` (replica missing/dropping/resyncing, catch-up timeout exceeded, or RYOW overlay > 65,536 keys), `PhysicalSeqScan` transparently opens `RowStoreScanSession` and marks `telemetry.fell_back_to_row_store = true`!
  - Extracts `PushedColumnPredicate`s from `residual_filter_` (strictly enforcing `literal.Type() == table.columns[col_idx].type` — including exact `NUMERIC` precision/scale — and NEVER encoding SQL `NULL` into `encoded_lo`/`encoded_hi`/`encoded_in`; keeping `residual_filter_` for any complex non-pushable predicates!) and wraps resolved `ActiveRuntimeFilter`s into `PushedRuntimeFilter`s (supplying pre-encoded min/max bounds for ZoneMap pruning!).
  - Retains cooperative scheduler checkpoints (`QueryExecutionBudget`), `CheckCancelled()`, dynamic `fill_cache=false` demotion, and `EXPLAIN (ANALYZE, BUFFERS)` telemetry reporting (extending `OperatorTelemetry` in `src/planner/physical_plan.hpp` and `PipelineTelemetryTable::AddProfileStats` in `src/execution/pipeline.hpp` with columnar counters!).

---

## 4. Subsystem 3: Native PAX Columnar Engine (`src/columnar/`, `rocksql_columnar`)

### 4.1 On-Disk `.pax` Segment Format & Adaptive Encodings (`pax_format.hpp`, `pax_codec.cpp`, `pax_segment_writer.cpp`, `pax_segment_reader.cpp`)

1. **Physical File Layout (`<data_dir>/columnar/r_<replica_id>/seg_<seg_id>.pax`)**:
   - Immutable segment files containing `1..R` **RowGroups** (default target `65,536` rows/RowGroup), each subdivided into **Mini-Blocks** of `4,096` rows (`kMiniBlockRows = 4096`) for Vortex-style $O(1)$ Late Materialization.
   - Each RowGroup stores two internal system columns + **EVERY column in `table.columns`** (including `_rowid` on keyless tables where `table.has_hidden_rowid == true`, keyed by immutable `ColumnDef::col_id`):
     - `kSystemPkColId = 0xFFFFFFFE`: raw MemComparable `logical_pk` bytes (`logical_key.substr(6)`), enabling O(1) delete marking, RYOW suppression, and PK equality pruning!
     - `kSystemCommitTsColId = 0xFFFFFFFF`: `uint64_t` MVCC `_commit_ts` (encoded via `DELTA_BITPACK` / `FOR_BITPACK`).
     - Table columns `col_id` (covering all 15 PostgreSQL types `BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `TEXT`, `BYTEA`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `JSONB`, `ARRAY`, `STRUCT`, plus `_rowid` for keyless tables): stored in columnar Mini-Blocks with independent file offsets, compressed/uncompressed lengths, encoding tags, and `XXH3-64` integrity checksums.
   - Trailing Protobuf `PaxSegmentFooterPb` stores per-RowGroup `row_count`, per-`col_id` `ColumnZoneMapPb { bool has_zone_map; bool has_non_null; uint32 null_count; bytes min_encoded_key; bytes max_encoded_key; }` (capping stored ZoneMap keys at `128 B` — if any non-NULL key exceeds `128 B`, sets `has_zone_map = false` so wide `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT` blobs never bloat the footer!), and per-`col_id` Mini-Block directory (`offset`, `compressed_size`, `uncompressed_size`, `encoding`, `compression`, `checksum`).
   - **Exact ZoneMap Pruning Semantics**:
     - `IS_NULL`: prunes ONLY when `null_count == 0` (NEVER prunes when `has_non_null == false` / all-NULL!).
     - `IS_NOT_NULL` / `EQ` / `LT` / `LE` / `GT` / `GE` / `IN_LIST` / `BETWEEN`: prune immediately when `!has_non_null` (all-NULL), or when `has_zone_map == true` and the encoded predicate range is disjoint from `[min_encoded_key, max_encoded_key]`.
     - `NE` (`!=`): prunes ONLY when `has_zone_map && has_non_null && min_encoded_key == max_encoded_key && min_encoded_key == encoded_lo` (since `NULL != x` is also falsy!).
   - Trailer: `[footer_len: uint32_t LE | footer_xxh3: uint64_t LE | magic "RSPX" (4B)]`. Corrupt/truncated `.pax` files fail cleanly with checksum mismatch rather than UB.

2. **Adaptive Lightweight Encodings (Pure C++20, Zero New Deps, Direct `Vector` Decode)**:
   - Selected automatically per column per Mini-Block during `PaxSegmentWriter::FlushRowGroup()`:
     1. **`RLE`**: run-length pairs `[value, run_len]` when run count `<= row_count / 4` (for `FLOAT8`, compare by `std::bit_cast<uint64_t>(d)` so `-0.0` and `+0.0` are bit-preserved for `::TEXT`!).
     2. **`DICTIONARY`**: compact dictionary + bit-packed `uint32_t` codes when `distinct_values <= std::min<size_t>(4096, row_count / 2)` (keying `FLOAT8` by `std::bit_cast<uint64_t>(d)` to preserve `-0.0` bit-exactness!).
     3. **`FOR_BITPACK` / `DELTA_BITPACK`**: Frame-of-Reference (`v - min_v`) or sorted Delta bit-packed to exact minimal `bit_width` (`0..64` bits) for `INT4`, `INT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, and `_commit_ts`.
     4. **`PLAIN`**: contiguous native typed values (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `UUID`, `INTERVAL`, `NUMERIC` fixed-struct/canonical bytes) or `[uint32_t offsets[N+1] | flat_bytes]` for varlen (`TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`).
   - Null validity bitmap stored compactly (1 bit/row, completely omitted when `null_count == 0` or `null_count == row_count`!).
   - Outer block compression (`ZSTD` level 3 default, `LZ4`, or `NONE`) applied only when compressed output `< 95%` of encoded size; otherwise stored uncompressed (`NONE`) for zero decompression overhead.
   - `PaxSegmentReader::DecodeMiniBlockColumn(...)` decodes directly into a caller-supplied RockSQL `Vector` (honoring an optional `SelectionVector` mask so filtered-out wide varlen rows skip string copying!).

### 4.2 MVCC Visibility, `DeltaStore`, Timestamped `DeletionVector` & `ColumnarScanSession` (`delta_store.{hpp,cpp}`, `columnar_replica.{hpp,cpp}`, `columnar_scan_session.{hpp,cpp}`)

1. **Timestamped Per-Segment Deletion Map (`SegmentDeleteMap`)**:
   - Every `.pax` segment pairs with a lightweight `SegmentDeleteMap` (`ankerl::unordered_dense::map<uint32_t, uint64_t> row_id_to_delete_ts`, guarded by `shared_mutex` + tracked via `RootMemoryPool::ForceReserve/Release(..., MemoryPoolKind::COLUMNAR_CACHE)`), plus a compact in-memory PK lookup hash table (`uint64_t pk_hash -> vector<uint32_t> row_ids` or open-addressed table built lazily on first mutation to that replica) for O(1) locating of old versions on `UPDATE`/`DELETE`.
   - **Exact MVCC Visibility Rule for Row `r` in Segment `S` at `read_ts`**:
     $$\text{visible}(r, \text{read\_ts}) \iff \text{commit\_ts}[r] \le \text{read\_ts} \ \land\ \big(r \notin \text{del\_map} \lor \text{del\_map}[r] > \text{read\_ts}\big)$$
   - Persisted alongside segments as compact binary `.del` files (`[row_id: u32, delete_ts: u64]` + `XXH3-64` trailer) referenced by `manifest.pb`.

2. **Bounded In-Memory `DeltaStore` & `ReplicaSyncWorker`**:
   - Each active replica owns a `RootMemoryPool`-tracked (`MemoryPoolKind::COLUMNAR_CACHE`) `DeltaStore` fed asynchronously from Stage 8.4's `TxnManager::change_stream()` by a shared `ReplicaSyncWorker` (scheduled cooperatively on `CooperativeScheduler` at `L1_INTERACTIVE` / `L2_OLAP` priority — zero dedicated OS thread explosion and zero OLTP commit-path slowdown!).
   - `DeltaStore` maintains per-PK version chains ordered by `commit_ts` (`{commit_ts, is_delete, raw_row_payload}`) so `DeltaStore::ReadVisibleAt(read_ts)` yields the exact newest version with `commit_ts <= read_ts` (and records a suppression set `delta_override_pks` for PKs modified in `DeltaStore` at `ts <= read_ts` so older `.pax` versions are suppressed cleanly even before `.del` flush!). Because `DeltaStore` may accumulate `raw_row_payload` entries written both before and after a zero-rewrite `ADD COLUMN` / `DROP COLUMN`, both `PaxSegmentWriter` flush and `ColumnarScanSession` decode `raw_row_payload` using evolution-aware `TableRowCodec` / `DecodeTableRow` against `TableCatalogEntry::schema_history`!
   - **Handling `ChangeOp::PUT`, `DELETE`, `TRUNCATE` & `RESYNC_REQUIRED`**:
     - `PUT` / `DELETE`: append to `DeltaStore`, mark matching `.pax` row (if any) in `SegmentDeleteMap` with `delete_ts = commit_ts`, advance `visible_ts_ = batch.max_commit_ts`.
     - `TRUNCATE`: clear `DeltaStore`, retire pre-truncate segments for `read_ts >= truncate_ts` (keeping them pinned by `ReplicaSnapshot` for older active readers!), advance `visible_ts_ = truncate_ts`.
     - `RESYNC_REQUIRED` (ring overflow or oversized bulk commit): `ReplicaSyncWorker` calls `ChangeStream::ResetCursorToLatest(&sub)`, snapshots RocksDB `cf_data` at the returned `resync_ts`, rebuilds clean `.pax` segments + atomic `manifest.pb` (`applied_ts = resync_ts`), swaps the replica's active segment set atomically, and resumes live streaming!
   - **Flush Policy**: when `DeltaStore` reaches `row_group_target_rows` (64K rows), `delta_flush_bytes` (default `16 MiB`), or explicit flush (`VACUUM` / graceful shutdown / test helper `FlushColumnarReplicas()`), write a new immutable `.pax` segment + updated `.del` files, `fsync` files, and atomically commit `manifest.pb` (`write .tmp -> fsync -> rename -> dir fsync`), advancing durable `applied_ts`!

3. **Strong `read_ts` Snapshot Consistency, SSI Predicate Registration & RYOW Parity (`ColumnarScanSession`)**:
   - On `ColumnarScanSession::Open(req)`:
     1. **Mandatory `SERIALIZABLE` SSI Predicate Lock Registration**: Immediately call `req.txn->RecordStorageTableMapping(read_sid, table->table_id)` AND `req.txn->RecordSsiReadRange(table_prefix, table_prefix_end)` (strictly even when ZoneMaps or RFs prune all RowGroups — guaranteeing 100% `SERIALIZABLE` write-skew and phantom detection!).
     2. **Fast Bounded Catch-Up**: Let `read_ts = req.txn->read_ts()`. If `replica->visible_ts() < read_ts`, wake `ReplicaSyncWorker` and wait (using `ScopedBlockingWait` + `CheckCancelled()`) up to `columnar_read_catchup_timeout_ms` (default `100 ms`) for `replica->visible_ts() >= read_ts` (typically `< 1 ms` under steady OLTP!).
     3. **Seamless Zero-Drift Fallback Signal**: If the replica is missing, dropping, mid-`RESYNC_REQUIRED`, or still has `visible_ts() < read_ts` after the catch-up deadline, `ColumnarScanSession::Open` returns `NeedsRowStoreFallback() == true` so `PhysicalSeqScan` transparently opens `RowStoreScanSession` (`telemetry.fell_back_to_row_store = true`) — guaranteeing **100% strong `read_ts` consistency with zero stale reads and zero OOM risk**!
     4. **Halloween-Safe, Spill-Aware Same-Transaction RYOW Overlay**: Expose `Transaction::HasCommittedDataWrites()` (checking `live_committed_count_ > committed_meta_write_count_` so `0x03`-only DDL txns do not falsely trigger RYOW scans!) and `Transaction::NewCommittedDataIterator(start_key, end_key)` (`src/txn/txn.{hpp,cpp}`, backed by `write_buffer_.NewCommittedIterator(...)` which strictly reads `committed_` — NEVER in-flight `stmt_` writes, preserving Halloween immunity — and transparently merges `committed_mem_` + `committed_spill_`!). If `req.txn->HasCommittedDataWrites()`:
        - Collect up to `65,536` uncommitted `0x01` entries for `read_sid` via `NewCommittedDataIterator(table_prefix, table_prefix_end)` into `ryow_overlay` (`logical_pk -> {is_delete, raw_value}`). If more than `65,536` entries exist, return `NeedsRowStoreFallback() == true` so `PhysicalSeqScan` delegates cleanly to `RowStoreScanSession`!
        - During `.pax` + `DeltaStore` scanning, suppress any row whose `_pk_bytes` appears in `ryow_overlay` (or `delta_override_pks`), and emit all live non-delete entries from `ryow_overlay` (decoded via `RowCodec` and filtered by pushed predicates & RFs) as a dedicated final morsel!
     5. **Parallel RowGroup Morsel Execution**:
        - Pin an immutable `std::shared_ptr<const ReplicaSnapshot>` (`segments`, `delete_maps`, `delta_snapshot`) for the lifetime of the scan!
        - Partition work into `segments[s].row_groups[g]` morsels + 1 `DeltaStore` morsel + (optional) 1 RYOW morsel, dispatched lock-free via an atomic `next_morsel_idx_` counter across all `PhysicalSeqScan` parallel workers!
        - Inside each RowGroup morsel:
          1. **ZoneMap Pruning**: check all `pushed_predicates` and `pushed_rfs` (`encoded_min_key` / `encoded_max_key`) against RowGroup ZoneMaps -> O(1) skip (`row_groups_pruned_zonemap++` / `row_groups_pruned_rf++`).
          2. **Mini-Block Late Materialization (4,096 rows/block)**:
             - Decode `_commit_ts` (and `_pk_bytes` only if `del_map` / `delta_override_pks` / `ryow_overlay` is non-empty or PK is projected) to build initial live `SelectionVector` (`sel_count`).
             - If `sel_count == 0`: skip entire mini-block!
             - Decode ONLY predicate/RF columns first, evaluate `pushed_predicates` and `pushed_rfs`, shrinking `SelectionVector`.
             - If `sel_count == 0`: skip reading/decompressing ALL remaining wide payload columns (`mini_blocks_skipped_late_mat++`)!
             - Decode remaining projected payload columns strictly for surviving rows (or full mini-block + slice) into `DataChunk` batches (`<= kStandardVectorSize = 1024`), checking `CheckCancelled()` and `MemoryPool` bounds!

### 4.3 Zero-WAL Crash Recovery & Background Compactor (`columnar_manifest.{hpp,cpp}`, `columnar_manager.{hpp,cpp}`)

1. **Atomic Protobuf `ColumnarManifest` & Zero-WAL Startup Recovery**:
   - Durable manifest `<data_dir>/columnar/r_<replica_id>/manifest.pb` records `{ replica_id, table_id, storage_id, applied_ts, segments[] }`.
   - **GC Watermark Coordination (`MvccGc`)**: `Database::RunVacuumBody()` computes `safe_gc_ts = min(oldest_active_read_ts, columnar_manager_->MinDurableAppliedTs())` (bounded by a staleness guard so a paused/broken replica cannot pin RocksDB GC indefinitely — if `applied_ts + 1 < full_history_ts_low`, startup recovery detects the gap cleanly!).
   - **Startup Recovery (`ColumnarManager::RecoverOnOpen()`)**:
     1. Scan `<data_dir>/columnar/`: delete any `.tmp` files and any `r_<id>` directories not owned by an active `READY` table in `Catalog` (cleaning up crashed mid-backfill or post-`DROP` directories!).
     2. For each table with `columnar_replica` in `state == READY`:
        - Load `manifest.pb` and verify segment/del file integrity (`footer_xxh3`).
        - Subscribe `ChangeStream` **before** sampling `recovered_ts = txn_mgr_->VisibleTs()`.
        - If manifest is valid AND `manifest.storage_id == table.effective_storage_id()` AND `applied_ts == recovered_ts`: zero replay needed!
        - Else if manifest is valid AND `manifest.storage_id == table.effective_storage_id()` AND `applied_ts < recovered_ts` AND `applied_ts + 1 >= rocks_engine_->FullHistoryTsLow()`:
          - Replay committed changes in `(applied_ts, recovered_ts]` from RocksDB UDT `cf_data` using a single ~35-line callback method **`StorageAccess::ForEachRawDataDeltaInRange(table_prefix, prefix_end, /*min_ts=*/applied_ts + 1, /*max_ts=*/recovered_ts, cb)`** (implemented in `RocksEngine`, avoiding any second `StorageIterator` class hierarchy!):
            - Inside `src/storage/rocks_engine.cpp`, sets `read_opts.timestamp = EncodeU64Ts(max_ts)`, `read_opts.iter_start_ts = EncodeU64Ts(min_ts)`, `read_opts.iterate_upper_bound = prefix_end`, and parses `iter->key()` using `<rocksdb/utilities/types_util.h>` (`rocksdb::ParseEntry(iter->key(), cf_data_comparator, &parsed_entry)` -> `EntryType::{kEntryPut, kEntryDeleteWithTimestamp}`, `parsed_entry.user_key`, `parsed_entry.timestamp`).
            - Because `BytewiseComparatorWithU64Ts` returns versions of each `logical_key` in **descending timestamp order**, `ForEachRawDataDeltaInRange` invokes `cb(logical_key, commit_ts, is_delete, value)` **strictly on the FIRST (newest) entry per distinct `logical_key`** and skips older shadowed versions in `[min_ts, max_ts]`, applying puts/deletes into `DeltaStore` / `SegmentDeleteMap`, flushing `.pax` + updating `manifest.pb` to `applied_ts = recovered_ts`!
        - Else (missing/corrupt manifest, `manifest.storage_id != table.effective_storage_id()`, or `applied_ts + 1 < full_history_ts_low`):
          - Automatically rebuild clean `.pax` segments from live RocksDB snapshot at `recovered_ts` and commit fresh `manifest.pb` (`applied_ts = recovered_ts`)!
     3. Start `ReplicaSyncWorker` consuming live `ChangeStream` batches seamlessly from `recovered_ts`!

2. **Background Columnar Compactor**:
   - Triggered periodically during `Database::RunVacuumBody()` (or when small segment count `>= 8` or deleted-row ratio `>= 20%`), scheduled cooperatively on `CooperativeScheduler` (`L2_OLAP`) under `RootMemoryPool::ForceReserve(..., MemoryPoolKind::COLUMNAR_CACHE)`.
   - Merges small `.pax` segments and physically purges deleted rows whose `deleted_at_ts <= safe_gc_ts` (strictly preserving rows with `deleted_at_ts > safe_gc_ts` so active historical `REPEATABLE READ` queries stay 100% consistent!), atomically swaps `manifest.pb`, and unlinks obsolete old `.pax`/`.del` files once their `ReplicaSnapshot` `shared_ptr` refcount drops to zero!

---

## 5. Subsystem 4: Dual-Path `PhysicalOptimizer` Routing & SQL Observability

### 5.1 Optimizer Changes (`src/optimizer/`)

1. **Fix `DeriveSeqScanProperties()` (`src/optimizer/physical_properties.cpp`)**:
   - Accept `StorageFormat scan_format` parameter (defaulting to `StorageFormat::ROW_ROCKSDB`): emit PK ascending `OrderSpec` **strictly** when `scan_format == StorageFormat::ROW_ROCKSDB && !table.has_hidden_rowid && !table.pk_col_indices.empty()`. When `scan_format == StorageFormat::COLUMNAR_PAX`, emit `non_null_bindings` ONLY (NEVER PK order!).
2. **Run `PruneColumnsInPlan()` Before `ReorderJoinsInPlan()` (`src/optimizer/optimizer.cpp`)**:
   - Run `PruneColumnsInPlan(plan.get(), ctx.catalog)` strictly **between** `RewriteLargeInListsInPlan` and `ReorderJoinsInPlan` (keeping a lightweight idempotent post-reorder `PruneColumnsInPlan`), so DPhyp leaf costing sees exact projected column widths for tables with `READY` columnar replicas! Ensure `JoinHypergraph::Build` / `SeedLeaves()` handles zero-column pruned leaves (`leaf.bindings.empty()`, e.g., cross-joins / `EXISTS` where one side projects 0 columns) cleanly with the `4.0`-byte width floor.
3. **Dual-Path `RowStore` vs `ColumnarReplica` Candidate Competition**:
   - Add `StorageFormat scan_format = StorageFormat::ROW_ROCKSDB;` and `double estimated_zonemap_skip_ratio = 0.0;` on `PhysicalSeqScanNode` (`src/planner/physical_plan.hpp`).
   - Add `bool enable_columnar_scan = true;` to `OptimizerToggles` (`src/optimizer/optimizer_context.hpp:110`), register via `MakeOptToggleBoolGuc` (`src/server/guc_registry.cpp`), and mix `static_cast<uint64_t>(s.scan_format)` into `ComputePhysicalPlanShapeHash` (`src/server/plan_cache_manager.cpp:74-81`) so `SET enable_columnar_scan = off` immediately re-optimizes prepared plans!
   - Update `CostModel::BuildSeqScanAccessPath()` (`src/optimizer/cost_model_logical.cpp:451-475`) to accept explicit `StorageFormat scan_format` (and update `BuildIndexScanAccessPathImpl` to always pass `StorageFormat::ROW_ROCKSDB`; update `CostModel::EstimatePhysicalNode(SEQ_SCAN)` at `cost_model_physical.cpp:666-668` to pass `scan.scan_format` and `scan.estimated_zonemap_skip_ratio`; update `CostModel::EstimateLogicalPlan(GET)` at `cost_model_logical.cpp:889-891` to price `min(ROW_ROCKSDB, COLUMNAR_PAX)` when `HasReadyColumnarReplica() && enable_columnar_scan`; update existing `storage_format` / `[columnar]` unit tests in `catalog_test.cpp`, `physical_opt_stream_agg_test.cpp`, `stats_cost_test.cpp:833`).
   - Add `bool force_row_store = false;` on `LowerContext` (`src/optimizer/physical_lowering_helpers.hpp:143-164`), set to `true` when lowering target child scans of `LOCK_ROWS` / `UPDATE` / `DELETE` (`physical_optimizer.cpp:1973-2330`), guaranteeing DML/row-locking scans ALWAYS remain `ROW_ROCKSDB`!
   - Update `PhysicalOptimizer::LowerGetLeaf()` (`src/optimizer/physical_optimizer.cpp:337-396`) **STRICTLY BEFORE** the line-384 `if (!toggles.enable_indexscan || (filter_pred == nullptr && required_order.Empty()))` fast-exit:
     - When `get.table->HasReadyColumnarReplica() && toggles.enable_columnar_scan && !lctx.force_row_store`:
       - Build **Candidate 1a** (`PhysicalSeqScanNode{scan_format = ROW_ROCKSDB}`, with RowStore PK `OrderSpec`) AND **Candidate 1b** (`PhysicalSeqScanNode{scan_format = COLUMNAR_PAX, estimated_zonemap_skip_ratio}`, with empty `OrderSpec`), compare BOTH via `ComputeEffectiveOrderedCost(...)` (so PK-ordered queries like `ORDER BY pk LIMIT 10` / `MergeJoin` / `StreamAgg` properly account for any extra `Sort` on `COLUMNAR_PAX`!), apply `disable_cost` when `!toggles.enable_seqscan` to BOTH 1a and 1b (so `SET enable_seqscan = off` still forces `IndexScan`), and THEN continue into Candidate 2 (`IndexScan`/`MultiIndexScan`) and Candidate 3 (order-driven `IndexScan`)!
   - Update DPhyp `HypergraphBuilder` / `SeedLeaves()` (`src/optimizer/join_hypergraph.cpp`, `src/optimizer/join_order.cpp:899, 1031`): seed BOTH `ROW_ROCKSDB` (with PK `OrderSpec`) and `COLUMNAR_PAX` (with empty `OrderSpec`) into `dp[SingleBit(i)]` using `BuildSeqScanAccessPath(..., scan_format, ...)`, prune index candidates against the winning sequential scan cost, and pass the winning leaf's cost into `rf_traceable_leaves[i]`!
   - Update `PointPlanner` (`src/optimizer/point_planner.cpp`): point `SELECT`/`UPDATE`/`DELETE`/`INSERT VALUES` remain 100% on RowStore `PointExecutor` (zero overhead on OLTP!).

### 5.2 SQL Observability (`src/planner/explain.cpp`, `src/common/engine_telemetry.hpp`, `src/catalog/pg_catalog/live_tables.cpp`, `src/server/database.cpp`)

1. **`EXPLAIN` & `EXPLAIN (ANALYZE, BUFFERS)`**:
   - `PhysicalSeqScanNode` with `scan_format == StorageFormat::COLUMNAR_PAX` renders as `ColumnarScan on <table> [columnar_replica]` (and under `ANALYZE`/`BUFFERS`, prints `row_groups=total/zm_pruned/rf_pruned`, `mini_blocks_skipped=...`, `pax_bytes=...`, `delta_rows=...`, and `fallback=row_store` if catch-up timed out!).
2. **`pg_catalog.rocksql_columnar_replicas` Virtual View**:
   - Extend `EngineTelemetryProvider` (`src/common/engine_telemetry.hpp`) with `GetColumnarReplicaStats()` returning `std::vector<ColumnarReplicaTelemetryRow>` (implemented by `Database` delegating to `ColumnarManager`), exposed as 18-column `pg_catalog.rocksql_columnar_replicas` (`table_id`, `schema_name`, `table_name`, `replica_id`, `state`, `compression`, `row_group_target_rows`, `applied_ts`, `visible_ts`, `lag_ts`, `segment_count`, `row_group_count`, `live_rows`, `deleted_rows`, `delta_rows`, `compressed_bytes`, `uncompressed_bytes`, `compaction_count`).

---

## 6. Verification & Empirical Gates

1. **Build & Layer Hygiene**:
   - `0` warnings (`-Wall -Wextra -Wpedantic`) across `build`, `build-asan`, `build-tsan`.
   - `python3 scripts/check_layer_deps.py` passes (`0` SCCs across all 15 libraries, Rule 2g & Rule 3c enforced).
2. **Comprehensive Unit, Differential Parity, Crash-Recovery & HTAP Benchmark Suites**:
   - **PAX Codec & Format Tests (`columnar_pax_test`)**: all 15 PG types (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8` including `-0.0`/`+0.0`/`NaN`, `NUMERIC`, `TEXT`, `BYTEA`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `JSONB`, `ARRAY`, `STRUCT`) + NULLs + keyless `_rowid` across `PLAIN`/`RLE`/`DICTIONARY`/`FOR_BITPACK`/`DELTA_BITPACK` × `ZSTD`/`LZ4`/`NONE`, ZoneMap pruning (including `IS_NULL`, `NE`, and >128B wide-value cap), Mini-Block Late Materialization skipping wide columns, corrupted checksum detection, and `RootMemoryPool` (`COLUMNAR_CACHE`) zero-leak accounting.
   - **MVCC + RYOW + DDL Differential Parity Tests (`columnar_replica_integration_test`)**: randomized SQL differential suite asserting bit-for-bit identical results between `SET enable_columnar_scan = on` and `SET enable_columnar_scan = off` across `READ COMMITTED`, `REPEATABLE READ`, `SERIALIZABLE`, uncommitted `INSERT`/`UPDATE`/`DELETE` RYOW, savepoints, concurrent updates/deletes (`SegmentDeleteMap` timestamp visibility), `ADD COLUMN` / `DROP COLUMN` / `ALTER COLUMN TYPE` / `TRUNCATE` / `DROP TABLE`, `RESYNC_REQUIRED` recovery, and background Compaction.
   - **Optimizer Dual-Path Routing Tests (`optimizer_test`, `columnar_replica_integration_test`)**: verify `PruneColumnsInPlan` runs before DPhyp, wide-table AP scans choose `ColumnarScan`, PK point lookups & `ORDER BY pk LIMIT 10` stay on RowStore/IndexScan, `DeriveSeqScanProperties` never emits PK order for `COLUMNAR_PAX`, and `EXPLAIN (ANALYZE, BUFFERS)` + `pg_catalog.rocksql_columnar_replicas` populate accurately.
   - **Unclean `SIGKILL` Crash-Recovery Scenario (`sigkill_crash_recovery_test`)**: extend the real POSIX `fork()+execve()+SIGKILL` harness with a 7th scenario killing live `rocksql-server` mid-OLTP writes + active columnar replica flush/compaction, proving zero data loss and exact RowStore-vs-ColumnarReplica parity after restart via `manifest.pb` + RocksDB UDT tail replay!
   - **Wide-Table Mixed HTAP Benchmark Gate (`htap_columnar_benchmark_test`)**: 50-column table with `READY` columnar replica running selective wide-table AP aggregation concurrently with OLTP PK reads/writes (`sync_wal = true`), verifying multi-fold AP speedup & `>5x` I/O reduction over RowStore `SeqScan` while preserving OLTP P99 latency!
   - **Full Regression Gate**: 100% non-E2E CTest (`build`), ASan/UBSan (`build-asan`), TSan (`build-tsan`), and live PG wire E2E pytest (`.venv/bin/pytest tests/e2e/ -v`, including new `tests/e2e/test_columnar_replica.py`).
