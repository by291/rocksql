# RockSQL System Architecture

RockSQL is a single-node, PostgreSQL-compatible **HTAP** (Hybrid Transactional/Analytical Processing), multi-modal search, time-series, and low-latency KV relational database engine written in **C++20**. It pairs a strongly consistent, MVCC/SSI transactional **6-active-CF RocksDB** row/blob/KV store (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`, `cf_blob`, `cf_kv`, plus `default` sentinel; On-Disk Format v2) with **five unified sidecar engines** — native **PAX v2 columnar storage** (`REPLICA` / `TIERED` / `APPEND_ONLY`), **HNSW vector indexes**, **BM25/Trigram inverted text indexes**, **CSR/CSC graph indexes**, and **STR-Tree spatial indexes (`USING gist`)** — coordinated under hierarchical memory governance, a 2-thread `ResourceScheduler` + cooperative MLFQ `CooperativeScheduler`, and strict compile-time module firewalls (`7` CMake libraries, `24` logical modules, `0` SCCs, `0` `> 2,500`-LOC human-authored TUs).

Related documentation:
- [Documentation Hub](../README.md)
- [Compile-Time Architecture Firewalls](./compile-firewalls.md)
- [Unified Sidecar Framework](./sidecar-framework.md)
- [RocksDB Row Store](../storage/row-store.md)
- [Declarative Partitioning](../storage/partitioning.md)
- [Low-Latency KV Engine (`cf_kv`)](../storage/kv-engine.md)
- [Time-Series Analytics & Continuous Aggregates](../query/timeseries-cagg.md)
- [Spatial HTAP](../indexes/spatial-htap.md)
- [Server Lifecycle](../server/server-lifecycle.md)

---

## 1. End-to-End Dataflow

RockSQL serves low-latency OLTP transactions, non-MVCC `cf_kv` point/batch operations (`KvDirectPlan`), vectorized OLAP analytics, declarative partitioning (`RANGE`/`LIST`/`HASH`), time-series/gapfill/continuous aggregates, spatial HTAP (`GEOMETRY`/`USING gist`/`SPATIAL_JOIN`), document DB (`JSONB`/inline `GIN`/`JSONPath`/`SQL-JSON`/`JSON_TABLE`/`TOAST`), ANN vector search, full-text BM25/BM25F search (English + Jieba Chinese), Trigram `LIKE`/`ILIKE`/regex/similarity search, CSR/CSC graph analytics, extended `COPY` (`TEXT`/`CSV`/`JSONL`/`XLSX`), and transactional `LISTEN`/`NOTIFY` from a single process:

```text
                         PostgreSQL v3 Wire Clients (psql, psycopg, JDBC)
                                                │
                                        TCP / Unix Socket
                                                ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  rocksql_server  (Multi-Reactor Asio TCP/UDS -> PgServer -> PgConnection)              │
│   • Pure-DataChunk PG Wire (PgWireBatchSink) + Session::ExecuteChunks()                │
│   • Session facade -> SessionTxnController | ExtendedQueryRegistry                     │
│                     | QueryStreamRunner    | SessionCopyCoordinator                    │
│   • MDL • PlanCacheManager • GlobalRuntimeConfig / GucRegistry • SidecarCoordinator    │
│   • PartitionLifecycle | TieredStorage | AppendOnlyStorage | ContinuousAggManager      │
└───────────────────────────────┬───────────────────────────────────┬────────────────────┘
                                │ SQL Frontend (`rocksql_frontend`) │ Pub/Sub (`src/notify/`)
                                ▼                                   ▼
┌──────────────────────────────────────────────────────────┐  ┌──────────────────────────┐
│  src/parser/ (libpg-query) -> src/binder/ -> optimizer/  │  │  NotificationBroker      │
│   • LogicalPlanner + RBO + DPhyp CBO + PhysicalOptimizer │  │   • Transactional NOTIFY │
│   • Seq/PAX/B-Tree/GIN/HNSW/BM25/Trgm/Graph/GiST/Gapfill │  │   • Async wire wakeups   │
│   • Emits binder-free src/plan/ IR (`rocksql_core`)      │  └──────────────────────────┘
└──────────────────┬───────────────────────┬───────────────┘
                   │ PK Point / KV Direct  │ General Vectorized DAG
                   ▼                       ▼
┌───────────────────────────────────┐ ┌──────────────────────────────────────────────────┐
│  PointExecutor / KvDirectPlan     │ │  rocksql_execution  (DagScheduler)               │
│   • Zero-pipeline PK lookup / DML │ │   • Vectorized 1,024-row DataChunks + Morsels    │
│   • Non-MVCC cf_kv fast path      │ │   • Runtime Filter Pushdown + AQE + SPATIAL_JOIN │
└──────────────────┬────────────────┘ │   • TableScanSession (RowStore / PAX 3-Mode)     │
                   │                  │   • SidecarScanHelper (HNSW/BM25/Trgm/GiST)      │
                   ▼                  └──────────┬────────────────────────┬──────────────┘
┌────────────────────────────────────────────────┴────────────┐           │
│  src/txn/     (MVCC, Group Commit, LockManager, SSI, GC)    │           ▼
│   • TxnWriteBuffer (RAM + SpillEngine) + CaggDirtyTracker   │  ┌───────────────────────┐
│   • CommitWatermarkTracker (Global TSO / VisibleTs)         │  │  rocksql_sidecars     │
│   • TxnDdlJournal (unified SidecarDdlOp / DeferredDropOp)   │  │  (src/sidecar/ base + │
│   • Post-Commit ChangeStream (64 MiB Bounded Ring) ─────────┼─►│   5 Sidecar Engines): │
└─────────────────────────────┬───────────────────────────────┘  │  • columnar (PAX v2)  │
                              │                                  │  • vector_index (HNSW)│
                              ▼                                  │  • text_index (BM25/T)│
┌─────────────────────────────────────────────────────────────┐  │  • graph_index (CSR)  │
│  rocksql_storage  (RocksEngine Pimpl — Format v2, 6+1 CFs)  │  │  • spatial_index(STR) │
│   • cf_data  (0x01, UDT, 16 KiB, LZ4->ZSTD, 6B prefix)      │  └───────────────────────┘
│   • cf_index (0x02, UDT,  4 KiB, LZ4,       9B prefix+GIN)  │
│   • cf_meta  (0x03, UDT,  4 KiB, LZ4,       Catalog PB)     │
│   • cf_sys   (plain,      4 KiB, LZ4,       Watermarks/CAGG)│
│   • cf_blob  (non-UDT,    4 KiB, min=1024B, TOAST BlobDB)   │
│   • cf_kv    (non-UDT,    4 KiB, 14b Bloom, TTL KV Engine)  │
└─────────────────────────────────────────────────────────────┘
          ▲                                         ▲
          │  Unified Governance & Spill Planes      │
          ├─────────────────────────────────────────┤
          │  src/runtime/: RootMemoryPool (10 rows) │
          │  • SpillEngine • CooperativeScheduler   │
          └─────────────────────────────────────────┘
```

---

## 2. Core Architectural Principles

1. **Authoritative Row/Blob/KV Store, Five Unified Sidecars**: RocksDB (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`, `cf_blob`, `cf_kv`, plus `default` sentinel; On-Disk Format v2 `meta:format_version = "2"`) is the authoritative store. All **5 sidecar engines** live in `rocksql_sidecars` (`columnar`, `vector_index`, `text_index`, `graph_index`, `spatial_index`) sharing `src/sidecar/` (`SidecarEngine`, `SidecarEngineRegistry`, `SidecarIndexManagerBase<Derived, IndexT>`, `ArtifactIoGate`, `MvccPkDeltaMap`, `SidecarBinaryFrame` v2) and `SidecarSyncDriver` — orchestrated through `SidecarCoordinator` and `Database::FlushSidecar(SidecarKind)`. All 5 pass real `fork() + execve()` `SIGKILL` recovery.
2. **Format-Agnostic Scan Contracts & Zero-Boxing I/O**: `PhysicalSeqScan` accesses row and 3-mode PAX storage through `TableScanSession` (`src/execution/scan/table_scan_session.hpp`). All 4 secondary sidecar scan operators share `SidecarScanHelper`. PG Wire runs strictly pure-`DataChunk` end-to-end, and embedded callers have `Session::ExecuteChunks()`.
3. **Open-Closed 7-Index-AM Metadata (`pg_am` = 9 Rows)**: `IndexCatalogEntryPb` lifts `sidecar_artifact_id` to top level and uses `oneof am_spec` across `Hnsw`, `Bm25`, `Trigram`, `Graph`, `Gin`, and `Spatial` (`nullptr` for `B-Tree`). `pg_am` exposes 2 table AMs (`heap`, `pax`) + 7 index AMs (`btree`, `hnsw`, `bm25`, `trigram`, `graph`, `gin`, `gist`).
4. **Unified Memory & 2-Thread Maintenance Governance**: `RootMemoryPool` enforces a single atomic RAM ceiling across **12 `MemoryPoolKind` enums / 10 `rocksql_memory_pools` rows** (including `graph_index` and `spatial_index`). `ResourceScheduler` collapses 6 idle OS threads down to **2 threads** (`maint_coord_thread_` timer-wheel multiplexing 5 `MaintenanceTaskId` slots asynchronously on `L2_OLAP` + dedicated `gc_thread_`).
5. **Multi-Layer `Session` Facade & `GlobalRuntimeConfig`**: `Session` delegates cleanly to focused collaborators; `GlobalRuntimeConfig` centralizes the 8 non-logging `GLOBAL_ADMIN` atomic knobs with lock-free reads and outside-lock observers.
6. **Compile-Time Architectural Firewalls**: Built as a **7-library acyclic CMake DAG** while declarative `scripts/check_layer_deps.py` (`552` LOC) enforces **24 logical modules**, **12 third-party confinement rules**, **0 SCCs**, and **0 `> 2,500`-LOC human-authored TUs** (`333` headers / `389` TUs).

---

## 3. 24 Logical Modules in a 7-Library Acyclic CMake DAG

RockSQL organizes `src/` into **24 strictly acyclic logical modules** compiled into **7 static libraries** (`CMakeLists.txt`) linked into `rocksql-server` (`src/main.cpp`):

```text
rocksql_common          (src/common/{base,types,obs,vector}/, src/text/, src/notify/, src/runtime/;
                         PUBLIC: fmt, xxHash, unordered_dense; PRIVATE: spdlog, simdjson, re2, geos_c, lz4, zstd)
  └── rocksql_storage   (src/storage/, src/txn/, src/catalog/; PRIVATE: RocksDB, protobuf)
        ├── rocksql_sidecars  (src/sidecar/, src/columnar/, src/vector_index/, src/text_index/,
        │                      src/graph_index/, src/spatial_index/; PRIVATE: protobuf, lz4, zstd)
        └── rocksql_core      (src/function/, src/plan/)
              ├── rocksql_execution (src/execution/; PUBLIC: rocksql_core, rocksql_sidecars)
              └── rocksql_frontend  (src/parser/, src/binder/, src/optimizer/; PRIVATE: libpg-query)
                    └── rocksql_server (src/ddl/, src/server/; PRIVATE: CLI11, asio, zlib, expat, libzip)
                          └── rocksql-server (executable)
```

*(Note: `rocksql_execution` has zero `protobuf::libprotobuf` dependency; `rocksql_frontend` has zero dependency on `rocksql_sidecars` or `rocksql_execution`.)*

### Library Catalog

| # | Target | `PUBLIC` Engine Deps | `PRIVATE` Third-Party | Logical Modules & Primary Components |
|---|---|---|---|---|
| 1 | `rocksql_common` | *(none)* | `spdlog`, `simdjson`, `re2`, `GEOS::geos_c`, `lz4`, `zstd` | `common/{base,types,obs,vector}` (incl. `geometry_geos.cpp`, `jsonpath_*.cpp`, `time_bucket_math.cpp`, `cagg_types.hpp`, `TeeRocksLogger` via `logging`), `text/`, `notify/`, `runtime/` |
| 2 | `rocksql_storage` | `rocksql_common` | `RocksDB::rocksdb`, `protobuf::libprotobuf` | `storage/` (`RocksEngine`, `KvStore`, `toast_codec`), `txn/` (MVCC, `TxnCaggDirtyTracker`, Group Commit, SSI, `LockManager`), `catalog/` (`catalog_codec*.cpp`, `partition_directory`, `pax_segment_ledger`, 44 virtual `pg_catalog/` views) |
| 3 | `rocksql_sidecars` | `rocksql_storage` | `protobuf::libprotobuf`, `lz4`, `zstd` | `sidecar/` (`SidecarEngine`, `SidecarIndexManagerBase`, `ArtifactIoGate`, `MvccPkDeltaMap`, `SidecarBinaryFrame` v2), `columnar/` (PAX v2, 8 codecs, 3 modes), `vector_index/`, `text_index/`, `graph_index/`, `spatial_index/` |
| 4 | `rocksql_core` | `rocksql_storage` | *(none)* | `function/` (283 registered descriptors incl. `kv`, `geometry*`, `agg_timeseries`, `sql_json`, `jsonpath`), `plan/` (binder-free physical IR: 5-header `physical_plan_*.hpp`, `kv_plan.hpp`, `point_plan.hpp`, `explain`) |
| 5 | `rocksql_execution` | `rocksql_core`, `rocksql_sidecars` | *(none)* | `execution/` (`ExpressionExecutor`, `scan/`, `operators/` incl. `gapfill`, `json_table`, `spatial_join`, `partition_append`, `append_only_write_buffer`, `cagg_dirty_hook`, `fk_enforcer{,_check,_cascade,_cold}`, `inline_index_eval`, `StatsAnalyzer`) |
| 6 | `rocksql_frontend` | `rocksql_core` | `unofficial::libpg-query` | `parser/` (`parse_ddl_matview`, `parse_json`, etc.), `binder/` (`bind_ddl_partition`, `bind_ddl_matview`, `bind_json*`, `bound_expr_utils`, `predicate_implication`), `optimizer/` (RBO, `time_bucket_pushdown`, `partition_pruning`, DPhyp CBO, Spatial/GIN candidates, `PointPlanner`, `PspDispatcher`) |
| 7 | `rocksql_server` | `rocksql_frontend`, `rocksql_execution` | `CLI11`, `asio`, `zlib`, `expat`, `libzip` | `ddl/` (`ddl_partition_executor`), `server/` (`Database`, `GlobalRuntimeConfig`, `ResourceScheduler`, `SidecarCoordinator`, `online_storage_ops`, `PartitionLifecycleManager`, `TieredStorageManager`, `AppendOnlyStorageManager`, `ContinuousAggManager`, `KvDirectPlanner`, `copy/`, `wire/`) |

For the complete inter-module dependency matrix, header fan-in limits, and compile-firewall rule catalog, see [Compile-Time Architecture Firewalls](./compile-firewalls.md).

---

## 4. End-to-End Request Lifecycles

### 4.1 Query Execution Lifecycle

1. **Ingress & Scheduling**: `PgConnection` parses PostgreSQL v3 Simple (`Q`), Extended (`Parse`/`Bind`/`Describe`/`Execute`/`Sync`), `COPY` (`'d'`/`'c'`/`'f'`), and async `NOTIFY` (`'A'`) traffic on the Asio I/O reactor (`src/server/wire/`) and submits work onto `CooperativeScheduler` (`WorkloadTier::L0_OLTP`, demoting dynamically to `L2_OLAP` via `QueryExecutionBudget`).
2. **Metadata Locking & Snapshot Acquisition**: `MdlExtractor` / `MetadataLockPlanner` acquires table/schema MDL modes (`ACCESS_SHARE`, `ROW_EXCLUSIVE`, `SHARE_UPDATE_EXCLUSIVE` for `ANALYZE` and online sidecar backfills, `ACCESS_EXCLUSIVE` for schema-altering DDL). `SessionTxnController` + `TxnStatementScope` begins or refreshes the MVCC snapshot (`read_ts`).
3. **Plan Cache, Binding & Optimization**: `ExtendedQueryRegistry` probes `PlanCacheManager` (bounded per-session LRU, invalidated per table via `schema_epoch`, `topology_epoch`, `storage_generation_epoch`, `cagg_epoch`, and `MatviewEpochDep`). On cache miss: `Parser` -> `Binder` -> `LogicalPlanner` -> `Optimizer` (RBO + DPhyp CBO + cost-based selection across `ROW_ROCKSDB`, `COLUMNAR_PAX`, `B-Tree`, `GIN`, `HNSW`, `BM25`, `Trigram`, and `GiST` + `PhysicalOptimizer` + `PointPlanner`).
4. **Execution & Streaming**:
   - **OLTP & KV Fast Paths**: Single-key PK `SELECT`/`INSERT`/`UPDATE`/`DELETE` bypass pipeline construction via `PointExecutor`; `cf_kv` calls bypass binding/optimization via `KvDirectPlan`.
   - **Vectorized Pipeline DAG**: General queries lower via `PipelineBuilder` into `DagScheduler` over `1,024`-row `DataChunk`s, using `TableScanSession` (RowStore vs. 3-mode PAX), `SidecarScanHelper` (HNSW/BM25/Trigram/GiST), Runtime Filters, `SPATIAL_JOIN`, `Gapfill`, `JSON_TABLE`, and `SpillEngine`, streamed back through pure-`DataChunk` `QueryStreamRunner` / `SessionCopyCoordinator`.

### 4.2 Write, Pipelined Group Commit & Sidecar Sync

1. **Buffered Writes & Row Locks**: DML operators acquire row locks (`LockManager`, escalating non-blockingly at `5,000` held row locks per `(txn, table)`) and stage mutations in `TxnWriteBuffer` (spilling via `SpillEngine` above `txn_buffer_spill_bytes`, default `16 MiB`). Under `SERIALIZABLE`, `SsiManager` tracks `SIRead` locks and rw-antidependencies; `NOTIFY` payloads buffer transactionally inside `Transaction` until commit.
2. **Pipelined Group Commit (`TxnManager`)**: Concurrent writers coalesce into Leader-Follower commit batches (up to `64` txns or `4 MiB`; large txns stream via `cf_sys["pending_large_txn:*"]`):
   - Validates write-write conflicts, stamps `commit_ts`, updates `cf_sys["meta:last_commit_ts"]`, and writes `StorageWriteBatch` to RocksDB.
   - Runs decoupled coalesced `RocksEngine::SyncWAL()` with lock-free `synced_ts_` piggybacking and adaptive coalescing.
   - Publishes `CommitWatermarkTracker::Complete(commit_ts)`, pushes subscribed table deltas into `ChangeStream` (`64 MiB` ring), dispatches committed `NOTIFY` messages to `NotificationBroker`, invokes the unified post-commit `SidecarDdlOp` callback, and calls `SidecarCoordinator::WakeAllSync()`.
3. **Async Sidecar Ingestion & Compaction**: All five sidecar engines run cooperatively via `SidecarSyncDriver` at `WorkloadTier::L1_INTERACTIVE` (guaranteed lost-wakeup-free via `sync_requested_` + Dekker re-check) and run background compaction at `WorkloadTier::L2_OLAP` during GC and `VACUUM`.

### 4.3 Startup, Crash Recovery & Graceful Shutdown (`src/server/database.cpp`)

`Database::Open` enforces deterministic startup/recovery order and `Database::~Database` reverses teardown strictly:

```text
  Database::Open(DbConfig)
   ├── 1. Normalize budgets (`total_memory_budget_bytes`: 10% headroom, 15% WBM, 75% elastic pool)
   ├── 2. RocksEngine::Open(data_dir)
   │        • Opens 6 active CFs + default (Format v2: meta:format_version = "2"); harmonizes UDT CFs
   ├── 3. Sweep stale `.spill` files in `<data_dir>/tmp` (after RocksDB exclusive LOCK acquired)
   ├── 4. Construct `KvStore`, `RootMemoryPool` (+ elastic BlockCache hook), `SpillEngine`, `NotificationBroker`
   ├── 5. Construct `TxnManager`
   │        • Recovers `global_ts` from `cf_sys["meta:last_commit_ts"]`
   │        • Rolls back any crashed `cf_sys["pending_large_txn:*"]` chunked pre-writes
   ├── 6. Catalog::Load(engine)
   │        • Loads UDT `cf_meta` (`0x03`), `SequenceManager`, `StatsManager`, `DeferredDropQueue`
   │        • Bootstraps `public` (`schema_id = 1`) on fresh cluster
   ├── 7. Construct `SessionRegistry`, `ResourceScheduler` (2-thread runtime),
   │      `SidecarCoordinator` (5 engines: Columnar, Vector, Text, Graph, Spatial),
   │      `PartitionLifecycleManager`, `TieredStorageManager`, `AppendOnlyStorageManager`, `ContinuousAggManager`
   │        • Wires unified post-commit mutation/DDL (`SidecarDdlOp`), deferred-drop, & watermark hooks
   ├── 8. SidecarCoordinator::RecoverAllOnOpen()
   │        • Recovers all 5 sidecars in deterministic order (Zero-WAL tail replay or rebuild)
   └── 9. Emit `RSQL_LOG(OPS, INFO, "database_opened", ...)` BEFORE starting `maint_coord_thread_` + `gc_thread_`

  Database::~Database()
   ├── 1. ResourceScheduler::Stop()  (joins background maintenance & cooperative scheduler threads)
   ├── 2. Detach all cross-subsystem callbacks on `TxnManager` and `Catalog`; flush dirty `stats_mut:*`
   ├── 3. SidecarCoordinator::FlushAndStopAll()
   ├── 4. ChangeStream::Close() -> RootMemoryPool::ClearElasticCacheHook()
   └── 5. Reverse member teardown: Sidecars -> Catalog -> NotificationBroker -> SessionRegistry
          -> TxnManager -> SpillEngine -> RootMemoryPool -> RocksEngine
```

---

## 5. Third-Party Dependency Stack (`vcpkg.json`)

| Dependency | Linkage Scope | Role in RockSQL |
|---|---|---|
| `rocksdb` (`lz4`, `zstd`) | `PRIVATE` to `rocksql_storage` | 6-active-CF (+ `default` sentinel) UDT + BlobDB + TTL KV LSM-Tree (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`, `cf_blob`, `cf_kv`) |
| `geos` (`GEOS::geos_c`) | `PRIVATE` to `rocksql_common` | GEOS 3.15 C-API spatial geometry predicates & constructive ops confined strictly to `src/common/types/geometry_geos.cpp` (C++ API banned) |
| `lz4` | `PRIVATE` to `rocksql_common`, `rocksql_sidecars` (+ RocksDB) | Fast compression for RocksDB, `TOAST`, `SpillEngine` blocks, and PAX v2 Mini-Blocks |
| `zstd` | `PRIVATE` to `rocksql_common`, `rocksql_sidecars` (+ RocksDB) | High-density compression for RocksDB `cf_data`, `TOAST`, `SpillEngine`, PAX v2 Mini-Blocks, and the embedded Jieba dictionary |
| `protobuf` | `PRIVATE` to `rocksql_storage`, `rocksql_sidecars` | Binary schema-versioned serialization for `cf_meta` (`catalog.proto`), PAX v2 footers, and `manifest.pb` (`columnar.proto`) — decoupled from `rocksql_execution` |
| `libpg-query` | `PRIVATE` to `rocksql_frontend` | PostgreSQL's native SQL lexer/parser (`unofficial-libpg-query`) |
| `simdjson` | `PRIVATE` to `rocksql_common` | High-speed On-Demand RFC 8259 JSON parser for Binary JSONB ingestion |
| `re2` | `PRIVATE` to `rocksql_common` | Linear-time regex engine (`~`, `~*`, `regexp_replace`, `regexp_match`) immune to catastrophic backtracking |
| `xxhash` | `PUBLIC` on `rocksql_common` | `XXH3-64` checksums for PAX Mini-Blocks, PAX footers, `.del` files, spill blocks, and hash-join/hash-agg kernels |
| `unordered-dense` | `PUBLIC` on `rocksql_common` | `ankerl::unordered_dense` flat open-addressed hash maps/sets across optimizer, execution, txn, and sidecar engines |
| `fmt` | `PUBLIC` on `rocksql_common` | Type-safe string formatting across all modules |
| `spdlog` | `PRIVATE` to `rocksql_common` | Structured logging backend strictly confined to `src/common/obs/logging.cpp` (`stderr` + optional 50 MiB × 5 rotating file sink) |
| `asio` | `PRIVATE` to `rocksql_server` | Multi-Reactor async TCP + `AF_UNIX` Unix Domain Socket server for PostgreSQL v3 wire protocol |
| `cli11` | `PRIVATE` to `rocksql_server`, `rocksql_bench_macro` | CLI flags, environment variable binding, and config-file parsing for `rocksql-server` and macro benchmarks |
| `libzip`, `expat`, `zlib` | `PRIVATE` to `rocksql_server` | Streaming XLSX workbook zip/XML import and export strictly confined to `src/server/copy/copy_xlsx.cpp` |
| `gtest` | `PRIVATE` to test binaries | GoogleTest unit & embedded integration test suites (`BUILD_TESTING=ON`) |
| `benchmark` | `PRIVATE` to Layer 1 microbenchmark binaries | Google Benchmark C++ microbenchmark harness (`ROCKSQL_BUILD_BENCHMARKS=ON`, excluded from `ctest` and sanitizer presets) |
