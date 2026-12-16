# RockSQL System Architecture

RockSQL is a single-node, PostgreSQL-compatible **HTAP** (Hybrid Transactional/Analytical Processing) and multi-modal search relational database engine written in **C++20**. It pairs a strongly consistent, MVCC/SSI transactional row store built on RocksDB User-Defined Timestamps (UDT) with four asynchronous, `ChangeStream`-driven sidecar engines — native **PAX columnar replicas**, **HNSW vector indexes**, **BM25/Trigram inverted text indexes**, and **CSR/CSC graph indexes** — coordinated under hierarchical memory governance, cooperative multi-tier scheduling, and strict compile-time module firewalls.

Related documentation:
- [Documentation Hub](../README.md)
- [Compile-Time Architecture Firewalls](./compile-firewalls.md)
- [Unified Sidecar Framework](./sidecar-framework.md)
- [RocksDB Row Store](../storage/row-store.md)
- [Server Lifecycle](../server/server-lifecycle.md)

---

## 1. End-to-End Dataflow

RockSQL serves low-latency OLTP transactions, vectorized OLAP analytics, ANN vector search, full-text BM25/BM25F search (English + built-in C++20 Jieba Chinese tokenization), Trigram `LIKE`/`ILIKE`/regex/similarity search, extended `COPY` bulk streaming (`TEXT`/`CSV`/`JSONL`/`XLSX`), and transactional `LISTEN`/`NOTIFY` from a single process without duplicating transaction management or compromising snapshot isolation:

```text
                         PostgreSQL v3 Wire Clients (psql, psycopg, JDBC)
                                                │
                                        TCP / Unix Socket
                                                ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  rocksql_server  (Multi-Reactor Asio TCP/UDS -> PgServer -> PgConnection)              │
│   • PgConnection core + pg_connection_copy_notify (COPY frames & async NOTIFY 'A')     │
│   • Session facade -> SessionTxnController | ExtendedQueryRegistry                     │
│                     | QueryStreamRunner    | SessionCopyCoordinator                    │
│   • Metadata Locking (MDL) • PlanCacheManager • GucRegistry • SidecarCoordinator       │
└───────────────────────────────┬───────────────────────────────────┬────────────────────┘
                                │ SQL Frontend (`rocksql_frontend`) │ Pub/Sub (`src/notify/`)
                                ▼                                   ▼
┌──────────────────────────────────────────────────────────┐  ┌──────────────────────────┐
│  src/parser/ (libpg-query) -> src/binder/ -> optimizer/  │  │  NotificationBroker      │
│   • LogicalPlanner + RBO + DPhyp CBO + PhysicalOptimizer │  │   • Transactional NOTIFY │
│   • 4-AM scan candidates: Seq/PAX/B-Tree/HNSW/BM25/Trgm  │  │   • Async wire wakeups   │
│   • Emits binder-free src/plan/ IR (`rocksql_core`)      │  └──────────────────────────┘
└──────────────────┬───────────────────────┬───────────────┘
                   │ Simple OLTP PK Point  │ General Vectorized DAG
                   ▼                       ▼
┌───────────────────────────────────┐ ┌──────────────────────────────────────────────────┐
│  PointExecutor (Zero-Pipeline)    │ │  rocksql_execution  (DagScheduler)               │
│   • Single-key PK lookup / INSERT │ │   • Vectorized 1,024-row DataChunks + Morsels    │
│     / UPDATE / DELETE             │ │   • Runtime Filter Pushdown + AQE                │
└──────────────────┬────────────────┘ │   • TableScanSession (RowStore vs ColumnarScan)  │
                   │                  │   • SidecarScanHelper (HNSW / BM25 / Trigram)    │
                   ▼                  └──────────┬────────────────────────┬──────────────┘
┌────────────────────────────────────────────────┴────────────┐           │
│  src/txn/     (MVCC, Group Commit, LockManager, SSI, GC)    │           ▼
│   • TxnWriteBuffer (RAM + SpillEngine)                      │  ┌───────────────────────┐
│   • CommitWatermarkTracker (Global TSO / VisibleTs)         │  │  4 Sidecar Engines    │
│   • TxnDdlJournal (unified SidecarDdlOp / DeferredDropOp)   │  │  (SidecarSyncDriver   │
│   • Post-Commit ChangeStream (64 MiB Bounded Ring) ─────────┼─►│   + SidecarEngine):   │
└─────────────────────────────┬───────────────────────────────┘  │  • src/columnar/      │
                              │                                  │    PAX Replicas       │
                              ▼                                  │  • src/vector_index/  │
┌─────────────────────────────────────────────────────────────┐  │    HNSW + Quant       │
│  rocksql_storage  (RocksEngine Pimpl — 4-CF UDT RocksDB)    │  │  • src/text_index/    │
│   • cf_data  (0x01, UDT, 16 KiB, LZ4->ZSTD, 6B prefix)      │  │    BM25F + Trigram    │
│   • cf_index (0x02, UDT,  4 KiB, LZ4,       9B prefix)      │  │  • src/graph_index/   │
│   • cf_meta  (0x03, UDT,  4 KiB, LZ4,       Catalog PB)     │  │    CSR/CSC Graph      │
│   • cf_sys   (plain,      4 KiB, LZ4,       Watermarks)     │  └───────────────────────┘
└─────────────────────────────────────────────────────────────┘
          ▲                                         ▲
          │  Unified Governance & Spill Planes      │
          ├─────────────────────────────────────────┤
          │  src/runtime/: RootMemoryPool (8 Tiers) │
          │  • SpillEngine • CooperativeScheduler   │
          └─────────────────────────────────────────┘
```

---

## 2. Core Architectural Principles

1. **Authoritative Row Store, Asynchronous Sidecars**: RocksDB (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`) is the single source of transactional truth. All four sidecar engines — PAX columnar replicas (`src/columnar/`), HNSW vector indexes (`src/vector_index/`), BM25/Trigram inverted indexes (`src/text_index/`), and CSR/CSC graph indexes (`src/graph_index/`) — share `SidecarSyncDriver` (Dekker lost-wakeup-free cooperative sync and drain) and implement `SidecarEngine`, orchestrated through `SidecarCoordinator` (`src/server/sidecar_coordinator.{hpp,cpp}`). Sidecars never block OLTP commits and preserve exact MVCC/RYOW semantics via row-store or ephemeral-snapshot fallbacks.
2. **Format-Agnostic Scan Contracts**: `PhysicalSeqScan` interacts with row and PAX storage solely through `TableScanSession` (`src/execution/scan/table_scan_session.hpp`). Vector, BM25, and Trigram scan operators share MVCC catch-up gating, batched base-row verification, RYOW overlays, and full-table fallback through `SidecarScanHelper` (`src/execution/operators/sidecar_scan_helper.{hpp,cpp}`), while graph functions also reuse `SidecarScanHelper::ScanUncommittedTableRows` via `ExecGraphQueryAdapter`.
3. **Open-Closed 5-Access-Method Index Metadata**: `IndexCatalogEntry` carries a lifted `sidecar_artifact_id` and an immutable `std::shared_ptr<const IndexAmSpec> am_spec` (`nullptr` for B-Tree), with `HnswIndexSpec`, `Bm25IndexSpec`, `TrigramIndexSpec`, `GraphIndexSpec`, and the static `IndexAmDescriptor` registry localized to `src/catalog/index_am.{hpp,cpp}`. Adding a future index AM leaves `catalog_types.hpp` closed for modification.
4. **Unified Memory & Compute Governance (`src/runtime/`)**: `RootMemoryPool` (`src/runtime/memory_pool.hpp`) enforces a single atomic RAM ceiling across 8 tiers (`OLTP_SHIELDED`, `OLAP_SPILLABLE`, `NON_SPILLABLE`, `TXN_WRITE`, `COLUMNAR_CACHE`, `VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`) with hysteresis-guarded elastic RocksDB `BlockCache` resizing. `CooperativeScheduler` (`src/runtime/cooperative_scheduler.hpp`) multiplexes `L0_TXN_CONTROL`, `L0_OLTP`, `L1_INTERACTIVE` (including sidecar sync workers), and `L2_OLAP` (analytical pipelines, sidecar backfills, parallel graph analytics, and compaction) with `ScopedBlockingWait` (`src/common/obs/blocking_wait_scope.hpp`) elastic thread compensation.
5. **Multi-Layer `Session` Facade**: `Session` (`src/server/session.{hpp,cpp}`) preserves a stable public API for `PgConnection` and embedded callers while delegating state to 4 focused collaborators destroyed in deterministic reverse order: `SessionCopyCoordinator` -> `QueryStreamRunner` -> `ExtendedQueryRegistry` -> `SessionTxnController` -> `SessionNotifyState` -> `SessionActivity`.
6. **Compile-Time Architectural Firewalls**: The codebase builds as a coarse **6-library acyclic CMake DAG** while modular `scripts/check_layer_deps.py` enforces fine-grained **19-module `#include` boundaries with 0 strongly connected components (SCCs)** and a non-blocking `[WARN]` advisory for human-authored TUs exceeding 2,500 lines (baseline **0 warnings**).

---

## 3. 19 Logical Modules in a 6-Library Acyclic CMake DAG

RockSQL organizes `src/` into **19 strictly acyclic logical modules** compiled into **6 coarse static libraries** (`CMakeLists.txt`) linked into the `rocksql-server` executable (`src/main.cpp`):

```text
rocksql_common        (src/common/{base,types,obs,vector}/ + src/text/ + src/notify/ + src/runtime/;
                       PUBLIC: fmt, xxHash, unordered_dense; PRIVATE: spdlog, simdjson, re2, lz4, zstd)
  └── rocksql_storage (src/storage/ + src/txn/ + src/catalog/; PRIVATE: RocksDB, protobuf)
        └── rocksql_core (src/function/ + src/plan/)
              ├── rocksql_execution (src/columnar/ + src/vector_index/ + src/text_index/ + src/graph_index/ + src/execution/;
              │                      PRIVATE: protobuf, lz4, zstd)
              └── rocksql_frontend  (src/parser/ + src/binder/ + src/optimizer/; PRIVATE: libpg-query)
                    └── rocksql_server (src/ddl/ + src/server/; PRIVATE: CLI11, asio, zlib, expat, libzip)
                          └── rocksql-server (executable)
```

### Library Catalog

| # | Target | `PUBLIC` Engine Deps | `PUBLIC` Third-Party | `PRIVATE` Third-Party | Logical Modules & Primary Components |
|---|---|---|---|---|---|
| 1 | `rocksql_common` | *(none)* | `fmt`, `xxHash`, `unordered_dense` | `spdlog`, `simdjson`, `re2`, `lz4`, `zstd` | • `src/common/`: zero-root 4-tier leaf (`base/`, `types/` incl. `Value`/`LogicalType`/JSONB/vector codecs, `obs/` incl. `logging`/`flight_recorder`/`session_activity`/`engine_telemetry`/`blocking_wait_scope`, `vector/` incl. `Vector`/`DataChunk`/`ValidityMask`)<br>• `src/text/`: tokenizers, built-in C++20 Jieba + generated dict asset (`assets/jieba_dict_data.cpp`), BM25 & Trigram query compilers (`trigram_dnf.hpp`)<br>• `src/notify/`: `NotificationBroker`, `NotifyMailbox`, `SessionNotifyState`<br>• `src/runtime/`: `RootMemoryPool`, `SpillEngine`, `CooperativeScheduler`, `WorkloadBudget`, `TupleDataCollection`/`RowLayout`/`HashTable`, `SidecarSyncDriver`, `SidecarEngine` |
| 2 | `rocksql_storage` | `rocksql_common` | *(inherited)* | `RocksDB::rocksdb`, `protobuf::libprotobuf` | • `src/storage/`: `RocksEngine` Pimpl, `StorageAccess`, `KeyCodec`, `RowCodec`, `ScanPredicate`<br>• `src/txn/`: `Transaction`, `TxnManager`, `TxnWriteBuffer`, `LockManager`, `SsiManager`, `CommitWatermarkTracker`, `ChangeStream`, `MvccGc`, `TxnDdlJournal` (`SidecarDdlOp`)<br>• `src/catalog/`: MVCC `cf_meta` `Catalog`/`CatalogStore`/`CatalogCodec`, `IndexAmDescriptor`/`IndexAmSpec`, `SequenceManager`, `StatsManager`, `DeferredDropQueue`, virtual `pg_catalog/` (`pg_live_catalog_tables.cpp`, `rocksql_telemetry_views.cpp`, `static_tables.cpp`, `empty_views.cpp`, `pg_formatters.cpp`) |
| 3 | `rocksql_core` | `rocksql_storage` | *(inherited)* | *(none)* | • `src/function/`: immutable `FunctionRegistry`, `FunctionContext`, unified `builtins/` (incl. vector, fulltext, trigram, notify, jsonb, array, composite)<br>• `src/plan/`: pure binder-free physical IR (`plan_types`, `physical_expr`, `physical_plan`, `const_eval`, `explain`) |
| 4 | `rocksql_execution` | `rocksql_core` | *(inherited)* | `protobuf::libprotobuf`, `lz4`, `zstd` | • `src/columnar/`: PAX segments, `DeltaStore`, `ColumnarReplica`, `ColumnarManager`<br>• `src/vector_index/`: `HnswGraph`, `HnswFormat`, `vector_quant` (FP16/SQ8/BQ), `VectorDeltaStore`, `VectorIndex`/`Manager`<br>• `src/text_index/`: `Bm25Segment`, `bm25_cursor` (Block-Max WAND), `trigram_cursor` (DNF Leapfrog & Jaccard WAND), `TextDeltaStore`, `TextIndex`/`Manager`<br>• `src/graph_index/`: `GraphSegment` (CSR/CSC Format v2), `GraphNodeDict`/`GraphLabelDict`, `GraphDeltaStore`/`GraphRyowOverlay`, `GraphReadView`, traversal & parallel analytics, `GraphIndex`/`Manager`<br>• `src/execution/`: `ExpressionExecutor`, `scan/`, `operators/` (incl. `SidecarScanHelper` & 3 sidecar scan ops), `ExecGraphQueryAdapter`, `PointExecutor`, `PipelineBuilder`, `DagScheduler`, `ParallelGather`, `RuntimeFilter`, `FkEnforcer`, `StatsAnalyzer`, `PerfProfiler` |
| 5 | `rocksql_frontend` | `rocksql_core` | *(inherited)* | `unofficial::libpg-query` | • `src/parser/`: PostgreSQL SQL parser Pimpl (`parse_stmt`, `parse_dml`, `parse_utility`, `parse_ddl`, `parse_expr`), AST, formatter<br>• `src/binder/`: name/type resolver (`binder`, `bind_select`, `bind_dml`, `bind_ddl`, `bind_ddl_index`, `bind_ddl_alter`, `bind_expr*`, `bind_functions`), `ParsedExprCache`<br>• `src/optimizer/`: `LogicalPlanner`, `analysis/`, `rewrites/` (incl. 3-TU `constraint_rewrites*`), `cbo/`, `physical/` (`physical_scan_candidates`, `physical_vector_candidates`, `physical_bm25_candidates`, `physical_trigram_candidates`, joins, agg, DML), `PointPlanner`, `PspDispatcher` |
| 6 | `rocksql_server` | `rocksql_frontend`, `rocksql_execution` | *(inherited)* | `CLI11`, `asio`, `zlib`, `expat`, `libzip` | • `src/ddl/`: `DdlContext` (embedding `EngineServices`), `DdlExecutor`, `AlterTableExecutor`<br>• `src/server/`: `Database`, `SidecarCoordinator`, `Session` facade + `SessionTxnController`/`ExtendedQueryRegistry`/`QueryStreamRunner`/`SessionCopyCoordinator`, `PlanCacheManager`, `MdlExtractor`, `MetadataLockPlanner`, `GucRegistry`, `ResourceScheduler`, `CliConfig`, `copy/` (`TEXT`/`CSV`/`JSONL`/`XLSX`), `wire/` (`PgServer`, `PgConnection` + `pg_connection_copy_notify`) |

For the complete inter-module dependency matrix, header fan-in limits, and compile-firewall rule catalog, see [Compile-Time Architecture Firewalls](./compile-firewalls.md).

---

## 4. End-to-End Request Lifecycles

### 4.1 Query Execution Lifecycle

1. **Ingress & Scheduling**: `PgConnection` parses PostgreSQL v3 Simple (`Q`), Extended (`Parse`/`Bind`/`Describe`/`Execute`/`Sync`), `COPY` (`'d'`/`'c'`/`'f'`), and async `NOTIFY` (`'A'`) traffic on the Asio I/O reactor (`src/server/wire/`) and submits work onto `CooperativeScheduler` (`WorkloadTier::L0_OLTP`, demoting dynamically to `L2_OLAP` via `QueryExecutionBudget`).
2. **Metadata Locking & Snapshot Acquisition**: `MdlExtractor` / `MetadataLockPlanner` acquires table/schema MDL modes (`ACCESS_SHARE`, `ROW_EXCLUSIVE`, `SHARE_UPDATE_EXCLUSIVE` for `ANALYZE` and online sidecar backfills, `ACCESS_EXCLUSIVE` for schema-altering DDL). `SessionTxnController` + `TxnStatementScope` begins or refreshes the MVCC snapshot (`read_ts`).
3. **Plan Cache, Binding & Optimization**: `ExtendedQueryRegistry` probes `PlanCacheManager` (bounded per-session LRU, invalidated per table via `schema_epoch` and sidecar state). On cache miss: `Parser` -> `Binder` -> `LogicalPlanner` -> `Optimizer` (RBO + DPhyp CBO + cost-based selection across `ROW_ROCKSDB`, `COLUMNAR_PAX`, `B-Tree`, `HNSW`, `BM25`, and `Trigram` + `PhysicalOptimizer` + `PointPlanner`).
4. **Execution & Streaming**:
   - **OLTP Fast Path**: Single-key PK `SELECT`/`INSERT`/`UPDATE`/`DELETE` bypasses pipeline construction via `PointExecutor`.
   - **Vectorized Pipeline DAG**: General queries lower via `PipelineBuilder` into `DagScheduler` over `1,024`-row `DataChunk`s, using `TableScanSession` (RowStore vs. PAX), `SidecarScanHelper` (HNSW/BM25/Trigram), Runtime Filters, and `SpillEngine`, streamed back through `QueryStreamRunner` / `SessionCopyCoordinator`.

### 4.2 Write, Pipelined Group Commit & Sidecar Sync

1. **Buffered Writes & Row Locks**: DML operators acquire row locks (`LockManager`, escalating non-blockingly at `5,000` held row locks per `(txn, table)`) and stage mutations in `TxnWriteBuffer` (spilling via `SpillEngine` above `txn_buffer_spill_bytes`, default `16 MiB`). Under `SERIALIZABLE`, `SsiManager` tracks `SIRead` locks and rw-antidependencies; `NOTIFY` payloads buffer transactionally inside `Transaction` until commit.
2. **Pipelined Group Commit (`TxnManager`)**: Concurrent writers coalesce into Leader-Follower commit batches (up to `64` txns or `4 MiB`; large txns stream via `cf_sys["pending_large_txn:*"]`):
   - Validates write-write conflicts, stamps `commit_ts`, updates `cf_sys["meta:last_commit_ts"]`, and writes `StorageWriteBatch` to RocksDB.
   - Runs decoupled coalesced `RocksEngine::SyncWAL()` with lock-free `synced_ts_` piggybacking and adaptive coalescing.
   - Publishes `CommitWatermarkTracker::Complete(commit_ts)`, pushes subscribed table deltas into `ChangeStream` (`64 MiB` ring), dispatches committed `NOTIFY` messages to `NotificationBroker`, invokes the unified post-commit `SidecarDdlOp` callback, and calls `SidecarCoordinator::WakeAllSync()`.
3. **Async Sidecar Ingestion & Compaction**: All four sidecar managers run cooperatively via `SidecarSyncDriver` at `WorkloadTier::L1_INTERACTIVE` (guaranteed lost-wakeup-free via `sync_requested_` + Dekker re-check) and run background compaction at `WorkloadTier::L2_OLAP` during GC and `VACUUM`.

### 4.3 Startup, Crash Recovery & Graceful Shutdown (`src/server/database.cpp`)

`Database::Open` enforces deterministic startup/recovery order and `Database::~Database` reverses teardown strictly:

```text
  Database::Open(DbConfig)
   ├── 1. Normalize budgets (`total_memory_budget_bytes`: 10% headroom, 15% WBM, 75% elastic pool)
   ├── 2. RocksEngine::Open(data_dir)
   │        • Opens 4 active CFs + default; harmonizes MANIFEST `full_history_ts_low` across UDT CFs
   ├── 3. Sweep stale `.spill` files in `<data_dir>/tmp` (after RocksDB exclusive LOCK acquired)
   ├── 4. Construct `RootMemoryPool` (+ elastic BlockCache hook), `SpillEngine`, `NotificationBroker`
   ├── 5. Construct `TxnManager`
   │        • Recovers `global_ts` from `cf_sys["meta:last_commit_ts"]`
   │        • Rolls back any crashed `cf_sys["pending_large_txn:*"]` chunked pre-writes
   ├── 6. Catalog::Load(engine)
   │        • Loads UDT `cf_meta` (`0x03`), `SequenceManager`, `StatsManager`, `DeferredDropQueue`
   │        • Bootstraps `public` (`schema_id = 1`) on fresh cluster
   ├── 7. Construct `SessionRegistry`, `ResourceScheduler` (`CooperativeScheduler`),
   │      and `SidecarCoordinator` (`ColumnarManager`, `VectorIndexManager`, `TextIndexManager`, `GraphIndexManager`)
   │        • Wires unified post-commit mutation/DDL (`SidecarDdlOp`), deferred-drop, & watermark hooks
   ├── 8. SidecarCoordinator::RecoverAllOnOpen()
   │        • Recovers Columnar PAX, HNSW Vector, BM25/Trigram Text, and CSR/CSC Graph sidecars in deterministic order
   │        • Sweeps stray staging dirs, validates checksums, performs Zero-WAL tail replay or rebuild
   └── 9. Emit `RSQL_LOG(OPS, INFO, "database_opened", ...)` BEFORE launching GC/AUTO-ANALYZE threads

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
| `rocksdb` (`lz4`, `zstd`) | `PRIVATE` to `rocksql_storage` | 4-CF UDT LSM-Tree persistent storage engine (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`) |
| `lz4` | `PRIVATE` to `rocksql_common`, `rocksql_execution` (+ RocksDB) | Fast compression for RocksDB L0/L1/index/meta/sys, `SpillEngine` blocks, and PAX Mini-Blocks |
| `zstd` | `PRIVATE` to `rocksql_common`, `rocksql_execution` (+ RocksDB) | High-density compression for RocksDB `cf_data` L2..L6/bottommost, `SpillEngine`, PAX Mini-Blocks, and the embedded Jieba dictionary (`src/text/jieba_tokenizer.cpp`) |
| `protobuf` | `PRIVATE` to `rocksql_storage`, `rocksql_execution` | Binary schema-versioned serialization for `cf_meta` catalog (`catalog.proto`), PAX footers, and `manifest.pb` (`columnar.proto`) |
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
