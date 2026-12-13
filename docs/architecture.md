# RockSQL Architecture

RockSQL is a single-node, PostgreSQL-compatible HTAP (Hybrid Transactional/Analytical Processing) relational database engine written in C++20. It pairs a strongly consistent, MVCC transactional row store built on RocksDB User-Defined Timestamps (UDT) with an optional, per-table native PAX columnar replica engine, coordinated under unified memory governance, cooperative multi-tier scheduling, and strict compile-time module firewalls.

---

## 1. Dual-Engine HTAP Architecture & End-to-End Dataflow

RockSQL serves low-latency OLTP transactions and high-throughput vectorized OLAP analytics from a single process without duplicating transaction management or compromising snapshot isolation:

```
                         PostgreSQL v3 Wire Clients (psql, psycopg, JDBC)
                                               │
                                       TCP / Unix Socket
                                               ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  rocksql_server  (Multi-Reactor Asio TCP/UDS -> PgServer -> PgConnection -> Session)   │
│   • Metadata Locking (MDL)  • Per-Session LRU Plan Cache  • GUC Registry  • Telemetry  │
└──────────────────────────────────────────────┬─────────────────────────────────────────┘
                                               ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  SQL Frontend & Optimizer                                                              │
│   rocksql_parser (libpg-query) ──► rocksql_binder ──► rocksql_optimizer                │
│     • LogicalPlanner + RBO Rewrites + DPhyp CBO + Selectivity/Cost + Physical Lowering │
│     • Emits binder-free rocksql_plan IR (ROW_ROCKSDB Point/Index/Seq vs COLUMNAR_PAX)  │
└───────────────────────────────┬───────────────────────────────┬────────────────────────┘
                                │ Simple OLTP PK Point/DML      │ General Vectorized DAG
                                ▼                               ▼
┌──────────────────────────────────────────┐   ┌─────────────────────────────────────────┐
│  PointExecutor (Zero-Pipeline Fast Path) │   │  rocksql_execution  (DagScheduler)      │
│   • Single-key PK lookup / INSERT /      │   │   • Vectorized 1,024-row DataChunks     │
│     UPDATE / DELETE                      │   │   • Morsel-Driven Parallelism           │
└───────────────────┬──────────────────────┘   │   • Runtime Filter Pushdown             │
                    │                          │   • CooperativeScheduler (L0 / L1 / L2) │
                    │                          │   • TableScanSession Unified Contract   │
                    │                          └──────────┬──────────────────┬───────────┘
                    │                                     │                  │
                    ▼                                     ▼                  ▼
┌─────────────────────────────────────────────────────────────┐   ┌──────────────────────┐
│  rocksql_txn  (MVCC, Group Commit, LockManager, SSI, GC)    │   │  rocksql_columnar    │
│   • TxnWriteBuffer (RAM + SpillEngine)                      │   │  ColumnarScanSession │
│   • CommitWatermarkTracker (Global TSO / VisibleTs)         │   │   • ZoneMap + RF     │
│   • Post-Commit ChangeStream (64 MiB Bounded Ring) ─────────┼──►│   • 4K Late Mat      │
└─────────────────────────────┬───────────────────────────────┘   │   • DeltaStore +     │
                              │                                   │     RYOW Overlay     │
                              ▼                                   └──────────┬───────────┘
┌─────────────────────────────────────────────────────────────┐              │
│  rocksql_storage  (RocksEngine Pimpl — 4-CF UDT RocksDB)    │              │
│   • cf_data  (0x01, UDT, 16 KiB, LZ4->ZSTD, 6B prefix)      │   ┌──────────▼───────────┐
│   • cf_index (0x02, UDT,  4 KiB, LZ4,       9B prefix)      │   │  ColumnarManager     │
│   • cf_meta  (0x03, UDT,  4 KiB, LZ4,       Catalog PB)     │◄──┤   • ReplicaSyncWorker│
│   • cf_sys   (plain,      4 KiB, LZ4,       Watermarks)     │   │     (L1_INTERACTIVE) │
└─────────────────────────────────────────────────────────────┘   │   • Compactor        │
          ▲                                         ▲             │     (L2_OLAP)        │
          │  Unified Governance & Spill Planes      │             │   • .pax/.del/       │
          ├─────────────────────────────────────────┤             │     manifest.pb      │
          │   RootMemoryPool (5 Tiers + Elastic     │             └──────────────────────┘
          │   BlockCache)  •  SpillEngine (<dir>/tmp)│
          └─────────────────────────────────────────┘
```

### Core Architectural Principles

1. **Authoritative Row Store, Asynchronous Columnar Replicas**: RocksDB (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`) is the single source of transactional truth. Optional per-table PAX columnar replicas (`rocksql_columnar`) synchronize asynchronously over an in-memory `ChangeStream`, never blocking OLTP commits, and transparently fall back to `RowStoreScanSession` whenever catch-up exceeds `catchup_timeout_ms` (default `100 ms`), a replica is resyncing or dropping, or a transaction's uncommitted write set exceeds `65,536` rows.
2. **Format-Agnostic Scan Contract**: `PhysicalSeqScan` (`src/execution/operators/seq_scan.cpp`) interacts with both engines exclusively through `TableScanSession` (`src/common/vector/table_scan_session.hpp` / `src/execution/scan/`), keeping `rocksql_columnar` completely free of `execution/`, `optimizer/`, `server/`, and RocksDB headers.
3. **Unified Memory & Compute Governance**: `RootMemoryPool` (`src/common/memory_pool.hpp`) enforces a single atomic RAM ceiling across 5 tiers (`OLTP_SHIELDED`, `OLAP_SPILLABLE`, `NON_SPILLABLE`, `TXN_WRITE`, `COLUMNAR_CACHE`) with hysteresis-guarded elastic RocksDB BlockCache resizing. `CooperativeScheduler` (`src/common/cooperative_scheduler.hpp`) multiplexes latency-critical `L0_OLTP`, `L1_INTERACTIVE` (including `ReplicaSyncWorker`), and `L2_OLAP` (analytical pipelines, columnar backfill, and compaction) tasks across a shared worker pool with blocking-wait compensation threads (`ScopedBlockingWait`).
4. **Compile-Time Architectural Firewalls**: The codebase is structured as an acyclic 13-library CMake DAG with **0 strongly connected components (SCCs)**, enforced continuously by `scripts/check_layer_deps.py` (which also emits a non-blocking `[WARN]` advisory for any `src/**/*.cpp` exceeding 2,500 lines).

---

## 2. 13-Library Acyclic CMake Static Library DAG

RockSQL decomposes its C++20 source tree (`src/`) into **13 strictly acyclic static libraries** (`CMakeLists.txt`) linked into the `rocksql-server` executable (`src/main.cpp`):

```
rocksql_common             (base + types + observability + resource/spill/scheduler + vector)
 ├── rocksql_parser        (PRIVATE: libpg-query)
 └── rocksql_storage       (PRIVATE: RocksDB)
       └── rocksql_txn
             └── rocksql_catalog                 (PRIVATE: protobuf)
                   ├── rocksql_columnar          (PRIVATE: protobuf, lz4, zstd)
                   └── rocksql_function          (self-contained metadata, binders & vectorized kernels)
                         ├── rocksql_plan        (pure binder-free IR)
                         │     └── rocksql_execution   (+ rocksql_columnar)
                         └── rocksql_binder      (+ rocksql_parser)
                               └── rocksql_optimizer   (+ rocksql_plan; LogicalPlanner + RBO + CBO + Physical)
                                     └── rocksql_ddl       (+ rocksql_execution)
                                           └── rocksql_server  (PRIVATE: CLI11, asio)
                                                 └── rocksql-server (executable)
```

### Library Catalog & Dependency Matrix

| # | Target | `PUBLIC` Engine Deps | `PUBLIC` Third-Party | `PRIVATE` Third-Party | Primary Components & Source Directory |
|---|---|---|---|---|---|
| 1 | `rocksql_common` | *(none)* | `fmt`, `spdlog`, `xxHash`, `unordered_dense` | `simdjson`, `re2`, `lz4`, `zstd` | `src/common/`: 5-tier acyclic foundation (`base/`, `types/` incl. `Value`/`LogicalType`/JSONB/codecs, observability `logging`/`flight_recorder`/`session_activity`, resource `RootMemoryPool`/`SpillEngine`/`CooperativeScheduler`/`WorkloadBudget`, `vector/` incl. `Vector`/`DataChunk`/`TupleDataCollection`/`TableScanSession`) |
| 2 | `rocksql_storage` | `rocksql_common` | *(inherited)* | `RocksDB::rocksdb` | `src/storage/`: `RocksEngine` (Pimpl across `rocks_engine*`), `StorageAccess`, `StorageIterator`, `StorageWriteBatch`, `KeyCodec`, `RowCodec`, `ScanReadOptions`, `storage_perf` |
| 3 | `rocksql_txn` | `rocksql_storage` | *(inherited)* | *(none)* | `src/txn/`: `Transaction`, `TxnManager` (`txn_manager`, `txn_commit_pipeline`, `txn_commit_barrier`), `TxnWriteBuffer`, `TxnIterator`, `LockManager` (row + MDL + deadlock), `SsiManager`, `CommitWatermarkTracker`, `ChangeStream`, `MvccGc` |
| 4 | `rocksql_catalog` | `rocksql_txn` | *(inherited)* | `protobuf::libprotobuf` | `src/catalog/`: MVCC UDT `cf_meta` catalog (`Catalog`, `CatalogStore` split across snapshot/DDL/commit units, `catalog_codec`), `SequenceManager`, `StatsManager`, `DeferredDropQueue`, virtual `pg_catalog` views |
| 5 | `rocksql_parser` | `rocksql_common` | *(inherited)* | `unofficial::libpg-query` | `src/parser/`: PostgreSQL SQL parser Pimpl (`parse_stmt`, `parse_ddl`, `parse_expr`), unbound AST, AST formatter |
| 6 | `rocksql_columnar` | `rocksql_catalog` | *(inherited)* | `protobuf::libprotobuf`, `lz4`, `zstd` | `src/columnar/`: `PaxSegmentWriter`, `PaxSegmentReader`, `pax_bitpack`/`pax_encoder`/`pax_decoder`, `SegmentDeleteMap`, `DeltaStore`, `ColumnarManifest`, `ColumnarReplica`, `ColumnarManager`, `ColumnarScanSession` |
| 7 | `rocksql_function` | `rocksql_catalog` | *(inherited)* | *(none)* | `src/function/`: Immutable `FunctionRegistry` singleton, `FunctionContext`, `eval_helpers`, and unified self-contained built-ins (`builtins/` metadata + binder + vectorized scalar/aggregate/table kernels) |
| 8 | `rocksql_binder` | `rocksql_catalog`, `rocksql_parser`, `rocksql_function` | *(inherited)* | *(none)* | `src/binder/`: SQL name/type resolver (`bind_select`, `bind_from_join`, `bind_cte`, `bind_expr`, `bind_expr_ops`, `bind_functions`, `bind_dml`, `bind_ddl`), `BoundStmt`/`BoundExpr`, `ParsedExprCache` |
| 9 | `rocksql_plan` | `rocksql_catalog`, `rocksql_function` | *(inherited)* | *(none)* | `src/plan/`: Pure binder-free physical IR (`plan_types`, `physical_expr`, `physical_plan`, `const_eval`, `explain`), `StorageAccessPath`, `EXPLAIN` formatter |
| 10 | `rocksql_execution` | `rocksql_plan`, `rocksql_columnar` | *(inherited)* | *(none)* | `src/execution/`: Vectorized `ExpressionExecutor` (`expr/`), physical operators (`operators/`), `scan/` (`RowStoreScanSession`), `PointExecutor`, `PipelineBuilder`, `DagScheduler`, `ParallelGather`, `RuntimeFilter`, `FkEnforcer`, `StatsAnalyzer`, `PerfProfiler` |
| 11 | `rocksql_optimizer` | `rocksql_binder`, `rocksql_plan` | *(inherited)* | *(none)* | `src/optimizer/`: `LogicalPlanner`, `analysis/` (`logical_properties`, `predicate_properties`, `physical_properties`, `correl_analysis`), `rewrites/` (RBO, `subquery_extract`/`dependent_join_unnest`/`dependent_join_pushdown`, `runtime_filter_pushdown`), `cbo/` (`join_order_pricing`/`join_order_dphyp`, selectivity & cost models), `physical/` (`PhysicalOptimizer`, `physical_scan_candidates`, `physical_dml_lowering`, `physical_join_lowering`, `physical_ordered_agg`, `PhysicalPlanner`, `PointPlanner`, `PspDispatcher`) |
| 12 | `rocksql_ddl` | `rocksql_optimizer`, `rocksql_execution` | *(inherited)* | *(none)* | `src/ddl/`: Transactional DDL executor (`ddl_executor.cpp`) and online `ALTER TABLE` engine (`alter_table_helpers`, `alter_table_rewrite`, `alter_table_columns`, `alter_table_executor`) |
| 13 | `rocksql_server` | `rocksql_ddl` | *(inherited)* | `CLI11`, `asio` | `src/server/`: `Database`, `Session`, `PlanCacheManager`, `MdlExtractor`, `MetadataLockPlanner`, `GucRegistry`, `ResourceScheduler`, `CliConfig`, PostgreSQL v3 wire stack (`src/server/wire/`) |

### Build & Protobuf Generation Details (`CMakeLists.txt`)

- **Language & Warnings**: C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`) with `-Wall -Wextra -Wpedantic` across all 13 libraries, `rocksql-server`, and all test binaries.
- **Isolated Protobuf Codegen**: `src/catalog/proto/catalog.proto` and `src/columnar/proto/columnar.proto` generate `.pb.cc`/`.pb.h` into `${CMAKE_CURRENT_BINARY_DIR}/generated` (added as `SYSTEM PRIVATE` include directories on `rocksql_catalog` and `rocksql_columnar` respectively). Generated `.pb.cc` files compile with `-w`, and both libraries define `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` (`PRIVATE`) so ASan builds remain ABI-compatible with prebuilt vcpkg `libprotobuf.a`.

---

## 3. Compile-Firewall Rule Catalog (`scripts/check_layer_deps.py`)

`scripts/check_layer_deps.py` parses every `.hpp` and `.cpp` under `src/` (and `tests/` where noted), computes exact transitive `#include` closures, runs Tarjan's SCC algorithm over the module graph, and exits non-zero on any regression.

### 3.1 Transitive `.cpp` Header Fan-In Ceilings

| Header / Pattern | Max Allowed Fan-In (`src/**/*.cpp`) | Architectural Rationale |
|---|---|---|
| `txn/txn.hpp` | `<= 20.0%` | Keeps heavy MVCC write-buffer and iterator types out of frontend, runtime, and common TUs |
| `txn/lock_manager.hpp` | `<= 20.0%` | Isolates lock-table internals behind `TxnManager` and `Session` |
| `txn/ssi_manager.hpp` | `<= 20.0%` | Isolates serializable predicate-lock maps from non-txn subsystems |
| `<rocksdb/...>` | `<= 2.5%` | Enforces strict Pimpl confinement inside `rocksql_storage` |

### 3.2 Pimpl & Third-Party Isolation Rules

| Rule ID | Boundary | Exact Allowlist / Constraint |
|---|---|---|
| **2b, 2e** | **RocksDB Pimpl** | `<rocksdb/...>` is strictly confined to `storage/rocks_engine{,_io,_range}.cpp`, `storage/storage_perf.cpp`, private `storage/rocks_engine_internal.hpp`, and test-only `storage/rocks_engine_test_access.hpp`. Zero other files in `src/` may include `rocks_engine_test_access.hpp`. `src/execution/` must never include `storage/rocks_engine.hpp` (must use `StorageAccess`), and `execution/perf_profiler.hpp` must never pull `<rocksdb/...>`. |
| **2g** | **Protobuf & JSON** | Generated `.pb.h` headers and `<google/protobuf/...>` are strictly confined to 3 codecs: `catalog/catalog_codec.cpp`, `columnar/pax_encoder.cpp`, and `columnar/columnar_manifest.cpp`. Zero `nlohmann-json` includes across `src/` and `tests/`. |
| **2u** | **`libpg-query` Pimpl** | `<pg_query.h>` and `pg_query.pb-c.h` are strictly confined to `src/parser/`. |
| **2j, 2k** | **Wire & Asio** | `server/wire/*` headers may only be included by `src/server/wire/*` and `src/main.cpp` (keeping `Database`, `Session`, and lower layers protocol-agnostic). `<asio/...>` / `<asio.hpp>` is confined to 5 files: `pg_wire_async.hpp`, `pg_wire.cpp`, `pg_connection.hpp`, `pg_connection.cpp`, and `pg_server.cpp`. |

### 3.3 Complete Layering, Hygiene, Zero-TLS, Zero-RTTI & Subsystem Rules

| Rule ID | Category | Enforced Invariant |
|---|---|---|
| **SCC** | Acyclic Module Graph | Tarjan SCC over module directories under `src/` must yield **0 cycles**. |
| **2a** | Pure AST | `parser/ast.hpp` has zero transitive includes of `txn/txn.hpp`, `txn/lock_manager.hpp`, `catalog/catalog.hpp`, or `<rocksdb/...>`. |
| **2c, 2r** | Pipeline Isolation | `execution/pipeline.hpp` and `execution/pipeline_driver.hpp` have zero transitive includes of umbrella `execution/operator.hpp` or concrete `execution/operators/*`; `pipeline_builder*.{hpp,cpp}` never includes umbrella `execution/operator.hpp`. |
| **2d, 2f** | Lower Layers | `common/` -> zero domain modules (5-tier internal acyclic boundary `base -> types -> obs -> res -> vector`); `storage/` -> `{common}` only; `txn/` -> `{common, storage}` only; `catalog/` -> `{common, storage, txn}` only. |
| **2h** | Dead Headers | Deleted legacy headers (`shared_gate.hpp`, `execution/memory_manager.hpp`, `optimizer/const_eval.hpp`, `physical_lowering_helpers.hpp`, `planner/planner.hpp`, `server/stats_analyzer.hpp`, `worker_pool.hpp`) cannot reappear. |
| **2i** | DDL & Stats | `src/ddl/` has zero `server/` or wire includes; `src/execution/stats/` has zero `server/` or `optimizer/` includes. |
| **2l, 2q, 2s, 2t, 2ac** | Private Internal Headers | Private `*_internal.hpp` headers across `common/`, `storage/`, `txn/`, `catalog/`, `columnar/`, `function/`, `binder/`, `optimizer/`, `execution/`, `ddl/`, and `server/` are strictly confined to their sibling implementation TUs (Rule `2ac` also scans `tests/` and `benchmarks/` transitively with explicit white-box exceptions only). Zero retired `SequentialSpillFile` references across `src/` and `tests/`. |
| **2m, 2u, 2v** | Frontend / Plan / Optimizer / Execution Firewall | `function/` is self-contained (zero `parser/`, `binder/`, `optimizer/`, `execution/`; legacy `binder/functions/` & `execution/functions/` retired); `parser/` -> zero `{function, binder, plan, optimizer, execution, ddl, server}`; `binder/` -> zero `{plan, optimizer, execution, ddl, server}`; `plan/` (`rocksql_plan`) & `execution/` -> zero `{binder, parser, optimizer, ddl, server}` (retired `src/planner/` absent); `optimizer/` -> zero `execution/`. |
| **2n** | **Zero Session/Query TLS** | Session/query state (`search_path`, `timezone`, `Transaction*`, view expansion) is passed explicitly; legacy TLS RAII guards (`ScopedCatalogTxnView`, `ScopedSearchPath`, `ScopedTimeZone`, `ScopedViewExpandState`, `CurrentTimeZone(`) are banned. Non-comment `thread_local` across `src/` is strictly restricted to 6 mechanical files: `common/blocking_wait_scope.cpp`, `common/cooperative_scheduler.cpp`, `common/logging.cpp`, `common/types/jsonb_codec.cpp`, `function/builtins/bytea_uuid.cpp`, and `function/builtins/math.cpp`. |
| **2o** | **Spill I/O Firewall** | Zero raw POSIX `::open`, `::lseek`, `::pread`, or `::pwrite` calls in `src/ddl/` and `src/execution/` — all temporary spill I/O routes through `SpillEngine`. |
| **2p** | **Zero RTTI** | Zero `dynamic_cast<...>` across all of `src/`. |
| **2w** | **Test Hygiene & Unit-Binary Isolation** | Zero milestone-numbered test filenames or identifiers across `tests/{unit,integration,e2e}/`, and dynamic `CMakeLists.txt` header-isolation checks across the 4 non-wire subsystem unit binaries (`rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_engine_unit_tests`). |
| **2x, 2y, 2z** | **Optimizer & IR Hygiene** | `optimizer/analysis/value_domain.hpp` and `optimizer/analysis/expr_properties.hpp` are private to internal `src/optimizer/*`; zero `std::unordered_{map,set}` in `src/optimizer/` (all hash maps/sets use `ankerl::unordered_dense`); exclusive physical cost annotation via `AnnotateNodeCost` across `optimizer/physical/`; single definitions of `StorageFormat` (`storage/storage_access.hpp`) and `StorageAccessPath` (`plan/plan_types.hpp`); pure logical IR (zero `LogicalIndexScan`, `LogicalMultiIndexScan`, `LogicalIndexNestedLoopJoin`, or order hints). |
| **2aa, 2ab** | **Logging, Canonical Includes & Third-Party Confinement** | Zero `<spdlog/spdlog.h>` includes outside `common/logging.cpp`; zero relative local `#include`s; `lz4`, `zstd`, `simdjson`, and `re2` strictly confined to their designated codecs. |
| **3a** | **MemoryPool & SpillEngine Unification** | Zero includes or on-disk remnants of 7 deleted legacy memory/spill paths (`common/memory_manager.{hpp,cpp}`, `common/memory_accounting.hpp`, `common/io/temp_block_manager.{hpp,cpp}`, `txn/spill_store.{hpp,cpp}`). |
| **3b** | **CooperativeScheduler Unification** | Zero includes or on-disk remnants of 7 deleted legacy scheduling paths (`server/worker_pool.{hpp,cpp}`, `execution/parallel_executor.{hpp,cpp}`, `execution/olap_admission_gate.hpp`, `execution/olap_plan_classifier.{hpp,cpp}`). |
| **3c** | **Columnar & `TableScanSession` Firewall** | `src/columnar/` has zero transitive includes from `{parser, binder, function, plan, optimizer, execution, ddl, server}`, `<rocksdb/...>`, or `<asio/...>`. `src/execution/operators/seq_scan.cpp` contains zero direct `KeyCodec::Decode*` or `RowCodec::Decode*` calls. Zero `TableCatalogEntry::storage_format` references remain across `src/`. |
| **TU Size** | **Non-Blocking 2,500-LOC Advisory** | Scans every `src/**/*.cpp` and emits a non-blocking `[WARN]` advisory whenever any TU exceeds 2,500 lines (zero whitelist, exit code unaffected; baseline 0 warnings). |

---

## 4. End-to-End Lifecycles & Runtime Coordination

### 4.1 Query Execution Lifecycle

1. **Ingress & Scheduling**: `PgConnection` parses PostgreSQL v3 Simple (`Q`) or Extended (`Parse`/`Bind`/`Describe`/`Execute`/`Sync`) wire frames on the Asio I/O reactor (`src/server/wire/`) and submits work onto `CooperativeScheduler` (`WorkloadTier::L0_OLTP` initially, demoting dynamically to `L2_OLAP` via `QueryExecutionBudget` if scan rows or CPU time cross MLFQ thresholds).
2. **Metadata Locking & Snapshot Acquisition**: `MdlExtractor` / `MetadataLockPlanner` acquires required table/schema MDL modes (`ACCESS_SHARE` for reads, `ROW_EXCLUSIVE` for DML, `SHARE_UPDATE_EXCLUSIVE` for `ANALYZE` and online columnar replica backfill, `ACCESS_EXCLUSIVE` for schema-altering DDL). `TxnStatementScope` begins or refreshes the MVCC snapshot (`read_ts` refreshed per statement under `READ COMMITTED`, pinned for transaction lifetime under `REPEATABLE READ` / `SERIALIZABLE`).
3. **Plan Cache, Binding & Optimization**: `Session` probes `PlanCacheManager` (bounded per-session LRU: default `256` entries / `8 MiB`, invalidated per table via `schema_epoch` and columnar replica changes). On cache miss: `Parser` -> `Binder` -> `LogicalPlanner` -> `Optimizer` (RBO + DPhyp join ordering + cost-based selection between `ROW_ROCKSDB` and `COLUMNAR_PAX` + `PhysicalPlanner` + `PointPlanner`).
4. **Execution & Streaming**:
   - **OLTP Fast Path**: Single-key PK `SELECT`/`INSERT`/`UPDATE`/`DELETE` plans bypass pipeline construction and execute directly in `PointExecutor` (`src/execution/point_executor.cpp`) via `RocksEngine::GetAtTimestamp` / `StorageWriteBatch`.
   - **Vectorized Pipeline DAG**: General queries lower through `PipelineBuilder` into `Pipeline` stages driven by `DagScheduler` over `1,024`-row `DataChunk`s (`kStandardVectorSize`), with morsel-driven parallelism, HashJoin Runtime Filters, spill-to-disk via `SpillEngine`, and unified `TableScanSession` (`ColumnarScanSession` with transparent fallback to `RowStoreScanSession`).

### 4.2 Write, Pipelined Group Commit & Columnar Sync Lifecycle

1. **Buffered Writes & Row Locks**: DML operators acquire row-level locks (`LockManager`, escalating non-blockingly to table locks at `5,000` held row locks per `(txn, table)`) and stage `0x01`/`0x02` mutations into `TxnWriteBuffer` (spilling to `<data_dir>/tmp` once resident bytes exceed `txn_buffer_spill_bytes`, default `16 MiB`). Under `SERIALIZABLE`, `SsiManager` tracks `SIRead` locks and rw-antidependency cycles.
2. **Pipelined Group Commit (`TxnManager`)**: On `COMMIT`, concurrent writers coalesce into Leader-Follower commit batches (up to `64` transactions or `4 MiB` per coalesced `StorageWriteBatch`; large transactions exceeding `txn_commit_chunk_bytes = 16 MiB` stream in bounded-RAM chunks journaled via `cf_sys["pending_large_txn:*"]`):
   - **Validation & Staging**: Validates write-write conflicts via `BatchHasPutInTimestampRange` / `MultiGetAtTimestamp`, stamps commit timestamps, updates `cf_sys["meta:last_commit_ts"]`, and writes `StorageWriteBatch` to RocksDB.
   - **Decoupled Coalesced WAL Fsync**: Lock-free `synced_ts_` piggybacking for already-durable batches, mutex-decoupled `RocksEngine::SyncWAL()` (`wal_sync_mu_` released across I/O with `ScopedBlockingWait` on `wal_sync_cv_` and out-of-order fail-stop propagation), plus cross-platform EMA-scaled adaptive coalescing (`>= 300 µs`, up to `200 µs`, zero delay on single writers or fast NVMe) when `sync_wal = true` and `group_commit_delay_us = 0`.
   - **Watermark Publication & ChangeStream**: Calls `CommitWatermarkTracker::Complete(commit_ts)`, publishes subscribed table deltas into `ChangeStream`'s bounded `64 MiB` ring buffer (zero overhead when `HasAnySubscriber() == false`), records committed table mutation deltas in `Catalog`, and triggers `ColumnarManager::WakeSync()`.
3. **Async Columnar Ingestion & Compaction**: `ReplicaSyncWorker` runs cooperatively at `WorkloadTier::L1_INTERACTIVE`, polling `ChangeStream`, updating `SegmentDeleteMap` and `DeltaStore`, advancing `visible_ts`, and auto-flushing to immutable `.pax` segments at `row_group_target_rows` (`65,536`) or `16 MiB` delta bytes. Background GC and `VACUUM` invoke the 3-step lock-free `L2_OLAP` compactor once a replica reaches `>= 8` segments or `>= 20%` reclaimable deletes.

### 4.3 Startup, Crash Recovery & Graceful Shutdown (`src/server/database.cpp`)

`Database::Open` enforces a deterministic initialization and crash-recovery order, and `Database::~Database` reverses teardown strictly:

```
  Database::Open(DbConfig)
   ├── 1. Normalize budgets (`total_memory_budget_bytes`: 10% headroom, 15% WBM, 75% elastic pool)
   ├── 2. RocksEngine::Open(data_dir)
   │        • Opens 4 active CFs + default; harmonizes MANIFEST `full_history_ts_low` across UDT CFs
   ├── 3. Sweep stale `.spill` files in `<data_dir>/tmp` (after RocksDB exclusive LOCK acquired)
   ├── 4. Construct `RootMemoryPool` (+ elastic BlockCache hook) and `SpillEngine`
   ├── 5. Construct `TxnManager`
   │        • Recovers `global_ts` from `cf_sys["meta:last_commit_ts"]`
   │        • Rolls back any crashed `cf_sys["pending_large_txn:*"]` chunked pre-writes
   ├── 6. Catalog::Load(engine)
   │        • Loads UDT `cf_meta` (`0x03`), `SequenceManager`, `StatsManager`, `DeferredDropQueue`
   │        • Bootstraps `public` (`schema_id = 1`) on fresh cluster
   ├── 7. Construct `SessionRegistry`, `ResourceScheduler` (`CooperativeScheduler`), `ColumnarManager`
   │        • Wires post-commit mutation/DDL, post-abort, deferred-drop, and oldest-read-ts callbacks
   ├── 8. ColumnarManager::RecoverOnOpen()
   │        • Sweeps stray `.tmp*` / unowned `r_<id>` dirs
   │        • Validates `manifest.pb` + `.pax`/`.del` checksums; Zero-WAL tail replay or rebuild
   └── 9. Emit startup log BEFORE launching background GC and AUTO-ANALYZE maintenance threads

  Database::~Database()
   ├── 1. ResourceScheduler::Stop()  (joins background maintenance & cooperative scheduler threads)
   ├── 2. Detach all cross-subsystem callbacks on `TxnManager` and `Catalog`; flush dirty `stats_mut:*`
   ├── 3. ColumnarManager::FlushAllReplicas() -> ColumnarManager::Stop()
   ├── 4. ChangeStream::Close() -> RootMemoryPool::ClearElasticCacheHook()
   └── 5. Reverse member teardown: Catalog -> TxnManager -> SpillEngine -> RootMemoryPool -> RocksEngine
```

---

## 5. Three-Tier Test Pyramid (`CMakeLists.txt`)

RockSQL mirrors its 13-library DAG directly in its test topology:

| Tier | Target(s) | Linkage Cut | Scope |
|---|---|---|---|
| **Tier 1a (Unit)** | `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_server_wire_tests`, `rocksql_engine_unit_tests` | Layer-isolated (`rocksql_catalog`, `rocksql_execution`, `rocksql_optimizer + rocksql_execution`, `rocksql_server + asio`, `rocksql_server`) | Sandbox-safe C++ GoogleTest subsystem unit tests (`ctest -L <subsystem>`) |
| **Tier 1b (Integration)** | `rocksql_integration_tests` | `rocksql_server` | Sandbox-safe embedded `Database`/`Session` end-to-end tests |
| **Tier 2 (SLT)** | `sqllogictest_suite` | `rocksql_server` | Zero-recompile `.test` SQL logic runner auto-discovering `tests/sqllogictest/suites/*.test` |
| **Tier 3 (E2E)** | `e2e_pytest` | Live `rocksql-server` binary | Live TCP tests via `pytest`, `psycopg`, and `psql` (`ctest -L e2e`) |

---

## 6. Third-Party Dependency Stack (`vcpkg.json`)

RockSQL manages all C/C++ third-party dependencies declaratively through vcpkg (`vcpkg.json`, `CMakeLists.txt`):

| Dependency | Linkage Scope | Role in RockSQL |
|---|---|---|
| `rocksdb` (`lz4`, `zstd`) | `PRIVATE` to `rocksql_storage` | 4-CF UDT LSM-Tree persistent storage engine (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`) |
| `lz4` | `PRIVATE` to `rocksql_common`, `rocksql_columnar` (+ RocksDB) | Fast compression for RocksDB L0/L1/index/meta/sys, `SpillEngine` blocks, and PAX Mini-Blocks |
| `zstd` | `PRIVATE` to `rocksql_common`, `rocksql_columnar` (+ RocksDB) | High-density compression for RocksDB `cf_data` L2..L6/bottommost, `SpillEngine`, and PAX Mini-Blocks (default level 3) |
| `protobuf` | `PRIVATE` to `rocksql_catalog`, `rocksql_columnar` | Binary schema-versioned serialization for `cf_meta` catalog (`catalog.proto`), PAX footers, and `manifest.pb` (`columnar.proto`) |
| `libpg-query` | `PRIVATE` to `rocksql_parser` | PostgreSQL's native SQL lexer/parser (`unofficial-libpg-query`) |
| `simdjson` | `PRIVATE` to `rocksql_common` | High-speed On-Demand RFC 8259 JSON parser for Binary JSONB ingestion |
| `re2` | `PRIVATE` to `rocksql_common` | Linear-time regex engine (`~`, `~*`, `regexp_replace`, `regexp_match`) immune to catastrophic backtracking |
| `xxhash` | `PUBLIC` on `rocksql_common` | `XXH3-64` checksums for PAX Mini-Blocks, PAX footers, `.del` files, spill blocks, and hash-join/hash-agg kernels |
| `unordered-dense` | `PUBLIC` on `rocksql_common`, `rocksql_txn` | `ankerl::unordered_dense` flat open-addressed hash maps/sets across optimizer, execution, txn, and columnar engines |
| `spdlog` & `fmt` | `PUBLIC` on `rocksql_common` | Structured logging (`stderr` + optional 50 MiB × 5 rotating file sink) and type-safe string formatting |
| `asio` | `PRIVATE` to `rocksql_server` | Multi-Reactor async TCP + `AF_UNIX` Unix Domain Socket server for PostgreSQL v3 wire protocol |
| `cli11` | `PRIVATE` to `rocksql_server`, `rocksql_bench_macro` | CLI flags, environment variable binding, and config-file parsing for `rocksql-server` and macro benchmarks |
| `gtest` | `PRIVATE` to test binaries | GoogleTest unit & embedded integration test suites (`BUILD_TESTING=ON`) |
| `benchmark` | `PRIVATE` to Layer 1 microbenchmark binaries | Google Benchmark C++ microbenchmark harness (`ROCKSQL_BUILD_BENCHMARKS=ON`, excluded from `ctest` and sanitizer presets) |

---

## 7. Documentation Map

- **Core Architecture**: [architecture.md](architecture.md) (this document)
- **Storage & Columnar Engines**: [storage-engine.md](storage-engine.md) | [columnar-engine.md](columnar-engine.md)
- **Transactions, MVCC & Catalog**: [transactions-and-concurrency.md](transactions-and-concurrency.md) | [catalog-and-ddl.md](catalog-and-ddl.md)
- **Query Processing**: [query-optimizer.md](query-optimizer.md) | [execution-engine.md](execution-engine.md)
- **HTAP Governance & Server**: [htap-governance-and-scheduling.md](htap-governance-and-scheduling.md) | [server-and-wire-protocol.md](server-and-wire-protocol.md)
- **Reference, Operations, Development & Benchmarking**: [sql-reference.md](sql-reference.md) | [operations-and-observability.md](operations-and-observability.md) | [development-and-conventions.md](development-and-conventions.md) | [benchmarking-and-profiling.md](benchmarking-and-profiling.md)
