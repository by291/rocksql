# RockSQL System Architecture

RockSQL is a single-node, PostgreSQL-compatible, dual-engine Hybrid Transactional/Analytical Processing (HTAP) relational database implemented in C++20. It combines a **RocksDB 4-Column-Family User-Defined Timestamp (UDT) primary row store** for low-latency OLTP with optional per-table **native PAX columnar replicas** (`rocksql_columnar`) for high-throughput analytical scans, coordinated under one transactional MVCC/SSI engine, one cost-based optimizer, one hierarchical memory pool, and one cooperative MLFQ scheduler.

---

## High-Level Architecture

```
                         PostgreSQL v3 Wire Clients
                   (psql, psycopg, JDBC/ODBC, libpq apps)
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  rocksql_server (Asio TCP Reactor + PG v3 Wire + Session + PlanCache + GUC) │
└──────────────────┬───────────────────────────────────────┬──────────────────┘
                   │ Fast Point Path                       │ SQL Compilation
                   ▼                                       ▼
┌────────────────────────────────────┐   ┌────────────────────────────────────┐
│  PointExecutor (Zero-Pipeline OLTP)│   │  rocksql_parser (libpg-query)      │
│  + Fused Wire I/O & PlanCache      │   │    -> rocksql_binder               │
└──────────────────┬─────────────────┘   │    -> rocksql_planner              │
                   │                     │    -> rocksql_optimizer (4-Stage   │
                   │                     │       RBO + DPhyp + PhysicalOpt)   │
                   │                     └─────────────────┬──────────────────┘
                   │                                       ▼
                   │                     ┌────────────────────────────────────┐
                   │                     │  rocksql_execution / rocksql_ddl   │
                   │                     │  Vectorized Pipelines (DataChunk), │
                   │                     │  SwissTable HJ, Radix Agg/Sort,    │
                   │                     │  Morsel Parallelism, AQE, Stats    │
                   │                     └────────┬──────────────────┬────────┘
                   │                              │                  │
                   │            TableScanSession  │                  │
                   ▼                              ▼                  ▼
┌────────────────────────────────────────────────────────┐  ┌─────────────────┐
│  rocksql_catalog (MVCC cf_meta + Virtual pg_catalog)   │  │ rocksql_columnar│
│  rocksql_txn     (MVCC, Group Commit, LockMgr, SSI,    │  │ Native PAX      │
│                   ChangeStream, Large-Txn Spill, GC)   │◄─┤ Replicas (.pax, │
│  rocksql_storage (RocksDB 4-CF UDT: cf_data, cf_index, │  │ .del, DeltaStore│
│                   cf_meta, cf_sys; KeyCodec, RowCodec) │  │ manifest.pb)    │
└───────────────────────────┬────────────────────────────┘  └────────┬────────┘
                            │                                        │
                            ▼                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  rocksql_common (LogicalType/Value, RootMemoryPool, SpillEngine,            │
│                  CooperativeScheduler 4-Tier MLFQ, QueryExecutionBudget)    │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Dual-Engine Design Principles

1. **Row store as the single source of truth**: Every transactional write commits atomically into RocksDB (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`) via the 3-stage pipelined group-commit engine. OLTP commit latency never waits on columnar encoding or compaction.
2. **Asynchronous, MVCC-consistent columnar replicas**: Tables opted into `WITH (columnar_replica = on)` maintain an asynchronous native PAX columnar replica fed from the in-memory `ChangeStream`. Queries read through a single format-agnostic `TableScanSession` abstraction that enforces MVCC snapshot visibility, mandatory SSI `SIREAD` predicate tracking, and Read-Your-Own-Writes (RYOW).
3. **One governance plane**: OLTP transactions, vectorized OLAP operators, spill buffers, RocksDB caches, columnar segment caches, and background workers (`ReplicaSyncWorker`, columnar compaction, MVCC GC, `AUTO-ANALYZE`) share one `RootMemoryPool`, one `SpillEngine`, and one core-aligned `CooperativeScheduler`.

---

## 15-Library Acyclic CMake DAG

The engine is decomposed into **15 static CMake libraries** (`190` headers and `214` translation units under `src/`) arranged in a strictly acyclic dependency graph with **0 strongly connected components (SCCs)**:

```
rocksql_common          (PUBLIC: fmt, spdlog, xxHash, unordered_dense;
                         PRIVATE: simdjson, re2, lz4, zstd)
  ├── rocksql_runtime   (DataChunk, Vector, SelectionVector, RowLayout, TupleDataCollection)
  ├── rocksql_function  (Built-in function metadata descriptors & FunctionRegistry)
  ├── rocksql_parser    (PRIVATE: libpg-query; pure syntactic PostgreSQL AST & formatter)
  └── rocksql_storage   (PRIVATE: RocksDB; 4-CF UDT Pimpl engine, StorageAccess, KeyCodec, RowCodec)
        └── rocksql_txn (PUBLIC: unordered_dense; MVCC, Group Commit, ChangeStream, LockManager, SSI, GC)
              └── rocksql_catalog (PRIVATE: protobuf; MVCC cf_meta CatalogStore, StatsManager,
                    │              SequenceManager, DeferredDropQueue, virtual pg_catalog)
                    ├── rocksql_columnar (+ rocksql_runtime; PRIVATE: protobuf, lz4, zstd;
                    │                     PAX codecs, ZoneMaps, DeltaStore, ReplicaSyncWorker,
                    │                     Compactor, manifest.pb, TableScanSession)
                    ├── rocksql_physical_plan (+ rocksql_function; binder-free PhysicalExpr & PhysicalPlanNode)
                    │     └── rocksql_execution (+ rocksql_runtime, rocksql_columnar; vectorized kernels,
                    │                            operators, PipelineDriver, PointExecutor, StatsAnalyzer)
                    └── rocksql_binder (+ rocksql_parser, rocksql_function; name/type resolution & Bound IR)
                          └── rocksql_planner (+ rocksql_physical_plan; Bound AST -> LogicalPlanNode)
                                └── rocksql_optimizer (4-stage RBO/CBO, DPhyp, PhysicalOptimizer, PSP)
                                      └── rocksql_ddl (+ rocksql_execution; transactional DDL & ALTER TABLE)
                                            └── rocksql_server (PRIVATE: CLI11, asio; Database, Session,
                                                                PlanCacheManager, GucRegistry, PG v3 wire)
                                                  └── rocksql-server (executable entrypoint: src/main.cpp)
```

### Layer Responsibilities

| Library | Key Components | Upstream Isolation Guarantee |
| :--- | :--- | :--- |
| `rocksql_common` | `LogicalType`, `Value`, `Status`, `DbConfig`, `RootMemoryPool`, `SpillEngine`, `CooperativeScheduler`, `QueryExecutionBudget`, `SessionActivity`, `TimeZoneSpec` | Zero upward domain module includes (`storage/`, `txn/`, `execution/`, etc.) |
| `rocksql_runtime` | `Vector`, `DataChunk`, `SelectionVector`, `StringHeap`, `RowLayout`, `TupleDataCollection`, `SwissTable` | Pure columnar/vectorized memory primitives over `rocksql_common` |
| `rocksql_function` | `FunctionRegistry`, built-in scalar/aggregate/window/table metadata | Decouples function signatures from binding and execution kernels |
| `rocksql_parser` | `libpg-query` Pimpl wrapper, unbound AST nodes, AST formatter | Zero `txn/`, `catalog/`, or RocksDB transitive includes |
| `rocksql_storage` | `RocksEngine` (Pimpl), `StorageAccess`, `StorageWriteBatch`, `KeyCodec`, `RowCodec` v2 | Only library linking `RocksDB::rocksdb` (`PRIVATE`) |
| `rocksql_txn` | `TxnManager`, `Transaction`, `CommitWatermarkTracker`, `ChangeStream`, `TxnWriteBuffer`, `LockManager`, `SsiManager`, `MvccGc` | Strict dependency on `rocksql_storage` only |
| `rocksql_catalog` | `Catalog`, `CatalogStore` (MVCC `cf_meta`), `StatsManager`, `SequenceManager`, `DeferredDropQueue`, virtual `pg_catalog` | `protobuf::libprotobuf` kept `PRIVATE` to `catalog_codec.cpp` |
| `rocksql_columnar` | `ColumnarManager`, `ColumnarReplica`, `PaxSegmentWriter`/`Reader`, `DeltaStore`, `SegmentDeleteMap`, `ColumnarManifest`, `ColumnarScanSession`, `TableScanSession` | Zero `execution/`, `planner/`, `optimizer/`, `ddl/`, `server/`, or RocksDB includes |
| `rocksql_physical_plan` | `PhysicalExpr`, `PhysicalPlanNode`, `PointPlan`, `Explain`, `const_eval` | Strictly binder-free and parser-free physical IR |
| `rocksql_execution` | `ExpressionExecutor`, SIMD vector kernels, all physical operators, `RowStoreScanSession`, `PipelineDriver`, `DagScheduler`, `PointExecutor`, `FkEnforcer`, `StatsAnalyzer` | Zero `parser/`, `binder/`, `optimizer/`, `server/`, or `rocks_engine.hpp` includes |
| `rocksql_binder` | `Binder`, `BoundExpr`, `BoundStmt`, built-in function binders, `ParsedExprCache` | Resolves unbound AST against `Catalog` and `FunctionRegistry` |
| `rocksql_planner` | `LogicalPlanner` | Lowers `BoundStmt` to `LogicalPlanNode` |
| `rocksql_optimizer` | 4-stage logical `Optimizer`, `CostModel`, `DPhyp`, `PhysicalOptimizer`, `PointPlanner`, `PspDispatcher` | Produces binder-free `PhysicalPlanNode` or `PointPlan` |
| `rocksql_ddl` | `DdlExecutor`, `AlterTableExecutor` | Zero `server/` or PG wire includes |
| `rocksql_server` | `Database`, `Session`, `PlanCacheManager`, `GucRegistry`, `ResourceScheduler`, `MetadataLockPlanner`, `CliConfig`, Asio PG v3 wire | `<asio/...>` and `server/wire/*` strictly confined to `src/server/wire/` |

---

## Compile-Firewall Invariants

RockSQL enforces its architectural boundaries automatically via [`scripts/check_layer_deps.py`](../scripts/check_layer_deps.py), which computes exact transitive `#include` closures and runs Tarjan's SCC algorithm across all files in `src/` and `tests/`:

- **Zero module SCCs**: Every domain module forms a strict DAG (`0` cycles).
- **RocksDB Pimpl firewall**: `<rocksdb/...>` is confined strictly to `src/storage/rocks_engine.cpp` and `src/storage/storage_perf.cpp` (<= 2.5% TU fan-in). `src/execution/` and `src/columnar/` never include `storage/rocks_engine.hpp` directly; they depend on the abstract `StorageAccess` interface.
- **Protobuf codec isolation**: `.pb.h` and `<google/protobuf/...>` are confined strictly to `catalog/catalog_codec.cpp`, `columnar/pax_codec.cpp`, and `columnar/columnar_manifest.cpp`.
- **Asio & wire confinement**: `server/wire/*` is isolated to `src/server/wire/` and `src/main.cpp`; `<asio/...>` never leaks into `Session`, `Database`, `ResourceScheduler`, or `CooperativeScheduler`.
- **Zero session/query TLS**: Session state (active transaction, `search_path`, `timezone`, view expansion depth) is passed explicitly through context structs (`CatalogView`, `ExecContext`, `BindContext`). `thread_local` is restricted to a small allowlist of mechanical runtime/PRNG/scratch helpers (`blocking_wait_scope.cpp`, `cooperative_scheduler.cpp`, `jsonb_utils.cpp`, `math_kernels.cpp`, `string_kernels.cpp`).
- **Zero RTTI `dynamic_cast`**: Polymorphic execution sinks and operators use tagged enums and CRTP (`ParallelSinkBase`) rather than `dynamic_cast`.
- **Unified spill I/O firewall**: `src/execution/` and `src/ddl/` never call raw POSIX `::open`, `::lseek`, `::pread`, or `::pwrite`; all temporary spill I/O routes through `SpillEngine`.
- **Header fan-in ceilings**: Heavy transaction headers (`txn/txn.hpp`, `txn/lock_manager.hpp`, `txn/ssi_manager.hpp`) are each capped at <= 20% transitive `.cpp` fan-in.

---

## Request Execution Lifecycle

1. **Network ingress (`PgServer` / `PgConnection`)**: Asio C++20 coroutines parse PostgreSQL v3 Simple Query (`Q`) and Extended Query (`P`/`B`/`D`/`E`/`S`) frames on the I/O reactor without blocking.
2. **Scheduling (`ResourceScheduler` -> `CooperativeScheduler`)**: Work is dispatched onto the unified core-aligned MLFQ scheduler. Transaction control statements (`COMMIT`, `ROLLBACK`, `SAVEPOINT`, cleanup) run on the reserved `L0_TXN_CONTROL` lane; normal queries start at `L0_OLTP` and dynamically demote to `L1_INTERACTIVE` or `L2_OLAP` based on `QueryExecutionBudget`.
3. **MDL acquisition & freshness (`MetadataLockPlanner`)**: Statements acquire weak table Metadata Locks (`ACCESS_SHARE` / `ROW_EXCLUSIVE`) via the lock-free fast path in `LockManager` (or strong locks for DDL) before binding, verifying `ddl_epoch` freshness under `READ COMMITTED`.
4. **Plan cache & OLTP fast path (`PlanCacheManager` -> `PointExecutor`)**: Single-row PK lookups compile into a zero-pipeline `PointPlan` (and are cached per table/view/replica epoch) that calls `Transaction::Get` directly and fuses row serialization straight into the Asio wire buffer.
5. **Full query pipeline**: Analytical and multi-row statements flow through `Binder` -> `LogicalPlanner` -> 4-stage `Optimizer` -> `PhysicalOptimizer` (choosing between `RowStoreScanSession`, index/BKA scans, and `ColumnarScanSession`) -> `PipelineBuilder` / `DagScheduler` -> streaming `DataChunk` emission with wire backpressure (`PortalSuspended`).
6. **Commit & async replication (`TxnManager` -> `ChangeStream` -> `ColumnarManager`)**: Commits enter the 3-stage group-commit pipeline, advance `CommitWatermarkTracker`, emit committed deltas to `ChangeStream`, and trigger a non-blocking wake-up of `ReplicaSyncWorker` on `L1_INTERACTIVE` when columnar replicas are active.

---

## Third-Party Dependency Stack

All dependencies are managed declaratively via [`vcpkg.json`](../vcpkg.json):

| Package | Role | Visibility |
| :--- | :--- | :--- |
| `rocksdb` (`lz4`, `zstd`) | Primary 4-CF UDT LSM storage engine | `PRIVATE` to `rocksql_storage` |
| `libpg-query` | PostgreSQL 16 C SQL parser | `PRIVATE` to `rocksql_parser` |
| `protobuf` | Binary serialization for `catalog.proto` & `columnar.proto` | `PRIVATE` to `rocksql_catalog`, `rocksql_columnar` |
| `lz4`, `zstd` | Spill compression & PAX mini-block compression | `PRIVATE` to `rocksql_common`, `rocksql_columnar` |
| `simdjson` | High-speed JSON/JSONB parsing | `PRIVATE` to `rocksql_common` |
| `re2` | Linear-time regex evaluation (`~`, `SIMILAR TO`, `regexp_*`) | `PRIVATE` to `rocksql_common` |
| `asio` | Standalone async C++20 coroutine TCP server | `PRIVATE` to `rocksql_server` |
| `cli11` | CLI flags, `ROCKSQL_*` env vars, and INI/TOML config parsing | `PRIVATE` to `rocksql_server` |
| `xxhash` | `XXH3-64` hashing and PAX segment/block checksums | `PUBLIC` via `rocksql_common` |
| `unordered-dense` | Open-addressed flat hash maps/sets (`ankerl::unordered_dense`) | `PUBLIC` via `rocksql_common` |
| `fmt`, `spdlog` | Structured logging and string formatting | `PUBLIC` via `rocksql_common` |
| `gtest` | Unit, integration, and SQL Logic Test harness | Test targets only |
