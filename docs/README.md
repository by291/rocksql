# RockSQL Documentation

Welcome to the RockSQL engineering documentation. Every document covers a single topic and is organized by subsystem so you can jump directly to the architecture, storage internals, sidecar indexes, query stack, runtime governance, wire protocols, operations, or contributor workflows.

---

## Quick Reading Paths

- **New to RockSQL?** Start with [Architecture Overview](./architecture/overview.md), [SQL Reference](./query/sql-reference.md), [Release Notes (`CHANGELOG.md`)](../CHANGELOG.md), and the **20 runnable demos** in [`examples/README.md`](../examples/README.md).
- **Operating `rocksql-server`?** Read [Configuration & GUCs](./operations/configuration.md), [Observability & Flight Recorder](./operations/observability.md), and [Operational Runbooks](./operations/runbooks.md).
- **Contributing C++20 code?** Read [Compile Firewalls](./architecture/compile-firewalls.md), [Build System & Testing](./development/testing.md), and [Engineering Conventions & Extension Recipes](./development/conventions.md).
- **Tuning performance or HTAP isolation?** Read [Memory Governance](./runtime/memory-governance.md), [Cooperative MLFQ Scheduler](./runtime/scheduler.md), [Benchmarking Architecture](./development/benchmarking.md), and [CPU & Query Profiling](./development/profiling.md).

---

## Topic Index

### 1. Architecture (`docs/architecture/`)
| Guide | Summary |
| :--- | :--- |
| [Architecture Overview](./architecture/overview.md) | Dual-engine HTAP, 5-sidecar, KV, and time-series dataflow, **24-module / 7-library** CMake DAG, end-to-end query/recovery lifecycles, and dependency stack. |
| [Compile Firewalls & Dependency Rules](./architecture/compile-firewalls.md) | Declarative **24-module** dependency matrix, 12 third-party confinement rules, header fan-in ceilings, 7-file TLS allowlist, and `scripts/check_layer_deps.py`. |
| [Unified Sidecar & Index AM Framework](./architecture/sidecar-framework.md) | `src/sidecar/` CRTP `SidecarIndexManagerBase`, `SidecarEngine`/`SidecarEngineRegistry`, `ArtifactIoGate`, `MvccPkDeltaMap`, `SidecarBinaryFrame` v2, and `SidecarScanHelper`. |

### 2. Storage, Transactions, Partitioning, KV & DDL (`docs/storage/`)
| Guide | Summary |
| :--- | :--- |
| [Row Store (RocksDB 6-Active-CF UDT + BlobDB + Format v2)](./storage/row-store.md) | Seven CF descriptors (`default` + 6 active CFs: `cf_data`, `cf_index`, `cf_meta`, `cf_sys`, `cf_blob` TOAST, `cf_kv`), On-Disk Format v2 (`meta:format_version = "2"`), `TeeRocksLogger`, `KeyCodec`, `RowCodec` v2, and `RowStoreScanSession`. |
| [Declarative Partitioning & Lifecycle](./storage/partitioning.md) | `RANGE`/`LIST`/`HASH`/`DEFAULT` catalog model, MDL closures, static/dynamic pruning & `PartitionAppend`, auto-interval creation, O(1) TTL `retention`, `pg_inherits`/`pg_partitioned_table`, and `columnar_mode` inheritance. |
| [Low-Latency KV Engine (`cf_kv`)](./storage/kv-engine.md) | Non-MVCC `cf_kv` binary envelope, 1024-stripe locks, TTL compaction filter, direct `KvStore*`, 17 scalar + 2 scan TVFs, `KvDirectPlan`, `rocksql.kv_sync_wal`, and `rocksql_kv_stats`. |
| [Transactions, MVCC & Crash Recovery](./storage/transactions.md) | `CommitWatermarkTracker`, 64-shard `ActiveTxnRegistry`, TOAST single-owner lifecycle, `TxnCaggDirtyTracker`, 3-stage pipelined Group Commit, `ChangeStream`, smart `MvccGc`, and 5/5 sidecar `SIGKILL` recovery. |
| [Concurrency Control (Locks & SSI)](./storage/concurrency-control.md) | 64-shard `LockManager` (fast-path MDL, partition/CAGG closures, WFG cycle delegation), table-sharded `SsiManager` (`RO_SAFE`, `DEFERRABLE`), and `pg_locks`. |
| [MVCC Catalog & Metadata](./storage/catalog.md) | `cf_meta` Protobuf `CatalogStore` (`catalog_codec*.cpp` split), unified `IndexCatalogEntryPb` `oneof am_spec`, `pg_am` (9 rows), `pg_partitioned_table`/`pg_inherits`, `MaterializedViewCatalogEntry` (`relkind='m'`), `IndexStats`/`JsonbColumnStats`/`SpatialColumnStats`. |
| [DDL & Schema Evolution](./storage/ddl.md) | Transactional `DdlExecutor`, `AlterTableExecutor`, `ATTACH`/`DETACH`/`DROP PARTITION`, `USING pax`/`USING gist`, `columnar_mode`, `CREATE MATERIALIZED VIEW ... WITH (continuous = on)`, `online_storage_ops`, and `FkEnforcer` cascades. |

### 3. Columnar & Sidecar Indexes (`docs/indexes/`)
| Guide | Summary |
| :--- | :--- |
| [Native PAX v2 Three-Mode Columnar Storage](./indexes/columnar-pax.md) | `REPLICA` / `TIERED` / `APPEND_ONLY` (`USING pax`), **8 encodings** (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`), `SpatialZoneMapPb`, `PaxSegmentLedger`, `S_patch`/`PaxPkBloomFilter`, targeted `VACUUM <table>;`, and `rocksql_columnar_tables`/`rocksql_pax_encoding_stats`. |
| [Spatial HTAP (`GEOMETRY`, `USING gist` & `SPATIAL_JOIN`)](./indexes/spatial-htap.md) | `RSG1` 40B binary envelope, `GEOMETRY` (`OID 6010`), GEOS 3.15 C-API confinement, flat `StrTree` (`SidecarBinaryFrame` v2), `PhysicalSpatialIndexScan` (`&&`, `<->`), 2D `16×16` grid CBO, PAX spatial ZoneMaps, and parallel block-spill `SPATIAL_JOIN`. |
| [Vector Search & HNSW Indexes](./indexes/vector-hnsw.md) | `VECTOR(dim)` (`1..16000`), NEON/AVX2 SIMD distance kernels, `HnswGraph`, FP16/SQ8/BQ quantization, `SidecarIndexManagerBase` residency/IO-gate parity, and 3-way CBO. |
| [Full-Text BM25 & Jieba Tokenization](./indexes/fulltext-bm25.md) | `USING bm25`, multi-column Okapi BM25F (`@@@`, `bm25_score`, `bm25_snippet`, Hybrid RRF), built-in C++20 Jieba Chinese tokenizer, v2 `.bm25` segments, and Block-Max WAND. |
| [Trigram Inverted Indexes](./indexes/trigram-index.md) | `USING trigram`, UTF-8 4-namespace tagged grams + CJK bigrams, DNF extraction for `LIKE`/`ILIKE`/POSIX regex (`~`, `~*`), Leapfrog/Galloping intersection, and WAND Top-K `similarity()`. |
| [Native CSR/CSC Graph Indexes](./indexes/graph-csr.md) | `USING graph`, zero-hash Format v2 CSR+CSC segments (`~44 B/edge`), `SidecarIndexManagerBase` parity, all 10 traversal & analytics SQL functions, `rocksql_graph_indexes`, and ACID GraphRAG. |
| [Document Database (`JSONB`, `GIN`, `JSONPath`, `SQL/JSON`, `TOAST`)](./indexes/document-jsonb-gin.md) | Zero-DOM binary `JSONB`, inline transactional `USING gin` (`jsonb_ops` & `jsonb_path_ops`), `JSONPATH` (`4072`) VM + GIN pushdown, `SQL/JSON` & streaming `JSON_TABLE`, strict PG16 array-literal coercion, and `cf_blob` TOAST. |

### 4. Query Processing (`docs/query/`)
| Guide | Summary |
| :--- | :--- |
| [SQL Dialect, Types & Error Reference](./query/sql-reference.md) | All **18 concrete SQL types** (`20` `TypeId` enums), `server_version = "16.0 (RockSQL 0.2.0)"`, 283 built-in descriptors, full DDL/DML/Partition/PAX/Spatial/Time-Series/CAGG/KV syntax, `EXPLAIN`, and `SQLSTATE` codes. |
| [Time-Series Analytics & Continuous Aggregates](./query/timeseries-cagg.md) | Named args, temporal `generate_series`, `date_bin`/`time_bucket` + monotonic pushdown, `first`/`last`/`counter_delta`/`rate`/`lttb`, O(1)-RAM `PhysicalGapfillNode`, PAX TS codecs, and `TIERED` real-time Continuous Aggregates (`cagg_dirty`, `SIGKILL` recovery). |
| [Query Optimizer, Statistics & Plan Cache](./query/optimizer.md) | `Binder`, `StatsManager`/`StatsAnalyzer`, 4-stage RBO + DPhyp CBO, Spatial `16×16` grid CBO, Partition pruning, `DeriveTimeBucketRangeConjuncts`, `KvDirectPlan`, `PlanCacheManager` (`MatviewEpochDep`), and `PspDispatcher`. |
| [Vectorized Execution Engine](./query/execution-engine.md) | `DataChunk` (`1,024`-row batches), `Vector`, `SwissTable`, `PointExecutor`, `Session::ExecuteChunks()`, `PhysicalSpatialIndexScan`/`SPATIAL_JOIN`, `PhysicalGapfillNode`, `JSON_TABLE`, `fk_enforcer` split, and 5-header `physical_plan`. |

### 5. Runtime Governance (`docs/runtime/`)
| Guide | Summary |
| :--- | :--- |
| [Memory Governance & Spill Engine](./runtime/memory-governance.md) | **12 `MemoryPoolKind` enums / 10 `rocksql_memory_pools` rows** (incl. `graph_index` & `spatial_index`), elastic `BlockCache`, single-fd `SpillEngine` (`spill_compression`), and RocksDB I/O isolation. |
| [Cooperative MLFQ Scheduler](./runtime/scheduler.md) | 4-tier MLFQ `CooperativeScheduler`, **2-thread `ResourceScheduler`** (`maint_coord_thread_` timer-wheel multiplexing 5 tasks + dedicated `gc_thread_`), `QueryExecutionBudget`, and `ScopedBlockingWait`. |

### 6. Server, Session & Wire Protocols (`docs/server/`)
| Guide | Summary |
| :--- | :--- |
| [Server & Session Lifecycle](./server/server-lifecycle.md) | `Database::Open`/`~Database`, Format v2 + 6 active CFs, `GlobalRuntimeConfig`, `Database::FlushSidecar(SidecarKind)`, `online_storage_ops`, 5 sidecars, lifecycle/CAGG managers, and `Session` facade. |
| [PostgreSQL v3 Wire Protocol](./server/wire-protocol.md) | Multi-Reactor Asio TCP + UDS (`--unix-socket-dir`), pure-`DataChunk` PG Wire, `Session::ExecuteChunks()`, `16.0 (RockSQL 0.2.0)`, 18 types, 78 GUCs, and 44 virtual views. |
| [Extended COPY Protocol](./server/copy-protocol.md) | Streaming `COPY FROM/TO` (`STDIN`/`STDOUT` & sandboxed `--copy-dir`) supporting `TEXT`, `CSV`, `JSONL`, and `.xlsx` across all 18 types, `APPEND_ONLY`, partitioned tables, and `cf_blob` TOAST. |
| [Transactional LISTEN / NOTIFY](./server/listen-notify.md) | `NotificationBroker`, bounded `drop-oldest` `NotifyMailbox`, MVCC/savepoint staging in `SessionNotifyState`, zero-polling idle async `'A'` push, and `rocksql_notify_stats`. |

### 7. Operations (`docs/operations/`)
| Guide | Summary |
| :--- | :--- |
| [Configuration, CLI & GUCs](./operations/configuration.md) | Safe standalone vs. embedded defaults, `--total-memory-budget` sizing, all **50 CLI flags** (`--config` + 49 `ROCKSQL_*`), and all **78 GUCs / 79 keys** (`48 USERSET`, `13 POSTMASTER_RO`, `7 INTERNAL_RO`, `10 GLOBAL_ADMIN`). |
| [Observability, Logging & Flight Recorder](./operations/observability.md) | 3-plane observability, `TeeRocksLogger`, Logging v2, 2 MiB lock-free Flight Recorder (scalar `rocksql_dump_diagnostics([max_events])`), **10** memory pool rows, and all **44** virtual views (**17 `rocksql_*`**). |
| [Operational Runbooks](./operations/runbooks.md) | Playbooks for memory pressure (`53200`), format v2 fresh-data-dir rule, `columnar_mode`, 5 sidecars, CAGG refresh/recovery, `cf_kv`/`cf_blob` GC, write stalls, spill exhaustion (`53100`), and `SIGKILL` recovery. |

### 8. Development & Performance (`docs/development/`)
| Guide | Summary |
| :--- | :--- |
| [Build System & Testing](./development/testing.md) | CMake presets, 7-library / 24-module DAG, **148** unit / **109** integration `.cpp` files, **11** SLT / **58** live wire E2E suites, `tests/common/test_db_fixture.hpp`, `SIGKILL` harness, and HTAP gates. |
| [Engineering Conventions & Extension Recipes](./development/conventions.md) | Global Engine Lock Hierarchy DAG, `src/sidecar/sidecar_engine.hpp` & `SidecarIndexManagerBase`, `GEOS::geos_c` confinement, 7-file TLS allowlist, and step-by-step extension recipes. |
| [Benchmarking Architecture](./development/benchmarking.md) | 3-layer local benchmark suite (**13 `rocksql_bench_*` targets**: 12 micro + 1 macro wired in `bench.py`), Schema v1 JSON, noise-aware `compare.py`, and `full` vs. `--safe` guardrails. |
| [CPU & Query Profiling](./development/profiling.md) | `EXPLAIN (ANALYZE, BUFFERS)` + `ScopedRocksPerfGuard`, `bench.py profile`, scalar `SELECT rocksql_dump_diagnostics()`, `rocksql_storage_stats`, and `SET rocksql.log_components`. |
