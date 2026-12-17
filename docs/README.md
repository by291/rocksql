# RockSQL Documentation

Welcome to the RockSQL engineering documentation. Every document covers a single topic and is organized by subsystem so you can jump directly to the architecture, storage internals, sidecar indexes, query stack, runtime governance, wire protocols, operations, or contributor workflows.

---

## Quick Reading Paths

- **New to RockSQL?** Start with [Architecture Overview](./architecture/overview.md), [SQL Reference](./query/sql-reference.md), and the 16 runnable demos in [`examples/README.md`](../examples/README.md).
- **Operating `rocksql-server`?** Read [Configuration & GUCs](./operations/configuration.md), [Observability & Flight Recorder](./operations/observability.md), and [Operational Runbooks](./operations/runbooks.md).
- **Contributing C++20 code?** Read [Compile Firewalls](./architecture/compile-firewalls.md), [Build System & Testing](./development/testing.md), and [Engineering Conventions & Extension Recipes](./development/conventions.md).
- **Tuning performance or HTAP isolation?** Read [Memory Governance](./runtime/memory-governance.md), [Cooperative MLFQ Scheduler](./runtime/scheduler.md), [Benchmarking Architecture](./development/benchmarking.md), and [CPU & Query Profiling](./development/profiling.md).

---

## Topic Index

### 1. Architecture (`docs/architecture/`)
| Guide | Summary |
| :--- | :--- |
| [Architecture Overview](./architecture/overview.md) | Dual-engine HTAP and multi-sidecar dataflow, 6 core design principles, 19-module / 6-library CMake DAG, end-to-end query/recovery lifecycles, and dependency stack. |
| [Compile Firewalls & Dependency Rules](./architecture/compile-firewalls.md) | Complete 19-module dependency matrix, header fan-in ceilings, Pimpl third-party isolation, and every rule enforced by `scripts/check_layer_deps.py`. |
| [Unified Sidecar & Index AM Framework](./architecture/sidecar-framework.md) | Open-closed `IndexAmSpec`/`IndexAmDescriptor`, `SidecarEngine`, lock-free `SidecarSyncDriver`, `SidecarCoordinator`, and `SidecarScanHelper`. |

### 2. Storage, Transactions & DDL (`docs/storage/`)
| Guide | Summary |
| :--- | :--- |
| [Row Store (RocksDB 5-CF UDT + BlobDB)](./storage/row-store.md) | Five column families (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`, `cf_blob`), Pimpl storage facades, MemComparable `KeyCodec`, `RowCodec` v2 & O(1) evolution, binary JSONB, TOAST BlobDB, and `RowStoreScanSession`. |
| [Transactions, MVCC & Crash Recovery](./storage/transactions.md) | `CommitWatermarkTracker`, 64-shard `ActiveTxnRegistry`, isolation levels, tiered/spilling `TxnWriteBuffer`, 3-stage pipelined Group Commit, `ChangeStream`, smart `MvccGc`, and `SIGKILL` recovery. |
| [Concurrency Control (Locks & SSI)](./storage/concurrency-control.md) | 64-shard `LockManager` (fast-path MDL, 6-mode lock matrix, row-to-table escalation, deadlock DFS), table-sharded `SsiManager` (`RO_SAFE`, `DEFERRABLE`), and `pg_locks`. |
| [MVCC Catalog & Metadata](./storage/catalog.md) | `cf_meta` Protobuf `CatalogStore`, 64-stripe MVCC history ring, `TableEpochPair`, RYOW overlay cache, `StatsManager`, `DeferredDropQueue`, `SequenceManager`, and `VirtualCatalogRegistry`. |
| [DDL & Schema Evolution](./storage/ddl.md) | Transactional `DdlExecutor`, `AlterTableExecutor` O(1) evolution vs. streaming rewrites, O(1) `TRUNCATE`, online non-blocking sidecar backfills, and `FkEnforcer` cascades. |

### 3. Columnar & Sidecar Indexes (`docs/indexes/`)
| Guide | Summary |
| :--- | :--- |
| [Native PAX Columnar Replicas](./indexes/columnar-pax.md) | Per-table opt-in PAX columnar replicas, 64K RowGroups / 4K Mini-Blocks, 5 adaptive encodings, 128B ZoneMaps, Late Materialization, `.del`/`DeltaStore`, `L2_OLAP` compaction, and Zero-WAL recovery. |
| [Vector Search & HNSW Indexes](./indexes/vector-hnsw.md) | `VECTOR(dim)` (`1..16000`), NEON/AVX2 SIMD distance kernels, `HnswGraph`, FP16/SQ8/BQ quantization, iterative filtered ANN, `VECTOR_INDEX` budget + cold reload, and 3-way CBO. |
| [Full-Text BM25 & Jieba Tokenization](./indexes/fulltext-bm25.md) | `USING bm25`, multi-column Okapi BM25F (`@@@`, `bm25_score`, `bm25_snippet`, Hybrid RRF), built-in C++20 Jieba Chinese tokenizer (DAG + HMM + zstd dictionary), `.bm25` segments, and Block-Max WAND. |
| [Trigram Inverted Indexes](./indexes/trigram-index.md) | `USING trigram`, UTF-8 4-namespace tagged grams + CJK bigrams, DNF extraction for `LIKE`/`ILIKE`/POSIX regex (`~`, `~*`), Leapfrog/Galloping intersection, and WAND Top-K `similarity()`. |
| [Native CSR/CSC Graph Indexes](./indexes/graph-csr.md) | `USING graph`, zero-hash Format v2 CSR+CSC segments (`~44 B/edge`), `GraphDeltaStore` + RYOW + ephemeral MVCC fallback, all 10 traversal & parallel analytics SQL functions, `rocksql_graph_indexes`, and single-snapshot ACID GraphRAG. |
| [Document Database (`JSONB`, `GIN`, `JSONPath`, `SQL/JSON`, `TOAST`)](./indexes/document-jsonb-gin.md) | Zero-DOM binary `JSONB`, inline transactional `USING gin` (`jsonb_ops` & `jsonb_path_ops`) with Bloom-probing `MultiGet` + adaptive Leapfrog intersection, `JSONPATH` VM + GIN pushdown, `SQL/JSON` & streaming `JSON_TABLE`, and `cf_blob` TOAST Integrated BlobDB. |

### 4. Query Processing (`docs/query/`)
| Guide | Summary |
| :--- | :--- |
| [SQL Dialect, Types & Error Reference](./query/sql-reference.md) | All 16 data types & PG OIDs, coercion lattices, complete SQL DDL/DML/query syntax, built-in scalar/aggregate/table functions, `EXPLAIN (ANALYZE, BUFFERS)`, and `SQLSTATE` error codes. |
| [Query Optimizer, Statistics & Plan Cache](./query/optimizer.md) | `Binder`, online `StatsManager` & SST midpoint `StatsAnalyzer`, 4-stage logical optimizer, DPhyp join ordering, dual-path property-enforced `PhysicalOptimizer`, `PlanCacheManager`, and `PspDispatcher`. |
| [Vectorized Execution Engine](./query/execution-engine.md) | `DataChunk` (`1024`-row batches), `Vector` encodings, `RowLayout`, 16-way SIMD `SwissTable`, zero-pipeline `PointExecutor`, `PipelineDriver`/`DagScheduler`, spillable operators, Morsel parallelism, and AQE. |

### 5. Runtime Governance (`docs/runtime/`)
| Guide | Summary |
| :--- | :--- |
| [Memory Governance & Spill Engine](./runtime/memory-governance.md) | 8-tier hierarchical `RootMemoryPool` (`OLTP_SHIELDED` floor, `GRAPH_INDEX` sub-cap, `ReparentToOlap`, `SpillableStageGroup`), elastic `BlockCache` hysteresis, unified single-fd `SpillEngine`, and RocksDB I/O isolation. |
| [Cooperative MLFQ Scheduler](./runtime/scheduler.md) | 4-tier MLFQ `CooperativeScheduler` (`L0_TXN_CONTROL`, `L0_OLTP`, `L1_INTERACTIVE`, `L2_OLAP`), `QueryExecutionBudget` demotion, lock-free direct handoff, `ScopedBlockingWait`, and `ConcurrencyPolicy`. |

### 6. Server, Session & Wire Protocols (`docs/server/`)
| Guide | Summary |
| :--- | :--- |
| [Server & Session Lifecycle](./server/server-lifecycle.md) | `Database::Open`/`~Database`, 4-layer `Session` facade, `TxnState`, `SessionConfig`/`GucRegistry`, `TxnStatementScope`, and `MdlExtractor`/`MetadataLockPlanner`. |
| [PostgreSQL v3 Wire Protocol](./server/wire-protocol.md) | Multi-Reactor Asio C++20 coroutine `PgServer` (TCP + Unix Domain Sockets), `RunOnScheduler`, lazy idle timers, Simple & Extended Query state machines, streaming `PortalSuspended`, and `PointDirectSink`. |
| [Extended COPY Protocol](./server/copy-protocol.md) | Streaming `COPY FROM/TO` over wire (`STDIN`/`STDOUT`) and sandboxed `--copy-dir` files supporting `TEXT`, `CSV`, `JSONL`, and native `.xlsx` workbooks, plus `ON_ERROR 'ignore'` and `WHERE`. |
| [Transactional LISTEN / NOTIFY](./server/listen-notify.md) | `NotificationBroker`, bounded `drop-oldest` `NotifyMailbox`, MVCC/savepoint staging in `SessionNotifyState`, zero-polling idle async `'A'` push, and `rocksql_notify_stats`. |

### 7. Operations (`docs/operations/`)
| Guide | Summary |
| :--- | :--- |
| [Configuration, CLI & GUCs](./operations/configuration.md) | Safe standalone vs. embedded defaults, `--total-memory-budget` sizing, all 45 CLI flags / `ROCKSQL_*` env vars / TOML options, and all 63 GUCs. |
| [Observability, Logging & Flight Recorder](./operations/observability.md) | 3-plane observability, Logging v2 (`LogComp`, `RSQL_LOG*`, dual-track JSON/kv, `SIGHUP` logrotate), 2 MiB lock-free Flight Recorder (`rocksql_dump_diagnostics()`), and all `pg_catalog` / `rocksql_*` views. |
| [Operational Runbooks](./operations/runbooks.md) | Step-by-step diagnosis and recovery playbooks for memory pressure (`53200`), sidecar lag, RocksDB write stalls, MVCC GC lag, spill exhaustion (`53100`), lock contention, and post-`SIGKILL` recovery. |

### 8. Development & Performance (`docs/development/`)
| Guide | Summary |
| :--- | :--- |
| [Build System & Testing](./development/testing.md) | CMake presets (`default`, `bench`, `debug`, `asan-ubsan`, `tsan`), 3-tier CTest pyramid, formatting/clang-tidy, real `fork()+execve()` `SIGKILL` crash harness, and wide-table HTAP gates. |
| [Engineering Conventions & Extension Recipes](./development/conventions.md) | Global Engine Lock Hierarchy DAG, core C++20 & runtime invariants, and step-by-step recipes for adding SQL functions, GUCs, `pg_catalog` views, physical operators, and Index AMs. |
| [Benchmarking Architecture](./development/benchmarking.md) | 3-layer local benchmark suite (Micro / Embedded Macro / Live Wire), CMake `bench` targets, Schema v1 JSON, noise-aware `compare.py`, and two-tier safety guardrails (`full` vs. `--safe`). |
| [CPU & Query Profiling](./development/profiling.md) | Zero-overhead `EXPLAIN (ANALYZE, BUFFERS)` + `ScopedRocksPerfGuard`, `bench.py profile <micro\|macro\|wire>` (`sample`/`perf`), top-down reactor/worker thread-role attribution, and Flight Recorder workflows. |
