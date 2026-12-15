# RockSQL Architecture

RockSQL is a single-node, PostgreSQL-compatible **HTAP** (Hybrid Transactional/Analytical Processing) and multi-modal search relational database engine written in **C++20**. It pairs a strongly consistent, MVCC/SSI transactional row store built on RocksDB User-Defined Timestamps (UDT) with three asynchronous, ChangeStream-driven sidecar engines — native **PAX columnar replicas**, **HNSW vector indexes**, and **BM25/Trigram inverted text indexes** — coordinated under unified memory governance, cooperative multi-tier scheduling, and strict compile-time module firewalls.

---

## 1. Dual-Engine HTAP & Multi-Sidecar Dataflow

RockSQL serves low-latency OLTP transactions, vectorized OLAP analytics, ANN vector search, full-text BM25/BM25F search (English + native Jieba Chinese tokenization), Trigram `LIKE`/`ILIKE`/regex/similarity search, `COPY` bulk streaming (`TEXT`/`CSV`/`JSONL`/`XLSX`), and transactional `LISTEN`/`NOTIFY` from a single process without duplicating transaction management or compromising snapshot isolation:

```
                         PostgreSQL v3 Wire Clients (psql, psycopg, JDBC)
                                                │
                                        TCP / Unix Socket
                                                ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  rocksql_server  (Multi-Reactor Asio TCP/UDS -> PgServer -> PgConnection)              │
│   • PgConnection core + pg_connection_copy_notify (COPY frames & async NOTIFY 'A')     │
│   • Session thin facade -> SessionTxnController | ExtendedQueryRegistry                │
│                          | QueryStreamRunner    | SessionCopyCoordinator               │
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
│   • CommitWatermarkTracker (Global TSO / VisibleTs)         │  │  3 Sidecar Engines    │
│   • TxnDdlJournal (unified SidecarDdlOp / DeferredDropOp)   │  │  (SidecarSyncDriver   │
│   • Post-Commit ChangeStream (64 MiB Bounded Ring) ─────────┼─►│   + SidecarEngine):   │
└─────────────────────────────┬───────────────────────────────┘  │  • src/columnar/      │
                              │                                  │    PAX Replicas       │
                              ▼                                  │  • src/vector_index/  │
┌─────────────────────────────────────────────────────────────┐  │    HNSW + Quant       │
│  rocksql_storage  (RocksEngine Pimpl — 4-CF UDT RocksDB)    │  │  • src/text_index/    │
│   • cf_data  (0x01, UDT, 16 KiB, LZ4->ZSTD, 6B prefix)      │  │    BM25F + Trigram    │
│   • cf_index (0x02, UDT,  4 KiB, LZ4,       9B prefix)      │  └───────────────────────┘
│   • cf_meta  (0x03, UDT,  4 KiB, LZ4,       Catalog PB)     │
│   • cf_sys   (plain,      4 KiB, LZ4,       Watermarks)     │
└─────────────────────────────────────────────────────────────┘
          ▲                                         ▲
          │  Unified Governance & Spill Planes      │
          ├─────────────────────────────────────────┤
          │  src/runtime/: RootMemoryPool (5 Tiers) │
          │  • SpillEngine • CooperativeScheduler   │
          └─────────────────────────────────────────┘
```

### Core Architectural Principles

1. **Authoritative Row Store, Asynchronous Sidecars**: RocksDB (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`) is the single source of transactional truth. All three sidecar engines — PAX columnar replicas (`src/columnar/`), HNSW vector indexes (`src/vector_index/`), and BM25/Trigram inverted indexes (`src/text_index/`) — share `SidecarSyncDriver` (Dekker lost-wakeup-free cooperative sync & drain) and implement `SidecarEngine`, orchestrated through `SidecarCoordinator` (`src/server/sidecar_coordinator.{hpp,cpp}`). Sidecars never block OLTP commits and transparently fall back to exact row-store scans on catch-up timeout, resync, eviction, or large uncommitted RYOW write sets (`> 65,536` rows).
2. **Format-Agnostic Scan & Sidecar Contracts**: `PhysicalSeqScan` interacts with row and PAX storage solely through `TableScanSession` (`src/execution/scan/table_scan_session.hpp`). Vector, BM25, and Trigram scan operators share MVCC catch-up gating, batched base-row verification, RYOW overlays, and full-table fallback through `SidecarScanHelper` (`src/execution/operators/sidecar_scan_helper.{hpp,cpp}`).
3. **Open-Closed 4-Access-Method Index Metadata**: `IndexCatalogEntry` carries a lifted `sidecar_artifact_id` and an immutable `std::shared_ptr<const IndexAmSpec> am_spec` (`nullptr` for B-Tree), with `HnswIndexSpec`, `Bm25IndexSpec`, `TrigramIndexSpec`, and the static `IndexAmDescriptor` registry localized to `src/catalog/index_am.{hpp,cpp}`.
4. **Unified Memory & Compute Governance (`src/runtime/`)**: `RootMemoryPool` (`src/runtime/memory_pool.hpp`) enforces a single atomic RAM ceiling across 7 tiers (`OLTP_SHIELDED`, `OLAP_SPILLABLE`, `NON_SPILLABLE`, `TXN_WRITE`, `COLUMNAR_CACHE`, `VECTOR_INDEX`, `TEXT_INDEX`) with hysteresis-guarded elastic RocksDB `BlockCache` resizing. `CooperativeScheduler` (`src/runtime/cooperative_scheduler.hpp`) multiplexes `L0_TXN_CONTROL`, `L0_OLTP`, `L1_INTERACTIVE` (including sidecar sync workers), and `L2_OLAP` (analytical pipelines, sidecar backfills, and compaction) with `ScopedBlockingWait` (`src/common/obs/blocking_wait_scope.hpp`) compensation threads.
5. **Multi-Layer `Session` Facade**: `Session` (`src/server/session.{hpp,cpp}`) preserves a stable public API for `PgConnection` and embedded callers while delegating state to 4 focused collaborators destroyed in deterministic reverse order: `SessionCopyCoordinator` -> `QueryStreamRunner` -> `ExtendedQueryRegistry` -> `SessionTxnController` -> `SessionNotifyState` -> `SessionActivity`.
6. **Compile-Time Architectural Firewalls**: The codebase builds as a coarse **6-library acyclic CMake DAG** while modular `scripts/check_layer_deps.py` enforces fine-grained **18-module `#include` boundaries with 0 strongly connected components (SCCs)** and a non-blocking `[WARN]` advisory for human-authored TUs exceeding 2,500 lines (currently **0 warnings**).

---

## 2. 18 Logical Modules in a 6-Library Acyclic CMake DAG

RockSQL organizes `src/` into **18 strictly acyclic logical modules** compiled into **6 coarse static libraries** (`CMakeLists.txt`) linked into the `rocksql-server` executable (`src/main.cpp`):

```
rocksql_common        (src/common/{base,types,obs,vector}/ + src/text/ + src/notify/ + src/runtime/;
                       PUBLIC: fmt, xxHash, unordered_dense; PRIVATE: spdlog, simdjson, re2, lz4, zstd)
  └── rocksql_storage (src/storage/ + src/txn/ + src/catalog/; PRIVATE: RocksDB, protobuf)
        └── rocksql_core (src/function/ + src/plan/)
              ├── rocksql_execution (src/columnar/ + src/vector_index/ + src/text_index/ + src/execution/;
              │                      PRIVATE: protobuf, lz4, zstd)
              └── rocksql_frontend  (src/parser/ + src/binder/ + src/optimizer/; PRIVATE: libpg-query)
                    └── rocksql_server (src/ddl/ + src/server/; PRIVATE: CLI11, asio, zlib, expat, libzip)
                          └── rocksql-server (executable)
```

### Library Catalog & Dependency Matrix

| # | Target | `PUBLIC` Engine Deps | `PUBLIC` Third-Party | `PRIVATE` Third-Party | Logical Modules & Primary Components |
|---|---|---|---|---|---|
| 1 | `rocksql_common` | *(none)* | `fmt`, `xxHash`, `unordered_dense` | `spdlog`, `simdjson`, `re2`, `lz4`, `zstd` | • `src/common/`: zero-root 4-tier leaf (`base/`, `types/` incl. `Value`/`LogicalType`/JSONB/vector codecs, `obs/` incl. `logging`/`flight_recorder`/`session_activity`/`engine_telemetry`/`blocking_wait_scope`, `vector/` incl. `Vector`/`DataChunk`/`ValidityMask`)<br>• `src/text/`: tokenizers, native C++20 Jieba + generated dict asset (`assets/jieba_dict_data.cpp`), BM25 & Trigram query compilers (`trigram_dnf.hpp`)<br>• `src/notify/`: `NotificationBroker`, `NotifyMailbox`, `SessionNotifyState`<br>• `src/runtime/`: `RootMemoryPool`, `SpillEngine`, `CooperativeScheduler`, `WorkloadBudget`, `TupleDataCollection`/`RowLayout`/`HashTable`, `SidecarSyncDriver`, `SidecarEngine` |
| 2 | `rocksql_storage` | `rocksql_common` | *(inherited)* | `RocksDB::rocksdb`, `protobuf::libprotobuf` | • `src/storage/`: `RocksEngine` Pimpl, `StorageAccess`, `KeyCodec`, `RowCodec`, `ScanPredicate`<br>• `src/txn/`: `Transaction`, `TxnManager`, `TxnWriteBuffer`, `LockManager`, `SsiManager`, `CommitWatermarkTracker`, `ChangeStream`, `MvccGc`, `TxnDdlJournal` (`SidecarDdlOp`)<br>• `src/catalog/`: MVCC `cf_meta` `Catalog`/`CatalogStore`/`CatalogCodec`, `IndexAmDescriptor`/`IndexAmSpec`, `SequenceManager`, `StatsManager`, `DeferredDropQueue`, virtual `pg_catalog/` (`pg_live_catalog_tables.cpp`, `rocksql_telemetry_views.cpp`, `static_tables.cpp`, `empty_views.cpp`, `pg_formatters.cpp`) |
| 3 | `rocksql_core` | `rocksql_storage` | *(inherited)* | *(none)* | • `src/function/`: immutable `FunctionRegistry`, `FunctionContext`, unified `builtins/` (incl. vector, fulltext, trigram, notify, jsonb, array, composite)<br>• `src/plan/`: pure binder-free physical IR (`plan_types`, `physical_expr`, `physical_plan`, `const_eval`, `explain`) |
| 4 | `rocksql_execution` | `rocksql_core` | *(inherited)* | `protobuf::libprotobuf`, `lz4`, `zstd` | • `src/columnar/`: PAX segments, `DeltaStore`, `ColumnarReplica`, `ColumnarManager`<br>• `src/vector_index/`: `HnswGraph`, `HnswFormat`, `vector_quant` (FP16/SQ8/BQ), `VectorDeltaStore`, `VectorIndex`/`Manager`<br>• `src/text_index/`: `Bm25Segment`, `bm25_cursor` (Block-Max WAND), `trigram_cursor` (DNF Leapfrog & Jaccard WAND), `TextDeltaStore`, `TextIndex`/`Manager`<br>• `src/execution/`: `ExpressionExecutor`, `scan/`, `operators/` (incl. `SidecarScanHelper` & 3 sidecar scan ops), `PointExecutor`, `PipelineBuilder`, `DagScheduler`, `ParallelGather`, `RuntimeFilter`, `FkEnforcer`, `StatsAnalyzer`, `PerfProfiler` |
| 5 | `rocksql_frontend` | `rocksql_core` | *(inherited)* | `unofficial::libpg-query` | • `src/parser/`: PostgreSQL SQL parser Pimpl (`parse_stmt`, `parse_dml`, `parse_utility`, `parse_ddl`, `parse_expr`), AST, formatter<br>• `src/binder/`: name/type resolver (`binder`, `bind_select`, `bind_dml`, `bind_ddl`, `bind_ddl_index`, `bind_ddl_alter`, `bind_expr*`, `bind_functions`), `ParsedExprCache`<br>• `src/optimizer/`: `LogicalPlanner`, `analysis/`, `rewrites/` (incl. 3-TU `constraint_rewrites*`), `cbo/`, `physical/` (`physical_scan_candidates`, `physical_vector_candidates`, `physical_bm25_candidates`, `physical_trigram_candidates`, joins, agg, DML), `PointPlanner`, `PspDispatcher` |
| 6 | `rocksql_server` | `rocksql_frontend`, `rocksql_execution` | *(inherited)* | `CLI11`, `asio`, `zlib`, `expat`, `libzip` | • `src/ddl/`: `DdlContext` (embedding `EngineServices`), `DdlExecutor`, `AlterTableExecutor`<br>• `src/server/`: `Database`, `SidecarCoordinator`, `Session` facade + `SessionTxnController`/`ExtendedQueryRegistry`/`QueryStreamRunner`/`SessionCopyCoordinator`, `PlanCacheManager`, `MdlExtractor`, `MetadataLockPlanner`, `GucRegistry`, `ResourceScheduler`, `CliConfig`, `copy/` (`TEXT`/`CSV`/`JSONL`/`XLSX`), `wire/` (`PgServer`, `PgConnection` + `pg_connection_copy_notify`) |

### Build, Codegen & Generated Asset Isolation (`CMakeLists.txt`)

- **Language & Warnings**: C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`) with `-Wall -Wextra -Wpedantic` across all 6 libraries, `rocksql-server`, and test binaries (0 `src/` warnings).
- **Isolated Protobuf Codegen**: `src/catalog/proto/catalog.proto` and `src/columnar/proto/columnar.proto` generate `.pb.cc`/`.pb.h` into `${CMAKE_CURRENT_BINARY_DIR}/generated` (`SYSTEM PRIVATE` on `rocksql_storage` and `rocksql_execution`). Generated `.pb.cc` files compile with `-w` and `SKIP_LINTING ON`, and both targets define `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` (`PRIVATE`) for ASan ABI compatibility with prebuilt vcpkg `libprotobuf.a`.
- **Generated Jieba Dictionary Asset**: `src/text/assets/jieba_dict_data.cpp` (generated by `scripts/build_jieba_dict.py`) is marked `COMPILE_OPTIONS "-w"` and `SKIP_LINTING ON`, excluded from the `tidy` regex, and explicitly excluded as a generated binary asset from the 2,500-LOC human-authored TU advisory.

---

## 3. Compile-Firewall Rule Catalog (`scripts/check_layer_deps.py`)

`scripts/check_layer_deps.py` is structured into focused, single-responsibility rule functions (`<= 150` lines each) operating over a shared `DepGraph`. It parses every `.hpp` and `.cpp` under `src/` (plus `tests/` and `benchmarks/` where noted), computes transitive `#include` closures, runs Tarjan's SCC algorithm over the 18-module graph, and exits non-zero on any regression.

### 3.1 Transitive `.cpp` Header Fan-In Ceilings

| Header / Pattern | Max Allowed Fan-In (`src/**/*.cpp`) | Architectural Rationale |
|---|---|---|
| `txn/txn.hpp` | `<= 20.0%` | Keeps heavy MVCC write-buffer and iterator types out of frontend, runtime, and common TUs |
| `txn/lock_manager.hpp` | `<= 8.0%` | Decoupled from `txn/txn.hpp` via `txn/lock_mode.hpp` + forward declaration |
| `txn/ssi_manager.hpp` | `<= 8.0%` | Decoupled from `txn/txn.hpp` via forward declaration |
| `text/text_tokenizer.hpp` | `<= 8.0%` | Decoupled from `catalog_types.hpp` (via `common/base/index_enums.hpp`) and `physical_plan.hpp` (via `text/trigram_dnf.hpp`) |
| `<rocksdb/...>` | `<= 2.5%` | Enforces strict Pimpl confinement inside `rocksql_storage` |

### 3.2 Pimpl & Third-Party Isolation Rules

| Rule ID | Boundary | Exact Allowlist / Constraint |
|---|---|---|
| **2b, 2e** | **RocksDB Pimpl** | `<rocksdb/...>` is strictly confined to `storage/rocks_engine{,_io,_range}.cpp`, `storage/storage_perf.cpp`, private `storage/rocks_engine_internal.hpp`, and test-only `storage/rocks_engine_test_access.hpp`. `src/execution/` must never include `storage/rocks_engine.hpp` (must use `StorageAccess`), and `execution/perf_profiler.hpp` never pulls `<rocksdb/...>`. |
| **2g** | **Protobuf & JSON** | Generated `.pb.h` headers and `<google/protobuf/...>` are confined strictly to `catalog/catalog_codec.cpp`, `columnar/pax_encoder.cpp`, and `columnar/columnar_manifest.cpp`. Zero `nlohmann-json` includes across `src/` and `tests/`. |
| **2u** | **`libpg-query` Pimpl** | `<pg_query.h>` and `pg_query.pb-c.h` are strictly confined to `src/parser/`. |
| **2j, 2k** | **Wire & Asio** | `server/wire/*` headers may only be included by `src/server/wire/*` and `src/main.cpp`. `<asio/...>` / `<asio.hpp>` is confined to 7 files: `pg_wire_async.hpp`, `pg_wire.cpp`, `pg_connection.hpp`, `pg_connection_internal.hpp`, `pg_connection.cpp`, `pg_connection_copy_notify.cpp`, and `pg_server.cpp`. |
| **2aa, 2ab** | **Logging, Codecs & XLSX** | `<spdlog/...>` is confined strictly to `common/obs/logging.cpp` (`spdlog::spdlog` is `PRIVATE` on `rocksql_common`). Zero relative local `#include`s. `simdjson` -> `common/types/jsonb_codec.cpp`; `re2` -> `common/base/text_utils.cpp`; `lz4` -> `runtime/spill_*`, `columnar/pax_*`; `zstd` -> `runtime/spill_*`, `text/jieba_tokenizer.cpp`, `columnar/pax_*`; `<zip.h>`, `<expat.h>`, `<zlib.h>` -> `server/copy/copy_xlsx.cpp`. |

### 3.3 Module Layering, Hygiene, Sidecar & Subsystem Rules

| Rule ID | Category | Enforced Invariant |
|---|---|---|
| **SCC** | Acyclic Module Graph | Tarjan SCC over all module directories under `src/` must yield **0 cycles**. |
| **2a** | Pure AST | `parser/ast.hpp` has zero transitive includes of `storage/`, `txn/`, `catalog/`, or `<rocksdb/...>`. |
| **2c, 2r** | Pipeline Isolation | `execution/pipeline.hpp` and `execution/pipeline_driver.hpp` have zero transitive includes of umbrella `execution/operator.hpp` or concrete `execution/operators/*`; `pipeline_builder*.{hpp,cpp}` never includes umbrella `execution/operator.hpp`. |
| **2d, 2d-runtime, 2d-notify, 2d-text, 2f** | Foundation & Lower Layers | `common/` has zero loose root files and zero outgoing module deps (`base -> types -> obs -> vector`); `runtime/` -> `common/` only; `notify/` -> `common/{base,obs}` only (consumed only by `function/` & `server/`); `text/` -> `common/base` only; `storage/` -> `common/{base,types,obs}` (+ `common/vector` in `scan_predicate.*`, zero `runtime/`); `txn/` -> `{common, runtime, storage}`; `catalog/` -> `{common/{base,types,obs}, runtime, storage, txn}` (zero `common/vector`, `text/`, or `notify/`). |
| **2h** | Dead Headers | Deleted legacy headers (`shared_gate.hpp`, `execution/memory_manager.hpp`, `optimizer/const_eval.hpp`, `planner/planner.hpp`, `server/stats_analyzer.hpp`, `worker_pool.hpp`, etc.) cannot reappear. |
| **2i** | DDL & Stats | `src/ddl/` has zero `server/` or wire includes; `src/execution/stats/` has zero `server/` or `optimizer/` includes. |
| **2l, 2q, 2s, 2t, 2ac** | Private Internal Headers | All `*_internal.hpp` headers across `common/`, `runtime/`, `storage/`, `txn/`, `catalog/` (incl. `pg_catalog_live_internal.hpp`), `columnar/`, `text_index/` (`bm25_segment_internal.hpp`), `function/`, `parser/` (`parser_internal.hpp`), `binder/`, `optimizer/` (incl. `constraint_rewrites_internal.hpp`, `physical_optimizer_internal.hpp`), `execution/`, `ddl/`, and `server/` (`session_internal.hpp`, `pg_connection_internal.hpp`) are confined strictly to their sibling `.cpp` TUs (also scanned across `tests/` and `benchmarks/`). |
| **2m, 2u, 2v** | Frontend / Plan / Execution | `function/` -> `{common, notify, text, runtime, storage, txn, catalog, function}`; `parser/` -> `{common/base, common/types, parser}`; `binder/` -> zero `{notify, text, columnar, vector_index, text_index, plan, optimizer, execution, ddl, server}`; `plan/` & `execution/` -> zero `{binder, parser, optimizer, ddl, server}`; `optimizer/` -> zero `execution/`. |
| **2n** | **Zero Session/Query TLS** | Legacy TLS RAII guards are banned. Non-comment `thread_local` across `src/` is strictly restricted to 6 mechanical files: `common/obs/blocking_wait_scope.cpp`, `runtime/cooperative_scheduler.cpp`, `common/obs/logging.cpp`, `common/types/jsonb_codec.cpp`, `function/builtins/bytea_uuid.cpp`, and `function/builtins/math.cpp`. |
| **2o, 2p** | **Spill I/O & Zero RTTI** | Zero raw POSIX `::open`/`::lseek`/`::pread`/`::pwrite` in `src/ddl/` and `src/execution/`; zero `dynamic_cast<...>` across `src/`. |
| **2w** | **Test Hygiene & Isolation** | Zero `phase\d` filenames or test identifiers under `tests/{unit,integration,e2e}/`; dynamic `CMakeLists.txt` header-isolation checks across `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, and `rocksql_engine_unit_tests`. |
| **2x, 2y, 2z** | **Optimizer & IR Hygiene** | `value_domain.hpp` & `expr_properties.hpp` private to `src/optimizer/`; zero `std::unordered_{map,set}` in `src/optimizer/`; exclusive cost annotation via `AnnotateNodeCost` across all `optimizer/physical/` lowering TUs (incl. vector/BM25/trigram candidates); single `StorageFormat` & `StorageAccessPath` defs; pure Logical IR. |
| **3a, 3b** | **Runtime Unification** | Zero includes or on-disk remnants of 7 retired memory/spill paths and 7 retired scheduling paths. |
| **3c, 3d, 3e** | **Sidecar Engine Firewalls** | `src/columnar/`, `src/vector_index/`, and `src/text_index/` are mutually isolated from each other and from upper/RocksDB/Asio layers (`text_index/` may depend on `text/`, `vector_index/` and `columnar/` may not). `seq_scan.cpp` contains zero direct `KeyCodec`/`RowCodec` decodes. |
| **3f, 3g, 3h** | **Index AM & Sidecar Unification** | `catalog/catalog_types.hpp` contains zero concrete AM specs or parallel `std::optional<*IndexSpec>` fields; zero retired triplicated sidecar DDL/drop/backfill symbols across `src/`; `SidecarScanHelper` private to the 3 sidecar scan operators. |
| **3i** | **`server/copy/` & `Session` Firewall** | Inside `src/server/copy/`, only `copy_executor.cpp` may include `txn/txn.hpp` or `server/session_internal.hpp`; `Session` collaborator headers (`session_config.hpp`, `session_txn.hpp`, `session_extended_state.hpp`, `session_stream_runner.hpp`, `session_copy_coordinator.hpp`) stay free of `txn/txn.hpp`, `session_internal.hpp`, and `server/wire/*`. |
| **TU Size** | **Non-Blocking 2,500-LOC Advisory** | Flags any human-authored `src/**/*.cpp` exceeding 2,500 lines (explicitly excluding generated `src/text/assets/jieba_dict_data.cpp`; baseline **0 warnings**). |

---

## 4. End-to-End Lifecycles & Runtime Coordination

### 4.1 Query Execution Lifecycle

1. **Ingress & Scheduling**: `PgConnection` parses PostgreSQL v3 Simple (`Q`), Extended (`Parse`/`Bind`/`Describe`/`Execute`/`Sync`), `COPY` (`'d'`/`'c'`/`'f'`), and async `NOTIFY` (`'A'`) traffic on the Asio I/O reactor (`src/server/wire/`) and submits work onto `CooperativeScheduler` (`WorkloadTier::L0_OLTP`, demoting dynamically to `L2_OLAP` via `QueryExecutionBudget`).
2. **Metadata Locking & Snapshot Acquisition**: `MdlExtractor` / `MetadataLockPlanner` acquires table/schema MDL modes (`ACCESS_SHARE`, `ROW_EXCLUSIVE`, `SHARE_UPDATE_EXCLUSIVE` for `ANALYZE` and online sidecar backfills, `ACCESS_EXCLUSIVE` for schema-altering DDL). `SessionTxnController` + `TxnStatementScope` begins or refreshes the MVCC snapshot (`read_ts`).
3. **Plan Cache, Binding & Optimization**: `ExtendedQueryRegistry` probes `PlanCacheManager` (bounded per-session LRU, invalidated per table via `schema_epoch` and sidecar state). On cache miss: `Parser` -> `Binder` -> `LogicalPlanner` -> `Optimizer` (RBO + DPhyp CBO + cost-based selection across `ROW_ROCKSDB`, `COLUMNAR_PAX`, `B-Tree`, `HNSW`, `BM25`, and `Trigram` + `PhysicalPlanner` + `PointPlanner`).
4. **Execution & Streaming**:
   - **OLTP Fast Path**: Single-key PK `SELECT`/`INSERT`/`UPDATE`/`DELETE` bypasses pipeline construction via `PointExecutor`.
   - **Vectorized Pipeline DAG**: General queries lower via `PipelineBuilder` into `DagScheduler` over `1,024`-row `DataChunk`s, using `TableScanSession` (RowStore vs. PAX), `SidecarScanHelper` (HNSW/BM25/Trigram), Runtime Filters, and `SpillEngine`, streamed back through `QueryStreamRunner` / `SessionCopyCoordinator`.

### 4.2 Write, Pipelined Group Commit & Sidecar Sync Lifecycle

1. **Buffered Writes & Row Locks**: DML operators acquire row locks (`LockManager`, escalating non-blockingly at `5,000` held row locks per `(txn, table)`) and stage mutations in `TxnWriteBuffer` (spilling via `SpillEngine` above `txn_buffer_spill_bytes`, default `16 MiB`). Under `SERIALIZABLE`, `SsiManager` tracks `SIRead` locks and rw-antidependencies; `NOTIFY` payloads buffer transactionally inside `Transaction` until commit.
2. **Pipelined Group Commit (`TxnManager`)**: Concurrent writers coalesce into Leader-Follower commit batches (up to `64` txns or `4 MiB`; large txns stream via `cf_sys["pending_large_txn:*"]`):
   - Validates write-write conflicts, stamps `commit_ts`, updates `cf_sys["meta:last_commit_ts"]`, and writes `StorageWriteBatch` to RocksDB.
   - Runs decoupled coalesced `RocksEngine::SyncWAL()` with lock-free `synced_ts_` piggybacking and adaptive coalescing.
   - Publishes `CommitWatermarkTracker::Complete(commit_ts)`, pushes subscribed table deltas into `ChangeStream` (`64 MiB` ring), dispatches committed `NOTIFY` messages to `NotificationBroker`, invokes the unified post-commit `SidecarDdlOp` callback, and calls `SidecarCoordinator::WakeSync()`.
3. **Async Sidecar Ingestion & Compaction**: All three sidecar managers run cooperatively via `SidecarSyncDriver` at `WorkloadTier::L1_INTERACTIVE` (guaranteed lost-wakeup-free via `sync_requested_` + Dekker re-check) and run background compaction at `WorkloadTier::L2_OLAP` during GC and `VACUUM`.

### 4.3 Startup, Crash Recovery & Graceful Shutdown (`src/server/database.cpp`)

`Database::Open` enforces deterministic startup/recovery order and `Database::~Database` reverses teardown strictly:

```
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
   │      `ColumnarManager`, `VectorIndexManager`, `TextIndexManager`, and `SidecarCoordinator`
   │        • Wires unified post-commit mutation/DDL (`SidecarDdlOp`), deferred-drop, & watermark hooks
   ├── 8. SidecarCoordinator::RecoverOnOpen()
   │        • Recovers Columnar PAX, HNSW Vector, and BM25/Trigram Text sidecars in deterministic order
   │        • Sweeps stray staging dirs, validates checksums, performs Zero-WAL tail replay or rebuild
   └── 9. Emit startup log BEFORE launching background GC and AUTO-ANALYZE maintenance threads

  Database::~Database()
   ├── 1. ResourceScheduler::Stop()  (joins background maintenance & cooperative scheduler threads)
   ├── 2. Detach all cross-subsystem callbacks on `TxnManager` and `Catalog`; flush dirty `stats_mut:*`
   ├── 3. SidecarCoordinator::FlushAll() -> SidecarCoordinator::Stop()
   ├── 4. ChangeStream::Close() -> RootMemoryPool::ClearElasticCacheHook()
   └── 5. Reverse member teardown: Sidecars -> Catalog -> TxnManager -> NotificationBroker
          -> SpillEngine -> RootMemoryPool -> RocksEngine
```

---

## 5. Three-Tier Test Pyramid (`CMakeLists.txt`)

| Tier | Target(s) | Linkage Cut | Scope |
|---|---|---|---|
| **Tier 1a (Unit)** | `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_frontend_opt_tests`, `rocksql_server_wire_tests`, `rocksql_engine_unit_tests` | Layer-isolated (`rocksql_storage`, `rocksql_execution`, `rocksql_frontend + rocksql_execution`, `rocksql_server + asio`, `rocksql_server`) | Sandbox-safe C++ GoogleTest subsystem unit tests (`ctest -L <subsystem>`) |
| **Tier 1b (Integration)** | `rocksql_integration_tests` | `rocksql_server` | Sandbox-safe embedded `Database`/`Session` end-to-end tests |
| **Tier 2 (SLT)** | `sqllogictest_suite` | `rocksql_server` | Zero-recompile `.test` SQL logic runner auto-discovering `tests/sqllogictest/suites/*.test` |
| **Tier 3 (E2E)** | `e2e_pytest` | Live `rocksql-server` binary | Live TCP/UDS tests via `.venv/bin/pytest`, `psycopg`, and `psql` (`ctest -L e2e`) |

---

## 6. Third-Party Dependency Stack (`vcpkg.json`)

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

---

## 7. Documentation Map

- **Core Architecture**: [architecture.md](architecture.md) (this document)
- **Storage & Columnar Engines**: [storage-engine.md](storage-engine.md) | [columnar-engine.md](columnar-engine.md)
- **Transactions, MVCC & Catalog**: [transactions-and-concurrency.md](transactions-and-concurrency.md) | [catalog-and-ddl.md](catalog-and-ddl.md)
- **Query Processing**: [query-optimizer.md](query-optimizer.md) | [execution-engine.md](execution-engine.md)
- **HTAP Governance & Server**: [htap-governance-and-scheduling.md](htap-governance-and-scheduling.md) | [server-and-wire-protocol.md](server-and-wire-protocol.md)
- **Reference, Operations, Development & Benchmarking**: [sql-reference.md](sql-reference.md) | [operations-and-observability.md](operations-and-observability.md) | [development-and-conventions.md](development-and-conventions.md) | [benchmarking-and-profiling.md](benchmarking-and-profiling.md)
