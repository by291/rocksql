# RockSQL Architecture Clean-Slate & HTAP Foundation Roadmap (Phase 7 Ledger)

- **Date**: 2026-12-06
- **Status**: Living Roadmap (Phase 7 Master Ledger — broken down per wave/sub-wave into dedicated English Specs & Plans and checked off incrementally)
- **Baseline**: Phases 1–5 and Phase 6.1–6.4a complete (`271` source files / `235,418` LOC in `src/`, `127,612` LOC in `tests/`). Supersedes and absorbs **Phase 6.4b** (`cf_index` + native RocksDB `DB::MultiGet`).
- **Origin & Purpose**: Whole-repository architectural rot audit (`2026-12-06`) across all 11 subsystems (`storage`, `txn`, `catalog`, `common`, `parser`, `binder`, `function`, `planner`, `optimizer`, `execution`, `server`) plus `CMakeLists.txt` and `tests/`. Identified **19 structural rot items (R1–R19)** — including 9/11 modules collapsed into 2 circular dependency SCCs, 74.3% transitive header fan-in from misplaced enums, 14.4k-LOC `Session` and 18.0k-LOC `Catalog` God classes, 6x duplicated pipeline loops, 3x fragmented optimizer physical search engines, runtime `Parser::ParseExpr` inside `FkEnforcer`, and unbounded OOM blind spots.
- **Core Architectural Choice**: **Authorized Breaking-Change Clean-Slate Reset for HTAP** — instead of layering compatibility shims onto legacy Phase 1–6 debt, explicitly authorize **on-disk format, wire-internal, and IR breaking changes** to retire dead/dual paths outright and rebuild on clean HTAP-ready foundations:
  1. **Scheme B Storage Engine**: Dedicated `cf_data` + `cf_index` + MVCC-native `cf_meta` on **RocksDB User-Defined Timestamps (`BytewiseComparatorWithU64Ts`)**, plus non-UDT `cf_sys` for non-transactional runtime state (`nextval`, `_rowid`, `TableStats`, `gc_drop`), unlocking native batched `DB::MultiGet`, Whole-Key Full Bloom Filters, `max_subcompactions > 1`, and `IncreaseFullHistoryTsLow` native GC.
  2. **Option B MVCC-Native Catalog**: Store transactional schema definitions as versioned binary records in UDT-backed `cf_meta` committed through the transaction's own `TxnWriteBuffer` — **deleting** the 3,000-line `TxnCatalogOverlay`, 28-map deep-copy savepoints, 7 legacy non-transactional DDL paths, and `cache_mu_ -> Active Leader` lock-inversion pretzel.
  3. **RowCodec v2**: Activate per-row `schema_version` for O(1) metadata-only `ALTER TABLE ADD/DROP COLUMN`, drop the application-level `0x00/0x01` live/tombstone byte (superseded by UDT native tombstones), and adopt binary `JSONB` storage.
  4. **Compiler-Enforced Layering & Dual-Format HTAP Extensibility**: Split monolithic `rocksql_core` into acyclic CMake libraries, separate `function/` metadata from execution kernels, cut `BoundExpr` at physical lowering (`LogicalExpr` vs `PhysicalExpr`), unify `TempBlockManager` spilling, and introduce `StorageAccess` / `StorageAccessPath` abstractions ready for future columnar/PAX storage formats.

---

## 0. Clean-Slate Architectural Guardrails (Hard Constraints)

Every Wave 0–5 Spec and PR MUST enforce six non-negotiable architectural invariants:

1. **A-G1 — Strictly Acyclic CMake Layer DAG**: Every subsystem compiles as its own CMake library with explicit `PRIVATE` vs `PUBLIC` dependencies (`common -> runtime -> storage -> txn -> catalog -> parser -> binder -> planner -> optimizer -> execution -> ddl -> server`). Heavy third-party libraries (`RocksDB`, `libpg-query`, `protobuf`, `simdjson`, `zstd`) MUST remain `PRIVATE` to their owning leaf library (`nlohmann_json` is deleted entirely in Wave 1c). Circular includes MUST fail at build time.
2. **A-G2 — Zero Legacy Dual Paths**: No feature may retain an older parallel implementation for backward compatibility (no non-transactional DDL alongside transactional DDL, no sync `int fd` `PgWire` alongside `wire_async`, no `SignatureHasher` + `is_simple_oltp_plan` bypass, no `std::vector<std::vector<Value>>` shadow paths alongside `DataChunk`).
3. **A-G3 — Zero Untracked Unbounded Memory**: Every operator, DDL rewrite, index backfill, FK check, and result buffer that scales with table or query size MUST be governed by `MemoryManager` and either stream in O(1) RAM or spill through the unified `TempBlockManager`, with cooperative `CheckCancelled()` checks inside every loop.
4. **A-G4 — Non-Blocking I/O Reactor & Explicit Context Propagation**: The Asio `io_thread_` MUST NEVER acquire transaction/catalog/lock-manager mutexes, unlink spill files, or call `std::thread::join()`. Cross-thread execution context (`txn_id`, `search_path`, `timezone`, `SessionActivity*`) MUST be passed explicitly via immutable context structs — zero ambient `thread_local` session state.
5. **A-G5 — Storage-Format & Protocol Decoupling**: `Session` MUST be 100% protocol-agnostic (`DataChunk` streaming only; zero PG wire framing). `planner/`, `optimizer/`, `execution/`, and `server/` MUST NEVER touch `RocksEngine*` or raw KV prefix bytes directly — all storage interactions flow through `StorageAccess` / `StorageAccessPath`.
6. **A-G6 — Sanitizer-Verified Zero-Regression Discipline**: Every wave MUST pass full unit/integration/SLT/E2E suites with zero compiler warnings (`-Wall -Wextra -Wpedantic`), plus `ASan+UBSan` and `TSan` verification on concurrency/storage/execution suites.

---

## 1. Comprehensive Architectural Rot Matrix (R1–R19)

| ID | Severity | Rot / Debt Area | Current Code | Concrete Failure / HTAP Friction | Targeted Refactor / Deletion | Target Wave |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| **R1** | **P0** | Monolithic `rocksql_core`, 2 circular SCCs (9/11 modules), 74% header fan-in | `CMakeLists.txt:21-192`<br>`src/parser/ast.hpp:69-74`<br>`src/parser/parse_expr.cpp:897-912`<br>`src/planner/logical_plan.hpp:37`<br>`src/execution/pipeline.hpp:42`<br>`src/function/function_helpers.hpp:26-31` | Misplaced enums (`ScanDirection`, `JoinType`, `RowLockMode`, etc.) drag `txn/spill_store.hpp` into 74.3% of `.cpp` files; `operator.hpp` drags `<rocksdb/...>` into 33.6%; `parser<->function<->binder<->execution` and `storage<->txn<->catalog` are hard cycles | Extract pure enums to `common/`; hide RocksDB perf headers; break both SCCs via interface inversion & `function/` split; enforce strict CMake library DAG with `PRIVATE` 3rd-party links | Wave 0, 1, 4 |
| **R2** | **P0** | `Session` God object (14.4k LOC), 7 duplicated execution entry points & Wire inversion | `src/server/session*.{hpp,cpp}`<br>`src/server/wire/pg_connection.cpp:709-926` | 7 copy-pasted execution loops already drifting (`olap_gate` omitted in `session_alter_table.cpp:2987`); `Session` emits raw PG `PacketBuffer` frames and decodes binary PG wire params; embeds 923L `PlanCache`, 2.9kL MDL closure, 1kL string-if GUC ladder | Make `Session` protocol-agnostic with 1 unified `DataChunk` execution pipeline (`TxnStatementScope` + pluggable sink); move wire framing/binary decode to `server/wire/`; extract `PlanCache`, `MetadataLockPlanner`, and table-driven `GucRegistry` | Wave 2 |
| **R3** | **P0** | 5k-LOC storage-rewriting DDL/`ALTER TABLE` inside `src/server/` | `src/server/session_alter_table.cpp` (3,087L)<br>`src/server/session_ddl.cpp` (1,895L)<br>`src/server/stats_analyzer.cpp` (1,077L) | Directly manipulates `KeyCodec`/`RowCodec`/`epq_helpers.hpp`; `ReadAllLiveRows()` loads 3x full table into untracked RAM (OOM) with zero `CheckCancelled()` checks; half-migrated dual `ExecuteDdl`/`ExecuteDdlInTxn` with unreachable dead `DROP_TABLE`/`DROP_INDEX` branches | Move DDL to `src/ddl/` and stats collection to `src/execution/stats/`; activate `RowCodec v2` `schema_version` for O(1) `ADD/DROP COLUMN`; stream remaining rewrites via `MemoryManager` + `CheckCancelled()`; delete split DDL paths | Wave 1, 2 |
| **R4** | **P0** | `pipeline.cpp` 6x duplicated Push/Pull loops & 2.5k–5.1kL multi-engine operator monoliths | `src/execution/pipeline.cpp` (3,991L)<br>`src/execution/pipeline_builder.cpp` (2,747L)<br>`src/execution/operators/{window,hash_join,hash_agg,index_scan,seq_scan}.cpp` | 6 copy-pasted pipeline loops with silent AQE-4 DOP & mixed-drain drift; `window.cpp` (5,094L) holds 3 independent evaluators; `hash_join`/`hash_agg` hold 3 combine engines; `index_scan`/`seq_scan` duplicate serial vs parallel kernels | Collapse 6 loops into 1 `PipelineDriver` + split `pipeline.cpp`; unify `window.cpp` onto 1 paged evaluator via `TempBlockManager`; unify serial=1-worker scans; split `hash_join`/`hash_agg` & retire `BuildPipelineChain` monolith | Wave 3 |
| **R5** | **P0** | Optimizer v2 3-engine fragmented physical search + 700L `SignatureHasher` / OLTP Bypass | `src/optimizer/{optimizer,join_order,index_selection,inlj_selection,physical_optimizer,cte_cost_optimizer,subquery_decorrelate}.cpp` | `join_order`, `index_selection`, and `physical_optimizer` run 3 disconnected physical searches passing ad-hoc hints (`prefer_pk_order`, `order_hint`, `order_hint_credit`); `AsOf` matcher runs 3x; `cte_cost_optimizer` duplicates Stage 2; 700L `SignatureHasher` forced 180L `is_simple_oltp_plan` bypass | Return `bool changed` from Stage 2 passes (delete `SignatureHasher` + `is_simple_oltp_plan`); fix pass ordering (`RewriteLargeInLists` before join order); unify physical search into single property-enforced physical optimizer; eliminate physical hints from `LogicalPlanNode` | Wave 5 |
| **R6** | **P0** | `Catalog` 18k-LOC God class, 7 legacy non-txn DDL paths & `cache_mu_` lock-ordering pretzel | `src/catalog/catalog*.{hpp,cpp}`<br>`src/txn/txn_manager.cpp:1145-1269` | Legacy `CreateIndex` holds exclusive `cache_mu_` across WAL fsync and buffers full index backfill in untracked RAM; forces 3-phase `PrepareTxnOverlayCommit`/`pending_ddl_barriers` dance; `TxnCatalogOverlay` deep-copies 28 maps per `SAVEPOINT` | **Option B**: Migrate transactional metadata to UDT-backed `cf_meta` committed via `TxnWriteBuffer`, deleting `TxnCatalogOverlay` + 7 legacy DDL paths + `pending_ddl_barriers`; split `Catalog` into `CatalogStore`/`SequenceManager`/`StatsManager`/`DeferredDropQueue`; stream index backfill | Wave 1 |
| **R7** | **P0** | Severe layer inversions (`FkEnforcer` per-row `Parse+Bind`, `BoundExpr` & `KeyCodec` leaks) | `src/execution/fk_enforcer.cpp:184,833`<br>`src/binder/bound_expr.hpp:226-728`<br>`src/storage/{key_codec,row_codec,rocks_engine}.hpp` | `FkEnforcer` calls `Parser::ParseExpr` + `Binder::Bind*` on every cascaded row; `BoundExpr`/`BoundSelect` referenced 287x in `execution/` and walked by 5 optimizer files; `KeyCodec`/`RowCodec`/`RocksEngine` exposed directly across optimizer/execution/server | Pre-bind/cache CHECK & DEFAULT expressions in `Catalog` (zero `parser`/`binder` in `execution/`); lower `BoundSubqueryExpr` in `LogicalPlanner`; split `LogicalExpr` vs `PhysicalExpr`; wrap storage behind `StorageAccess` facade | Wave 1, 3, 4 |
| **R8** | **P0** | Monolithic `cf_data` + manual `[lk][~commit_ts]` MVCC workarounds (**Phase 6.4b**) | `src/storage/{rocks_engine,key_codec,row_codec}.{hpp,cpp}`<br>`src/txn/{txn,txn_iterator,mvcc_gc}.{hpp,cpp}` | Mixes `[0x01]` rows & `[0x02]` index tombstones in 1 CF; forces `max_subcompactions = 1`, 2-pass bottommost consolidation, `MvccCompactionFilter`, `MvccLogicalKeyPrefixTransform`, serial `Seek` pseudo-`MultiGet`, and full-chain `BACKWARD` scans | **Scheme B**: Dedicated `cf_data` + `cf_index` + `cf_meta` on RocksDB UDT (`BytewiseComparatorWithU64Ts`) + `cf_sys` (non-UDT); native batched `DB::MultiGet`, Whole-Key Full Bloom Filter, `max_subcompactions > 1`, `IncreaseFullHistoryTsLow` native GC | Wave 1 |
| **R9** | **P1** | 5 uncoordinated thread pools & blocking ops on single Asio `io_thread_` | `src/server/wire/{pg_connection,pg_server,worker_pool}.cpp`<br>`src/server/database.cpp:267-291` | `io_thread_` synchronously runs `AbortForTermination()`, `~Session()`, and `ReapExitedThreads()` (`std::thread::join()`); `OlapAdmissionGate` copy-pastes `WorkerPool` sizing formulas; unbounded `WorkerPool` queues; `ParallelExecutor` & background threads uncoordinated | Offload session abort/teardown & thread reaping off `io_thread_`; add bounded queue backpressure; unify `WorkerPool`, `ParallelExecutor`, `OlapAdmissionGate`, and maintenance threads under one `ResourceScheduler` / `ConcurrencyPolicy` | Wave 0, 2 |
| **R10** | **P1** | 6 ambient `thread_local` contexts & silent `BlockingWaitHooks` propagation gap | `catalog_txn_overlay.cpp:60`, `catalog_schema_view.cpp:48`, `timezone.cpp:42`, `blocking_wait_scope.cpp:18`, `bind_select.cpp:39`, `parallel_executor.cpp:227-237` | 6 separate TLS globals must be manually snapshotted across worker hops; `ParallelExecutor` already omits `ScopedBlockingWaitHooks`, breaking starvation accounting in parallel workers | Immediate hotfix: propagate `BlockingWaitHooks` in Wave 0; replace all session/catalog/tz/view TLS with explicit immutable context structs in Wave 3 | Wave 0, 3 |
| **R11** | **P1** | Fragmented spill engines (5 implementations) & untracked OOM holes | `src/txn/spill_store.{hpp,cpp}`<br>`src/execution/spill_partition_set.hpp:104`<br>`src/execution/operators/{window,union_table_func,dml_operators}.*`<br>`src/txn/txn.cpp:595-764` | 5 incompatible spill implementations (`SortedSpillStore` lacks LZ4; `SpillPartitionSet` has 0 callers); `UnionState`, `DmlReturningState`, `DependentJoin`, `PhysicalValues`, `ScanPrefixIncludingLatest`, `ALTER TABLE`, and `CreateIndex` bypass `MemoryManager` | Build unified LZ4-compressed, pin/unpin `TempBlockManager` in `common/io/` (or `runtime/spill/`); migrate all spillable operators + `Union`/`DmlReturning`/DDL onto it; convert `ScanPrefixIncludingLatest` to O(1)-RAM streaming iterator | Wave 1, 3 |
| **R12** | **P1** | Duplicated Logical/Physical `CostModel` drift & hardcoded RocksDB row-store assumptions | `src/optimizer/cost_model_{logical,physical}.cpp` (3,620L)<br>`src/optimizer/physical_optimizer.cpp:2208-2238`<br>`src/planner/logical_plan.hpp:97-101` | Parallel mirrored costing APIs drift (requiring 7-operator post-hoc `estimated_rows` patching); scattered uncalibrated magic constants; RocksDB byte boundaries baked into `LogicalPlanNode` with zero dual-format HTAP abstraction | Derive cardinality once via `LogicalProperties`; unify cost formulas + centralize `CostParameters`; introduce `StorageAccessPath` / `TableFormat` cost provider abstraction (RowStore vs future ColumnStore) | Wave 5 |
| **R13** | **P1** | `SsiManager` global exclusive `graph_mu` + O(N) write-set scan & `LockManager::Snapshot()` 64-shard STW | `src/txn/ssi_manager.{hpp,cpp}`<br>`src/txn/lock_manager.cpp:1027-1035` | Under HTAP `SERIALIZABLE` with long OLAP pinning `min_active_read_ts`, `writers_by_table` degrades to O(N) scan per OLTP read and O(N^2) erase under exclusive `graph_mu`; `pg_locks` locks all 64 `LockManager` shards simultaneously | Replace `writers_by_table` vector with `commit_ts`-ordered deque + per-key hash index; scan `LockManager::Snapshot()` one shard at a time | Wave 1 |
| **R14** | **P1** | Dual scalar/vector expression evaluators, 1,568 `TypeId` switches, `KeyCodec` boxing, text `JSONB`, dead `schema_version` | `src/execution/{expression_executor,tuple_data_collection}.cpp`<br>`src/common/{value,jsonb_utils}.cpp`<br>`src/storage/{key_codec,row_codec}.hpp` | 1,100L scalar fallback duplicates 2,095L vector kernels; 1,568 `case TypeId::` switches across 39 files (350 in `tuple_data_collection.cpp`); `KeyCodec` boxes `Value` vectors; `JSONB` stored as text + DOM-parsed per op; 2B `schema_version` unused | Activate `schema_version` + binary `JSONB` in RowCodec v2 (Wave 1); add unboxed `KeyCodec::KeyBuilder`/`ForEachKeyCell`, `VisitType<Fn>(TypeId)` template dispatcher, unified batch expression/function kernels, and split `value.cpp` (Wave 4) | Wave 1, 4 |
| **R15** | **P2** | Dead production code & unretired legacy compatibility paths | `src/common/shared_gate.hpp` (561L)<br>`src/server/wire/pg_wire.hpp:149-169`<br>`src/execution/spill_partition_set.hpp:104`<br>`src/execution/pipeline_builder.cpp:2612`<br>`src/function/array_functions.cpp` | Zero-caller dead code (`SharedGate`, sync `PgWire`, `SpillPartitionSet`, `PipelineBuilder::Build`, old `UnionSink`, unused `sync_wal`/`prefer_chunks` params, legacy `TEXT`-array & M1/M2 JSON shims) inflates build and cognitive load | Delete outright in Wave 0 (general dead code), Wave 1 (legacy JSON/MVCC shims), and Wave 4 (native `pg_catalog` `ARRAY<T>` retiring `TEXT`-array fallbacks) | Wave 0, 1, 4 |
| **R16** | **P2** | Cross-module wheel reinvention & 27 `dynamic_cast` residuals | 10+ binary endian codecs; 4 optimizer interval solvers; 7 `ContainsVolatile/Subquery`; 4 `CopyVector*`; 3 `ScopeExit`; 3 `TransparentStringHash`; 27 `dynamic_cast` in 7 operators | Bug-prone duplicated semantics across modules and RTTI bloat in parallel sink combining | Centralize `common/binary_codec.hpp`, `common/scope_exit.hpp`, `common/sql_ident.hpp`, `common/hash_utils.hpp`, `optimizer/value_domain.{hpp,cpp}`, `ExprProperties`; replace `dynamic_cast` with `SinkKind`/CRTP `ParallelSinkBase` | Wave 0, 3, 4, 5 |
| **R17** | **P2** | `TxnManager` duplicated 3-pass spill commit & 2.8k-LOC hand-rolled JSON Catalog Codec | `src/txn/txn_manager.cpp:695-1323`<br>`src/catalog/catalog_codec.cpp` (2,821L) | DML and DDL commit paths duplicate ~300L (already drifting on error cleanup) and scan spilled `TxnWriteBuffer` 3x per `SERIALIZABLE` commit; hand-rolled JSON codec hex-encodes binary drop ranges and text-encodes TZ-sensitive stats | Unify DML+DDL commit via single-pass `WriteBatch::SetSavePoint()` + MVCC `cf_meta`; replace 2.8kL JSON codec with compact versioned binary catalog & binary stats codec | Wave 1 |
| **R18** | **P2** | 62 `phase*`-numbered test files & missing Sanitizer/Debug CMake presets | `tests/{unit,integration,e2e}/phase*`<br>`CMakePresets.json:1-34` | 42.5% of unit test LOC scattered across historical phase files instead of subsystem suites; `CMakePresets.json` has only `RelWithDebInfo` (no `Debug`, `ASan+UBSan`, `TSan`) | Add `debug`, `asan-ubsan`, and `tsan` presets in Wave 0; consolidate `phase*` tests into domain-named suites + per-subsystem test binaries in Wave 4 | Wave 0, 4 |
| **R19** | **P2** | 27-field `ExecContext` God-struct & fragile `Vector` CoW cross-thread invariants | `src/execution/exec_context.hpp:123-223`<br>`src/execution/pipeline.cpp:2135,2627`<br>`src/execution/olap_admission_gate.hpp:103` | Mixes immutable config, engine services, and mutable per-query flags; requires reverse-order `Reset()` and manual cross-thread deep copies to avoid `shared_ptr::use_count()` races | Split `ExecContext` into `QueryConfig`, `EngineServices`, `QueryState`; add explicit `DataChunk::DetachSharedBuffers()` / owned handoff contract | Wave 3 |

---

## 2. Authorized Breaking Changes & Hard Deletions Ledger

Because on-disk format, internal catalog schema, and internal C++ API breaking changes are explicitly authorized for this reset, the following mechanisms are **deleted or replaced outright** rather than preserved behind compatibility shims:

### A. Hard Deletions (Zero Replacement or Subsumed by New Core)
1. **Manual MVCC Physical Key Encoding & Compaction Hacks**: Delete `KeyCodec::EncodeMvccKey` / `DecodeMvccKey`, `[logical_key][~commit_ts BE]`, `RowCodec::kTombstoneTag (0x00)` / `kLiveTag (0x01)`, non-unique index `[0x01]` dummy values, `MvccCompactionFilter`, `MvccLogicalKeyPrefixTransform`, `max_subcompactions = 1`, and 2-pass bottommost consolidation (`RocksEngine::CompactData`).
2. **Legacy Non-Transactional DDL & `TxnCatalogOverlay` Monolith**: Delete all 7 standalone non-transactional DDL paths (`CreateTable`, `DropTable`, `CreateIndex`, `DropIndex`, `CreateSequence`, `AlterSequence`, `DropSequence`), dead `DROP_TABLE`/`DROP_INDEX` branches in `session_ddl.cpp`, `TxnCatalogOverlay` (28-map deep-copy savepoint overlay), `CatalogCommitPlan`, and `pending_ddl_barriers`/`ddl_cv`.
3. **Optimizer Convergence & Bypass Hacks**: Delete `SignatureHasher` (700L), `is_simple_oltp_plan` (180L), legacy `(Catalog*, snapshot_read_ts)` overloads, and `[min, max]` linear selectivity fallback.
4. **Session / Execution Dual Paths**: Delete duplicated `ExecutePortal` / `FetchPortalWireBatch` / `OpenStreamingQuery` / `ExecuteInIdleState` loops, `QueryResultSink::cached_rows_` lazy shadow path, `UnionState` / `DependentJoin` boxed `std::vector<std::vector<Value>>` buffering, and 5 of 6 `pipeline.cpp` stepping loops.
5. **Dead Code & Historical Shims**: Delete `src/common/shared_gate.hpp` (561L), blocking `int fd` `PgWire` API (~350L), `SpillPartitionSet`, `PipelineBuilder::Build()` + `allow_m3`, unused `UnionSink(state, bool)` ctor, `MvccGc::RunOnce(..., sync_wal)`, `ExecutePlanInTxn(..., prefer_chunks)`, legacy `TEXT`-array fallbacks in `array_functions.cpp`, and all Milestone 1/2 JSON catalog compatibility shims.

### B. Breaking Format & Core Architecture Migrations
1. **4-Column-Family UDT Storage Layout & Tiered Compression (Scheme B + Option B)**:
   - `cf_data` (**UDT `BytewiseComparatorWithU64Ts`**, Whole-Key Full Bloom Filter, 16–32 KiB blocks, **L0/L1 `kLZ4Compression` + L2+/Bottommost `kZSTD`**): Table primary-key rows `[table_id BE][pk_cols...]` -> `RowCodec v2` payload.
   - `cf_index` (**UDT `BytewiseComparatorWithU64Ts`**, Whole-Key Full Bloom Filter, 4 KiB blocks, high Bloom bits-per-key, **`kLZ4Compression`**): Secondary/unique index entries `[table_id BE][index_id BE]...` -> empty (non-unique) or `[pk_cols...]` (unique non-NULL).
   - `cf_meta` (**UDT `BytewiseComparatorWithU64Ts`**): Transactional MVCC catalog definitions (`table:<tid>`, `schema:<sid>`, `view:<vid>`, `type:<typid>`, `seq_def:<seqid>`, `stats_obj:<stxid>`) stored as Protobuf binary payloads (`catalog.proto`), written through `TxnWriteBuffer` and committed atomically with user data at `commit_ts`.
   - `cf_sys` (**Non-UDT `BytewiseComparator`**): Non-transactional / high-water runtime state (`next_*_id`, `seq_val:<seqid>`, `rowid:<tid>`, `stats:<tid>`, `gc_drop:<drop_id>`).
2. **RowCodec v2 + `simdjson`-Powered Binary `JSONB`**:
   - Live row format: `[schema_version: u16 LE][col_count: u16 LE][null_bitmap][col_offsets][payloads]` (no `kLiveTag` byte; native UDT `Delete` replaces `kTombstoneTag`).
   - Every table persists its versioned column schema history (`schema_version -> ColumnVersionMap`), enabling O(1) metadata-only `ALTER TABLE ADD COLUMN` (fill default on read) and `DROP COLUMN` (skip dropped slot on read) without full-table rewrites.
   - Binary `JSONB` encoding (offset-indexed binary objects/arrays/scalars) replacing canonical UTF-8 text storage for fast analytical field extraction (`->`/`->>`) without DOM allocation, ingested via **`simdjson` On-Demand** (`raw_json_token()` preserving PostgreSQL arbitrary-precision `NUMERIC`/`1e500` semantics).
3. **Protobuf Binary Catalog (`catalog.proto`) & Pre-Bound Metadata**:
   - Schema-versioned **Protobuf** catalog codec replacing the 2,821L hand-rolled JSON `catalog_codec.cpp` and **deleting `nlohmann-json`** completely; raw `bytes` fields for `gc_drop` key intervals and binary `TableStats` bounds/histograms (eliminating PG text round-trip & timezone sensitivity); pre-extracted dependency IDs (`default_seq_ids`, `referencing_fks`) and cached pre-bound `CHECK`/`DEFAULT` expressions loaded with table metadata.
4. **Unified `TempBlockManager` (5-in-1 Spill Engine)**:
   - Single `MemoryManager`-governed, pin/unpin block spill engine replacing `SequentialSpillFile`, `WindowPageCache`, `UpdatePlanBuffer`, `DmlTargetPkSet`, and `hash_agg` custom framing — defaulting to **`LZ4`** (lowest CPU contention under HTAP) with optional GUC-selectable **`Zstd level 1`** (higher compression ratio under disk/I/O pressure).
5. **Hard IR & Module Boundary Split**:
   - `src/runtime/` (`Vector`, `DataChunk`, `VisitType`, `PhysicalExpr`, `ExpressionExecutor`), split `function/` (pure metadata in `common/`, bind rules in `binder/`, batch kernels in `execution/functions/`), and `StorageAccess` / `StorageAccessPath` abstractions decoupling RocksDB row storage from future HTAP columnar/PAX storage.

### C. Third-Party Library & Compression Stack Changes (`vcpkg.json` Delta)

| # | Dependency Action | Target Wave | Replaces / Purpose |
| :---: | :--- | :---: | :--- |
| **1** | **Add `zstd` (`rocksdb[zstd]`) + keep `lz4`** | Wave 1a / Wave 3 | Tiered HTAP compression: `cf_data` L0/L1 `LZ4` + L2+/Bottommost `Zstd`; `cf_index` `LZ4`; `TempBlockManager` default `LZ4` + optional `Zstd level 1` (GUC) |
| **2** | **Explicit `protobuf` + Remove `nlohmann-json`** | Wave 1c | Replaces 2,821L hand-rolled JSON `catalog_codec.cpp` with `catalog.proto` (native `bytes` for `gc_drop` & binary `TableStats`); deletes `nlohmann-json` from `vcpkg.json` |
| **3** | **Explicit `xxhash` (`XXH3_64bits`)** | Wave 0 / Wave 3 | Unifies scattered hand-written FNV/SplitMix/Murmur hashes across `tuple_data_collection`, `tuple_utils`, `runtime_filter`, and spill partitioning with SIMD `XXH3_64bits` |
| **4** | **Add `simdjson`** | Wave 1a | Replaces hand-written JSON lexer/parser/DOM in `jsonb_utils.cpp` (1,984L) with On-Demand streaming parse (`raw_json_token()`) into Binary `JSONB` |
| **5** | **Add `unordered-dense` (`ankerl::unordered_dense`)** | Wave 0 / 1b / 1c / 2 / 5 | Replaces control-plane `std::unordered_map`/`unordered_set` (`LockManager` 64-shard buckets, `SsiManager` per-key index, `Catalog` snapshot caches, `PlanCache`, `Optimizer` maps) with cache-friendly flat open-addressing without Abseil compile bloat |

**Explicitly Retained Hand-Written Core (Do NOT Replace with Third-Party Libraries):**
- `src/execution/hash_table.hpp` (custom 16B NEON/SSE2 SwissTable tightly integrated with `MemoryTracker` byte accounting & two-stage prefetching).
- `src/common/timezone.cpp` (zero-dependency RFC 8536 TZif engine avoiding heavy ICU dependency).
- `src/execution/expr/vector_kernels.hpp` (portable auto-vectorized kernels without Highway/xsimd compile overhead).
- C++20 `std::from_chars` already used in `value.cpp`/`jsonb_utils.cpp` (no need for `fast_float`).

---

## 3. Master Capability Checklist

### Wave 0: Compile Firewall, Dead-Code Purge & Immediate Concurrency Bleed-Stop
- [x] Extract lightweight domain enum leaf headers into their owning modules (`storage/scan_options.hpp`, `txn/txn_types.hpp`, `txn/lock_mode.hpp`, `catalog/ddl_types.hpp`, `parser/ast_enums.hpp`), cutting `txn/spill_store.hpp` fan-in from 74.3% -> 34.0% (remaining 52 TUs are spillable operators waiting for Wave 3 `TempBlockManager`), `txn/txn.hpp` 71.7% -> 17.6%, and `txn/lock_manager.hpp` / `txn/ssi_manager.hpp` 73.0% -> 19.0%
- [x] Remove `#include "execution/operator.hpp"` from `pipeline.hpp` and isolate `<rocksdb/perf_context.h>` in `perf_profiler.cpp` (cutting `<rocksdb/...>` fan-in from 33.6% -> 16.3% and eliminating `<rocksdb/...>` from `perf_profiler.hpp` and `parser/ast.hpp`)
- [x] Add `debug`, `asan-ubsan`, and `tsan` presets to `CMakePresets.json` plus `scripts/check_layer_deps.py` compile-firewall verifier
- [x] Delete dead production code: `src/common/shared_gate.hpp` (+ stale refs/tests), blocking `int fd` `PgWire` API (migrated all 4 wire unit test suites to `wire_async`), `SpillPartitionSet`, `PipelineBuilder::Build()` + `allow_m3`, `MvccGc::RunOnce(..., sync_wal)`, `ExecutePlanInTxn(..., prefer_chunks)` (*Note: `UnionSink(state, bool)` is still used by `UnionSink::CreateWorkerSink()` and deferred to Wave 3*)
- [x] Centralize micro-utilities in `common/`: `scope_exit.hpp`, `binary_codec.hpp`, `hash_utils.hpp` (`TransparentStringHash` + explicit `xxhash` / `XXH3_64bits` wrappers), `sql_ident.hpp` (`ParseQualifiedIdentifier`), unified PG epoch clock helpers; declare `xxhash` and `unordered-dense` in `vcpkg.json`
- [x] Offload `Session` teardown / `AbortForTermination` / `OnIdleInTransactionTimeout` and `WorkerPool::ReapExitedThreads()` (`std::thread::join()`) off the Asio `io_thread_`, and add bounded backpressure (`max_queued_tasks`, `53300` response, `Priority::HIGH` bypass) to `WorkerPool` queues
- [x] Document `ParallelExecutor` `BlockingWaitHooks` thread-ownership invariant (`WorkerPool::HandleEnterBlocking` owns `general_running_` exclusively for `WorkerPool` OS threads, so helper threads must not inherit `WorkerPool` hooks; coordinator thread already wraps `RunParallel` wait in `ScopedBlockingWait`)

### Wave 1: Lower-Engine Breaking Reset — Scheme B (`cf_index` + UDT + Native `MultiGet`), RowCodec v2 & MVCC-Native Catalog (Option B)
- [ ] **1a — Storage Engine & RowCodec v2 (`cf_data` + `cf_index` + `cf_meta` UDT + `cf_sys`)**:
  - [ ] Add `zstd` (`rocksdb[zstd]`) and `simdjson` to `vcpkg.json`; refactor `RocksEngine` to 4 CFs (`cf_data` with L0/L1 `kLZ4Compression` + L2+/Bottommost `kZSTD`, `cf_index` with `kLZ4Compression` + 4 KiB blocks + high Bloom bits-per-key, `cf_meta` on `BytewiseComparatorWithU64Ts` + Whole-Key Full Bloom Filters; `cf_sys` non-UDT)
  - [ ] Remove `max_subcompactions = 1` lock, `MvccCompactionFilter`, `MvccLogicalKeyPrefixTransform`, and 2-pass bottommost consolidation; invert `storage -> txn` dependency by moving GC control to `txn/` via `IncreaseFullHistoryTsLow`
  - [ ] Upgrade `RowCodec` to v2 (remove `kLiveTag`/`kTombstoneTag`, activate `schema_version` schema-evolution decoding, replace hand-rolled JSON parser/DOM in `jsonb_utils.cpp` with `simdjson` On-Demand streaming into binary offset-indexed `JSONB`, move `EncodeCompositeCell`/`DecodeCompositeCell` to `common/composite_codec.hpp`)
  - [ ] Define `StorageAccess` / `TableStorage` / `IndexStorage` facade hiding `RocksEngine*` and raw KV prefix bytes from upper layers (unifying `CollectTableSplitKeys`/`CollectRangeSplitKeys`)
- [ ] **1b — Native UDT Transactions, Native `DB::MultiGet` & Concurrency Hardening**:
  - [ ] Migrate `Transaction::Get`, `GetLatestCommittedRow`, `Transaction::MultiGet`, and `TxnManager::ValidateTxnMvccWrites` to native RocksDB UDT `DB::Get` / batched `DB::MultiGet` (`sorted_input = true`, `PinnableSlice`, `timestamps` out-param, optional `async_io`)
  - [ ] Simplify `TxnIterator` to UDT snapshot iterator (`ReadOptions::timestamp = read_ts`) merged with `TxnWriteBuffer` (eliminating manual `~commit_ts` forward/backward chain traversal), and convert `ScanPrefixIncludingLatest` to O(1)-RAM streaming iterator
  - [ ] Unify `TxnManager` DML + DDL commit into a single-pass `WriteBatch::SetSavePoint()` pipeline (eliminating 3-pass spilled commit scans and `txn -> catalog` includes via a narrow `TxnCommitParticipant` interface)
  - [ ] Upgrade `SsiManager` (`writers_by_table` `commit_ts`-ordered deque + `ankerl::unordered_dense` per-key hash index eliminating O(N)/O(N^2) OLAP-pinned contention), switch `LockManager` 64-shard buckets to `ankerl::unordered_dense`, and make `LockManager::Snapshot()` lock one shard at a time
- [ ] **1c — Option B MVCC-Native Protobuf Catalog & Lower-Layer CMake Split**:
  - [ ] Explicitly declare `protobuf` in `vcpkg.json` and replace 2,821L hand-rolled JSON `catalog_codec.cpp` with `catalog.proto` + binary `TableStats` (deleting `nlohmann-json` from `vcpkg.json`/`CMakeLists.txt` and all M1/M2 compatibility shims; storing `gc_drop` intervals as raw `bytes`; persisting pre-extracted sequence/FK dependency IDs and caching pre-bound CHECK/DEFAULT expressions)
  - [ ] Migrate transactional catalog objects (`table`, `schema`, `view`, `type`, `seq_def`, `stats_obj`) into UDT-backed `cf_meta` committed through `TxnWriteBuffer` with an `ankerl::unordered_dense`-backed epoch/versioned in-memory snapshot cache
  - [ ] Delete all 7 legacy non-transactional DDL paths, `TxnCatalogOverlay` (28-map deep-copy savepoints), `CatalogCommitPlan`, and `pending_ddl_barriers`
  - [ ] Decompose `Catalog` into `CatalogStore`, `SequenceManager` (`cf_sys`), `StatsManager` (`cf_sys`), and `DeferredDropQueue` (`cf_sys`); stream `CreateIndex` backfill under `MemoryManager`
  - [ ] Split lower CMake libraries (`rocksql_common -> rocksql_storage -> rocksql_txn -> rocksql_catalog`) with `RocksDB`, `zstd`, `simdjson`, and `protobuf` kept `PRIVATE` to their owning libraries

### Wave 2: `Session` Slimdown, Protocol Decoupling, Out-of-Server DDL & Unified HTAP Scheduling
- [ ] Decouple `Session` from PG Wire protocol completely (`PacketBuffer` framing & binary parameter decoding moved exclusively to `src/server/wire/`; collapse `PgConnection::Handle(SimpleQueryMsg)` duplicate loop)
- [ ] Unify all 7 query execution entry points (`Execute`, `BeginSimpleQueryStream`, `ExecutePortal`, `FetchPortalWireBatch`, `ExecuteExplain`, etc.) onto a single `TxnStatementScope` + `DataChunk` streaming `StatementExecutor` with pluggable sinks
- [ ] Extract DDL & `ALTER TABLE` out of `src/server/` into `src/ddl/` (`DdlExecutor`, `AlterTableRewriter`) and stats sampling into `src/execution/stats/` (unifying `Session::ExecuteAnalyze` and `Database::RunAutoAnalyzeInternal`)
- [ ] Leverage RowCodec v2 `schema_version` for O(1) metadata-only `ADD/DROP COLUMN`; convert remaining table-rewriting `ALTER TABLE` and `TRUNCATE` actions to chunked, `MemoryManager`-governed, cancellation-checked streaming
- [ ] Extract `PlanCacheManager` (out of `session_plan_cache.cpp`, backed by `ankerl::unordered_dense`), `MetadataLockPlanner` (out of `session_mdl.cpp`/`mdl_extractor.cpp`, reading pre-extracted sequence IDs instead of re-parsing `default_expr_sql`), and table-driven `GucRegistry` / `SessionConfig`
- [ ] Consolidate `WorkerPool`, `ParallelExecutor`, `OlapAdmissionGate`, `GcLoop`, and `AutoAnalyze` sizing and admission under one unified `ResourceScheduler` owned by `Database`

### Wave 3: Execution Engine Consolidation, Unified `TempBlockManager` Spill & Zero Ambient TLS
- [ ] Unify `pipeline.cpp`'s 6 duplicated Push/Pull loops into one composable `PipelineDriver` state machine and decompose `pipeline.cpp` into `pipeline_driver.cpp`, `parallel_gather.cpp`, `dag_scheduler.cpp`, `telemetry.cpp`; decompose `pipeline_builder.cpp` into per-operator lowerers
- [ ] Build unified `MemoryManager`-tracked, pin/unpin `TempBlockManager` defaulting to `LZ4` with GUC-selectable `Zstd level 1` (moving spill primitives out of `txn/spill_store.*` into `common/io/` or `runtime/spill/`), and unify all execution hashing (`tuple_data_collection`, `tuple_utils`, `runtime_filter`, spill partitioning) onto SIMD `XXH3_64bits` (while preserving custom 16B SwissTable `execution/hash_table.hpp`)
- [ ] Collapse `window.cpp`'s 3 independent evaluators (5,094L) into **1 unified paged evaluator** over `TempBlockManager` (deleting private `WindowPageCache` & duplicate `PageSegmentTree`)
- [ ] Close all remaining HTAP OOM blind spots: migrate `UnionState`, `DmlReturningState`, `DependentJoin`, and `PhysicalValues` onto tracked/spillable `DataChunk`/`TupleDataCollection`
- [ ] Unify `PhysicalSeqScan` and `PhysicalIndexScan` (sequential = 1-worker instance of shared scan kernel) and split `hash_join.cpp` / `hash_agg.cpp` monoliths; eliminate all 27 `dynamic_cast` calls via `SinkKind`/CRTP `ParallelSinkBase`
- [ ] Remove `Parser::ParseExpr` + `Binder::Bind*` from `FkEnforcer` (consuming pre-bound CHECK/DEFAULT expressions from `Catalog`)
- [ ] Eliminate all 6 session/execution `thread_local` globals (`ScopedCatalogTxnView`, `ScopedSearchPath`, `ScopedTimeZone`, `tls_view_expand_state`, etc.) in favor of explicit immutable context passing; split `ExecContext` into `QueryConfig`, `EngineServices`, `QueryState` and add `DataChunk::DetachSharedBuffers()`

### Wave 4: Runtime / Function / IR Hard Split, Full-Stack CMake DAG & Test Suite Consolidation
- [ ] Extract `src/runtime/` (`Vector`, `DataChunk`, `SelectionVector`, `TupleDataCollection`, `TypeTraits`/`VisitType`, `PhysicalExpr`, `ExpressionExecutor`)
- [ ] Split `src/function/` into pure metadata/signatures (`common/function_catalog`), bind rules (`binder/`), and vectorized batch kernels (`execution/functions/`); migrate `pg_catalog` virtual arrays to native `ARRAY<T>` and delete legacy `TEXT`-array branches
- [ ] Remove `FunctionRegistry::Instance()` lookup from `parser/parse_expr.cpp` (deferring function validation strictly to `Binder`) and introduce shared `ast::ExprVisitor` / `ast::ExprRewriter`
- [ ] Cut `BoundExpr` / `BoundSelect` at the Planner/Physical boundary: lower `BoundSubqueryExpr` to `LogicalPlanNode` in `LogicalPlanner`; emit flat slot-indexed `PhysicalExpr` at physical lowering (zero `binder/` includes in `src/execution/`)
- [ ] Collapse the 1,568 `case TypeId::` switches (starting with 350 in `tuple_data_collection.cpp`) via C++20 `VisitType<Fn>(TypeId)` templates; delete 4 duplicate `CopyVector*` helpers and unify scalar constant-fold evaluation through batch kernels + injected `ConstEvalFn`; split `common/value.cpp` (3,002L); add unboxed `KeyCodec::KeyBuilder`/`ForEachKeyCell`
- [ ] Enforce the full-stack acyclic CMake library DAG (`rocksql_common -> rocksql_runtime -> rocksql_storage -> rocksql_txn -> rocksql_catalog -> rocksql_parser -> rocksql_binder -> rocksql_planner -> rocksql_optimizer -> rocksql_execution -> rocksql_ddl -> rocksql_server`) with `libpg-query` `PRIVATE` to `rocksql_parser`
- [ ] Consolidate all 62 `phase*`-numbered test files into domain-named test suites (`hash_join_test.cpp`, `window_test.cpp`, `mvcc_udt_test.cpp`, `htap_isolation_test.cpp`, etc.) and split unit test binaries per subsystem

### Wave 5: Unified Optimizer & Dual-Format HTAP Readiness
- [ ] Return `bool changed` from all Stage 2 rewrite passes; delete `SignatureHasher` (700L) and `is_simple_oltp_plan` (180L); reorder `RewriteLargeInListsInPlan` before join ordering
- [ ] Consolidate 4 duplicated range/interval/contradiction solvers into one `optimizer/value_domain.{hpp,cpp}` and 7 redundant `ContainsVolatile/Subquery` walkers into one `ExprProperties` bitmask; switch hot optimizer lookup maps to `ankerl::unordered_dense`; decompose 1,000–1,722L mega-functions behind `LogicalPlanVisitor` / handler tables
- [ ] Unify `cost_model_logical.cpp` and `cost_model_physical.cpp` behind shared `LogicalProperties` cardinality estimation + centralized `CostParameters` (zero post-hoc `estimated_rows` patching)
- [ ] Introduce `StorageAccessPath` / `TableFormat` abstraction in Planner & CostModel (decoupling RocksDB clustered PK / index assumptions from logical IR, ready to plug in future columnar/PAX/zone-map replicas)
- [ ] Consolidate the 3 fragmented physical search engines (`join_order.cpp`, `index_selection.cpp`, `physical_optimizer.cpp`, plus `cte_cost_optimizer.cpp` duplicate Stage 2 preview) into a single property-enforced Memo/Cascades-style physical optimizer (removing `prefer_pk_order`, `order_hint`, `order_hint_credit`, and physical scan kinds from `LogicalPlanNode`)

---

## 4. Phased Delivery Roadmap (Wave 0 – Wave 5)

Each wave (and sub-wave `1a`/`1b`/`1c`) is scoped for dedicated English Design Specs in `docs/superpowers/specs/` and TDD Implementation Plans in `docs/superpowers/plans/`, followed by whole-branch review and the full test + sanitizer + HTAP benchmark gate.

### Wave 0: Compile Firewall, Dead-Code Purge & Immediate Bleed-Stop *(Resolves R1-part, R9-io, R10-hotfix, R15-part, R16-utils, R18-presets)*
- **Modules**: `CMakeLists.txt`, `CMakePresets.json`, `src/common/`, `src/parser/ast.hpp`, `src/planner/logical_plan.hpp`, `src/execution/{pipeline,perf_profiler,parallel_executor}.{hpp,cpp}`, `src/server/wire/{pg_connection,pg_wire,worker_pool}.{hpp,cpp}`
- **Why First**: Mechanical, ultra-low-risk changes that slash rebuild blast radius (74% -> <15% header fan-in), establish `ASan+UBSan` / `TSan` safety nets before major concurrency/storage rewrites, stop `io_thread_` stalls, and remove dead code noise.

### Wave 1: Lower-Engine Breaking Reset — Scheme B + RowCodec v2 + MVCC-Native Catalog *(Resolves R1-lower, R6, R8, R11-fk, R13, R14-row/jsonb, R15-catalog, R17; supersedes Phase 6.4b)*
- **Sub-Waves**:
  - **1a (`RocksEngine` 4-CF UDT + Tiered `LZ4`/`Zstd` + `RowCodec v2` + `simdjson` Binary `JSONB` + `StorageAccess`)**: On-disk format reset (`cf_data` L0/L1 `LZ4` + L2+ `Zstd`, `cf_index` `LZ4`, `cf_meta` on `BytewiseComparatorWithU64Ts` + `cf_sys` non-UDT), `schema_version` decoding, `simdjson` On-Demand -> binary `JSONB`, remove `max_subcompactions = 1` & `MvccCompactionFilter`.
  - **1b (UDT `Txn`/`TxnIterator` + Native `DB::MultiGet` + Single-Pass Commit + `SsiManager`/`LockManager` Scaling)**: Native batched `DB::MultiGet` & `DB::Get`, simplified UDT `TxnIterator`, streaming `ScanPrefixIncludingLatest`, `TxnCommitParticipant` inversion breaking `txn -> catalog`, `ankerl::unordered_dense` in `LockManager`/`SsiManager` + O(1) write-set lookup, per-shard `LockManager::Snapshot()`.
  - **1c (Option B MVCC-Native Protobuf Catalog + Lower CMake Split)**: Protobuf `catalog.proto` in UDT `cf_meta` via `TxnWriteBuffer` + `unordered-dense` versioned snapshot cache (deleting `nlohmann-json`, `TxnCatalogOverlay`, and 7 legacy non-transactional DDL paths), split `CatalogStore`/`SequenceManager`/`StatsManager`/`DeferredDropQueue`, stream `CreateIndex` backfill, enforce `common -> storage -> txn -> catalog` CMake libraries.
- **Breaking Change Scope**: Full on-disk directory format reset (existing `rocksql_data` directories are recreated cleanly).

### Wave 2: `Session` Slimdown, Protocol Decoupling, Out-of-Server DDL & Unified HTAP Scheduling *(Resolves R2, R3, R9-sched)*
- **Modules**: `src/server/`, new `src/ddl/`, `src/execution/stats/`
- **Deliverables**: Protocol-agnostic `Session` + single `DataChunk` execution pipeline (`TxnStatementScope`), PG wire framing/binary decode isolated in `src/server/wire/`, `src/ddl/` with O(1) metadata-only `ADD/DROP COLUMN` (powered by Wave 1's `schema_version`) and streaming cancellable table rewrites, extracted `PlanCacheManager`, `MetadataLockPlanner`, table-driven `GucRegistry`, and unified `ResourceScheduler`.

### Wave 3: Execution Engine Consolidation, Unified `TempBlockManager` Spill & Zero Ambient TLS *(Resolves R4, R7-fk, R10, R11, R16-rtti, R19)*
- **Modules**: `src/execution/`, `src/common/io/` (or `src/runtime/spill/`), `src/catalog/` & `src/binder/` (removing TLS globals)
- **Deliverables**: Single `PipelineDriver` replacing 6 loops in `pipeline.cpp`, unified pin/unpin `TempBlockManager` (`LZ4` default + optional `Zstd level 1`), SIMD `XXH3_64bits` unified execution hashing, single paged `Window` evaluator replacing 5k-LOC 3-engine `window.cpp`, OOM-safe `UnionState`/`DmlReturningState`/`DependentJoin`, unified serial/parallel scans, zero `Parser`/`Binder` in `FkEnforcer`, zero `dynamic_cast`, zero session `thread_local` globals, and split `ExecContext` + explicit `DataChunk::DetachSharedBuffers()`.

### Wave 4: Runtime / Function / IR Hard Split, Full-Stack CMake DAG & Test Consolidation *(Resolves R1-upper, R7-ir, R14-expr/types, R15-array, R16-codecs, R18-tests)*
- **Modules**: new `src/runtime/`, `src/function/`, `src/parser/`, `src/binder/`, `src/planner/`, `src/storage/key_codec.*`, `src/common/value.*`, `CMakeLists.txt`, `tests/`
- **Deliverables**: `src/runtime/` extracted, `src/function/` split into metadata/bind/execution kernels, `FunctionRegistry` removed from `Parser`, `BoundExpr`/`BoundSelect` terminated at `LogicalPlanner`/`PhysicalOptimizer` (`PhysicalExpr` introduced), `VisitType<Fn>(TypeId)` collapsing 1,568 switches, unboxed `KeyCodec`, full-stack acyclic CMake library targets enforced, and 62 `phase*` test files consolidated into module-oriented test suites.

### Wave 5: Unified Optimizer & Dual-Format HTAP Readiness *(Resolves R5, R12, R16-intervals)*
- **Modules**: `src/optimizer/`, `src/planner/`
- **Deliverables**: Pass-level `bool changed` deleting `SignatureHasher` & `is_simple_oltp_plan`, unified `ValueDomain` interval solver + `ExprProperties`, unified `CostModel` over `LogicalProperties` + `StorageAccessPath` abstraction, and single property-enforced Memo/Cascades physical optimizer replacing the 3 fragmented search engines & ad-hoc logical hint flags.

---

## 5. Dependency Graph

```mermaid
flowchart TD
    W0["Wave 0: Compile Firewall, Dead-Code Purge, I/O Reactor Fix & Sanitizers"]
    W1a["Wave 1a: 4-CF UDT RocksEngine + RowCodec v2 + Binary JSONB + StorageAccess"]
    W1b["Wave 1b: Native DB::MultiGet, UDT TxnIterator, Single-Pass Commit, SSI/Lock Fixes"]
    W1c["Wave 1c: Option B MVCC-Native Binary Catalog + Lower CMake Split"]
    W2["Wave 2: Session Slimdown, Wire Decoupling, src/ddl/ O(1) ALTER, ResourceScheduler"]
    W3["Wave 3: Single PipelineDriver, Unified TempBlockManager, Window/Scan/Join Unification, Zero TLS"]
    W4["Wave 4: src/runtime/, Function Split, PhysicalExpr Cut, Full CMake DAG & Test Consolidation"]
    W5["Wave 5: Unified CostModel, StorageAccessPath & Property-Enforced Physical Optimizer"]

    W0 --> W1a
    W1a --> W1b
    W1b --> W1c
    W1c --> W2
    W1c --> W3
    W2 --> W4
    W3 --> W4
    W4 --> W5
```

---

## 6. Verification & Regression Gates

Every wave and sub-wave MUST clear all four gates before merge:

1. **Build & Layer-DAG Gate**:
   - `0` compiler warnings under `-Wall -Wextra -Wpedantic`.
   - CMake dependency graph strictly acyclic (verified via CMake target link structure and automated `#include` SCC check script confirming `0` cross-module cycles in completed layers).
2. **Sanitizer Gate (New from Wave 0)**:
   - `asan-ubsan` preset clean on unit + integration suites for touched subsystems.
   - `tsan` preset clean on concurrency/storage/parallel-execution/HTAP stress tests (`lock_manager`, `ssi`, `txn_manager`, `parallel_exec`, `htap_isolation`).
3. **Zero-Regression Functional Gate**:
   - `100%` non-E2E unit, integration, and SLT suites passing.
   - `100%` live PostgreSQL wire protocol E2E suite passing.
4. **HTAP Performance & Memory Gate**:
   - Wave 1 benchmark: verify `cf_index` + UDT native `DB::MultiGet` throughput/latency improvement over serial-`Seek` baseline on non-covering `IndexScan`, `IN (...)`, and `BKA-INLJ`; verify `max_subcompactions > 1` and `IncreaseFullHistoryTsLow` reclaim versions/tombstones without exclusive full-DB stalls.
   - Wave 2–3 benchmark: verify O(1) `ALTER TABLE ADD/DROP COLUMN` time & RAM on large tables; verify `MemoryManager::CurrentBytes() == 0`, zero orphaned spill files, and zero OLTP P99 regression under concurrent OLAP storm.

---

## 7. Progress Ledger

| Wave | Milestone | Targets | Status | Spec / Plan | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Wave 0** | Compile Firewall, Dead-Code Purge, `io_thread_` Fix & Sanitizers | R1-part, R9-io, R10-hotfix, R15-part, R16-utils, R18-presets | `[x]` Complete | [Spec](2026-12-06-p7-w0-compile-firewall-dead-code-io-fix-design.md) / [Plan](../plans/2026-12-06-p7-w0-compile-firewall-dead-code-io-fix.md) | 5 domain-owned enum leaf headers, `RocksDB` perf isolation (`<rocksdb/...>` 33.6%->16.3%, `txn.hpp` 71.7%->17.6%), `common/` micro-utils + `xxhash`/`unordered-dense`, -1.8k LOC dead-code purge, non-blocking `io_thread_` + bounded `WorkerPool` (`53300`), `debug`/`asan-ubsan`/`tsan` presets + `check_layer_deps.py` (856/856 default + 83/83 ASan/UBSan + 59/59 TSan PASS) |
| **Wave 1a** | 4-CF UDT `RocksEngine`, `RowCodec v2`, Binary `JSONB` & `StorageAccess` | R8, R14-row/jsonb, R7-storage | `[ ]` Pending | — | Breaking on-disk reset: `cf_data` (L0/L1 `LZ4`, L2+ `Zstd`), `cf_index` (`LZ4`), `cf_meta` (`BytewiseComparatorWithU64Ts`) + `cf_sys`; active `schema_version`; `simdjson` -> binary `JSONB`; unlocks `max_subcompactions > 1` |
| **Wave 1b** | Native UDT `DB::MultiGet`, Simplified `TxnIterator`, Single-Pass Commit & SSI/Lock Scaling | R8, R11-fk, R13, R17-txn | `[ ]` Pending | — | Absorbs Phase 6.4b; batched `DB::MultiGet` + `DB::Get`; streaming `ScanPrefixIncludingLatest`; `TxnCommitParticipant` inversion; `unordered-dense` in `LockManager`/`SsiManager` + O(1) write-set index & per-shard `Snapshot()` |
| **Wave 1c** | Option B MVCC-Native Protobuf Catalog & Lower CMake Library Split | R1-lower, R6, R15-catalog, R17-codec | `[ ]` Pending | — | Transactional metadata in UDT `cf_meta` via `TxnWriteBuffer`; `catalog.proto` replacing 2.8kL JSON + removing `nlohmann-json`; deletes `TxnCatalogOverlay` & 7 legacy DDL paths; `unordered-dense` catalog cache; `common->storage->txn->catalog` CMake split |
| **Wave 2** | `Session` Slimdown, Wire Decoupling, `src/ddl/` & Unified `ResourceScheduler` | R2, R3, R9-sched | `[ ]` Pending | — | Protocol-agnostic `Session`; 1 unified `DataChunk` pipeline; `src/ddl/` with O(1) `ADD/DROP COLUMN` & streaming rewrites; extracted `PlanCache` (`unordered-dense`) / `MetadataLockPlanner` / `GucRegistry` |
| **Wave 3** | Single `PipelineDriver`, Unified `TempBlockManager`, Operator Consolidation & Zero TLS | R4, R7-fk, R10, R11, R16-rtti, R19 | `[ ]` Pending | — | 6 loops -> 1 `PipelineDriver`; 5 spill engines -> 1 `TempBlockManager` (`LZ4` default + optional `Zstd level 1`); `XXH3_64bits` unified execution hashing; 3-engine `window.cpp` -> 1; zero OOM holes; zero `Parser`/`Binder` in `FkEnforcer`; zero `dynamic_cast` & ambient TLS |
| **Wave 4** | `src/runtime/`, `function/` Split, `PhysicalExpr` Cut, Full CMake DAG & Test Consolidation | R1-upper, R7-ir, R14-expr/types, R15-array, R16-codecs, R18-tests | `[ ]` Pending | — | Acyclic 12-library CMake DAG; `FunctionRegistry` removed from `Parser`; `VisitType` collapsing 1,568 switches; unboxed `KeyCodec`; 62 `phase*` tests reorganized by module |
| **Wave 5** | Unified Optimizer, Shared `CostModel` & Dual-Format HTAP `StorageAccessPath` | R5, R12, R16-intervals | `[ ]` Pending | — | Deletes `SignatureHasher` & `is_simple_oltp_plan`; unified `ValueDomain` & `CostModel`; `StorageAccessPath` for future columnar/PAX formats; single property-enforced physical optimizer |
