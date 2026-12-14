# RockSQL Architecture Consolidation & De-Rotting Design (Approach C)

**Date:** 2026-12-14
**Status:** Approved
**Scope:** Deep structural refactoring across `src/`, `CMakeLists.txt`, `scripts/check_layer_deps.py`, `scripts/build_jieba_dict.py`, `tests/`, `benchmarks/`, and `docs/`

---

## 1. Intent & Why

Since the previous modularization milestone (`669ad7e8`), RockSQL shipped **six major feature waves** in rapid succession (425 files changed, +130,306 / -12,165 lines; ~52k net C++ LOC plus a 78k-line generated dictionary asset):

1. Native HNSW Vector Search (`src/vector_index/`) + FP16/SQ8/BQ Quantization & On-Demand Reload
2. Native BM25/BM25F Full-Text Search & Hybrid RRF (`src/text_index/`)
3. Transactional `LISTEN / NOTIFY` Pub/Sub & Async PG v3 Wire Delivery (`NotificationBroker`)
4. Extended `COPY` Protocol (`TEXT`, `CSV`, `JSONL`, `XLSX`, sandboxed file & wire streaming)
5. Native Trigram Inverted Index (`LIKE` / `ILIKE` / Regex / Jaccard Similarity)
6. Native C++20 Jieba Chinese Tokenizer (DAG + 4-state HMM + embedded zstd dictionary)

Although the coarse compile-time firewalls in `scripts/check_layer_deps.py` remain green (`0 SCCs`, `0 TODO/FIXME/HACK`, `0 dynamic_cast`), **seven concrete forms of architectural rot** have accumulated:

1. **Copy-Pasted Sidecar Managers with Real Concurrency Bug Drift**: `ColumnarManager` (1,376 LOC), `VectorIndexManager` (1,675 LOC), and `TextIndexManager` (1,703 LOC) duplicate ~4,750 LOC of sync/wakeup/recovery/compaction/drain machinery. Fixes have already diverged:
   - `TextIndexManager` fixed a lost-wakeup race in `WakeSync()` via `sync_requested_` + Dekker double-check (`a91796e2`), whereas `VectorIndexManager` still lacks `sync_requested_`.
   - `TextIndexManager::OnTableCommitted(table, commit_ts)` fixed instant-DDL `visible_ts` query stalls (`7d2ca9cb`), whereas `VectorIndexManager::OnTableCommitted(table)` does not accept `commit_ts`.
2. **Upward Sidecar Penetration into `src/txn/` and `src/catalog/`**:
   - `TxnDdlJournal` defines byte-for-byte identical `VectorIndexDdlOp` and `TextIndexDdlOp` structs alongside `ColumnarReplicaDdlOp`, and hardcodes 3 separate retired artifact vectors on `DeferredDropOp`.
   - `TxnManager` hardcodes 3 separate post-commit DDL callback slots (`SetPostCommit{Columnar,Vector,Text}DdlCallback`); `DeferredDropQueue` hardcodes 3 separate drop callbacks; `Database` duplicates 3x lifecycle loops; `DdlContext` still carries the stale alias `PrebuiltColumnarBackfill` and field `prebuilt_columnar_backfill` alongside 10 manually copied `EngineServices` pointers.
3. **4-Access-Method Index Metadata & DDL Scatter (33 Files)**:
   - `IndexCatalogEntry` carries three parallel `std::optional<*Spec>` fields (`hnsw_spec`, `bm25_spec`, `trigram_spec`), a 12-parameter constructor, and ad-hoc helpers (`IsTextInverted()`, `TextArtifactId()`).
   - `bind_ddl.cpp`, `catalog_ddl_index_seq.cpp`, `ddl_executor.cpp`, `alter_table_*.cpp`, `pg_formatters.cpp`, and `live_tables.cpp` repeat parallel `if (IsHnsw) ... else if (IsBm25) ... else if (IsTrigram)` chains.
4. **Duplicated Sidecar Scan MVCC/RYOW/Fallback Scaffolding (~2,863 LOC)**:
   - `PhysicalVectorIndexScan` (947 LOC), `PhysicalBm25IndexScan` (782 LOC), and `PhysicalTrigramIndexScan` (1,134 LOC) each re-implement `WaitForVisibleTs` catch-up gating, `VerifyCandidateBatch` batched row-store lookup/decode/dedup, RYOW uncommitted write-buffer scanning, and exact full-scan fallback.
5. **Compile-Firewall Watermarks & Leakage**:
   - `txn/lock_manager.hpp` and `txn/ssi_manager.hpp` transitive fan-in has reached **53/274 (19.3%)** — 2 TUs shy of the 20.0% ceiling — solely because `txn/txn.hpp` includes both headers despite only needing `std::shared_ptr<LockManager>`, `std::shared_ptr<SsiManager>`, and small lock enums/outcome types.
   - `common/types/text_tokenizer.hpp` has **196/274 (71.5%)** transitive fan-in because both `catalog/catalog_types.hpp` (for the 1-byte `TextTokenizerKind` enum) and `plan/physical_plan.hpp` (via `trigram_query.hpp` -> `text_query.hpp` -> `text_tokenizer.hpp`, solely for the 18-line `TrigramDnfQuery` POD struct) transitively pull it into nearly the entire codebase.
   - `CMakeLists.txt` still links `spdlog::spdlog` as `PUBLIC` on `rocksql_common` because `logging.hpp` includes `<spdlog/common.h>` for `ParseLogLevel`/`ToSpdlogLevel` (only 2 call sites: `guc_registry.cpp` and `logging_cli_test.cpp`), even though Rule 2aa bans `<spdlog/spdlog.h>` outside `logging.cpp`.
   - `common/types/vector_quant.{hpp,cpp}` (832 LOC) is consumed exclusively by `src/vector_index/`.
   - `common/types/jieba_dict_data.cpp` (77,978 LOC) sits in `src/common/types/`, triggers `check_layer_deps.py` warnings on every run, and lacks `SKIP_LINTING ON` (causing `clang-tidy` to analyze a 1.56 MB hex literal array).
6. **`src/common/` Dumping Ground & `Session` 6,642-LOC Monolith**:
   - `src/common/` has grown from 46 files / 26.9k LOC to **89 files / 119.9k LOC**, mixing pure SQL primitives/types with runtime governance (`memory_pool`, `spill_engine`, `cooperative_scheduler`), NLP/text query compilers (`jieba`, `text_query`, `trigram_query`), HNSW quantization, and SQL `LISTEN/NOTIFY` pub/sub (`notification_broker`).
   - `Session` spans `session.hpp` (806 LOC) and 5 `.cpp` files totaling **6,642 LOC**, conflating transaction/MDL/timeout state, prepared statements/plan cache LRU/portals, simple-query streaming, and active COPY session state in one class.
7. **God-File Regression, Monolithic Guardrail Script & Stale Documentation**:
   - 4 files exceed the 2,500-LOC guideline (`jieba_dict_data.cpp`, `live_tables.cpp` 2,631, `parse_stmt.cpp` 2,587, `bind_ddl.cpp` 2,515) and 4 more sit at the threshold (`constraint_rewrites.cpp` 2,475, `physical_scan_candidates.cpp` 2,438, `session.cpp` 2,398, `pg_connection.cpp` 2,125), while `text_index/bm25_segment.cpp` (1,946 LOC) packs ~600 lines of Trigram cursors into a BM25-named file.
   - `scripts/check_layer_deps.py` has grown to 2,293 LOC inside one 2,000-line `main()` function, and `docs/architecture.md` + core subsystem docs omit all 6 recent features.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Eliminate active bug drift & structural duplication across Sidecar engines**: Fix `VectorIndexManager`'s missing `sync_requested_` Dekker wakeup and `OnTableCommitted(commit_ts)`, then extract a shared `SidecarSyncDriver` + `SidecarEngine` + `SidecarCoordinator` + `SidecarDdlOp` + `SidecarScanHelper` so future fixes apply once.
- **Unify 4-AM Index Metadata & Lifecycle**: Replace 3 parallel `std::optional<*Spec>` fields on `IndexCatalogEntry` with `std::variant` (`IndexSpec`) and introduce a static `IndexAmDescriptor` table (`src/catalog/index_am.{hpp,cpp}`) governing AM properties, formatting, artifact extraction, and DDL/catalog dispatch.
- **Re-establish clean `src/common/` boundaries**: Split `src/common/` into 4 cohesive, strictly acyclic top-level modules — `src/common/` (pure foundation: `base/`, `types/`, `obs/`, `vector/`, zero loose root files), `src/runtime/` (memory/spill/scheduler/budget/tuple-store/sidecar base), `src/text/` (tokenizers, Jieba + generated dict asset, BM25/Trigram query compilers), and `src/notify/` (`NotificationBroker`) — and relocate `vector_quant` into `src/vector_index/`.
- **Decompose `Session` into a thin facade + 4 cohesive layers**: Shrink `session.hpp` to a ~250–350 LOC facade while preserving 100% of its public API for `PgConnection` and tests, delegating internals to `SessionTxnController`, `ExtendedQueryRegistry`, `QueryStreamRunner`, and `SessionCopyCoordinator`.
- **Tighten compile-time firewalls**: Drop `txn/lock_manager.hpp` & `txn/ssi_manager.hpp` fan-in from 19.3% to ≤ 5% (ratchet ceiling to `8.0%`), drop `text_tokenizer.hpp` fan-in from 71.5% to ≤ 8.0% (decoupling both `catalog_types.hpp` and `plan/physical_plan.hpp`), remove `<spdlog/common.h>` from `logging.hpp` to make `spdlog::spdlog` truly `PRIVATE` on `rocksql_common`, and isolate `jieba_dict_data.cpp` from `clang-tidy` and TU-size noise.
- **Zero 2,500-LOC warnings & clean naming**: Split all oversized and threshold god files (`live_tables`, `parse_stmt`, `bind_ddl`, `constraint_rewrites`, `physical_scan_candidates`, `bm25_segment`, `pg_connection`).
- **Maintainable guardrails & truthful docs**: Refactor `scripts/check_layer_deps.py` out of its monolithic `main()` and sync `docs/architecture.md` + subsystem guides with the true 18-module / 6-library architecture.

### Non-Goals
- **Zero SQL, PG wire protocol, GUC, or on-disk format changes**: RocksDB CF schemas, `.pax`/`.hnsw`/`.bm25` binary formats, `catalog.proto` on-disk compatibility (including reading existing `gc_drop:*` protobuf fields), SQL behavior, and error SQLSTATEs remain 100% compatible.
- **No explosion of micro CMake static libraries**: Retain the **6 coarse acyclic CMake static libraries** (`rocksql_common`, `rocksql_storage`, `rocksql_core`, `rocksql_execution`, `rocksql_frontend`, `rocksql_server`) to preserve fast link times and clean test-binary link cuts; fine-grained 18-module acyclicity is enforced by `scripts/check_layer_deps.py`.
- **No dynamic virtual query-algebra abstraction over Optimizer/Scan execution**: Optimizer candidate matchers (`physical_vector_candidates`, `physical_bm25_candidates`, `physical_trigram_candidates`) and index-specific cursor algorithms remain strongly typed and zero-overhead.
- **No blind replacement of `std::unordered_{map,set}` in `txn/` or `catalog/`** where node/pointer stability is relied upon.

### Anti-Goals
- **No OLTP/OLAP hot-path regressions**: `SidecarScanHelper`, `Session` delegation, and `IndexAmDescriptor` must introduce zero per-row virtual calls or extra heap allocations on hot paths.
- **No lingering forwarding/shim headers**: Every moved header updates all includes directly across `src/`, `tests/`, and `benchmarks/` and deletes the old file in the same phase.
- **No weakening or temporarily disabling `check_layer_deps.py`**: Guardrail updates land atomically in the same phase as the code moves.

---

## 3. Hard Constraints

1. **Toolchain & Language**: C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`), `-Wall -Wextra -Wpedantic`, zero `dynamic_cast`, zero session/query `thread_local`.
2. **Third-Party Isolation**:
   - `RocksDB` `PRIVATE` to `rocksql_storage` (`storage/{rocks_engine*,storage_perf}.cpp`).
   - `Protobuf` `PRIVATE` to `rocksql_storage` (`catalog/catalog_codec.cpp`) and `rocksql_execution` (`columnar/{pax_encoder,columnar_manifest}.cpp`), retaining `PROTOBUF_MESSAGE_GLOBALS_TEMPORARY_OPTOUT` for ASan compatibility.
   - `spdlog` upgraded to `PRIVATE` on `rocksql_common` (`common/obs/logging.cpp` only).
   - `simdjson` confined to `common/types/jsonb_codec.cpp`; `re2` confined to `common/base/text_utils.cpp`; `lz4` confined to `runtime/spill_*` and `columnar/pax_*`; `zstd` confined to `runtime/spill_*`, `text/jieba_tokenizer.cpp`, and `columnar/pax_*`; `libpg-query` confined to `src/parser/`; `asio` confined to `src/server/wire/` async files; `libzip`/`expat`/`zlib` confined to `src/server/copy/copy_xlsx.cpp`.
3. **Backward-Compatible Persistent Metadata**: Existing `catalog.proto` field numbers (`columnar_replica_ids`, `vector_artifact_ids`, `text_artifact_ids` on `DeferredDropProto` and `hnsw_spec`/`bm25_spec`/`trigram_spec` on `IndexProto`) are preserved on the wire/disk; `CatalogCodec` translates between them and the unified C++ `IndexSpec` variant and `RetiredSidecarArtifact` vector transparently.
4. **Phased Green Gate**: Every phase lands as a self-contained green commit where:
   - `python3 scripts/check_layer_deps.py` passes with 0 errors (and 0 warnings once Phase 2 completes),
   - Full CMake build compiles cleanly with zero warnings,
   - `ctest --output-on-failure -LE e2e` passes 100%.
   - Final completion additionally verifies `e2e_pytest` (if environment supports it) and ASan/TSan or sanitizer checks + `format-check`.

---

## 4. Approaches Considered

### Approach A: Targeted Cleanup
Fix `VectorIndexManager` bug drift, break `txn.hpp`/`text_tokenizer.hpp` fan-in, unify `TxnDdlJournal`/Sidecar managers, split >2,500-LOC files, update docs and `check_layer_deps.py`.
- *Trade-offs*: Lower churn, but leaves `src/common/` bloated (89 files), leaves `Session` as a 6,642-LOC god class, leaves 4-AM catalog/DDL branching fragmented, and leaves 3 sidecar scan operators duplicating MVCC/RYOW logic.

### Approach B / B+: Deep Consolidation + IndexAM/Sidecar Unification (Without `common/` Split or Full `Session` Layering)
Everything in A plus `IndexSpec`/`IndexAmDescriptor`, `SidecarScanHelper`, and extracting `PreparedPlanCache` + `ActiveCopyState` out of `Session`.
- *Trade-offs*: Cleans up sidecars and index AMs well, but leaves `Session` still owning transaction/streaming/MDL orchestration directly and keeps `runtime`, `text_analysis`, and `notify` stuffed inside `src/common/`.

### Approach C: Full Structural Consolidation *(Selected)*
Combines Approach B+ with:
1. **Decomposing `src/common/`** into 4 clean, acyclic top-level modules (`src/common/`, `src/runtime/`, `src/text/`, `src/notify/`) + relocating `vector_quant` into `src/vector_index/`.
2. **Multi-layer `Session` decomposition** into a thin facade + 4 focused collaborators (`SessionTxnController`, `ExtendedQueryRegistry`, `QueryStreamRunner`, `SessionCopyCoordinator`) + splitting `pg_connection.cpp`.
3. **Full 4-AM Index & Sidecar Unification** (`IndexSpec` variant, `IndexAmDescriptor`, `SidecarDdlOp`, `SidecarSyncDriver`, `SidecarEngine`, `SidecarCoordinator`, `SidecarScanHelper`).
4. **Complete god-file decomposition**, `check_layer_deps.py` modularization, and full documentation sync.
- *Why Selected*: The user explicitly prioritized paying down both `Session` bloat and `src/common/` bloat alongside the 4-AM index and sidecar unifications now, while the codebase is still compact enough to restructure cleanly in phased green commits.

---

## 5. Target Architecture & Detailed Design

### 5.1 Logical 18-Module Acyclic DAG (Compiled into 6 Coarse CMake Libraries)

```text
CMake Library         Logical Modules under src/ (0 SCCs enforced by check_layer_deps.py)
─────────────────────────────────────────────────────────────────────────────────────────
1. rocksql_common     • src/common/         (base/ -> types/ -> obs/ [incl. blocking_wait_scope] -> vector/ [Vector, DataChunk, ValidityMask, TypeTraits, ChunkUtils]; ZERO root files, ZERO outgoing module deps)
                      • src/text/           (tokenizers, Jieba + assets/, BM25 & Trigram query engines + lightweight trigram_dnf.hpp)
                      • src/notify/         (NotificationBroker, NotifyMailbox, SessionNotifyState)
                      • src/runtime/        (memory_pool, spill_*, cooperative_scheduler, workload_budget,
                                             tuple_data_collection, row_layout*, hash_table,
                                             sidecar_sync_driver, sidecar_engine)
2. rocksql_storage    • src/storage/        (RocksEngine Pimpl, StorageAccess, KeyCodec, RowCodec, ScanPredicate)
                      • src/txn/            (Transaction, TxnManager, TxnWriteBuffer, LockManager, SsiManager,
                                             CommitWatermarkTracker, ChangeStream, MvccGc, TxnDdlJournal)
                      • src/catalog/        (Catalog, CatalogStore, CatalogCodec, IndexAmDescriptor,
                                             DeferredDropQueue, SequenceManager, StatsManager, pg_catalog/)
3. rocksql_core       • src/function/       (FunctionRegistry, FunctionContext, builtins/)
                      • src/plan/           (binder-free PhysicalPlan IR, PhysicalExpr, ConstEval, Explain)
4. rocksql_execution  • src/columnar/       (PAX segments, DeltaStore, ColumnarReplica, ColumnarManager)
                      • src/vector_index/   (HnswGraph, HnswFormat, vector_quant, VectorDeltaStore, VectorIndex/Manager)
                      • src/text_index/     (Bm25Segment, bm25_cursor, trigram_cursor, TextDeltaStore, TextIndex/Manager)
                      • src/execution/      (ExpressionExecutor, scan/, operators/ incl. SidecarScanHelper,
                                             pipelines, DagScheduler, PointExecutor, FkEnforcer, StatsAnalyzer)
5. rocksql_frontend   • src/parser/         (libpg-query Pimpl, AST, parse_stmt, parse_utility, parse_ddl, parse_expr)
                      • src/binder/         (Binder, bind_select, bind_expr*, bind_dml, bind_ddl*, bind_functions)
                      • src/optimizer/      (LogicalPlanner, analysis/, rewrites/, cbo/, physical/, PointPlanner, Psp)
6. rocksql_server     • src/ddl/            (DdlContext, DdlExecutor, AlterTableExecutor)
                      • src/server/         (Database, SidecarCoordinator, Session facade + 4 collaborators,
                                             PlanCacheManager, MdlExtractor, MetadataLockPlanner, GucRegistry,
                                             ResourceScheduler, CliConfig, copy/, wire/)
```

#### Strict Inter-Module Dependency Rules (New Modules)
| Module | Allowed Internal Module Dependencies | Forbidden |
|---|---|---|
| `common` | *(none)* — internal 4-tier DAG `base -> types -> obs -> vector` | All other modules |
| `text` | `common/base` only (zero `common/types`, `common/obs`, `common/vector`) | `runtime`, `notify`, all domain modules |
| `notify` | `common/base`, `common/obs` | `text`, `runtime`, all domain modules |
| `runtime` | `common` (`base`, `types`, `obs`, `vector`) | `text`, `notify`, all domain modules |
| `catalog` | `common`, `runtime`, `storage`, `txn` | **`text`**, `notify`, all upper modules |
| `vector_index` | `common`, `runtime`, `storage`, `txn`, `catalog` | `columnar`, `text_index`, `text`, `notify`, upper modules, `rocks_engine.hpp` |
| `text_index` | `common`, `runtime`, `text`, `storage`, `txn`, `catalog` | `columnar`, `vector_index`, `notify`, upper modules, `rocks_engine.hpp` |

**Concrete `src/common/` File Relocations** *(Builder-check calls)*:
- `common/{logging,flight_recorder,session_activity,engine_telemetry,blocking_wait_scope}.*` → `common/obs/` (`blocking_wait_scope` has stdlib-only dependencies and is already used by `session_activity.cpp`; placing it in `common/obs/` avoids a `common <-> runtime` cycle)
- `common/{memory_pool,spill_engine,spill_stream,spill_io_helpers,spill_internal,sorted_spill_file,cooperative_scheduler,scheduler_workers,scheduler_internal,workload_budget}.*` → `src/runtime/`
- `common/vector/{tuple_data_collection,row_layout,row_layout_codec,tuple_data_internal,hash_table}.*` → `src/runtime/` (these `OperatorMemoryPool`-managed containers depend on `memory_pool.hpp` and are consumed exclusively by `execution/`; moving them to `src/runtime/` keeps `common/` a pure 0-outgoing-dependency leaf while leaving `common/vector/{vector,data_chunk,chunk_utils,type_traits,validity_mask}` clean and cycle-free)
- `common/types/{text_tokenizer,jieba_tokenizer,text_query,trigram_query}.*` and `trigram_dnf.hpp` → `src/text/`
- `common/types/jieba_dict_data.{hpp,cpp}` → `src/text/assets/jieba_dict_data.{hpp,cpp}` (with `SKIP_LINTING ON`, `-w`, excluded from `tidy` regex and 2,500-LOC warning; `scripts/build_jieba_dict.py` updated to emit to this path)
- `common/notification_broker.{hpp,cpp}` → `src/notify/notification_broker.{hpp,cpp}`
- `common/types/vector_quant.{hpp,cpp}` → `src/vector_index/vector_quant.{hpp,cpp}`
- Result: **zero loose files in `src/common/` root**, strict **0-SCC** acyclicity (`common -> runtime`, never `common <- runtime`), and `src/common/` drops from 89 files / 119.9k LOC to ~30 files / ~11k LOC.

---

### 5.2 Compile-Firewall Tightening & Immediate Bug Fixes

1. **`VectorIndexManager` Concurrency & DDL Parity Fixes** (also subsumed structurally by `SidecarSyncDriver` in §5.4):
   - Add `sync_requested_` + Dekker double-check to `WakeSync()` / `RunCooperativeSyncPass()` (matching `TextIndexManager` commit `a91796e2`).
   - Accept `uint64_t commit_ts = 0` in `VectorIndexManager::OnTableCommitted(table, commit_ts)` and advance surviving indexes' `visible_ts` past `commit_ts` after syncing same-txn DML (matching `TextIndexManager` commit `7d2ca9cb`).
2. **Decouple `txn/txn.hpp` from `lock_manager.hpp` and `ssi_manager.hpp`**:
   - Move `RowLockMode`, `LockWaitPolicy`, `LockAcquireOutcome` (if not already there) into `txn/lock_mode.hpp`.
   - Remove `#include "txn/lock_manager.hpp"` and `#include "txn/ssi_manager.hpp"` from `txn/txn.hpp`; forward-declare `class LockManager;` and `class SsiManager;`.
   - Move any inline method in `txn.hpp` dereferencing `lock_manager_` or `ssi_manager_` into `txn/txn.cpp`.
   - Expected effect: transitive fan-in of `txn/lock_manager.hpp` and `txn/ssi_manager.hpp` drops from **53/274 (19.3%) → ≤ 8/274 (~3%)**; tighten `check_layer_deps.py` ceiling from `20.0%` to `8.0%`.
3. **Break `catalog_types.hpp` & `plan/physical_plan.hpp` → `text_tokenizer.hpp` Fan-In (71.5% → ~6.5%)** *(Builder-check call)*:
   - Move `enum class TextTokenizerKind : uint8_t` (and `constexpr TextTokenizerName(TextTokenizerKind)`) plus `enum class SidecarKind : uint8_t` and `enum class IndexAccessMethod : uint8_t` into `common/base/sql_enums.hpp` (or a dedicated `common/base/index_enums.hpp`), removing `#include "common/types/text_tokenizer.hpp"` from `catalog/catalog_types.hpp`.
   - Split the 18-line `TrigramBranch` / `TrigramDnfQuery` PODs into `text/trigram_dnf.hpp` (depends only on `<string>` and `<vector>`, zero `text_query`/`text_tokenizer` includes) and include `text/trigram_dnf.hpp` from `plan/physical_plan.hpp` instead of `trigram_query.hpp`.
   - Add an explicit fan-in ceiling in `check_layer_deps.py`: `text/text_tokenizer.hpp` ≤ `8.0%` (remaining ~6.2%–6.7% comes from `text_index/`, `function/builtins/fulltext.cpp`, and `bm25_index_scan.cpp`, avoiding unnecessary PIMPL churn on `TextIndexManager`).
4. **Remove `<spdlog/common.h>` from `logging.hpp` & Upgrade `spdlog::spdlog` to `PRIVATE` on `rocksql_common`** *(Builder-check call)*:
   - Remove `#include <spdlog/common.h>` from `logging.hpp`; move `ToLogLevel(spdlog::level::level_enum)` and `ToSpdlogLevel(LogLevel)` private inside `logging.cpp`; change `ParseLogLevel(std::string_view)` to return `Result<LogLevel>` and update its only two callers (`src/server/guc_registry.cpp` and `tests/unit/logging_cli_test.cpp`).
   - Move `spdlog::spdlog` from `PUBLIC` to `PRIVATE` in `CMakeLists.txt` (`rocksql_common`) and tighten Rule 2aa/2ab so zero `<spdlog/...>` headers may be included anywhere outside `common/obs/logging.cpp`.

---

### 5.3 Unified 4-AM Index Architecture (`IndexAmSpec` + `IndexAmDescriptor`)

1. **Open-Ended, Immutable `IndexAmSpec` + Lifted `sidecar_artifact_id` (`src/catalog/catalog_types.hpp`, `src/catalog/index_am.hpp`)**:
   - Lift the common sidecar lifecycle field `uint64_t sidecar_artifact_id = 0;` directly onto `IndexCatalogEntry` and `CreateIndexRequest` so `catalog_ddl_*`, `alter_table_*`, `ddl_executor`, and deferred-drop logic read/rotate artifact IDs with zero per-AM branching.
   - Replace the 3 parallel `std::optional<HnswIndexSpec|Bm25IndexSpec|TrigramIndexSpec>` fields on `IndexCatalogEntry` and `CreateIndexRequest` with a single open-ended immutable handle:
     ```cpp
     struct IndexAmSpec {
       virtual ~IndexAmSpec() = default;
       [[nodiscard]] virtual IndexAccessMethod method() const noexcept = 0;
       [[nodiscard]] virtual bool Equals(const IndexAmSpec& other) const noexcept = 0;
     };
     ```
     carried as `std::shared_ptr<const IndexAmSpec> am_spec;` (`nullptr` for B-Tree), with concrete `final` subclasses (`HnswIndexSpec`, `Bm25IndexSpec`, `TrigramIndexSpec`) defined in `src/catalog/index_am.hpp` — keeping `catalog_types.hpp` permanently closed for modification when future index AMs (`GIN`, `IVFFlat`, `BRIN`, etc.) are added.
   - Replace the 12-parameter `IndexCatalogEntry` constructor with a clean constructor taking `(index_id, table_id, schema, name, unique, keys, created_ts, constraint, access_method, sidecar_artifact_id = 0, std::shared_ptr<const IndexAmSpec> am_spec = nullptr)`.
   - Provide type-safe, zero-`dynamic_cast` accessors and lifecycle helpers:
     - `template <typename T> const T* SpecAs() const noexcept` (validates `access_method == T::kAccessMethod && am_spec != nullptr && am_spec->method() == T::kAccessMethod`, then `static_cast<const T*>`)
     - `bool IsBtree() const noexcept`, `bool IsHnsw() const noexcept`, `bool IsBm25() const noexcept`, `bool IsTrigram() const noexcept`, `bool IsTextInverted() const noexcept`, `bool IsSidecarIndex() const noexcept`
     - `std::optional<SidecarKind> SidecarKindOpt() const noexcept`
     - `uint64_t SidecarArtifactId() const noexcept` and `void SetSidecarArtifactId(uint64_t id) noexcept`
   - Structural guarantees: `IndexCatalogEntry` never holds conflicting AM specs, its size and layout stay fixed as new AMs are added, COW `TableCatalogEntry` copies become O(1) refcount bumps (eliminating `Bm25IndexSpec::field_weights` vector copies), and Protobuf `catalog.proto` wire fields 11/12/13 stay 100% backward-compatible.
2. **Static `IndexAmDescriptor` Registry (`src/catalog/index_am.{hpp,cpp}`)**:
   Centralizes all per-AM catalog/DDL/formatting metadata in a single table indexed by `IndexAccessMethod` (`BTREE`, `HNSW`, `BM25`, `TRIGRAM`):
   ```cpp
   struct IndexAmDescriptor {
     IndexAccessMethod method = IndexAccessMethod::BTREE;
     std::string_view sql_name;            // "btree", "hnsw", "bm25", "trigram"
     std::string_view display_name;        // "B-Tree", "HNSW", "BM25", "trigram"
     int64_t pg_am_oid = 0;                // 403, 600, 601, 602 (matching pg_am)
     std::optional<SidecarKind> sidecar_kind;
     bool supports_unique = false;
     bool supports_ordering = false;
     bool supports_with_options = false;
     bool supports_opclass = false;
     uint32_t min_key_columns = 1;
     uint32_t max_key_columns = 1;
     // Formats AM-specific key column suffixes (`DESC` / opclass), `WITH (...)`
     // clauses for `pg_get_indexdef`, and `pg_class.reloptions` entries.
     std::string (*format_key_column_suffix)(const IndexCatalogEntry&, size_t col_pos) = nullptr;
     std::string (*format_with_clause)(const IndexCatalogEntry&) = nullptr;
     std::vector<std::string> (*format_reloptions)(const IndexCatalogEntry&) = nullptr;
   };
   const IndexAmDescriptor& GetIndexAmDescriptor(IndexAccessMethod am) noexcept;
   std::optional<IndexAccessMethod> ParseIndexAccessMethod(std::string_view raw) noexcept;
   std::span<const IndexAmDescriptor> AllIndexAmDescriptors() noexcept;
   ```
   - Eliminates hardcoded AM tables/switches in `pg_catalog` (`pg_am`, `pg_class`), `pg_formatters.cpp` (`pg_get_indexdef`), `catalog_ddl_index_seq.cpp`, `catalog_ddl_table.cpp`, `alter_table_*.cpp`, `bind_ddl.cpp`, and `ddl_executor.cpp`.
   - Optimizer candidate generators and physical execution operators remain explicitly typed per index semantics (B-Tree range/point, HNSW ANN, BM25 FTS, Trigram LIKE/Regex/Similarity) to avoid virtual dispatch overhead on hot query paths.

---

### 5.4 Unified Sidecar Engine, Transactional DDL Journal & Scan Helper

1. **Unified Transactional DDL & Deferred Drop Types (`src/txn/txn_ddl_journal.hpp`, `src/catalog/deferred_drop_queue.hpp`)**:
   - Define in `common/base/sql_enums.hpp` (or `index_enums.hpp`):
     ```cpp
     enum class SidecarKind : uint8_t {
       COLUMNAR_REPLICA = 0,
       VECTOR_INDEX = 1,
       TEXT_INDEX = 2,
     };
     struct RetiredSidecarArtifact {
       SidecarKind kind = SidecarKind::COLUMNAR_REPLICA;
       uint64_t artifact_id = 0;
     };
     ```
   - Collapse `ColumnarReplicaDdlOp`, `VectorIndexDdlOp`, and `TextIndexDdlOp` in `TxnDdlJournal` into one `SidecarDdlOp`:
     ```cpp
     enum class SidecarDdlAction : uint8_t {
       ACTIVATE_OR_REFRESH = 0,  // Table created/rewritten/truncated/option-updated
       DISABLE_OR_DROP_REPLICA = 1,
       DROP_INDEX = 2,
       DROP_TABLE = 3,
     };
     struct SidecarDdlOp {
       SidecarKind kind = SidecarKind::COLUMNAR_REPLICA;
       SidecarDdlAction action = SidecarDdlAction::ACTIVATE_OR_REFRESH;
       uint32_t table_id = 0;
       uint32_t index_id = 0;
       uint64_t new_artifact_id = 0;
       uint64_t old_artifact_id = 0;
       bool prebuilt_already_activated = false;
     };
     ```
   - Collapse `DeferredDropOp`'s 3 artifact ID vectors into `std::vector<RetiredSidecarArtifact> retired_sidecars;` (and likewise on `DeferredDropEntry`, with `CatalogCodec` preserving full read/write compatibility with existing `catalog.proto` fields).
   - Collapse `TxnManager`'s 3 post-commit DDL callbacks into ONE `SetPostCommitSidecarDdlCallback(std::function<void(const std::vector<SidecarDdlOp>&, uint64_t commit_ts)>)`.
   - Collapse `DeferredDropQueue`'s 3 drop callbacks into ONE `SetSidecarDropCallback(std::function<void(SidecarKind, uint64_t)>)`, and unify `MaxRetiredArtifactId(SidecarKind)` replacing 3 separate getters.

2. **Shared Cooperative Sync & Task Drain Base (`src/runtime/sidecar_sync_driver.{hpp,cpp}`)**:
   - Encapsulates the exact concurrency primitives currently triplicated (and drifted) across all 3 managers:
     - `WakeSync()` using `sync_requested_` + `sync_scheduled_` with total-order Dekker re-check (structurally guaranteeing zero lost wakeups across Columnar, Vector, and Text engines!).
     - `ScheduleCompactionIfIdle(safe_gc_ts)` coalesced `L2_OLAP` scheduling.
     - `TryEnterBackgroundTask()` / `ExitBackgroundTask()` + `StopAndDrain()` (`stopped_` atomic + `in_flight_tasks_` condition variable barrier).
   - Embedded as a member inside `ColumnarManager`, `VectorIndexManager`, and `TextIndexManager`.

3. **Abstract `SidecarEngine` Interface (`src/runtime/sidecar_engine.hpp`) & `SidecarCoordinator` (`src/server/sidecar_coordinator.{hpp,cpp}`)**:
   - Lightweight interface implemented by `ColumnarManager`, `VectorIndexManager`, `TextIndexManager` (only invoked on cold control-plane paths: startup, shutdown, commit wake, GC/VACUUM, DDL commit, deferred drop reclaim — **never per-row**):
     - `SidecarKind kind() const noexcept`
     - `Status RecoverOnOpen()`
     - `void Stop() noexcept`
     - `size_t ActiveCount() const noexcept`
     - `void WakeSync() noexcept`
     - `Status FlushAll()`
     - `Status CompactEligible(uint64_t safe_gc_ts, bool schedule_async)`
     - `uint64_t MinDurableAppliedTs() const noexcept`
     - `Status OnDdlCommitted(const SidecarDdlOp& op, const std::shared_ptr<const TableCatalogEntry>& table, uint64_t commit_ts)` *(or resolved via `Catalog*` inside each engine so `runtime/sidecar_engine.hpp` stays free of `catalog/`!)*
     - `void ReclaimRetiredArtifact(uint64_t artifact_id) noexcept`
   - Note on layering: keeping `runtime/sidecar_engine.hpp` free of `catalog/` (passing `SidecarDdlOp` POD from `common/base/` + `uint64_t commit_ts`; each manager already holds `Catalog*`) preserves strict `runtime/` → `common/` isolation!
   - `SidecarCoordinator` in `src/server/` holds the ordered list of registered `SidecarEngine*` (`[COLUMNAR_REPLICA, VECTOR_INDEX, TEXT_INDEX]`) and replaces all 3x copy-pasted loops in `Database::Open`, `~Database`, `RunVacuumBody`, `RunGcNow`, `PostCommitMutationCallback`, `PostCommitSidecarDdlCallback`, and `DeferredDropQueue` reclamation.
   - `DdlContext` (`src/ddl/ddl_context.hpp`): embeds `EngineServices services;` directly instead of re-declaring 10 raw pointers, renames `prebuilt_columnar_backfill` → `prebuilt_sidecar_backfill`, removes `using PrebuiltColumnarBackfill = PrebuiltSidecarBackfill;`, and routes `Session::ExecuteDdl` prebuilt activation through `SidecarCoordinator::ActivatePrebuiltBackfill(...)`.

4. **Shared `SidecarScanHelper` (`src/execution/operators/sidecar_scan_helper.{hpp,cpp}`)**:
   - Extracts the duplicated MVCC scan scaffolding shared by `PhysicalVectorIndexScan`, `PhysicalBm25IndexScan`, and `PhysicalTrigramIndexScan`:
     - `TryCatchUpSidecar(...)`: unified snapshot visibility check, `HasTableWritesAfter` short-circuit, `WaitForVisibleTs` catch-up with `ScopedBlockingWait`/cancellation, and RYOW uncommitted-write threshold check.
     - `VerifyAndFetchBaseRows(...)`: batched `Transaction::Get` / `MultiGet` primary-key verification against `read_ts`, row decoding into `RowCodec` / `Value` slots, duplicate-PK suppression, and residual predicate evaluation.
     - `ScanUncommittedTableRows(...)`: uniform RYOW overlay iteration over `Transaction`'s uncommitted writes for the target table (yielding live inserted/updated rows and tombstoned PKs).
     - `RunFullTableFallbackScan(...)`: shared exact-fallback streaming loop over `Transaction::ScanPrefix` with cooperative cancellation checks and `DataChunk` emission.

---

### 5.5 Multi-Layer `Session` Decomposition (`src/server/`)

`Session` remains the single public entry point for embedded callers, `PgConnection`, and all existing integration/SLT/unit tests — **zero breaking API changes** — while `session.hpp` shrinks from 806 LOC to ~280–350 LOC and delegates all state and logic to **4 cohesive internal collaborators**:

```text
PgConnection (src/server/wire/)  ──►  Session (thin facade, server/session.{hpp,cpp})
                                        ├── SessionTxnController      (server/session_txn.{hpp,cpp})
                                        │     • active_txn_, txn_state_, idle_in_txn_since_ns_
                                        │     • BEGIN/COMMIT/ROLLBACK/SAVEPOINT, safe snapshot
                                        │     • MetadataLockPlanner & idle-in-txn timeout
                                        ├── ExtendedQueryRegistry     (server/session_extended_state.{hpp,cpp})
                                        │     • prepared_statements_, plan_cache_lru_, plan_cache_bytes_
                                        │     • portals_, Portal materialized chunk memory pool
                                        │     • Parse / Bind / Describe / Close / MaterializePortal
                                        ├── QueryStreamRunner         (server/session_stream_runner.{hpp,cpp})
                                        │     • simple_stream_, StreamingQueryState, PointDirectSink
                                        │     • OpenStreamingQuery, PullStreamingBatch, Finish/Abort
                                        └── SessionCopyCoordinator    (server/copy/session_copy_coordinator.{hpp,cpp})
                                              • active_copy_in_, active_copy_out_, copy SQL/portal/timing
                                              • StartCopy, FeedCopyInChunk, FinishCopyIn, PullCopyOutChunk, Abort
```

- `Session` directly owns only session identity (`db_`, `conn_id_`, `activity_`), session configuration (`SessionConfig`), session-scoped SQL state (`SessionSequenceState`, `SessionNotifyState`), and the 4 collaborator instances.
- Destruction order is explicit and deterministic: `SessionCopyCoordinator` → `QueryStreamRunner` → `ExtendedQueryRegistry` → `SessionTxnController` → `notify_state_` → `activity_`, preventing dangling-stream/dangling-transaction teardown bugs.
- `src/server/wire/pg_connection.cpp` (2,125 LOC) is split into:
  - `pg_connection.cpp` (TCP/UDS async read/write loop, Startup/Auth, Simple & Extended Query state machine)
  - `pg_connection_copy_notify.cpp` (COPY IN/OUT wire streaming frames `'G'`/`'H'`/`'d'`/`'c'`/`'f'` and async `NotificationResponse` `'A'` wakeup/drain loop)

---

### 5.6 God-File Decomposition Plan (Target: 0 Warnings > 2,500 LOC, All Refactored TUs ≤ 1,600 LOC)

| Current File | Current LOC | Split Plan |
|---|---:|---|
| `src/catalog/pg_catalog/live_tables.cpp` | 2,631 | `pg_live_catalog_tables.cpp` (`pg_*` metadata tables) + `rocksql_telemetry_views.cpp` (`rocksql_*` live observability views) + `pg_catalog_live_internal.hpp` |
| `src/parser/parse_stmt.cpp` | 2,587 | `parse_stmt.cpp` (FROM/CTE/SELECT/DML + `Parser::Parse` entry) + `parse_utility.cpp` (TXN/EXPLAIN/VACUUM/ANALYZE/SET/SHOW/LISTEN/NOTIFY/COPY) |
| `src/binder/bind_ddl.cpp` | 2,515 | `bind_ddl.cpp` (`CREATE/DROP TABLE/SCHEMA/VIEW/SEQUENCE/TYPE`, `TRUNCATE`) + `bind_ddl_index.cpp` (`CREATE/DROP INDEX` via `IndexAmDescriptor`) + `bind_ddl_alter.cpp` (`ALTER TABLE/SEQUENCE`) |
| `src/optimizer/rewrites/constraint_rewrites.cpp` | 2,475 | Split along existing pass sections into 2 cohesive units (`constraint_rewrites.cpp` + `constraint_rewrites_fk.cpp` or `constraint_rewrites_check_uk.cpp`, exact boundary chosen from internal sections during planning) |
| `src/optimizer/physical/physical_scan_candidates.cpp` | 2,438 | `physical_scan_candidates.cpp` (Seq/Columnar/B-Tree/Sort/Limit) + `physical_vector_candidates.cpp` (HNSW 3-way CBO) + `physical_bm25_candidates.cpp` (BM25F/tokenizer-invariance 3-way CBO) — symmetric with `physical_trigram_candidates.cpp` |
| `src/text_index/bm25_segment.cpp` | 1,946 | `bm25_segment.cpp` (builder, segment core, compaction) + `bm25_cursor.cpp` (`Bm25SearchCursor` Block-Max WAND) + `trigram_cursor.cpp` (`TrigramDnfCursor` + `TrigramSimilarityCursor`) |
| `src/server/session*.cpp` | 6,642 | Decomposed across `session.cpp`, `session_utility.cpp`, `session_txn.cpp`, `session_extended_state.cpp`, `session_stream_runner.cpp`, and `copy/session_copy_coordinator.cpp` (each ≤ 1,400 LOC) |
| `src/server/wire/pg_connection.cpp` | 2,125 | `pg_connection.cpp` + `pg_connection_copy_notify.cpp` |

---

### 5.7 Guardrail Script (`scripts/check_layer_deps.py`) & Documentation Sync

1. **Modularize `scripts/check_layer_deps.py`**:
   - Extract the 2,000-line `main()` into clean, focused rule functions (e.g., `check_fan_in()`, `check_scc()`, `check_foundation_modules()`, `check_storage_txn_catalog()`, `check_frontend_plan_execution()`, `check_sidecar_firewalls()`, `check_third_party_confinement()`, `check_private_internals()`, `check_hygiene_and_tests()`, `check_tu_sizes()`), with each function ≤ 150 lines.
   - Update rules for the 18 logical modules (`common`, `text`, `notify`, `runtime`, `storage`, `txn`, `catalog`, `function`, `plan`, `columnar`, `vector_index`, `text_index`, `execution`, `parser`, `binder`, `optimizer`, `ddl`, `server`).
   - Tighten fan-in ceilings: `txn/lock_manager.hpp` ≤ `8.0%`, `txn/ssi_manager.hpp` ≤ `8.0%`, `text/text_tokenizer.hpp` ≤ `8.0%`.
   - Enforce `server/copy/` firewall (only `copy_executor.cpp` and `session_copy_coordinator.cpp` may touch `txn/txn.hpp` or `session_internal.hpp`; `libzip`/`expat`/`zlib` confined strictly to `copy_xlsx.cpp`).
   - Exclude generated `src/text/assets/jieba_dict_data.cpp` from the 2,500-LOC human-authored TU advisory (explicitly labeled as generated binary asset, not a generic whitelist).
   - Update `CMakeLists.txt` `tidy` regex to exclude `assets/jieba_dict_data.cpp` and mark it `SKIP_LINTING ON` + `-w`.

2. **Documentation Sync**:
   - Rewrite [docs/architecture.md](file:///Users/by291/devel/cpp/rocksql/docs/architecture.md) to reflect the 18 logical modules / 6 coarse CMake libraries, 4 Index AMs (`B-Tree`, `HNSW`, `BM25`, `Trigram`), unified `SidecarEngine`/`SidecarCoordinator`, `Session` 4-layer decomposition, `LISTEN/NOTIFY`, `COPY`, `Jieba`, and the complete `vcpkg.json` dependency table (adding `zlib`, `expat`, `libzip`).
   - Update `docs/catalog-and-ddl.md`, `docs/execution-engine.md`, `docs/query-optimizer.md`, `docs/server-and-wire-protocol.md`, `docs/sql-reference.md`, and `docs/operations-and-observability.md` with concise sections/tables covering the refactored boundaries and the 6 feature waves.

---

## 6. Phased Execution Roadmap (8 Independent Green-Gate Phases)

| Phase | Scope | Verification Gate |
|---|---|---|
| **Phase 1: Bug-Drift Fixes & Compile-Firewall Tightening** | `VectorIndexManager` `sync_requested_` + `OnTableCommitted(commit_ts)`; decouple `txn.hpp` from `lock_manager.hpp`/`ssi_manager.hpp`; move `TextTokenizerKind`/`SidecarKind`/`IndexAccessMethod` to `common/base/`; split `trigram_dnf.hpp` out of `trigram_query.hpp` for `plan/physical_plan.hpp`; remove `<spdlog/common.h>` from `logging.hpp` (`ParseLogLevel -> Result<LogLevel>`) & switch `spdlog` → `PRIVATE`; move `vector_quant` → `src/vector_index/`; isolate `jieba_dict_data.cpp` in CMake `tidy`/`SKIP_LINTING` | `check_layer_deps.py` + zero-warning build + `ctest -LE e2e` |
| **Phase 2: `src/common/` 4-Module Decomposition** | Move observability → `common/obs/`, runtime/memory/spill/scheduler/tuple-store → `src/runtime/`, text/Jieba/BM25/Trigram query engines + dict asset → `src/text/`, `NotificationBroker` → `src/notify/`; rewrite includes across `src/`, `tests/`, `benchmarks/`; update `CMakeLists.txt`, `scripts/build_jieba_dict.py`, and `check_layer_deps.py` | `check_layer_deps.py` (0 SCCs, 18 modules) + full build + `ctest -LE e2e` |
| **Phase 3: 4-AM Index Unification (`IndexAmSpec` + `IndexAmDescriptor`)** | Lift `sidecar_artifact_id` onto `IndexCatalogEntry` & `CreateIndexRequest` and replace 3 optional AM specs with open immutable `std::shared_ptr<const IndexAmSpec> am_spec`; move concrete AM specs into `catalog/index_am.{hpp,cpp}` alongside `IndexAmDescriptor`; refactor `catalog_codec`, `catalog_ddl_*`, `pg_catalog`, `pg_formatters`, `bind_ddl`, `ddl_executor`, `alter_table_*` to use `IndexAmDescriptor` + `sidecar_artifact_id` | `check_layer_deps.py` + full build + `ctest -LE e2e` |
| **Phase 4: Sidecar Lifecycle Unification (`TxnDdlJournal` + `SidecarSyncDriver` + `SidecarCoordinator`)** | Unify `SidecarDdlOp` & `RetiredSidecarArtifact` across `TxnDdlJournal`, `TxnManager`, `DeferredDropQueue`, `CatalogCodec`; add `runtime/sidecar_sync_driver.{hpp,cpp}` & `runtime/sidecar_engine.hpp`; adopt in all 3 managers; add `server/sidecar_coordinator.{hpp,cpp}`; embed `EngineServices` in `DdlContext` & rename `prebuilt_sidecar_backfill` | `check_layer_deps.py` + full build + `ctest -LE e2e` |
| **Phase 5: `SidecarScanHelper` Unification** | Extract `execution/operators/sidecar_scan_helper.{hpp,cpp}` (`TryCatchUpSidecar`, `VerifyAndFetchBaseRows`, `ScanUncommittedTableRows`, `RunFullTableFallbackScan`) and refactor `vector_index_scan.cpp`, `bm25_index_scan.cpp`, `trigram_index_scan.cpp` | `check_layer_deps.py` + full build + `ctest -LE e2e` |
| **Phase 6: Multi-Layer `Session` & `PgConnection` Decomposition** | Extract `SessionTxnController`, `ExtendedQueryRegistry`, `QueryStreamRunner`, `SessionCopyCoordinator`; trim `Session` to thin facade; split `pg_connection.cpp` into core + `pg_connection_copy_notify.cpp` | `check_layer_deps.py` + full build + `ctest -LE e2e` |
| **Phase 7: Remaining God-File Splits** | Split `live_tables.cpp`, `parse_stmt.cpp`, `bind_ddl.cpp`, `constraint_rewrites.cpp`, `physical_scan_candidates.cpp`, `bm25_segment.cpp` | `check_layer_deps.py` (**0 warnings > 2,500 LOC**) + full build + `ctest -LE e2e` |
| **Phase 8: `check_layer_deps.py` Refactor & Full Docs Sync + Final Verification** | Refactor `check_layer_deps.py` `main()` into modular rule functions + tighten fan-in/copy/module rules; sync `docs/architecture.md` and subsystem docs; run `format-check`, `ctest` (incl. `e2e_pytest` where available), and sanitizer check | Full green gate + clean `git diff` audit |

---

## 7. What's Left to the Builder

- Exact internal helper names and private `*_internal.hpp` filenames when splitting `live_tables.cpp`, `constraint_rewrites.cpp`, `bind_ddl.cpp`, and `pg_connection.cpp`, provided Rule 2ac private-header confinement is enforced in `check_layer_deps.py`.
- Exact placement of `TextTokenizerKind` / `SidecarKind` / `IndexAccessMethod` enums: either in `common/base/sql_enums.hpp` or a dedicated `common/base/index_enums.hpp` (if `sql_enums.hpp` becomes noisy).
- Exact method signatures of `SidecarScanHelper` callbacks (template/lambda or `std::function_ref`-style zero-allocation invocable) so zero per-row virtual/heap overhead is introduced in `VerifyAndFetchBaseRows` and `RunFullTableFallbackScan`.
- Exact internal sub-functions inside `scripts/check_layer_deps.py` (single cleanly factored script vs helper module under `scripts/`), preserving `python3 scripts/check_layer_deps.py` CLI invocation and exit-code behavior identically.
- Whether `common/base/config.hpp` stays in `common/base/` (recommended, since `storage`, `txn`, `runtime`, `notify`, `execution`, `optimizer`, `server` all read `DbConfig` defaults) or splits runtime-only defaults into `runtime/`.
