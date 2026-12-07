# Phase 7 Wave 3a Design Spec: `TempBlockManager`, Split `ExecContext`, Zero Session TLS & `FkEnforcer` Decoupling

- **Date**: 2026-12-07
- **Status**: Completed
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R11-core` (Unified `TempBlockManager` with `LZ4` default + GUC-selectable `Zstd level 1` & unified `XXH3_64bits` hashing), `R19` (Split `ExecContext` into `EngineServices`/`QueryConfig`/`QueryState` + `DataChunk::DetachSharedBuffers()`), `R10` (Eliminate all 4 session/execution `thread_local` clusters via `CatalogView` & explicit `TimeZoneSpec*`/`ViewExpandState*`), `R7-fk` (Remove `Parser::ParseExpr` & `Binder::Bind*` from `FkEnforcer`)
- **Predecessor**: [Wave 2b](2026-12-07-p7-w2b-session-wire-decoupling-unified-exec-scheduler-design.md) (`Completed`, `2a9303b`)
- **Wave 3 Sub-Wave Breakdown**: Because Wave 3 spans **29,000+ LOC** of core execution code (`pipeline.cpp`, `pipeline_builder.cpp`, `window.cpp`, `hash_join.cpp`, `hash_agg.cpp`, `seq_scan.cpp`, `index_scan.cpp`, `fk_enforcer.cpp`, `spill_store.cpp`), Wave 3 is split into three cohesive sub-waves:
  - **Wave 3a (This Spec — Foundation & Context)**: `TempBlockManager` + `XXH3_64bits`, split `ExecContext` + `DataChunk::DetachSharedBuffers()`, zero session/execution `thread_local`, and `FkEnforcer` zero `Parser`/`Binder`.
  - **Wave 3b (Scheduling & OOM Closure)**: Collapse 6 loops in `pipeline.cpp` into 1 `PipelineDriver`, decompose `pipeline_builder.cpp`, eliminate all 29 `dynamic_cast` calls, and close the 4 OOM blind spots (`UnionState`, `DmlReturningState`, `DependentJoin`, `PhysicalValues`).
  - **Wave 3c (Operator Monolith Consolidation)**: Collapse 5k-LOC 3-engine `window.cpp` onto 1 paged evaluator over `TempBlockManager`, unify serial/parallel `SeqScan`/`IndexScan`, and split/migrate `hash_join.cpp` & `hash_agg.cpp`.

---

## 1. Intent & Why Now

Before Wave 3b rewrites the pipeline scheduler and Wave 3c collapses multi-thousand-line spillable operators (`window.cpp`, `hash_join.cpp`, `hash_agg.cpp`), four cross-cutting structural defects must be fixed at the foundation so neither 3b nor 3c builds on top of legacy debt:

1. **Fragmented Spill Stack & Missing Zstd/Pin-Unpin Primitives**: Six separate spill mechanisms currently exist (`SortedSpillStore`, `UndoSpillLog`, `SequentialSpillFile`/`SpillPartitionSet`, `WindowPageCache`, `UpdatePlanBuffer`/`DmlTargetPkSet`, plus a hidden raw-POSIX `SpillableRowStream` calling `::open`/`::write`/`::read`/`::lseek`/`::unlink` inside `src/ddl/alter_table_executor.cpp`). `lz4::lz4` is trapped `PRIVATE` on `rocksql_txn`, `zstd` is not yet wired in `CMakeLists.txt`, and `tuple_data_collection.cpp` still runs hand-written `SplitMix64` (including 8-byte loops over `TEXT`/`BYTEA`/`JSONB`) instead of `XXH3_64bits`.
2. **30-Field `ExecContext` God-Struct & Ad-Hoc CoW Detach**: `ExecContext` mixes DB/session service pointers, immutable query configuration, and mutable per-scope execution state in one flat 30-field struct across 107 files, while `pipeline.cpp:2602–2622` hand-rolls a cross-thread `Vector` deep-copy loop instead of calling an explicit `DataChunk::DetachSharedBuffers()` contract.
3. **4 Ambient Session/Execution `thread_local` Clusters**: `ScopedCatalogTxnView` (`tls_catalog_viewer_txn`), `ScopedSearchPath` (`tls_search_path`), `ScopedTimeZone` (`g_thread_timezone`), and `ScopedViewExpandState` (`tls_view_expand_state`) force `Session`, `ParallelExecutor`, and `Binder` to manually snapshot and re-install ambient TLS across every thread hop and view expansion, directly violating clean-slate guardrail **A-G4**.
4. **Runtime `Parser::ParseExpr` + `Binder::Bind*` in `FkEnforcer`**: `src/execution/fk_enforcer.cpp` is the **only** file in `src/execution/` including `parser/parser.hpp` and `binder/binder.hpp`, re-parsing and re-binding child `CHECK` SQL text on every single cascaded row and child `DEFAULT` SQL text on every `SET DEFAULT` wave.

---

## 2. Goals, Non-Goals, Anti-Goals & Constraints

### Goals
1. **Unified `TempBlockManager` (`src/common/io/`) + `XXH3_64bits`**:
   - Build a `MemoryManager`-governed, pin/unpin `TempBlockManager` and framed `TempBlockStream` inside `rocksql_common` (`LZ4` default, GUC-selectable `Zstd level 1` or `none`).
   - Back `SequentialSpillFile` (and thereby all 13 spillable operators + `SpillPartitionSet` + `UpdatePlanBuffer`) and `alter_table_executor.cpp`'s `SpillableRowStream` directly with `TempBlockStream` (zero duplicate block framing, zero raw POSIX spill I/O in `src/ddl/`).
   - Upgrade `tuple_data_collection.cpp` hashing (`MixU64`, `MixBytes`, etc.) to `XXH3_64bits` (`HashRawBytes64`) while preserving exact bit-for-bit parity across all 5 `RowLayout` hash paths and high-bit avalanche invariants.
2. **Cleanly Split `ExecContext` & `DataChunk::DetachSharedBuffers()`**:
   - Split `ExecContext` into `EngineServices`, immutable `QueryConfig` (carrying explicit `timezone`, `search_path`, and `spill_compression`), and mutable `QueryState` with zero legacy shadow alias fields.
   - Add `DataChunk::DetachSharedBuffers()` covering `FLAT`, `CONSTANT`, `DICTIONARY`, `StringHeap`, `ARRAY`, and `STRUCT` buffers, replacing the ad-hoc loop in `pipeline.cpp`.
3. **Zero Session/Execution `thread_local` Globals**:
   - Delete `ScopedCatalogTxnView`, `ScopedSearchPath`, `ScopedTimeZone` / `CurrentTimeZone()`, and `ScopedViewExpandState` completely.
   - Replace them with explicit `CatalogView` / `CatalogReadContext`, explicit `const TimeZoneSpec*` propagation, and `ViewExpandState*` on `BindContext`; remove all TLS capture/restore boilerplate from `ParallelExecutor`.
4. **Zero `Parser`/`Binder` in `src/execution/`**:
   - Pre-bind transitive FK cascade `CHECK` and `SET DEFAULT` expressions in `Binder` into `std::shared_ptr<const FkCascadeExprMap>` carried on `Insert` / `Update` / `Delete` plans into `FkEnforcer`.
   - Delete `#include "parser/parser.hpp"` and `#include "binder/binder.hpp"` from `fk_enforcer.cpp`.
5. **Compile-Firewall Enforcement**:
   - Add permanent checks **2m**, **2n**, and **2o** to `scripts/check_layer_deps.py`.

### Non-Goals
- Do **not** rewrite `WindowPageCache` inside `window.cpp` (5,094 LOC) or refactor `hash_join.cpp` / `hash_agg.cpp` partition engines in Wave 3a — those migrate onto `TempBlockManager`'s pin/unpin API in **Wave 3c** (though they immediately inherit `TempBlockStream` `LZ4`/`Zstd` framing via `SequentialSpillFile` in 3a).
- Do **not** rewrite `SortedSpillStore` or `UndoSpillLog` in `src/txn/spill_store.{hpp,cpp}` (`TxnWriteBuffer` MVCC write-set spilling stays in `rocksql_txn` and continues using its sparse-anchor sorted runs + LIFO undo log).
- Do **not** delete pure thread-intrinsic / infrastructure TLS that is NOT session/query state: `g_in_parallel_worker` (`parallel_executor.cpp`), `OlapAdmissionGate::depth` (`olap_admission_gate.hpp`), `BlockingWaitHooks` `tls_hooks`/`tls_depth` (`blocking_wait_scope.cpp`), `simdjson` scratch `tls_parser`/`tls_padded` (`jsonb_utils.cpp`), and PRNG `rng`/`dist` (`math_functions.cpp`, `string_functions.cpp`).
- Do **not** modify `pipeline.cpp` stepping loops, `pipeline_builder.cpp` structure, `dynamic_cast` calls, or `BoundExpr` in `execution/` (those belong to Wave 3b and Wave 4).

### Anti-Goals
- Never store `BoundExpr` inside `Catalog` / `TableCatalogEntry` — that would re-introduce a `catalog -> binder` CMake cycle (violating **A-G1**).
- Never leave compatibility `thread_local` shims behind (`ScopedCatalogTxnView` / `ScopedTimeZone` / `ScopedSearchPath` must be deleted outright, per **A-G2**).
- Never let `ExecContext::QueryConfig` hold dangling non-owning pointers to mutable `Session` strings (`search_path` / `timezone` must be immutable value or `shared_ptr<const ...>` snapshots safe across suspended portals and parallel worker threads).

### Constraints
- `rocksql_common -> rocksql_storage -> rocksql_txn -> rocksql_catalog -> rocksql_core` CMake DAG remains strictly acyclic; `lz4` and `zstd` link `PRIVATE` to `rocksql_common` (never `PUBLIC`).
- `0` compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Full functional, E2E, ASan+UBSan, and TSan verification passes cleanly.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :---: |
| **A. Full Clean-Slate Wave 3a Foundation** | Build `TempBlockManager` (`LZ4`+`Zstd L1`, pin/unpin + `TempBlockStream`) + `XXH3_64bits`; split `ExecContext` into `EngineServices`/`QueryConfig`/`QueryState` + `DataChunk::DetachSharedBuffers()`; eliminate all 4 session TLS clusters (`CatalogView` + `TimeZoneSpec*` + `BindContext::view_expand_state`); pre-bind `FkCascadeExprMap` in `Binder`. | Touches ~80–100 files mechanically for `ExecContext` and `CatalogView`, but delivers a 100% zero-session-TLS, unified-spill, clean-context foundation so Wave 3b & 3c require zero rework. | **Selected** |
| **B. Defer `CatalogView` to Wave 4** | Ship `TempBlockManager`, `ExecContext` split, `DetachSharedBuffers()`, `FkEnforcer` decoupling, and `ScopedTimeZone` / `tls_view_expand_state`, but defer `ScopedCatalogTxnView` / `ScopedSearchPath` (~69 callers). | Smaller 3a diff, but leaves half-migrated TLS capture/restore glue in `ParallelExecutor` and `Session`, delaying guardrail A-G4 until Wave 4. | Rejected |
| **C. Minimal Foundation (Flat `ExecContext` & Keep Catalog TLS)** | Only add `TempBlockManager`, `DetachSharedBuffers()`, `FkEnforcer` decoupling, and `ScopedTimeZone`. | Fast short-term, but Wave 3b (`PipelineDriver`) and Wave 3c (`window`/`hash_join`/`hash_agg`) would build fresh code against the legacy 30-field `ExecContext` and TLS, forcing expensive rework later. | Rejected |

---

## 4. Detailed Architecture & Interfaces

### 4.1 Unified `TempBlockManager`, `SpillCompressionCodec` GUC & `XXH3_64bits` Hashing

#### CMake & Compression Dependencies (`CMakeLists.txt`)
- Move `lz4::lz4` from `rocksql_txn` `PRIVATE` to `rocksql_common` `PRIVATE`.
- Add `find_package(zstd CONFIG REQUIRED)` and link `zstd::libzstd` `PRIVATE` on `rocksql_common` (verified in `build/vcpkg_installed/arm64-osx/share/zstd/zstdTargets.cmake`).
- Add `src/common/io/temp_block_manager.cpp` to `rocksql_common`. Zero third-party compression headers (`<lz4.h>`, `<zstd.h>`) appear in any `.hpp` file.

#### `SpillCompressionCodec` & Session GUC (`src/common/io/temp_block_manager.hpp`, `src/server/guc_registry.cpp`)
```cpp
enum class SpillCompressionCodec : uint8_t {
  NONE = 0,
  LZ4 = 1,   // Default: lowest CPU overhead under concurrent HTAP load
  ZSTD = 2,  // Zstd level 1: higher compression ratio under disk/I/O pressure
};
```
- Add session GUC **`spill_compression`** (`USERSET`, string values `'lz4'` [default], `'zstd'`, `'none'`; invalid values raise `22023 INVALID_PARAMETER_VALUE`).
- Keep existing boolean GUC **`enable_spill_compression`** synchronized with `SessionGucs::spill_compression` so all existing tests (`SET enable_spill_compression = off/on`) continue working unchanged:
  - `SET enable_spill_compression = off` sets `spill_compression = SpillCompressionCodec::NONE`.
  - `SET enable_spill_compression = on` sets `spill_compression = SpillCompressionCodec::LZ4` when currently `NONE` (preserving `ZSTD` if already `ZSTD`).
  - `SHOW enable_spill_compression` returns `"off"` iff `spill_compression == NONE`, else `"on"`.
  - `SHOW spill_compression` returns `"none"` / `"lz4"` / `"zstd"`.
- Remove the duplicate `bool enable_spill_compression` field from `ExecContext::QueryConfig` in favor of a single `SpillCompressionCodec spill_compression = SpillCompressionCodec::LZ4`.

#### `TempBlockManager` & `TempBlockStream` (`src/common/io/temp_block_manager.{hpp,cpp}`)
`TempBlockManager` is owned by `Database` (created in `Database::Open()` using `spill_dir = <data_dir>/tmp` after `CleanupStaleSpillFiles(spill_dir)` and destroyed strictly after `ResourceScheduler::Stop()`), exposed via `Database::temp_block_manager()`, `EngineServices::temp_block_manager`, and `DdlContext::temp_block_manager`. Standalone callers/unit tests may also construct a local `TempBlockManager(spill_dir)` directly.

1. **Unified Block Framing & Codec Engine** (internal to `temp_block_manager.cpp`):
   - On-disk frame header (`9 bytes`, backward-compatible layout with `SequentialSpillFile` + new `kFrameFlagZstd = 0x02`):
     `[codec_flag: uint8 (0=raw, 1=lz4, 2=zstd)][raw_len: uint32 LE][stored_len: uint32 LE][payload: stored_len bytes]`.
   - `LZ4` uses `LZ4_compress_default` / `LZ4_decompress_safe`; `ZSTD` uses `ZSTD_compress(..., /*level=*/1)` / `ZSTD_decompress`.
   - Automatic raw fallback: if `codec == NONE` or compressed size `>= raw_len`, writes raw bytes with `codec_flag = 0` (`stored_len == raw_len`).
   - Hard upper bound `kMaxFrameRawBytes = 256 MiB` guards against corrupted headers on decode.

2. **Pin/Unpin Block Store API (Ready for Wave 3c `Window` / Spillable Operators)**:
   ```cpp
   using TempBlockId = uint64_t;
   inline constexpr TempBlockId kInvalidTempBlockId = 0;

   struct TempBlockStats {
     uint64_t active_blocks = 0;
     uint64_t resident_blocks = 0;
     uint64_t pinned_blocks = 0;
     uint64_t resident_bytes = 0;
     uint64_t total_spilled_bytes_disk = 0;
     uint64_t total_spilled_bytes_raw = 0;
     uint64_t eviction_count = 0;
     uint64_t reload_count = 0;
     uint64_t active_stream_files = 0;
   };

   class PinnedBlockGuard {
    public:
     PinnedBlockGuard() = default;
     ~PinnedBlockGuard() noexcept;
     PinnedBlockGuard(PinnedBlockGuard&&) noexcept;
     PinnedBlockGuard& operator=(PinnedBlockGuard&&) noexcept;
     [[nodiscard]] std::span<const uint8_t> data() const noexcept;
     [[nodiscard]] TempBlockId id() const noexcept;
     void Reset() noexcept;
   };

   class TempBlockManager {
    public:
     explicit TempBlockManager(std::string spill_dir);
     ~TempBlockManager() noexcept;

     // Stores `raw_bytes` as a managed block permanently bound to `tracker`
     // (`tracker == nullptr` keeps the block resident untracked unless
     // explicitly evicted via `EvictBlock`). If `tracker != nullptr` and
     // `tracker->TryReserve(raw_bytes.size())` fails, evicts unpinned LRU
     // blocks belonging strictly to `tracker` first; if still unable to stay
     // resident, spills this block directly to disk (compressed with `codec`).
     //
     // Lifetime / TSan Contract: `MemoryTracker` is single-owner (non-atomic).
     // Eviction NEVER touches blocks belonging to another `MemoryTracker*`, and
     // callers MUST destroy all blocks bound to `tracker` (via `DestroyBlock`
     // or RAII `TempBlockHandle`) strictly before `~MemoryTracker()` runs.
     [[nodiscard]] Result<TempBlockId> CreateBlock(
         std::vector<uint8_t> raw_bytes, MemoryTracker* tracker,
         SpillCompressionCodec codec = SpillCompressionCodec::LZ4);

     // Pins `id` in RAM and returns a `PinnedBlockGuard` (billing resident
     // bytes against the block's bound `tracker`). If evicted, reloads and
     // decompresses from disk, first evicting unpinned LRU blocks owned by that
     // same `tracker` until `TryReserve(raw_len)` succeeds. Never evicts any
     // block with `pin_count > 0`; if `TryReserve` still fails after all
     // unpinned blocks owned by `tracker` are evicted (e.g. a single block or 2
     // simultaneously pinned blocks exceed tight `work_mem`), falls back to
     // unconditional `tracker->Reserve(raw_len)` (matching `WindowPageCache::
     // PinPage`), guaranteeing forward progress for `<= 2` simultaneous pins
     // without spurious `53200` on reload.
     [[nodiscard]] Result<PinnedBlockGuard> PinBlock(TempBlockId id);

     // Explicitly evicts an unpinned resident block to disk (releasing its
     // bound `MemoryTracker` reservation immediately).
     [[nodiscard]] Status EvictBlock(TempBlockId id);

     // Destroys a block (must have `pin_count == 0`), releasing resident RAM
     // on its bound `MemoryTracker` and unlinking/reclaiming its backing spill
     // storage.
     void DestroyBlock(TempBlockId id) noexcept;

     [[nodiscard]] TempBlockStats GetStats() const noexcept;
     [[nodiscard]] const std::string& spill_dir() const noexcept;
   };
   ```
   - **Builder's Call**: Exact backing file strategy for evicted pin/unpin blocks (per-block unlinked/managed `.spill` file vs per-`TempBlockManager` append-only segment file with offset/length metadata and unlink on last block destroy). Either must guarantee zero leaked FDs, zero orphaned `*.spill` files on destruction, and TSan-safe locking (mutex released during disk `pread`/`pwrite` and compression/decompression where practical, or per-block I/O serialization).

3. **Framed Record Stream (`TempBlockStream`) & Zero-Dual-Path Integration**:
   - `TempBlockStream` implements the exact sequential/range-readable framed record stream contract (`Configure(spill_dir, file_prefix, codec, TempBlockManager* mgr = nullptr)`, `AppendRecord`, `Flush`, `CurrentWriteOffset`, `NewReader`, `NewRangeReader`, `TotalDiskBytes`, `TotalUncompressedBytes`, `RecordCount`, `Reset`), updating `TempBlockManager`'s `active_stream_files` / `total_spilled_bytes_{disk,raw}` counters when `mgr != nullptr`.
   - `SequentialSpillFile` in `src/txn/spill_store.hpp` becomes a thin wrapper or type alias directly over `TempBlockStream` (adding `SpillCompressionCodec` overloads alongside existing `bool enable_compression` constructors so all 13 operators + `SpillPartitionSet` + `UpdatePlanBuffer` immediately use `TempBlockStream` with `LZ4` or `ZSTD` level 1 and zero duplicated framing code).
   - `SpillableRowStream` in `src/ddl/alter_table_executor.cpp` replaces its 280 lines of raw POSIX `::open`/`::write`/`::read`/`::lseek`/`::unlink` with `TempBlockStream` (packing `[pk_len: u32 LE][pk_key][encoded_row]` per record).
   - `CleanupStaleSpillFiles(spill_dir)` moves into `src/common/io/temp_block_manager.{hpp,cpp}` (re-exported in `src/txn/spill_store.hpp` so existing tests keep working).

#### Unified `XXH3_64bits` Hashing (`src/execution/tuple_data_collection.cpp`)
- Replace the hand-written `SplitMix64` primitives (`SplitMix64`, `MixU64`, `MixBytes`, `MixInt128`, `MixFloat8`, `MixInterval`, `MixUuid`, `MixJsonb`, `MixCompositeValue`) in `src/execution/tuple_data_collection.cpp` with `HashRawBytes64(ptr, len, seed)` from `src/common/hash_utils.hpp` (`XXH3_64bits_withSeed`).
- Specifically:
  - `MixBytes(seed, ptr, len)` computes `HashRawBytes64(ptr, len, seed)` directly in one SIMD pass (replacing the 8-byte `SplitMix64` loop).
  - `MixU64(seed, v)` mixes `v` via `HashRawBytes64(&v, sizeof(v), seed)` (canonicalizing `-0.0` to `+0.0` and NaN to a single canonical quiet-NaN bit pattern for `FLOAT4`/`FLOAT8`, and normalizing `NUMERIC` / `DECIMAL` / `JSONB` identically to today).
  - `MixNull(seed)` mixes a fixed null sentinel tag via `MixU64(seed, kNullHashTag)`.
  - Preserve **exact bit-for-bit hash equality** across all 5 `RowLayout` hash entry points (`HashChunkRowRange`, `HashVectorTuple`, `HashVectorTupleBatch`, `HashCompactRowRange`, `HashCompactRowCols`) and `MixCompositeValue`, verified by dedicated unit tests across every `TypeId` (including `NULL`, `-0.0`/`+0.0`, `NaN`, `DECIMAL`, `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`).

---

### 4.2 Split `ExecContext` & `DataChunk::DetachSharedBuffers()`

#### `ExecContext` Decomposition (`src/execution/exec_context.hpp`)
Replace the flat 30-field `ExecContext` with three explicit sub-structs composed inside `ExecContext`:

```cpp
// Non-owning DB and session service handles.
struct EngineServices {
  Catalog* catalog = nullptr;
  MemoryManager* memory_manager = nullptr;
  TempBlockManager* temp_block_manager = nullptr;
  ParallelExecutor* parallel_executor = nullptr;
  OlapAdmissionGate* olap_gate = nullptr;
  SessionRegistry* session_registry = nullptr;
  SessionActivity* activity = nullptr;
  SessionSequenceState* seq_state = nullptr;
};

// Immutable per-statement configuration and session snapshots.
// Self-contained value/shared_ptr fields (`timezone`, `search_path`,
// `spill_dir`) ensure safe copying into streaming portals and parallel worker
// tasks without dangling references if session GUCs change mid-portal.
struct QueryConfig {
  const std::vector<Value>* params = nullptr;
  Transaction* txn = nullptr;
  std::shared_ptr<const TimeZoneSpec> timezone;
  std::shared_ptr<const std::vector<std::string>> search_path;
  uint64_t lock_timeout_ms = 0;
  int64_t txn_start_pg_usecs = 0;
  int64_t stmt_start_pg_usecs = 0;
  uint64_t work_mem_bytes = kDefaultWorkMemBytes;
  std::string spill_dir;
  SpillCompressionCodec spill_compression = SpillCompressionCodec::LZ4;
  uint32_t max_parallel_workers = 0;
  bool enable_runtime_filter = true;
  bool enable_aqe = true;
  double min_parallel_rows = 4096.0;
  bool enable_hashjoin = true;
  bool enable_seqscan = true;
};

// Mutable per-scope / per-plan execution state.
struct QueryState {
  const std::vector<std::vector<Value>>* outer_rows = nullptr;
  std::shared_ptr<SubqueryExecCache> subquery_cache;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  std::shared_ptr<CteExecRegistry> cte_registry;
  std::shared_ptr<WorkTableRegistry> work_table_registry;
  std::shared_ptr<RuntimeFilterRegistry> runtime_filters;
  bool olap_slot_acquired = false;
  bool inside_olap_query = false;
  bool is_oltp_shielded = false;
};

struct ExecContext {
  EngineServices services;
  QueryConfig config;
  QueryState state;

  // Concise factory for parameterized unit tests replacing `ExecContext{&p}`.
  [[nodiscard]] static ExecContext WithParams(
      const std::vector<Value>* params) noexcept;

  [[nodiscard]] Status CheckCancelled() const noexcept {
    return (services.activity != nullptr) ? services.activity->CheckCancelled()
                                          : Status::Ok();
  }

  // Returns the active `const TimeZoneSpec*` (never null; defaults to UTC).
  [[nodiscard]] const TimeZoneSpec* TimeZone() const noexcept;

  // Returns an explicit zero-TLS `CatalogView` bound to `services.catalog`,
  // `config.txn`, and `config.search_path`.
  [[nodiscard]] rocksql::CatalogView CatalogView() const noexcept;

  // Returns `MemoryClass::OLTP_SHIELDED` or `MemoryClass::STANDARD`.
  [[nodiscard]] MemoryClass MemoryClassForQuery() const noexcept {
    return state.is_oltp_shielded ? MemoryClass::OLTP_SHIELDED
                                  : MemoryClass::STANDARD;
  }
};
```
- `ExecMemoryClass(const ExecContext* ctx)` delegates to `ctx->MemoryClassForQuery()`.
- `Session::BuildExecContext` populates all three sub-structs in one place (`config.timezone = config_.effective().timezone_spec`, `config.search_path = config_.effective().search_path_ptr` [immutable `shared_ptr<const std::vector<std::string>>` refreshed only when `search_path` changes], `config.spill_compression = config_.effective().spill_compression`, `services.temp_block_manager = db_->temp_block_manager()`).
- All 88 `src/` files and 19 `tests/` files update cleanly to `ctx->services.*`, `ctx->config.*`, `ctx->state.*` with **zero** legacy shadow fields.

#### `DataChunk::DetachSharedBuffers()` (`src/execution/data_chunk.{hpp,cpp}`, `src/execution/vector.{hpp,cpp}`)
- Add `void Vector::DetachSharedBuffer(size_t nrows)` and `void DataChunk::DetachSharedBuffers()`:
  - Fast path: if `!col.HasSharedBuffer()`, no-op (zero allocation).
  - `VectorType::CONSTANT`: deep-copies the single constant slot (including string/array/struct payload) into a fresh 1-slot `CONSTANT` buffer, preserving `CONSTANT` layout without expanding to `nrows`.
  - `VectorType::DICTIONARY`: flattens `[0, nrows)` via `col.Flatten(nrows)` (allocating a fresh uniquely-owned `FLAT` buffer and deep-copying nested `StringHeap`/`list_child`/`struct_children`).
  - `VectorType::FLAT`: allocates a fresh uniquely-owned `FLAT` vector of capacity `std::max<size_t>(nrows, 1)` and copies slots `[0, nrows)` via `CopySlotFrom` (deep-copying `StringHeap`, `list_child`, and `struct_children`).
  - Postcondition: after `chunk.DetachSharedBuffers()`, every column satisfies `!col.HasSharedBuffer()` and can be safely moved across threads (`ParallelExecutor` ready queues, `Pipeline` morsel handoffs) with zero `std::shared_ptr` refcount races or CoW aliasing.
- Replace the ad-hoc detach loop in `src/execution/pipeline.cpp:2602–2622` with a single `out_chunk.DetachSharedBuffers();` call.

---

### 4.3 Eliminate All 4 Session/Execution `thread_local` Clusters

#### Explicit TLS Boundary
- **Deleted completely (4 session/query clusters, 5 variables)**:
  1. `tls_catalog_viewer_txn` (`ScopedCatalogTxnView`) in `src/catalog/catalog.{hpp,cpp}`
  2. `tls_has_search_path`, `tls_search_path` (`ScopedSearchPath`) in `src/catalog/catalog.{hpp,cpp}`
  3. `g_thread_timezone` (`ScopedTimeZone`, `CurrentTimeZone()`) in `src/common/timezone.{hpp,cpp}`
  4. `tls_view_expand_state` (`ScopedViewExpandState`) in `src/binder/binder_internal.hpp`, `src/binder/bind_select.cpp`
- **Explicitly retained (thread-intrinsic / infrastructure TLS, NOT session state)**:
  - `g_in_parallel_worker` (`parallel_executor.cpp`)
  - `OlapAdmissionGate::depth` (`olap_admission_gate.hpp`)
  - `BlockingWaitHooks` `tls_hooks`/`tls_depth` (`blocking_wait_scope.cpp`)
  - `simdjson` reusable parser scratch `tls_parser`/`tls_padded` (`jsonb_utils.cpp`)
  - PRNG `rng`/`dist` (`math_functions.cpp`, `string_functions.cpp`)

#### (1) `CatalogReadContext` & `CatalogView` (`src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`)
```cpp
// Explicit per-call viewer context replacing `ScopedCatalogTxnView` and
// `ScopedSearchPath`.
//
// `search_path` defaults to `DefaultSearchPath()` (`{"$user", "public"}`) so
// omitted callers get standard PostgreSQL defaults while an explicitly empty
// `std::span<const std::string>{}` (e.g. `SET search_path = ''` or an empty
// `view->created_search_path`) unambiguously preserves PostgreSQL empty-path
// semantics (`current_schema() -> NULL`, unqualified `CREATE TABLE -> 3F000`).
struct CatalogReadContext {
  [[nodiscard]] static const std::vector<std::string>&
  DefaultSearchPath() noexcept;

  Transaction* txn = nullptr;
  std::span<const std::string> search_path = DefaultSearchPath();
};

// Lightweight, zero-allocation value handle binding a `Catalog*` to an
// explicit `(Transaction*, search_path)` view.
class CatalogView {
 public:
  CatalogView() = default;
  explicit CatalogView(
      const Catalog* catalog, Transaction* txn = nullptr,
      std::span<const std::string> search_path =
          CatalogReadContext::DefaultSearchPath()) noexcept;

  [[nodiscard]] const Catalog* catalog() const noexcept { return catalog_; }
  [[nodiscard]] Transaction* txn() const noexcept { return txn_; }
  [[nodiscard]] std::span<const std::string> search_path() const noexcept {
    return search_path_;
  }
  [[nodiscard]] CatalogReadContext read_ctx() const noexcept {
    return CatalogReadContext{txn_, search_path_};
  }
  [[nodiscard]] explicit operator bool() const noexcept {
    return catalog_ != nullptr;
  }

  // Returns a derived view sharing `catalog_` and `txn_` with an overridden
  // `search_path` (e.g. view expansion using `view->created_search_path`; an
  // empty span explicitly means zero user schemas).
  [[nodiscard]] CatalogView WithSearchPath(
      std::span<const std::string> override_path) const noexcept;

  // Forwarding read lookups delegating directly to `catalog_->*(..., read_ctx())`.
  // Covers all 37 read methods (`GetTable`, `GetTableById`, `ListTables`,
  // `ResolveRelation`, `ResolveTable`, `ResolveView`, `ResolveSequence`,
  // `ResolveIndex`, `ResolveCompositeType`, `ResolveEffectiveSearchPath`,
  // `ResolveCreationSchema`, `ListReferencingForeignKeys`, `GetTableStats`, ...).
};
```
- Add `Catalog::View(Transaction* txn = nullptr, std::span<const std::string> search_path = CatalogReadContext::DefaultSearchPath()) const noexcept -> CatalogView`.
- In `ExecContext::CatalogView()`: if `config.search_path == nullptr`, pass `CatalogReadContext::DefaultSearchPath()`; if non-null (including a pointer to an empty vector from `SET search_path = ''`), pass `*config.search_path` verbatim!
- Update all 37 read methods on `Catalog` to accept `CatalogReadContext ctx = {}` (trailing default so committed-only unit tests keep working cleanly, while production code accesses them through `CatalogView` or passes `ctx` explicitly).
- Update `Catalog::NextVal(seq_id, Transaction* txn = nullptr)`, `SetVal(seq_id, val, is_called = true, Transaction* txn = nullptr)`, `AllocateRowId(table_id, Transaction* txn = nullptr)`, `UpdateTableStats(stats, analyzed_at_mods = std::nullopt, force_bump_version = true, Transaction* txn = nullptr)`, and `GetTableStats(table_id, Transaction* txn = nullptr)` to take explicit `Transaction*` (eliminating the final 5 `ScopedCatalogTxnView::CurrentTxn()` calls in `catalog.cpp`).
- **Explicit propagation across layers**:
  - `Binder`: all static entry points (`Bind`, `BindWithParams`, `ResolveTypeRef`, `ValidateAndBuildAlterForeignKey`, `BindColumnDefaultExpr`, `ExtractDefaultSequenceRefs`, `BindTableCheckExpr`, `BindAlterColumnUsingExpr`, `BindFkCascadeExprs`) take `const CatalogView& catalog` (non-implicit, so every production caller is compile-time forced to pass the active `(txn, search_path)` view!).
  - `MetadataLockPlanner` (`src/server/metadata_lock_planner.{hpp,cpp}`): takes `const CatalogView&`.
  - `Optimizer` / `LogicalPlanner` / `CostModel` / `PlanCacheManager`: carry `CatalogView` (so uncommitted in-txn tables/views/indexes/stats are visible during planning & costing without TLS).
  - `DdlContext` (`src/ddl/ddl_context.hpp`): carries `std::span<const std::string> search_path` (alongside existing `Catalog*` + `Transaction*`) and exposes `DdlContext::catalog_view() const noexcept`.
  - `ExecContext::CatalogView()` and `PhysicalVirtualScan` -> `MaterializeVirtualTableRows(virtual_table, catalog_view, ...)` pass `CatalogView` explicitly so `pg_catalog` views observe transactional DDL RYOW with zero TLS.
  - `TxnStatementScope`: removes `ScopedCatalogTxnView`; uses `session_->ActiveCatalogView(txn)` directly before `AcquireStatementMdl`.
  - `Session`: removes all 11 `ScopedCatalogTxnView` and 7 `ScopedSearchPath` guards; adds `Session::MakeCatalogView(Transaction* txn) const noexcept`.

#### (2) Explicit `const TimeZoneSpec*` Propagation (`src/common/timezone.{hpp,cpp}`, `src/common/value.{hpp,cpp}`, `src/function/`, `src/execution/`, `src/server/`)
- Delete `ScopedTimeZone`, `CurrentTimeZone()`, and `g_thread_timezone` from `src/common/timezone.{hpp,cpp}`.
- Add `const TimeZoneSpec* tz = nullptr` (defaulting to `UtcTimeZone().get()` inside implementation when `tz == nullptr`) to:
  - `Value::CastTo(LogicalType target, const TimeZoneSpec* tz = nullptr) const`
  - `Value::ParseFromText(std::string_view text, LogicalType target_type, const TimeZoneSpec* tz = nullptr)`
  - `EvalCastVectorized(..., const TimeZoneSpec* tz)` (`src/execution/expr/vector_cast.{hpp,cpp}`)
- Thread `const TimeZoneSpec*` cleanly across every production consumer:
  - `src/common/value.cpp`: pass `tz` recursively through `CastTo` (`ARRAY`/`STRUCT`/`TEXT`/`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`), `ParseFromText`, `AddIntervalToTimestampTz`, `ParseTimestampTzRaw`, `FormatTimestampTzRaw`, `ToPgText`.
  - `src/function/datetime_functions.cpp` (10 sites), `string_functions.cpp`, `array_functions.cpp`, `jsonb_functions.cpp`: read `const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : UtcTimeZone().get()`.
  - `src/execution/expression_executor.cpp`, `vector_cast.cpp`, `subquery_executor.cpp`, `operators/hash_join.cpp`, `operators/window.cpp`: read `exec_ctx->TimeZone()`.
  - `src/server/wire/wire_codec.{hpp,cpp}` (`DecodeBindParams`) & `src/server/session_extended.cpp` (`BindWithDecoder` / `BindText`): pass `const TimeZoneSpec* tz` into `decode_fn(param_types, result_col_count, tz)` and `DecodeBindParams(..., tz)`, removing the `ScopedTimeZone` guard from `BindWithDecoder` and `Session`!
  - `src/optimizer/constant_folding.cpp`: already skips folding `TIMESTAMPTZ` casts (`L999–1010`), so remaining folded casts are TZ-independent (`tz = nullptr` -> UTC).
  - Non-execution formatters (`ast_format.cpp`, `explain.cpp`, `live_tables.cpp`, `selectivity_join_index.cpp`): pass `UtcTimeZone().get()` (or `exec_ctx->TimeZone()` where available).
- Delete all 9 `ScopedTimeZone` guards from `src/server/` and 2 from `parallel_executor.cpp`.

#### (3) `ViewExpandState*` on `BindContext` (`src/binder/`)
- Delete `ScopedViewExpandState` and `tls_view_expand_state` from `src/binder/binder_internal.hpp` and `src/binder/bind_select.cpp`.
- Add `ViewExpandState* view_expand_state = nullptr` to `BindContext` (propagated automatically to child `BindContext`s during subquery/CTE/view binding).
- During view expansion (`bind_select.cpp:467`), replace `ScopedSearchPath view_sp(view->created_search_path)` with `CatalogView view_catalog = catalog.WithSearchPath(view->created_search_path)` and pass `view_catalog` into the recursive `BindSelect(...)` call!

#### (4) Clean `ParallelExecutor` (`src/execution/parallel_executor.cpp`)
- Delete both TLS capture/restore blocks (`L237–247` in `SubmitAsync`, `L278–296` in `RunParallel`). Worker threads have zero session TLS setup or teardown overhead.

---

### 4.4 Pre-Bound FK Cascade Expressions & Zero `Parser`/`Binder` in `src/execution/`

#### Data Model (`src/binder/bound_stmt.hpp`)
Because `rocksql_catalog` sits below `parser` and `binder` in the CMake DAG (**A-G1**), pre-bound cascade expressions live in `binder/` and flow down the DML plan into `execution/`:

```cpp
// Pre-bound runtime expressions for one referencing child table that may be
// mutated by an FK referential action (`CASCADE`, `SET NULL`, `SET DEFAULT`).
struct FkCascadeTableExprs {
  // All `CHECK` constraints of this child table, bound against physical user
  // column slots `0..user_cols-1` (identical to `BoundInsert::check_constraints`).
  std::vector<BoundCheckConstraint> check_constraints;

  // Map from child column `col_id` -> pre-bound `DEFAULT` expression for any
  // FK column participating in an `ON DELETE/UPDATE SET DEFAULT` action.
  ankerl::unordered_dense::map<uint32_t, std::unique_ptr<BoundExpr>>
      col_defaults;
};

// Map from child `table_id` -> pre-bound cascade expressions, shared via
// `std::shared_ptr<const FkCascadeExprMap>` across logical/physical plans so
// plan cloning and plan-cache reuse are O(1) and thread-safe.
using FkCascadeExprMap =
    ankerl::unordered_dense::map<uint32_t, FkCascadeTableExprs>;
```

#### Transitive BFS Pre-Binding (`Binder::BindFkCascadeExprs` in `src/binder/bind_dml.cpp`)
```cpp
[[nodiscard]] static Result<std::shared_ptr<const FkCascadeExprMap>>
BindFkCascadeExprs(const TableCatalogEntry& target_table,
                   const CatalogView& catalog,
                   bool root_triggers_delete,
                   bool root_triggers_update);
```
- **BFS Closure Algorithm**:
  - Maintain a queue of `(parent_table_id, bool is_delete_event)` and two visited sets (`visited_delete`, `visited_update`) to terminate self-FKs and multi-table cycles cleanly.
  - Seed queue:
    - `BindInsert`: if `on_conflict` has `DO UPDATE`, push `(target_table.table_id, /*is_delete=*/false)`; otherwise return `nullptr` (zero overhead for plain `INSERT`!).
    - `BindUpdate`: push `(target_table.table_id, /*is_delete=*/false)`.
    - `BindDelete`: push `(target_table.table_id, /*is_delete=*/true)`.
  - For each popped `(parent_tid, is_delete)`:
    - Query `catalog.ListReferencingForeignKeys(parent_tid)`.
    - For each `(child_table, fk)`:
      - Pick `action = is_delete ? fk.on_delete : fk.on_update`.
      - If `action == CASCADE`:
        - If `is_delete`: child rows are deleted (no child `CHECK` or `SET DEFAULT`), enqueue `(child_table->table_id, /*is_delete=*/true)`.
        - If `!is_delete` (`ON UPDATE CASCADE`): child rows are updated -> pre-bind child's `check_constraints` (once per `child_table->table_id`) and enqueue `(child_table->table_id, /*is_delete=*/false)`.
      - If `action == SET_NULL`:
        - Child rows are updated -> pre-bind child's `check_constraints` (once per `child_table->table_id`) and enqueue `(child_table->table_id, /*is_delete=*/false)`.
      - If `action == SET_DEFAULT`:
        - Child rows are updated -> pre-bind child's `check_constraints` (once per `child_table->table_id`), pre-bind `BindColumnDefaultExpr` for every `col_id` in `fk.col_ids` that has `col.default_expr_sql.has_value()`, and enqueue `(child_table->table_id, /*is_delete=*/false)`.
      - If `action == NO_ACTION || RESTRICT`: no child mutation, do not enqueue.
  - Return `nullptr` when the map is empty (fast path for tables without cascading children).
- **Plan Propagation & Plan Cache Safety**:
  - Carry `std::shared_ptr<const FkCascadeExprMap> fk_cascade_exprs` on:
    - `BoundInsert`, `BoundUpdate`, `BoundDelete` (`src/binder/bound_stmt.hpp`)
    - `LogicalInsert`, `LogicalUpdate`, `LogicalDelete` (`src/planner/logical_plan.hpp`)
    - `PhysicalInsertPlan`, `PhysicalUpdatePlan`, `PhysicalDeletePlan` (`src/planner/physical_plan.hpp`)
    - `PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete` (`src/execution/operators/dml_operators.hpp`) -> `FkEnforcer` constructor (`FkEnforcer(txn, catalog, exec_ctx, fk_cascade_exprs)`).
  - **DDL Invalidation**: `PlanCacheManager` validates global `catalog->ddl_epoch()` on every lookup, so any `ALTER TABLE` modifying a child table's `CHECK` constraint, `DEFAULT` expression, or FK action bumps `ddl_epoch` and automatically invalidates cached parent DML plans.
  - **Execution (`src/execution/fk_enforcer.cpp`)**:
    - Delete `#include "parser/parser.hpp"` and `#include "binder/binder.hpp"`.
    - `ValidateChildChecks` looks up `child_table.table_id` in `fk_cascade_exprs_` and evaluates each pre-bound `BoundCheckConstraint::expr` directly via `ExpressionExecutor::Evaluate` (zero per-row parse/bind!).
    - `ApplyChildWaveUpdate` (`SET_DEFAULT`) looks up `col.col_id` in `fk_cascade_exprs_->at(child_table->table_id).col_defaults` and evaluates the pre-bound `BoundExpr` directly via `ExpressionExecutor::Evaluate` (falling back to `Value::Null()` when the column has no `DEFAULT` and is not an identity column, matching existing semantics).
    - If a child table with checks/defaults is unexpectedly missing from `fk_cascade_exprs_` (should never happen outside direct low-level operator unit tests), return `Status::Error(SqlState::INTERNAL_ERROR, "missing pre-bound FK cascade expression ...")` rather than silently skipping constraint validation.

---

### 4.5 Compile-Firewall Rules (`scripts/check_layer_deps.py`)

Add three permanent Wave 3a enforcement checks:
- **2m (`src/execution/` zero `Parser`/`Binder`)**: No file under `src/execution/` may include `parser/parser.hpp` or `binder/binder.hpp` (directly or transitively).
- **2n (Zero session `thread_local` regression)**:
  - Forbid `ScopedCatalogTxnView`, `ScopedSearchPath`, `ScopedTimeZone`, `ScopedViewExpandState`, and `CurrentTimeZone(` anywhere in `src/` and `tests/`.
  - Enforce an exact allowlist of `thread_local` declarations in `src/` (`parallel_executor.cpp`, `olap_admission_gate.hpp`, `blocking_wait_scope.cpp`, `jsonb_utils.cpp`, `math_functions.cpp`, `string_functions.cpp`) so no new ambient session TLS can sneak back in.
- **2o (Zero raw POSIX spill I/O outside spill modules)**:
  - Forbid raw POSIX file descriptor syscalls (`::open(`, `::lseek(`, `::pread(`, `::pwrite(`) under `src/ddl/` and `src/execution/` — all spilling must flow through `TempBlockManager` / `TempBlockStream` or `txn/spill_store.hpp`.

---

## 5. Verification Plan

1. **Compile-Firewall & Zero Warnings**:
   - `python3 scripts/check_layer_deps.py` passes with new checks **2m**, **2n**, **2o**.
   - Zero compiler/linker warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
2. **Targeted New & Updated Unit/Integration Tests**:
   - **`TempBlockManager` & `SpillCompressionCodec`**:
     - Unit tests in `tests/unit/temp_block_manager_test.cpp`: `CreateBlock`/`PinBlock`/`EvictBlock`/`DestroyBlock` lifecycle, automatic LRU eviction under tight `MemoryTracker` budget with `<= 2` simultaneous pins, round-trip parity under `NONE`, `LZ4`, and `ZSTD` level 1 (including incompressible data raw-fallback and oversized frames), `TempBlockStream` multi-range `NewRangeReader` parity, zero leaked FDs / zero orphaned `*.spill` files, and `SET spill_compression = 'zstd' | 'lz4' | 'none'` + `enable_spill_compression` GUC sync tests.
     - Verify `ALTER TABLE` PK-changing spill rewrite (`AlterTableExecutor`) runs cleanly on `TempBlockStream` under both `LZ4` and `ZSTD`.
   - **`XXH3_64bits` Hash Parity**:
     - Unit test verifying bit-for-bit equality across all 5 `RowLayout` hash methods (`HashChunkRowRange`, `HashVectorTuple`, `HashVectorTupleBatch`, `HashCompactRowRange`, `HashCompactRowCols`) and `MixCompositeValue` across all `TypeId`s (`NULL`, `-0.0`/`+0.0`, `NaN`, `DECIMAL`, `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`).
   - **`DataChunk::DetachSharedBuffers()`**:
     - Unit test verifying zero `HasSharedBuffer()` and data integrity after detaching aliased `FLAT`, `CONSTANT`, `DICTIONARY`, `TEXT` (`StringHeap`), `ARRAY`, and `STRUCT` vectors, plus TSan parallel execution verification.
   - **Zero Session TLS Concurrency**:
     - Multi-thread / concurrent session test executing interleaved queries with distinct `TimeZone`s, distinct `search_path`s, view expansions (`created_search_path`), and uncommitted transactional DDL RYOW (including `ParallelExecutor` parallel scans/joins/aggs and virtual `pg_catalog` scans) under TSan, proving zero cross-session bleed.
   - **Pre-Bound `FkEnforcer` Cascades**:
     - Integration tests covering multi-hop transitive cascades (`A -> ON DELETE CASCADE B -> ON DELETE SET DEFAULT C` with `CHECK` constraints, `A -> ON UPDATE CASCADE B -> ON UPDATE SET NULL C`, `INSERT ... ON CONFLICT DO UPDATE` triggering `ON UPDATE CASCADE`/`SET DEFAULT`, self-FK cycle termination, and `ALTER TABLE child ADD/DROP CHECK / SET DEFAULT` invalidating cached parent DML plans).
3. **Full Fresh Regression & Sanitizer Gate**:
   - `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS).
   - `ctest --preset default -L e2e --output-on-failure` (100% PASS — live PG wire E2E).
   - `ctest --preset asan-ubsan` on spill, DDL, FK, timezone, catalog/view, parallel execution, streaming, wire, and Phase 6 suites (0 errors).
   - `ctest --preset tsan` on concurrency, parallel execution, spill, FK, timezone/search_path, and Phase 6 suites (0 races).

---

## 6. Verification Summary

All commits landed cleanly on `main` (`29e17a6..1d91f8d`):
- `29e17a6` — Wave 3a design spec & TDD implementation plan
- `8e610de` — `TempBlockManager` (`src/common/io/temp_block_manager.{hpp,cpp}`) with `LZ4` default + GUC-selectable `Zstd level 1` / `none` (`spill_compression` / `enable_spill_compression`), `TempBlockStream`, and migration of `SpillableRowStream` (`AlterTableExecutor`) + `execution/spill_stream`
- `5e001d9` — Unified `RowLayout` hashing on `XXH3_64bits` + `DataChunk::DetachSharedBuffers()` / `Vector::DetachSharedBuffer()`
- `8e6e046` — Pre-bound transitive FK cascade expressions (`Binder::BindFkCascadeExprs` / `FkCascadeExprMap`) removing `Parser` & `Binder` from `src/execution/fk_enforcer.cpp`
- `f8e2a16` — Split `ExecContext` into `EngineServices`, `QueryConfig`, and `QueryState`
- `7afa10d` — Removed `TimeZone` (`ScopedTimeZone` / `CurrentTimeZone()` / `g_thread_timezone`) and view-expand (`ScopedViewExpandState` / `tls_view_expand_state`) `thread_local` globals
- `b6e305a` — Replaced catalog transaction overlay (`ScopedCatalogTxnView`) and `search_path` (`ScopedSearchPath`) TLS with explicit non-implicit `CatalogView` + `CatalogReadContext`
- `4421ce0` — Enforced compile-firewall rules **2m** (zero `Parser`/`Binder` in `src/execution/`), **2n** (zero session/query TLS + 6-file mechanical `thread_local` allowlist), and **2o** (zero raw POSIX `::open`/`::lseek`/`::pread`/`::pwrite` in `src/ddl/` and `src/execution/`) in `scripts/check_layer_deps.py`
- `741553d` — Adversarial whole-branch review fixes: concurrent `PinBlock` reload re-check preventing UAF & reservation double-counting, concurrent `EvictBlock` `disk_path` race & accurate spill stats accounting, pre-allocation frame header validation, zero-byte block eviction skip, recursive CTE `LIMIT`/`OFFSET` `view_expand_state` propagation, and `tests/` TLS firewall scanning
- `1d91f8d` — Fixed pre-existing `Session` vs `Database::reset()` destruction order caught by ASan in `tests/unit/phase5_4b_test.cpp`

### Observed Gate Results
| Gate | Command | Result |
| :--- | :--- | :--- |
| **Compile Firewall** | `python3 scripts/check_layer_deps.py` | **PASS** (150 headers / 162 TUs; all rules `2a`–`2o` green) |
| **Default Build** | `cmake --build --preset default -j8` | **PASS** (`0` warnings under `-Wall -Wextra -Wpedantic`) |
| **Default Non-E2E** | `ctest --preset default -LE e2e --output-on-failure -j4` | **874 / 874 PASS** (587 unit + 267 integration + 20 SLT) + `Phase54bTest` 13/13 re-verified on `1d91f8d` |
| **Live PG Wire E2E** | `ctest --preset default -L e2e --output-on-failure` | **1 / 1 PASS** (`e2e_pytest`) |
| **ASan + UBSan** | `cmake --build --preset asan-ubsan -j8` + targeted `ctest` | **300 / 300 PASS** (`0` warnings, `0` ASan/UBSan errors) |
| **TSan** | `cmake --build --preset tsan -j8` + targeted `ctest` | **206 / 206 PASS** (`0` warnings, `0` data races) |
