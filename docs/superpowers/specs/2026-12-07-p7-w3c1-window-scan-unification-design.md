# Phase 7 Wave 3c-1 Design Spec: Unified Paged `Window` Evaluator over `TempBlockManager` & Serial/Parallel `SeqScan`/`IndexScan` Kernel Unification

- **Date**: 2026-12-07
- **Status**: Completed
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R4-ops` (Collapse 5,100-LOC 3-engine `window.cpp` into 1 unified paged evaluator over `TempBlockManager`; unify serial & parallel scan kernels in `seq_scan.cpp` and `index_scan.cpp`), `R11-window` (Eliminate private `WindowPageCache`, `PinnedPageGuard`, `StreamingAggSlot`, and legacy `SequentialSpillFile` from `window*.cpp`; fix `TempBlockManager::RecordSpill` argument bug)
- **Predecessor**: [Wave 3b](2026-12-07-p7-w3b-pipeline-driver-zero-rtti-oom-closure-design.md) (`Completed`, `d6542ca`)
- **Successor**: Wave 3c-2 (`hash_join.cpp` & `hash_agg.cpp` modular split + `TempBlockManager` migration + legacy `spill_stream` retirement)

---

## 1. Intent & Why Now

With Wave 3a (`TempBlockManager`/`TempBlockStream`, split `ExecContext`, zero session TLS) and Wave 3b (single `PipelineDriver`, 5-TU `PipelineBuilder`, zero `dynamic_cast`, and OOM closure) complete, three of the largest execution operator files still carry heavy internal duplication (~3,500+ LOC of duplicated logic across 8,989 LOC):

1. **`src/execution/operators/window.cpp` (5,100 LOC) — Three Divergent Engines**:
   - Maintains **3 separate evaluation engines**: (a) an in-memory engine (`TupleDataCollection` + `WindowSegmentTree`), (b) a 2-pass spilled streaming engine (`StreamingAggSlot` + `SequentialSpillFile`), and (c) an out-of-core block-paged sliding engine (custom `WindowPageCache` + `PinnedPageGuard` + `PageSegmentTree` + `SequentialSpillFile`).
   - All 11 dedicated window functions + `AGGREGATE` are implemented **3 times**, `FindRangeOffsetBound` (5 SQL type families) and `ComputeFrameBounds` (`ROWS`/`RANGE`/`GROUPS`) are copy-pasted **2 times** (~925 LOC duplicated), and two near-identical bottom-up segment trees + five `RefGuard` wrappers coexist in one 5.1k-LOC translation unit.
   - Wave 3a recon also uncovered a real bug in `src/common/io/temp_block_manager.cpp:636, 955`: `tracker->RecordSpill(disk_bytes, static_cast<uint64_t>(raw_len))` omits the `runs = 1` second argument, accidentally recording `raw_len` as `spill_runs` and leaving `spilled_uncompressed_bytes` as `0`.
2. **`src/execution/operators/seq_scan.cpp` (1,362 LOC) — Duplicated Serial vs Parallel Scan Kernel**:
   - `PhysicalSeqScan` and `SeqScanWorkerSource` duplicate Runtime Filter resolution, `TimingGuard` self-timing, disjoint scan-vs-fused-filter telemetry flushing, `RocksPerfAccum` profile reporting, and the two-stage late-materialization (`RawRowArena` + `ExecuteTwoStageBatch` / `FinishSingleStageChunk`) batch loop (~260 LOC duplicated).
3. **`src/execution/operators/index_scan.cpp` (2,527 LOC) & `scan_operators.hpp` (1,061 LOC) — 2x–3x Duplicated Decode Kernels**:
   - The multi-key `MultiGet` point-lookup decode kernel (PK, covering unique index, non-covering unique index -> base-row `MultiGet`) is duplicated **3 times** across `BatchPointLookup` (BKA INLJ), `GetDataPointLookup` (serial), and `IndexScanWorkerSource::GetDataPointSlice` (parallel) (~280 LOC duplicated).
   - The range-scan decode kernel (non-covering batched PK `MultiGet`, PK direct, 0-col covering, covering `DecodeIndexEntry`) is duplicated **2 times** between `GetDataRangeScan` and `IndexScanWorkerSource::GetDataRangeMorsel` (~125 LOC duplicated).
   - Point-key encoding/dedup and Runtime Filter chunk filtering are duplicated across serial/parallel paths, and `struct ActiveRuntimeFilter` is copy-pasted **3 times** identically inside `scan_operators.hpp` (`PhysicalSeqScan`, `PhysicalIndexScan`, `PhysicalMultiIndexScan`).

Splitting Wave 3c into **Wave 3c-1** (`window` + `seq_scan` + `index_scan`, ~9.0k LOC) and **Wave 3c-2** (`hash_join` + `hash_agg`, ~8.7k LOC) keeps each wave tightly scoped for deep adversarial review and zero-regression sanitizer verification.

---

## 2. Goals, Non-Goals & Hard Invariants

### Goals
1. **Fix `TempBlockManager::RecordSpill` Bug**: Pass `/*runs=*/1` explicitly at both call sites in `src/common/io/temp_block_manager.cpp:636, 955` and assert accurate `spill_count()` + `spilled_uncompressed_bytes()` in `temp_block_manager_test.cpp`.
2. **Decouple `PhysicalWindowOperator` & Spill Telemetry Headers from `txn/spill_store.hpp`**:
   - Extract `PhysicalWindowOperator` into `src/execution/operators/window_operator.hpp` (depending ONLY on `common/io/temp_block_manager.hpp`, zero `txn/spill_store.hpp`), with `window_setop_operators.hpp` including `window_operator.hpp` for 100% caller compatibility.
   - Extract `ReportSpillTelemetry`, `SpillCompressionForExec`, and `TempBlockManagerForExec` into lightweight `src/execution/spill_telemetry.hpp` (zero `txn/spill_store.hpp`), included by `spill_partition_set.hpp` for zero churn in Wave 3c-2 operators.
3. **Collapse `window.cpp`'s 3 Engines into 1 Unified Paged Evaluator over `TempBlockManager`**:
   - Delete the separate in-memory engine, the 2-pass spilled streaming engine (`StreamingAggSlot`, `stream_*` state), the private `WindowPageCache` / `PinnedPageGuard`, the duplicate `WindowSegmentTree`, and all `SequentialSpillFile` / `txn/spill_store.hpp` usage from `window*.cpp`.
   - Split cleanly into `src/execution/operators/window_internal.hpp` (strictly private), `src/execution/operators/window_frame.cpp` (partition store over `TempBlockManager`, page segment tree, `RANGE` offset binary search, `ComputeFrameBounds`, `ApplyFrameExclude`), and `src/execution/operators/window.cpp` (ingestion, unified Pass 1 & Pass 2 evaluator, parallelism, lifecycle).
   - Preserve **zero serialization / zero disk I/O** for partitions that fit in RAM (resident `DataChunk` pages), **$O(N)$ fast paths** for whole-partition & monotonic-prefix aggregates inside the single evaluator, and **strict `TempBlockManager`-governed LRU eviction** when `ShouldSpill()` fires.
4. **Unify `seq_scan.cpp` Serial & Parallel Batch Kernels**:
   - Extract ONE shared `ActiveRuntimeFilter` struct + `ResolveActiveRuntimeFilters()` + `ApplyRuntimeFiltersToChunk()` helper in `scan_operators.hpp` / `seq_scan.cpp` reused across `seq_scan.cpp`, `index_scan.cpp`, and `multi_index_scan.cpp`.
   - Unify `PhysicalSeqScan::GetData` and `SeqScanWorkerSource::GetData` onto ONE `SeqScanBatchKernel` (serial = 1-iterator fetcher; parallel = Mode A `DynamicRangeQueue` or Mode B `shared_iter` mutex fetcher).
5. **Unify `index_scan.cpp` Point-Lookup & Range-Scan Decode Kernels**:
   - Unify the 3x duplicated multi-key point-lookup decode kernel into ONE `ExecuteMultiKeyPointBatch()`, the 2x duplicated range-scan decode kernel into ONE `ExecuteRangeScanBatch()`, and point-key encoding/dedup into ONE `BuildSortedPointKeys()`, while keeping the 1-key direct `txn_->Get()` OLTP fast path and adding `CheckCancelled()` with deterministic iterator teardown to range-scan loops.
6. **Enforce Compile-Firewall Rule `2s`** in `scripts/check_layer_deps.py`:
   - `execution/operators/window*.cpp` and `execution/operators/window_operator.hpp` have zero transitive `txn/spill_store.hpp` includes.
   - `execution/operators/window_internal.hpp` is strictly private to `execution/operators/window*.cpp`.

### Non-Goals
- Do **not** touch `hash_join.cpp`, `hash_agg.cpp`, `sort.cpp`, `distinct.cpp`, `set_op.cpp`, or `cte.cpp` (deferred to Wave 3c-2).
- Do **not** break public test/operator APIs:
  - `PhysicalWindowOperator::last_spilled_page_count()`, `last_spilled_max_page_rows()`, `peak_memory_bytes()`, `SupportsParallel()`, `RequiredSourcePartitionKeyCount()`, `NeedsWorkerLocalDrain()`, `CloneForWorker()`.
  - `PhysicalSeqScan::RawRowArena`, `CreateGlobalState(uint32_t, bool)`, `CreateWorkerSource(std::shared_ptr<SeqScanGlobalState>, uint32_t)`, `SeqScanGlobalState::short_circuited`, `PreferredBatchCapacity()`, `PreferCachedReads()`.
  - `PhysicalIndexScan::EvaluateSpecRanges`, `BuildCoalescedScanRanges`, `IsSinglePointLookupSpec`, `BatchPointLookup`, `ResetForResolvedRanges`, `SupportsParallel()` G1/G2 static gate, `PreferredBatchCapacity()`.
- Do **not** change SQL semantics, `EXPLAIN ANALYZE` format, or error SQLSTATEs (`2201G`, `22014`, `22013`).

### Hard Invariants to Preserve Verbatim
- **Wide-row 1-row page cutting (`phase5_5a_test.cpp:815-816`)**: `target_page_bytes = max(8 KiB, eff_wm / 8)`, `max_page_rows <= 1024`, `min = 1` row (no 64-row floor), yielding `last_spilled_page_count() == 30` and `last_spilled_max_page_rows() == 1` on 30 x 16 KiB rows under `work_mem = 64 KiB`.
- **Bounded spill peak RAM (`phase5_5a_test.cpp:1049-1053`)**: `spill_peak < inmem_peak / 2` on 4,000 rows (~1.2 MiB) with `SUM(val) ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING` + `LAG(val, 200, -999)` under `work_mem = 64 KiB` vs `64 MiB`.
- **Standalone null `TempBlockManager` fallback**: When `exec_ctx->services.temp_block_manager == nullptr` and `!spill_dir_.empty()`, `PhysicalWindowOperator` lazily creates ONE operator-owned `TempBlockManager(spill_dir_)` shared across `active_store_` and `emit_store_`.
- **Empty `spill_dir_` stays in-memory**: When `spill_dir_.empty()`, `WindowPartitionStore` never attempts disk eviction and keeps all pages resident cleanly in RAM.
- **Zero leaked memory & zero leftover `.spill` files**: `MemoryManager::CurrentBytes() == 0` and 0 `.spill` files on normal completion, early `LIMIT`, cancellation, or error.
- **Zero OLTP scan regression**: 1-row `WHERE pk = $1` keeps direct `Transaction::Get()` with zero `MultiGet` / `IndexScanGlobalState` allocation; small unfiltered `LIMIT <= 16` keeps tight `PreferredBatchCapacity()` and `kOltpScanReadOptions`.

---

## 3. Architectural Trade-Offs (Approach A vs Approach B)

| Criterion | Approach A: Full Clean-Slate Consolidation *(Chosen)* | Approach B: Conservative In-Place Helpers |
|---|---|---|
| **`window.cpp` (5,100L)** | **1 unified paged evaluator** over `TempBlockManager` (`WindowPartitionStore` with zero-copy resident fast path + `TempBlockManager` LRU eviction + $O(N)$ prefix/whole-part agg fast path); deletes `WindowPageCache`, `PinnedPageGuard`, `StreamingAggSlot`, `WindowSegmentTree`, and `SequentialSpillFile`; split into `window_operator.hpp` + `window_internal.hpp` + `window_frame.cpp` + `window.cpp` (~2,300L total) | Keep 2-pass streaming + paged engines separate; extract shared frame helpers only (~3,500L monolithic `window.cpp`) |
| **`seq_scan.cpp` + `index_scan.cpp`** | Unified `ActiveRuntimeFilter` + `ResolveActiveRuntimeFilters` + `ApplyRuntimeFiltersToChunk`; `SeqScanBatchKernel` unifying serial & Mode A/B; `ExecuteMultiKeyPointBatch` (3->1) + `ExecuteRangeScanBatch` (2->1) | File-local helper extractions only; keep 3x `ActiveRuntimeFilter` in `scan_operators.hpp` |
| **Firewall** | Fix `TempBlockManager::RecordSpill` + enforce Rule **2s** (`window*.cpp` / `window_operator.hpp` zero `txn/spill_store.hpp`, `window_internal.hpp` private) | Fix `RecordSpill` only |

**Decision**: User selected **Approach A**.

---

## 4. Detailed Technical Design

### 4.1 `TempBlockManager::RecordSpill` Bug Fix & `spill_telemetry.hpp`

1. **`src/common/io/temp_block_manager.cpp:636, 955`**:
   Replace `tracker->RecordSpill(disk_bytes, static_cast<uint64_t>(raw_len));` with:
   ```cpp
   tracker->RecordSpill(disk_bytes, /*runs=*/1, static_cast<uint64_t>(raw_len));
   ```
   Add explicit unit assertions on `tracker.spill_count()` and `tracker.spilled_uncompressed_bytes()` in `tests/unit/temp_block_manager_test.cpp`.
2. **`src/execution/spill_telemetry.hpp`**:
   Move the 3 small inline helpers (`ReportSpillTelemetry`, `SpillCompressionForExec`, `TempBlockManagerForExec`) out of `src/execution/spill_partition_set.hpp` into `src/execution/spill_telemetry.hpp` (including only `common/io/temp_block_manager.hpp`, `common/memory_manager.hpp`, `execution/exec_context.hpp`, and `execution/pipeline.hpp` — ZERO `txn/spill_store.hpp`). `spill_partition_set.hpp` includes `execution/spill_telemetry.hpp` so existing Wave 3c-2 callers keep compiling untouched.

---

### 4.2 Unified Paged `Window` Evaluator over `TempBlockManager`

#### Module Layout
```
src/execution/operators/
  window_operator.hpp         # Public PhysicalWindowOperator (ZERO txn/spill_store.hpp; included by window_setop_operators.hpp)
  window_setop_operators.hpp  # SetOpState/Sink/Source + `#include "execution/operators/window_operator.hpp"`
  window_internal.hpp         # Strictly private to window*.cpp (Rule 2s): WindowPartitionStore, WindowPageSegmentTree, ScopedAggState, frame helpers
  window_frame.cpp            # WindowPartitionStore (over TempBlockManager), WindowPageSegmentTree, FindRangeOffsetBound (all 5 SQL types), ComputeFrameBounds, ApplyFrameExclude
  window.cpp                  # PhysicalWindowOperator ingestion, Pass 1 PreparePartition, Pass 2 unified EmitNextBatch, CloneForWorker, Close
```

#### Member Destruction Order on `PhysicalWindowOperator` (`window_operator.hpp`)
To guarantee every `TempBlockHandle` and `WindowPageSegmentTree` releases memory against a live `TempBlockManager` and `MemoryTracker`:
1. `mutable MemoryTracker tracker_;` (declared FIRST -> destroyed LAST)
2. `std::unique_ptr<TempBlockManager> owned_tbm_;` (lazily created ONLY when `TempBlockManagerForExec(exec_ctx_) == nullptr && !spill_dir_.empty()`, destroyed strictly AFTER `active_store_` and `emit_store_`)
3. `std::unique_ptr<WindowPartitionStore> active_store_;`
4. `std::unique_ptr<WindowPartitionStore> emit_store_;`
5. `std::vector<std::unique_ptr<WindowPageSegmentTree>> page_seg_trees_;`
6. `std::vector<ScopedAggState> running_prefix_aggs_;`

Holding `active_store_` and `emit_store_` as `std::unique_ptr<WindowPartitionStore>` makes O(1) partition handoff a simple `std::swap(active_store_, emit_store_)` while sharing `PhysicalWindowOperator`'s single `owned_tbm_`!

#### `WindowPartitionStore` (`window_internal.hpp` + `window_frame.cpp`)

Replaces `active_tuples_`, `active_spill_file_`, `emit_tuples_`, `emit_win_tuples_`, `emit_spill_file_`, `emit_spill_reader_`, `WindowPageCache`, and `PinnedPageGuard`:

```cpp
struct WindowPageMeta {
  uint64_t start_row = 0;       // inclusive global partition row index
  uint32_t row_count = 0;       // 1 .. max_page_rows (<= 1024)
  uint64_t logical_bytes = 0;   // O(1) incremental logical payload bytes for re-slicing
  uint64_t first_peer_group = 0;
  uint64_t last_peer_group = 0;

  // Single-column non-NULL RANGE fence metadata (valid iff non_null_end > non_null_begin).
  uint64_t non_null_begin = 0;
  uint64_t non_null_end = 0;
  Value first_non_null_range_val;
  Value last_non_null_range_val;

  // Exactly one backing is populated once sealed:
  //   - In-memory fast path: `resident_chunk` holds decoded rows directly
  //     (zero serialization, zero disk I/O), tracked via `resident_tracked_bytes`.
  //   - Spilled path: `block` owns a `TempBlockHandle` managed by `TempBlockManager`
  //     (LRU eviction + LZ4/Zstd compression governed by `tracker_`).
  std::optional<DataChunk> resident_chunk;
  uint64_t resident_tracked_bytes = 0;
  TempBlockHandle block;
};

class WindowPartitionStore {
 public:
  enum class PinSlot : uint8_t { PRIMARY = 0, AUX = 1 };

  // Invoked strictly BEFORE `slots_[AUX]` is cleared or overwritten so Pass 2
  // consumers (`aux_order_vecs`, `aux_arg0_vec`, `aux_arg_vecs`, `aux_filter_vec`)
  // drop any shallow `VectorBuffer` references and invalidate cached page IDs.
  using AuxSwitchHook = std::function<void()>;

  WindowPartitionStore(const std::vector<LogicalType>& child_types,
                       const RowLayout& child_layout,
                       MemoryTracker* tracker,
                       const ExecContext* exec_ctx,
                       const std::string& spill_dir,
                       std::function<TempBlockManager*()> tbm_resolver);
  ~WindowPartitionStore() noexcept;

  void SetAuxSwitchHook(AuxSwitchHook hook) noexcept;
  void BeginPartition(uint64_t target_page_bytes, uint32_t max_page_rows);
  [[nodiscard]] Status AppendRow(const DataChunk& input, size_t row_idx);
  [[nodiscard]] Status FinishIngestion();

  [[nodiscard]] Result<const DataChunk*> LoadPage(uint32_t page_idx,
                                                  PinSlot slot);
  [[nodiscard]] uint32_t PageIndexForRow(uint64_t g_row) const noexcept;
  void Reset() noexcept;
  ...
};
```

#### Critical `WindowPartitionStore` Invariants
1. **O(1) Incremental Page-Cutting (Zero $O(R^2)$ Scan, Zero Empty-Chunk Trap)**:
   - Never call `EstimateChunkMemoryBytes(active_chunk_)` per row (which charges full allocated `cap * slot_size` and loops `0..R-1`).
   - Instead, maintain an $O(1)$ incremental `active_row_bytes_` counter per `AppendRow`:
     `active_row_bytes_ += child_layout_->fixed_row_size() + EstimateChunkSlicePayloadBytes(input, row_idx, 1);`
   - Seal `active_chunk_` whenever `active_chunk_.size() >= max_page_rows_` OR (`active_chunk_.size() >= 1 && active_row_bytes_ >= target_page_bytes_`).
   - Compute `init_cap` from per-row fixed column slot width:
     - When `eff_wm == 0 || eff_wm > 256 KiB`: `init_cap = max_page_rows_` (up to `1024` — or `256` when any genuine sliding-frame aggregate exists so `WindowPageSegmentTree` stays fast on multi-thousand-row in-memory sliding frames).
     - When `0 < eff_wm <= 256 KiB`: `init_cap = std::clamp<size_t>(target_page_bytes / std::max<size_t>(1, fixed_slot_bytes_per_row), 16, max_page_rows_)` so narrow `INT4` tables still form healthy multi-row pages while wide multi-column `TEXT` schemas avoid oversized fixed chunk allocations.
   - Reconcile `active_tracked_bytes_` against `tracker_` only when sealing a page (and every 64 rows during ingestion for wide strings), keeping ingestion strictly $O(R)$.
2. **Spill Transition (`TransitionToSpilled`) — Zero Double-Bill & Dynamic `eff_wm` Re-Slicing**:
   - Triggered ONLY when `!spill_dir_.empty()` and `tracker_->ShouldSpill()` fires during ingestion.
   - Recomputes `target_page_bytes_ = std::max<uint64_t>(8192u, tracker_->EffectiveWorkMemBytes() / 8u)` so cooperative arbitration shrinkage mid-partition is respected.
   - For every previously sealed resident page `p` (splitting `p` into sub-pages if `p.logical_bytes > target_page_bytes_` and `p.row_count > 1`):
     1. Serialize sub-page rows (`[uint32_t row_len][row_bytes]...`) into local `std::vector<uint8_t> block_buf`.
     2. **FIRST** destroy `p.resident_chunk` and `tracker_->Release(p.resident_tracked_bytes)` (zero double-bill spike!).
     3. **THEN** call `tbm->CreateBlock(std::move(block_buf), tracker_, codec)` (which reserves against `tracker_` and automatically evicts older unpinned blocks belonging to `tracker_` to disk when `TryReserve` fails!).
     4. If `tracker_->ShouldSpill()` is still true after `CreateBlock`, explicitly call `tbm->EvictBlock(handle.id())`.
   - Once `spilled_ == true`, every newly sealed page goes directly through `Serialize -> Reset active_chunk & Release active_tracked_bytes_ -> tbm->CreateBlock`.
   - At `FinishIngestion()`: if `spilled_ == true && tracker_->spilled_bytes() == 0 && !pages_.empty()`, call `tbm->EvictBlock(pages_[0].block.id())` so `spill=` telemetry is always consistent when spill mode was entered.
3. **`LoadPage(page_idx, slot)` — Zero-Copy Resident Path, Same-Page Hit & `AUX` Switch Safety**:
   - If `!pages_[page_idx].block` (in-memory resident fast path): return `&*pages_[page_idx].resident_chunk` directly in O(1) with zero lock and zero copy.
   - Same-page cross-slot hit:
     - `LoadPage(p, AUX)`: if `slots_[PRIMARY].valid && slots_[PRIMARY].page_idx == p`, return `&slots_[PRIMARY].chunk` directly without touching `AUX` or `TempBlockManager`!
     - `LoadPage(p, PRIMARY)`: if `slots_[AUX].valid && slots_[AUX].page_idx == p`, invoke `aux_switch_hook_()`, move `slots_[AUX]` into `slots_[PRIMARY]`, and return `&slots_[PRIMARY].chunk` with zero I/O!
   - On miss for `slot`:
     1. If `slot == AUX && aux_switch_hook_`, invoke `aux_switch_hook_()` so all `AUX` `Vector` refs are released BEFORE `slots_[AUX]` is cleared!
     2. Call `ReleaseSlot(slot)` **BEFORE** calling `tbm->PinBlock(id)` (eliminating overlap between old decoded chunk and incoming TBM raw block reservation).
     3. Pin TBM block, initialize `slots_[slot].chunk` with exact capacity `meta.row_count` (NOT `kStandardVectorSize`), deserialize via `child_layout_->DeserializeRowToChunk(...)`, release `PinnedBlockGuard` immediately, and bill `EstimateChunkMemoryBytes(slots_[slot].chunk)` to `tracker_`.

#### Unified Pass 1 & Pass 2 Evaluator (`window_frame.cpp` & `window.cpp`)

1. **Unified `ScopedAggState`** (`window_internal.hpp`):
   - Single 64-byte-aligned RAII aggregate state wrapper (replaces both `ScopedAggState` and `StreamingAggSlot`).
2. **Unified `WindowPageSegmentTree`** (`window_frame.cpp`):
   - Single bottom-up power-of-2 left-to-right segment tree over pages `0 .. P-1` (replaces both `WindowSegmentTree` and `PageSegmentTree`).
   - Built ONLY for genuine sliding-frame `AGGREGATE` windows where `agg_func->combine != nullptr` (explicitly **skipped** for whole-partition `NO_OTHERS` frames and monotonic-prefix `UNBOUNDED PRECEDING .. CURRENT ROW` `NO_OTHERS` frames, preserving the shared `25% * eff_wm` summary budget for sliding windows!).
   - When `eff_wm == 0` (unlimited `work_mem`), uses a generous `64 MiB` summary budget instead of clamping down to `16 KiB`.
3. **Unified `FindRangeOffsetBound`, `ComputeFrameBounds`, `ApplyFrameExclude`** (`window_frame.cpp`):
   - Single implementation of all 5 SQL `RANGE` offset type families (`FLOAT8` NaN > +Inf total order & `+-Inf` clamping, `INT4`/`INT8`/`NUMERIC` scaled `Int128` + `long double` fallback, `DATE +/- INT|INTERVAL`, `TIMESTAMP|TIMESTAMPTZ +/- INTERVAL`, `INTERVAL +/- INTERVAL`, strict NULL isolation).
   - Preserves verbatim: `INT4` + `INT8` `ROWS`/`GROUPS` offsets, `ValidateRangeOffsetValue` strictly BEFORE NULL-order-key early return (`22013` even on NULL order keys), and all 4 `EXCLUDE` modes (`NO_OTHERS`, `CURRENT_ROW`, `GROUP`, `TIES`).
   - Uses a lightweight `PageOrderReader` callback wired into `WindowPartitionStore::LoadPage(p, AUX)` (honoring `aux_switch_hook_`).
4. **Unified Pass 1 (`PreparePartitionForEmit`)** (`window.cpp`):
   - Calls `emit_store_->FinishIngestion()`. If `emit_store_->spilled()`, records `last_spilled_page_count_` and `last_spilled_max_page_rows_`, and calls `ReportTelemetry()`.
   - Performs ONE sequential scan over `p = 0 .. P-1` via `LoadPage(p, PRIMARY)`:
     - Evaluates `order_by_` keys to populate `first_peer_group`, `last_peer_group`, `crossing_peer_bounds_` ($O(P)$ max), `emit_total_peer_groups_`, and single-column `RANGE` non-NULL fences (`non_null_begin/end`, `first/last_non_null_range_val`).
     - Classifies each `AGGREGATE` window `w` into one of 3 strategies:
       - `WHOLE_PARTITION`: `NO_OTHERS` with `UNBOUNDED PRECEDING .. UNBOUNDED FOLLOWING` (OR empty `order_by_` with `RANGE`/`GROUPS` `UNBOUNDED PRECEDING .. CURRENT ROW` and `NO_OTHERS`). Folded in Pass 1 -> stored in `whole_part_values_[w]` (O(1) lookup in Pass 2!).
       - `MONOTONIC_PREFIX`: `NO_OTHERS` with `UNBOUNDED PRECEDING .. CURRENT ROW` (`ROWS`, or non-empty `order_by_` `RANGE`/`GROUPS`). Initialized once with `running_prefix_aggs_[w]` and `running_prefix_cursor_[w] = 0`.
       - `SLIDING_FRAME`: all other `AGGREGATE` frames. Builds `page_seg_trees_[w]` leaf `p` in Pass 1 (if `combine != nullptr` and within budget).
5. **Unified Pass 2 (`EmitNextOutputBatch`)** (`window.cpp`):
   - Emits one page `cur_p = emit_page_idx_++` per `Execute`/`Drain` call (calling `CheckCancelled()` per page and every 256 rows).
   - Loads `cur_p` into `PinSlot::PRIMARY`, copies child columns `0 .. child_cols - 1` into `output`, and builds local per-row peer spans (`local_peer_start[r]`, `local_peer_end[r]`, `local_peer_group[r]`) in O(`page_rows`) using `crossing_peer_bounds_`.
   - Registers `emit_store_->SetAuxSwitchHook(...)` to release and invalidate all `AUX`-bound scratch vectors (`aux_order_vecs`, `aux_arg0_vec`, `aux_arg_vecs`, `aux_filter_vec`) strictly before `slots_[AUX]` switches pages.
   - Evaluates each window `w = 0 .. K-1` (**EXACTLY ONE implementation per window function**):
     - `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `PERCENT_RANK`, `CUME_DIST`, `NTILE` (`2201G` on `<= 0`).
     - `LAG`, `LEAD` (NULL offset always returns `NULL` even when default `args[2]` is present; fetches `cur_p` directly or `LoadPage(target_p, AUX)`).
     - `FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE` (`22014` on `<= 0`) via unified `ComputeFrameBounds` + `ApplyFrameExclude`.
     - `AGGREGATE` (preserving `COUNT(*)` with `args.empty()` + `FILTER (WHERE ...)`):
       - `WHOLE_PARTITION`: O(1) constant fill from `whole_part_values_[w]`.
       - `MONOTONIC_PREFIX`: advances `running_prefix_cursor_[w]` strictly monotonically up to `hi` (`r + 1` for `ROWS`, `peer_end` for `RANGE`/`GROUPS`) across `cur_p` (`PRIMARY`) and subsequent pages (`AUX`, using dedicated `aux_arg_exec`/`aux_filter_exec` without clobbering `PRIMARY` vectors), caching `(last_finalized_hi, last_finalized_val)` so multi-row peer groups call `finalize()` once per distinct `hi` ($O(N)$ total!).
       - `SLIDING_FRAME`: calls unified `ComputeFrameBounds` + `ApplyFrameExclude`, queries `page_seg_trees_[w]` over interior complete pages `[first_full_p .. last_full_p]`, and folds at most 2 partial edge slices via `FoldPageSlice`.
   - When `emit_page_idx_ == emit_store_->page_count()`: calls `ReportTelemetry()` and `ResetEmitState()` cleanly.

---

### 4.3 Shared Scan RuntimeFilter Helpers & `seq_scan.cpp` Unification

#### 1. Deduplicated `ActiveRuntimeFilter` & Helpers (`scan_operators.hpp` + `seq_scan.cpp`)
- Move `struct ActiveRuntimeFilter` ONCE to top-level `namespace rocksql` in `src/execution/operators/scan_operators.hpp` (keeping `using ActiveRuntimeFilter = rocksql::ActiveRuntimeFilter;` inside `PhysicalSeqScan`, `PhysicalIndexScan`, `PhysicalMultiIndexScan` for zero caller churn).
- Declare two shared helpers under `namespace rocksql::scan_detail` in `scan_operators.hpp` (implemented in `seq_scan.cpp`):
  ```cpp
  // Resolves `rf_probes` against `exec_ctx->state.runtime_filters`, validating
  // every `probe_col_idx` / `probe_col_indices` against `output_col_count`.
  // Returns `true` iff any active filter is `AlwaysFalse` (caller short-circuits).
  [[nodiscard]] bool ResolveActiveRuntimeFilters(
      std::span<const RuntimeFilterProbeSpec> rf_probes,
      size_t output_col_count, const ExecContext* exec_ctx,
      std::vector<ActiveRuntimeFilter>* out_active_rfs);

  // Applies all active single-column and composite RFs to `chunk` in-place.
  // Accumulates filtered row count into `*out_filtered_rows` (if non-null) so
  // parallel workers stay lock-free and flush once in `Close()`.
  // Returns `true` iff `chunk->size() > 0` after filtering; resets `chunk` and
  // returns `false` when 100% of rows were eliminated.
  [[nodiscard]] bool ApplyRuntimeFiltersToChunk(
      std::span<const ActiveRuntimeFilter> active_rfs, DataChunk* chunk,
      std::string* jsonb_scratch, uint64_t* out_filtered_rows = nullptr);
  ```
- Reused across `seq_scan.cpp`, `index_scan.cpp`, and `multi_index_scan.cpp`.

#### 2. Unified `SeqScanBatchKernel` (`src/execution/operators/seq_scan.cpp`)
- File-private class unifying `PhysicalSeqScan::GetData()` and `SeqScanWorkerSource::GetData()`:
  - **Shared immutable config (`SeqScanKernelConfig`)**: `table`, `projected_col_indices`, `full_schema_types`, `early_targets`, `late_targets`, `use_two_stage`, `active_rfs`, `pushed_filter`, `exec_ctx`, `telemetry`, `plan_node`, `filter_plan_node`.
  - **Per-execution mutable state**: `filter_exec_`, `filter_sel_`, `raw_arena_`, `rf_jsonb_scratch_`, `perf_accum_`, `local_scan_rows_`, `local_scan_ms_`, `local_filter_rows_`, `local_filter_ms_`, `local_rf_filtered_rows_`, `telemetry_flushed_`.
  - **Unified `RunBatch(size_t batch_cap, DataChunk* chunk, RowBatchFetcher& fetcher)`**:
    - Preserves `ScanTimingGuard` (around fused `pushed_filter` timing) and `ScopedRocksPerfGuard` (when `telemetry != nullptr`).
    - `fetcher.FetchBatch(chunk, &raw_arena_, early_targets, use_two_stage, batch_cap)` returns `Result<FetchedRowBatch>` (`{size_t row_count; bool early_already_decoded; bool exhausted;}`):
      - **Serial fetcher (`PhysicalSeqScan`)** & **Parallel Mode A fetcher (`SeqScanWorkerSource`)**: decode `early_targets` (or all projected cols) inline from `iter->Value()` before `Next()` and append raw bytes to `raw_arena_` when `use_two_stage == true` -> returns `early_already_decoded = true`.
      - **Parallel Mode B fetcher (`SeqScanWorkerSource`)**: copies up to `batch_cap` raw values from `shared_iter` under `iter_mu` into `raw_arena_` -> returns `early_already_decoded = false`, so `SeqScanBatchKernel` decodes `early_targets` (or all projected cols) lock-free OUTSIDE `iter_mu`!
    - Calls `ExecuteTwoStageBatch` (when `use_two_stage`) or `FinishSingleStageChunk` (when `!use_two_stage`), accumulating `local_rf_filtered_rows_` lock-free.
  - **Preserves `ReleaseBuffers()` vs `FlushAndClose()` separation**: on error/cancel inside `GetData`, releases iterators & `raw_arena_` without setting `telemetry_flushed_ = true` before `ScanTimingGuard` destructs, so the final call's timing is still flushed once in `Close()` via `AddStatsBatch()` + `AddRfFilteredRows()` + `AddProfileStats()`.
- Keeps `PhysicalSeqScan::RawRowArena`, `CreateGlobalState(uint32_t, bool)`, `CreateWorkerSource(std::shared_ptr<SeqScanGlobalState>, uint32_t)`, and `SeqScanGlobalState::short_circuited` public in `scan_operators.hpp`.

---

### 4.4 `index_scan.cpp` Point-Lookup & Range-Scan Kernel Unification

Extract 4 focused internal helpers inside `src/execution/operators/index_scan.cpp` (preserving 100% of external APIs used by `multi_index_scan.cpp` and `index_nested_loop_join.cpp` and keeping the OLTP 1-key direct `Transaction::Get()` fast path zero-overhead):

1. **`BuildSortedPointKeys(...)`**:
   - Encodes `ResolvedRange` point lookups into sorted, deduplicated encoded keys (with optional `reverse_for_backward` flag for serial `BACKWARD` scans). Replaces duplicated key encoding in `InitPointLookups()` (L1047–1100) and `CreateGlobalSourceState()` Branch A (L2363–2403).
2. **`ExecuteMultiKeyPointBatch(...)`**:
   - Unified multi-key `Transaction::MultiGet` + decode kernel shared by **all 3 sites**:
     - `PhysicalIndexScan::BatchPointLookup` (BKA INLJ),
     - `PhysicalIndexScan::GetDataPointLookup` (serial `slice_len > 1`),
     - `IndexScanWorkerSource::GetDataPointSlice` (parallel `POINT_MULTI_GET`).
   - Exact contract: takes `size_t* io_row_count` (supporting multi-slice accumulation into one `DataChunk` without assuming offset 0), optional `std::vector<uint32_t>* out_key_to_output_row` (populated with `kNoMatch` or output row index for BKA INLJ, including the `hit_unique_indices` map in the 2-hop non-covering secondary branch), and optional `RocksPerfAccum* perf_accum`.
   - Serial `GetDataPointLookup` keeps its dedicated `slice_len == 1` direct `txn_->Get()` OLTP fast path strictly before calling `ExecuteMultiKeyPointBatch`!
3. **`ExecuteRangeScanBatch(...)`**:
   - Unified range-scan decode kernel shared by **both** serial `GetDataRangeScan` and parallel `IndexScanWorkerSource::GetDataRangeMorsel`.
   - Runs the `while (true)` RF retry loop internally (so 100%-filtered chunks never leak out as empty `HAVE_MORE_OUTPUT`), checks `exec_ctx->CheckCancelled()` (invoking `on_cancelled()` to reset `iter_` and call `MarkWorkerInactive(worker_id_)` before returning `QUERY_CANCELED`), and takes:
     - `ensure_valid_iter() -> Result<TxnIterator*>` (serial `AdvanceToNextValidRange` vs parallel `EnsureMorselIterValid` with `ActiveIterInBounds()` check for shrunk `local_end_`),
     - `on_batch_keys_collected()` hook invoked right after collecting `batch_pk_keys_` and **BEFORE** the non-covering base-table `MultiGet` (preserving parallel `MaybeSplitActive` work-stealing overlap with I/O!),
     - `out_filtered_rows` pointer (serial flushes to `telemetry_->AddRfFilteredRows`; parallel accumulates lock-free into `local_rf_filtered_rows_`).
4. **`FlushIndexScanProfile(...)`**:
   - Shared `RocksPerfAccum` + `local_rf_filtered_rows_` flush invoked in both `PhysicalIndexScan::Close()` and `IndexScanWorkerSource::Close()`.

---

### 4.5 Compile-Firewall Rule `2s` (`scripts/check_layer_deps.py`)

Add permanent Wave 3c-1 invariant **2s** to `scripts/check_layer_deps.py`:
- **`execution/operators/window_internal.hpp` privacy**: Only `execution/operators/window*.cpp` may include `execution/operators/window_internal.hpp`.
- **Window `TempBlockManager`-only spill**: Neither `execution/operators/window_operator.hpp` nor any `execution/operators/window*.cpp` file may transitively include `txn/spill_store.hpp` (confirming legacy `SequentialSpillFile` cannot creep back into `window`).

---

## 5. Verification Plan

1. **Compile-Firewall & Zero Warnings**:
   - `python3 scripts/check_layer_deps.py` passes with new rule **2s**.
   - Zero warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
2. **Targeted New & Existing Tests**:
   - **`TempBlockManager::RecordSpill` fix**: Unit assertions in `tests/unit/temp_block_manager_test.cpp` verifying `tracker.spill_count() == 1` and `tracker.spilled_uncompressed_bytes() == raw_len` on eviction.
   - **Unified `Window` Evaluator**:
     - All existing window unit/integration/E2E suites (`Phase55aTest`, `Phase55aIntegrationTest`, `WindowTest`, `Phase54a*`, `Phase6_3*`) pass verbatim, including exact `last_spilled_page_count() == 30`, `last_spilled_max_page_rows() == 1`, `spill_peak < inmem_peak / 2`, `spill=` / `raw=` telemetry, and `0` leftover `.spill` files.
     - Add focused regression unit test verifying: (a) monotonic-prefix running sum (`SUM(v) OVER (ORDER BY id)`) + multi-page crossing peer group `RANGE` prefix under both in-memory and spilled `work_mem = 64kB` produces bit-exact results with `CurrentBytes() == 0`, (b) `spill_dir.empty()` stays cleanly in memory without error, and (c) parallel partition-aligned `SortSource -> Window` with `TempBlockManager` spill + early `LIMIT` cleans up all blocks cleanly.
   - **Unified `SeqScan` & `IndexScan` Kernels**:
     - All existing scan, late-materialization, BKA INLJ, prefix bloom, backward scan, MultiIndexScan, RF pushdown, and parallel dynamic split suites (`Phase51b*`, `Phase54a*`, `Phase54b*`, `Phase6_2*`, `ParallelRuntimeFilterTest`, `IndexScanTest`, `ReverseScanTest`) pass with exact serial/parallel parity and zero OLTP regressions.
     - Add focused unit test verifying cancellation during `PhysicalIndexScan` range scan closes iterator cleanly and returns `QUERY_CANCELED`.
3. **Full Fresh Regression & Sanitizer Gate**:
   - `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS).
   - `ctest --preset default -L e2e --output-on-failure` (100% PASS).
   - `ctest --preset asan-ubsan` on window, scan, index_scan, multi_index_scan, inlj, temp_block_manager, spill, and Phase 5/6 suites (0 errors).
   - `ctest --preset tsan` on parallel window, parallel seq/index scan, runtime filter, DAG, and Phase 5/6 suites (0 data races).

---

## 6. Verification Summary

All implementation, adversarial whole-branch review, and fresh verification gates passed after final code commit `55fe7b5`:

- **Commits**:
  - `24c19a8` — `fix(io): pass explicit run count to TempBlockManager RecordSpill and extract spill_telemetry.hpp`
  - `69c7e9f` — `refactor(execution): unify window operator into single paged evaluator over TempBlockManager`
  - `cece3bf` — `refactor(execution): unify SeqScan serial/parallel batch kernel and shared scan RuntimeFilter helpers`
  - `2d5ca52` — `fix(execution): scope SeqScan lazy ScanRange inside perf and timing guards`
  - `4a6e246` — `refactor(execution): unify IndexScan point-lookup and range-scan decode kernels`
  - `0752b5a` — `chore(scripts): enforce window TempBlockManager isolation and internal header privacy`
  - `55fe7b5` — `refactor(execution): drop unused window page field and clamp worker scan batch caps`
- **Net Footprint**: 17 files changed, `+4,653 / -6,001` LOC (net `-1,348` LOC including `+252` lines of new regression tests and `+42` lines of compile-firewall Rule `2s`; `window.cpp` collapsed from `5,100` -> `1,791` LOC with `window_frame.cpp` `1,517` LOC, private `window_internal.hpp` `421` LOC, and public `window_operator.hpp` `236` LOC; `index_scan.cpp` `2,527` -> `2,280` LOC; `multi_index_scan.cpp` `661` -> `600` LOC).
- **Compile-Firewall Gate**: `python3 scripts/check_layer_deps.py` **PASS** (155 headers, 171 TUs, rules `2a`–`2s` including new Rule `2s`: `window_internal.hpp` private to `window*.cpp` and zero transitive `txn/spill_store.hpp` in `window_operator.hpp` / `window*.cpp`).
- **Build & Warnings**: `0` compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- **Fresh Test Gates (post-`55fe7b5`)**:
  - `default` non-E2E: **883/883 PASS** (593 unit + 270 integration + 20 SLT).
  - `default` E2E: **1/1 `e2e_pytest` PASS**.
  - `asan-ubsan`: **138/138 PASS** (100 unit + 38 integration, 0 errors, 0 leaks).
  - `tsan`: **128/128 PASS** (91 unit + 37 integration, 0 data races).
