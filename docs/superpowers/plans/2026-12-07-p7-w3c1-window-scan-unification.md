# Phase 7 Wave 3c-1 Implementation Plan: Unified Paged `Window` Evaluator over `TempBlockManager` & Serial/Parallel `SeqScan`/`IndexScan` Kernel Unification

> **For agentic workers:** Follow the approved Design Spec ([2026-12-07-p7-w3c1-window-scan-unification-design.md](../specs/2026-12-07-p7-w3c1-window-scan-unification-design.md)) step-by-step. Maintain project code style (logical blank lines separating distinct steps + detailed inline comments documenting ownership, lifetimes, and concurrency invariants). Commit incrementally after each task builds cleanly with zero warnings and passes its targeted tests. Use clean conventional commit messages — **never** include `phasexxx` or wave-number labels in commit messages.

**Goal:** Fix `TempBlockManager::RecordSpill`, collapse `window.cpp`'s 3 divergent engines (5,100 LOC) into 1 unified paged evaluator over `TempBlockManager` split across `window_operator.hpp` + `window_internal.hpp` + `window_frame.cpp` + `window.cpp`, unify `seq_scan.cpp` and `index_scan.cpp` serial/parallel kernels + shared Runtime Filter helpers, and enforce compile-firewall Rule **2s**.

**Architecture:** Zero-shim Approach A consolidation with 5 incremental commits, followed by adversarial whole-branch review, full `default` + `e2e_pytest` + `asan-ubsan` + `tsan` verification gates, and doc sync.

---

### Task 1: Fix `TempBlockManager::RecordSpill` Bug & Extract `spill_telemetry.hpp`

**Files:**
- Modify: `src/common/io/temp_block_manager.cpp` (L636, L955)
- Create: `src/execution/spill_telemetry.hpp`
- Modify: `src/execution/spill_partition_set.hpp` (include `execution/spill_telemetry.hpp`)
- Modify: `tests/unit/temp_block_manager_test.cpp`

**Steps:**
1. Fix `tracker->RecordSpill(disk_bytes, static_cast<uint64_t>(raw_len))` -> `tracker->RecordSpill(disk_bytes, /*runs=*/1, static_cast<uint64_t>(raw_len))` at both call sites in `src/common/io/temp_block_manager.cpp`.
2. Add assertions in `tests/unit/temp_block_manager_test.cpp` confirming `tracker.spill_count()` increments by `1` per evicted block (not `raw_len`) and `tracker.spilled_uncompressed_bytes()` equals exact uncompressed payload bytes.
3. Extract `ReportSpillTelemetry`, `SpillCompressionForExec`, and `TempBlockManagerForExec` from `src/execution/spill_partition_set.hpp` into `src/execution/spill_telemetry.hpp` (zero `txn/spill_store.hpp` include), and `#include "execution/spill_telemetry.hpp"` inside `src/execution/spill_partition_set.hpp`.
4. Build `rocksql_unit_tests` (0 warnings) and run `ctest --preset default -R 'TempBlockManagerTest' --output-on-failure`.
5. Commit: `fix(io): pass explicit run count to TempBlockManager RecordSpill and extract spill_telemetry.hpp`.

---

### Task 2: Collapse `window.cpp`'s 3 Engines into 1 Unified Paged Evaluator over `TempBlockManager`

**Files:**
- Create: `src/execution/operators/window_operator.hpp` (slim `PhysicalWindowOperator`, zero `txn/spill_store.hpp`)
- Modify: `src/execution/operators/window_setop_operators.hpp` (`#include "execution/operators/window_operator.hpp"`)
- Create: `src/execution/operators/window_internal.hpp` (strictly private to `window*.cpp`: `WindowPageMeta`, `CrossingPeerSpan`, `ScopedAggState`, `WindowPartitionStore`, `WindowPageSegmentTree`, frame/range helper declarations)
- Create: `src/execution/operators/window_frame.cpp` (`WindowPartitionStore` over `TempBlockManager`, `WindowPageSegmentTree`, single `FindRangeOffsetBound` for all 5 SQL type families, single `ComputeFrameBounds`, `ApplyFrameExclude`)
- Rewrite: `src/execution/operators/window.cpp` (ingestion, Pass 1 `PreparePartitionForEmit` with `WHOLE_PARTITION` / `MONOTONIC_PREFIX` / `SLIDING_FRAME` classification, Pass 2 unified `EmitNextOutputBatch` for all 11 functions + aggregates, `CloneForWorker`, `Close`)
- Modify: `CMakeLists.txt` (register `src/execution/operators/window_frame.cpp`)
- Modify: `tests/unit/phase5_5a_test.cpp` (add regression test covering monotonic-prefix crossing-page `RANGE`/`ROWS` parity, `spill_dir.empty()` in-memory stay, and parallel spill + early `LIMIT` cleanup)

**Key Invariants to Double-Check:**
- Member destruction order on `PhysicalWindowOperator`: `tracker_` -> `owned_tbm_` -> `active_store_` -> `emit_store_` -> `page_seg_trees_` -> `running_prefix_aggs_`.
- O(1) incremental `active_row_bytes_` page-cutting (`child_layout_->fixed_row_size() + EstimateChunkSlicePayloadBytes(input, row_idx, 1)`); exact `meta.row_count` chunk capacity on `LoadPage` deserialization; zero double-bill in `TransitionToSpilled()` (serialize -> destroy `resident_chunk` & `Release` -> `CreateBlock`); dynamic `eff_wm` re-slicing.
- `LoadPage(p, AUX)` checks `PRIMARY` first; `LoadPage(p, PRIMARY)` swaps `AUX` on hit; `ReleaseSlot(slot)` before `tbm->PinBlock(id)`; `AuxSwitchHook` releases & invalidates all `AUX`-bound vectors before `slots_[AUX]` switches.
- Preserve `INT4`/`INT8` `ROWS`/`GROUPS` offsets, `ValidateRangeOffsetValue` before NULL-order-key early return (`22013`), `LAG`/`LEAD` NULL offset returning `NULL`, `COUNT(*)` (`args.empty()`) with `FILTER (WHERE ...)`, `last_spilled_page_count() == 30`, `last_spilled_max_page_rows() == 1`, `spill_peak < inmem_peak / 2`, and `ReportTelemetry()` after `FinishIngestion()` + emit + `Close()`.

**Verification:**
- Build `cmake --build --preset default -j8` (0 warnings).
- Run targeted window suites: `ctest --preset default -R 'Phase55a|WindowTest|Phase54a|Phase6_3|AggSortLimit' --output-on-failure -j4` (100% PASS).
- Commit: `refactor(execution): unify window operator into single paged evaluator over TempBlockManager`.

---

### Task 3: Extract Shared Scan RuntimeFilter Helpers & Unify `seq_scan.cpp` Batch Kernel

**Files:**
- Modify: `src/execution/operators/scan_operators.hpp` (deduplicate `ActiveRuntimeFilter` to top-level `namespace rocksql` with member `using` aliases; declare `scan_detail::ResolveActiveRuntimeFilters` & `scan_detail::ApplyRuntimeFiltersToChunk`)
- Modify: `src/execution/operators/seq_scan.cpp` (implement `scan_detail` RF helpers + file-private `SeqScanBatchKernel` unifying `PhysicalSeqScan::GetData` and `SeqScanWorkerSource::GetData`, preserving Mode B lock-free decode outside `iter_mu`, `ReleaseBuffers()` vs `Close()` around `ScanTimingGuard`, and public `CreateGlobalState`/`SeqScanGlobalState::short_circuited`/`RawRowArena`)
- Modify: `src/execution/operators/multi_index_scan.cpp` (switch RF resolution & chunk filtering onto shared `scan_detail` helpers)

**Verification:**
- Build `cmake --build --preset default -j8` (0 warnings).
- Run targeted scan suites: `ctest --preset default -R 'Phase51b|Phase54a|Phase54b|Phase6_2|ParallelRuntimeFilterTest|SeqScan|MultiIndex' --output-on-failure -j4` (100% PASS).
- Commit: `refactor(execution): unify SeqScan serial/parallel batch kernel and shared scan RuntimeFilter helpers`.

---

### Task 4: Unify `index_scan.cpp` Point-Lookup & Range-Scan Decode Kernels

**Files:**
- Modify: `src/execution/operators/index_scan.cpp`:
  - Extract `BuildSortedPointKeys(...)` (replaces duplicated encoding in `InitPointLookups` & `CreateGlobalSourceState` Branch A).
  - Extract `ExecuteMultiKeyPointBatch(...)` with `size_t* io_row_count`, optional BKA `out_key_to_output_row` (`kNoMatch` / `hit_unique_indices`), and optional `RocksPerfAccum*` (replaces 3x duplicated multi-key decode in `BatchPointLookup`, `GetDataPointLookup`, `IndexScanWorkerSource::GetDataPointSlice`, while preserving serial `slice_len == 1` direct `txn_->Get()` OLTP fast path).
  - Extract `ExecuteRangeScanBatch(...)` with internal RF retry loop, `CheckCancelled()` + `on_cancelled()` iterator/worker teardown, `ensure_valid_iter()`, `on_batch_keys_collected()` (for parallel `MaybeSplitActive` BEFORE non-covering `MultiGet`), and lock-free `out_filtered_rows` (replaces 2x duplicated range decode in `GetDataRangeScan` & `IndexScanWorkerSource::GetDataRangeMorsel`).
  - Switch RF resolution & chunk filtering onto `scan_detail::ResolveActiveRuntimeFilters` & `scan_detail::ApplyRuntimeFiltersToChunk`; share `FlushIndexScanProfile(...)`.
- Modify: `tests/unit/phase5_1b_storage_exec_test.cpp` (add focused test verifying cancellation during `PhysicalIndexScan` range scan closes iterator cleanly and returns `QUERY_CANCELED`).

**Verification:**
- Build `cmake --build --preset default -j8` (0 warnings).
- Run full non-E2E suite: `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS).
- Commit: `refactor(execution): unify IndexScan point-lookup and range-scan decode kernels`.

---

### Task 5: Compile-Firewall Rule `2s`, Adversarial Whole-Branch Review, Full Sanitizer Gate & Doc Sync

**Files:**
- Modify: `scripts/check_layer_deps.py` (add Rule **2s**: `window_internal.hpp` private to `execution/operators/window*.cpp`; `window_operator.hpp` & `window*.cpp` have zero transitive `txn/spill_store.hpp` includes)
- Update: `docs/superpowers/specs/2026-12-07-p7-w3c1-window-scan-unification-design.md` (`Status: Completed` + `## 6. Verification Summary`)
- Update: `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` (add Wave 3c-1 `[x]` Complete row + check off Wave 3c-1 checklist items)

**Steps:**
1. Add Rule **2s** to `scripts/check_layer_deps.py`, verify `python3 scripts/check_layer_deps.py` passes, commit: `chore(scripts): enforce window TempBlockManager isolation and internal header privacy`.
2. Dispatch a fresh `research` subagent ("Wave 3c-1 Whole-Branch Reviewer") to perform an adversarial audit of all Wave 3c-1 commits (`window`, `TempBlockManager`, `seq_scan`, `index_scan`, `multi_index_scan`, firewall rule `2s`). Fix any real findings and commit cleanly.
3. Run all fresh verification gates strictly sequentially after the final code edit:
   - `python3 scripts/check_layer_deps.py`
   - `cmake --build --preset default -j8` (0 warnings) + `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS) + `ctest --preset default -L e2e --output-on-failure` (100% PASS)
   - `cmake --build --preset asan-ubsan -j8` (0 warnings) + targeted ASan+UBSan `ctest` (0 errors)
   - `cmake --build --preset tsan -j8` (0 warnings) + targeted TSan `ctest` (0 data races)
4. Sync design spec & master roadmap, commit: `docs: record Window evaluator and SeqScan/IndexScan unification completion`.
