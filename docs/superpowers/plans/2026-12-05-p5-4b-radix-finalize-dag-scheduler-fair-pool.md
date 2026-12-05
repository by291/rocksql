# Phase 5.4b Implementation Plan: Radix-Partitioned Parallel Finalize, DAG Pipeline Scheduler, Bounded Streaming Gather & Fair Multi-Query Pool

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate single-threaded `CombineWorkerSinks`/`Finalize` bottlenecks in `HashAgg`, `HashJoinBuildSink`, and `SortSink`, unlock concurrent inter-pipeline DAG execution in `PipelineExecutor`, add deadlock-free Yield-on-Full bounded parallel Gather to `Pipeline::PullNextChunk()`, and upgrade `ParallelExecutor` and Mode-A scans with DRR cross-query fairness and prefix-free dynamic range splitting.

**Architecture:** All parallel lifecycle dispatch stays strictly virtual on `PhysicalSource` / `PhysicalOperator` / `PhysicalSink` (`0` `dynamic_cast` in `src/execution/pipeline.cpp`). Small/sequential stages bypass Radix partitioning, DAG event scheduling, and Gather queues with zero allocation (Guardrails G1/G2); `ParallelExecutor` enforces a strict zero-nested-blocking invariant on pool threads while coordinating DRR fair-share queueing, non-blocking DAG branch tasks, and Yield-on-Full streaming Gather bursts.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), RocksDB, GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), pytest + psycopg (`e2e_pytest`), CMake + Ninja.

**Spec:** `docs/superpowers/specs/2026-12-05-p5-4b-radix-finalize-dag-scheduler-fair-pool-design.md`

---

## Global Constraints

- **G1 (Zero Overhead on Small / Sequential Stages):** Sequential stages (`effective_workers <= 1`), pure linear pipeline chains (width `<= 1`), small-cardinality sinks (`< kMinParallelFinalizeRows` / `< kMinParallelFinalizeGroups`), and small/limited streaming portals allocate zero radix partition structures, zero DAG event state, and zero Gather queues.
- **G2 (Admission Thresholds & OLTP Isolation):** `ParallelExecutor` stays strictly separate from `PgServer::WorkerPool`; per-query DRR scheduling prevents heavy OLAP queries from starving short concurrent queries.
- **Zero Pool Self-Deadlock:** No `ParallelExecutor` background worker thread may ever block waiting on another `ParallelExecutor` task, DAG branch, or Gather `not_full_cv`. Suspending 100 concurrent `ExecutePortal(10)` cursors must hold `0` `ParallelExecutor` threads.
- **Zero `dynamic_cast` in `src/execution/pipeline.cpp`:** `rg -n "dynamic_cast" src/execution/pipeline.cpp` must return `0` matches.
- **Prefix-Free Storage Safety:** `src/txn/txn_iterator.{hpp,cpp}` remains unmodified; `ComputeMidpointKey(lo, hi)` only emits `mid` where `lo < mid < hi` and every proper prefix of `mid` is a proper prefix of either `lo` or `hi`.
- **Zero Warnings & Exact Cleanup:** `cmake --build build -j 4` emits `0` warnings under `-Wall -Wextra -Wpedantic`; every test ends with `MemoryManager::CurrentBytes() == 0` and zero orphaned `.spill` files.
- **Local Commits Only:** Never run `git push`; keep all commits local on `main`.
- **Code Style:** Clean logical blank lines and detailed comments throughout.

## Review Focus

1. **Prefix-free boundary safety over real RocksDB SSTs (`INT4` adjacent keys + `TEXT` keys):** `ComputeMidpointKey` + `DynamicRangeQueue` splitting must neither drop nor duplicate boundary rows under `TxnIterator::iterate_upper_bound` (pinned in Task 2).
2. **Mid-finalize partition spill inside in-memory Radix `HashAgg` and `HashJoin`:** Skewed partitions exceeding scaled `work_mem / effective_workers` during `CombineAndFinalizeParallel()` must spill cleanly with `MemoryManager::CurrentBytes() == 0` and zero leftover `.spill` files (pinned in Tasks 3 & 4).
3. **Snowflake Join RF edges & AQE-1 `EmptyBuildGuard` race freedom:** Sibling star-join dimension builds run concurrently under default `enable_aqe = on`, while snowflake RF consumers (`rf_producer -> rf_consumer`) and non-`HashJoin` probe-side breakers (`EmptyBuildGuard`) remain strictly ordered and race-free (pinned in Task 5).
4. **Concurrent suspended portals, early `CloseStream()`, cancellation & post-gather `LEFT`/`FULL` `Drain()`:** 16 suspended portals on a 2-thread `ParallelExecutor` must never park pool threads or deadlock, and early abort/drain must release 100% of tracked bytes (pinned in Task 6).
5. **Parallel `SortSink` stability, byte-0 prefix skew sub-splitting & `SortSource -> Window` partition alignment:** Duplicate keys and single-byte-0 skewed timestamps across `chunked_tuples` must maintain PG-exact order and exact Window partition boundary alignment (pinned in Tasks 3 & 6).

---

## File Structure Map

- **Modify:** `src/execution/parallel_executor.{hpp,cpp}` — DRR per-query fair-share scheduling ring, `NextFairKey()`, `SubmitAsync(fair_key, fn)`.
- **Modify:** `src/execution/tuple_data_collection.{hpp,cpp}` — `RebindTracker(MemoryTracker*)`, `GatherColumnsFromRowPtrs(...)`.
- **Modify:** `src/execution/operator_base.hpp` — `ParallelSourceRequest::for_streaming_gather`, `PhysicalSink::CombineAndFinalizeParallel(...)`.
- **Create:** `src/execution/range_split_utils.{hpp,cpp}` — prefix-free `ComputeMidpointKey(lo, hi)` and `DynamicRangeQueue`.
- **Modify:** `src/execution/operators/{scan_operators.hpp,seq_scan.cpp,index_scan.cpp}` — integrate `DynamicRangeQueue` into Mode A `PhysicalSeqScan` and wide-range `PhysicalIndexScan`.
- **Modify:** `src/execution/operators/{hash_agg_distinct_operators.hpp,hash_agg.cpp}` — Radix-partitioned parallel `HashAggSink::CombineAndFinalizeParallel` (in-memory `partitioned_results` + spilled) & `HashAggSource` support.
- **Modify:** `src/execution/operators/{sort_topn_operators.hpp,sort.cpp}` — Zero-copy `chunked_tuples` + LPT 256-bucket parallel MSD Radix `SortSink::CombineAndFinalizeParallel` (with byte-1 skew split + spilled parallel run flush) & `SortSource` support.
- **Modify:** `src/execution/operators/{join_operators.hpp,hash_join.cpp}` — 16-partition SwissTable `HashJoinBuildSink::CombineAndFinalizeParallel` (packed row IDs + parallel spilled merge + RF merge) & `HashJoinProbeOp` / `Drain()` support across all 8 join types.
- **Modify:** `src/execution/operators/union_table_func.cpp` & `scan_operators.hpp` — Lock-free per-branch `UnionState::branch_rows` slots.
- **Modify:** `src/execution/pipeline.{hpp,cpp}`, `src/execution/pipeline_builder.cpp` — `PipelineStage` explicit DAG edges (`deps`, `must_run_serial`, `is_hash_join_build`), `Pipeline::SetWorkerBudgetOverride`, coordinator-driven deadlock-free DAG scheduler, `Pipeline::ExecuteParallel()` Step 7 `CombineAndFinalizeParallel` hook, and Yield-on-Full `ParallelGatherState` in `Pipeline::PullNextChunk()`.
- **Modify:** `CMakeLists.txt` — register `src/execution/range_split_utils.cpp`, `tests/unit/phase5_4b_test.cpp`, `tests/integration/phase5_4b_integration_test.cpp`.
- **Create:** `tests/unit/phase5_4b_test.cpp`, `tests/integration/phase5_4b_integration_test.cpp`, `tests/e2e/test_phase5_4b_radix_dag_gather_fair.py`.
- **Modify:** `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` — check off Phase 5.4b items upon completion.

---

### Task 1: Fair-Share `ParallelExecutor`, `TupleDataCollection` Helpers & Native Parallel Finalize Hook

**Files:**
- Modify: `src/execution/parallel_executor.{hpp,cpp}`
- Modify: `src/execution/tuple_data_collection.{hpp,cpp}`
- Modify: `src/execution/operator_base.hpp`
- Modify: `src/execution/pipeline.cpp`
- Modify: `CMakeLists.txt` (register `tests/unit/phase5_4b_test.cpp`)
- Create: `tests/unit/phase5_4b_test.cpp`

**Interfaces:**
- Consumes: existing `ParallelExecutor`, `TupleDataCollection`, `PhysicalSink`, `Pipeline::ExecuteParallel`.
- Produces:
  - `uint64_t ParallelExecutor::NextFairKey() noexcept;`
  - `bool ParallelExecutor::SubmitAsync(uint64_t fair_key, std::function<void()> task);` (captures coordinator `TimeZoneSpec*`, `ScopedCatalogTxnView::CurrentTxnId()`, `ScopedSearchPath::Current()` at submission; returns `false` if stopping/stopped).
  - `void TupleDataCollection::RebindTracker(MemoryTracker* new_tracker) noexcept;`
  - `static void TupleDataCollection::GatherColumnsFromRowPtrs(const RowLayout& layout, std::span<const uint8_t* const> row_ptrs, size_t src_col_offset, size_t col_count, DataChunk* dst, size_t dst_row_offset, size_t dst_col_offset);`
  - `bool ParallelSourceRequest::for_streaming_gather = false;`
  - `virtual Result<bool> PhysicalSink::CombineAndFinalizeParallel(std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks, uint32_t effective_workers);`

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_4b_test.cpp` and register in `CMakeLists.txt`**

Add `Phase54bTest.ParallelExecutorDrrFairnessAndAsyncNonDeadlock`, `Phase54bTest.TupleDataCollectionRebindTrackerAndGatherFromRowPtrs`, and `Phase54bTest.PipelineCallsCombineAndFinalizeParallelHookWithoutDynamicCast`:
- DRR fairness test: on a 2-thread `ParallelExecutor`, enqueue 16 slow tasks under `fair_key_a` (each sleeping 5ms) and immediately enqueue 4 fast tasks under `fair_key_b`; assert all 4 `fair_key_b` tasks finish strictly before the final `fair_key_a` tasks complete, and assert nested `RunParallel` inside `SubmitAsync` runs inline without deadlock.
- `RebindTracker` test: append 2000 rows with `TEXT` + `INT8` under `tracker_a`, assert `tracker_a.current_bytes() > 0`, call `RebindTracker(&tracker_b)`, assert `tracker_a.current_bytes() == 0` and `tracker_b.current_bytes() == expected`, destroy collection, assert `MemoryManager::CurrentBytes() == 0`. Verify `GatherColumnsFromRowPtrs` matches `GatherColumns` including `nullptr` sentinel rows emitting `NULL`.
- `CombineAndFinalizeParallel` test: stub parallel source + stub sink overriding `CombineAndFinalizeParallel` returning `true` vs `false`; assert when `true`, `CombineWorkerSinks` and `Finalize` are NOT invoked; when `false`, both ARE invoked.

- [ ] **Step 2: Run unit target to verify it fails to compile**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`NextFairKey`, `SubmitAsync`, `RebindTracker`, `GatherColumnsFromRowPtrs`, `CombineAndFinalizeParallel` not declared).

- [ ] **Step 3: Implement DRR fair ring & `SubmitAsync` in `src/execution/parallel_executor.{hpp,cpp}`**

Replace `std::deque<std::function<void()>> queue_` with `std::vector<FairSlot> active_slots_` (`FairSlot { uint64_t fair_key; std::deque<std::function<void()>> tasks; }`) + `size_t rr_cursor_ = 0` + `std::atomic<uint64_t> next_fair_key_{1}`:
- `RunParallel` allocates `const uint64_t key = NextFairKey()` and enqueues its `helper_count` lambdas into the `FairSlot` for `key`.
- `SubmitAsync(uint64_t fair_key, std::function<void()> task)` captures `CurrentTimeZone()`, `ScopedCatalogTxnView::CurrentTxnId()`, `ScopedSearchPath::Current()`, wraps `task` with `ScopedParallelWorkerGuard` + those 3 context guards, pushes into the `FairSlot` matching `fair_key` (creating one if absent), notifies `queue_cv_.notify_one()`, and returns `true` (`false` if `stopping_ || stopped_`).
- `WorkerLoop()` advances `rr_cursor_` round-robin over `active_slots_`, pops 1 task from the selected slot, erases empty slots while keeping `rr_cursor_` valid, and executes outside `queue_mu_`.

- [ ] **Step 4: Implement `RebindTracker` and `GatherColumnsFromRowPtrs` in `src/execution/tuple_data_collection.{hpp,cpp}`**

Factor the column-major gather loop out of `TupleDataCollection::GatherColumns` into `GatherColumnsFromRowPtrs` (treating `row_ptrs[i] == nullptr` identically to `kNullRowId`), have `GatherColumns` resolve `row_ids` into `ptr_scratch` and delegate, and implement `RebindTracker(MemoryTracker* new_tracker)` transferring `tracked_bytes_` cleanly (`old->Release`, `new->Reserve`).

- [ ] **Step 5: Add `for_streaming_gather` & `CombineAndFinalizeParallel` to `operator_base.hpp` and wire Step 7 in `pipeline.cpp`**

In `Pipeline::ExecuteParallel()` Step 7: call `sink_->CombineAndFinalizeParallel(&worker_sinks, max_workers_used)` (timing into `sink_plan_node_` when `telemetry_ != nullptr`). On `true`, clear `worker_sinks` and return `true`; on `false`, execute the existing `CombineWorkerSinks` + `Finalize` sequence.

- [ ] **Step 6: Build and verify Task 1 tests pass with 0 warnings and 0 `dynamic_cast`**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase54bTest|Parallel" --output-on-failure` (PASS)
- `rg -n "dynamic_cast" src/execution/pipeline.cpp` (0 matches)

- [ ] **Step 7: Commit Task 1**

```bash
git add CMakeLists.txt src/execution/parallel_executor.hpp src/execution/parallel_executor.cpp src/execution/tuple_data_collection.hpp src/execution/tuple_data_collection.cpp src/execution/operator_base.hpp src/execution/pipeline.cpp tests/unit/phase5_4b_test.cpp
git commit -m "feat(exec): add DRR fair ParallelExecutor, TupleDataCollection helpers and native CombineAndFinalizeParallel hook"
```

---

### Task 2: Prefix-Free `ComputeMidpointKey` & `DynamicRangeQueue` Work-Stealing (`PhysicalSeqScan` & `PhysicalIndexScan`)

**Files:**
- Create: `src/execution/range_split_utils.{hpp,cpp}`
- Modify: `CMakeLists.txt` (add `src/execution/range_split_utils.cpp`)
- Modify: `src/execution/operators/{scan_operators.hpp,seq_scan.cpp,index_scan.cpp}`
- Test: `tests/unit/phase5_4b_test.cpp`

**Interfaces:**
- Consumes: `ParallelSourceRequest::for_streaming_gather` (Task 1), `RocksEngine::CollectRangeSplitKeys`.
- Produces:
  - `std::optional<std::string> ComputeMidpointKey(std::string_view lo, std::string_view hi);`
  - `struct KeyRange { std::string start_key; std::string end_key; };`
  - `class DynamicRangeQueue` with `Init(std::vector<KeyRange> initial, uint32_t effective_workers, bool allow_wait, const ExecContext* exec_ctx)`, `OverPartitionInitial(size_t target_morsels, uint32_t max_depth = 4)`, `ClaimRange(uint32_t worker_id, KeyRange* out)`, `MaybeSplitActive(uint32_t worker_id, std::string_view next_key, std::string* local_end, uint64_t rows_in_range)`, `MarkWorkerInactive(uint32_t worker_id) noexcept`, `Close() noexcept`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_4b_test.cpp`**

Add:
- `Phase54bTest.ComputeMidpointKeyPrefixFreeAndEdgeCases`: tests interior diff `b - a >= 2`, `b - a == 1` with `lo` tail `< 0xFF`, `b - a == 1` with `lo` tail all `0xFF` and `hi` tail `> 0x00`, strict prefix `lo` vs `hi`, adjacent fixed-width keys (`Key(1)` vs `Key(2)`) returning `std::nullopt`, `lo >= hi` returning `std::nullopt`, plus 1000 randomized fuzz pairs asserting `lo < mid && mid < hi` AND every proper prefix of `mid` is a proper prefix of `lo` or `hi`.
- `Phase54bTest.DynamicRangeQueueSkewWorkStealingAndNoWaitMode`: verifies (a) in `allow_wait = true` mode with 1 hot range + 3 empty ranges, idle workers trigger dynamic splits and claim stolen halves with zero overlap and 100% key coverage; (b) in `allow_wait = false` mode, `ClaimRange` returns `false` immediately without blocking when `pending` is empty even while another worker is `active`.
- `Phase54bTest.ParallelSeqScanAndIndexScanDynamicSplitPrefixFreeParity`: creates tables with both adjacent `INT4` PKs and variable-length `TEXT` PKs + secondary index, flushes skewed multi-SST data, runs parallel `PhysicalSeqScan` (Mode A) and `PhysicalIndexScan` (wide range) across `workers=1` vs `workers=4` (both `for_streaming_gather = false` and `true`), asserting exact row-set parity (Review Focus #1).

- [ ] **Step 2: Run build to confirm tests fail**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`range_split_utils.hpp` not found).

- [ ] **Step 3: Implement `ComputeMidpointKey` and `DynamicRangeQueue` in `src/execution/range_split_utils.{hpp,cpp}`**

Implement the exact prefix-free byte-arithmetic rules from Spec §4.2.1 (never extending past `lo.size()` when `b - a == 1`) and `DynamicRangeQueue` from Spec §4.2.2:
- `kMinRowsBeforeSteal = 2048`, `kMaxDynamicSplitsPerWorker = 8`.
- `MaybeSplitActive` checks `(slots[wid].steal_requested || (pending_count < effective_workers && rows_in_range >= kMinRowsBeforeSteal))` and splits `[next_key, *local_end)` strictly after `next_key`, shrinking `*local_end = mid` and pushing `{mid, old_end}`.
- `ClaimRange` returns immediately when `!allow_wait`; when `allow_wait`, flags the busiest splittable active victim and waits on `cv.wait_for(lk, 2ms)` with `exec_ctx->CheckCancelled()`.
- Register `src/execution/range_split_utils.cpp` in `CMakeLists.txt`.

- [ ] **Step 4: Wire `DynamicRangeQueue` into `PhysicalSeqScan` (Mode A) and `PhysicalIndexScan` (wide range)**

In `src/execution/operators/{scan_operators.hpp,seq_scan.cpp,index_scan.cpp}`:
- Replace `std::atomic<size_t> next_range_idx` on Mode A `SeqScanGlobalState` and wide-range `IndexScanGlobalState` with `DynamicRangeQueue range_queue`.
- Call `range_queue.OverPartitionInitial(effective_workers * 4)` when `CollectRangeSplitKeys` yields `>= 1` split, and pass `allow_wait = !req.for_streaming_gather`.
- In `SeqScanWorkerSource` and `IndexScanWorkerSource`: store `worker_id_`, maintain `local_end_`, enforce `range_iter_->Key() < local_end_` in the row loop, call `MaybeSplitActive(worker_id_, range_iter_->Key(), &local_end_, rows_in_range_)` at chunk boundaries, and release via RAII `MarkWorkerInactive(worker_id_)` on range exhaustion/`Close()`/error.

- [ ] **Step 5: Build and run tests**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase54bTest|Phase54a|SeqScan|IndexScan" --output-on-failure` (PASS)

- [ ] **Step 6: Commit Task 2**

```bash
git add CMakeLists.txt src/execution/range_split_utils.hpp src/execution/range_split_utils.cpp src/execution/operators/scan_operators.hpp src/execution/operators/seq_scan.cpp src/execution/operators/index_scan.cpp tests/unit/phase5_4b_test.cpp
git commit -m "feat(exec): add prefix-free ComputeMidpointKey and DynamicRangeQueue work-stealing for SeqScan and IndexScan"
```

---

### Task 3: Radix-Partitioned Parallel Finalize for `HashAggSink` & `SortSink`

**Files:**
- Modify: `src/execution/operators/{hash_agg_distinct_operators.hpp,hash_agg.cpp}`
- Modify: `src/execution/operators/{sort_topn_operators.hpp,sort.cpp}`
- Test: `tests/unit/phase5_4b_test.cpp`

**Interfaces:**
- Consumes: `ParallelExecutor::RunParallel`, `TupleDataCollection::RebindTracker`, `TupleDataCollection::GatherColumnsFromRowPtrs`, `PhysicalSink::CombineAndFinalizeParallel` (Task 1).
- Produces:
  - `HashAggState::partitioned_results` (`std::vector<std::unique_ptr<TupleDataCollection>>`) + `HashAggSink::CombineAndFinalizeParallel(...)` + `HashAggSource` sequential/parallel partitioned consumption.
  - `SortState::chunked_tuples` (`std::vector<std::unique_ptr<TupleDataCollection>>`) + `SortState::RowPtrAt(uint64_t)` + `SortSink::CombineAndFinalizeParallel(...)` + `SortSource` sequential/parallel & Window-aligned consumption.

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_4b_test.cpp`**

Add:
- `Phase54bTest.HashAggRadixParallelFinalizeInMemorySpilledAndG1Bypass`:
  - Small grouped agg (`50` groups < `2048` threshold): verifies G1 bypass (`partitioned_results.empty()`, exact parity).
  - Large grouped agg (`12,000` rows, `4,000` groups with `COUNT`, `SUM`, `AVG`, `STRING_AGG`, `GROUPING SETS`): verifies `CombineAndFinalizeParallel` returns `true`, populates `partitioned_results`, matches sequential `workers=1` results bit-for-bit, and `HashAggSource` streams cleanly in both sequential and parallel modes.
  - Mid-finalize partition spill & already-spilled agg (tight `work_mem = 64KB` with skewed partition — Review Focus #2): verifies exact parity, `MemoryManager::CurrentBytes() == 0`, and zero leftover `.spill` files.
- `Phase54bTest.SortRadixParallelFinalizeZeroCopySkewStabilityAndSpill`:
  - Small sort (`500` rows < `4096`): verifies G1 bypass (`chunked_tuples.empty()`).
  - Large in-memory sort (`16,384` rows across 4 workers with duplicate keys, `NULLS FIRST`/`LAST`, `TEXT`, and skewed single-byte-0 timestamps — Review Focus #5): verifies `CombineAndFinalizeParallel` uses zero-copy `chunked_tuples`, triggers byte-1 skew sub-splitting, matches PG total order + stability, and preserves `SortSource` `Window` partition boundary alignment (`SetWindowPartitionKeyCount`).
  - Spilled parallel sort (tight `work_mem = 64KB`): verifies parallel worker `FlushInMemoryRun()` + compaction produces exact sorted output with `MemoryManager::CurrentBytes() == 0` and zero `.spill` files.

- [ ] **Step 2: Implement `HashAggSink::CombineAndFinalizeParallel` and `HashAggSource` partitioned support in `hash_agg_distinct_operators.hpp` & `hash_agg.cpp`**

Follow Spec §4.3.3:
- `kMinParallelFinalizeGroups = 2048`; G1/G2 bypass returns `false` for `effective_workers <= 1`, `NumKeyCols() == 0`, `InParallelWorker()`, or `!any_spilled && total_local_groups < 2048`.
- In-memory path: parallel per-worker `(gid, hash)` 16-way index scatter -> parallel partition claim `p ∈ [0..15]` building partition-local `HashAggState` (scaled `work_mem / effective_workers`, explicit `spill_dir`) -> materialize finalized `part_results[p]` (or spill to `part_pending[p]`) -> coordinator transfers via `RebindTracker(&state_->tracker)` into `state_->partitioned_results` (and moves any `part_pending[p]` to `state_->pending_partitions`), sets `finalized = true`.
- Spilled path: parallel per-worker `SpillResidentGroupsToPartialPartitions` -> parallel per-partition `p ∈ [0..15]` file concatenation into `state_->partial_agg_partitions[p]` / `state_->sink_partitions[p]` -> `Finalize()`.
- Update `HashAggState::ActualOutputRows()`, `Cleanup()`, `HashAggSource::GetData()`, and `HashAggSource::CreateGlobalSourceState()` / `HashAggWorkerSource` to iterate `partitioned_results`.

- [ ] **Step 3: Implement `SortSink::CombineAndFinalizeParallel` and `SortSource` `chunked_tuples` support in `sort_topn_operators.hpp` & `sort.cpp`**

Follow Spec §4.3.5:
- `kMinParallelFinalizeRows = 4096`; G1/G2 bypass returns `false` for `effective_workers <= 1`, `order_specs.empty()`, `InParallelWorker()`, or `!any_spilled && total_rows < 4096`.
- In-memory zero-copy path (`!any_spilled`, combined bytes + radix scratch `<= work_mem`, `plan.active_bytes > 0`): move worker `in_mem_tuples` into `state_->chunked_tuples` (`RebindTracker`), pack `(chunk_idx << 48) | local_row_id`, run parallel prefix encoding + local 256-bin histograms -> prefix sum -> lock-free parallel 256-bucket scatter -> optional byte-1 split for any dominant bucket (`> 50%` when `total_rows >= 16384 && plan.active_bytes >= 2`) -> LPT descending-size parallel `MsdRadixSort(..., byte_idx=1)` + `sorted_perm` write.
- Spilled path: parallel per-worker `FlushInMemoryRun()` -> O(W) spill file & `SortRun` transfer -> parallel 32-way compaction groups when `runs.size() > 2 * kMaxMergeFanIn` -> open final K-way merge heap.
- Update `SortState::RowPtrAt(uint64_t)`, `Cleanup()`, `SortSource::GetData()`, and `SortSource::CreateGlobalSourceState()` / `SortWorkerSource` (using `RowPtrAt` + `GatherColumnsFromRowPtrs`).

- [ ] **Step 4: Build and run tests**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase54bTest|Phase54a|Phase53b|HashAgg|Sort" --output-on-failure` (PASS)

- [ ] **Step 5: Commit Task 3**

```bash
git add src/execution/operators/hash_agg_distinct_operators.hpp src/execution/operators/hash_agg.cpp src/execution/operators/sort_topn_operators.hpp src/execution/operators/sort.cpp tests/unit/phase5_4b_test.cpp
git commit -m "feat(exec): add Radix-partitioned parallel finalize for HashAggSink and zero-copy parallel MSD Radix SortSink"
```

---

### Task 4: Radix-Partitioned Parallel Finalize for `HashJoinBuildSink`

**Files:**
- Modify: `src/execution/operators/{join_operators.hpp,hash_join.cpp}`
- Test: `tests/unit/phase5_4b_test.cpp`

**Interfaces:**
- Consumes: `ParallelExecutor::RunParallel`, `TupleDataCollection::RebindTracker`, `TupleDataCollection::GatherColumnsFromRowPtrs`, `RuntimeFilterState::MergeFrom`, `PhysicalSink::CombineAndFinalizeParallel` (Task 1).
- Produces:
  - `HashJoinState::BuildPartition`, `HashJoinState::in_mem_partitions`, `HashJoinState::use_partitioned_build`, packed row ID helpers (`PackPartRowId`, `BuildRowPtr`, `NextInChain`, `GatherBuildColumns`), and `HashJoinBuildSink::CombineAndFinalizeParallel(...)`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_4b_test.cpp`**

Add `Phase54bTest.HashJoinRadixParallelBuildAllEightTypesRfAndSpill`:
- Small build (`200` rows < `4096`): asserts G1 bypass (`use_partitioned_build == false`, `in_mem_partitions.empty()`).
- Large in-memory parallel build (`8,192` build rows with duplicate keys, NULL keys, residual predicate, Runtime Filters) probed across ALL 8 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE`): asserts `use_partitioned_build == true`, exact parity with sequential `workers=1`, published Runtime Filters prune probe rows without false negatives, and `MemoryManager::CurrentBytes() == 0`.
- Spilled parallel build (tight `work_mem = 64KB`, both pre-spilled workers and in-memory workers whose combined bytes cross `work_mem` — Review Focus #2): asserts parallel partition file concatenation + RF merge produces exact results across `INNER`/`LEFT`/`FULL`/`ANTI`/`MARK`/`SINGLE` with `MemoryManager::CurrentBytes() == 0` and zero leftover `.spill` files.

- [ ] **Step 2: Add `BuildPartition` & partitioned build/probe/drain helpers to `join_operators.hpp` and `hash_join.cpp`**

Follow Spec §4.3.4:
- `kMinParallelFinalizeRows = 4096`; `kPartShift = 56`, `kPartRowMask = (1ULL << 56) - 1`.
- Implement `HashJoinBuildSink::CombineAndFinalizeParallel(worker_sinks, effective_workers)`:
  - In-memory path (`!any_spilled` and combined estimated resident bytes `<= work_mem`):
    - Phase 1: parallel per-worker hash & 16-way `(row_id, hash)` classification + NULL-key collection.
    - Phase 2: parallel partition claim `p ∈ [0..15]` building `in_mem_partitions[p]` (`build_tuples`, `build_ht`, `key_buckets`, `next_in_chain`, `build_matched` if `build_outer`, partition-local `RuntimeFilterState`s).
    - Phase 3: coordinator copies any `build_outer` NULL-key rows into `state_->build_tuples`, merges `<= 16` partition RFs via `RuntimeFilterState::MergeFrom()` and publishes RFs, transfers partition tracking to `state_->tracker`, sets `use_partitioned_build = true`, `build_finalized = true`, cleans up worker states.
  - Spilled path (`any_spilled` or combined bytes `> work_mem` with `!spill_dir.empty()`):
    - Phase 1: parallel per-worker spill of resident `build_tuples` into worker-local `build_partitions[0..15]`, `null_key_build_file`, and worker-local `spilled_rf_states`.
    - Phase 2: parallel per-partition `p ∈ [0..15]` concatenation into `state_->build_partitions[p]`.
    - Phase 3: concatenate `null_key_build_file`, merge worker `spilled_rf_states` via `RuntimeFilterState::MergeFrom()`, publish RFs, set `spilled = true`, `build_finalized = true`.
- Update `ProbeKeysBatch`, `ProbeBatch`, `ProbeSemiAntiBatch`, `ProbeMarkBatch`, `ProbeSingleBatch`, `MarkBuildMatched`, `IsBuildMatched`, `Cleanup`, `ReleaseInMemoryBuild`, and `HashJoinProbeOp::Drain()` to handle `use_partitioned_build == true` cleanly (zero extra work when `use_partitioned_build == false`).

- [ ] **Step 3: Build and run tests**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase54bTest|Phase54a|Phase53a|HashJoin|AggJoin" --output-on-failure` (PASS)

- [ ] **Step 4: Commit Task 4**

```bash
git add src/execution/operators/join_operators.hpp src/execution/operators/hash_join.cpp tests/unit/phase5_4b_test.cpp
git commit -m "feat(exec): add Radix-partitioned parallel finalize and 16-partition probe for HashJoinBuildSink"
```

---

### Task 5: Per-Branch `UnionState` & Dependency-Driven `PipelineExecutor` DAG Scheduler

**Files:**
- Modify: `src/execution/operators/{scan_operators.hpp,union_table_func.cpp}`
- Modify: `src/execution/pipeline.{hpp,cpp}`
- Modify: `src/execution/pipeline_builder.cpp`
- Test: `tests/unit/phase5_4b_test.cpp`

**Interfaces:**
- Consumes: `ParallelExecutor::NextFairKey`, `ParallelExecutor::SubmitAsync` (Task 1).
- Produces:
  - Lock-free per-branch `UnionState::branch_rows` + `UnionSink(state, branch_idx, total_branches)` preserving deterministic branch order `0 .. B-1`.
  - `Pipeline::SetWorkerBudgetOverride(uint32_t cap) noexcept`.
  - `PipelineExecutor::PipelineStage { std::unique_ptr<Pipeline> pipeline; std::vector<size_t> deps; bool must_run_serial = false; bool is_hash_join_build = false; }` + coordinator-driven deadlock-free DAG execution inside `PipelineExecutor::Execute()` and `ExecuteDependencies()`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_4b_test.cpp`**

Add:
- `Phase54bTest.PipelineExecutorDagRunsIndependentBranchesConcurrentlyAndSerializesDeps`:
  - Constructs a diamond/star DAG of 4 independent synthetic pipelines feeding a root pipeline; uses an atomic active-branch counter / latch to prove `>= 2` sibling branches execute concurrently, verifies root runs strictly after all 4 finish, and verifies a linear 3-stage chain bypasses the DAG scheduler cleanly.
  - Constructs a DAG with a `must_run_serial = true` stage alongside parallel branches and asserts the serial stage runs with `active_bg_count == 0`.
  - Error/cancellation test: one failing sibling branch latches error cleanly and waits for in-flight siblings to unwind before returning.
- `Phase54bTest.SqlStarJoinSnowflakeRfUnionAndIndependentCtesDagExecution` (Review Focus #3):
  - Executes a 3-dimension star `INNER JOIN` under default `enable_aqe = on` (asserting sibling dimension builds have disjoint `deps` in `PipelineExecutor` and exact results), a snowflake join where outer RF pushes into inner build (asserting `rf_producer -> rf_consumer` DAG edge exists and exact results), `small_empty JOIN HashAgg(big_probe)` (asserting AQE-1 still skips `HashAgg`), 4-branch `UNION ALL` (asserting lock-free concurrent branch materialization and exact union results), and 2 independent + 1 dependent materialized CTEs.

- [ ] **Step 2: Upgrade `UnionState` / `UnionSink` / `UnionSource` to lock-free per-branch slots in `scan_operators.hpp` and `union_table_func.cpp`**

Give `UnionState` `std::vector<std::vector<std::vector<Value>>> branch_rows` + `std::atomic<uint32_t> completed_branches{0}` + `uint32_t total_branches = 1`. Each `UnionSink` writes exclusively into `state_->branch_rows[branch_idx_]` (zero mutex!) and atomically increments `completed_branches` in `Finalize()` (setting `finalized = true` when `== total_branches`). Update `UnionSource` (sequential & parallel) and `ActualOutputRows()` to iterate across `branch_rows[0 .. total_branches - 1]` in exact branch order.

- [ ] **Step 3: Capture explicit DAG edges in `PipelineBuilder` (`src/execution/pipeline_builder.cpp`)**

Follow Spec §4.4.1:
- Maintain `std::vector<PipelineExecutor::PipelineStage>` + builder-local `cte_producer_stage[cte_id]` and `rf_producer_stage[rf_id]` maps.
- Thread `std::vector<size_t>* out_direct_deps` through `BuildPipelineChain` / `BuildRootComponents` for `HashJoin`, `UNION`, `CTE_ANCHOR` / `CTE_SCAN`, `SET_OP` (`left -> right`), `NestedLoopJoin`, `MergeJoin`, and all breakers (`Sort`, `TopN`, `HashAgg`, `Distinct`).
- Apply the exact AQE-1 `EmptyBuildGuard` scoping rule: attach `EmptyBuildGuard` to `out_guards` and non-`is_hash_join_build` probe-side breaker stages (adding DAG edge `b_idx -> pi`), while omitting `EmptyBuildGuard` from sibling `is_hash_join_build` stages so star-join dimension builds run concurrently under default `enable_aqe = on`; add `rf_producer_stage[rf_id] -> stage_idx` whenever a scan consumes `rf_id`.
- Mark `must_run_serial = true` on DML, `LOCK_ROWS`, `RECURSIVE_UNION`, `DEPENDENT_JOIN`, `VIRTUAL_SCAN`, subquery/volatile stages, or when `txn` has active uncommitted statement writes.

- [ ] **Step 4: Implement coordinator-driven deadlock-free DAG scheduler in `PipelineExecutor` (`src/execution/pipeline.{hpp,cpp}`)**

Follow Spec §4.4.2:
- Add `Pipeline::SetWorkerBudgetOverride(uint32_t cap)` honored in `Pipeline::Execute()` / `ExecuteParallel()`.
- Add `PipelineExecutor::RunStages(size_t count)` shared by `Execute()` (`count = stages_.size()`) and `ExecuteDependencies()` (`count = stages_.size() - 1`):
  - G1 fast path: if `count <= 1`, `max_parallel_workers <= 1`, `parallel_executor == nullptr`, `InParallelWorker()`, or DAG has no 2 potentially concurrent non-serial stages -> direct `for` loop with zero DAG state allocation.
  - Otherwise: launch up to `min(ready_parallel.size() - 1, W - 1)` sibling stages via `SubmitAsync(fair_key, ...)` with `worker_budget_override = 1`, while coordinator runs 1 stage with `worker_budget_override = max(1, W - active_bg_count)`, serializing `ready_serial` stages only when `active_bg_count == 0`, and unwinding all in-flight background stages cleanly on first error/cancellation.

- [ ] **Step 5: Build and run tests**

Run:
- `cmake --build build --target rocksql_unit_tests -j 4` (0 warnings)
- `ctest --test-dir build -R "Phase54bTest|Phase45b|Phase54a|Union|Cte" --output-on-failure` (PASS)
- `rg -n "dynamic_cast" src/execution/pipeline.cpp` (0 matches)

- [ ] **Step 6: Commit Task 5**

```bash
git add src/execution/operators/scan_operators.hpp src/execution/operators/union_table_func.cpp src/execution/pipeline.hpp src/execution/pipeline.cpp src/execution/pipeline_builder.cpp tests/unit/phase5_4b_test.cpp
git commit -m "feat(exec): add lock-free per-branch UnionState and deadlock-free PipelineExecutor DAG scheduler"
```

---

### Task 6: Yield-on-Full Bounded `ParallelGatherState` for `PullNextChunk()`, Integration/E2E Suites & Roadmap Update

**Files:**
- Modify: `src/execution/pipeline.{hpp,cpp}`
- Modify: `CMakeLists.txt` (add `tests/integration/phase5_4b_integration_test.cpp`)
- Create: `tests/integration/phase5_4b_integration_test.cpp`
- Create: `tests/e2e/test_phase5_4b_radix_dag_gather_fair.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md`
- Test: `tests/unit/phase5_4b_test.cpp`, `tests/integration/phase5_4b_integration_test.cpp`, `tests/e2e/test_phase5_4b_radix_dag_gather_fair.py`

**Interfaces:**
- Consumes: `ParallelExecutor::NextFairKey`, `ParallelExecutor::SubmitAsync` (Task 1), `ParallelSourceRequest::for_streaming_gather` (Task 2), `PipelineExecutor` DAG scheduler (Task 5).
- Produces: `Pipeline::ParallelGatherState` invoked lazily inside `Pipeline::PullNextChunk()` and torn down cleanly by `Pipeline::CloseStream()` / `~Pipeline()`.

- [ ] **Step 1: Write failing streaming Gather unit tests in `tests/unit/phase5_4b_test.cpp`**

Add `Phase54bTest.ParallelGatherYieldOnFullSuspendedPortalsAndPostGatherDrain` (Review Focus #4):
- On a 2-thread `ParallelExecutor`, open **16 concurrent streaming `PipelineExecutor`s** (`ExecuteDependencies()` + 1 `PullNextChunk()` each, suspending all 16 portals simultaneously); then run another parallel query on the SAME 2-thread `ParallelExecutor` and assert it completes immediately (proving **0** pool threads are parked across the 16 suspended portals!).
- Close 8 of the 16 portals early via `CloseStream()` and drain the remaining 8 to `SourceResult::FINISHED`, asserting exact row counts and `MemoryManager::CurrentBytes() == 0`.
- Verify `LEFT` / `FULL` `HashJoin` streaming `PullNextChunk()` transitions cleanly from parallel Gather into post-gather unmatched `Drain()` with exact row parity, and small/AQE-4 stages (`ActualMaterializedRows < min_parallel_rows`) bypass `ParallelGatherState` completely (G1).

- [ ] **Step 2: Implement `ParallelGatherState` inside `Pipeline::PullNextChunk()` and `Pipeline::CloseStream()` (`src/execution/pipeline.{hpp,cpp}`)**

Follow Spec §4.5:
- Admission gate on first `PullNextChunk()` checks `CanParallelizePipeline()`, `!source_->RequiresParallelOrderPreservation()`, `exec_ctx_->parallel_executor != nullptr`, `max_parallel_workers > 1`, `!InParallelWorker()`, AQE-4 `ActualMaterializedRows() >= min_parallel_rows`, AQE-1 empty-build guard, and `CreateGlobalSourceState(req)` with `req.for_streaming_gather = true` yielding `EffectiveWorkers > 1`.
- Allocate `ParallelGatherState` with bounded queue (`capacity = clamp(2 * effective_workers, 4, 16)`, `high_water = capacity`, `low_water = capacity / 2`), pre-allocated chunk free-list (`capacity + effective_workers`), and per-worker `WorkerSlot` running `<= kGatherBurstChunks = 2` chunks per `SubmitAsync(fair_key, ...)` turn, yielding immediately when `ready_queue_.size() >= high_water` (never blocking a pool thread on any CV!).
- Support caller help-execution if `ready_queue_` is empty and no workers are `in_flight`; transition seamlessly into `stream_.source_exhausted = true` post-gather `Drain()` when `NeedsParallelDrain()` operators exist; ensure `CloseStream()` sets `cancelled = true`, waits only for in-flight microsecond bursts on `idle_cv`, closes all worker sources/operators, flushes worker telemetry, and frees `ParallelGatherState`.

- [ ] **Step 3: Add Integration (`tests/integration/phase5_4b_integration_test.cpp`) and E2E (`tests/e2e/test_phase5_4b_radix_dag_gather_fair.py`) suites and update Roadmap**

- `phase5_4b_integration_test.cpp` (register in `CMakeLists.txt`):
  1. `RadixParallelFinalizeParityAcrossHashAggHashJoinAndSort`: `workers=1` vs `workers=4` full SQL parity for large `GROUP BY` (in-memory + spilled `work_mem=64KB`), large `HashJoin` (all 8 join types + RF + spilled), large `ORDER BY` (in-memory + skewed prefix + spilled + `Window`), and `MemoryManager::CurrentBytes() == 0`.
  2. `DagConcurrentStarJoinSnowflakeUnionAndCtes`: star join (`enable_aqe=on`), snowflake RF join, 4-branch `UNION ALL`, independent + chained materialized CTEs, asserting exact results and zero leaks.
  3. `StreamingPortalParallelGatherBackpressureAndSuspendedPortals`: 12 concurrently suspended `Session::ExecutePortal(max_rows=50)` portals over large filtered table + `LEFT JOIN` streaming portal + early `ClosePortal` + `MemoryManager::CurrentBytes() == 0`.
- `test_phase5_4b_radix_dag_gather_fair.py`: live PG wire (`psycopg`) tests for concurrent heavy analytical + short OLTP/hybrid queries, streaming cursor/extended portal fetch & early close, star-join/UNION/CTE DAG execution, and large `HashAgg`/`HashJoin`/`Sort` in-memory + spilled parity with `EXPLAIN ANALYZE`.
- Mark Phase 5.4b `[x] Done` and check off all 4 Phase 5.4b Master Capability Checklist items in `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md`.

- [ ] **Step 4: Run Full Verification Gate**

Run:
1. `rg -n "dynamic_cast" src/execution/pipeline.cpp` -> **0 matches**
2. `cmake --build build -j 4` -> **0 warnings / 0 errors**
3. `ctest --test-dir build -LE e2e -j 4 --output-on-failure` -> **100% PASS**
4. `ctest --test-dir build -L e2e --output-on-failure` -> **100% PASS**

- [ ] **Step 5: Commit Task 6**

```bash
git add CMakeLists.txt src/execution/pipeline.hpp src/execution/pipeline.cpp tests/unit/phase5_4b_test.cpp tests/integration/phase5_4b_integration_test.cpp tests/e2e/test_phase5_4b_radix_dag_gather_fair.py docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md
git commit -m "feat(exec): add Yield-on-Full parallel streaming Gather, Phase 5.4b integration/E2E suites and mark roadmap 5.4b done"
```
