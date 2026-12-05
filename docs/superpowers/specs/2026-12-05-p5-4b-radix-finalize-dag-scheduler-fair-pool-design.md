# Phase 5.4b Design Specification: Radix-Partitioned Parallel Finalize, DAG Pipeline Scheduler, Bounded Streaming Gather & Fair Multi-Query Pool

**Date:** 2026-12-05
**Status:** Approved
**Parent Roadmap:** `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` (Phase 5.4b, Bottleneck **E3-b**)
**Prerequisites:** Phase 5.3a (SwissTable SIMD Hash Table & Vectorized `HashJoin`), Phase 5.3b (Batch `HashAgg` + `AggStateArena` + 16B Prefix MSD Radix `Sort`), Phase 5.4a (Native `GlobalState`/`LocalState` Parallel Contracts & Full-Operator Parallelism)

---

## 1. Intent, Problem Statement & Context

Phase 5.4a established native virtual parallel lifecycle contracts across `PhysicalSource`, `PhysicalOperator`, and `PhysicalSink`, eliminated all `dynamic_cast` parallel allow-lists from `src/execution/pipeline.cpp`, and parallelized every major scan/post-breaker/spilled operator. Four structural scalability and fairness bottlenecks remain in **E3-b**:

1. **Single-Threaded Sink Combine & Finalize Bottleneck**:
   - `HashAggSink::CombineWorkerSinks()` loops sequentially over all worker-local group tables on the coordinator thread, re-hashing every local key into one global `group_ht` (or sequentially copying spilled partition files).
   - `HashJoinBuildSink::CombineWorkerSinks()` (`HashJoinState::CombineBuildStates()`) copies every worker's `build_tuples` row-by-row on the coordinator thread and inserts every row single-threadedly into one global `build_ht` (or sequentially spills into `build_partitions[0..15]`).
   - `SortSink::CombineWorkerSinks()` copies every worker's `in_mem_tuples` row-by-row into one collection, then `SortSink::Finalize()` executes `SortTupleIdsRadix()` single-threadedly (and in spilled mode flushes worker runs sequentially).
2. **Strictly Linear Pipeline Scheduling**:
   - `PipelineExecutor::Execute()` and `ExecuteDependencies()` execute `pipelines_` strictly sequentially in flat topological order, even when a star join has multiple independent dimension `HashJoin` build pipelines, a `UNION [ALL]` has multiple independent branches, or a query defines multiple independent materialized CTEs.
3. **Sequential-Only Streaming Portals (`PullNextChunk()`)**:
   - PG Wire streaming queries and Extended Query portals (`Session::StartStreamingQuery`, `ExecutePortal`) call `Pipeline::PullNextChunk()`, which currently runs strictly single-threaded on the root pipeline. A naive blocking producer queue (`not_full_cv`) is unsafe because concurrent clients suspending `ExecutePortal(max_rows)` would permanently park `ParallelExecutor` threads and deadlock the pool.
4. **FIFO Head-of-Line Blocking & Static Range Skew**:
   - `ParallelExecutor` uses a single global FIFO `std::deque<std::function<void()>>`, allowing a single heavy OLAP query to starve concurrently arriving short parallel queries.
   - `PhysicalSeqScan` (Mode A) and `PhysicalIndexScan` (wide range) partition SST key ranges only once at startup; if one range suffers MVCC skew or concentrated live keys, the straggler worker grinds alone while peer workers sit idle.

**HTAP / OLTP-First Positioning (Guardrails G1 & G2)**:
RockSQL is an OLTP-first database with strong analytical (HTAP) capabilities. Every mechanism introduced in Phase 5.4b MUST enforce:
- **G1 (Zero Overhead on Small / Sequential Stages)**: Sequential stages (`effective_workers <= 1`), single-branch linear pipeline chains, small-cardinality sinks (`< kMinParallelFinalizeRows`), and small/limited streaming portals MUST allocate zero radix partition structures, zero DAG event state, and zero Gather queues — taking the exact existing zero-overhead fast paths.
- **G2 (Admission Thresholds & OLTP Isolation)**: Parallel finalize, parallel streaming gather, and DAG branch concurrency enforce explicit row/width admission thresholds; `ParallelExecutor` remains strictly separate from `PgServer::WorkerPool` and adds cross-query fair scheduling so heavy analytical queries never starve concurrent short queries or OLTP sessions.

---

## 2. Goals, Non-Goals, Anti-Goals & Hard Constraints

### Goals
1. **Multi-Threaded Radix-Partitioned Parallel Finalize** for `HashAggSink`, `HashJoinBuildSink`, and `SortSink` (both in-memory and spilled paths), eliminating the single-threaded combine/build/sort bottleneck on large parallel stages.
2. **Dependency-Driven `PipelineExecutor` DAG Scheduler** executing independent read-only dependency pipelines concurrently (multi-build star joins, `UNION [ALL]` branches, independent materialized CTEs, sibling breaker subtrees) while preserving strict topological dependencies and serialization of stateful/mutating stages.
3. **Deadlock-Free Bounded Yield-on-Full Parallel Gather** inside `Pipeline::PullNextChunk()`, enabling intra-query parallelism for PG Wire streaming queries and `ExecutePortal` with bounded RAM and zero parked pool threads across suspended portals.
4. **Cross-Query Fair Scheduling (`ParallelExecutor` DRR Ring)** and **Skew-Resilient Dynamic Range Splitting / Work-Stealing** in `PhysicalSeqScan` (Mode A) and `PhysicalIndexScan` (wide range) via lexicographic byte-midpoint splitting.

### Non-Goals
- Changing PG Wire result encoding (`QueryResultSink` chunk-backed zero-copy encoding belongs to Phase 5.5a).
- Dynamic cross-operator memory arbitration (`MemoryManager` budget negotiation belongs to Phase 5.5a).
- Out-of-core disk-paged `PhysicalWindowOperator` sliding frames (Phase 5.5a).
- `PhysicalRangeJoin` / `PhysicalAsOfJoin` or new `EXPLAIN ANALYZE` CPU/I/O/Wait sub-timers (Phase 5.5b).
- Introducing new user-facing GUCs unless strictly required (existing `max_parallel_workers_per_gather`, `min_parallel_rows`, `work_mem`, `enable_aqe`, `enable_spill_compression` govern all Phase 5.4b behavior).

### Anti-Goals (Unacceptable Failure Modes)
- **Pool Self-Deadlock**: A `ParallelExecutor` background worker thread MUST NEVER block waiting for another `ParallelExecutor` task to complete (neither via nested `RunParallel`, nor via DAG waits, nor via streaming Gather `not_full_cv`).
- **Portal Suspension Starvation**: Suspending 100 concurrent `ExecutePortal(10)` cursors MUST hold **0** `ParallelExecutor` threads.
- **OLTP Regression**: Point lookups, small-table scans, single-pipeline OLTP DML, and small aggregations (`< kMinParallelFinalizeRows`) MUST incur zero extra heap allocations or mutex locks.
- **Memory or File Descriptor Leaks**: Every query path (including mid-stream `CloseStream()`, cancellation, error, and spill) MUST return `MemoryManager::CurrentBytes() == 0` and unlink all `.spill` files.
- **`dynamic_cast` Regression**: `src/execution/pipeline.cpp` MUST remain at **0 `dynamic_cast` occurrences**.

### Hard Constraints
- Zero compiler warnings under `-Wall -Wextra -Wpedantic` (C++20).
- Bit-exact PostgreSQL semantics across all 8 `HashJoin` types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE`), `NULL`/`NaN`/`-0.0`/`INTERVAL`/`JSONB`, `GROUPING SETS`/`ROLLUP`/`CUBE`, `Sort` stability/NULLS FIRST/LAST, `Window` partition alignment, SSI serializability, and cooperative cancellation (`exec_ctx->CheckCancelled()`).
- All commits remain strictly local on `main` (never `git push`).

---

## 3. Approaches Considered & Selected Architecture

### Axis 1: Radix-Partitioned Parallel Sinks (`HashAgg`, `HashJoinBuildSink`, `SortSink`)
- **Approach 1 (Selected — Deferred Post-Consume Parallel Radix Partitioning & Multi-Partition Finalize)**:
  - During `Consume()`, parallel workers keep their existing lightweight worker-local containers (zero extra per-chunk scatter overhead or `W × P` pre-allocated buffer matrix on small/medium stages — Guardrail G1).
  - After all parallel workers finish `Consume()`, `Pipeline::ExecuteParallel()` invokes a new native virtual hook `PhysicalSink::CombineAndFinalizeParallel(worker_sinks, effective_workers)`.
  - If `effective_workers <= 1`, `ParallelExecutor::InParallelWorker()`, or combined cardinality is below threshold (`< kMinParallelFinalizeRows` / `< kMinParallelFinalizeGroups`), the hook immediately returns `false`, falling straight into the existing single-thread `CombineWorkerSinks()` + `Finalize()` fast path.
  - Otherwise, workers perform parallel hash/prefix classification followed by multi-threaded per-partition finalize across `ParallelExecutor`.
- **Approach 2 (Rejected — Eager `W × P` Radix-Partitioned Sinks from Row 1)**:
  - Every worker maintains `P` hash tables/buffers during `Consume()` before total cardinality is known. Inflates RAM footprint and constant overhead by up to `P×` on small/medium OLTP/hybrid queries, violating Guardrail G1.

### Axis 2: Bounded Parallel Gather for `PullNextChunk()` Streaming Portals
- **Approach 1 (Selected — Yield-on-Full Non-Blocking Bounded Wave Gather)**:
  - `ParallelGatherState` maintains a bounded chunk queue (`capacity = 2 * effective_workers` chunks) and per-worker persistent streaming cursors (`WorkerGatherSlot`).
  - Dispatched pool tasks execute a bounded burst (at most `kGatherBurstChunks = 2` chunks per turn) and **immediately return their pool thread** whenever the queue reaches its high-water mark or the burst ends; `PullNextChunk()` re-dispatches ready workers whenever queue occupancy drops below low-water mark.
  - Guarantees **0 parked pool threads** during suspended portals, bounded memory under Wire backpressure, instant `CloseStream()` teardown, and caller help-execution if the pool is saturated.
- **Approach 2 (Rejected — Blocking Producer Threads on `not_full_cv`)**:
  - Simpler code, but `N` suspended `ExecutePortal(max_rows)` cursors permanently pin all `ParallelExecutor` threads waiting on `not_full_cv`, causing cluster-wide parallel execution deadlock.

### Axis 3: DAG Scheduler & Cross-Query Fair Scheduling
- **Approach 1 (Selected — Per-Query DRR Fair `ParallelExecutor` + Coordinator-Driven Non-Blocking DAG Runner + Byte-Midpoint Work-Stealing)**:
  - `ParallelExecutor` replaces its single FIFO `deque` with a **per-query Deficit Round-Robin (DRR) / Round-Robin scheduler ring** (`QueryQueue` per active `TaskGroup` / `AsyncJob`), giving every concurrently active query fair round-robin worker dispatch.
  - `PipelineExecutor` stores explicit prerequisite edges (`deps`) recorded by `PipelineBuilder`; linear DAGs (width `<= 1`) bypass the DAG scheduler completely (G1). Fork/join DAGs run independent read-only sibling branches concurrently by launching `min(ready - 1, W - 1)` sibling branches on background pool threads (each capped at `1` worker — zero nested pool waits!) while the coordinator thread runs its claimed branch with the remaining budget `max(1, W - active_bg)` (full intra-pipeline parallelism when branches narrow!).
  - `SeqScan` (Mode A) & `IndexScan` (wide range) add a 2-step zero-overlap **steal-request + lexicographic byte-midpoint split** handshake checked once per 1024-row chunk.
- **Approach 2 (Rejected — Nested Blocking `RunParallel` Inside Pool Workers / Separate DAG Thread Pool)**:
  - Nested blocking waits inside pool threads risk deadlock under concurrent queries; spawning a second thread pool doubles thread oversubscription and hurts OLTP tail latency.

---

## 4. Detailed Component Specifications

### 4.1 Component 1: Fair-Share `ParallelExecutor` (`src/execution/parallel_executor.{hpp,cpp}`)

#### 4.1.1 Per-Query Round-Robin Fair Queueing
Replace `std::deque<std::function<void()>> queue_` with an explicit fair-share scheduler ring of active `JobQueue` entries:
- Each active `RunParallel(...)` invocation or async job group registers a lightweight `FairSlot` (containing a `std::deque<std::function<void()>> tasks` and `uint64_t job_id`) in `active_slots_` (protected by `queue_mu_`).
- `WorkerLoop()` advances a round-robin cursor `rr_cursor_` across `active_slots_`, popping **1 task per visit** from the next non-empty `FairSlot`, and removes empty completed `FairSlot`s lazily.
- **Fairness Guarantee**: When heavy Query A enqueues 8 tasks and short Query B arrives immediately after and enqueues 3 tasks, pool threads alternate `A, B, A, B, A, B, ...` instead of draining all of A before starting B.
- **Thread-Local Propagation Preserved**: Every background task continues to propagate coordinator `TimeZoneSpec*`, `ScopedCatalogTxnView::CurrentTxnId()`, and `ScopedSearchPath::Current()` (captured at submission time).

#### 4.1.2 Non-Blocking `AsyncGroup` / `SubmitFairTask` Primitive (For DAG Branches & Streaming Gather)
Expose an internal lightweight handle `ParallelExecutor::FairQueueHandle` (or `SubmitAsync(uint64_t fair_key, TaskContext, std::function<void()> fn)`):
- Allows both `PipelineExecutor`'s DAG scheduler and `Pipeline`'s Yield-on-Full `ParallelGatherState` to enqueue single non-blocking tasks onto the exact same DRR fair-share pool, keyed by a per-query `fair_key` so one query's DAG branches or Gather bursts cannot starve another query.
- **Strict Deadlock-Freedom Invariant**: Every task executed inside `WorkerLoop()` runs under `ScopedParallelWorkerGuard` (`g_in_parallel_worker == true`). While `g_in_parallel_worker == true`:
  - Any nested `RunParallel()` executes strictly inline (`worker_id = 0`, 1 worker).
  - No pool thread ever waits on `done_cv`, `not_full_cv`, or a sibling DAG branch.
- **Shutdown Safety**: `Stop()` drains already-enqueued tasks cleanly (matching existing semantics); if `SubmitAsync` is called when `stopping_ || stopped_`, it returns `false` so callers execute inline on the coordinator thread deterministically.

---

### 4.2 Component 2: Skew-Resilient Dynamic Range Splitting & Work-Stealing (`src/execution/operators/{seq_scan,index_scan}.cpp`, `src/execution/range_split_utils.{hpp,cpp}`)

#### 4.2.1 Prefix-Free Lexicographic Byte-Midpoint Key Splitter (`ComputeMidpointKey`)
Add a pure, allocation-light helper in `src/execution/range_split_utils.{hpp,cpp}`:
```cpp
// Computes a prefix-free separator key `mid` strictly satisfying `lo < mid < hi`
// in unsigned lexicographical byte order such that EVERY proper prefix of `mid`
// is a proper prefix of either `lo` or `hi`, or `std::nullopt` if no such
// separator exists (e.g. `lo >= hi` or adjacent fixed-width keys).
[[nodiscard]] std::optional<std::string> ComputeMidpointKey(
    std::string_view lo, std::string_view hi);
```
**Why Prefix-Freeness Matters (`TxnIterator` Invariant — Design Call)**:
`TxnIterator` (`src/txn/txn_iterator.{hpp,cpp}`, deliberately left unmodified) passes `end_key` directly to RocksDB as `ReadOptions::iterate_upper_bound`, relying on the invariant that no valid logical key `K < end_key` is a proper prefix of `end_key` (otherwise `K || ~commit_ts > end_key` would silently skip `K`). By ensuring every proper prefix of `mid` is already a proper prefix of `lo` or `hi` (and never appending synthetic bytes beyond `lo` when `lo` could be a complete logical key), `mid` is guaranteed 100% prefix-free for every `KeyCodec` table and index keyspace with zero changes to `src/txn/txn_iterator.cpp`.

**Exact Byte-Arithmetic Rules**:
1. If `lo >= hi`, return `std::nullopt`.
2. Find the first byte index `i` where `lo` and `hi` differ (up to `min(lo.size(), hi.size())`):
   - **Case A** (`i < lo.size()` and `i < hi.size()`, so `uint8_t(lo[i]) < uint8_t(hi[i])`):
     - Let `a = static_cast<uint8_t>(lo[i])`, `b = static_cast<uint8_t>(hi[i])`.
     - If `b - a >= 2`: `mid = lo.substr(0, i) + char((a + b) / 2)`. (Length `i + 1`; every proper prefix has length `<= i` and matches `lo[0..i-1]`.)
     - If `b - a == 1`:
       - **Subcase A1**: Search `j` in `[i + 1, lo.size())` for the first byte with `uint8_t(lo[j]) < 0xFF`. If found, `mid = lo.substr(0, j) + char((uint8_t(lo[j]) + 0x100) / 2)`. (Length `j + 1 <= lo.size()`; every proper prefix is a proper prefix of `lo`.)
       - **Subcase A2**: Otherwise, search `j` in `[i + 1, hi.size())` for the first byte with `uint8_t(hi[j]) > 0x00`. If found, `mid = hi.substr(0, j) + char(uint8_t(hi[j]) / 2)`. (Length `j + 1 <= hi.size()`; every proper prefix is a proper prefix of `hi`.)
       - **Subcase A3**: Neither exists (e.g. adjacent fixed-width keys `Key(id=1)` vs `Key(id=2)`, or `...[a][0xFF...]` vs `...[a+1][0x00...]`). Return `std::nullopt` — do **not** append synthetic bytes past `lo.size()`.
   - **Case B** (`i == lo.size() < hi.size()`, i.e. `lo` is a strict prefix of `hi`, such as `table_prefix` vs a full key):
     - Search `j` in `[lo.size(), hi.size())` for the first byte with `uint8_t(hi[j]) > 0x00`.
     - If found: `mid = hi.substr(0, j) + char(uint8_t(hi[j]) / 2)`. (Length `j + 1 <= hi.size()`; every proper prefix is a proper prefix of `hi`, `mid.size() > lo.size()` so `mid > lo`, and `mid[j] < hi[j]` so `mid < hi`.)
     - If all bytes in `hi[lo.size() ..)` are `0x00`: return `std::nullopt`.
3. Verify `lo < mid && mid < hi` before returning `mid`.

#### 4.2.2 Shared `DynamicRangeQueue` (Zero-Overlap Split Handshake & Streaming-Safe Wait Policy)
Add `bool for_streaming_gather = false;` to `ParallelSourceRequest` (`src/execution/operator_base.hpp`). Both `SeqScanGlobalState` (Mode A) and `IndexScanGlobalState` (wide-range mode) embed a `DynamicRangeQueue` configured with `allow_wait = !req.for_streaming_gather`:
- **Initial Over-Partitioning**: When `CollectRangeSplitKeys` produces `>= 1` split (Mode A active) and initial `ranges.size() < effective_workers * 4`, sub-split initial ranges using `ComputeMidpointKey` up to `effective_workers * 4` morsels (capped by a max split depth of 4).
  - *Note*: For `PhysicalSeqScan`, Mode A still requires at least 1 RocksDB SST interior split so tiny MemTable-only tables remain on Mode B / sequential G1 fast path.
- **2-Step Split Handshake + Proactive Split**:
  - `DynamicRangeQueue` tracks `std::deque<KeyRange> pending` under `mu`, `std::atomic<size_t> pending_count`, plus `ActiveSlot[effective_workers]` (`std::atomic<bool> active{false}`, `std::atomic<uint64_t> rows_scanned{0}`, `std::atomic<bool> steal_requested{false}`, `std::atomic<uint32_t> splits_done{0}`).
  - An RAII guard in each worker clears `slots[wid].active = false` and calls `cv.notify_all()` unconditionally on range completion, `Close()`, or error.
  - **Normal Scan Path (Zero Lock Per Row)**:
    - A worker claims `[local_start, local_end)` from `pending`, marks `slots[wid].active = true`, opens `range_iter_ = txn->ScanRangeNoSsi(local_start, local_end)`.
    - After emitting a full `kStandardVectorSize` (1024-row) chunk (while `range_iter_->Valid()` is paused at the **next unconsumed key** `next_key = range_iter_->Key()`):
      1. Worker checks `(slots[wid].steal_requested.load(std::memory_order_relaxed) || (pending_count.load(std::memory_order_relaxed) < effective_workers && rows_in_range >= kMinRowsBeforeSteal))` (relaxed atomic loads once per 1024 rows!).
      2. If true AND `slots[wid].splits_done < kMaxDynamicSplitsPerWorker` (`8`):
         - Worker calls `ComputeMidpointKey(next_key, local_end)`.
         - If a valid prefix-free `mid` is produced (strictly `next_key < mid < local_end`):
           - Worker shrinks its OWN `local_end = mid` (checking `range_iter_->Key() < local_end` before consuming each subsequent row — zero RocksDB re-seek!).
           - Worker pushes `{mid, old_end}` onto `pending` under `mu`, increments `pending_count` and `splits_done`, clears `steal_requested = false`, and calls `cv.notify_one()`.
         - Otherwise clears `steal_requested = false` and calls `cv.notify_all()`.
  - **Idle Thief Path (Design Call — Strictly Non-Blocking in Streaming Portals)**:
    - When `pending` is empty:
      - If `!allow_wait` (`ParallelGatherState` streaming portals): **NEVER wait on `cv`**. Return `SourceResult::FINISHED` immediately (streaming portals get skew balance from `4×` initial over-partitioning plus wait-free proactive splitting above, guaranteeing **0 parked pool threads** even across 100 suspended portals!).
      - If `allow_wait` (`Pipeline::ExecuteParallel()` blocking stage, where every `slots[v].active == true` victim is guaranteed actively running on an OS thread): scan `slots[0 .. W-1]` for the active victim with the largest `rows_scanned >= kMinRowsBeforeSteal` (`2048`) and `splits_done < kMaxDynamicSplitsPerWorker`. Set `slots[victim].steal_requested.store(true, std::memory_order_release)` and wait on `cv.wait_for(lk, 2ms, ...)` while any splittable active victim remains (checking `exec_ctx->CheckCancelled()` on every wakeup and exiting immediately once `pending` is non-empty, `cancelled`, or no splittable active victims remain).
- **Correctness Invariant**: Victim owns its own `local_end` exclusively and only splits strictly AFTER `next_key` (never touching already-emitted keys `< next_key`). Therefore `[start, mid)` and `[mid, old_end)` are **100% disjoint, prefix-free, and cover `[start, old_end)` completely** with zero duplicates and zero missed rows.

---

### 4.3 Component 3: Radix-Partitioned Parallel Sinks & Multi-Threaded Parallel Finalize

#### 4.3.1 Native `PhysicalSink` Virtual Contract (`src/execution/operator_base.hpp`)
Add one clean virtual method on `PhysicalSink`:
```cpp
// Optional parallel combine + finalize contract (Phase 5.4b).
// Called by `Pipeline::ExecuteParallel()` AFTER all worker stages (and any
// Step 6a/6b post-parallel drains) have completed and worker sinks hold their
// final local states.
//   - Returns `true` if the sink completed BOTH combining `worker_sinks` AND
//     `Finalize()` internally (typically via multi-threaded Radix-partitioned
//     finalize). Caller skips sequential `CombineWorkerSinks()` + `Finalize()`.
//   - Returns `false` (default) to fall back to standard `CombineWorkerSinks()`
//     followed by `Finalize()` (used by non-radix sinks and by Guardrail G1/G2
//     small-cardinality bypasses).
//   - On error, MUST clean up all worker sinks and coordinator state cleanly.
[[nodiscard]] virtual Result<bool> CombineAndFinalizeParallel(
    std::vector<std::unique_ptr<PhysicalSink>>* /*worker_sinks*/,
    uint32_t /*effective_workers*/) {
  return false;
}
```
In `Pipeline::ExecuteParallel()` (Step 7, replacing the unconditional sequential `CombineWorkerSinks()` + `Finalize()`):
- Call `sink_->CombineAndFinalizeParallel(&worker_sinks, max_workers_used)` (recording combined wall-clock time into `sink_plan_node_` telemetry when `telemetry_ != nullptr`).
- If it returns `true`: clear `worker_sinks` and finish Step 7!
- If it returns `false`: run the exact existing `sink_->CombineWorkerSinks(&worker_sinks)` + `sink_->Finalize()`.
- **Zero `dynamic_cast` in `pipeline.cpp`** preserved!

#### 4.3.2 `TupleDataCollection` Supporting Utilities (`src/execution/tuple_data_collection.{hpp,cpp}`)
Add two small, strictly-tracked utilities:
1. `void TupleDataCollection::RebindTracker(MemoryTracker* new_tracker) noexcept`:
   - Atomically transfers `tracked_bytes_` from old `tracker_` (`Release(tracked_bytes_)`) to `new_tracker` (`Reserve(tracked_bytes_)`) and updates `tracker_ = new_tracker`. Enables zero-copy ownership transfer of completed worker/partition `TupleDataCollection`s into coordinator `HashAggState` / `SortState` with exact `MemoryManager::CurrentBytes()` accounting!
2. `static void TupleDataCollection::GatherColumnsFromRowPtrs(const RowLayout& layout, std::span<const uint8_t* const> row_ptrs, size_t src_col_offset, size_t col_count, DataChunk* dst, size_t dst_row_offset, size_t dst_col_offset)`:
   - Factored directly out of `TupleDataCollection::GatherColumns()` (so `GatherColumns()` resolves `row_ids` into `ptr_scratch` and delegates to `GatherColumnsFromRowPtrs`, zero duplicated code!). Allows `SortSource` (over `chunked_tuples`) and `HashJoinState` (over `in_mem_partitions[0..15]`) to reuse the exact column-major vectorized gather kernel!

#### 4.3.3 Radix-Partitioned Parallel Finalize for `HashAggSink` (`src/execution/operators/hash_agg.cpp`)
- **Admission Thresholds (Guardrails G1/G2)**:
  - `kMinParallelFinalizeGroups = 2048` (combined groups across coordinator + workers).
  - Return `false` (fall back to existing sequential path) whenever:
    - `effective_workers <= 1`, OR `exec_ctx_ == nullptr`, OR `exec_ctx_->parallel_executor == nullptr`, OR `ParallelExecutor::InParallelWorker()`, OR
    - `state_->NumKeyCols() == 0` (ungrouped global aggregate — O(W) single-row merge is microseconds), OR
    - `!any_spilled && total_local_groups < kMinParallelFinalizeGroups`.
- **In-Memory Parallel Radix Finalize (`!any_spilled`)**:
  - `constexpr size_t kRadixParts = HashAggState::kNumPartitions` (`16`).
  - **Phase 1 (Parallel Hash & Index Scatter)**: Include coordinator `state_` (if non-empty) plus all non-empty worker `HashAggState*` in `inputs[0 .. M-1]`. Run `ParallelExecutor::RunParallel(min(effective_workers, M), ...)` where each input `i` hashes its own `group_keys` with `HashSeedForDepth(0)` and populates `part_refs[i][p]` (`std::vector<GroupRef{uint32_t gid, uint64_t hash}>`, zero row/state copy!).
  - **Phase 2 (Parallel Partition Merge & Finalize)**: Run `ParallelExecutor::RunParallel(effective_workers, ...)` claiming partitions `p ∈ [0 .. 15]` via atomic `next_part`.
    - Worker constructs a partition-local `HashAggState` with `work_mem_override = max(kMinWorkMemBytes, parent_work_mem / effective_workers)` and `spill_dir = state_->spill_dir` (copied explicitly!).
    - Iterates `i ∈ [0 .. M-1]` and each `GroupRef{gid, hash}` in `part_refs[i][p]`: probes partition-local `group_ht`, merges using `combine_batch` (fixed-size aggs) and immediate `combine` (dynamic-byte aggs), and if partition `p` exceeds its local `work_mem`, freezes and spills ONLY partition `p` into partition-local `partial_agg_partitions[0..15]` (recursive depth-1 spill).
    - If partition `p` stayed in memory: materializes its finalized output rows directly into `part_results[p]` (`TupleDataCollection`), records `part_peak_bytes[p]`, and destroys the temporary `group_ht`/`state_arena`/`groups` immediately (minimizing peak RAM!).
    - If partition `p` spilled: flushes its resident groups + partial files into `part_pending[p]` (`std::vector<PendingPartition>`).
  - **Phase 3 (O(P) Coordinator Assembly)**:
    - Destroy all `worker_sinks` (and coordinator `state_->DestroyActiveGroups()`).
    - Move all non-empty `part_results[p]` into `state_->partitioned_results` (`std::vector<std::unique_ptr<TupleDataCollection>>`), calling `RebindTracker(&state_->tracker)` on each (zero row copy!).
    - Move any spilled `part_pending[p]` into `state_->pending_partitions` (setting `state_->spilled = true` if non-empty).
    - Fold peak memory & spill deltas once into telemetry, set `state_->finalized = true`, return `true`.
- **Spilled Parallel Radix Combine (`any_spilled`)**:
  - **Phase 1**: Run `ParallelExecutor::RunParallel` over `inputs[0 .. M-1]` so each worker spills its own resident groups into worker-local `partial_agg_partitions[0..15]` concurrently!
  - **Phase 2**: Pre-allocate `state_->partial_agg_partitions[0..15]` and `state_->sink_partitions[0..15]` on coordinator; run `ParallelExecutor::RunParallel` claiming `p ∈ [0..15]` via atomic counter so each worker concatenates all workers' partition `p` files into `state_->partial_agg_partitions[p]` and `state_->sink_partitions[p]` concurrently (zero contention across distinct `p`)!
  - **Phase 3**: Clean up workers, run `Finalize()` (which flushes the 16 combined partition files into `state_->pending_partitions` for parallel `HashAggSource` draining) and return `true`.
- **`HashAggSource` Partitioned-Results Support**:
  - Add `std::vector<std::unique_ptr<TupleDataCollection>> partitioned_results` on `HashAggState`.
  - `HashAggState::ActualOutputRows()` returns the sum of `active_results->RowCount()` + all `partitioned_results[i]->RowCount()` when `!spilled && pending_partitions.empty()`.
  - Sequential `HashAggSource::GetData()` drains `active_results` (if any) then `partitioned_results[part_idx_]` using `(part_idx_, cursor_)` with `GatherRangeToChunk`.
  - Parallel `HashAggSource` (`CreateGlobalSourceState` / `CreateWorkerSource`) builds a flat morsel table of `(TupleDataCollection* coll, uint64_t start_row, uint64_t end_row)` ranges across `partitioned_results` so downstream parallel consumers stream lock-free at full speed!

#### 4.3.4 Radix-Partitioned Parallel Finalize for `HashJoinBuildSink` (`src/execution/operators/hash_join.cpp`)
- **Admission Thresholds (Guardrails G1/G2)**:
  - `kMinParallelFinalizeRows = 4096` (combined build rows across coordinator + workers).
  - Return `false` (keep single global `build_ht`, 0 partitioned memory) whenever `effective_workers <= 1`, `exec_ctx_->parallel_executor == nullptr`, `ParallelExecutor::InParallelWorker()`, or `(!any_spilled && total_build_rows < kMinParallelFinalizeRows)`.
- **Partitioned In-Memory Build State (`HashJoinState::BuildPartition`)**:
  - Add `struct BuildPartition` inside `HashJoinState`:
    ```cpp
    struct BuildPartition {
      std::unique_ptr<TupleDataCollection> build_tuples;
      LinearProbingHashTable build_ht;
      std::vector<KeyBucket> key_buckets;
      std::vector<uint64_t> next_in_chain;
      std::unique_ptr<std::atomic<uint8_t>[]> build_matched;
      size_t build_matched_count = 0;
    };
    ```
  - Only allocated (`in_mem_partitions.resize(kNumPartitions)`) when `use_partitioned_build == true` (Guardrail G1: `in_mem_partitions` stays empty on all sequential / `< 4096`-row joins!).
  - **Packed Build Row ID Encoding** (when `use_partitioned_build == true`):
    - `constexpr uint32_t kPartShift = 56;` `constexpr uint64_t kPartRowMask = (uint64_t{1} << 56) - 1;`
    - `PackPartRowId(part_idx, local_row_id) = (uint64_t{part_idx} << 56) | local_row_id`.
    - Because `part_idx ∈ [0..15]`, the top byte is `0x00..0x0F`, strictly disjoint from `kNoNext == kNullRowId == UINT64_MAX` (`0xFF...FF`)!
- **In-Memory Parallel Build (`!any_spilled` and combined estimated bytes `<= work_mem`)**:
  - **Phase 1 (Parallel Hash & Partition Classify)**: Run `ParallelExecutor::RunParallel` across non-empty worker states `locals[0 .. M-1]`. Each worker scans its own `build_tuples`, detects disqualified NULL keys (recording `has_null_key` and collecting `null_key_rows` if `build_outer`), computes `h = HashCompactRowRange(..., seed0)`, and appends `{row_id, h}` to `worker_part_refs[w][PartitionOfHash(h)]`.
  - **Phase 2 (Parallel Partition Build)**: Pre-size `state_->in_mem_partitions[16]` (each bound to a partition-local `MemoryTracker` or atomic reservation, later transferred via `RebindTracker` + `SyncAuxTrackedBytes`). Run `ParallelExecutor::RunParallel(effective_workers, ...)` claiming `p ∈ [0..15]` via atomic `next_part`:
    - For every worker `w` and `{row_id, h}` in `worker_part_refs[w][p]`: appends compact row into `part.build_tuples`, inserts into `part.build_ht` + `part.key_buckets` + `part.next_in_chain` (with exact same FIFO chain order per key!).
    - Allocates `part.build_matched` (zero-initialized `std::atomic<uint8_t>[]`) if `state_->build_outer`.
    - Populates partition-local `RuntimeFilterState`s (if `!rf_builds.empty()`, using exact canonical hashes & values for partition `p`).
  - **Phase 3 (Coordinator Finish)**:
    - Copy any `build_outer` disqualified NULL-key build rows into `state_->build_tuples` (and allocate `state_->build_matched` sized to `state_->build_tuples->RowCount()`).
    - Merge the `<= 16` partition-local `RuntimeFilterState`s into each `rf_builds[idx]` via `RuntimeFilterState::MergeFrom()` and publish them into `exec_ctx_->runtime_filters`.
    - Transfer partition trackers to `state_->tracker`, set `state_->use_partitioned_build = true`, `state_->build_finalized = true`, clean up worker states, report telemetry, return `true`.
- **Spilled Parallel Build (`any_spilled` or combined resident bytes `> work_mem` with `!spill_dir.empty()`)**:
  - **Phase 1**: Run `ParallelExecutor::RunParallel` over `locals[0 .. M-1]`: every non-spilled worker serializes & partitions its own `build_tuples` into worker-local `build_partitions[0..15]`, `null_key_build_file`, and worker-local `spilled_rf_states` concurrently!
  - **Phase 2**: Pre-allocate `state_->build_partitions[0..15]`; run `ParallelExecutor::RunParallel` claiming `p ∈ [0..15]` to concatenate all workers' `build_partitions[p]` files into `state_->build_partitions[p]` concurrently!
  - **Phase 3**: Concatenate workers' `null_key_build_file` (if `build_outer`), merge worker `spilled_rf_states` via `RuntimeFilterState::MergeFrom()`, flush & publish RFs, clean up workers, set `state_->spilled = true`, `state_->build_finalized = true`, return `true`.
- **Probe & Drain Integration (`use_partitioned_build == true`)**:
  - `ProbeKeysBatch`: when `use_partitioned_build == true`, after `HashVectorTupleBatch` computes `probe_hashes[r]`, route each valid row `r` to `part = in_mem_partitions[PartitionOfHash(probe_hashes[r])]` for `PrefetchGroup`, `FindSingleHashCandidate`, and chain head lookup, storing `PackPartRowId(p, head_local_id)` in `local->probe_heads[r]`!
  - `NextInChain(packed_id)` / `BuildRowPtr(packed_id)` / `MarkBuildMatched(packed_id)` / `GatherBuildColumns(packed_ids, ...)`: single branch on `use_partitioned_build` (when `false`, zero-overhead direct access to `build_tuples`/`next_in_chain`/`build_matched`; when `true`, unpack `p = id >> 56`, `lid = id & kPartRowMask` and index `in_mem_partitions[p]`, using `TupleDataCollection::GatherColumnsFromRowPtrs`).
  - `HashJoinProbeOp::Drain()` (in-memory `LEFT`/`FULL`): iterates unmatched rows across `in_mem_partitions[0..15]` followed by `state_->build_tuples` (NULL-key build rows).
  - All 8 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE`) work identically!

#### 4.3.5 Radix-Partitioned Parallel Finalize for `SortSink` (`src/execution/operators/sort.cpp`)
- **Admission Thresholds (Guardrails G1/G2)**:
  - `kMinParallelFinalizeRows = 4096` (combined rows across coordinator + workers).
  - Return `false` whenever `effective_workers <= 1`, `exec_ctx_->parallel_executor == nullptr`, `ParallelExecutor::InParallelWorker()`, `order_specs.empty()`, or `(!any_spilled && total_rows < kMinParallelFinalizeRows)`.
- **In-Memory Zero-Copy Parallel MSD Radix Sort (`!any_spilled` and combined tracked bytes + radix scratch `<= work_mem` and `plan.active_bytes > 0`)**:
  - **Zero-Copy Worker Collection Transfer**: Move all non-empty worker `in_mem_tuples` (and coordinator `in_mem_tuples`, if non-empty) into `state_->chunked_tuples` (`std::vector<std::unique_ptr<TupleDataCollection>>`), calling `RebindTracker(&state_->tracker)` on each — **zero row copying**!
  - **Packed Row ID**: `PackSortRowId(chunk_idx, local_row_id) = (uint64_t{chunk_idx} << 48) | local_row_id` (supports up to 65,535 chunks and `2^48 - 1` rows per chunk). `SortState::RowPtrAt(uint64_t id)` checks `if (!chunked_tuples.empty()) return chunked_tuples[id >> 48]->RowPtr(id & kSortRowMask); else return in_mem_tuples->RowPtr(id);`.
  - **Phase 1 (Parallel Prefix Encoding & Local 256-Bin Histograms)**:
    - Reserve `entries(total_rows)` tracked via `TrackerBytesGuard`. Compute per-worker prefix offset `base_offset[w]`.
    - Run `ParallelExecutor::RunParallel` across workers `w ∈ [0 .. M-1]`: worker `w` encodes `SortKeyEntry{EncodeSortPrefix16(...), PackSortRowId(w, r)}` into a worker-local `temp_entries[w]` and counts its 256-bin byte-0 histogram `hist[w][0..255]`.
  - **Phase 2 (Prefix Sum & Parallel Lock-Free 256-Bucket Scatter)**:
    - Coordinator computes global `bucket_start[0..255]`, `bucket_count[0..255]`, and per-worker write cursors `write_pos[w][b] = bucket_start[b] + sum_{k < w} hist[k][b]` in O(256 × W).
    - Run `ParallelExecutor::RunParallel` across `w ∈ [0 .. M-1]`: worker `w` scatters `temp_entries[w]` directly into `entries[write_pos[w][b]++]` — **100% lock-free, zero overlap, preserving deterministic worker-order stability**! Free `temp_entries` immediately after scatter.
  - **Phase 3 (Parallel Per-Bucket `MsdRadixSort` + Permutation Extraction)**:
    - Reserve `state_->sorted_perm.resize(total_rows)`.
    - Run `ParallelExecutor::RunParallel(effective_workers, ...)` claiming non-empty buckets `b ∈ [0..255]` via atomic `next_bucket` (sorted in **descending bucket-size order** — LPT scheduling — so a large skew bucket starts FIRST and never causes a tail straggler!).
    - Each worker allocates one reusable `local_scratch` sized to the first bucket it claims (growing if needed), calls `MsdRadixSort(entries, local_scratch, bucket_start[b], bucket_end[b], /*byte_idx=*/1, plan.active_bytes, plan.prefix_exact, row_ptr_fn, layout, specs)`, and writes `state_->sorted_perm[i] = entries[i].row_id` directly for `i ∈ [bucket_start[b], bucket_end[b])`!
    - *Skew Sub-Bucket Protection*: If `total_rows >= 16384` and a single byte-0 bucket holds `> 50%` of all rows and `plan.active_bytes >= 2`, perform a single-pass byte-1 split of that dominant bucket into 256 sub-buckets before the LPT parallel sort loop so even skewed prefixes (e.g. timestamps sharing the same leading byte) parallelize cleanly!
  - **Phase 4**: Set `state_->total_rows = total_rows`, `state_->finalized = true`, report telemetry, return `true`.
  - **`SortSource` Integration**: Update `SortSource::GetData`, `SortSource::CreateGlobalSourceState` (including `Window` partition boundary snapping via `RowPtrAt`), and `SortWorkerSource::GetData` to use `SortState::RowPtrAt()` + `TupleDataCollection::GatherColumnsFromRowPtrs()` seamlessly.
- **Spilled Parallel Run Flush (`any_spilled` or combined bytes `> work_mem` with `!spill_dir.empty()`)**:
  - **Phase 1**: Run `ParallelExecutor::RunParallel` over coordinator (if non-empty) + all worker sinks so every worker sorts & writes its remaining `in_mem_tuples` via `FlushInMemoryRun()` **concurrently**!
  - **Phase 2**: Coordinator transfers all flushed `SequentialSpillFile` handles & `SortRun` metadata into `state_` in O(W), compacts runs (running independent `<= 32`-run compaction groups in parallel when `runs.size() > 2 * kMaxMergeFanIn`), opens the K-way merge heap, reports telemetry, sets `state_->finalized = true`, returns `true`.

---

### 4.4 Component 4: Dependency-Driven `PipelineExecutor` DAG Scheduler (`src/execution/pipeline.{hpp,cpp}`, `src/execution/pipeline_builder.cpp`, `src/execution/operators/union_table_func.cpp`)

#### 4.4.1 Explicit DAG Representation in `PipelineBuilder` & `PipelineExecutor`
- Replace flat `std::vector<std::unique_ptr<Pipeline>>` dependency semantics with:
  ```cpp
  struct PipelineStage {
    std::unique_ptr<Pipeline> pipeline;
    std::vector<size_t> deps;       // Prerequisite stage indices in `stages_`
    bool must_run_serial = false;   // True for DML, LockRows, RecursiveUnion, volatile/subquery stages
  };
  ```
- **Exact Dependency Capture Rules in `PipelineBuilder`**:
  - `BuildPipelineChain` / `BuildRootComponents` accepts `std::vector<size_t>* out_direct_deps` (returning the stage indices directly consumed by the current chain):
    - **HashJoin & AQE-1 `EmptyBuildGuard` / Snowflake RF Reconciliation (Design Call)**:
      - `build_child` emits its build pipeline index `b_idx` (whose `deps` are only its own build-side child deps, marked `is_hash_join_build = true`); `probe_child` emits its own `probe_deps`; current chain adds `b_idx` + `probe_deps` to `out_direct_deps`.
      - **AQE-1 `EmptyBuildGuard` Scoping**: When `probe_skip_eligible` holds, attach `EmptyBuildGuard(state)` to:
        1. The direct probe pipeline (`out_guards`, so the probe scan — e.g. `Fact` in a star join — still short-circuits immediately when `D1` is empty), AND
        2. Any non-`HashJoin`-build probe-side breaker dependency pipeline (`!stage.is_hash_join_build`, e.g. `HashAgg`/`Sort`/`Distinct` in `small_empty JOIN HashAgg(big_probe)`), adding a DAG edge `b_idx -> pi` for every stage `pi` receiving `EmptyBuildGuard(state)` (zero C++ data race on `HashJoinState` and 100% preservation of existing `Phase45bAqeTest`).
        3. **Omit** `EmptyBuildGuard(state)` from sibling `HashJoin` build pipelines (`stage.is_hash_join_build == true`) so multi-way `INNER`/`SEMI` star-join dimension builds (`D1`, `D2`, `D3`) remain independent and execute concurrently under default `enable_aqe = on`!
      - **Runtime Filter Producer -> Consumer DAG Edges (Snowflake Joins)**: Record `rf_producer_stage[rf_id] = b_idx` in a builder-local map; whenever a lowered `SeqScan`/`IndexScan` consumes `rf_id` (including inside an inner `HashJoin`'s build side on a snowflake join), add `rf_producer_stage[rf_id]` to that stage's `deps` so Runtime Filters are guaranteed published before any scan reading them starts!
    - **UNION (`PhysicalUnionNode`)**: Upgrade `UnionState` to store per-branch slots `std::vector<std::vector<std::vector<Value>>> branch_rows` (sized to `children.size()` at build time) + `std::atomic<uint32_t> completed_branches{0}`. Each branch `bi` gets a `UnionSink(state, branch_idx = bi, total_branches)` writing lock-free into `state->branch_rows[bi]` (preserving exact deterministic branch order `0 .. B-1` in `UnionSource`!). Each branch pipeline records only its own child deps, and the consumer chain adds all branch pipeline indices to `out_direct_deps`. Result: all `UNION` branches execute concurrently with zero contention!
    - **CTE Anchor (`PhysicalCteAnchorNode`)**: Records `cte_producer_stage_idx[cte_id] = prod_idx` in a builder-local map; `CTEScan` adds `cte_producer_stage_idx[cte_id]` to `out_direct_deps`! Result: independent materialized CTEs (`WITH a AS MATERIALIZED (...), b AS MATERIALIZED (...)`) have disjoint deps and execute concurrently, while chained CTEs (`b` referencing `a`) strictly respect `a -> b`!
    - **SetOp (`INTERSECT`/`EXCEPT`)**: Right sink probes left state, so `right_pipe` strictly depends on `left_pipe_idx`; consumer depends on `right_pipe_idx`.
    - **NestedLoopJoin**: Build pipeline is a dep of probe pipeline; independent sibling builds run concurrently.
    - **Breaker Operators (`Sort`, `TopN`, `HashAgg`, `Distinct`)**: Breaker sink pipeline depends on its child's `out_direct_deps`; parent chain depends on the breaker sink pipeline index.
    - **Serialization Marking (`must_run_serial = true`)**: Automatically set on any pipeline containing DML (`INSERT`/`UPDATE`/`DELETE`), `LOCK_ROWS`, `RECURSIVE_UNION`, `SUBQUERY` / `InitPlan` / `SubPlan`, `DEPENDENT_JOIN`, `VIRTUAL_SCAN`, or `VOLATILE` expressions (reusing `aqe_safety_gates` audit helpers), plus any stage when `Transaction` has active uncommitted statement writes or `exec_ctx->max_parallel_workers <= 1`.

#### 4.4.2 Coordinator-Driven Deadlock-Free DAG Execution
- **Guardrail G1 Fast Path**: Compute `max_parallel_width` over stages `[0 .. count)` (where `count = stages_.size()` in `Execute()`, or `stages_.size() - 1` in `ExecuteDependencies()`). If `count <= 1`, or no two non-serial stages can ever be ready simultaneously (pure linear chain), or `exec_ctx_->parallel_executor == nullptr`, or `exec_ctx_->max_parallel_workers <= 1`, or `ParallelExecutor::InParallelWorker()`: execute the exact existing `for` loop with **zero DAG mutex/CV/queue allocation**!
- **Concurrent DAG Scheduler (When Fork/Join Width `>= 2`)**:
  - Maintain `in_degree[i]`, `dependents[i]`, `ready_serial` queue, `ready_parallel` queue, `active_bg_count`, and latched `first_error` under `dag_mu` + `dag_cv`.
  - Let `W = clamp(exec_ctx_->max_parallel_workers, 1, parallel_executor->max_concurrency())`.
  - **Deadlock-Free Scheduling Loop (on Coordinator Thread)**:
    1. If `ready_parallel` has `>= 2` stages and `W >= 2`: dispatch up to `min(ready_parallel.size() - 1, W - 1)` sibling stages onto `ParallelExecutor` via `SubmitAsync(fair_key, ...)`. Each background stage runs with `worker_budget_override = 1` (and inside `WorkerLoop`, `g_in_parallel_worker == true` enforces zero nested pool blocking!).
    2. Coordinator claims 1 stage from `ready_parallel` and executes it on the coordinator thread with `worker_budget_override = max(1, W - active_bg_count)`:
       - When `K == 1` stage is ready (e.g. final root probe pipeline or lone heavy build), coordinator runs it with **full `W`-worker intra-pipeline parallelism**!
       - When `K >= 2` stages are ready, coordinator runs branch 0 with remaining budget while `min(K - 1, W - 1)` background threads run sibling branches concurrently!
    3. When a `ready_serial` stage is next: wait for `active_bg_count == 0` under `dag_cv`, then run the serial stage exclusively on the coordinator thread.
    4. On completion of any stage `u`, decrement `in_degree[v]` for each `v ∈ dependents[u]` and push newly zero-in-degree stages into `ready_parallel` / `ready_serial` (notifying `dag_cv`).
    5. On first error or `exec_ctx_->CheckCancelled()`, set `aborted = true`, stop launching new stages, wait for all in-flight `active_bg_count == 0` to unwind cleanly, and return `first_error`.
- **Per-Pipeline Worker Cap**: Add `Pipeline::SetWorkerBudgetOverride(uint32_t cap)` (`0` = use `exec_ctx_->max_parallel_workers`), honoring the exact DAG budget during `Execute()`.

---

### 4.5 Component 5: Bounded Yield-on-Full Parallel Gather for `PullNextChunk()` (`src/execution/pipeline.{hpp,cpp}`)

#### 4.5.1 Admission Gate (Guardrails G1/G2)
On the first `Pipeline::PullNextChunk()` call (before initializing sequential `StreamState`), evaluate `ShouldUseParallelGather()`:
- Require ALL of:
  1. `CanParallelizePipeline() == true` (excluding `RequiresParallelOrderPreservation()` — e.g. `SortSource` without downstream heavy unordered work stays on sequential O(1) `GatherRangeToChunk`, OR wait: if `SortSource -> PhysicalWindowOperator` has `!partition_by_.empty()`, `SortSource` is NOT order-preserving for final output unless an explicit outer `ORDER BY` exists, which adds a second `Sort` breaker anyway; to be 100% PG-exact, skip Gather whenever `source_->RequiresParallelOrderPreservation()` is true!).
  2. `exec_ctx_ != nullptr && exec_ctx_->parallel_executor != nullptr && exec_ctx_->max_parallel_workers > 1 && !ParallelExecutor::InParallelWorker()`.
  3. No `PhysicalLimit` operator in `operators_` (note: `PhysicalLimit` is already excluded by `CanParallelizePipeline()` because `PhysicalLimit::SupportsParallel() == false`!).
  4. `ActualMaterializedRows()` (if known) `>= min_parallel_rows` (AQE-4 / G2; if below threshold, record `AQE_DOP_ADJUSTED` and take sequential path!).
  5. No empty-build AQE-1 short-circuit (handled identically before Gather initialization!).
  6. Calling `source_->CreateGlobalSourceState(req)` with `req.for_streaming_gather = true` yields `global_state->EffectiveWorkers(num_workers) > 1` (if `<= 1`, close `global_state` and take sequential path with zero Gather allocation!).
  7. No concurrent-drain-only mismatch (`concurrent_drain_ops == 0` or supported via post-gather drain — specifically: in-memory `LEFT`/`FULL` `HashJoinProbeOp` and spilled Grace-Hash `HashJoinProbeOp` both transition cleanly into post-gather streaming `Drain()` once all Gather workers finish!).

#### 4.5.2 Yield-on-Full Non-Blocking `ParallelGatherState`
Allocated on the heap (`std::unique_ptr<ParallelGatherState>`) ONLY when admitted:
- **Bounded Queue**:
  - `capacity = 2 * effective_workers` chunks (clamped to `[4, 16]` chunks -> strictly `<= 16,384` rows max buffered RAM regardless of table size!).
  - `high_water = capacity`, `low_water = capacity / 2`.
  - Queue entries hold standalone owned `DataChunk`s (materialized/detached from worker scratch via `DataChunk::CopyTo` or swapped from a pre-allocated chunk pool so workers never share buffers with the consumer!). Using a **chunk free-list** (`free_chunks_` pre-sized to `capacity + effective_workers`) gives **zero per-chunk heap allocation** in steady state!
- **Per-Worker Persistent State (`WorkerSlot`)**:
  - Owns `source`, cloned `ops`, `source_chunk`, `op_chunks`, local telemetry counters, `in_flight` flag, `paused_for_backpressure` flag, `source_exhausted` flag, `local_drain_op_idx`, `finished` flag.
- **Burst Execution (`RunWorkerBurst(wid)`)**:
  - Runs at most `kGatherBurstChunks = 2` output chunks per dispatch turn:
    1. Checks `cancelled` / `exec_ctx_->CheckCancelled()`.
    2. Pulls from `slot.source` -> `slot.ops` (handling `HAVE_MORE_OUTPUT` fan-out and `NeedsWorkerLocalDrain()` post-EOF drain!).
    3. For each non-empty output chunk, swaps it into a recycled `DataChunk` from `free_chunks_` and pushes onto `ready_queue_` under `mu`, waking `not_empty_cv`.
    4. Checks queue size:
       - If `ready_queue_.size() >= high_water`: sets `slot.paused_for_backpressure = true`, clears `slot.in_flight = false`, and **returns immediately** (releasing the pool thread!).
       - If burst completed (`2` chunks produced) and `ready_queue_.size() < high_water`: re-enqueues itself via `SubmitAsync(fair_key, ...)` (so fair scheduling rotates across queries every 2 chunks!) or yields if pool is stopping.
       - If worker exhausted: closes `slot.ops` / `slot.source`, flushes worker-local telemetry ONCE via `AddStatsBatch`, sets `slot.finished = true`, decrements `remaining_workers`, notifies `not_empty_cv` / `idle_cv`.
- **Consumer (`PullNextChunk`)**:
  1. Under `mu`: if `ready_queue_` is non-empty, pop front chunk, move/reference into `out_chunk` (returning previous consumer chunk to `free_chunks_`), wake any `paused_for_backpressure` workers if `ready_queue_.size() <= low_water`, and return `SourceResult::HAVE_MORE_OUTPUT`.
  2. If `ready_queue_` is empty and `remaining_workers > 0`:
     - Dispatch any `paused_for_backpressure` workers not currently `in_flight`.
     - If no worker is `in_flight` (e.g. pool stopping/saturated), coordinator helps run 1 burst inline on a non-finished `WorkerSlot` (guaranteed forward progress!).
     - Otherwise wait on `not_empty_cv` until a chunk arrives, an error latches, or `remaining_workers == 0`.
  3. Once `remaining_workers == 0` and `ready_queue_` is empty:
     - Check latched `first_error` (return it after `CloseStream()`).
     - Record `workers = effective_workers` telemetry on primary plan node and operators.
     - If `NeedsParallelDrain()` operators exist (`LEFT`/`FULL` unmatched build or spilled Grace-Hash pairs): transition seamlessly into `stream_.source_exhausted = true` and let the existing `PullNextChunk` drain state machine stream remaining `Drain()` chunks to completion!
     - Otherwise call `CloseStream()` and return `SourceResult::FINISHED`.
- **Instant Safe `CloseStream()` (Early Portal Close / Disconnect / Cancel)**:
  - Sets `cancelled = true` under `mu`, waits on `idle_cv` ONLY for currently `in_flight` bursts (`<= 2` chunks each, strictly bounded microseconds — zero workers can ever be blocked on any CV!), closes all worker sources/operators, flushes worker telemetry, releases `global_state`, and frees `ParallelGatherState`.

---

## 5. Correctness, Safety & Telemetry Invariants

1. **Memory Accounting**: Every `TupleDataCollection`, `LinearProbingHashTable`, `AggStateArena`, and `SortKeyEntry` scratch buffer in parallel finalize is tracked against a `MemoryTracker`, and transferred cleanly via `RebindTracker` / destroyed before completion so `MemoryManager::CurrentBytes() == 0` after every query.
2. **Spill Cleanup**: Every worker-local and partition-local `SequentialSpillFile` is unlinked on both success and error/cancellation paths (zero orphaned `.spill` files in `spill_dir`).
3. **SSI & MVCC**: `PhysicalSeqScan` / `PhysicalIndexScan` continue registering the full range SIRead lock ONCE on the coordinator thread before dynamic range splitting begins; every split `[start, mid)` / `[mid, end)` uses `ScanRangeNoSsi` and is strictly disjoint.
4. **EXPLAIN ANALYZE Telemetry**:
   - Parallel finalize records combined wall-clock time on the sink's `PhysicalPlanNode` and folds worker/partition peak RAM and spill bytes without double-counting.
   - DAG concurrent branches share the mutex-protected `PipelineTelemetryTable` via `AddStatsBatch` (already thread-safe!).
   - Streaming parallel Gather records `workers=W` and flushes worker-local rows/timing once per worker on close.

---

## 6. Verification & Testing Strategy

1. **Unit Tests (`tests/unit/phase5_4b_test.cpp`)**:
   - `ParallelExecutor` DRR fairness test: long-running heavy Query A + concurrent short Query B verify B completes rapidly without waiting for all of A's tasks; nested `RunParallel` inside pool thread runs inline without deadlock.
   - `ComputeMidpointKey` exhaustive edge-case suite: interior byte splits, `b - a == 1` with `lo` tail `< 0xFF` or `hi` tail `> 0x00`, strict prefix `lo` vs `hi`, adjacent fixed-width keys returning `std::nullopt`, `0xFF`/`0x00` tails, empty/equal/reversed ranges, verifying BOTH strict `lo < mid < hi` AND the prefix-free invariant (every proper prefix of `mid` is a proper prefix of `lo` or `hi`) across randomized fuzz inputs.
   - `DynamicRangeQueue` work-stealing skew test: synthetic skewed key distribution verifies idle workers steal and split active ranges with exact row parity (0 duplicates, 0 missing rows).
   - Radix-partitioned parallel finalize unit tests for `HashAggSink` (in-memory + spilled + `GROUPING SETS` + `AVG`/`STRING_AGG`/`ARRAY_AGG` + G1 small-group bypass), `HashJoinBuildSink` (in-memory partitioned build + spilled + all 8 join types + NULL keys + Runtime Filters + G1 small-build bypass), and `SortSink` (in-memory zero-copy parallel MSD radix sort + skewed byte-0 prefix + spilled parallel run flush + stability + `NULLS FIRST/LAST` + G1 bypass).
   - `PipelineExecutor` DAG scheduler unit tests: diamond/star-join/UNION/independent-CTE DAGs run sibling branches concurrently (verified via barrier/concurrency counter) while serializing DML/dependent chains; linear chains bypass DAG overhead.
   - Yield-on-Full `ParallelGatherState` unit tests: bounded queue backpressure, 16 simultaneously suspended streaming portals on a 2-thread `ParallelExecutor` making progress with **0 deadlock**, early `CloseStream()` mid-stream cleanup, and `LEFT`/`FULL` post-gather `Drain()`.
2. **Integration Tests (`tests/integration/phase5_4b_integration_test.cpp`)**:
   - Full SQL parity (`workers=1` vs `workers=4`) across large `GROUP BY` (`HashAgg` in-memory + spilled), multi-way star `HashJoin` (all 8 join types + Runtime Filters + spilled), large `ORDER BY` (`Sort` in-memory + spilled + `Window`), multi-branch `UNION ALL`, multiple independent materialized CTEs, streaming `ExecutePortal(max_rows=50)` with multiple concurrently suspended portals, and strict `MemoryManager::CurrentBytes() == 0` + zero leftover `.spill` files.
3. **End-to-End Live Wire Tests (`tests/e2e/test_phase5_4b_radix_dag_gather_fair.py`)**:
   - Live PostgreSQL wire (`psycopg`) verification of concurrent heavy analytical query + short OLTP/hybrid queries (fairness & non-starvation), parallel streaming cursor/extended portal fetch & early close, star-join/UNION/CTE DAG execution, large parallel `HashAgg`/`HashJoin`/`Sort` (in-memory & tight `work_mem` spill) parity, and `EXPLAIN ANALYZE` telemetry (`workers=`, `spill=`).
4. **Regression Gate**:
   - `rg -n "dynamic_cast" src/execution/pipeline.cpp` -> **0 matches**.
   - `cmake --build build -j 4` -> **0 warnings**.
   - Full non-E2E CTest suite (`-LE e2e`) -> **100% PASS**.
   - Full E2E CTest suite (`-L e2e`) -> **100% PASS**.

---

## 7. Left to the Builder

- Exact placement of `range_split_utils.{hpp,cpp}` in `CMakeLists.txt` and internal helper factoring inside `hash_agg.cpp`, `hash_join.cpp`, `sort.cpp`, `pipeline.cpp`, and `parallel_executor.cpp`.
- Exact internal struct names for `FairSlot` / `ActiveSlot` / `WorkerGatherSlot`, provided all external contracts and invariants in Section 4 hold.
- Choosing clean chunk-pool pre-allocation sizes within the specified `[4, 16]` bounded Gather capacity window.
