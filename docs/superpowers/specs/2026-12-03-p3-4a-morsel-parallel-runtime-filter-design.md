# Phase 3.4a Design Spec: `GlobalState`/`LocalState` Morsel-Driven Parallelism & Runtime Filter Pushdown

- **Date**: 2026-12-03
- **Status**: Hardened (Passed Independent `pro` Builder Check — all C1–C7, I1–I6, M1–M4 resolved)
- **Roadmap Alignment**: Phase 3.4a — first half of Phase 3.4 (R4: `GlobalState`/`LocalState` + Morsel-Driven single-query parallelism + Runtime Filter pushdown) in [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-11-29-sql-module-roadmap-and-refactoring.md). Phase 3.4b will follow with R5 (`LogicalType::ExtraTypeInfo` + first-class `ARRAY<T>` / `STRUCT`).

---

## 1. Goals & Scope

Bring multi-core intra-query scalability and hash-join probe-side I/O & CPU pruning to RockSQL's push-based vectorized execution engine without compromising MVCC/SSI isolation, `work_mem` spill bounds, cancellation responsiveness, or streaming wire portals:

1. **Dedicated Intra-Query `ParallelExecutor` & Session GUCs**:
   - Bounded worker pool (`src/execution/parallel_executor.{hpp,cpp}`) owned by `Database` and strictly isolated from `PgServer::WorkerPool` so intra-query parallelism never starves `Priority::HIGH` connection continuations.
   - **Caller-participates (help-execute)** scheduling with `std::shared_ptr<TaskGroup>`, mutex-guarded `done_cv`, and recursive-entry guard (`thread_local`) guarantees **zero deadlock** and **zero CV UAF** even under 100% pool saturation from concurrent sessions.
   - PostgreSQL-standard transactional session GUCs:
     - `max_parallel_workers_per_gather` (integer `[0, 64]`, default `2`; `0` disables parallelism cleanly).
     - `enable_runtime_filter` (boolean `on`/`off`, default `on`).
   - Startup `DbConfig::parallel_query_threads` (`0` = auto `clamp(hardware_concurrency, 2, 8)`).

2. **Runtime Filter Pushdown (Blocked Bloom Filter + Min/Max Range Filter)**:
   - Pure post-lowering physical pass `AttachRuntimeFilters()` at the end of `Planner::CreatePhysicalPlan` — zero changes to `LogicalPlanNode` or the 8 optimizer passes, and `PhysicalPlanNode` remains 100% immutable/cacheable across `PreparedStatement` executions.
   - Fresh `RuntimeFilterRegistry` allocated per `PipelineBuilder::Build` / `BuildExecutor` call (`MakeEffectiveExecContext` never inherits `caller_ctx->runtime_filters`), preventing `filter_id` collisions across `InitPlan`, `SubPlan`, `DependentJoin`, and `RecursiveUnion` iterations (C5).
   - Built by `HashJoinBuildSink::Finalize()` for probe-filtering joins (`INNER`, `SEMI`, and Build-outer `LEFT` in `(Build, Probe)` orientation; **never** `RIGHT`, `FULL`, `ANTI`, `MARK`, `SINGLE`, or `null_safe_keys[k] == true`).
   - Three pruning layers with **zero false negatives**:
     1. **Empty/all-NULL build instant short-circuit** (`total_build_rows == 0 || !has_non_null_key` -> Probe scan returns `FINISHED` with 0 RocksDB seeks).
     2. **Exact Min/Max bounds** (using canonical `CompareNonNullPgValues` / `CompareFloat8Pg`; automatically disabled on `FLOAT8 NaN`; tightens per-range `PhysicalIndexScan` bounds inside `EnsureBoundsEvaluated()` preserving strict `<`/`>` exclusivity).
     3. **Cache-Line-Aligned Blocked Bloom Filter** (64-byte block, 4 bit probes per lookup, using canonical `RowLayout::HashVectorTuple` so `-0.0 == +0.0`, canonical `INTERVAL`/`JSONB`, and `NUMERIC` scale match `HashJoin` bit-for-bit; memory-bounded via `tracker.TryReserve(...)` with graceful fallback to Min/Max on saturation or global memory cap).
   - Supports **multi-way star joins** (strictly enforcing `(Build, Probe)` nullability and blocking `SINGLE` `21000` violations when tracing through child `PhysicalHashJoinNode`s — C6) and **Grace Hash Join spill**.

3. **`GlobalState`/`LocalState` Morsel-Driven Parallel Pipeline Execution**:
   - **MVCC/SSI-Safe Hybrid Morsel `PhysicalSeqScan`**:
     - Coordinator registers SSI read range ONCE (`[[nodiscard]] Status txn->RecordSsiReadRange(...)` checking `!safe_snapshot_exempt_` & `engine_ != nullptr`, I4); workers read via `txn->ScanRangeNoSsi(...)`.
     - **Multi-SST Interior Key-Range Morsels (Mode A)**: `RocksEngine::CollectTableSplitKeys` verifies `DecodeMvccKey` prefix membership and emits **only interior split keys** strictly between the table's overall first SST smallest key and last SST largest key (I2), so multi-SST tables dispatch lock-free disjoint `[k_i, k_{i+1})` ranges covering both RocksDB `cf_data` and RYOW `TxnWriteBuffer`.
     - **MemTable / Single-SST Value-Only Batched Morsel Fallback (Mode B)**: When interior splits yield `< num_workers` ranges, a single `TxnIterator` under a short mutex hands out raw value-only batches (`std::vector<std::string>`, 1024 rows/morsel, M2) while `DecodeLiveRowToChunk`, Runtime Filters, `Filter`, `Projection`, `HashJoinProbe`, and Sinks execute completely in parallel across workers.
   - **Parallel Materialized `PhysicalCteScan`**: Workers atomically claim row-block ranges from read-only `CteMaterializeState` (in-memory `TupleDataCollection` or flushed `SequentialSpillFile` via `pread()`).
   - **Lock-Free Parallel `HashJoinProbeOp` & `HashJoinProbeLocalSink`**:
     - Extract all per-probe cursor state (including `cand_chunk`) from `HashJoinState` into `HashJoinProbeLocalState`; guard shared `state_->Cleanup()` with `owns_shared_cleanup_` (`false` on parallel workers, cleaned by coordinator after `RunParallel` — C4).
     - In-memory `INNER`/`RIGHT`/`SEMI`/`ANTI`/`MARK`/`SINGLE` probe 100% lock-free; `LEFT`/`FULL` (`build_outer == true`) use `HashJoinProbeLocalSink` accumulating `local_probe_output_chunks` + `local_build_matched` merged in `Combine()`.
     - Spilled `HashJoin` probe stages automatically fall back to `workers = 1` at runtime before launching workers.
   - **Parallel Local-Build + `Combine()` Pipeline Breakers**:
     - `HashAggLocalSink` -> `HashAggState::Combine()`: adds compact binary `serialize`/`deserialize` callbacks on `AggregateFunction` (`CountState`, `SumState`, `AvgState`, `MinMaxState`, `StringAggState`, `BoolAggState`) so in-memory fast path merges via `combine()`, while spilled path serializes remaining worker accumulators into `partial_agg_partitions[0..15]` alongside concatenated raw `sink_partitions[0..15]`, reconciled per partition in `LoadNextPartition()` with **zero double emission** and strict `work_mem` bounds (C1). Rejects `agg.is_distinct == true` in `CanParallelizePipeline`, and preserves empty-table `grouping_sets` synthesis via `global->total_input_rows` (C2).
     - `TopNLocalSink` -> `TopNState::Combine()` (handling both bounded heap and `Mode::FALLBACK_SORT` via `SortState::Combine()`, I5).
     - `SortLocalSink` -> `SortState::Combine()`: upgrades `SortState` to `std::vector<SequentialSpillFile> spill_files` (declared BEFORE `merge_cursors`!) + `SortRun::file_idx` + globally ascending `run_id`, merging all worker runs via K-way merge (I6).
     - `DistinctLocalSink` -> `DistinctState::Combine()`: merges in-memory HTs or concatenates per-partition `[0..15]` spill files into a single `global->sink_partitions[p]` per partition (C3).
     - `HashJoinBuildLocalSink` -> `HashJoinState::Combine()`: aggregates `total_build_rows` / `build_has_null_key`, merges `build_tuples` (resizing `build_matched`) or concatenates `build_partitions[0..15]` + `null_key_build_file`, and builds/merges `RuntimeFilterState` (C3, C4).
     - `QueryResultLocalSink` -> `QueryResultSink::Combine()`: appends worker-local row buffers in deterministic `worker_id` order.
   - **Thread-Safe Telemetry & `EXPLAIN [ANALYZE]`**:
     - Lock `mu_` across all `PipelineTelemetryTable` methods (M3); workers accumulate locally and flush once on exit.
     - Plain `EXPLAIN` prints `rf_build=[rf#...]` / `rf=[rf#...(col)]` only when non-empty; `EXPLAIN ANALYZE` additionally prints `(workers=N)` when `workers_used > 1` and `(rf_filtered=M)` when `rf_filtered_rows > 0` (I1).

### Non-Goals
- Parallelizing DML writes (`INSERT`/`UPDATE`/`DELETE`), `SELECT ... FOR UPDATE/SHARE` (`PhysicalLockRows`), `PhysicalDependentJoin`, `PhysicalRecursiveUnion`, `PhysicalWindow`, `PhysicalMergeJoin`, `PhysicalIndexScan`, `PhysicalLimit`, `HashAgg` with `is_distinct`, or incremental `PullNextChunk()` on suspended streaming wire portals (blocking dependency pipelines `[0 .. N-2]` of portal queries still run in parallel during `ExecuteDependencies()`).
- Parallelizing pipelines whose expressions contain `BoundSubqueryExpr` or `FunctionVolatility::VOLATILE`.
- `ARRAY<T>` / `STRUCT` composite types (deferred to Phase 3.4b).

---

## 2. Pillar 1: `ParallelExecutor`, GUCs & MVCC/SSI Scan Concurrency

### 2.1 `ParallelExecutor` (`src/execution/parallel_executor.{hpp,cpp}`)
- Owned by `Database` (`std::unique_ptr<ParallelExecutor> parallel_executor_`), declared **AFTER** `engine_`, `memory_manager_`, `txn_manager_`, `session_registry_`, and `catalog_` in `src/server/database.hpp`, and explicitly stopped via `parallel_executor_->Stop()` in `~Database()` before background thread and subsystem teardown (C7).
- **Safe `TaskGroup` & Caller-Participates Dispatch (C7)**:
  - `Status RunParallel(uint32_t requested_workers, const ExecContext* exec_ctx, const std::function<Status(uint32_t worker_id)>& worker_fn)`:
    - If `requested_workers <= 1` or `thread_local g_in_parallel_worker == true`: runs `worker_fn(0)` inline.
    - Allocates `auto group = std::make_shared<TaskGroup>(...)` holding `std::mutex done_mu`, `std::condition_variable done_cv`, `uint32_t remaining_tasks = requested_workers - 1`, `std::atomic<uint32_t> next_worker_id{1}`, `std::atomic<bool> failed{false}`, `Status first_error`.
    - Enqueues `requested_workers - 1` lightweight task callbacks holding `group` (shared ownership -> zero UAF even if a helper notifies on exit). Every task decrements `remaining_tasks` and calls `done_cv.notify_one()` strictly **inside** `std::lock_guard<std::mutex>(group->done_mu)`.
    - Calling thread sets `ScopedWorkerGuard`, runs `worker_fn(0)`, helps drain any unclaimed `next_worker_id < requested_workers` slots on the calling thread, and finally waits under `done_mu` via `done_cv.wait(lk, [&] { return group->remaining_tasks == 0; })` (never short-circuiting on an unlocked atomic).
    - Because `worker_fn` runs strictly before `remaining_tasks` reaches `0`, NO helper thread can ever touch `ExecContext`, `Transaction`, or `Pipeline` after `RunParallel` returns.

### 2.2 Storage & MVCC/SSI Scan Support
- **`Transaction` (`src/txn/txn.{hpp,cpp}`)**:
  - `[[nodiscard]] Status RecordSsiReadRange(std::string_view start_key, std::string_view end_key) const;` — checks `engine_ != nullptr && isolation_level_ == IsolationLevel::SERIALIZABLE && !safe_snapshot_exempt_ && ssi_manager_ != nullptr` and propagates `ssi_manager_->OnReadRange(...)` status (I4).
  - `[[nodiscard]] TxnIterator ScanRangeNoSsi(std::string_view start_key, std::string_view end_key, ScanDirection dir = ScanDirection::FORWARD) const;` — identical to `ScanRange` except skipping `OnReadRange`.
- **`RocksEngine` (`src/storage/rocks_engine.{hpp,cpp}`)**:
  - `[[nodiscard]] std::vector<std::string> CollectTableSplitKeys(uint32_t table_id, size_t max_splits) const;`:
    - Calls `db_->GetColumnFamilyMetaData(cf_data_, &meta)`.
    - For every SST file across levels, decodes `smallestkey` and `largestkey` via `KeyCodec::DecodeMvccKey`, strictly verifying `logical_key.starts_with(table_prefix) && logical_key.size() > table_prefix.size()` (I2).
    - Tracks the table's overall `global_min_key` and `global_max_key` across matching SSTs and emits **only interior split keys** strictly inside `(global_min_key, global_max_key)`, sorted, deduplicated, and downsampled to at most `max_splits - 1` keys (so single-SST tables produce 0 splits -> Mode B batched parallelism!).

### 2.3 GUCs & `ExecContext` Propagation
- `DbConfig` (`src/common/config.hpp`): `parallel_query_threads = 0`, `max_parallel_workers_per_gather = 2`, `enable_runtime_filter = true`.
- `Session::SessionGucs` (`session.hpp`, `session_guc.cpp`): transactional `SET [SESSION|LOCAL]`, `SHOW`, `RESET [ALL]`, savepoint/rollback restoration for `max_parallel_workers_per_gather` (`[0, 64]`) and `enable_runtime_filter` (`on`/`off`).
- `ExecContext` (`exec_context.hpp`): append `parallel_executor`, `max_parallel_workers`, `enable_runtime_filter`, `runtime_filters`.
  - Wire in `session_detail::BuildEffectiveExecContext` (`session_internal.hpp`, I6).
  - In `MakeEffectiveExecContext` (`pipeline.cpp`): propagate `parallel_executor`, `max_parallel_workers`, `enable_runtime_filter`, and **always allocate a fresh `runtime_filters = std::make_shared<RuntimeFilterRegistry>()`** (C5).
  - In `SubqueryExecutor` and `DependentJoinOp`: pass `max_parallel_workers = 0` inside correlated per-row loops (avoiding nested thread churn).

---

## 3. Pillar 2: Runtime Filter (Blocked Bloom + Min/Max) Pushdown

### 3.1 `BlockedBloomFilter` & `RuntimeFilterState` (`src/execution/runtime_filter.{hpp,cpp}`)
- **Member destruction order**: `MemoryTracker tracker;` declared **FIRST** inside `RuntimeFilterState`.
- **`BlockedBloomFilter`**: 64-byte cache-line-aligned blocks (8 × `uint64_t`), power-of-2 `num_blocks`, 4 bit probes per 64-bit canonical hash from `RowLayout::HashVectorTuple(..., seed = 0)`. Reserves memory via `tracker.TryReserve(bytes)` (halving `num_blocks` down to `min_blocks` or disabling Bloom gracefully if capped by `max_query_memory_bytes`, while preserving exact Min/Max — M1). Supports O(B) bitwise-OR `MergeFrom`.
- **Spilled build protection (M1)**: During spilled `HashJoinBuildSink`, keep updating Min/Max for every non-NULL build key and feed a fixed-size Bloom (`<= min(256 KiB, work_mem / 4)`); if inserted key count exceeds `2 * bit_count / 4` (saturation), disable Bloom cleanly while retaining exact Min/Max!
- **Probe evaluation**:
  - Instant short-circuit when `total_build_rows == 0 || !has_non_null_key` (all build keys NULL -> non-null-safe equi-join matches 0 rows!).
  - Otherwise vectorized per chunk: reject NULLs, check `[min_val, max_val]` via `CompareNonNullPgValues` (skipped if `!min_max_valid`, e.g. `FLOAT8 NaN` or `JSONB`), then check `bloom.MayContain(hash)`.

### 3.2 Post-Lowering `AttachRuntimeFilters` (`src/planner/physical_planner.cpp`)
- Static immutable descriptors (`RuntimeFilterBuildSpec` on `PhysicalHashJoinNode::rf_builds`, `RuntimeFilterProbeSpec` on `PhysicalSeqScanNode::rf_probes` / `PhysicalIndexScanNode::rf_probes`).
- Runs once at the end of `Planner::CreatePhysicalPlan`:
  - Eligible `PhysicalHashJoinNode`: `join_type` in `{INNER, SEMI, LEFT}` (Probe-filtering joins only; NEVER `RIGHT`, `FULL`, `ANTI`, `MARK`, `SINGLE`).
  - For each key `k` where `!null_safe_keys[k]`, `probe_keys[k]` is a direct `BoundColumnRefExpr`, and neither key expression contains `VOLATILE` / `SUBQUERY`:
    - Trace `col_idx` down `children[1]` (Probe subtree):
      - `PhysicalFilterNode`: recurse into `children[0]`.
      - `PhysicalProjectionNode`: if `expressions[col_idx]` is a direct `BoundColumnRefExpr`, remap `col_idx` and recurse into `children[0]`.
      - Child `PhysicalHashJoinNode hj_inner` (C6 strict rules):
        - If `col_idx` originates from `hj_inner->children[0]` (Build): ONLY recurse if `hj_inner->join_type` in `{INNER, LEFT}` (NEVER `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE`!).
        - If `col_idx` originates from `hj_inner->children[1]` (Probe): ONLY recurse if `hj_inner->join_type` in `{INNER, RIGHT, SEMI, ANTI}` (NEVER `LEFT`, `FULL`, `MARK`, `SINGLE`!).
      - Leaf `PhysicalSeqScanNode` / `PhysicalIndexScanNode`: if `scan.schema[col_idx].type == build_keys[k]->return_type` (exact `LogicalType` match including `NUMERIC(p,s)`), attach `RuntimeFilterProbeSpec` and `RuntimeFilterBuildSpec`!

### 3.3 `PhysicalIndexScan` Tightening (`src/execution/operators/index_scan.cpp`, I3)
- Inside `EnsureBoundsEvaluated()`:
  1. If ANY active `rf` has `total_build_rows == 0 || !rf.has_non_null_key`: clear `resolved_ranges_` and return (0 seeks!).
  2. For each `ResolvedRange rng`:
     - For every `i < rng.eq_prefix.size()` whose key column matches an `rf`: drop `rng` if `rng.eq_prefix[i]` is NULL, outside `[rf.min_val, rf.max_val]` (when `min_max_valid`), or fails `rf.bloom.MayContain(...)`!
     - If `!rng.is_point_lookup && rng.eq_prefix.size() < key_cols.size()` and key column `rng.eq_prefix.size()` matches an `rf` with `min_max_valid`:
       - Tighten `range_low` strictly when `!range_low.has_value() || CompareNonNullPgValues(rf.min_val, range_low->value) > 0` (preserving `inclusive = false` on equal bounds!).
       - Tighten `range_high` strictly when `!range_high.has_value() || CompareNonNullPgValues(rf.max_val, range_high->value) < 0`.
       - Drop `rng` if `low > high || (low == high && (!low.inclusive || !high.inclusive))`.
  3. Apply remaining Bloom + Min/Max filters vectorized to emitted batches and record `rf_filtered_rows` in telemetry.

---

## 4. Pillar 3: `GlobalState`/`LocalState` & Morsel-Driven Parallel Pipelines

### 4.1 Strict Allow-List Eligibility (`CanParallelizePipeline`, I5)
A `Pipeline` executes via `ExecuteParallel(workers)` iff ALL hold:
1. Executed via `Pipeline::Execute()` (never incremental `PullNextChunk()` on suspended wire portals) with `exec_ctx->parallel_executor != nullptr && exec_ctx->max_parallel_workers > 1`.
2. **Source allow-list**: `PhysicalSeqScanNode` or materialized `PhysicalCteScanNode`.
3. **Operator allow-list**: every streaming operator is `PhysicalFilterNode`, `PhysicalProjectionNode`, or in-memory `PhysicalHashJoinNode` (`!build_outer`).
4. **Sink allow-list**: `PhysicalHashAggNode` (with **no** `agg->is_distinct == true`), `PhysicalSortNode`, `PhysicalTopNNode` (not `ZERO_LIMIT`), `PhysicalDistinctNode`, `PhysicalHashJoinNode` Build (`HashJoinBuildSink`), `PhysicalHashJoinNode` Probe (`HashJoinProbeSink` when `build_outer == true`), or `QueryResultSink`.
5. **Expression safety**: walking `ForEachPhysicalNodeExpr(node, ..., /*include_epq_predicates=*/false)` across the stage's source, operators, and sink finds **zero** `BoundSubqueryExpr` and **zero** `FunctionVolatility::VOLATILE` functions.
6. **Runtime spilled-probe fallback**: immediately before launching workers, if any `HashJoinProbeOp` or `HashJoinProbeSink` in the stage has `state->spilled == true`, drop to `workers = 1` (standard sequential Grace Hash Join path).

### 4.2 Per-Operator `GlobalState` / `LocalState` Architecture
1. **`AggregateFunction` Binary `serialize` / `deserialize` (C1)**:
   - Add optional `serialize` / `deserialize` callbacks to `AggregateFunction` (`src/function/aggregate_function.hpp`), implemented for all 6 built-in state structs (`CountState`, `SumState`, `AvgState`, `MinMaxState`, `StringAggState`, `BoolAggState`) in `src/function/aggregate_functions.cpp`.
   - **`HashAggLocalSink` -> `HashAggState::Combine()`**:
     - Do NOT run `Finalize()` on local sinks; accumulate `global->total_input_rows += local.total_input_rows` (C2).
     - **In-memory fast path** (no worker spilled & global stays within `work_mem`): merge each worker's `groups` into global `group_ht` via `spec.func->combine(...)`.
     - **Spilled path** (any worker spilled OR global hits spill threshold during `Combine()`):
       - Serialize every worker's remaining in-memory `groups` (`[group_key_bytes, agg_0_bytes, ..., agg_{a-1}_bytes]`) into `global->partial_agg_partitions[p]` (hashed with `HashSeedForDepth(0)`).
       - Concatenate every worker's raw `local.sink_partitions[p]` into `global->sink_partitions[p]` (single file per partition `p ∈ [0..15]`).
       - `HashAggSource::LoadNextPartition()` replays `partial_agg_partitions[p]` via `deserialize` + `combine` AND `sink_partitions[p]` via `update` into the SAME partition `group_ht` -> **zero double emission, 100% `work_mem`-bounded!**
2. **`SeqScanGlobalState` & `CteScanGlobalState`**:
   - `SeqScanGlobalState`: checks Runtime Filter empty/all-NULL short-circuit; calls `txn->RecordSsiReadRange(table_prefix, table_prefix_end)`; Mode A (multi-SST interior splits >= `num_workers`) dispatches `[k_i, k_{i+1})` via `ScanRangeNoSsi`; Mode B (MemTable/single-SST) hands out value-only batches (`std::vector<std::string>`, 1024 rows) under a short mutex, decoded + Runtime-Filtered in parallel with per-morsel `CheckCancelled()` (M2, M4).
   - `CteScanGlobalState`: lock-free `std::atomic<uint64_t> next_row` over read-only in-memory `TupleDataCollection`, or short-mutex serialized-row batches over flushed `SequentialSpillFile::Reader` (`pread()`), decoded in parallel.
3. **`HashJoinProbeLocalState` & `HashJoinProbeLocalSink` (C4)**:
   - Move ALL per-probe mutable cursor fields (including `cand_chunk`) out of `HashJoinState` into `HashJoinProbeLocalState`.
   - `HashJoinProbeOp` gets `bool owns_shared_cleanup_ = true` (`false` on parallel workers; coordinator cleans up after `RunParallel`). Never mutate `state_->residual_condition` from worker constructors.
   - `HashJoinProbeLocalSink` (for `build_outer == true`: `LEFT`/`FULL`): owns `HashJoinProbeLocalState` + `local_probe_output_chunks` + `local_build_matched`; `Combine()` appends `local_probe_output_chunks` into `state->probe_output_chunks` and bitwise-ORs `local_build_matched` into `state->build_matched`.
4. **`SortState` Multi-File `Combine()` (I6)**:
   - Upgrade `SortState::spill_file` -> `std::vector<SequentialSpillFile> spill_files` (declared **BEFORE** `merge_cursors`!) + `SortRun::file_idx`.
   - Each `SortLocalSink` sorts local runs (in-memory or local `SequentialSpillFile`); `Combine()` appends local runs (assigning globally unique ascending `run_id = global->next_run_id++`) and moves local spill files into `global->spill_files`, checking `CheckCancelled()` (M4).
5. **`TopNLocalSink` / `DistinctLocalSink` / `HashJoinBuildLocalSink` / `QueryResultLocalSink` (C3, I5)**:
   - `TopNLocalSink`: local heap of size `offset + limit`; if any worker entered `Mode::FALLBACK_SORT`, transition global `TopNState` to `FALLBACK_SORT` and combine via `SortState::Combine()`.
   - `DistinctLocalSink`: merge in-memory `LinearProbingHashTable`s, or flush unspilled workers to 16 partitions and **concatenate** per-partition `[0..15]` files into a single `global->sink_partitions[p]` per partition (C3).
   - `HashJoinBuildLocalSink`: aggregate `total_build_rows` and `build_has_null_key`; merge in-memory `build_tuples` (resizing `build_matched` and running optimal two-pass `RuntimeFilterState` build in `Finalize()`) or concatenate `build_partitions[0..15]` + `null_key_build_file` and merge local Min/Max (+ fixed-size Bloom if not saturated) (C3, C4).
   - `QueryResultLocalSink`: local `std::vector<std::vector<Value>>` moved into `QueryResultSink::rows_` in deterministic `worker_id` order.
6. **Telemetry & Spill Hygiene (M3, M4)**:
   - Lock `mu_` in every `PipelineTelemetryTable` method; pass `telemetry = nullptr` to worker-local sink states so global `Combine()` / `Finalize()` reports peak memory and spill stats once accurately.
   - Check `CheckCancelled()` in worker morsel loops, `Combine()`, and `Sort` compaction; unwind cleanly releasing all `TxnIterator`s and unlinking 100% of `.spill` files (`0` leftovers).

---

## 5. Verification Plan

1. **Integration Suite (`tests/integration/p3_4a_parallel_runtime_filter_test.cpp`)**:
   - `ParallelExecutor` saturation & deadlock-freedom (8 concurrent sessions on a 2-thread pool), nested call guard, first-error propagation, cancellation (`57014`).
   - Runtime Filter: empty-build & all-NULL-build instant short-circuit (0 rows scanned), multi-way star-join pushdown (`rf_build=` / `rf=` / `rf_filtered=`), `PhysicalIndexScan` per-range Min/Max tightening (preserving strict `<`/`>` exclusivity) & point-lookup Bloom pruning, zero-false-negative gauntlet (NULLs, `-0.0`/`+0.0`, `NaN`, `NUMERIC` scales, `INTERVAL`, `JSONB`, `LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE` `21000` preservation, `IS NOT DISTINCT FROM`, spilled Grace Hash Join build, nested `InitPlan`/`SubPlan`/`RecursiveUnion` `filter_id` isolation), and `SET enable_runtime_filter = off` vs `on`.
   - Morsel-Driven Parallelism: `SeqScan` (Mode A multi-SST after flush + Mode B MemTable + RYOW uncommitted writes) & materialized `CteScan` across `HashAgg` (ungrouped, grouped, `FILTER`, `ROLLUP`/`CUBE`, empty table, `is_distinct` sequential fallback), `HashJoin` (all join types including `LEFT` `HashJoinProbeLocalSink` + `MARK` + `SINGLE`), `Sort`, `TopN` (heap + `FALLBACK_SORT`), `Distinct`, and `QueryResultSink` — bit-for-bit identical results between `max_parallel_workers_per_gather = 0` and `4`!
   - `SERIALIZABLE` SSI conflict detection (`40001`) under parallel scan; tight `work_mem = '64kB'` parallel spill on `HashAgg` (partial agg + raw partition reconciliation!), `Sort`, `Distinct`, and spilled `HashJoin` -> exact results + `0` leftover `.spill` files; cooperative cancellation (`57014`) mid-parallel execution with `0` leftover `.spill` files; transactional GUC tests.
2. **Live TCP `psycopg` E2E Suite (`tests/e2e/test_p3_4a_parallel_runtime_filter.py`)**:
   - Multi-worker TPC-H star-join + aggregation over wire, `EXPLAIN [ANALYZE]` checking `workers=`, `rf_build=`, `rf=`, `rf_filtered=`, `SET max_parallel_workers_per_gather` / `enable_runtime_filter`, streaming server-side cursor (`ExecuteDependencies()` parallel + `PullNextChunk()` streaming), and tight `work_mem` spill.
3. **Final Gate**: Independent `pro` whole-branch code review + `ReviewFindingsRegressionSuite` + 0 warnings + 100% `-LE e2e` + 100% `-L e2e`.
