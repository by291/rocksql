# Phase 5.4a Design Spec: Native `GlobalState`/`LocalState` Parallel Interfaces & Full-Operator Parallelism

- **Date**: 2026-12-05
- **Phase**: Executor v2 — Phase **5.4a** (Bottleneck **E3-a**, depends on 5.1a & 5.2a)
- **Status**: Hardened by Independent Design Builder Check (5/5 Findings Resolved; Pending User Approval)
- **Ledger**: [2026-12-05-executor-v2-roadmap-and-refactoring.md](2026-12-05-executor-v2-roadmap-and-refactoring.md)

---

## 1. Intent & Why

RockSQL's morsel-driven intra-query parallelism currently lives behind four hardcoded `dynamic_cast` allow-lists in `src/execution/pipeline.cpp` (`CanParallelizePipeline`, `CloneOperatorForWorker`, `CreateWorkerSinkFor`/`CombineWorkerSinksInto`, and source/probe casts inside `ExecuteParallel`). This causes two structural problems:

1. **Tight coupling**: Every new parallelizable source, streaming operator, or sink requires editing `pipeline.cpp`'s `dynamic_cast` dispatch tables.
2. **Post-breaker serialization wall**: Only `PhysicalSeqScan` and `CteScanSource` can serve as parallel sources; `PhysicalIndexScan`, `HashAggSource`, `DistinctSource`, `SortSource`, `UnionSink`/`UnionSource`, `CteMaterializeSink`, `PhysicalWindowOperator`, and spilled `HashJoinProbeOp` all force sequential execution even on large multi-batch datasets.
3. **Missing OLTP admission gating**: Small tables and low-cardinality CTEs currently spin up worker sources/operators/sinks whenever `max_parallel_workers_per_gather > 1`, risking short-query overhead under OLTP concurrency.

Phase **5.4a** eliminates all `dynamic_cast` parallel allow-lists by promoting native virtual parallel lifecycle contracts onto `PhysicalSource`, `PhysicalOperator`, and `PhysicalSink`, unlocks full-operator parallel execution across six operator families, and enforces Roadmap **OLTP Protection Guardrails G1 & G2** uniformly across every parallel stage.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Zero `dynamic_cast` Parallel Allow-Lists**: Promote `GlobalSourceState`, `ParallelSourceRequest`, and native virtual parallel lifecycle hooks onto `PhysicalSource`, `PhysicalOperator`, and `PhysicalSink` in `src/execution/operator_base.hpp`, removing every `dynamic_cast`-based allow-list and worker-dispatch table from `src/execution/pipeline.cpp`.
2. **Binding OLTP Protection Guardrails (G1 & G2) Unified with AQE-4**:
   - **G1 (Zero Parallel Allocation on Short/Sequential Queries)**: Every materialized/breaker source (`CteScanSource`, `HashAggSource`, `DistinctSource`, `SortSource`, `UnionSource`) exposes exact finalized in-memory row counts via virtual `PhysicalSource::ActualMaterializedRows()`, allowing `Pipeline::Execute()`'s existing AQE-4 DOP controller (`enable_aqe`, `min_parallel_rows` default `4096.0`, `AqeActionFlags::DOP_ADJUSTED`) to skip `ExecuteParallel()` completely when `actual_rows < min_parallel_rows` (with zero `dynamic_cast` and zero `GlobalSourceState` or worker allocation!). For sources whose concurrency is determined after bound evaluation (`PhysicalIndexScan`, `PhysicalSeqScan`, `SortSource` partition snapping), `GlobalSourceState::EffectiveWorkers(requested) <= 1` closes the probe state and falls back straight to `ExecuteSequential()` without allocating worker sources/operators/sinks or touching `ParallelExecutor`.
   - **G2 (Conservative Admission & Order Safety)**: Single-key PK point lookups (`WHERE pk = $1`), small `IN (...)` lists (`< 256` keys), small in-memory materialized/breaker sources (`< min_parallel_rows` when `enable_aqe == true`), single-SST unsplit index ranges, and order-sensitive scans (`preserve_order == true`, including newly added `PhysicalIndexScanNode::preserve_order` and retroactive marking for `StreamAgg`/`SortedDistinct`/`MergeJoin`) never spawn parallel workers.
3. **Full-Operator Parallel Coverage**:
   - **`PhysicalIndexScan`**: Multi-range coalesced scans, wide single-range PK & secondary-index SST interior splits via `RocksEngine::CollectRangeSplitKeys(start_key, end_key, max_splits)`, and large multi-key `IN (...)` point-lookup lists (`>= 256` keys), with `preserve_order` propagated from `PhysicalOptimizer`.
   - **`HashAggSource` & `DistinctSource`**: Concurrent in-memory `GatherRangeToChunk` AND concurrent spilled `PendingPartition` draining (independent worker-local partition aggregation/dedup).
   - **`SortSource`**: Contiguous worker-ID-ordered slicing over immutable in-memory `sorted_perm`, preserving exact `ORDER BY` ordering through `QueryResultSink`; clean sequential fallback on spilled K-way merge.
   - **`UnionSink`, `UnionSource` & `CteMaterializeSink`**: Parallel branch materialization into `UnionState` and `CteMaterializeState`, plus parallel row emission from `UnionSource`.
   - **Partition-Sharded Parallel `PhysicalWindowOperator`**: Partition-boundary-aligned slicing from `SortSource` directly into cloned `PhysicalWindowOperator` workers (`!partition_by.empty()`), with worker-local `Drain()`, zero extra breaker/sort, and exact `(partition_by, order_by)` order preservation.
   - **Spilled `HashJoin` Partition-Parallel Probe & Drain**: Lock-striped 16-way parallel probe partitioning during `Execute()` followed by multi-worker concurrent `(build_part[p], probe_part[p])` + `null_key_build_file` probing and draining pushed directly through cloned downstream operators into `worker_sinks[wid]`.

### Non-Goals (Deferred to Phase 5.4b / 5.5a)
- Radix-partitioned parallel `Finalize()` for `HashAggSink`, `HashJoinBuildSink`, and `SortSink` (Phase 5.4b).
- Dependency-driven DAG concurrent branch scheduling in `PipelineExecutor` and bounded parallel Gather for `PullNextChunk()` streaming portals (Phase 5.4b).
- Cross-query fairness / dynamic work-stealing in `ParallelExecutor` (Phase 5.4b).
- Chunk-backed zero-boxing `QueryResultSink` (Phase 5.5a).

### Anti-Goals
- Never scramble output order on `ORDER BY`-eliminated `IndexScan`, `SortSource`, or `Window` queries.
- Never leak `MemoryManager` bytes, `.spill` files, or open `TxnIterator`s on normal completion, early `LIMIT`, cooperative cancellation (`57014`), or runtime errors.
- Never violate C1 (zero cross-chunk upstream `VectorBuffer` pinning) or break `SERIALIZABLE` SSI conflict detection (`40001`).

---

## 3. Approaches Considered

| Approach | Summary | Trade-Offs |
| :--- | :--- | :--- |
| **Approach 1 (Chosen)**: Full Native Parallel Interfaces + All 6 Operator Families + G1/G2 Guardrails | Delete all `dynamic_cast` allow-lists via virtual `GlobalSourceState` / `PhysicalSource` / `PhysicalOperator` / `PhysicalSink` contracts; parallelize `PhysicalIndexScan`, `HashAggSource`, `DistinctSource`, `SortSource`, `Union`/`CteMaterializeSink`, partition-aligned `PhysicalWindowOperator`, and spilled `HashJoin` probe/drain; enforce G1/G2 admission thresholds globally. | Completes the entire Phase 5.4a Roadmap milestone in one coherent architecture, providing clean virtual interfaces ready for Phase 5.4b without re-touching `operator_base.hpp`. Larger concurrency surface (especially spilled HJ parallel drain & partition-aligned Window), mitigated by strict isolation of worker-local states and exhaustive tests. |
| **Approach 2 (Rejected)**: Scoped Interfaces + Core Sources Only | Same virtual interface refactor and core sources (`IndexScan`, `HashAggSource`, `DistinctSource`, `SortSource`, `Union`, `CteMaterializeSink`), leaving `Window` and spilled `HashJoin` sequential. | Smaller diff, but leaves two Roadmap 5.4a capabilities incomplete and delays validating `NeedsWorkerLocalDrain()` and `SupportsConcurrentParallelDrain()` contracts until Phase 5.4b. |

User approved **Approach 1**.

---

## 4. Detailed Architecture

### 4.1 Pillar 1: Native Virtual Parallel Lifecycle (`operator_base.hpp`, `pipeline.hpp`, `pipeline.cpp`)

#### 4.1.1 Shared Parallel Admission Constants & State Base (`src/execution/operator_base.hpp`)

```cpp
// Minimum point-lookup key count before parallelizing multi-key `IN (...)`
// point lookups inside `PhysicalIndexScan`. Single PK lookups (`WHERE id = $1`)
// and small `IN` lists stay strictly on the zero-overhead sequential path
// (Roadmap Guardrails G1 & G2).
inline constexpr size_t kMinParallelIndexPointKeys = 256;

// Request parameters passed by `Pipeline::ExecuteParallel` to
// `PhysicalSource::CreateGlobalSourceState()`.
struct ParallelSourceRequest {
  uint32_t max_workers = 1;
  // Non-zero strictly when `operators_[0]` requires worker slices snapped to
  // contiguous leading key boundaries (e.g. `PhysicalWindowOperator` with
  // `partition_by.size() == required_partition_keys`).
  size_t required_partition_keys = 0;
};

// Shared read-mostly / morsel-coordinating state created once on the
// coordinator thread before dispatching parallel worker sources.
class GlobalSourceState {
 public:
  virtual ~GlobalSourceState() = default;

  // Idempotently releases any shared iterators, spill readers, or coordinator
  // resources strictly before `CombineWorkerSinks()` / `Finalize()` or error.
  virtual void Close() noexcept {}

  // True iff coordinator-side pruning (e.g. AlwaysFalse Runtime Filter or
  // empty materialized collection) proved this source emits 0 rows, allowing
  // `Pipeline` to bypass worker dispatch completely.
  [[nodiscard]] virtual bool IsShortCircuited() const noexcept { return false; }

  // Returns the effective worker count (`1 .. requested`) after applying
  // range/partition counts, point-key thresholds, and partition snapping.
  // Returning `<= 1` instructs `Pipeline` to close this global state and fall
  // back directly to the zero-allocation sequential path!
  [[nodiscard]] virtual uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept {
    return requested;
  }
};
```

#### 4.1.2 Native Virtual Hooks on `PhysicalSource`, `PhysicalOperator`, `PhysicalSink`

- **`PhysicalSource`** (`src/execution/operator_base.hpp`):
  ```cpp
  [[nodiscard]] virtual bool SupportsParallel() const noexcept { return false; }

  // Returns exact finalized in-memory row count when known cheaply before
  // `GetData()` (`CteScanSource`, in-memory `HashAggSource`, `DistinctSource`,
  // `SortSource`, `UnionSource`), or `std::nullopt` for streaming/spilled
  // sources. Used by `Pipeline::Execute()` AQE-4 / Guardrails G1 & G2 to
  // clamp DOP against `exec_ctx_->min_parallel_rows` (default `4096.0`) and
  // record `AqeActionFlags::DOP_ADJUSTED` with ZERO `dynamic_cast` and ZERO
  // `GlobalSourceState` allocation on small stages!
  [[nodiscard]] virtual std::optional<uint64_t> ActualMaterializedRows()
      const noexcept {
    return std::nullopt;
  }

  // True iff this source can slice its output into disjoint worker ranges
  // snapped strictly on boundaries of its first `partition_key_count` key
  // columns (implemented by `SortSource` when directly feeding `Window`).
  [[nodiscard]] virtual bool SupportsPartitionAlignedParallel(
      size_t /*partition_key_count*/) const noexcept {
    return false;
  }

  // True iff parallel execution of this source must preserve deterministic
  // worker-ID (`0 .. W-1`) output order across downstream stages (e.g.
  // `SortSource` emitting sorted tuples).
  [[nodiscard]] virtual bool RequiresParallelOrderPreservation()
      const noexcept {
    return false;
  }

  // Optional secondary plan node whose bound expressions must also be audited
  // for `VOLATILE` / `SUBQUERY` safety before parallelizing (e.g. fused pure
  // `PhysicalFilter` owned by `PhysicalSeqScan`).
  [[nodiscard]] virtual const PhysicalPlanNode* ParallelExtraExprPlanNode()
      const noexcept {
    return nullptr;
  }

  [[nodiscard]] virtual Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& /*req*/) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSource::CreateGlobalSourceState called on non-parallel source");
  }

  [[nodiscard]] virtual std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> /*global_state*/,
      uint32_t /*worker_id*/) const {
    return nullptr;
  }
  ```

- **`PhysicalOperator`** (`src/execution/operator_base.hpp`):
  ```cpp
  [[nodiscard]] virtual bool SupportsParallel() const noexcept { return false; }

  // Non-zero iff this operator requires the pipeline's source (`op_idx == 0`)
  // to snap worker slices to complete leading key partitions (`Window`).
  [[nodiscard]] virtual size_t RequiredSourcePartitionKeyCount()
      const noexcept {
    return 0;
  }

  // True iff every parallel worker must call `Drain()` on its OWN cloned
  // operator instance after its worker source finishes (e.g.
  // `PhysicalWindowOperator` flushing its final open partition).
  [[nodiscard]] virtual bool NeedsWorkerLocalDrain() const noexcept {
    return false;
  }

  // True iff a coordinator-driven post-parallel drain phase is required after
  // all probe workers finish `Execute()` (e.g. in-memory `LEFT`/`FULL`
  // `HashJoinProbeOp` unmatched build emission OR spilled Grace-Hash pairs).
  [[nodiscard]] virtual bool NeedsParallelDrain() const noexcept {
    return false;
  }

  // True iff post-parallel `Drain()` can execute concurrently across multiple
  // worker threads via `PrepareParallelDrain(max_workers)` +
  // `CreateParallelDrainWorker(drain_workers)` (spilled Grace-Hash
  // `HashJoinProbeOp`). Note: breaks worker-ID order.
  [[nodiscard]] virtual bool SupportsConcurrentParallelDrain() const noexcept {
    return false;
  }

  [[nodiscard]] virtual std::unique_ptr<PhysicalOperator> CloneForWorker()
      const {
    return nullptr;
  }

  // Coordinator hook invoked once after parallel probe workers finish
  // `Execute()` and strictly before concurrent drain dispatch. Returns the
  // effective drain worker count (`0 .. max_workers`, where `0` skips the
  // concurrent drain pass cleanly).
  [[nodiscard]] virtual Result<uint32_t> PrepareParallelDrain(
      uint32_t /*max_workers*/) {
    return uint32_t{0};
  }

  // Spawns one worker-local draining operator sized for `drain_workers`
  // concurrent drain threads (so per-worker `work_mem` budgets scale cleanly).
  [[nodiscard]] virtual std::unique_ptr<PhysicalOperator>
  CreateParallelDrainWorker(uint32_t /*drain_workers*/) {
    return nullptr;
  }
  ```

- **`PhysicalSink`** (`src/execution/operator_base.hpp`):
  ```cpp
  [[nodiscard]] virtual bool SupportsParallel() const noexcept { return false; }

  // True iff `CombineWorkerSinks()` preserves deterministic worker-ID order
  // (`0 .. W-1`) OR the sink is order-independent (e.g. `HashAggSink`,
  // `SortSink`, `TopNSink`, `DistinctSink`, `HashJoinBuildSink`,
  // `QueryResultSink`, `UnionSink`, `CteMaterializeSink`).
  [[nodiscard]] virtual bool SupportsOrderedParallelCombine() const noexcept {
    return true;
  }

  [[nodiscard]] virtual std::unique_ptr<PhysicalSink> CreateWorkerSink() const {
    return nullptr;
  }

  [[nodiscard]] virtual Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* /*worker_sinks*/) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSink::CombineWorkerSinks called on non-parallel sink");
  }
  ```
  - Note: Existing subclasses (`PhysicalFilter`, `PhysicalProjection`, `HashJoinProbeOp`, `HashAggSink`, `SortSink`, `TopNSink`, `DistinctSink`, `HashJoinBuildSink`, `QueryResultSink`) override these virtual methods directly, returning `std::unique_ptr<PhysicalOperator>` / `std::unique_ptr<PhysicalSink>` (keeping covariant or base return type cleanly — using base `std::unique_ptr<PhysicalOperator>` / `std::unique_ptr<PhysicalSink>` directly avoids any covariant-`unique_ptr` C++ restriction!).

#### 4.1.3 Zero-`dynamic_cast` `Pipeline::CanParallelizePipeline()` & `ExecuteParallel()` (`src/execution/pipeline.cpp`)

1. **`Pipeline::CanParallelizePipeline()`**:
   - Checks `exec_ctx_`, `parallel_executor`, `max_parallel_workers > 1`, `!ParallelExecutor::InParallelWorker()`, `max_concurrency() > 1`.
   - Checks `source_ != nullptr && source_->SupportsParallel()`.
   - Checks `sink_ != nullptr && sink_->SupportsParallel()`.
   - Checks every `op` in `operators_`:
     - `op != nullptr && op->SupportsParallel()`.
     - Partition-alignment rule: if `const size_t req_pk = op->RequiredSourcePartitionKeyCount(); req_pk > 0`:
       - Allowed ONLY at `op_idx == 0` AND only when `source_->SupportsPartitionAlignedParallel(req_pk)` is `true`! (Otherwise returns `false` -> sequential.)
     - Order-preservation rule: if `source_->RequiresParallelOrderPreservation()`:
       - Requires `sink_->SupportsOrderedParallelCombine()` AND NO operator in `operators_` has `NeedsParallelDrain()` (since post-probe drain emits out-of-order unmatched build / spilled partition rows!).
     - Mixed-drain safety rule (Builder Check Resolution #2): Count `total_parallel_drain_ops` (operators with `NeedsParallelDrain()`) and `concurrent_drain_ops` (operators with `SupportsConcurrentParallelDrain()`). If `concurrent_drain_ops > 1` OR (`concurrent_drain_ops == 1 && total_parallel_drain_ops > 1`), return `false` (clean sequential fallback, preventing any silent drop or ordering violation when a spilled Grace-Hash join shares a pipeline with another draining join!).
   - Checks `PlanNodeHasUnsafeParallelExpr` on `source_plan_node_`, `source_->ParallelExtraExprPlanNode()`, `sink_plan_node_`, and every `op_plan_nodes_[i]`.
   - **Zero `dynamic_cast` anywhere in `pipeline.cpp`!**

2. **`Pipeline::Execute()` AQE-4 / G1/G2 Admission & `ExecuteParallel(uint32_t num_workers)`**:
   - **Step 0 (Zero-Allocation AQE-4 + G1/G2 Admission in `Pipeline::Execute()`, Builder Check Resolution #1)**:
     - Replaces the old `dynamic_cast<const CteScanSource*>` AQE-4 block with generic `source_->ActualMaterializedRows()`:
     - When `exec_ctx_->enable_aqe == true` and `auto actual_rows_opt = source_->ActualMaterializedRows(); actual_rows_opt.has_value()`:
       - Compute `threshold = static_cast<uint64_t>(std::max(1.0, exec_ctx_->min_parallel_rows))` (preserving existing default `4096.0`!).
       - Compute `adaptive_workers = (*actual_rows_opt >= threshold) ? min(num_workers, max(2, *actual_rows_opt / threshold)) : 1`.
       - If `adaptive_workers != num_workers` and telemetry active: `RecordAqeAction(source_plan_node_, AqeActionFlags::DOP_ADJUSTED)`.
       - Set `num_workers = adaptive_workers`.
     - If `num_workers <= 1`: fall straight through to `ExecuteSequential()` with **ZERO `GlobalSourceState` or worker allocations**!
     - When `exec_ctx_->enable_aqe == false`: AQE-4 clamping is bypassed (preserving exact existing `enable_aqe = off` tests!).
   - **Step 1 (Probe Global State)**:
     - Compute `req = ParallelSourceRequest{num_workers, operators_.empty() ? 0 : operators_[0]->RequiredSourcePartitionKeyCount()}`.
     - Call `auto gs_res = source_->CreateGlobalSourceState(req);`.
     - Wrap `global_state` in RAII `GlobalSourceCloseGuard`.
   - **Step 2 (Short-Circuit)**:
     - If `global_state->IsShortCircuited()`: close `global_state` and `source_`, run `run_coordinator_drain(sink_.get())` if any operator has `NeedsParallelDrain()`, close `operators_`, record telemetry, call `sink_->Finalize()`, return!
   - **Step 3 (G1/G2 Zero-Allocation Sequential Fallback)**:
     - Compute `effective_workers = global_state->EffectiveWorkers(num_workers)`.
     - If `effective_workers <= 1`:
       - Call `global_state->Close()`, reset `global_state`, and return a fallback indicator (`Result<bool>` `executed_parallel = false`) so `Pipeline::Execute()` proceeds straight into the untouched sequential `Execute()` path!
       - Crucial invariant: whenever `CreateGlobalSourceState` determines `EffectiveWorkers <= 1`, it MUST NOT have mutated `source_`'s sequential state or registered redundant iterators.
   - **Step 4 (Parallel Source + Operator + Worker-Local Drain Execution)**:
     - Construct `worker_stages[0 .. effective_workers - 1]` via `source_->CreateWorkerSource(global_state, wid)`, `op->CloneForWorker()`, and `sink_->CreateWorkerSink()`.
     - Run `exec_ctx_->parallel_executor->RunParallel(effective_workers, exec_ctx_, worker_fn)`.
     - Inside `worker_fn(wid)`:
       - Pull chunks from `stage.source->GetData(&source_chunk)` and push through `stage.ops` into `worker_sinks[wid]`.
       - After `stage.source` finishes (and if `finished_cutoff == 0`), if any operator in `stage.ops` has `NeedsWorkerLocalDrain()` (e.g. `PhysicalWindowOperator`), drain `stage.ops[0 .. end)` on this worker thread (pushing drained chunks through downstream `stage.ops[k + 1 .. end)` into `worker_sinks[wid]`)!
       - Flush worker-local telemetry once via `WorkerCleanupGuard`.
   - **Step 5 (Release Global Source & Worker Sources/Ops)**:
     - Close `global_state`, destroy `worker_stages`, close coordinator `source_`.
     - Check `par_st`: if error, close coordinator `operators_`, clear `worker_sinks`, return error.
   - **Step 6 (Post-Parallel Drain — Strictly BEFORE `CombineWorkerSinks()`, Builder Check Resolution #2)**:
     - **Case 6a (`concurrent_drain_ops == 1 && total_parallel_drain_ops == 1` — e.g. Spilled Grace-Hash `HashJoinProbeOp`)**:
       - Find `drain_op_idx` where `operators_[drain_op_idx]->SupportsConcurrentParallelDrain()`.
       - Call `auto dw_res = operators_[drain_op_idx]->PrepareParallelDrain(num_workers);` (sizing drain concurrency independently up to `num_workers`, e.g. `min(num_workers, pending_pairs + has_null_key)`!).
       - Let `drain_workers = dw_res.value()`. If `drain_workers > 0`:
         - If `drain_workers > worker_sinks.size()`: append fresh `sink_->CreateWorkerSink()` slots so `worker_sinks.size() >= drain_workers`.
         - Spawn `drain_workers` drain stages: `drain_worker = operators_[drain_op_idx]->CreateParallelDrainWorker(drain_workers)` + cloned downstream operators `operators_[drain_op_idx + 1 .. end)`.
         - Run `ParallelExecutor::RunParallel(drain_workers, exec_ctx_, drain_worker_fn)` pushing every drained batch from `drain_worker->Drain(&chunk)` through the cloned downstream operators directly into `worker_sinks[wid]`, followed by worker-local drain for any downstream `NeedsWorkerLocalDrain()` op!
         - Update `max_workers_used = std::max(effective_workers, drain_workers)`.
     - **Case 6b (`concurrent_drain_ops == 0 && total_parallel_drain_ops >= 1` — e.g. In-Memory `LEFT`/`FULL` `HashJoinProbeOp`)**:
       - Create one fresh `drain_sink = sink_->CreateWorkerSink()`, run `run_coordinator_drain(drain_sink.get())`, and append `drain_sink` to `worker_sinks` strictly **BEFORE** `CombineWorkerSinks()` (preserving exact Phase 5.1a pre-combine sink invariants!).
   - **Step 7 (Combine, Telemetry, Finalize)**:
     - Call `sink_->CombineWorkerSinks(&worker_sinks)` ONCE (releasing `worker_sinks` immediately), close coordinator `operators_`, record `max_workers_used` in telemetry (`RecordWorkersUsed`), and invoke `sink_->Finalize()`!

---

### 4.2 Pillar 2: Full-Operator Parallel Coverage

#### 4.2.1 `PhysicalIndexScan` (+ `preserve_order` Safety Flag & `RocksEngine::CollectRangeSplitKeys`)

- **Optimizer Order Preservation & AQE-3 Safety (`src/planner/physical_plan.hpp`, `src/optimizer/physical_optimizer.cpp`, `src/optimizer/physical_ordered_agg.cpp`, `src/optimizer/physical_join_lowering.cpp`, `src/optimizer/cost_model_physical.cpp`, `src/execution/aqe_safety_gates.cpp`, `src/execution/pipeline_builder.cpp`, Builder Check Resolution #4)**:
  - Add `bool preserve_order = false;` to `PhysicalIndexScanNode` (default `false`) and `PhysicalIndexScan` (`preserve_order_`).
  - Set `scan_node->preserve_order = true` in:
    1. `LowerIndexScanLeaf` (`physical_optimizer.cpp:104-175`) whenever `!required_order.Empty()` and the final scan (including after direction/NULL-partition flip) satisfies `required_order`.
    2. `LowerGetLeaf` (`physical_optimizer.cpp:214-378`) on every ordered `PhysicalIndexScanNode` candidate constructed to satisfy `required_order`.
    3. `TryOptimizeIndexMinMax` (`physical_ordered_agg.cpp:683`) on the `Index-Only MIN/MAX` `PhysicalIndexScanNode` (load-bearing whenever `has_residual == true`, where `max_batch_rows == 0`).
    4. Retroactively via a tiny `MarkSubtreePreserveOrder(PhysicalPlanNode*)` helper (walking through `Filter`/`Projection` to leaf `PhysicalSeqScanNode` / `PhysicalIndexScanNode`) whenever `OptimizeAggregateNode` (`StreamAgg`), `OptimizeDistinctNode` (`SortedDistinct`), or `LowerJoinNode` (`MergeJoin`) attaches directly over a baseline `OrderSpec{}`-lowered scan whose order it relies upon!
  - Update `CostModel::PhysicalSubtreeHasParallelSource` (`cost_model_physical.cpp:1358`) to recognize `!preserve_order` `PhysicalIndexScanNode` symmetrically with `PhysicalSeqScanNode` (keeping existing join/agg/sort CBO baselines stable).
  - Update `aqe_safety_gates::IsParallelSeqScanSubtree` (`aqe_safety_gates.cpp:417-464`) to check `!preserve_order` on `SEQ_SCAN` AND recognize `!preserve_order` `INDEX_SCAN`, `UNION`, `HASH_AGG`, `DISTINCT`, `SORT`, and partitioned `WINDOW` so AQE-3 preserves parallel probe pipelines cleanly.
  - Pass `scan.preserve_order` in `pipeline_builder.cpp`.

- **Range-Scoped SST Split Key Collector (`src/storage/rocks_engine.{hpp,cpp}`, Builder Check Resolution #5)**:
  - Add `std::vector<std::string> RocksEngine::CollectRangeSplitKeys(std::string_view start_key, std::string_view end_key, size_t max_splits) const` scanning `cf_data_` SST file endpoints, decoding MVCC logical keys, filtering strictly to keys `lk > start_key && (end_key.empty() || lk < end_key)` **before** sorting/deduplicating and downsampling to `max_splits - 1`. Works uniformly for both `[0x01]` PK ranges and `[0x02]` secondary index ranges!

- **Parallel Execution (`src/execution/operators/scan_operators.hpp`, `src/execution/operators/index_scan.cpp`)**:
  - `PhysicalIndexScan::SupportsParallel()` returns `!preserve_order_ && max_batch_rows_ == 0 && txn_ != nullptr && table_ != nullptr`.
  - `IndexScanGlobalState : public GlobalSourceState`:
    - Holds immutable copies of `table`, `spec`, `projected_col_indices`, `full_schema_types`, `output_types`, `pk_types`, `idx_types`, `idx_is_desc`, `covering_slots`, `txn`, `exec_ctx`, `active_rfs`.
    - `bool short_circuited = false;`
    - `bool is_point_mode = false;`
    - **Point-Lookup Mode** (`AllResolvedPointLookups()`):
      - `std::vector<std::string> point_keys;` (evaluated, RF-pruned, deduplicated).
      - `std::atomic<size_t> next_point_idx{0};`
      - `size_t point_batch_size = kStandardVectorSize;` (tuned to `std::min<size_t>(kStandardVectorSize, (point_keys.size() + max_workers - 1) / max_workers)` so e.g. 512 keys across 4 workers gives 128 keys/worker!).
      - **G1/G2 Admission**: if `point_keys.size() < kMinParallelIndexPointKeys` (`256`), set `effective_workers = 1` (single PK lookup `WHERE pk = $1` or small `IN` list falls back immediately to zero-allocation sequential!).
      - Each `IndexScanWorkerSource` claims `[start, end)` atomically, issues `txn_->MultiGet(...)` (preserving exact per-key point SIRead locks under `SsiManager::mu_` and RYOW visibility!), decodes covering or non-covering rows (using batched `txn_->MultiGet` for base rows), and applies active Runtime Filters with worker-local `rf_jsonb_scratch`.
    - **Range-Scan Mode** (`!AllResolvedPointLookups()`):
      - Build coalesced `scan_ranges` via `BuildCoalescedScanRanges`.
      - **Wide Single-Range SST Splitting (PK & Secondary Index)**: When `scan_ranges.size() == 1 && txn_->engine() != nullptr`:
        - Query `txn_->engine()->CollectRangeSplitKeys(r.start_key, r.end_key, max_workers * 4)` to split a single wide `[start_key, end_key)` range into multiple disjoint SST sub-ranges!
      - **G1/G2 Admission**: if `scan_ranges.size() < 2`, set `effective_workers = 1` (do NOT call `RecordSsiReadRange` yet — let sequential fallback handle it with zero extra work!).
      - When `scan_ranges.size() >= 2`:
        - Coordinator calls `txn_->RecordSsiReadRange(r.start_key, r.end_key)` once per range BEFORE returning `global_state` (so workers run lock-free `txn_->ScanRangeNoSsi(r.start_key, r.end_key, spec_.scan_direction)`!).
        - `EffectiveWorkers(req) = std::min<uint32_t>(req, static_cast<uint32_t>(scan_ranges.size()))`.
        - Each `IndexScanWorkerSource` atomically claims `size_t idx = global_->next_range_idx.fetch_add(1)` and scans `scan_ranges[idx]` via `ScanRangeNoSsi` (using batched `txn_->MultiGet` for non-covering secondary index base-table fetches and applying active Runtime Filters)!
        - Workers accumulate `rf_filtered_rows` locally and flush once in `Close()` via `telemetry->AddRfFilteredRows(plan_node, local_rf_filtered)`!

#### 4.2.2 `HashAggSource` & `DistinctSource`

- **`HashAggSource`** (`src/execution/operators/hash_agg_distinct_operators.hpp`, `src/execution/operators/hash_agg.cpp`):
  - `SupportsParallel()` returns `state_ != nullptr && state_->finalized && !state_->closed`.
  - `ActualMaterializedRows()` returns `(state_ != nullptr && state_->finalized && !state_->closed && state_->pending_partitions.empty() && state_->active_results != nullptr) ? std::optional<uint64_t>{state_->active_results->RowCount()} : std::nullopt;` (enabling generic AQE-4 / G1/G2 zero-allocation gating for in-memory results while letting spilled multi-partition states parallelize by partition count!).
  - `HashAggSourceGlobalState : public GlobalSourceState`:
    - Holds `std::shared_ptr<HashAggState> state;`, `std::vector<LogicalType> output_types;`, and `uint32_t effective_workers = 1;` (computed once in `CreateGlobalSourceState` so worker spilled-partition trackers can scale `work_mem_bytes` cleanly — Builder Check Resolution #3!).
    - `std::atomic<uint64_t> next_active_row{0};` (for concurrent `GatherRangeToChunk` over immutable `state->active_results`).
    - `std::mutex part_mu;` guarding `state->pending_partitions` (popping independent spilled `PendingPartition` structs).
    - **EffectiveWorkers**:
      - Let `active_rows = (state->active_results != nullptr) ? state->active_results->RowCount() : 0;` and `pending = state->pending_partitions.size();`.
      - If `active_rows == 0 && pending == 0`: `short_circuited = true`.
      - If `pending == 0`: `effective_workers = std::min<uint32_t>(requested, static_cast<uint32_t>(std::max<uint64_t>(1, (active_rows + kStandardVectorSize - 1) / kStandardVectorSize)))`.
      - If `pending > 0`: `const uint64_t units = pending + ((active_rows > 0) ? 1 : 0); effective_workers = std::min<uint32_t>(requested, static_cast<uint32_t>(std::max<uint64_t>(1, units)));`.
  - **`HashAggWorkerSource`**:
    - **Phase 1 (In-memory `active_results`)**: Atomically claims `[start, start + kStandardVectorSize)` via `next_active_row.fetch_add(kStandardVectorSize)` and calls `state->active_results->GatherRangeToChunk(start, take, 0, output_types.size(), chunk)`.
    - **Phase 2 (Spilled `pending_partitions`)**: Once `next_active_row >= active_rows`, loops popping one `PendingPartition` under `part_mu`. Initializes a worker-local `HashAggState` with `work_mem_bytes = std::max<uint64_t>(kMinWorkMemBytes, parent_work_mem / effective_workers)` (connected to `exec_ctx->memory_manager`, `telemetry = nullptr`, sharing immutable layout/agg metadata and fresh `DistinctAggTracker`s), drives a local `HashAggSource(local_state, output_types)` until that partition (including recursive skew splits!) is exhausted, folds `local_state->tracker` peak/spill stats into `global->state->telemetry` once per partition, and repeats until `pending_partitions` is empty!
    - **Lifecycle & Cleanup**: `HashAggSourceGlobalState::Close()` calls `state->Cleanup()` strictly after all workers have finished.

- **`DistinctSource`** (`src/execution/operators/hash_agg_distinct_operators.hpp`, `src/execution/operators/distinct.cpp`):
  - Exact symmetric pattern to `HashAggSource`: `ActualMaterializedRows()` returns `tuples->RowCount()` when `pending_partitions.empty()`, `EffectiveWorkers` scales by batches (in-memory) or `pending_partitions.size() + (active > 0 ? 1 : 0)` (spilled), worker-local spilled `DistinctState` scales `work_mem_bytes = std::max<uint64_t>(kMinWorkMemBytes, parent_work_mem / effective_workers)`, folds peak/spill telemetry back into `state->telemetry`, and `GlobalState::Close()` calls `state->Cleanup()`.

#### 4.2.3 `SortSource` & Partition-Aligned Parallel `PhysicalWindowOperator`

- **`SortSource`** (`src/execution/operators/sort_topn_operators.hpp`, `src/execution/operators/sort.cpp`):
  - Add `size_t window_partition_key_count_ = 0;` (set via `SortSource::SetWindowPartitionKeyCount(size_t k)` by `PipelineBuilder` ONLY when a `PhysicalWindowNode` directly wraps a `PhysicalSortNode` whose leading `k = win.partition_by.size()` sort key expressions are a verified permutation of `win.partition_by`!).
  - `SupportsParallel()` returns `state_ != nullptr && state_->finalized && !state_->closed && state_->runs.empty()`. (Spilled K-way min-heap merge stays cleanly sequential!)
  - `ActualMaterializedRows()` returns `(SupportsParallel()) ? std::optional<uint64_t>{state_->sorted_perm.size()} : std::nullopt;` (enabling generic AQE-4 / G1/G2 gating!).
  - `SupportsPartitionAlignedParallel(size_t k)` returns `SupportsParallel() && k > 0 && window_partition_key_count_ == k && state_->num_keys >= k`.
  - `RequiresParallelOrderPreservation()` returns `true`!
  - `SortSourceGlobalState : public GlobalSourceState`:
    - Holds `std::shared_ptr<SortState> state;`, `std::vector<LogicalType> output_types;`, and `std::vector<std::pair<size_t, size_t>> worker_ranges;` (`[begin, end)` into `state->sorted_perm` for each worker `wid`).
    - **Slicing inside `CreateGlobalSourceState(req)`**:
      - Let `n = state->sorted_perm.size()`. If `n == 0`: `short_circuited = true`; return.
      - Compute target `W = std::min<uint32_t>(req.max_workers, static_cast<uint32_t>(std::max<size_t>(1, (n + kStandardVectorSize - 1) / kStandardVectorSize)))`.
      - **Plain ordered mode (`req.required_partition_keys == 0`)**:
        - Split `[0 .. n)` into `W` equal contiguous ranges `[i * n / W, (i + 1) * n / W)`.
      - **Partition-aligned mode (`req.required_partition_keys > 0`)**:
        - Let `k = req.required_partition_keys`.
        - Starting at `cur = 0`, for each worker `i = 0 .. W - 1`:
          - Target end `t = (i + 1 == W) ? n : ((i + 1) * n) / W`.
          - If `t <= cur`, continue.
          - Snap `t` forward while `t < n` and `state->layout.EqualCompactRowRanges(tuples->RowPtr(perm[t - 1]), tuples->RowPtr(perm[t]), 0, k)` is `true`!
          - Push `{cur, t}` to `worker_ranges`; set `cur = t`. If `cur >= n`, break.
        - Notice: if all rows belong to 1 giant partition, `worker_ranges.size() == 1` -> `EffectiveWorkers` returns `1` -> clean sequential fallback!
        - Otherwise every `worker_ranges[wid]` contains strictly complete, disjoint partitions in exact `(partition_by, order_by)` order!
      - `EffectiveWorkers(requested)` returns `static_cast<uint32_t>(worker_ranges.size())` (or `1` if `<= 1`).
    - **`SortWorkerSource`**: reads `range = global_->worker_ranges[worker_id_]` in `kStandardVectorSize` batches via `state->in_mem_tuples->GatherToChunk(slice, state->num_keys, state->num_payload, chunk)`.
    - `SortSourceGlobalState::Close()` calls `state->Cleanup()` strictly after all workers finish!

- **`PhysicalWindowOperator`** (`src/execution/operators/window_setop_operators.hpp`, `src/execution/operators/window.cpp`):
  - `SupportsParallel()` returns `!partition_by_.empty()`.
  - `RequiredSourcePartitionKeyCount()` returns `partition_by_.size()`.
  - `NeedsWorkerLocalDrain()` returns `true`.
  - `CloneForWorker()` returns a fresh `PhysicalWindowOperator` with cloned `partition_by_`, `order_by_`, `windows_`, identical `child_types_`/`output_types_`/`exec_ctx_` (sharing `MemoryManager`, consistent with all `CreateWorkerSink` operators), and `telemetry = telemetry_`, `plan_node = plan_node_` (mutex-safe delta peak/spill telemetry).
  - **PipelineBuilder partition-alignment verification (`src/execution/pipeline_builder.cpp`)**:
    - In `case PhysicalPlanKind::WINDOW:`, if `!win.partition_by.empty()` and `win.children[0]->kind == PhysicalPlanKind::SORT` and `out_operators->empty()` (the `SortSource` directly feeds `PhysicalWindowOperator`):
      - Verify that the leading `k = win.partition_by.size()` items of `PhysicalSortNode::order_by` match a permutation of `win.partition_by`.
      - Call `sort_source->SetWindowPartitionKeyCount(k)` right before pushing `PhysicalWindowOperator`!

#### 4.2.4 `UnionSink`, `UnionSource` & `CteMaterializeSink` (+ `CteScanSource`)

- **`UnionSink` & `UnionSource`** (`src/execution/operators/scan_operators.hpp`, `src/execution/operators/union_table_func.cpp`):
  - `UnionSink`:
    - `SupportsParallel()` returns `true`.
    - `CreateWorkerSink()` creates a `UnionSink` backed by a fresh worker-local `UnionState` (same `output_types`, `mark_finalized = false`).
    - `CombineWorkerSinks()` reserves exact total size and moves `local->rows` into `state_->rows` in deterministic `worker_id` order (`0 .. W-1`).
  - `UnionSource`:
    - `SupportsParallel()` returns `state_ != nullptr && state_->finalized`.
    - `ActualMaterializedRows()` returns `(state_ != nullptr && state_->finalized) ? std::optional<uint64_t>{state_->rows.size()} : std::nullopt;` (AQE-4 / G1/G2 gating!).
    - `UnionSourceGlobalState : public GlobalSourceState`: atomic `next_row{0}` over immutable `state->rows`; `IsShortCircuited()` when `rows.empty()`, `EffectiveWorkers = min(requested, max(1, ceil(rows / kStandardVectorSize)))`.
    - `UnionWorkerSource`: claims `[start, start + kStandardVectorSize)` atomically and emits into `DataChunk`.

- **`CteMaterializeSink` & `CteScanSource`** (`src/execution/operators/cte_subquery_operators.hpp`, `src/execution/operators/cte.cpp`):
  - `CteMaterializeSink`:
    - `SupportsParallel()` returns `true`.
    - `CreateWorkerSink()` creates a `CteMaterializeSink` backed by a worker-local `CteMaterializeState` (same `output_types`, `exec_ctx`, `telemetry = nullptr`, `plan_node = nullptr`, `auto_register = false` so worker states NEVER touch `exec_ctx->cte_registry`!).
    - `CombineWorkerSinks()`:
      - Folds each worker's `tracker.peak_bytes()` into `state_->telemetry`.
      - If any worker spilled (or `state_->spilled`), ensures `state_->SpillResidentToDisk()`, streams each worker's in-memory rows or spill-file records into `state_->spill_file`, accumulates `state_->total_rows`, and calls `local->Cleanup()` immediately!
      - If no worker spilled, copies compact rows via `state_->in_mem_tuples->AppendCompactRow(local->in_mem_tuples->RowPtr(r))`, seamlessly calling `state_->SpillResidentToDisk()` mid-combine if `state_->tracker.ShouldSpill()` triggers, and calls `local->Cleanup()` immediately!
  - `CteScanSource`:
    - `CteScanGlobalState` inherits from `GlobalSourceState` (`Close()` overrides `GlobalSourceState::Close()`; `IsShortCircuited()` when `state->total_rows == 0`).
    - `ActualMaterializedRows()` overrides `PhysicalSource::ActualMaterializedRows()` verbatim, preserving 100% of existing AQE-4 (`enable_aqe = on/off`, `min_parallel_rows = 4096.0`, `DOP_ADJUSTED`) behavior!

- **`PhysicalSeqScan`** (`src/execution/operators/scan_operators.hpp`, `src/execution/operators/seq_scan.cpp`):
  - `SeqScanGlobalState` inherits from `GlobalSourceState` (`Close()`, `IsShortCircuited()`, `EffectiveWorkers()`).
  - `PhysicalSeqScan::SupportsParallel()` returns `!preserve_order_`.
  - `PhysicalSeqScan::ParallelExtraExprPlanNode()` returns `filter_plan_node_`.
  - Existing Mode A (multi-SST interior key splits) and Mode B (shared iterator batched value-only chunks) behavior preserved verbatim (including `EXPLAIN ANALYZE` `workers=` telemetry and SSI `RecordSsiReadRange`).

#### 4.2.5 Spilled `HashJoin` Partition-Parallel Probe & Drain (`join_operators.hpp`, `hash_join.cpp`)

- **Thread-Safe 16-Way Probe Partitioning (`Execute`)**:
  - Add `std::array<std::mutex, kNumPartitions> probe_part_mu;` on `HashJoinState` (zero overhead when in-memory!).
  - In `HashJoinProbeOp::PartitionSpilledProbeBatch`:
    - Keep `build_partitions[p].RecordCount()` read lock-free (build phase already finalized!).
    - When `owns_shared_cleanup_ == false` (parallel worker clone), buffer serialized records per partition `p` across the chunk and flush each non-empty partition's records under `std::lock_guard<std::mutex> lk(state_->probe_part_mu[p])` ONCE per chunk per touched partition — eliminating per-row lock overhead AND keeping total open fds bounded at 16!
    - When `owns_shared_cleanup_ == true` (sequential path), append directly with zero mutex overhead (G1/G3!).
- **Concurrent Partition-Pair Draining (`PrepareParallelDrain(max_workers)` + `CreateParallelDrainWorker(drain_workers)`)**:
  - `HashJoinProbeOp::SupportsParallel()` returns `state_ != nullptr && state_->build_finalized` (BOTH in-memory AND spilled!).
  - `HashJoinProbeOp::NeedsParallelDrain()` returns `state_ != nullptr && (state_->spilled || state_->build_outer)`.
  - `HashJoinProbeOp::SupportsConcurrentParallelDrain()` returns `state_ != nullptr && state_->spilled`.
  - `HashJoinProbeOp::PrepareParallelDrain(uint32_t max_workers)`:
    - Invokes `state_->PrepareSpilledPairs()` (flushing `probe_partitions[0..15]`, building `pending_pairs`, closing/clearing `probe_partitions`, preparing `null_key_build_file` if `build_outer && RecordCount() > 0`).
    - Resets `state_->parallel_null_key_claimed.store(false)`.
    - Returns `drain_workers = std::min<uint32_t>(max_workers, static_cast<uint32_t>(state_->pending_pairs.size() + ((state_->build_outer && state_->null_key_build_file.RecordCount() > 0) ? 1 : 0)))`.
  - `SpilledHashJoinDrainWorkerOp` (returned by `CreateParallelDrainWorker(uint32_t drain_workers)`):
    - Owns a worker-local `HashJoinState` initialized from `parent_state`'s immutable schema, join metadata (`join_type`, `build_outer`, `probe_outer`, `output_build_first`, `null_safe_keys`, `mark_null_aware`, `mark_uncorrelated_equi`, `total_build_rows`, `build_has_null_key`, cloned `residual_condition` & `mark_test_expr`), `spill_dir`, `exec_ctx`, `telemetry = nullptr`, and `work_mem_bytes = std::max<uint64_t>(kMinWorkMemBytes, parent_work_mem / std::max<uint32_t>(1, drain_workers))` (connected to shared `MemoryManager`, Builder Check Resolution #3!).
    - Its `Drain(DataChunk* output)` method:
      1. If local state is currently streaming a pair, calls `local_state_->NextSpilledOutputChunk(output)`. When `HAVE_MORE_OUTPUT`, returns `OperatorResult::HAVE_MORE_OUTPUT`.
      2. When local state finishes a pair, locks `parent_state_->parallel_drain_mu` to pop the next `PendingPair` from `parent_state_->pending_pairs` (moving its `SequentialSpillFile`s into `local_state_->pending_pairs`, setting `local_state_->pairs_prepared = true; local_state_->spill_phase = SpillPhase::LOAD_NEXT_PAIR;`) and loops!
      3. Once `parent_state_->pending_pairs` is empty, attempts `parent_state_->parallel_null_key_claimed.exchange(true) == false`; the single winning worker moves `parent_state_->null_key_build_file` into `local_state_->null_key_build_file` and drains all NULL-key build rows!
      4. Once both `pending_pairs` and `null_key_build_file` are exhausted, folds `local_state_->tracker` peak/spill stats into `parent_state_->telemetry`, calls `local_state_->Cleanup()`, and returns `OperatorResult::FINISHED`!

---

## 5. Verification Plan

1. **Unit Tests (`tests/unit/phase5_4a_native_parallel_test.cpp`)**:
   - **Zero `dynamic_cast` & Custom Mock Parallel Operator Test**: Define custom mock `PhysicalSource`, `PhysicalOperator`, and `PhysicalSink` subclasses implementing ONLY the base virtual interfaces in `operator_base.hpp` (registered nowhere in `pipeline.cpp`) and verify `Pipeline::Execute()` runs them in parallel, respects `IsShortCircuited()`, and falls back straight to sequential with 0 worker allocations when `EffectiveWorkers() <= 1` (proving Guardrail G1!).
   - **G1/G2 Admission Guardrails**: Verify `HashAggSource`, `DistinctSource`, `SortSource`, `UnionSource`, `CteScanSource` (`< min_parallel_rows`, e.g. `500` rows with `enable_aqe = on`) skip `ExecuteParallel` completely with zero worker allocations and `PhysicalIndexScan` (`< 256` point keys or single unsplit range) returns `EffectiveWorkers == 1` and executes sequentially.
   - **`SortSource` Partition-Aligned Boundary Snapping**: Verify skewed partition distributions (including 1 giant partition collapsing cleanly to `EffectiveWorkers == 1`, and 100 uneven partitions snapping cleanly with zero split partitions and exact arrival order).
   - **Spilled `HashJoin` Parallel Partitioning & Drain**: Direct unit verification across `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE` with NULL build/probe keys and tight `work_mem`, asserting bit-exact parity with sequential execution and `MemoryManager::CurrentBytes() == 0`.
2. **Integration Suite (`tests/integration/phase5_4a_integration_test.cpp`)**:
   - **Parallel `PhysicalIndexScan`**:
     - Large `IN (...)` point-lookup list (`>= 300` keys) & multi-range `OR`/composite scans & wide PK/secondary-index multi-SST range scan — verify `EXPLAIN ANALYZE` reports `workers=` AND exact parity between `DOP=4` and `DOP=0`, while ordered `IndexScan` (`ORDER BY indexed_col`) sets `preserve_order = true` and preserves exact sort order!
     - Single PK lookup (`WHERE id = 42`) verifies `workers=` is ABSENT (Guardrail G1/G2!).
   - **Parallel Post-Breaker Sources (`HashAggSource`, `DistinctSource`, `SortSource`, `Union`, `CteMaterializeSink`)**:
     - Multi-batch (`>= 8192` rows, above `min_parallel_rows = 4096`) queries where downstream pipelines consume `HashAggSource` (both in-memory and tight `work_mem = '64KB'` spilled), `DistinctSource` (in-memory & spilled), `SortSource` (`ORDER BY` + downstream expression projection verifying exact order preservation!), `UNION ALL` / `UNION` with parallel branches + parallel `UnionSource`, and parallel `CteMaterializeSink` -> `CteScanSource` — all asserting `DOP=4 == DOP=0`, `workers=` present on large stages, `workers=` absent on `< 4096`-row stages (`enable_aqe = on`), and `CurrentBytes() == 0`.
   - **Partition-Sharded Parallel `Window`**:
     - `SELECT ..., ROW_NUMBER() OVER (PARTITION BY dept ORDER BY val), SUM(val) OVER (PARTITION BY dept ORDER BY val ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), LAG(val) OVER (PARTITION BY dept ORDER BY val) FROM ...` across `8192` rows & 40 partitions (`DOP=4` vs `DOP=0` exact row-order parity, `workers=` on `SortSource -> Window`, plus 1-giant-partition graceful sequential fallback!).
   - **Spilled `HashJoin` Partition-Parallel Probe & Drain**:
     - Tight `work_mem = '64KB'` spilled Grace-Hash `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE` joins with NULL keys, skewed duplicate keys, and recursive skew splits — verifying `DOP=4 == DOP=0`, `0` leftover `.spill` files, mid-parallel cancellation (`57014`) clean teardown, and `CurrentBytes() == 0`.
3. **Live Wire E2E Suite (`tests/e2e/test_phase5_4a_native_parallel.py`)**:
   - End-to-end PostgreSQL wire tests against `rocksql-server` covering parallel `IndexScan` (multi-range & large `IN` vs single PK lookup G1/G2), parallel `HashAggSource` / `SortSource` / `Union` / `Window` (`PARTITION BY`), spilled parallel `HashJoin` (`LEFT`/`FULL`/`ANTI` under `work_mem = '64KB'`), and `DOP=4` vs `DOP=0` parity.
4. **Full Verification Gate**:
   - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`), 100% PASS on `ctest -LE e2e` and `ctest -L e2e`.

---

## 6. Left to the Builder

- Exact helper decomposition for `PhysicalWindowNode` / `PhysicalSortNode` leading-key permutation verification inside `src/execution/pipeline_builder.cpp`.
- Exact placement of `WorkerSource` / `DrainWorkerOp` concrete helper classes (anonymous namespaces in their respective `.cpp` files).
- Exact per-worker chunk-flush batching structure in `HashJoinProbeOp::PartitionSpilledProbeBatch` (provided total open fds remain `<= kNumPartitions` and sequential path incurs zero mutex locking).
