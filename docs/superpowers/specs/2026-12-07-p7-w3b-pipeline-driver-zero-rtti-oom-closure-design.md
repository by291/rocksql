# Phase 7 Wave 3b Design Spec: Single `PipelineDriver`, `PipelineBuilder` Split, Zero `dynamic_cast` & HTAP OOM Closure

- **Date**: 2026-12-07
- **Status**: Completed
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R4-pipeline` (Collapse 6 Push/Pull loops in `pipeline.cpp` into 1 composable `PipelineDriver` + split `pipeline.cpp` & `pipeline_builder.cpp`), `R16-rtti` (Eliminate all 25 `dynamic_cast` calls across `src/` via `SinkKind`/`ParallelSinkBase` & virtual source hooks), `R11-oom` (Close all 4 remaining HTAP OOM blind spots: `UnionState`, `DmlReturningState`, `DependentJoinOp`, `PhysicalValues`)
- **Predecessor**: [Wave 3a](2026-12-07-p7-w3a-temp-block-manager-exec-context-zero-tls-fk-design.md) (`Completed`, `1368033`)
- **Successor**: Wave 3c (Operator Monolith Consolidation: single paged `window.cpp` over `TempBlockManager`, unified serial/parallel `SeqScan`/`IndexScan`, split & migrate `hash_join.cpp` & `hash_agg.cpp`)

---

## 1. Intent & Why Now

With Wave 3a's foundation in place (`TempBlockManager`/`TempBlockStream`, split `ExecContext`, `DataChunk::DetachSharedBuffers()`, zero session TLS, and zero `Parser`/`Binder` in `src/execution/`), four structural bottlenecks remain in the execution runtime before Wave 3c consolidates the large operator monoliths:

1. **Six Duplicated Execution Loops in `pipeline.cpp` (3,948 LOC)**: `Pipeline::Execute()`, `ExecuteParallel()`'s coordinator drain, `ExecuteParallel()`'s worker main loop, `ExecuteParallel()`'s concurrent drain worker, `ParallelGatherState::PullOneSlotChunk()`, and `Pipeline::PullNextChunk()` all re-implement the same Push/Pull/Drain + `HAVE_MORE_OUTPUT` + `FINISHED` + reverse-`Reset()` + telemetry + cancellation state machine. Every subtle operator fix (such as AQE-1 short-circuit drains, zero-copy `VectorBuffer` CoW avoidance, or streaming portal early-`LIMIT` cleanup) currently has to be kept in lockstep across 6 independent copies inside one 3,948-line translation unit.
2. **Monolithic `pipeline_builder.cpp` (2,625 LOC)**: `BuildPipelineChain` is a 1,686-line function with **16 positional parameters** covering all 31 `PhysicalPlanKind`s, includes the umbrella `execution/operator.hpp` header, and duplicates both `CTE_ANCHOR` lowering and DML sink construction between interior pipeline breaks and root pipeline construction.
3. **25 `dynamic_cast` RTTI Downcasts Concentrated in `src/execution/`**: Every single `dynamic_cast` in `src/` (25 occurrences across 8 files; 0 outside `src/execution/`) lives in either `pipeline_builder.cpp` (1 `SortSource*` downcast for window partition key snapping) or parallel sink worker merging (`CombineWorkerSinks` / `CombineAndFinalizeParallel` across 7 parallel sinks, while `QueryResultSink` uses unchecked `static_cast`).
4. **Four Unbounded HTAP OOM Blind Spots**:
   - `UnionState` buffers every row as untracked boxed `std::vector<std::vector<Value>>` with zero `MemoryTracker` accounting and no disk spill.
   - `DmlReturningState` buffers every affected row in an unbounded, untracked `std::vector<DataChunk>` with no memory limit and no disk spill.
   - `DependentJoinOp` calls `Execute() + TakeResultRows()` for every outer row, materializing and boxing the entire correlated right-hand result into an untracked `active_right_rows_` vector — even for `SEMI`/`ANTI`/`MARK`/`SINGLE` or `INNER`/`LEFT` streams that can run in O(1) RAM.
   - `PhysicalValues` deep-clones the entire bound expression matrix (`CloneBoundRows`) on every execution (2x RAM spike on large `INSERT ... VALUES`), allocates a fresh `std::vector<Vector> eval_vecs` per batch, skips `MemoryTracker` accounting, and never checks cancellation.

---

## 2. Goals, Non-Goals, Anti-Goals & Constraints

### Goals
1. **Single Composable `PipelineDriver` & Modular `pipeline` Split**:
   - Extract one iterative, resumable `PipelineDriver` state machine (`src/execution/pipeline_driver.{hpp,cpp}`) that drives **all 6** execution paths (sequential `Execute`, parallel coordinator drain, parallel worker main loop, parallel concurrent drain worker, parallel streaming gather worker, and sequential `PullNextChunk`).
   - Decompose `src/execution/pipeline.cpp` (3,948 LOC) cleanly into:
     - `src/execution/telemetry.cpp` (`detail::PipelineTelemetryTable` + `LocalTelemetry` flush helpers)
     - `src/execution/pipeline_driver.{hpp,cpp}` (`PipelineDriver` + `DrainOpSourceAdapter` + `RunToSink`)
     - `src/execution/parallel_gather.cpp` (`Pipeline::ParallelGatherState`, `TryInitParallelGather`, `PullNextChunkParallelGather`, `CloseParallelGather`)
     - `src/execution/dag_scheduler.cpp` (`PipelineExecutor` DAG scheduling, `OlapAdmissionGate` guards, `RunStages`, `Execute`, `ExecuteDependencies`, `PullNextChunk`)
     - `src/execution/pipeline.cpp` (`QueryResultSink` + `Pipeline` orchestration & `ExecuteParallel`)
2. **Modular `PipelineBuilder` Split**:
   - Introduce private `src/execution/pipeline_builder_internal.hpp` replacing the 16-parameter `BuildPipelineChain` with `LowerChainContext` + `LoweredChain` structs.
   - Decompose `src/execution/pipeline_builder.cpp` into 5 focused translation units:
     - `pipeline_builder.cpp` (orchestrator, `MakeEffectiveExecContext`, telemetry registration, `DagBuildContext`, `EmitBreaker`, `BuildPipelineChain` dispatcher, `BuildRootComponents`, `BuildExecutor`, `BuildSubplanChain`)
     - `pipeline_builder_scans.cpp` (`SEQ_SCAN`, `VIRTUAL_SCAN`, `INDEX_SCAN`, `MULTI_INDEX_SCAN`, `VALUES`, `TABLE_FUNC`, `FILTER` + SeqScan fusion check, `PROJECTION`, `LIMIT`, `LOCK_ROWS`)
     - `pipeline_builder_joins.cpp` (`HASH_JOIN` + AQE-1/3, `RANGE_JOIN`, `ASOF_JOIN`, `MERGE_JOIN`, `NESTED_LOOP_JOIN`, `DEPENDENT_JOIN`, `INDEX_NESTED_LOOP_JOIN` + AQE-2)
     - `pipeline_builder_analytics.cpp` (`WINDOW`, `STREAM_AGG`, `SORTED_DISTINCT`, `HASH_AGG`, `SORT`, `TOP_N`, `PARTITIONED_TOP_N`, `DISTINCT`)
     - `pipeline_builder_setops_dml.cpp` (`UNION`, `SET_OP`, `CTE_ANCHOR`, `CTE_SCAN`, `RECURSIVE_UNION`, `WORK_TABLE_SCAN`, `INSERT`/`UPDATE`/`DELETE` — deduplicating `CTE_ANCHOR` lowering and DML sink construction)
   - Remove `#include "execution/operator.hpp"` from `pipeline_builder.cpp`; each domain TU includes only the concrete operator headers it lowers.
3. **Zero `dynamic_cast` Across All of `src/`**:
   - Add `virtual void SetWindowPartitionKeyCount(size_t) noexcept {}` on `PhysicalSource` (overridden by `SortSource`).
   - Add `SinkKind` enum + CRTP `ParallelSinkBase<Derived, K>` on `PhysicalSink` (`src/execution/operator_base.hpp`) performing O(1) tag-verified worker sink downcasts across all 8 parallel sinks (`QueryResultSink`, `HashAggSink`, `DistinctSink`, `TopNSink`, `UnionSink`, `SortSink`, `HashJoinBuildSink`, `CteMaterializeSink`).
   - Eliminate all 25 `dynamic_cast` calls in `src/`.
4. **Close All 4 HTAP OOM Blind Spots**:
   - **`UnionState`**: Per-branch `MemoryTracker` (attached to a shared `SpillableStageGroup`) + `TupleDataCollection` + `TempBlockStream` spill (`LZ4`/`Zstd` via `TempBlockManager`), preserving lock-free concurrent DAG branch writes, deterministic branch ordering (`0..B-1`), and parallel worker combine + parallel `UnionSource` reads.
   - **`DmlReturningState`**: `MemoryTracker` + `TempBlockStream` spill (`AppendRow` & `MarkFinalized` return `Status`), zero-regression in-memory chunk path for small OLTP DMLs, FIFO order preservation, deterministic cleanup on error/cancel/close.
   - **`DependentJoinOp`**: True O(1)-RAM streaming execution via `active_right_exec_->ExecuteDependencies()` + incremental `PullNextChunk(&active_right_chunk_)`, eliminating `active_right_rows_` and all right-side `Value` boxing, with immediate early-exit on `SEMI`/`ANTI`/`MARK`/`SINGLE`.
   - **`PhysicalValues`**: Borrow `PhysicalValuesNode::rows` directly (deleting `CloneBoundRows` 2x copy), attach `MemoryTracker` (`TryReserveNonSpillable`), lazily allocate/reuse `eval_vecs_`, and check `exec_ctx_->CheckCancelled()`.
5. **Compile-Firewall Rules (`scripts/check_layer_deps.py`)**:
   - **2p**: Zero `dynamic_cast<` in non-comment code across all of `src/`.
   - **2q**: `execution/pipeline_builder_internal.hpp` strictly private to `src/execution/pipeline_builder*.cpp`.
   - **2r**: `execution/pipeline.hpp` and `execution/pipeline_driver.hpp` have zero transitive includes of `execution/operator.hpp` or `execution/operators/*`.

### Non-Goals (Deferred to Wave 3c / Wave 4)
- Consolidating `window.cpp`, `seq_scan.cpp`/`index_scan.cpp`, `hash_join.cpp`, or `hash_agg.cpp` (Wave 3c).
- Migrating `HashJoin`, `HashAgg`, `Sort`, `TopN`, `Distinct`, or `Cte` off `SequentialSpillFile`/`SortedSpillStore` onto `TempBlockManager` pin/unpin blocks (Wave 3c).
- Removing `BoundExpr` from `src/execution/` or changing `PhysicalValuesNode` in the Parser/Binder for streaming multi-GB `VALUES` parsing (Wave 4).
- Changing any SQL semantics, EXPLAIN text format, or PG wire framing.

### Anti-Goals
- Do **not** regress OLTP small-query latency (Guardrail G1 linear-chain fast path in `PipelineExecutor::RunStages` and adaptive small batch capacity in `Pipeline::ComputeSequentialBatchCapacity()` must stay allocation-free and intact).
- Do **not** introduce per-row virtual calls or extra `DataChunk` copies on the hot path of `PipelineDriver` (preserve reverse-order `Reset()` so `VectorBuffer::use_count() == 1` zero-copy references stay intact).
- Do **not** hold mutexes across blocking CV waits (`ScopedBlockingWait` ordering invariant) or leak `.spill` files / open `TxnIterator`s on error, early `LIMIT`, or cancellation.

### Constraints
- Zero compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Strict adherence to project code style: logical blank lines separating phases/steps + detailed comments documenting lifetimes and concurrency invariants.
- Existing direct unit-test constructors (`UnionSink(state, bool)`, `UnionSink(state, branch_idx, total_branches)`, `Pipeline` unit tests) must keep working or be cleanly updated with zero coverage loss.

---

## 3. Approaches Considered

| Criterion | Approach A: Full Clean-Slate Consolidation *(Chosen)* | Approach B: Conservative In-Place Helpers |
|---|---|---|
| **`pipeline.cpp` (3,948L) & 6 loops** | Single `PipelineDriver` state machine + split into 5 focused TUs (`pipeline_driver`, `parallel_gather`, `dag_scheduler`, `telemetry`, `pipeline`) | Extract private helpers inside monolithic `pipeline.cpp`; keep 3.9k-LOC TU |
| **`pipeline_builder.cpp` (2,625L)** | Split into 5 domain TUs behind `pipeline_builder_internal.hpp`; replace 16-param function with `LowerChainContext`/`LoweredChain`; remove `operator.hpp` umbrella | Keep monolithic file; minor helper cleanup only |
| **RTTI (`25` `dynamic_cast`)** | Zero `dynamic_cast` in `src/` via `SinkKind` + `ParallelSinkBase` + `PhysicalSource::SetWindowPartitionKeyCount` + firewall rule **2p** | Same |
| **4 OOM Blind Spots** | Full spill for `UnionState` & `DmlReturningState` (`TempBlockStream`), O(1) streaming `DependentJoinOp`, zero-clone tracked `PhysicalValues` | Hard-limit `53200` on `UnionState`/`DmlReturningState` without spill (large `UNION ALL` / `RETURNING` fail instead of spilling) |
| **Wave 3c Readiness** | Completely flat, decoupled runtime & builder ready for `window`/`scan`/`hash_join`/`hash_agg` consolidation | Leaves 6.5k LOC of tangled driver + builder debt blocking Wave 3c |

**Decision**: User selected **Approach A**. `TempBlockStream` is already live from Wave 3a, making real spill support for `UnionState` and `DmlReturningState` low-cost while eliminating all OOM failures cleanly.

---

## 4. Detailed Technical Design

### 4.1 Single `PipelineDriver` & `pipeline.cpp` Decomposition

#### Module Layout
```
src/execution/
  pipeline.hpp                  # Public Pipeline, PipelineExecutor, PipelineBuilder (NO operator.hpp / operators/*)
  pipeline_driver.hpp           # Internal/reusable PipelineDriver + DrainOpSourceAdapter + LocalTelemetry
  pipeline_driver.cpp           # Single iterative Push/Pull/Drain state machine + RunToSink()
  telemetry.cpp                 # detail::PipelineTelemetryTable + FlushLocalTelemetry()
  parallel_gather.cpp           # Pipeline::ParallelGatherState + TryInit/Pull/CloseParallelGather
  dag_scheduler.cpp             # PipelineExecutor DAG scheduler + OlapAdmissionGate + Execute/PullNextChunk
  pipeline.cpp                  # QueryResultSink + Pipeline ctor/Execute/ExecuteParallel/PullNextChunk/Close
```

#### `PipelineDriver` Contract (`src/execution/pipeline_driver.hpp`)
`PipelineDriver` owns the intermediate stage buffers (`source_chunk_`, `op_chunks_`), per-operator resumption flags (`op_has_more_`, `op_finished_`), and drain cursor (`drain_op_idx_`), and exposes **two** execution modes backed by **one** core step engine (`NextChunk`):

```cpp
enum class DriverDrainPolicy : uint8_t {
  // Drain every operator `>= drain_op_idx_` (sequential `Execute`, sequential
  // `PullNextChunk`, and parallel coordinator drain).
  ALL_OPERATORS,

  // Drain only operators with `NeedsWorkerLocalDrain() == true` (parallel
  // worker main loop, concurrent drain worker, and parallel gather worker).
  WORKER_LOCAL_ONLY,
};

struct PipelineDriverConfig {
  // Non-owning handles — caller guarantees lifetime exceeds `PipelineDriver`.
  PhysicalSource* source = nullptr;           // Nullable when starting in drain-only mode
  const PhysicalPlanNode* source_plan = nullptr;

  // Operator chain `ops[0..N-1]` and parallel plan-node telemetry tags.
  // `op_plan_nodes` may be empty when telemetry is disabled; otherwise its
  // length matches `ops.size()`.
  std::span<PhysicalOperator* const> ops;
  std::span<const PhysicalPlanNode* const> op_plan_nodes;

  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  DriverDrainPolicy drain_policy = DriverDrainPolicy::ALL_OPERATORS;

  // Initial chunk capacity (`1..kStandardVectorSize`). `0` uses
  // `kStandardVectorSize`.
  size_t batch_capacity = kStandardVectorSize;

  // Starting drain index when `source == nullptr` (e.g. AQE-1 partial
  // short-circuit or coordinator post-parallel drain). When `source != nullptr`
  // starts in pull mode with `drain_op_idx_ = 0`.
  size_t initial_drain_op_idx = 0;

  // When true, records `touched` flags on `LocalTelemetry` so sequential
  // operators that produced 0 rows still flush timing cleanly; when false
  // (parallel workers), flushes only non-zero deltas to minimize contention.
  bool record_touched_flags = true;
};

class PipelineDriver {
 public:
  explicit PipelineDriver(PipelineDriverConfig cfg);

  // Pulls/advances the pipeline by at most one non-empty output batch.
  //   - `SourceResult::HAVE_MORE_OUTPUT`: `*out_chunk` references the driver's
  //     tail buffer (zero-copy `Reference()`) and is valid until the next
  //     `NextChunk()` / `Close()` call.
  //   - `SourceResult::FINISHED`: pipeline exhausted; `*out_chunk` is empty.
  // Note: for parallel gather callers that swap an owned recycled chunk out of
  // the driver, `NextChunkSwap(DataChunk* out_recycled)` swaps the tail buffer
  // (avoiding a `Reference()` + re-init cycle) and detaches shared buffers
  // when `!ops.empty()`.
  [[nodiscard]] Result<SourceResult> NextChunk(DataChunk* out_chunk);
  [[nodiscard]] Result<SourceResult> NextChunkSwap(DataChunk* out_recycled);

  // Drives `NextChunk()` to completion into `sink`, honoring
  // `SinkResult::FINISHED` (early stop skipping remaining upstream work and
  // drains) and recording sink telemetry on `sink_plan`.
  // Does NOT call `sink->Finalize()` (caller decides when to finalize, e.g.
  // coordinator after combining worker sinks vs sequential after `RunToSink`).
  [[nodiscard]] Status RunToSink(PhysicalSink* sink,
                                 const PhysicalPlanNode* sink_plan);

  // Flushes accumulated `LocalTelemetry` once to `telemetry_` and closes
  // `ops` + `source` (if `close_operators == true`). Idempotent & noexcept.
  void FlushTelemetry() noexcept;
  void Close(bool close_operators = true) noexcept;

  // Allows `PullNextChunk` to hand off from `ParallelGatherState` directly into
  // coordinator drain mode starting at `drain_op_idx` (e.g. Case 6b / LEFT
  // unmatched build rows) without re-allocating a new pipeline.
  void EnterDrainOnlyMode(size_t drain_op_idx, size_t new_batch_capacity);

  [[nodiscard]] bool finished() const noexcept { return finished_; }
};
```

#### Exact Mapping of All 6 Former Loops onto `PipelineDriver`
1. **Loop 1 — Sequential `Pipeline::Execute()`**:
   - Constructs `PipelineDriver` with `source = short_circuit_drain ? nullptr : source_.get()`, `initial_drain_op_idx = short_circuit_drain.value_or(0)`, `drain_policy = ALL_OPERATORS`, `batch_capacity = ComputeSequentialBatchCapacity()`, `record_touched_flags = true`.
   - Calls `driver.RunToSink(sink_.get(), sink_plan_node_)`, then `driver.Close(/*close_operators=*/true)` via RAII guard, then `CheckCancelled()` + `sink_->Finalize()`.
2. **Loop 2 — Parallel Coordinator Drain (`run_coordinator_drain`)**:
   - Constructs `PipelineDriver` with `source = nullptr`, `ops = coordinator ops`, `drain_policy = ALL_OPERATORS`, `batch_capacity = kStandardVectorSize`, `record_touched_flags = true`.
   - Calls `driver.RunToSink(target_sink, sink_plan_node_)` + `driver.Close(/*close_operators=*/false)`.
3. **Loop 3 — Parallel Worker Main Loop (`worker_fn`)**:
   - Constructs `PipelineDriver` with `source = stage.source.get()`, `ops = stage.ops`, `drain_policy = WORKER_LOCAL_ONLY`, `batch_capacity = kStandardVectorSize`, `record_touched_flags = false`.
   - Calls `driver.RunToSink(local_sink, sink_plan_node_)` + RAII `driver.Close(/*close_operators=*/true)`.
4. **Loop 4 — Parallel Concurrent Drain Worker (`drain_worker_fn`)**:
   - Wraps `stg.drain_op` in a 30-line `DrainOpSourceAdapter final : public PhysicalSource` whose `GetData(DataChunk* out)` calls `drain_op_->Drain(out)` (translating `OperatorResult::FINISHED` -> `SourceResult::FINISHED`, `HAVE_MORE_OUTPUT`/`NEED_MORE_INPUT` -> `SourceResult::HAVE_MORE_OUTPUT`, and `Close()` -> `drain_op_->Close()`).
   - Constructs `PipelineDriver` with `source = &adapter`, `source_plan = op_plan_nodes_[concurrent_drain_op_idx]`, `ops = stg.downstream_ops`, `op_plan_nodes = op_plan_nodes_.subspan(concurrent_drain_op_idx + 1)`, `drain_policy = WORKER_LOCAL_ONLY`, `record_touched_flags = false`.
   - Calls `driver.RunToSink(local_sink, sink_plan_node_)` + RAII `driver.Close(/*close_operators=*/true)`.
5. **Loop 5 — Parallel Streaming Gather Worker (`ParallelGatherState::WorkerSlot`)**:
   - Each `WorkerSlot` embeds `std::unique_ptr<PipelineDriver> driver` configured with `source = slot.source.get()`, `ops = slot.ops`, `drain_policy = WORKER_LOCAL_ONLY`, `record_touched_flags = false`.
   - `RunWorkerBurst` simply loops up to `kGatherBurstChunks` calling `slot.driver->NextChunkSwap(&recycled)`!
6. **Loop 6 — Sequential Streaming (`Pipeline::PullNextChunk`)**:
   - `StreamState` embeds `std::unique_ptr<PipelineDriver> driver` configured with `source = short_circuit_drain ? nullptr : source_.get()`, `initial_drain_op_idx = short_circuit_drain.value_or(0)`, `drain_policy = ALL_OPERATORS`, `batch_capacity = ComputeSequentialBatchCapacity()`, `record_touched_flags = true`.
   - `PullNextChunk(out_chunk)` delegates directly to `stream_.driver->NextChunk(out_chunk)` (or `PullNextChunkParallelGather`, which transitions seamlessly to `stream_.driver->EnterDrainOnlyMode(0, kStandardVectorSize)` if coordinator post-parallel drain is needed!).

#### Critical `PipelineDriver` Invariants Preserved Verbatim
- **Reverse-order `Reset()`**: Before refilling `op_chunks_[k]` (or `source_chunk_`), reset `op_chunks_[N-1]` down to `op_chunks_[k]` in reverse order so downstream zero-copy `Reference()`/`ReferenceAndSlice()` drops `VectorBuffer::use_count()` back to `1` before the upstream operator writes.
- **`OperatorResult::FINISHED` semantics**: When `ops_[j]->Execute(...)` returns `FINISHED`, set `op_finished_[j] = 1`, clear `op_has_more_[0..j-1] = 0`, advance `drain_op_idx_ = std::max(drain_op_idx_, j + 1)`, stop pulling from `source_` (`source_exhausted_ = true`), and still propagate `op_chunks_[j]` (if non-empty) through `ops_[j+1..N-1]` — letting any downstream `op_has_more_[k]` finish on subsequent `NextChunk` calls before draining `ops_[drain_op_idx_..N-1]`.
- **`SinkResult::FINISHED` semantics**: In `RunToSink()`, as soon as `sink->Consume(chunk)` returns `SinkResult::FINISHED`, mark `finished_ = true` and return `Status::Ok()` immediately without pulling or draining further (matching `finished_cutoff = ops.size() + 1`).
- **Cancellation**: Check `exec_ctx_->CheckCancelled()` before every source `GetData()`, every operator `Execute()`, and every operator `Drain()` call.
- **Zero-row `Drain` / `Execute` skip**: If an operator returns `NEED_MORE_INPUT` or `HAVE_MORE_OUTPUT` with `output->size() == 0`, loop immediately without pushing an empty chunk downstream.
- **Empty-pipeline (`ops.empty()`) fast path**: `source_chunk_` IS the tail chunk; `NextChunk` calls `out_chunk->Reference(source_chunk_)` (or `NextChunkSwap` swaps `source_chunk_` directly with zero `DetachSharedBuffers()` needed since no operators aliased it, matching existing `pipeline.cpp:2606`).

---

### 4.2 `PipelineBuilder` Decomposition

#### Private Shared Header (`src/execution/pipeline_builder_internal.hpp`)
Strictly private to `src/execution/pipeline_builder*.cpp` (enforced by firewall rule **2q**). Declares:

```cpp
namespace rocksql::pipeline_builder_detail {

// Mutable build-time accumulator passed by reference through all domain
// lowerers (replaces 11 of the 16 former parameters of `BuildPipelineChain`).
struct LowerChainContext {
  Transaction* txn = nullptr;
  Catalog* catalog = nullptr;
  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  std::vector<PipelineExecutor::PipelineStage>* stages = nullptr;
  std::vector<PipelineExecutor::StageMeta>* stage_meta = nullptr;
  std::vector<size_t>* current_deps = nullptr;
  bool* current_must_run_serial = nullptr;
  bool collect_telemetry = false;
  uint32_t max_parallel_workers = 0;
  std::shared_ptr<const RuntimeFilterRegistry> rf_registry;
  std::shared_ptr<CteExecRegistry> cte_registry;
  std::shared_ptr<WorkTableRegistry> work_table_registry;
};

// Output of lowering a subplan into an open streaming pipeline tail.
struct LoweredChain {
  std::unique_ptr<PhysicalSource> source;
  const PhysicalPlanNode* source_plan = nullptr;
  std::vector<std::unique_ptr<PhysicalOperator>> ops;
  std::vector<const PhysicalPlanNode*> op_plans;
  std::vector<Pipeline::EmptyBuildGuard> empty_build_guards;
};

// Shared orchestration helpers defined in `pipeline_builder.cpp`:
Result<LoweredChain> BuildPipelineChain(const PhysicalPlanNode& node,
                                        LowerChainContext& ctx);
size_t AppendPipelineStage(LowerChainContext& ctx,
                           std::unique_ptr<Pipeline> pipe,
                           std::vector<size_t> deps,
                           bool must_run_serial,
                           bool is_hash_join_build = false);
Status EmitBreaker(LowerChainContext& ctx,
                   LoweredChain child,
                   std::unique_ptr<PhysicalSink> sink,
                   const PhysicalPlanNode* sink_plan,
                   std::vector<size_t> deps,
                   bool must_run_serial,
                   bool is_hash_join_build = false);

// Shared AST/expression cloning & telemetry helpers:
std::vector<std::unique_ptr<BoundExpr>> CloneBoundExprs(...);
std::vector<BoundAggExpr> CloneBoundAggs(...);
std::vector<BoundOrderByItem> CloneOrderBy(...);
Result<std::optional<int64_t>> EvaluateLimitOrOffsetExpr(...);
bool PlanNodeExprsNeedSerial(const PhysicalPlanNode& node);

// Domain lowerers implemented across 4 focused TUs:
Result<LoweredChain> LowerScanOrStreamingNode(const PhysicalPlanNode& node,
                                              LowerChainContext& ctx);
Result<LoweredChain> LowerJoinNode(const PhysicalPlanNode& node,
                                   LowerChainContext& ctx);
Result<LoweredChain> LowerAnalyticsNode(const PhysicalPlanNode& node,
                                        LowerChainContext& ctx);
Result<LoweredChain> LowerSetOpOrCteOrDmlNode(const PhysicalPlanNode& node,
                                              LowerChainContext& ctx);

// Shared DML sink & CTE anchor helpers (eliminates interior vs root duplication):
struct DmlSinkBuildResult {
  std::unique_ptr<PhysicalSink> sink;
  std::shared_ptr<DmlReturningState> returning_state;
};
Result<DmlSinkBuildResult> BuildDmlSink(const PhysicalPlanNode& dml_node,
                                        bool with_returning,
                                        LowerChainContext& ctx);
Status MaterializeCteAnchorProducer(const PhysicalCteAnchorNode& anchor,
                                    LowerChainContext& ctx,
                                    std::vector<size_t>* out_producer_deps);

}  // namespace rocksql::pipeline_builder_detail
```

- Notice `CloneBoundRows` is **deleted** because `PhysicalValues` now borrows `PhysicalValuesNode::rows` directly (§4.4.4).
- Each domain `.cpp` includes **only** the operator header(s) for its own nodes (zero umbrella `execution/operator.hpp` in any `pipeline_builder*.cpp`).

---

### 4.3 Zero `dynamic_cast` via `SinkKind`, `ParallelSinkBase` & Virtual Source Hook

#### 1. `PhysicalSource` Virtual Hook (`src/execution/operator_base.hpp`)
Add one default no-op virtual method on `PhysicalSource`:
```cpp
// Hint invoked by `PipelineBuilder` when a `WINDOW` operator sits directly
// above a `SORT` source whose leading sort keys cover the window's
// `PARTITION BY` keys, allowing parallel `SortSource` slicing to snap chunk
// boundaries to complete partitions without RTTI/`dynamic_cast`.
virtual void SetWindowPartitionKeyCount(size_t /*key_count*/) noexcept {}
```
`SortSource` (`src/execution/operators/sort_topn_operators.hpp`) overrides `SetWindowPartitionKeyCount(size_t key_count) noexcept override`. Eliminates `pipeline_builder.cpp:1077`.

#### 2. `SinkKind` + `ParallelSinkBase<Derived, K>` (`src/execution/operator_base.hpp`)
```cpp
enum class SinkKind : uint8_t {
  GENERIC = 0,
  QUERY_RESULT,
  HASH_AGG,
  DISTINCT,
  TOP_N,
  UNION,
  SORT,
  HASH_JOIN_BUILD,
  CTE_MATERIALIZE,
};
```
On `PhysicalSink`:
```cpp
[[nodiscard]] virtual SinkKind Kind() const noexcept {
  return SinkKind::GENERIC;
}
```
And right below `PhysicalSink`, define the CRTP base:
```cpp
// CRTP base for parallel-capable sinks, providing O(1) tag-verified worker
// downcasting with zero RTTI (`dynamic_cast`). Subclasses inherit from
// `ParallelSinkBase<ConcreteSink, SinkKind::...>` and implement
// `CombineTypedWorkers(std::span<ConcreteSink*>)` (and optionally
// `CombineAndFinalizeTypedParallel(std::span<ConcreteSink*>, uint32_t)`).
template <typename Derived, SinkKind K>
class ParallelSinkBase : public PhysicalSink {
 public:
  [[nodiscard]] SinkKind Kind() const noexcept final { return K; }
  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] static Derived* CastWorker(PhysicalSink* sink) noexcept {
    return (sink != nullptr && sink->Kind() == K)
               ? static_cast<Derived*>(sink)
               : nullptr;
  }

  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) final {
    std::vector<Derived*> typed;
    if (Status st = ValidateWorkerSinks(worker_sinks, &typed); !st.ok()) {
      return st;
    }
    return CombineTypedWorkers(typed);
  }

  [[nodiscard]] Result<bool> CombineAndFinalizeParallel(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks,
      uint32_t effective_workers) final {
    std::vector<Derived*> typed;
    if (Status st = ValidateWorkerSinks(worker_sinks, &typed); !st.ok()) {
      return st;
    }
    return CombineAndFinalizeTypedParallel(typed, effective_workers);
  }

 protected:
  [[nodiscard]] virtual Status CombineTypedWorkers(
      std::span<Derived*> worker_sinks) = 0;

  [[nodiscard]] virtual Result<bool> CombineAndFinalizeTypedParallel(
      std::span<Derived*> /*worker_sinks*/, uint32_t /*effective_workers*/) {
    return false;
  }

 private:
  [[nodiscard]] static Status ValidateWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks,
      std::vector<Derived*>* out_typed) {
    out_typed->clear();
    if (worker_sinks == nullptr) {
      return Status::Ok();
    }
    out_typed->reserve(worker_sinks->size());
    for (const auto& s : *worker_sinks) {
      if (s == nullptr) {
        continue;
      }
      Derived* typed = CastWorker(s.get());
      if (typed == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ParallelSinkBase: worker sink SinkKind mismatch during combine");
      }
      out_typed->push_back(typed);
    }
    return Status::Ok();
  }
};
```

- All 8 parallel sinks (`QueryResultSink`, `HashAggSink`, `DistinctSink`, `TopNSink`, `UnionSink`, `SortSink`, `HashJoinBuildSink`, `CteMaterializeSink`) inherit from `ParallelSinkBase<Derived, SinkKind::...>` and implement `CombineTypedWorkers` (and `CombineAndFinalizeTypedParallel` for `HashAggSink`, `SortSink`, `HashJoinBuildSink`).
- Note on `QueryResultSink`, `HashAggSink`, `SortSink`, `HashJoinBuildSink`, `CteMaterializeSink`: `SupportsParallel()` remains `override` (NOT `final`) so sinks whose parallelism is runtime-conditional (e.g., `HashAggSink` or `CteMaterializeSink` when certain options disable parallel combine) can still override `SupportsParallel()` cleanly!
- Eliminates all **24** sink `dynamic_cast`s (and upgrades `QueryResultSink`'s unchecked `static_cast` to tag-verified casts). Together with `SetWindowPartitionKeyCount`, total `dynamic_cast` count across all of `src/` drops from **25 -> 0**.

---

### 4.4 Closing All 4 HTAP OOM Blind Spots

#### 4.4.1 `UnionState` (`src/execution/operators/scan_operators.hpp`, `src/execution/operators/union_table_func.cpp`)
- **Problem**: Currently stores boxed `std::vector<std::vector<Value>> rows` / `branch_rows[bi]` with zero `MemoryTracker` accounting and no spill.
- **New Layout**:
  - Replace boxed rows with per-slot `BranchBuffer`:
    ```cpp
    struct BranchBuffer {
      // Declared BEFORE `in_mem_tuples` / `spill_file` so C++ reverse member
      // destruction releases tracked allocations before `~MemoryTracker()`.
      MemoryTracker tracker;
      RowLayout layout;
      std::unique_ptr<TupleDataCollection> in_mem_tuples;
      TempBlockStream spill_file;
      bool spilled = false;
      uint64_t row_count = 0;

      // Scratch buffers reused across `AppendChunk` / `SpillToDisk` calls.
      std::vector<uint8_t> ser_buf;
      std::vector<uint8_t> row_buf;
    };
    ```
  - `UnionState` owns:
    - `std::vector<LogicalType> output_types;`
    - `const ExecContext* exec_ctx = nullptr;`
    - `detail::PipelineTelemetryTable* telemetry = nullptr;`
    - `const PhysicalPlanNode* plan_node = nullptr;`
    - `std::shared_ptr<SpillableStageGroup> stage_group;` (shared across branches + parallel workers so `MemoryManager` arbitrates memory fairly across concurrent `UNION` branches!)
    - `BranchBuffer legacy_branch;` (used by single-slot `UnionSink(state, bool)` unit-test constructor)
    - `std::vector<BranchBuffer> branches;` (pre-sized to `total_branches` in `InitBranches(total_branches, exec_ctx, telemetry, plan_node)` BEFORE any branch stage launches so concurrent DAG branches write 100% lock-free to disjoint `branches[bi]`!)
    - `std::atomic<uint32_t> completed_branches{0};` / `uint32_t total_branches = 0;` / `std::atomic<bool> finalized{false};`
    - `~UnionState()` calls `Cleanup()` to release `in_mem_tuples` and reset every `spill_file` (unlinking `.spill` files cleanly even on aborted/cancelled queries) and flush spill telemetry.
  - **Spill Trigger & Accounting (`AppendChunkToBranch`)**:
    - Attach `BranchBuffer::tracker` to `(exec_ctx->services.memory_manager, work_mem, ExecMemoryClass(exec_ctx), stage_group)`.
    - Append incoming `DataChunk` into `in_mem_tuples` (when `!spilled`) or serialize directly via `RowLayout::SerializeChunkRow` into `spill_file` (when `spilled`).
    - When `!spilled && tracker.ShouldSpill()`:
      - If `CanSpill(exec_ctx)` (non-empty `spill_dir` or non-null `temp_block_manager`): lazily open `spill_file` via `TempBlockManager::CreateStream("union", exec_ctx->config.spill_compression)` (falling back to standalone `TempBlockStream::Open(spill_dir, "union", codec)` if `temp_block_manager == nullptr`), stream all resident compact rows from `in_mem_tuples` into `spill_file`, destroy `in_mem_tuples` (releasing RAM immediately!), set `spilled = true`, and continue streaming incoming chunks to `spill_file`.
      - If spill directory is unavailable (e.g. minimal unit test without `spill_dir`): leave in-memory while respecting `MemoryManager` limit (`TryReserveNonSpillable` on global cap if set -> `53200 out_of_memory`).
    - On `UnionSink::Finalize()`: flush `spill_file` if `spilled`, report spill telemetry (`ReportSpillTelemetry`), and bump `completed_branches` / `finalized`.
  - **Parallel Worker Combine (`UnionSink::CombineTypedWorkers`)**:
    - `UnionSink::CreateWorkerSink()` creates a worker-local `UnionState` with `legacy_branch` bound to the same `exec_ctx` and `stage_group`.
    - `CombineTypedWorkers` merges workers in deterministic `0..W-1` order:
      - If neither target branch nor any worker spilled AND combined bytes fit in memory: append compact rows from each worker's `in_mem_tuples` into target's `in_mem_tuples` (triggering spill if `ShouldSpill()` trips mid-merge), destroying each worker's `in_mem_tuples` immediately after copying so peak RAM never spikes.
      - If target or any worker spilled: spill target's `in_mem_tuples` first (if not yet spilled), then stream each worker's `in_mem_tuples` or `spill_file` (`NewReader()`) sequentially into target's `spill_file`, calling `w->state_->Cleanup()` immediately after each worker is drained.
      - On any error or cancellation, clean up all remaining worker states before returning.
  - **`UnionSource` Read & Parallelism**:
    - Sequential `GetData`: iterates branches `0..B-1` in deterministic order, reading `in_mem_tuples->GatherRangeToChunk(...)` for in-memory branches and `TempBlockStream::Reader` + `RowLayout::DeserializeRowToChunk(...)` for spilled branches (packing across branch boundaries into a full `kStandardVectorSize` batch just like today).
    - Parallel `UnionSource`:
      - When **no branch spilled**: keep lock-free atomic prefix-offset range claiming (`next_row.fetch_add(1024)`) reading via `TupleDataCollection::GatherRangeToChunk` (zero boxing, strictly faster than old boxed `Value` reads!).
      - When **any branch spilled**: `UnionSource::SupportsParallel()` returns `false` (clean sequential read over `TempBlockStream::Reader`, avoiding mutex contention on compressed frames while keeping zero-copy/bounded RAM).
    - `UnionSource::Close()` releases any open `TempBlockStream::Reader` immediately.

#### 4.4.2 `DmlReturningState` (`src/execution/operators/dml_operators.hpp`, `src/execution/operators/insert.cpp`, `update.cpp`, `delete.cpp`)
- **Problem**: Unbounded, untracked `std::vector<DataChunk> chunks` with `void AppendRow(...)` and `void MarkFinalized(...)`.
- **New Layout**:
  - Update `DmlReturningState`:
    ```cpp
    struct DmlReturningState {
      // `tracker` declared FIRST so `chunks` and `spill_file` destruct before
      // `~MemoryTracker()`.
      MemoryTracker tracker;
      std::vector<LogicalType> output_types;
      RowLayout layout;
      const ExecContext* exec_ctx = nullptr;
      detail::PipelineTelemetryTable* telemetry = nullptr;
      const PhysicalPlanNode* plan_node = nullptr;

      // In-memory fast path for small/medium OLTP DMLs (`!spilled`).
      // Each finalized/active chunk's bytes are accounted in `tracker`.
      std::vector<DataChunk> chunks;
      uint64_t tracked_chunk_bytes = 0;

      // Active staging chunk used when `spilled == true` (flushed to
      // `spill_file` every `kStandardVectorSize` rows and on `MarkFinalized`).
      DataChunk spill_staging_chunk;
      TempBlockStream spill_file;
      std::vector<uint8_t> ser_buf;
      bool spilled = false;

      uint64_t rows_affected = 0;
      bool finalized = false;

      explicit DmlReturningState(
          std::vector<LogicalType> types,
          const ExecContext* ctx = nullptr,
          detail::PipelineTelemetryTable* tel = nullptr,
          const PhysicalPlanNode* node = nullptr);
      ~DmlReturningState();

      [[nodiscard]] Status AppendRow(std::span<const Value> user_row);
      [[nodiscard]] Status MarkFinalized(uint64_t total_rows);
      void Cleanup() noexcept;
    };
    ```
  - **Fast Path vs Spill Path**:
    - **Small OLTP DMLs (`!spilled`)**: Append rows into `chunks.back()` (zero overhead — identical hot path to today!), charging exact `DataChunk::AllocatedBytes()` deltas to `tracker` whenever a chunk fills (`1024` rows) or grows significantly (e.g., large `TEXT`/`BYTEA`/`JSONB` values > 4 KiB).
    - **Spill Transition**: When `tracker.ShouldSpill()` triggers:
      - If spill storage is configured (`temp_block_manager != nullptr` or `!spill_dir.empty()`): open `spill_file` (`"dml_ret"`, `exec_ctx->config.spill_compression`), serialize all resident `chunks` in FIFO order into `spill_file`, `chunks.clear()`, release `tracked_chunk_bytes` from `tracker`, set `spilled = true`, and route subsequent rows through `spill_staging_chunk` -> `spill_file` every `kStandardVectorSize` rows.
      - If spill storage is not configured: enforce `tracker.TryReserveNonSpillable(delta)` -> returns `53200 out_of_memory` cleanly instead of unbounded OOM.
    - **`MarkFinalized(total_rows)`**: Flushes any remaining rows in `spill_staging_chunk` into `spill_file`, calls `spill_file.Flush()`, reports spill telemetry, and sets `rows_affected = total_rows; finalized = true;`.
    - **Error / Cancel / Close Safety**: All 3 DML sinks (`insert.cpp`, `update.cpp`, `delete.cpp`) propagate `Status` from `AppendRow` and `MarkFinalized`, and call `returning_state_->Cleanup()` on error/destructor if not finalized; `DmlReturningSource::Close()` closes any active `TempBlockStream::Reader` and calls `state_->Cleanup()` once drained.
  - **`DmlReturningSource::GetData`**:
    - If `!state_->spilled`: identical zero-copy `DrainBufferedDataChunk` over `state_->chunks[chunk_cursor_++]` (releasing drained chunk memory promptly after draining).
    - If `state_->spilled`: lazily open `reader_ = state_->spill_file.NewReader()` on first `GetData` and deserialize up to `kStandardVectorSize` rows per batch via `RowLayout::DeserializeRowToChunk`, preserving exact FIFO row order.

#### 4.4.3 `DependentJoinOp` (`src/execution/operators/cte_subquery_operators.hpp`, `src/execution/operators/dependent_join.cpp`)
- **Problem**: Materializes and boxes the entire correlated right subplan (`Execute() + TakeResultRows()`) into untracked `active_right_rows_` for every outer row.
- **New True O(1)-RAM Streaming State Machine**:
  - **Delete** `active_right_rows_` and `right_cursor_` completely!
  - **Member lifetime order** (critical: C++ destroys members in reverse declaration order, so `active_right_exec_` MUST be declared **after** `active_outer_stack_` and `active_row_ctx_`):
    ```cpp
    // Lifetime invariant: `active_right_exec_` borrows `&active_row_ctx_`,
    // which in turn borrows `&active_outer_stack_`. Declaration order
    // guarantees `active_right_exec_` is destroyed first.
    std::vector<std::vector<Value>> active_outer_stack_;
    ExecContext active_row_ctx_;
    std::unique_ptr<PipelineExecutor> active_right_exec_;

    // Single-chunk streaming window for the active outer row (<= 1024 rows).
    DataChunk active_right_chunk_;
    SelectionVector right_pass_sel_;
    size_t right_pass_count_ = 0;
    size_t right_pass_cursor_ = 0;
    bool active_left_loaded_ = false;
    bool active_left_matched_ = false;
    ```
  - **Opening the inner stream (`OpenRightStreamForRow(input, l_row)`)**:
    - Check `exec_ctx_->CheckCancelled()`.
    - Update `active_outer_stack_` (preserving ancestor outer rows from `exec_ctx_->state.outer_rows` plus `ExtractChunkRow(input, l_row, left_types_)`).
    - Populate `active_row_ctx_` (`config.txn = txn_`, `services.catalog = catalog_`, `state.outer_rows = &active_outer_stack_`, `config.max_parallel_workers = 0`, `state.runtime_filters.reset()`, isolated shallow copies of `cte_registry` / `work_table_registry`).
    - Call `PipelineBuilder::BuildExecutor(*right_plan_, txn_, catalog_, collect_telemetry_, &active_row_ctx_)`, verify `exec->IsStreamable()`, and call `exec->ExecuteDependencies()` (running any inner pipeline breakers once before streaming the root pipeline).
  - **Pulling one filtered right chunk (`PullNextPassingRightBatch(input, l_row)`)**:
    - Loops calling `active_right_exec_->PullNextChunk(&active_right_chunk_)` (checking `exec_ctx_->CheckCancelled()` per chunk):
      - On `SourceResult::FINISHED`: closes `active_right_exec_` (`CloseActiveRightStream()`) and returns `false`.
      - If `active_right_chunk_.size() == 0`: continues.
      - If `condition_ == nullptr`: populates identity selection `0 .. n-1` (`right_pass_count_ = n`) without touching `cand_chunk_`, returns `true`.
      - If `condition_ != nullptr`: populates `cand_chunk_` (broadcasting `input[l_row]` into left cols `0..left_cols-1` and copying/referencing `active_right_chunk_` into right cols `left_cols..end`), runs `cond_exec_.Select(cand_chunk_, &right_pass_sel_)`, and if `pass_n > 0` sets `right_pass_count_ = pass_n`, returns `true`; otherwise continues pulling next chunk!
  - **Per-Join-Type Execution (Zero Right-Side Boxing!)**:
    - **`SEMI` / `ANTI`**: Calls `PullNextPassingRightBatch` **once** -> if `true`, immediately calls `CloseActiveRightStream()` (early exit on first match!), emits outer row accordingly, advances `++left_cursor_`.
    - **`MARK`**:
      - If `!mark_null_aware_ || mark_test_expr_ == nullptr`: calls `PullNextPassingRightBatch` **once** -> immediately `CloseActiveRightStream()`, emits `true`/`false`.
      - If `mark_null_aware_ && mark_test_expr_ != nullptr`: streams batches via `PullNextPassingRightBatch`, evaluating `mark_exec_` on only the passing rows (`right_pass_sel_[0..right_pass_count_-1]`) to fold `mark_state` (`0 = FALSE`, `1 = NULL`, `2 = TRUE`), stopping and calling `CloseActiveRightStream()` the instant `mark_state == 2`!
    - **`SINGLE`**: Streams batches via `PullNextPassingRightBatch`; on first match saves at most **1** row (`std::vector<Value> single_row`); as soon as total passing count `> 1`, immediately calls `CloseActiveRightStream()` and returns `21000 CARDINALITY_VIOLATION`!
    - **`INNER` / `LEFT`**: Keeps `active_right_exec_` open across `HAVE_MORE_OUTPUT` resumptions! Emits rows directly from `active_right_chunk_` at `right_pass_sel_[right_pass_cursor_++]` via `CopyChunkRowToChunk` (zero `Value` boxing!), pulling the next chunk only when `right_pass_cursor_ == right_pass_count_`. On EOF, closes `active_right_exec_`, emits NULL-padded row if `LEFT && !active_left_matched_`, and advances `++left_cursor_`.
  - **Deterministic Cleanup**:
    - Implement `CloseActiveRightStream() noexcept` (calls `active_right_exec_->CloseStream(); active_right_exec_.reset(); active_right_chunk_.Clear(); right_pass_count_ = right_pass_cursor_ = 0;`).
    - Override `PhysicalOperator::Close() noexcept override` to call `ResetInputCursor()` (which calls `CloseActiveRightStream()`) so early `LIMIT`, errors, cancellation, and suspended portal teardown NEVER leak an inner `TxnIterator` or inner spill file!

#### 4.4.4 `PhysicalValues` (`src/execution/operators/scan_operators.hpp`, `src/execution/operators/values.cpp`, `pipeline_builder_scans.cpp`)
- **Problem**: `CloneBoundRows` doubles AST RAM on every execution, allocates `eval_vecs` on every batch, has no `MemoryTracker`, and ignores `CheckCancelled()`.
- **New Layout**:
  - Change constructor to borrow `const std::vector<std::vector<std::unique_ptr<BoundExpr>>>* rows_ref` from `PhysicalValuesNode` (which is guaranteed to outlive `PipelineExecutor` across all callers — `Session::Execute`, `StreamingQueryState::plan_keepalive`, `DependentJoinOp`, `RecursiveUnionSource`). Delete `CloneBoundRows` from `pipeline_builder`.
  - Add `MemoryTracker tracker_` (bound to `exec_ctx->services.memory_manager`, `work_mem`, `ExecMemoryClass(exec_ctx)`), `uint64_t reserved_bytes_ = 0`, and `bool memory_accounted_ = false`.
  - Add reusable member `std::vector<Vector> eval_vecs_` (initialized **lazily** on the first non-`CONSTANT` expression cell, zero allocation for pure-constant `VALUES`!).
  - On first `GetData()`:
    - Compute the exact heap footprint of the borrowed `VALUES` payload (`rows.size() * cols * sizeof(Value)` + inline `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT` payload sizes across constant cells, capped/checked per 1024 cells with `exec_ctx_->CheckCancelled()`) and call `tracker_.TryReserveNonSpillable(footprint_bytes)` — failing cleanly with `53200 out_of_memory` if a gigantic `VALUES` table breaches `max_query_memory_bytes`!
  - In `GetData()` per batch: call `exec_ctx_->CheckCancelled()` before emitting each batch (and every 1024 cells on wide rows).
  - Override `Close() noexcept override` (and `~PhysicalValues()`) to clear `eval_vecs_` and release `reserved_bytes_` from `tracker_` immediately.

---

### 4.5 Compile-Firewall Rules (`scripts/check_layer_deps.py`)

Add three permanent Wave 3b invariants to `scripts/check_layer_deps.py`:
- **2p (`Zero dynamic_cast in src/`)**: Comment-stripped scan across all `src/**/*.{hpp,cpp}` confirming **zero** occurrences of `\bdynamic_cast\s*<`.
- **2q (`execution/pipeline_builder_internal.hpp` privacy)**: Only files matching `execution/pipeline_builder*.cpp` may include `execution/pipeline_builder_internal.hpp` (mirrors Rule **2l** for `server/session_internal.hpp`).
- **2r (`pipeline.hpp` & `pipeline_driver.hpp` operator decoupling)**: Neither `execution/pipeline.hpp` nor `execution/pipeline_driver.hpp` may transitively include `execution/operator.hpp` or any `execution/operators/*` header.

---

## 5. Verification Plan

1. **Compile-Firewall & Zero Warnings**:
   - `python3 scripts/check_layer_deps.py` passes with new rules **2p**, **2q**, **2r**.
   - Zero compiler/linker warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
2. **Targeted New & Updated Tests**:
   - **`PipelineDriver` & Parallel/Streaming Parity**:
     - Existing `StreamingPortalTest`, `ParallelRuntimeFilterTest`, `Phase54a*`, `Phase54b*`, `Phase55a*`, `Phase55b*` pass with bit-for-bit parity across all 6 execution modes (including AQE-1 short-circuit, Case 6b coordinator drain, concurrent Grace Hash drain, Yield-on-Full gather, early `LIMIT`, and cancellation).
   - **Zero `dynamic_cast` / `ParallelSinkBase`**:
     - Unit test verifying `ParallelSinkBase` rejects a mismatched `SinkKind` cleanly with `INTERNAL_ERROR` and all 8 parallel sinks report distinct `SinkKind`s.
   - **4 OOM Blind-Spot Tests** (new dedicated unit + integration tests):
     - `UnionState`: Large multi-branch `UNION ALL` under tight `work_mem` (`64kB`) triggers `TempBlockStream` spill (`LZ4` & `ZSTD`), preserves exact branch order (`0..B-1`), exercises parallel worker combine + concurrent DAG branch execution + spill telemetry + zero leaked `.spill` files and `MemoryManager::CurrentBytes() == 0` (including early `LIMIT` & cancellation).
     - `DmlReturningState`: Large `INSERT ... SELECT ... RETURNING`, `UPDATE ... RETURNING`, and `DELETE ... RETURNING` under tight `work_mem` (`64kB`) spills cleanly via `TempBlockStream`, preserves exact FIFO returning order, enforces `53200` when non-spillable memory cap is exceeded, and cleans up `.spill` files on error/cancel/rollback.
     - `DependentJoinOp`: `LATERAL` / correlated subquery returning thousands of right rows per outer row under tight `work_mem` runs in O(1) RAM (verifying peak `MemoryManager` stays tiny, `SEMI`/`ANTI`/`MARK` 3VL `TRUE`/`NULL`/`FALSE` & `SINGLE` `21000` short-circuit cleanly, and early `LIMIT` / cancellation closes inner `TxnIterator`s with zero leaks).
     - `PhysicalValues`: Large `VALUES` query respects `max_query_memory_bytes` (`53200` when exceeded), releases `MemoryTracker` to `0` on completion/cancel, handles mixed constant & non-constant expressions cleanly without per-batch `eval_vecs` churn.
3. **Full Fresh Regression & Sanitizer Gate**:
   - `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS).
   - `ctest --preset default -L e2e --output-on-failure` (100% PASS).
   - `ctest --preset asan-ubsan` on pipeline, parallel, streaming, union, returning, lateral/decorrelation, values, spill, and Phase 5/6 suites (0 errors).
   - `ctest --preset tsan` on parallel, DAG, gather, union, lateral, streaming, and Phase 5/6 suites (0 data races).

---

## 6. Verification Summary

- **Commits**: `c8c1019` (spec & plan) -> `3cbf235` (zero `dynamic_cast` via `ParallelSinkBase` & `SetWindowPartitionKeyCount`) -> `80c2422` (O(1) streaming `DependentJoinOp` & zero-clone tracked `PhysicalValues`) -> `2f52699` (`UnionState` & `DmlReturningState` `MemoryTracker` + `TempBlockStream` spill) -> `6643af8` (unified `PipelineDriver` + 5-TU `pipeline` split) -> `a45dd82` (5-TU `PipelineBuilder` domain split + `pipeline_builder_internal.hpp`) -> `9f9dbcd` (compile-firewall rules `2p`/`2q`/`2r`) -> `b08f442` (adversarial whole-branch review fixes: non-spillable `MemoryTracker` bucket alignment, active `ParallelGather` move safety, `UnionSink::CombineTypedWorkers` `ShouldSpill()` & cap, `EnterDrainOnlyMode` telemetry reset, `chunk->capacity()` bounds) -> `ae5a464` (`phase5_4b_test.cpp` `Session` before `Database` teardown order fix).
- **Compile-Firewall (`python3 scripts/check_layer_deps.py`)**: **PASS** (`152 headers, 170 TUs`; rules `2a`–`2r` all `[OK]`, including **0** `dynamic_cast<` in `src/`, strict `pipeline_builder_internal.hpp` privacy, and zero `execution/operator.hpp` / `execution/operators/*` transitive includes in `pipeline.hpp` & `pipeline_driver.hpp`).
- **Compiler Warnings (`-Wall -Wextra -Wpedantic`)**: **0 warnings** across `default`, `asan-ubsan`, and `tsan`.
- **Default Functional Gate**: **881/881** non-E2E unit/integration/SLT tests PASS (100%, 60.16s) + **1/1 `e2e_pytest`** (100 live PG wire E2E tests, 18.75s) PASS.
- **ASan+UBSan Gate**: **183/183** targeted pipeline, parallel, streaming, union/setops, returning, lateral/decorrelation, values, spill, and Phase 4/5/6 tests PASS (0 memory/UB errors, 16.30s).
- **TSan Gate**: **124/124** targeted parallel, DAG, gather, streaming, union/setops, returning, lateral/decorrelation, runtime-filter, and Phase 5/6 tests PASS (0 data races, 23.79s).
