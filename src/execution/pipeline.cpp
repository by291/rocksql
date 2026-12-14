// =============================================================================
// execution/pipeline.cpp — QueryResultSink & Pipeline Stage Orchestration
// =============================================================================
//
// Implements:
//   - `QueryResultSink`: bounded, memory-tracked terminal row/chunk materializer
//   - `Pipeline`: sequential `Execute()`, morsel-driven `ExecuteParallel()`,
//     AQE-1 empty-build short-circuiting, AQE-4 DOP sizing, and streaming
//     `PullNextChunk()` orchestration backed by the unified `PipelineDriver`.
//
// Sibling modules:
//   - `pipeline_driver.cpp`: single iterative Push/Pull/Drain state machine
//   - `telemetry.cpp`: `PipelineTelemetryTable` & `FlushLocalTelemetry`
//   - `parallel_gather.cpp`: Yield-on-Full bounded streaming `ParallelGatherState`
//   - `dag_scheduler.cpp`: `PipelineExecutor` multi-pipeline DAG scheduler
// =============================================================================

#include "execution/pipeline.hpp"
#include "execution/pipeline_driver.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"

#include "execution/operators/join_operators.hpp"
#include "execution/tuple_utils.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "runtime/cooperative_scheduler.hpp"

namespace rocksql {

SubqueryExecCache::SubqueryExecCache(RootMemoryPool* mgr, MemoryClass mem_class)
    : tracker(mgr, /*work_mem_bytes=*/0, /*is_spillable=*/false, mem_class) {}
SubqueryExecCache::SubqueryExecCache(
    std::shared_ptr<QueryMemoryPool> query_pool)
    : tracker(std::move(query_pool), /*work_mem_bytes=*/0,
              /*is_spillable=*/false) {}
SubqueryExecCache::~SubqueryExecCache() = default;

namespace detail {

bool PlanNodeHasUnsafeParallelExpr(const PhysicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }

  bool unsafe = false;
  ForEachPhysicalNodeExpr(
      *node,
      [&unsafe](const PhysicalExpr& expr) {
        if (unsafe) {
          return;
        }
        VisitPhysicalExpr(expr, [&unsafe](const PhysicalExpr& e) {
          if (unsafe) {
            return;
          }
          if (e.kind == PhysicalExprKind::SUBQUERY) {
            unsafe = true;
            return;
          }
          if (e.kind == PhysicalExprKind::SCALAR_FUNC) {
            const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(e);
            if (sf.func != nullptr &&
                sf.func->volatility == FunctionVolatility::VOLATILE) {
              unsafe = true;
            }
          }
        });
      },
      /*include_epq_predicates=*/false);
  return unsafe;
}

}  // namespace detail

// =============================================================================
// QueryResultSink
// =============================================================================

QueryResultSink::QueryResultSink(const ExecContext* exec_ctx,
                                 bool discard_results)
    : exec_ctx_(exec_ctx),
      discard_results_(discard_results),
      tracker_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                /*is_spillable=*/false)) {}

Result<SinkResult> QueryResultSink::Consume(const DataChunk& chunk) {
  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  // `EXPLAIN ANALYZE` discard sink: count output rows without materializing
  // or reserving result-buffer memory.
  if (discard_results_) {
    total_rows_ += row_count;
    return SinkResult::NEED_MORE_INPUT;
  }

  if (chunks_.empty() && column_types_.empty()) {
    column_types_ = chunk.types();
  }

  // Coalesce into `chunks_.back()` whenever the incoming batch fits cleanly in
  // its remaining capacity. Reserve the estimated incoming payload BEFORE
  // mutating `chunks_.back()` so a `53200 out_of_memory` rejection leaves
  // `StringHeap`, `ARRAY` `list_child_size`, and cardinality completely intact,
  // then reconcile exact post-append bytes for drift-free accounting.
  if (!chunks_.empty() &&
      chunks_.back().size() + row_count <= chunks_.back().capacity()) {
    const uint64_t incoming_est =
        EstimateChunkSlicePayloadBytes(chunk, /*start_row=*/0, row_count);
    if (incoming_est > 0 && !tracker_.TryReserveNonSpillable(incoming_est)) {
      return Status::Error(
          SqlState::OUT_OF_MEMORY,
          "query result buffer exceeded max_query_memory_bytes");
    }

    AppendChunkRows(&chunks_.back(), chunk, /*start_row=*/0, row_count);

    const uint64_t new_bytes = EstimateChunkMemoryBytes(chunks_.back());
    const uint64_t expected_tracked = last_chunk_tracked_bytes_ + incoming_est;
    if (new_bytes > expected_tracked) {
      tracker_.Reserve(new_bytes - expected_tracked);
    } else if (new_bytes < expected_tracked) {
      tracker_.Release(expected_tracked - new_bytes);
    }
    last_chunk_tracked_bytes_ = new_bytes;
    total_rows_ += row_count;
    return SinkResult::NEED_MORE_INPUT;
  }

  // OLTP / small-result compact sizing: keep the first small batch tight
  // (`cap == row_count` when `< 512` rows) so small queries avoid pre-allocating
  // a 1024-slot columnar chunk, while scaling to `kStandardVectorSize` (`1024`)
  // once a second chunk arrives or the batch is substantial (`>= 512` rows).
  const size_t new_cap = (chunks_.empty() && row_count < 512u)
                             ? row_count
                             : std::max<size_t>(kStandardVectorSize, row_count);

  DataChunk owned;
  owned.Initialize(column_types_, new_cap);
  AppendChunkRows(&owned, chunk, /*start_row=*/0, row_count);

  const uint64_t chunk_bytes = EstimateChunkMemoryBytes(owned);
  if (!tracker_.TryReserveNonSpillable(chunk_bytes)) {
    return Status::Error(SqlState::OUT_OF_MEMORY,
                         "query result buffer exceeded max_query_memory_bytes");
  }
  last_chunk_tracked_bytes_ = chunk_bytes;

  chunks_.push_back(std::move(owned));
  total_rows_ += row_count;
  return SinkResult::NEED_MORE_INPUT;
}

Status QueryResultSink::Finalize() {
  return Status::Ok();
}

std::vector<DataChunk> QueryResultSink::TakeChunks(
    OperatorMemoryPool* dst_pool) noexcept {
  if (dst_pool != nullptr) {
    tracker_.TransferTo(*dst_pool, tracker_.UsedBytes());
  } else {
    tracker_.Release(tracker_.UsedBytes());
  }
  total_rows_ = 0;
  last_chunk_tracked_bytes_ = 0;

  std::vector<DataChunk> out = std::move(chunks_);
  chunks_.clear();
  return out;
}

std::vector<std::vector<Value>> QueryResultSink::TakeRows() {
  std::vector<std::vector<Value>> out;
  out.reserve(static_cast<size_t>(total_rows_));

  for (const DataChunk& chunk : chunks_) {
    const size_t n = chunk.size();
    for (size_t r = 0; r < n; ++r) {
      out.push_back(ExtractChunkRow(chunk, r, column_types_));
    }
  }

  tracker_.Release(tracker_.UsedBytes());
  chunks_.clear();
  total_rows_ = 0;
  last_chunk_tracked_bytes_ = 0;
  return out;
}

std::unique_ptr<PhysicalSink> QueryResultSink::CreateWorkerSink() const {
  return std::make_unique<QueryResultSink>(exec_ctx_, discard_results_);
}

Status QueryResultSink::CombineTypedWorkers(
    std::span<QueryResultSink*> worker_sinks) {
  size_t extra_chunks = 0;
  for (const QueryResultSink* worker : worker_sinks) {
    extra_chunks += worker->chunks_.size();
  }
  chunks_.reserve(chunks_.size() + extra_chunks);

  for (QueryResultSink* worker : worker_sinks) {
    const uint64_t worker_bytes = worker->tracker_.UsedBytes();

    if (column_types_.empty() && !worker->column_types_.empty()) {
      column_types_ = worker->column_types_;
    }

    if (!worker->chunks_.empty()) {
      for (DataChunk& c : worker->chunks_) {
        chunks_.push_back(std::move(c));
      }
      total_rows_ += worker->total_rows_;
      last_chunk_tracked_bytes_ = worker->last_chunk_tracked_bytes_;
    } else if (worker->total_rows_ > 0) {
      total_rows_ += worker->total_rows_;
    }

    // Transfer tracked bytes directly without inflating `QueryPeakBytes()` or
    // double-counting against `RootMemoryPool::MaxQueryMemoryBytes()`.
    if (worker_bytes > 0) {
      worker->tracker_.TransferTo(tracker_, worker_bytes);
    }

    worker->chunks_.clear();
    worker->total_rows_ = 0;
    worker->last_chunk_tracked_bytes_ = 0;
  }

  return Status::Ok();
}

// =============================================================================
// Pipeline Lifecycle
// =============================================================================

Pipeline::Pipeline(std::unique_ptr<PhysicalSource> source,
                   std::vector<std::unique_ptr<PhysicalOperator>> operators,
                   std::unique_ptr<PhysicalSink> sink)
    : source_(std::move(source)),
      operators_(std::move(operators)),
      sink_(std::move(sink)) {}

Pipeline::Pipeline(std::unique_ptr<PhysicalSource> source,
                   std::vector<std::unique_ptr<PhysicalOperator>> operators,
                   std::unique_ptr<PhysicalSink> sink,
                   const PhysicalPlanNode* source_plan_node,
                   std::vector<const PhysicalPlanNode*> op_plan_nodes,
                   const PhysicalPlanNode* sink_plan_node,
                   detail::PipelineTelemetryTable* telemetry,
                   const ExecContext* exec_ctx)
    : exec_ctx_(exec_ctx),
      source_(std::move(source)),
      operators_(std::move(operators)),
      sink_(std::move(sink)),
      source_plan_node_(source_plan_node),
      op_plan_nodes_(std::move(op_plan_nodes)),
      sink_plan_node_(sink_plan_node),
      telemetry_(telemetry) {}

Pipeline&& Pipeline::PrepareForMove(Pipeline&& other) noexcept {
  // Drain any in-flight Yield-on-Full Gather workers AND close stream state
  // strictly BEFORE member initializers move `source_`, `operators_`, or
  // `op_plan_nodes_`, so the moved-to `Pipeline` never observes a half-closed
  // streaming cursor (`initialized == true`, `gather_ == nullptr`,
  // `driver == nullptr`).
  if (other.gather_ != nullptr) {
    other.CloseStream();
  }
  return std::move(other);
}

Pipeline::Pipeline(Pipeline&& other) noexcept
    : Pipeline(PrepareForMove(std::move(other)), MovePreparedTag{}) {}

Pipeline::Pipeline(Pipeline&& other, MovePreparedTag) noexcept
    : owned_exec_ctx_(std::move(other.owned_exec_ctx_)),
      exec_ctx_(other.exec_ctx_),
      source_(std::move(other.source_)),
      operators_(std::move(other.operators_)),
      sink_(std::move(other.sink_)),
      source_plan_node_(other.source_plan_node_),
      op_plan_nodes_(std::move(other.op_plan_nodes_)),
      sink_plan_node_(other.sink_plan_node_),
      telemetry_(other.telemetry_),
      empty_build_guards_(std::move(other.empty_build_guards_)),
      execute_called_(other.execute_called_),
      worker_budget_override_(other.worker_budget_override_),
      stream_(std::move(other.stream_)) {
  other.exec_ctx_ = nullptr;
  other.stream_.closed = true;
  other.stream_.finished = true;
}

Pipeline& Pipeline::operator=(Pipeline&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  CloseStream();
  if (other.gather_ != nullptr) {
    other.CloseStream();
  }

  owned_exec_ctx_ = std::move(other.owned_exec_ctx_);
  exec_ctx_ = other.exec_ctx_;
  source_ = std::move(other.source_);
  operators_ = std::move(other.operators_);
  sink_ = std::move(other.sink_);
  source_plan_node_ = other.source_plan_node_;
  op_plan_nodes_ = std::move(other.op_plan_nodes_);
  sink_plan_node_ = other.sink_plan_node_;
  telemetry_ = other.telemetry_;
  empty_build_guards_ = std::move(other.empty_build_guards_);
  execute_called_ = other.execute_called_;
  worker_budget_override_ = other.worker_budget_override_;
  stream_ = std::move(other.stream_);

  other.exec_ctx_ = nullptr;
  other.stream_.closed = true;
  other.stream_.finished = true;
  return *this;
}

Pipeline::~Pipeline() noexcept {
  CloseStream();
}

void Pipeline::CloseStream() noexcept {
  // Always drain and tear down any Yield-on-Full parallel Gather workers first
  // so no background burst can access `this`, `source_`, or `operators_`.
  CloseParallelGather();

  if (stream_.closed) {
    stream_.finished = true;
    return;
  }

  // Commit any accumulated lock-free streaming telemetry ONCE and release
  // driver stage buffers before closing operators and source.
  if (stream_.driver != nullptr) {
    stream_.driver->Close(/*close_operators=*/false);
    stream_.driver.reset();
  }

  // Close streaming operators before the source so operators holding inner
  // probe iterators (such as `IndexNestedLoopProbeOp`) release them
  // deterministically alongside the driving scan iterator.
  for (auto& op : operators_) {
    if (op != nullptr) {
      op->Close();
    }
  }
  if (source_ != nullptr) {
    source_->Close();
  }

  // Always mark both `closed` and `finished` so a closed or errored pipeline
  // can never re-enter `source_->GetData()` on a reset iterator.
  stream_.closed = true;
  stream_.finished = true;
}

size_t Pipeline::ComputeSequentialBatchCapacity() const noexcept {
  if (source_ == nullptr) {
    return kStandardVectorSize;
  }

  const size_t preferred = source_->PreferredBatchCapacity();
  if (preferred == 0 || preferred >= kStandardVectorSize) {
    return kStandardVectorSize;
  }

  for (const auto& op : operators_) {
    if (op == nullptr || !op->IsNonExpanding()) {
      return kStandardVectorSize;
    }
  }

  return preferred;
}

// =============================================================================
// Parallel Eligibility & Morsel-Driven Execution
// =============================================================================

bool Pipeline::CanParallelizePipeline() const noexcept {
  if (exec_ctx_ == nullptr || exec_ctx_->services.scheduler == nullptr ||
      exec_ctx_->config.max_parallel_workers <= 1) {
    return false;
  }
  if (worker_budget_override_ == 1) {
    return false;
  }
  if (CooperativeScheduler::InParallelWorker()) {
    return false;
  }
  if (exec_ctx_->services.scheduler->RecommendedParallelWorkers(
          exec_ctx_->CurrentWorkloadTier(),
          exec_ctx_->config.max_parallel_workers) <= 1) {
    return false;
  }

  if (source_ == nullptr || !source_->SupportsParallel()) {
    return false;
  }
  if (sink_ == nullptr || !sink_->SupportsParallel()) {
    return false;
  }

  // Validate every streaming operator through native virtual hooks:
  //   - Partition-aligned operators (e.g. `PhysicalWindowOperator`) may only
  //     sit directly after a source supporting partition-aligned slicing
  //     (`op_idx == 0` and `SupportsPartitionAlignedParallel(k)`).
  //   - Count coordinator/concurrent post-parallel drain operators so mixed
  //     drain topologies stay cleanly on the sequential path.
  size_t total_parallel_drain_ops = 0;
  size_t concurrent_drain_ops = 0;
  for (size_t op_idx = 0; op_idx < operators_.size(); ++op_idx) {
    const auto& op = operators_[op_idx];
    if (op == nullptr || !op->SupportsParallel()) {
      return false;
    }

    const size_t req_part = op->RequiredSourcePartitionKeyCount();
    if (req_part > 0) {
      if (op_idx != 0 || !source_->SupportsPartitionAlignedParallel(req_part)) {
        return false;
      }
    }

    if (op->NeedsParallelDrain()) {
      ++total_parallel_drain_ops;
    }
    if (op->SupportsConcurrentParallelDrain()) {
      ++concurrent_drain_ops;
    }
  }

  // Mixed-drain safety guard: reject any stage mixing multiple concurrent-drain
  // operators OR a concurrent-drain operator with another post-parallel drain
  // operator (e.g. spilled `HashJoin` followed by in-memory `LEFT`/`FULL`
  // `HashJoin`). Both cases fall back cleanly to sequential execution.
  if (concurrent_drain_ops > 1 ||
      (concurrent_drain_ops == 1 && total_parallel_drain_ops > 1)) {
    return false;
  }

  // Order-preserving sources (e.g. in-memory `SortSource`) require both an
  // order-preserving sink combine AND no post-parallel drain phase that would
  // append rows out of worker-ID order.
  if (source_->RequiresParallelOrderPreservation()) {
    if (!sink_->SupportsOrderedParallelCombine() ||
        total_parallel_drain_ops > 0 || concurrent_drain_ops > 0) {
      return false;
    }
  }

  // Reject any stage whose expressions contain nested subqueries or `VOLATILE`
  // functions so side effects, sequence increments, and outer-context accesses
  // execute strictly sequentially.
  if (detail::PlanNodeHasUnsafeParallelExpr(source_plan_node_) ||
      detail::PlanNodeHasUnsafeParallelExpr(
          source_->ParallelPrimaryPlanNode()) ||
      detail::PlanNodeHasUnsafeParallelExpr(
          source_->ParallelExtraExprPlanNode()) ||
      detail::PlanNodeHasUnsafeParallelExpr(sink_plan_node_)) {
    return false;
  }
  for (const PhysicalPlanNode* op_node : op_plan_nodes_) {
    if (detail::PlanNodeHasUnsafeParallelExpr(op_node)) {
      return false;
    }
  }

  return true;
}

Result<bool> Pipeline::ExecuteParallel(uint32_t num_workers) {
  // Step 1: Ask the source for its shared `GlobalSourceState` once on the
  // coordinator thread, passing any leading partition-alignment requirement
  // declared by `operators_[0]` (e.g. `PhysicalWindowOperator`).
  const size_t required_partition_keys =
      (!operators_.empty() && operators_[0] != nullptr)
          ? operators_[0]->RequiredSourcePartitionKeyCount()
          : 0;
  const ParallelSourceRequest source_req{num_workers, required_partition_keys};

  auto gs_res = source_->CreateGlobalSourceState(source_req);
  if (!gs_res.ok()) {
    return gs_res.status();
  }
  std::shared_ptr<GlobalSourceState> global_state = std::move(gs_res.value());
  if (global_state == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Pipeline::ExecuteParallel: source returned null GlobalSourceState");
  }

  // Always close shared global scan resources deterministically before
  // `CombineWorkerSinks()` / `Finalize()`, sequential fallback, or error.
  struct GlobalSourceCloseGuard {
    std::shared_ptr<GlobalSourceState>* gs;
    ~GlobalSourceCloseGuard() noexcept {
      if (gs != nullptr && *gs != nullptr) {
        (*gs)->Close();
      }
    }
  } global_close_guard{&global_state};

  // Inspect operator parallel-drain contracts once before dispatch.
  size_t total_parallel_drain_ops = 0;
  size_t concurrent_drain_ops = 0;
  size_t concurrent_drain_op_idx = operators_.size();
  for (size_t i = 0; i < operators_.size(); ++i) {
    if (operators_[i]->NeedsParallelDrain()) {
      ++total_parallel_drain_ops;
    }
    if (operators_[i]->SupportsConcurrentParallelDrain()) {
      ++concurrent_drain_ops;
      concurrent_drain_op_idx = i;
    }
  }

  // Helper closing coordinator-owned streaming operators deterministically.
  auto close_coordinator_ops = [&]() noexcept {
    for (auto& op : operators_) {
      if (op != nullptr) {
        op->Close();
      }
    }
  };

  // Drains `operators_[0 .. end)` on the coordinator thread via `PipelineDriver`
  // in drain-only mode, pushing post-EOF batches into `target_sink` while
  // accumulating telemetry lock-free and flushing once on exit.
  auto run_coordinator_drain = [&](PhysicalSink* target_sink) -> Status {
    std::vector<PhysicalOperator*> coord_op_ptrs;
    coord_op_ptrs.reserve(operators_.size());
    for (const auto& op : operators_) {
      coord_op_ptrs.push_back(op.get());
    }

    PipelineDriverConfig dcfg;
    dcfg.source = nullptr;
    dcfg.source_plan = source_plan_node_;
    dcfg.ops = coord_op_ptrs;
    dcfg.op_plan_nodes = op_plan_nodes_;
    dcfg.exec_ctx = exec_ctx_;
    dcfg.telemetry = telemetry_;
    dcfg.drain_policy = DriverDrainPolicy::ALL_OPERATORS;
    dcfg.batch_capacity = kStandardVectorSize;
    dcfg.initial_drain_op_idx = 0;
    dcfg.record_touched_flags = true;

    PipelineDriver driver(dcfg);
    struct DriverCloseGuard {
      PipelineDriver* drv;
      ~DriverCloseGuard() noexcept { drv->Close(/*close_operators=*/false); }
    } close_guard{&driver};

    return driver.RunToSink(target_sink, sink_plan_node_);
  };

  // Step 2: Coordinator-side short-circuit fast path (e.g., AlwaysFalse
  // Runtime Filter or empty materialized collection). Skip worker dispatch,
  // drain any downstream `LEFT`/`FULL` join directly into `sink_`, and
  // finalize once.
  if (global_state->IsShortCircuited()) {
    global_state->Close();
    source_->Close();

    if (total_parallel_drain_ops > 0) {
      if (Status drain_st = run_coordinator_drain(sink_.get());
          !drain_st.ok()) {
        close_coordinator_ops();
        return drain_st;
      }
    }

    close_coordinator_ops();

    if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      Status fin_st = sink_->Finalize();
      const auto t1 = std::chrono::steady_clock::now();
      const double ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      telemetry_->AddStats(sink_plan_node_, /*rows=*/0, ms);
      if (!fin_st.ok()) {
        return fin_st;
      }
      return true;
    }

    if (Status fin_st = sink_->Finalize(); !fin_st.ok()) {
      return fin_st;
    }
    return true;
  }

  // Step 3: Guardrails G1/G2 effective-worker admission. If the source proves
  // that parallelization cannot benefit this stage (e.g., single PK lookup,
  // small `IN` list, single spilled partition, or 1 giant Window partition),
  // close `global_state` and return `false` so `Pipeline::Execute()` falls
  // straight into the zero-allocation sequential loop.
  const uint32_t effective_workers = std::min<uint32_t>(
      num_workers, global_state->EffectiveWorkers(num_workers));
  if (effective_workers <= 1) {
    global_state->Close();
    return false;
  }

  // Step 4: Instantiate worker-local sources, cloned operator chains, and
  // worker-local sinks.
  struct WorkerStage {
    std::unique_ptr<PhysicalSource> source;
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
  };

  std::vector<WorkerStage> worker_stages(effective_workers);
  std::vector<std::unique_ptr<PhysicalSink>> worker_sinks(effective_workers);

  for (uint32_t wid = 0; wid < effective_workers; ++wid) {
    worker_stages[wid].source = source_->CreateWorkerSource(global_state, wid);
    if (worker_stages[wid].source == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Pipeline::ExecuteParallel: failed to create worker source");
    }

    worker_stages[wid].ops.reserve(operators_.size());
    for (const auto& op : operators_) {
      auto cloned = op->CloneForWorker();
      if (cloned == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Pipeline::ExecuteParallel: failed to clone worker operator");
      }
      worker_stages[wid].ops.push_back(std::move(cloned));
    }

    worker_sinks[wid] = sink_->CreateWorkerSink();
    if (worker_sinks[wid] == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Pipeline::ExecuteParallel: failed to create worker sink");
    }
  }

  // Step 5: Dispatch `effective_workers` parallel workers using `PipelineDriver`
  // with `DriverDrainPolicy::WORKER_LOCAL_ONLY` (so partition-sharded
  // `PhysicalWindowOperator` drains locally per worker while coordinator-owned
  // `NeedsParallelDrain()` operators like `HashJoinProbeOp` wait for Step 6).
  auto worker_fn = [&](uint32_t wid) -> Status {
    WorkerStage& stage = worker_stages[wid];
    PhysicalSink* local_sink = worker_sinks[wid].get();

    std::vector<PhysicalOperator*> op_ptrs;
    op_ptrs.reserve(stage.ops.size());
    for (const auto& op : stage.ops) {
      op_ptrs.push_back(op.get());
    }

    PipelineDriverConfig dcfg;
    dcfg.source = stage.source.get();
    dcfg.source_plan = source_plan_node_;
    dcfg.ops = op_ptrs;
    dcfg.op_plan_nodes = op_plan_nodes_;
    dcfg.exec_ctx = exec_ctx_;
    dcfg.telemetry = telemetry_;
    dcfg.drain_policy = DriverDrainPolicy::WORKER_LOCAL_ONLY;
    dcfg.batch_capacity = kStandardVectorSize;
    dcfg.record_touched_flags = false;

    PipelineDriver driver(dcfg);
    struct WorkerDriverGuard {
      PipelineDriver* drv;
      ~WorkerDriverGuard() noexcept { drv->Close(/*close_operators=*/true); }
    } worker_guard{&driver};

    return driver.RunToSink(local_sink, sink_plan_node_);
  };

  auto check_cancelled = [ctx = exec_ctx_]() -> Status {
    return (ctx != nullptr) ? ctx->CheckCancelled() : Status::Ok();
  };
  Status par_st = exec_ctx_->services.scheduler->RunParallel(
      effective_workers, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
      worker_fn);

  // Release shared scan iterators/readers and worker stages strictly after all
  // workers have unwound. Keep coordinator `operators_` open until after any
  // post-parallel `Drain()` pass completes.
  global_state->Close();
  worker_stages.clear();
  if (source_ != nullptr) {
    source_->Close();
  }

  if (!par_st.ok()) {
    close_coordinator_ops();
    // Destroying `worker_sinks` invokes every worker state destructor/Cleanup
    // and unlinks all worker `.spill` files cleanly.
    worker_sinks.clear();
    return par_st;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      close_coordinator_ops();
      worker_sinks.clear();
      return st;
    }
  }

  uint32_t max_workers_used = effective_workers;

  // Step 6: Post-parallel Drain (mutually exclusive 6a vs 6b guaranteed by
  // `CanParallelizePipeline()`'s mixed-drain check).
  if (concurrent_drain_ops == 1 && total_parallel_drain_ops == 1) {
    // Case 6a: Concurrent parallel drain (e.g. spilled Grace-Hash join pairs).
    auto dw_res =
        operators_[concurrent_drain_op_idx]->PrepareParallelDrain(num_workers);
    if (!dw_res.ok()) {
      close_coordinator_ops();
      worker_sinks.clear();
      return dw_res.status();
    }

    const uint32_t drain_workers =
        std::min<uint32_t>(num_workers, dw_res.value());
    if (drain_workers > 0) {
      max_workers_used = std::max(max_workers_used, drain_workers);

      // Grow `worker_sinks` if concurrent drain uses more workers than Step 5.
      while (worker_sinks.size() < drain_workers) {
        auto extra_sink = sink_->CreateWorkerSink();
        if (extra_sink == nullptr) {
          close_coordinator_ops();
          worker_sinks.clear();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Pipeline::ExecuteParallel: failed to create drain worker sink");
        }
        worker_sinks.push_back(std::move(extra_sink));
      }

      const size_t downstream_count =
          operators_.size() - (concurrent_drain_op_idx + 1);
      struct DrainWorkerStage {
        std::unique_ptr<PhysicalOperator> drain_op;
        std::vector<std::unique_ptr<PhysicalOperator>> downstream_ops;
      };

      std::vector<DrainWorkerStage> drain_stages(drain_workers);
      for (uint32_t wid = 0; wid < drain_workers; ++wid) {
        drain_stages[wid].drain_op =
            operators_[concurrent_drain_op_idx]->CreateParallelDrainWorker(
                drain_workers);
        if (drain_stages[wid].drain_op == nullptr) {
          close_coordinator_ops();
          worker_sinks.clear();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Pipeline::ExecuteParallel: failed to create parallel drain "
              "worker");
        }

        drain_stages[wid].downstream_ops.reserve(downstream_count);
        for (size_t j = concurrent_drain_op_idx + 1; j < operators_.size();
             ++j) {
          auto cloned = operators_[j]->CloneForWorker();
          if (cloned == nullptr) {
            close_coordinator_ops();
            worker_sinks.clear();
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Pipeline::ExecuteParallel: failed to clone downstream drain "
                "operator");
          }
          drain_stages[wid].downstream_ops.push_back(std::move(cloned));
        }
      }

      const PhysicalPlanNode* drain_plan_node =
          (concurrent_drain_op_idx < op_plan_nodes_.size())
              ? op_plan_nodes_[concurrent_drain_op_idx]
              : nullptr;
      const size_t down_plan_offset =
          std::min(concurrent_drain_op_idx + 1, op_plan_nodes_.size());
      const std::span<const PhysicalPlanNode* const> down_plan_nodes =
          std::span<const PhysicalPlanNode* const>(op_plan_nodes_)
              .subspan(down_plan_offset);

      auto drain_worker_fn = [&](uint32_t wid) -> Status {
        DrainWorkerStage& stg = drain_stages[wid];
        PhysicalSink* local_sink = worker_sinks[wid].get();

        DrainOpSourceAdapter drain_source(stg.drain_op.get());
        std::vector<PhysicalOperator*> down_op_ptrs;
        down_op_ptrs.reserve(stg.downstream_ops.size());
        for (const auto& op : stg.downstream_ops) {
          down_op_ptrs.push_back(op.get());
        }

        PipelineDriverConfig dcfg;
        dcfg.source = &drain_source;
        dcfg.source_plan = drain_plan_node;
        dcfg.ops = down_op_ptrs;
        dcfg.op_plan_nodes = down_plan_nodes;
        dcfg.exec_ctx = exec_ctx_;
        dcfg.telemetry = telemetry_;
        dcfg.drain_policy = DriverDrainPolicy::WORKER_LOCAL_ONLY;
        dcfg.batch_capacity = kStandardVectorSize;
        dcfg.record_touched_flags = false;

        PipelineDriver driver(dcfg);
        struct DrainDriverGuard {
          PipelineDriver* drv;
          ~DrainDriverGuard() noexcept { drv->Close(/*close_operators=*/true); }
        } cleanup_guard{&driver};

        return driver.RunToSink(local_sink, sink_plan_node_);
      };

      Status drain_par_st = exec_ctx_->services.scheduler->RunParallel(
          drain_workers, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
          drain_worker_fn);
      drain_stages.clear();
      if (!drain_par_st.ok()) {
        close_coordinator_ops();
        worker_sinks.clear();
        return drain_par_st;
      }
    }
  } else if (total_parallel_drain_ops > 0) {
    // Case 6b: Coordinator post-parallel `Drain()` pass (e.g. in-memory
    // `LEFT`/`FULL` `HashJoinProbeOp`). Drained unmatched rows flow into one
    // fresh worker-local sink merged strictly BEFORE `sink_->Finalize()`.
    std::unique_ptr<PhysicalSink> drain_sink = sink_->CreateWorkerSink();
    if (drain_sink == nullptr) {
      close_coordinator_ops();
      worker_sinks.clear();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Pipeline::ExecuteParallel: failed to create coordinator drain sink");
    }

    if (Status drain_st = run_coordinator_drain(drain_sink.get());
        !drain_st.ok()) {
      close_coordinator_ops();
      worker_sinks.clear();
      return drain_st;
    }

    worker_sinks.push_back(std::move(drain_sink));
  }

  // Release coordinator operators (and their shared `HashJoinState` memory)
  // eagerly BEFORE `CombineWorkerSinks()` / `Finalize()`.
  close_coordinator_ops();

  // Record parallelism telemetry on all participating plan nodes (recording
  // workers on BOTH `ParallelPrimaryPlanNode()` and
  // `ParallelExtraExprPlanNode()` when filter fusion is active so
  // `EXPLAIN ANALYZE` matches unfused execution verbatim).
  if (telemetry_ != nullptr) {
    const PhysicalPlanNode* primary_src_node =
        source_->ParallelPrimaryPlanNode();
    const PhysicalPlanNode* extra_src_node =
        source_->ParallelExtraExprPlanNode();
    if (primary_src_node != nullptr) {
      telemetry_->RecordWorkersUsed(primary_src_node, max_workers_used);
      telemetry_->RecordWorkersUsed(extra_src_node, max_workers_used);
    } else {
      telemetry_->RecordWorkersUsed(source_plan_node_, max_workers_used);
      telemetry_->RecordWorkersUsed(extra_src_node, max_workers_used);
    }
    for (const PhysicalPlanNode* op_node : op_plan_nodes_) {
      telemetry_->RecordWorkersUsed(op_node, max_workers_used);
    }
    telemetry_->RecordWorkersUsed(sink_plan_node_, max_workers_used);
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      worker_sinks.clear();
      return st;
    }
  }

  // Step 7: Attempt multi-threaded parallel combine + finalize via the native
  // `CombineAndFinalizeParallel` contract first. Sinks that decline (returning
  // `false` for Guardrail G1/G2 small stages or non-radix sinks) fall straight
  // through to standard `CombineWorkerSinks()` + `Finalize()`.
  if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    auto par_fin =
        sink_->CombineAndFinalizeParallel(&worker_sinks, max_workers_used);
    if (!par_fin.ok()) {
      worker_sinks.clear();
      const auto t1 = std::chrono::steady_clock::now();
      telemetry_->AddStats(
          sink_plan_node_, /*rows=*/0,
          std::chrono::duration<double, std::milli>(t1 - t0).count());
      return par_fin.status();
    }
    if (par_fin.value()) {
      worker_sinks.clear();
      const auto t1 = std::chrono::steady_clock::now();
      telemetry_->AddStats(
          sink_plan_node_, /*rows=*/0,
          std::chrono::duration<double, std::milli>(t1 - t0).count());
      return true;
    }

    Status comb_st = sink_->CombineWorkerSinks(&worker_sinks);
    worker_sinks.clear();
    if (!comb_st.ok()) {
      const auto t1 = std::chrono::steady_clock::now();
      telemetry_->AddStats(
          sink_plan_node_, /*rows=*/0,
          std::chrono::duration<double, std::milli>(t1 - t0).count());
      return comb_st;
    }

    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    Status fin_st = sink_->Finalize();
    const auto t1 = std::chrono::steady_clock::now();
    telemetry_->AddStats(
        sink_plan_node_, /*rows=*/0,
        std::chrono::duration<double, std::milli>(t1 - t0).count());
    if (!fin_st.ok()) {
      return fin_st;
    }
    return true;
  }

  {
    auto par_fin =
        sink_->CombineAndFinalizeParallel(&worker_sinks, max_workers_used);
    if (!par_fin.ok()) {
      worker_sinks.clear();
      return par_fin.status();
    }
    if (par_fin.value()) {
      worker_sinks.clear();
      return true;
    }
  }

  if (Status comb_st = sink_->CombineWorkerSinks(&worker_sinks);
      !comb_st.ok()) {
    worker_sinks.clear();
    return comb_st;
  }
  worker_sinks.clear();

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (Status fin_st = sink_->Finalize(); !fin_st.ok()) {
    return fin_st;
  }
  return true;
}

// =============================================================================
// Stage-Boundary AQE-1 Guard & Sequential / Streaming Entrypoints
// =============================================================================

std::optional<size_t>
Pipeline::FindEmptyBuildShortCircuitDrainStart() noexcept {
  if (empty_build_guards_.empty() ||
      (exec_ctx_ != nullptr && !exec_ctx_->config.enable_aqe)) {
    return std::nullopt;
  }

  std::optional<size_t> max_drain_start;
  for (const EmptyBuildGuard& guard : empty_build_guards_) {
    if (guard.state != nullptr && guard.state->build_finalized &&
        !guard.state->spilled &&
        (guard.state->total_build_rows == 0 ||
         !guard.state->HasAnyInMemoryBuildKeys())) {
      if (telemetry_ != nullptr && guard.plan_node != nullptr) {
        telemetry_->RecordAqeAction(
            guard.plan_node,
            static_cast<uint8_t>(AqeActionFlags::EMPTY_BUILD_SKIP));
      }
      const size_t drain_start = (guard.guarded_op_idx == kGuardWholePipeline)
                                     ? kGuardWholePipeline
                                     : (guard.guarded_op_idx + 1);
      if (!max_drain_start.has_value() || drain_start > *max_drain_start) {
        max_drain_start = drain_start;
      }
      RecordFlightEvent(LogComp::EXEC, FlightEvent::AQE_EMPTY_BUILD_SKIP,
                        static_cast<int64_t>(guard.guarded_op_idx),
                        static_cast<int64_t>(drain_start),
                        static_cast<int64_t>(operators_.size()));
      RSQL_LOG(EXEC, DEBUG, "aqe_empty_build_skip",
               KV("guarded_op_idx", guard.guarded_op_idx),
               KV("drain_start", drain_start), KV("ops", operators_.size()));
    }
  }
  return max_drain_start;
}

Status Pipeline::Execute() {
  if (stream_.initialized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Pipeline::Execute cannot be called after PullNextChunk()");
  }
  if (execute_called_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Pipeline::Execute called more than once");
  }
  execute_called_ = true;

  if (source_ == nullptr || sink_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Pipeline::Execute called with null source or sink");
  }

  // Always release any active source AND streaming-operator `TxnIterator`s
  // (e.g., `IndexNestedLoopProbeOp`) before returning — whether on normal
  // exhaustion, early `LIMIT` termination, or runtime error — so no iterator
  // outlives the pipeline into `Transaction::CommitStatement()`.
  struct PipelineCloseGuard {
    PhysicalSource* src;
    std::vector<std::unique_ptr<PhysicalOperator>>* ops;
    ~PipelineCloseGuard() noexcept {
      if (ops != nullptr) {
        for (auto& op : *ops) {
          if (op != nullptr) {
            op->Close();
          }
        }
      }
      if (src != nullptr) {
        src->Close();
      }
    }
  } pipeline_close_guard{source_.get(), &operators_};

  // Stage-boundary AQE-1: short-circuit safe probe pipelines whose `INNER` /
  // `SEMI` build stage finalized with 0 valid hash keys.
  const std::optional<size_t> short_circuit_drain =
      FindEmptyBuildShortCircuitDrainStart();
  if (short_circuit_drain.has_value() &&
      *short_circuit_drain >= operators_.size()) {
    if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      Status fin_st = sink_->Finalize();
      const auto t1 = std::chrono::steady_clock::now();
      telemetry_->AddStats(
          sink_plan_node_, /*rows=*/0,
          std::chrono::duration<double, std::milli>(t1 - t0).count());
      return fin_st;
    }
    return sink_->Finalize();
  }

  // Morsel-driven parallel execution fast path when enabled by session GUC and
  // all stages satisfy the native virtual parallel contracts + expression
  // safety checks (bypassed when AQE-1 already skipped the source with 0 rows).
  if (!short_circuit_drain.has_value() && CanParallelizePipeline()) {
    uint32_t effective_cap = exec_ctx_->config.max_parallel_workers;
    if (worker_budget_override_ > 0) {
      effective_cap = std::min(effective_cap, worker_budget_override_);
    }
    uint32_t num_workers =
        exec_ctx_->services.scheduler->RecommendedParallelWorkers(
            exec_ctx_->CurrentWorkloadTier(), effective_cap);

    // Unified Stage-Boundary AQE-4 + OLTP Protection Guardrails (G1 & G2):
    // dynamically size DOP for any materialized source reporting exact
    // finalized row count BEFORE creating `GlobalSourceState`.
    if (exec_ctx_->config.enable_aqe) {
      if (auto actual_rows_opt = source_->ActualMaterializedRows();
          actual_rows_opt.has_value()) {
        const uint64_t threshold = static_cast<uint64_t>(
            std::max(1.0, exec_ctx_->config.min_parallel_rows));
        uint32_t adaptive_workers = 1;
        if (*actual_rows_opt >= threshold) {
          const uint64_t desired =
              std::max<uint64_t>(2, *actual_rows_opt / threshold);
          adaptive_workers =
              static_cast<uint32_t>(std::min<uint64_t>(num_workers, desired));
        }
        if (adaptive_workers != num_workers) {
          if (telemetry_ != nullptr && source_plan_node_ != nullptr) {
            telemetry_->RecordAqeAction(
                source_plan_node_,
                static_cast<uint8_t>(AqeActionFlags::DOP_ADJUSTED));
          }
          RecordFlightEvent(LogComp::EXEC, FlightEvent::AQE_DOP_ADJUST,
                            static_cast<int64_t>(*actual_rows_opt),
                            static_cast<int64_t>(num_workers),
                            static_cast<int64_t>(adaptive_workers));
          RSQL_LOG(EXEC, DEBUG, "aqe_dop_adjusted",
                   KV("actual_rows", *actual_rows_opt),
                   KV("threshold", threshold),
                   KV("planned_workers", num_workers),
                   KV("adaptive_workers", adaptive_workers),
                   KV("effective_cap", effective_cap));
        }
        num_workers = adaptive_workers;
      }
    }

    if (num_workers > 1) {
      auto par_res = ExecuteParallel(num_workers);
      if (!par_res.ok()) {
        return par_res.status();
      }
      if (par_res.value()) {
        return Status::Ok();
      }
      // `EffectiveWorkers(num_workers) <= 1`: fall straight through into the
      // zero-allocation sequential driver below.
    }
  }

  std::vector<PhysicalOperator*> op_ptrs;
  op_ptrs.reserve(operators_.size());
  for (const auto& op : operators_) {
    if (op == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Pipeline::Execute encountered null operator");
    }
    op_ptrs.push_back(op.get());
  }

  if (short_circuit_drain.has_value()) {
    // Close skipped source and upstream operators `[0 .. *short_circuit_drain)`
    // immediately so zero source rows are read before draining downstream
    // `LEFT`/`FULL` joins.
    for (size_t i = 0; i < *short_circuit_drain; ++i) {
      operators_[i]->Close();
    }
    source_->Close();
  }

  PipelineDriverConfig dcfg;
  dcfg.source = short_circuit_drain.has_value() ? nullptr : source_.get();
  dcfg.source_plan = source_plan_node_;
  dcfg.ops = op_ptrs;
  dcfg.op_plan_nodes = op_plan_nodes_;
  dcfg.exec_ctx = exec_ctx_;
  dcfg.telemetry = telemetry_;
  dcfg.drain_policy = DriverDrainPolicy::ALL_OPERATORS;
  dcfg.batch_capacity = ComputeSequentialBatchCapacity();
  dcfg.initial_drain_op_idx = short_circuit_drain.value_or(0);
  dcfg.record_touched_flags = true;

  PipelineDriver driver(dcfg);
  struct DriverFlushGuard {
    PipelineDriver* drv;
    ~DriverFlushGuard() noexcept { drv->Close(/*close_operators=*/false); }
  } driver_guard{&driver};

  if (Status run_st = driver.RunToSink(sink_.get(), sink_plan_node_);
      !run_st.ok()) {
    return run_st;
  }

  // Check cooperative cancellation before blocking sink finalization (e.g.
  // `SortSink::Finalize` / `HashAggSink::Finalize` / `PhysicalUpdate::Finalize`).
  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    Status fin_st = sink_->Finalize();
    const auto t1 = std::chrono::steady_clock::now();
    driver.RecordSinkFinalizeTiming(
        sink_plan_node_,
        std::chrono::duration<double, std::milli>(t1 - t0).count());
    return fin_st;
  }

  return sink_->Finalize();
}

Result<SourceResult> Pipeline::PullNextChunk(DataChunk* out_chunk) {
  if (out_chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Pipeline::PullNextChunk called with null out_chunk");
  }

  // Drop any caller-held zero-copy references immediately without triggering
  // throwaway CoW `VectorBuffer` reallocations in `Vector::Reset()`.
  out_chunk->Clear();

  if (execute_called_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Pipeline::PullNextChunk cannot be called after Execute()");
  }

  if (stream_.finished) {
    CloseStream();
    return SourceResult::FINISHED;
  }

  if (!stream_.initialized) {
    if (source_ == nullptr) {
      CloseStream();
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Pipeline::PullNextChunk called with null source");
    }

    // Stage-boundary AQE-1 short-circuit for streaming portals (checked once
    // on first pull so telemetry is never double-recorded).
    const std::optional<size_t> short_circuit_drain =
        FindEmptyBuildShortCircuitDrainStart();
    if (short_circuit_drain.has_value() &&
        *short_circuit_drain >= operators_.size()) {
      stream_.initialized = true;
      CloseStream();
      return SourceResult::FINISHED;
    }

    // Attempt Yield-on-Full bounded parallel streaming Gather when eligible
    // (Guardrails G1/G2 & AQE-4 keep small/ordered/LIMIT stages on the
    // zero-allocation sequential driver).
    if (!short_circuit_drain.has_value()) {
      auto gather_init = TryInitParallelGather();
      if (!gather_init.ok()) {
        CloseStream();
        return gather_init.status();
      }
    }

    if (gather_ == nullptr) {
      std::vector<PhysicalOperator*> op_ptrs;
      op_ptrs.reserve(operators_.size());
      for (const auto& op : operators_) {
        if (op == nullptr) {
          CloseStream();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Pipeline::PullNextChunk encountered null operator");
        }
        op_ptrs.push_back(op.get());
      }

      if (short_circuit_drain.has_value()) {
        for (size_t i = 0; i < *short_circuit_drain; ++i) {
          operators_[i]->Close();
        }
        source_->Close();
      }

      const bool start_in_drain_only =
          short_circuit_drain.has_value() || stream_.source_short_circuited;

      PipelineDriverConfig dcfg;
      dcfg.source = start_in_drain_only ? nullptr : source_.get();
      dcfg.source_plan = source_plan_node_;
      dcfg.ops = op_ptrs;
      dcfg.op_plan_nodes = op_plan_nodes_;
      dcfg.exec_ctx = exec_ctx_;
      dcfg.telemetry = telemetry_;
      dcfg.drain_policy = DriverDrainPolicy::ALL_OPERATORS;
      dcfg.batch_capacity = ComputeSequentialBatchCapacity();
      dcfg.initial_drain_op_idx = short_circuit_drain.value_or(0);
      dcfg.record_touched_flags = true;

      stream_.driver = std::make_unique<PipelineDriver>(dcfg);
      stream_.initialized = true;
    }
  }

  if (gather_ != nullptr) {
    auto g_res = PullNextChunkParallelGather(out_chunk);
    if (!g_res.ok()) {
      return g_res.status();
    }
    if (g_res.value().has_value()) {
      return *g_res.value();
    }
    // `std::nullopt` signals clean handoff from parallel Gather to sequential
    // post-gather coordinator `Drain()` via `stream_.driver`.
  }

  if (stream_.driver == nullptr) {
    CloseStream();
    return SourceResult::FINISHED;
  }

  auto step_res = stream_.driver->NextChunk(out_chunk);
  if (!step_res.ok()) {
    CloseStream();
    return step_res.status();
  }
  if (step_res.value() == SourceResult::FINISHED) {
    CloseStream();
    return SourceResult::FINISHED;
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql
