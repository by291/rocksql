// =============================================================================
// execution/pipeline.cpp — Push Pipeline Runtime, Parallel Scheduler & Telemetry
// =============================================================================
//
// Implements the push-based vectorized pipeline execution runtime:
//   - `PipelineTelemetryTable`: per-node `EXPLAIN ANALYZE` timing/row tracking
//   - `QueryResultSink`: terminal row materializer
//   - `Pipeline`: linear stage execution, pull-steppable `PullNextChunk()`, and
//     Morsel-Driven parallel execution (`ExecuteParallel`)
//   - `PipelineExecutor`: topological multi-pipeline DAG runner
//
// Physical-plan lowering (`PipelineBuilder`) lives in `pipeline_builder.cpp`.
// =============================================================================

#include "execution/pipeline.hpp"

#include "execution/operators/dml_operators.hpp"
#include "execution/operators/join_operators.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "common/blocking_wait_scope.hpp"
#include "execution/olap_admission_gate.hpp"
#include "execution/parallel_executor.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

SubqueryExecCache::SubqueryExecCache(MemoryManager* mgr, MemoryClass mem_class)
    : tracker(mgr, /*work_mem_bytes=*/0, mem_class) {}
SubqueryExecCache::~SubqueryExecCache() = default;

// =============================================================================
// PipelineTelemetryTable
// =============================================================================

namespace detail {

size_t PipelineTelemetryTable::RegisterLocked(const PhysicalPlanNode* node) {
  assert(node != nullptr);
  auto [it, inserted] = index_by_node.emplace(node, records.size());
  if (inserted) {
    OperatorTelemetry tel;
    tel.plan_node = node;
    records.push_back(tel);
  }
  return it->second;
}

size_t PipelineTelemetryTable::Register(const PhysicalPlanNode* node) {
  std::lock_guard<std::mutex> lk(mu);
  return RegisterLocked(node);
}

void PipelineTelemetryTable::IncrementLoops(const PhysicalPlanNode* node,
                                            uint64_t delta) {
  if (node == nullptr || delta == 0) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].loops += delta;
}

void PipelineTelemetryTable::AddStats(const PhysicalPlanNode* node, uint64_t rows,
                                      double elapsed_ms) {
  if (node == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].actual_rows += rows;
  records[idx].elapsed_ms += elapsed_ms;
}

void PipelineTelemetryTable::AddStatsBatch(std::span<const StatDelta> deltas) {
  if (deltas.empty()) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  for (const StatDelta& d : deltas) {
    if (d.node == nullptr) {
      continue;
    }
    const size_t idx = RegisterLocked(d.node);
    records[idx].actual_rows += d.rows;
    records[idx].elapsed_ms += d.elapsed_ms;
  }
}

void PipelineTelemetryTable::RecordMemoryStats(
    const PhysicalPlanNode* node, uint64_t peak_memory_bytes,
    uint64_t spilled_bytes_delta, uint32_t spill_runs_delta,
    uint64_t spilled_uncompressed_bytes_delta) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].peak_memory_bytes =
      std::max(records[idx].peak_memory_bytes, peak_memory_bytes);
  records[idx].spilled_bytes += spilled_bytes_delta;
  records[idx].spilled_uncompressed_bytes +=
      (spilled_uncompressed_bytes_delta > 0) ? spilled_uncompressed_bytes_delta
                                             : spilled_bytes_delta;
  records[idx].spill_runs += spill_runs_delta;
}

void PipelineTelemetryTable::RecordWorkersUsed(const PhysicalPlanNode* node,
                                               uint32_t workers) {
  if (node == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].workers_used = std::max(records[idx].workers_used, workers);
}

void PipelineTelemetryTable::AddRfFilteredRows(const PhysicalPlanNode* node,
                                               uint64_t rows) {
  if (node == nullptr || rows == 0) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].rf_filtered_rows += rows;
}

void PipelineTelemetryTable::RecordAqeAction(const PhysicalPlanNode* node,
                                             uint8_t aqe_flag) {
  if (node == nullptr || aqe_flag == 0) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].aqe_flags |= aqe_flag;
}

void PipelineTelemetryTable::AddProfileStats(
    const PhysicalPlanNode* node, double io_wait_ms, double lock_wait_ms,
    uint64_t multiget_calls, uint64_t multiget_keys, uint64_t block_cache_hits,
    uint64_t block_cache_misses, uint64_t storage_bytes_read) {
  if (node == nullptr) {
    return;
  }
  if (io_wait_ms <= 0.0 && lock_wait_ms <= 0.0 && multiget_calls == 0 &&
      multiget_keys == 0 && block_cache_hits == 0 && block_cache_misses == 0 &&
      storage_bytes_read == 0) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].io_wait_ms += io_wait_ms;
  records[idx].lock_wait_ms += lock_wait_ms;
  records[idx].multiget_calls += multiget_calls;
  records[idx].multiget_keys += multiget_keys;
  records[idx].block_cache_hits += block_cache_hits;
  records[idx].block_cache_misses += block_cache_misses;
  records[idx].storage_bytes_read += storage_bytes_read;
}

}  // namespace detail

// =============================================================================
// QueryResultSink
// =============================================================================

QueryResultSink::QueryResultSink(const ExecContext* exec_ctx,
                                 bool discard_results)
    : exec_ctx_(exec_ctx),
      discard_results_(discard_results),
      tracker_(exec_ctx != nullptr ? exec_ctx->memory_manager : nullptr,
               /*work_mem_bytes=*/0, ExecMemoryClass(exec_ctx)) {}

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

  InvalidateCachedRows();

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
  const size_t new_cap =
      (chunks_.empty() && row_count < 512u)
          ? row_count
          : std::max<size_t>(kStandardVectorSize, row_count);

  DataChunk owned;
  owned.Initialize(column_types_, new_cap);
  AppendChunkRows(&owned, chunk, /*start_row=*/0, row_count);

  const uint64_t chunk_bytes = EstimateChunkMemoryBytes(owned);
  if (!tracker_.TryReserveNonSpillable(chunk_bytes)) {
    return Status::Error(
        SqlState::OUT_OF_MEMORY,
        "query result buffer exceeded max_query_memory_bytes");
  }
  last_chunk_tracked_bytes_ = chunk_bytes;

  chunks_.push_back(std::move(owned));
  total_rows_ += row_count;
  return SinkResult::NEED_MORE_INPUT;
}

Status QueryResultSink::Finalize() { return Status::Ok(); }

std::vector<DataChunk> QueryResultSink::TakeChunks(
    MemoryTracker* dst_tracker) noexcept {
  if (dst_tracker != nullptr) {
    tracker_.TransferBytesTo(dst_tracker, tracker_.used_bytes());
  } else {
    tracker_.Release(tracker_.used_bytes());
  }
  total_rows_ = 0;
  last_chunk_tracked_bytes_ = 0;
  InvalidateCachedRows();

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

  tracker_.Release(tracker_.used_bytes());
  chunks_.clear();
  total_rows_ = 0;
  last_chunk_tracked_bytes_ = 0;
  InvalidateCachedRows();
  return out;
}

const std::vector<std::vector<Value>>& QueryResultSink::rows() const {
  if (!cached_rows_built_) {
    cached_rows_.clear();
    cached_rows_.reserve(static_cast<size_t>(total_rows_));

    for (const DataChunk& chunk : chunks_) {
      const size_t n = chunk.size();
      for (size_t r = 0; r < n; ++r) {
        cached_rows_.push_back(ExtractChunkRow(chunk, r, column_types_));
      }
    }
    cached_rows_built_ = true;
  }

  return cached_rows_;
}

std::unique_ptr<PhysicalSink> QueryResultSink::CreateWorkerSink() const {
  return std::make_unique<QueryResultSink>(exec_ctx_, discard_results_);
}

Status QueryResultSink::CombineWorkerSinks(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) {
  if (worker_sinks == nullptr) {
    return Status::Ok();
  }

  InvalidateCachedRows();

  // Every worker sink passed here was allocated by `CreateWorkerSink()` on
  // this same `QueryResultSink`, so `static_cast` is exact without RTTI.
  size_t extra_chunks = 0;
  for (const auto& s : *worker_sinks) {
    if (s != nullptr) {
      extra_chunks += static_cast<const QueryResultSink*>(s.get())->chunks_.size();
    }
  }
  chunks_.reserve(chunks_.size() + extra_chunks);

  for (auto& s : *worker_sinks) {
    if (s == nullptr) {
      continue;
    }

    auto* worker = static_cast<QueryResultSink*>(s.get());
    const uint64_t worker_bytes = worker->tracker_.used_bytes();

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

    // Transfer tracked bytes directly without inflating `PeakBytes()` or
    // double-counting against `MemoryManager::MaxQueryMemoryBytes()`.
    if (worker_bytes > 0) {
      worker->tracker_.TransferBytesTo(&tracker_, worker_bytes);
    }

    worker->chunks_.clear();
    worker->total_rows_ = 0;
    worker->last_chunk_tracked_bytes_ = 0;
    worker->InvalidateCachedRows();
  }

  return Status::Ok();
}

// =============================================================================
// Pipeline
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
  // Drain any in-flight Yield-on-Full Gather workers strictly BEFORE member
  // initializers move `source_`, `operators_`, or `op_plan_nodes_`.
  if (other.gather_ != nullptr) {
    other.CloseParallelGather();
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
  other.stream_.local_tel.flushed = true;
}

Pipeline& Pipeline::operator=(Pipeline&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  CloseStream();
  if (other.gather_ != nullptr) {
    other.CloseParallelGather();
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
  other.stream_.local_tel.flushed = true;
  return *this;
}

Pipeline::~Pipeline() noexcept { CloseStream(); }

void Pipeline::FlushLocalTelemetry(LocalTelemetry* local) noexcept {
  if (local == nullptr || local->flushed) {
    return;
  }
  local->flushed = true;

  if (telemetry_ == nullptr) {
    return;
  }

  std::vector<detail::PipelineTelemetryTable::StatDelta> deltas;
  deltas.reserve(2 + local->op_rows.size());

  if (source_plan_node_ != nullptr &&
      (local->src_touched || local->src_rows > 0 || local->src_ms > 0.0)) {
    deltas.push_back({source_plan_node_, local->src_rows, local->src_ms});
  }

  for (size_t i = 0; i < local->op_rows.size(); ++i) {
    const PhysicalPlanNode* op_node =
        (i < op_plan_nodes_.size()) ? op_plan_nodes_[i] : nullptr;
    const bool touched =
        (i < local->op_touched.size() && local->op_touched[i] != 0);
    if (op_node != nullptr &&
        (touched || local->op_rows[i] > 0 || local->op_ms[i] > 0.0)) {
      deltas.push_back({op_node, local->op_rows[i], local->op_ms[i]});
    }
  }

  if (sink_plan_node_ != nullptr &&
      (local->sink_touched || local->sink_ms > 0.0)) {
    deltas.push_back({sink_plan_node_, /*rows=*/0, local->sink_ms});
  }

  if (!deltas.empty()) {
    telemetry_->AddStatsBatch(deltas);
  }
}

void Pipeline::CloseStream() noexcept {
  // Always drain and tear down any Yield-on-Full parallel Gather workers first
  // so no background burst can access `this`, `source_`, or `operators_`.
  CloseParallelGather();

  if (stream_.closed) {
    stream_.finished = true;
    return;
  }

  // Commit any accumulated lock-free streaming telemetry ONCE before closing
  // operators/source and clearing stage buffers.
  FlushLocalTelemetry(&stream_.local_tel);

  // Close streaming operators before the source so operators holding inner probe
  // iterators (such as `IndexNestedLoopProbeOp`) release them deterministically
  // alongside the driving scan iterator.
  for (auto& op : operators_) {
    if (op != nullptr) {
      op->Close();
    }
  }
  if (source_ != nullptr) {
    source_->Close();
  }

  stream_.source_chunk.Clear();
  for (DataChunk& chunk : stream_.op_chunks) {
    chunk.Clear();
  }
  stream_.op_has_more.clear();
  stream_.op_finished.clear();

  // Always mark both `closed` and `finished` so a closed or errored pipeline
  // can never re-enter `source_->GetData()` on a reset iterator.
  stream_.closed = true;
  stream_.finished = true;
}

Status Pipeline::PushThroughOperators(size_t op_idx, const DataChunk& input,
                                      std::vector<DataChunk>* op_chunks,
                                      size_t* finished_cutoff,
                                      LocalTelemetry* local_tel) {
  if (op_idx == operators_.size()) {
    if (input.size() == 0) {
      return Status::Ok();
    }

    Result<SinkResult> sink_res = SinkResult::NEED_MORE_INPUT;
    if (local_tel != nullptr && telemetry_ != nullptr &&
        sink_plan_node_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      sink_res = sink_->Consume(input);
      const auto t1 = std::chrono::steady_clock::now();
      // Breaker sinks record `actual_rows` when their downstream Source emits;
      // DML sinks record `rows_affected()` upon completion in PipelineExecutor.
      local_tel->sink_ms +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      local_tel->sink_touched = true;
    } else {
      sink_res = sink_->Consume(input);
    }

    if (!sink_res.ok()) {
      return sink_res.status();
    }
    if (sink_res.value() == SinkResult::FINISHED) {
      // Sink completed early: skip draining all operators upstream of sink.
      *finished_cutoff = std::max(*finished_cutoff, operators_.size() + 1);
    }
    return Status::Ok();
  }

  while (true) {
    // Check cooperative cancellation / statement deadline on every
    // `HAVE_MORE_OUTPUT` fan-out batch so high-fanout operators (such as
    // nested-loop or hash joins) abort without waiting for the entire input
    // chunk to drain.
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Reset `op_chunks[op_idx]` and all downstream chunks in reverse order so
    // any shared `VectorBuffer` references held downstream via `Reference()` /
    // `ReferenceAndSlice()` are dropped BEFORE `op_chunks[op_idx]` is reused.
    // `input` (`source_chunk` or `op_chunks[op_idx - 1]`) stays untouched so
    // `HAVE_MORE_OUTPUT` loops can re-read the exact same input batch safely.
    for (size_t j = op_chunks->size(); j-- > op_idx;) {
      (*op_chunks)[j].Reset();
    }

    DataChunk& out_chunk = (*op_chunks)[op_idx];
    const PhysicalPlanNode* op_node =
        (op_idx < op_plan_nodes_.size()) ? op_plan_nodes_[op_idx] : nullptr;

    Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
    if (local_tel != nullptr && telemetry_ != nullptr && op_node != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      op_res = operators_[op_idx]->Execute(input, &out_chunk);
      const auto t1 = std::chrono::steady_clock::now();
      local_tel->op_ms[op_idx] +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      if (op_res.ok()) {
        local_tel->op_rows[op_idx] += static_cast<uint64_t>(out_chunk.size());
      }
      local_tel->op_touched[op_idx] = 1u;
    } else {
      op_res = operators_[op_idx]->Execute(input, &out_chunk);
    }

    if (!op_res.ok()) {
      return op_res.status();
    }

    const OperatorResult status_tag = op_res.value();
    if (status_tag == OperatorResult::FINISHED) {
      // Stop pulling upstream once this final batch finishes flowing down,
      // while allowing downstream operators `> op_idx` to drain normally!
      *finished_cutoff = std::max(*finished_cutoff, op_idx + 1);
    }

    // Track downstream early termination separately from this operator's own
    // `FINISHED` signal: an upstream `FINISHED` (e.g., `PhysicalLimit` reaching
    // limit 0 after emitting its last slice) must NOT abort `HAVE_MORE_OUTPUT`
    // fan-out loops in downstream operators while draining that final batch.
    size_t downstream_cutoff = 0;

    // Critical Multi-Batch Invariant:
    // A selective operator (`PhysicalFilter`) or `LIMIT 0` can return with
    // `out_chunk.size() == 0`. Skip downstream operators and `sink_->Consume()`
    // for empty chunks.
    if (out_chunk.size() > 0) {
      if (Status st = PushThroughOperators(op_idx + 1, out_chunk, op_chunks,
                                           &downstream_cutoff, local_tel);
          !st.ok()) {
        return st;
      }
    }

    if (downstream_cutoff > 0) {
      *finished_cutoff = std::max(*finished_cutoff, downstream_cutoff);
    }

    // Continue calling `Execute(same_input, &out_chunk)` ONLY while this
    // operator returned `HAVE_MORE_OUTPUT` and no downstream stage triggered
    // early termination (`downstream_cutoff == 0`).
    if (status_tag != OperatorResult::HAVE_MORE_OUTPUT ||
        downstream_cutoff > 0) {
      break;
    }
  }

  return Status::Ok();
}

namespace {

// Returns true iff any expression directly attached to `node` contains a
// nested `BoundSubqueryExpr` or a `VOLATILE` scalar function (`nextval`,
// `random`, `gen_random_uuid`, etc.), making the stage ineligible for
// multi-worker morsel parallelization.
bool PlanNodeHasUnsafeParallelExpr(const PhysicalPlanNode* node) noexcept {
  if (node == nullptr) {
    return false;
  }
  bool unsafe = false;
  ForEachPhysicalNodeExpr(
      *node,
      [&unsafe](const BoundExpr& expr) {
        if (unsafe) {
          return;
        }
        VisitBoundExpr(expr, [&unsafe](const BoundExpr& e) {
          if (unsafe) {
            return;
          }
          if (e.kind == BoundExprKind::SUBQUERY) {
            unsafe = true;
            return;
          }
          if (e.kind == BoundExprKind::SCALAR_FUNC) {
            const auto& sf = static_cast<const BoundScalarFuncExpr&>(e);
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

}  // namespace

bool Pipeline::CanParallelizePipeline() const noexcept {
  if (exec_ctx_ == nullptr || exec_ctx_->parallel_executor == nullptr ||
      exec_ctx_->max_parallel_workers <= 1) {
    return false;
  }
  if (worker_budget_override_ == 1) {
    return false;
  }
  if (ParallelExecutor::InParallelWorker()) {
    return false;
  }
  if (exec_ctx_->parallel_executor->max_concurrency() <= 1) {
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
  if (PlanNodeHasUnsafeParallelExpr(source_plan_node_) ||
      PlanNodeHasUnsafeParallelExpr(source_->ParallelPrimaryPlanNode()) ||
      PlanNodeHasUnsafeParallelExpr(source_->ParallelExtraExprPlanNode()) ||
      PlanNodeHasUnsafeParallelExpr(sink_plan_node_)) {
    return false;
  }
  for (const PhysicalPlanNode* op_node : op_plan_nodes_) {
    if (PlanNodeHasUnsafeParallelExpr(op_node)) {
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
  bool any_worker_local_drain = false;
  size_t total_parallel_drain_ops = 0;
  size_t concurrent_drain_ops = 0;
  size_t concurrent_drain_op_idx = operators_.size();
  for (size_t i = 0; i < operators_.size(); ++i) {
    if (operators_[i]->NeedsWorkerLocalDrain()) {
      any_worker_local_drain = true;
    }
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

  // Drains `operators_[0 .. end)` on the coordinator thread, pushing any
  // emitted post-EOF batches through downstream operators into `target_sink`
  // while accumulating telemetry lock-free and flushing once on exit.
  auto run_coordinator_drain = [&](PhysicalSink* target_sink) -> Status {
    LocalTelemetry drain_tel;
    if (telemetry_ != nullptr) {
      drain_tel.op_rows.assign(operators_.size(), 0);
      drain_tel.op_ms.assign(operators_.size(), 0.0);
      drain_tel.op_touched.assign(operators_.size(), 0);
    }
    struct DrainTelGuard {
      Pipeline* pipe;
      LocalTelemetry* tel;
      ~DrainTelGuard() noexcept { pipe->FlushLocalTelemetry(tel); }
    } drain_tel_guard{this, &drain_tel};

    std::vector<DataChunk> drain_op_chunks(operators_.size());
    for (size_t i = 0; i < operators_.size(); ++i) {
      drain_op_chunks[i].Initialize(operators_[i]->OutputTypes(),
                                    kStandardVectorSize);
    }

    auto push_drain = [&](auto&& self, size_t op_idx, const DataChunk& input,
                          size_t* finished_cutoff) -> Status {
      if (op_idx == operators_.size()) {
        if (input.size() == 0) {
          return Status::Ok();
        }
        Result<SinkResult> sink_res = SinkResult::NEED_MORE_INPUT;
        if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          sink_res = target_sink->Consume(input);
          const auto t1 = std::chrono::steady_clock::now();
          drain_tel.sink_ms +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          drain_tel.sink_touched = true;
        } else {
          sink_res = target_sink->Consume(input);
        }
        if (!sink_res.ok()) {
          return sink_res.status();
        }
        if (sink_res.value() == SinkResult::FINISHED) {
          *finished_cutoff = std::max(*finished_cutoff, operators_.size() + 1);
        }
        return Status::Ok();
      }

      while (true) {
        if (exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        for (size_t j = drain_op_chunks.size(); j-- > op_idx;) {
          drain_op_chunks[j].Reset();
        }

        DataChunk& out_chunk = drain_op_chunks[op_idx];
        const PhysicalPlanNode* op_node =
            (op_idx < op_plan_nodes_.size()) ? op_plan_nodes_[op_idx] : nullptr;

        Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
        if (telemetry_ != nullptr && op_node != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          op_res = operators_[op_idx]->Execute(input, &out_chunk);
          const auto t1 = std::chrono::steady_clock::now();
          drain_tel.op_ms[op_idx] +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (op_res.ok()) {
            drain_tel.op_rows[op_idx] +=
                static_cast<uint64_t>(out_chunk.size());
          }
          drain_tel.op_touched[op_idx] = 1u;
        } else {
          op_res = operators_[op_idx]->Execute(input, &out_chunk);
        }

        if (!op_res.ok()) {
          return op_res.status();
        }

        const OperatorResult status_tag = op_res.value();
        if (status_tag == OperatorResult::FINISHED) {
          *finished_cutoff = std::max(*finished_cutoff, op_idx + 1);
        }

        size_t downstream_cutoff = 0;
        if (out_chunk.size() > 0) {
          if (Status st =
                  self(self, op_idx + 1, out_chunk, &downstream_cutoff);
              !st.ok()) {
            return st;
          }
        }

        if (downstream_cutoff > 0) {
          *finished_cutoff = std::max(*finished_cutoff, downstream_cutoff);
        }

        if (status_tag != OperatorResult::HAVE_MORE_OUTPUT ||
            downstream_cutoff > 0) {
          break;
        }
      }
      return Status::Ok();
    };

    size_t drain_start_idx = 0;
    for (size_t op_idx = 0; op_idx < operators_.size(); ++op_idx) {
      while (true) {
        if (exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        for (size_t j = drain_op_chunks.size(); j-- > op_idx;) {
          drain_op_chunks[j].Reset();
        }

        DataChunk& out_chunk = drain_op_chunks[op_idx];
        const PhysicalPlanNode* op_node =
            (op_idx < op_plan_nodes_.size()) ? op_plan_nodes_[op_idx] : nullptr;

        Result<OperatorResult> drain_res = OperatorResult::FINISHED;
        if (telemetry_ != nullptr && op_node != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          drain_res = operators_[op_idx]->Drain(&out_chunk);
          const auto t1 = std::chrono::steady_clock::now();
          drain_tel.op_ms[op_idx] +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (drain_res.ok()) {
            drain_tel.op_rows[op_idx] +=
                static_cast<uint64_t>(out_chunk.size());
          }
          drain_tel.op_touched[op_idx] = 1u;
        } else {
          drain_res = operators_[op_idx]->Drain(&out_chunk);
        }

        if (!drain_res.ok()) {
          return drain_res.status();
        }

        const OperatorResult status_tag = drain_res.value();
        size_t downstream_cutoff = 0;
        if (out_chunk.size() > 0) {
          if (Status st = push_drain(push_drain, op_idx + 1, out_chunk,
                                     &downstream_cutoff);
              !st.ok()) {
            return st;
          }
        }

        if (downstream_cutoff > 0) {
          drain_start_idx = std::max(drain_start_idx, downstream_cutoff);
          if (drain_start_idx > op_idx) {
            break;
          }
        }

        if (status_tag != OperatorResult::HAVE_MORE_OUTPUT) {
          break;
        }
      }

      if (drain_start_idx > op_idx + 1) {
        op_idx = drain_start_idx - 1;
      }
    }
    return Status::Ok();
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

  // Step 5: Dispatch `effective_workers` parallel workers, including per-worker
  // local `Drain()` for operators declaring `NeedsWorkerLocalDrain()` (such as
  // partition-sharded `PhysicalWindowOperator`).
  const bool track_telemetry = (telemetry_ != nullptr);
  const ExecContext* ctx = exec_ctx_;

  auto worker_fn = [&](uint32_t wid) -> Status {
    WorkerStage& stage = worker_stages[wid];
    PhysicalSink* local_sink = worker_sinks[wid].get();

    uint64_t local_src_rows = 0;
    double local_src_ms = 0.0;
    std::vector<uint64_t> local_op_rows(stage.ops.size(), 0);
    std::vector<double> local_op_ms(stage.ops.size(), 0.0);
    double local_sink_ms = 0.0;

    // Close worker operators/source and flush worker-local telemetry ONCE on
    // exit (eliminating per-batch mutex contention across worker threads).
    struct WorkerCleanupGuard {
      WorkerStage* stg;
      bool record_tel;
      detail::PipelineTelemetryTable* tel;
      const PhysicalPlanNode* src_node;
      const std::vector<const PhysicalPlanNode*>* op_nodes;
      const PhysicalPlanNode* sink_node;
      uint64_t* src_rows;
      double* src_ms;
      std::vector<uint64_t>* op_rows;
      std::vector<double>* op_ms;
      double* sink_ms;

      ~WorkerCleanupGuard() noexcept {
        for (auto& op : stg->ops) {
          if (op != nullptr) {
            op->Close();
          }
        }
        if (stg->source != nullptr) {
          stg->source->Close();
        }
        if (record_tel && tel != nullptr) {
          std::vector<detail::PipelineTelemetryTable::StatDelta> deltas;
          deltas.reserve(2 + op_rows->size());
          if (src_node != nullptr && (*src_rows > 0 || *src_ms > 0.0)) {
            deltas.push_back({src_node, *src_rows, *src_ms});
          }
          for (size_t i = 0; i < op_rows->size(); ++i) {
            const PhysicalPlanNode* on =
                (i < op_nodes->size()) ? (*op_nodes)[i] : nullptr;
            if (on != nullptr && ((*op_rows)[i] > 0 || (*op_ms)[i] > 0.0)) {
              deltas.push_back({on, (*op_rows)[i], (*op_ms)[i]});
            }
          }
          if (sink_node != nullptr && *sink_ms > 0.0) {
            deltas.push_back({sink_node, /*rows=*/0, *sink_ms});
          }
          if (!deltas.empty()) {
            tel->AddStatsBatch(deltas);
          }
        }
      }
    } worker_guard{&stage,        track_telemetry, telemetry_,
                   source_plan_node_, &op_plan_nodes_, sink_plan_node_,
                   &local_src_rows, &local_src_ms, &local_op_rows,
                   &local_op_ms,  &local_sink_ms};

    DataChunk source_chunk;
    source_chunk.Initialize(stage.source->OutputTypes(), kStandardVectorSize);

    std::vector<DataChunk> op_chunks(stage.ops.size());
    for (size_t i = 0; i < stage.ops.size(); ++i) {
      op_chunks[i].Initialize(stage.ops[i]->OutputTypes(), kStandardVectorSize);
    }

    auto push_ops = [&](auto&& self, size_t op_idx, const DataChunk& input,
                        size_t* finished_cutoff) -> Status {
      if (op_idx == stage.ops.size()) {
        if (input.size() == 0) {
          return Status::Ok();
        }
        Result<SinkResult> sink_res = SinkResult::NEED_MORE_INPUT;
        if (track_telemetry && sink_plan_node_ != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          sink_res = local_sink->Consume(input);
          const auto t1 = std::chrono::steady_clock::now();
          local_sink_ms +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
        } else {
          sink_res = local_sink->Consume(input);
        }
        if (!sink_res.ok()) {
          return sink_res.status();
        }
        if (sink_res.value() == SinkResult::FINISHED) {
          *finished_cutoff = std::max(*finished_cutoff, stage.ops.size() + 1);
        }
        return Status::Ok();
      }

      while (true) {
        if (ctx != nullptr) {
          if (Status st = ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        for (size_t j = op_chunks.size(); j-- > op_idx;) {
          op_chunks[j].Reset();
        }

        DataChunk& out_chunk = op_chunks[op_idx];
        Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
        if (track_telemetry && op_idx < op_plan_nodes_.size() &&
            op_plan_nodes_[op_idx] != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          op_res = stage.ops[op_idx]->Execute(input, &out_chunk);
          const auto t1 = std::chrono::steady_clock::now();
          local_op_ms[op_idx] +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (op_res.ok()) {
            local_op_rows[op_idx] += static_cast<uint64_t>(out_chunk.size());
          }
        } else {
          op_res = stage.ops[op_idx]->Execute(input, &out_chunk);
        }

        if (!op_res.ok()) {
          return op_res.status();
        }

        const OperatorResult status_tag = op_res.value();
        if (status_tag == OperatorResult::FINISHED) {
          *finished_cutoff = std::max(*finished_cutoff, op_idx + 1);
        }

        size_t downstream_cutoff = 0;
        if (out_chunk.size() > 0) {
          if (Status st =
                  self(self, op_idx + 1, out_chunk, &downstream_cutoff);
              !st.ok()) {
            return st;
          }
        }

        if (downstream_cutoff > 0) {
          *finished_cutoff = std::max(*finished_cutoff, downstream_cutoff);
        }

        if (status_tag != OperatorResult::HAVE_MORE_OUTPUT ||
            downstream_cutoff > 0) {
          break;
        }
      }

      return Status::Ok();
    };

    size_t worker_drain_start = 0;

    while (true) {
      if (ctx != nullptr) {
        if (Status st = ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      for (size_t i = op_chunks.size(); i-- > 0;) {
        op_chunks[i].Reset();
      }
      source_chunk.Reset();

      Result<SourceResult> src_res = SourceResult::FINISHED;
      if (track_telemetry && source_plan_node_ != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        src_res = stage.source->GetData(&source_chunk);
        const auto t1 = std::chrono::steady_clock::now();
        local_src_ms +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (src_res.ok()) {
          local_src_rows += static_cast<uint64_t>(source_chunk.size());
        }
      } else {
        src_res = stage.source->GetData(&source_chunk);
      }

      if (!src_res.ok()) {
        return src_res.status();
      }

      const bool source_finished = (src_res.value() == SourceResult::FINISHED);
      if (source_chunk.size() == 0) {
        if (source_finished) {
          break;
        }
        continue;
      }

      size_t finished_cutoff = 0;
      if (Status st = push_ops(push_ops, 0, source_chunk, &finished_cutoff);
          !st.ok()) {
        return st;
      }

      if (finished_cutoff > 0) {
        worker_drain_start = std::max(worker_drain_start, finished_cutoff);
        break;
      }

      if (source_finished) {
        break;
      }
    }

    // Worker-local post-EOF drain pass: strictly drains operators declaring
    // `NeedsWorkerLocalDrain()` (e.g. `PhysicalWindowOperator` flushing its
    // final open partition) without prematurely draining coordinator-owned
    // `NeedsParallelDrain()` operators (such as `HashJoinProbeOp`).
    if (any_worker_local_drain && worker_drain_start < stage.ops.size()) {
      for (size_t op_idx = worker_drain_start; op_idx < stage.ops.size();
           ++op_idx) {
        if (!stage.ops[op_idx]->NeedsWorkerLocalDrain()) {
          continue;
        }

        while (true) {
          if (ctx != nullptr) {
            if (Status st = ctx->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          for (size_t j = op_chunks.size(); j-- > op_idx;) {
            op_chunks[j].Reset();
          }

          DataChunk& out_chunk = op_chunks[op_idx];
          Result<OperatorResult> drain_res = OperatorResult::FINISHED;
          if (track_telemetry && op_idx < op_plan_nodes_.size() &&
              op_plan_nodes_[op_idx] != nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            drain_res = stage.ops[op_idx]->Drain(&out_chunk);
            const auto t1 = std::chrono::steady_clock::now();
            local_op_ms[op_idx] +=
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (drain_res.ok()) {
              local_op_rows[op_idx] += static_cast<uint64_t>(out_chunk.size());
            }
          } else {
            drain_res = stage.ops[op_idx]->Drain(&out_chunk);
          }

          if (!drain_res.ok()) {
            return drain_res.status();
          }

          const OperatorResult status_tag = drain_res.value();
          size_t downstream_cutoff = 0;
          if (out_chunk.size() > 0) {
            if (Status st =
                    push_ops(push_ops, op_idx + 1, out_chunk,
                             &downstream_cutoff);
                !st.ok()) {
              return st;
            }
          }

          if (downstream_cutoff > 0) {
            worker_drain_start =
                std::max(worker_drain_start, downstream_cutoff);
            if (worker_drain_start > op_idx) {
              break;
            }
          }

          if (status_tag != OperatorResult::HAVE_MORE_OUTPUT) {
            break;
          }
        }

        if (worker_drain_start > op_idx + 1) {
          op_idx = worker_drain_start - 1;
        }
      }
    }

    return Status::Ok();
  };

  Status par_st = exec_ctx_->parallel_executor->RunParallel(
      effective_workers, exec_ctx_, worker_fn);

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

      auto drain_worker_fn = [&](uint32_t wid) -> Status {
        DrainWorkerStage& stg = drain_stages[wid];
        PhysicalSink* local_sink = worker_sinks[wid].get();

        uint64_t local_drain_rows = 0;
        double local_drain_ms = 0.0;
        std::vector<uint64_t> local_down_rows(stg.downstream_ops.size(), 0);
        std::vector<double> local_down_ms(stg.downstream_ops.size(), 0.0);
        double local_sink_ms = 0.0;

        struct DrainWorkerCleanupGuard {
          DrainWorkerStage* stage;
          bool record_tel;
          detail::PipelineTelemetryTable* tel;
          size_t drain_idx;
          const std::vector<const PhysicalPlanNode*>* op_nodes;
          const PhysicalPlanNode* sink_node;
          uint64_t* drain_rows;
          double* drain_ms;
          std::vector<uint64_t>* down_rows;
          std::vector<double>* down_ms;
          double* sink_ms;

          ~DrainWorkerCleanupGuard() noexcept {
            for (auto& op : stage->downstream_ops) {
              if (op != nullptr) {
                op->Close();
              }
            }
            if (stage->drain_op != nullptr) {
              stage->drain_op->Close();
            }
            if (record_tel && tel != nullptr) {
              std::vector<detail::PipelineTelemetryTable::StatDelta> deltas;
              deltas.reserve(2 + down_rows->size());
              const PhysicalPlanNode* drain_node =
                  (drain_idx < op_nodes->size()) ? (*op_nodes)[drain_idx]
                                                 : nullptr;
              if (drain_node != nullptr &&
                  (*drain_rows > 0 || *drain_ms > 0.0)) {
                deltas.push_back({drain_node, *drain_rows, *drain_ms});
              }
              for (size_t i = 0; i < down_rows->size(); ++i) {
                const size_t global_idx = drain_idx + 1 + i;
                const PhysicalPlanNode* on =
                    (global_idx < op_nodes->size()) ? (*op_nodes)[global_idx]
                                                    : nullptr;
                if (on != nullptr &&
                    ((*down_rows)[i] > 0 || (*down_ms)[i] > 0.0)) {
                  deltas.push_back({on, (*down_rows)[i], (*down_ms)[i]});
                }
              }
              if (sink_node != nullptr && *sink_ms > 0.0) {
                deltas.push_back({sink_node, /*rows=*/0, *sink_ms});
              }
              if (!deltas.empty()) {
                tel->AddStatsBatch(deltas);
              }
            }
          }
        } cleanup_guard{&stg,           track_telemetry, telemetry_,
                        concurrent_drain_op_idx, &op_plan_nodes_,
                        sink_plan_node_, &local_drain_rows, &local_drain_ms,
                        &local_down_rows, &local_down_ms, &local_sink_ms};

        DataChunk drain_chunk;
        drain_chunk.Initialize(stg.drain_op->OutputTypes(),
                               kStandardVectorSize);

        std::vector<DataChunk> down_chunks(stg.downstream_ops.size());
        for (size_t i = 0; i < stg.downstream_ops.size(); ++i) {
          down_chunks[i].Initialize(stg.downstream_ops[i]->OutputTypes(),
                                    kStandardVectorSize);
        }

        auto push_down = [&](auto&& self, size_t d_idx, const DataChunk& input,
                             size_t* finished_cutoff) -> Status {
          if (d_idx == stg.downstream_ops.size()) {
            if (input.size() == 0) {
              return Status::Ok();
            }
            Result<SinkResult> sink_res = SinkResult::NEED_MORE_INPUT;
            if (track_telemetry && sink_plan_node_ != nullptr) {
              const auto t0 = std::chrono::steady_clock::now();
              sink_res = local_sink->Consume(input);
              const auto t1 = std::chrono::steady_clock::now();
              local_sink_ms +=
                  std::chrono::duration<double, std::milli>(t1 - t0).count();
            } else {
              sink_res = local_sink->Consume(input);
            }
            if (!sink_res.ok()) {
              return sink_res.status();
            }
            if (sink_res.value() == SinkResult::FINISHED) {
              *finished_cutoff =
                  std::max(*finished_cutoff, stg.downstream_ops.size() + 1);
            }
            return Status::Ok();
          }

          while (true) {
            if (ctx != nullptr) {
              if (Status st = ctx->CheckCancelled(); !st.ok()) {
                return st;
              }
            }

            for (size_t j = down_chunks.size(); j-- > d_idx;) {
              down_chunks[j].Reset();
            }

            DataChunk& out_chunk = down_chunks[d_idx];
            const size_t global_idx = concurrent_drain_op_idx + 1 + d_idx;
            Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
            if (track_telemetry && global_idx < op_plan_nodes_.size() &&
                op_plan_nodes_[global_idx] != nullptr) {
              const auto t0 = std::chrono::steady_clock::now();
              op_res = stg.downstream_ops[d_idx]->Execute(input, &out_chunk);
              const auto t1 = std::chrono::steady_clock::now();
              local_down_ms[d_idx] +=
                  std::chrono::duration<double, std::milli>(t1 - t0).count();
              if (op_res.ok()) {
                local_down_rows[d_idx] +=
                    static_cast<uint64_t>(out_chunk.size());
              }
            } else {
              op_res = stg.downstream_ops[d_idx]->Execute(input, &out_chunk);
            }

            if (!op_res.ok()) {
              return op_res.status();
            }

            const OperatorResult status_tag = op_res.value();
            if (status_tag == OperatorResult::FINISHED) {
              *finished_cutoff = std::max(*finished_cutoff, d_idx + 1);
            }

            size_t sub_cutoff = 0;
            if (out_chunk.size() > 0) {
              if (Status st = self(self, d_idx + 1, out_chunk, &sub_cutoff);
                  !st.ok()) {
                return st;
              }
            }

            if (sub_cutoff > 0) {
              *finished_cutoff = std::max(*finished_cutoff, sub_cutoff);
            }

            if (status_tag != OperatorResult::HAVE_MORE_OUTPUT ||
                sub_cutoff > 0) {
              break;
            }
          }

          return Status::Ok();
        };

        size_t down_drain_start = 0;

        while (true) {
          if (ctx != nullptr) {
            if (Status st = ctx->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          for (size_t j = down_chunks.size(); j-- > 0;) {
            down_chunks[j].Reset();
          }
          drain_chunk.Reset();

          Result<OperatorResult> drain_res = OperatorResult::FINISHED;
          if (track_telemetry &&
              concurrent_drain_op_idx < op_plan_nodes_.size() &&
              op_plan_nodes_[concurrent_drain_op_idx] != nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            drain_res = stg.drain_op->Drain(&drain_chunk);
            const auto t1 = std::chrono::steady_clock::now();
            local_drain_ms +=
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (drain_res.ok()) {
              local_drain_rows += static_cast<uint64_t>(drain_chunk.size());
            }
          } else {
            drain_res = stg.drain_op->Drain(&drain_chunk);
          }

          if (!drain_res.ok()) {
            return drain_res.status();
          }

          const OperatorResult status_tag = drain_res.value();
          size_t finished_cutoff = 0;
          if (drain_chunk.size() > 0) {
            if (Status st =
                    push_down(push_down, 0, drain_chunk, &finished_cutoff);
                !st.ok()) {
              return st;
            }
          }

          if (finished_cutoff > 0) {
            down_drain_start = std::max(down_drain_start, finished_cutoff);
            break;
          }
          if (status_tag != OperatorResult::HAVE_MORE_OUTPUT) {
            break;
          }
        }

        // Drain any downstream worker-local-drain operators after `drain_op`
        // finishes emitting, mirroring Step 5's worker-local drain loop.
        for (size_t d_idx = down_drain_start;
             d_idx < stg.downstream_ops.size(); ++d_idx) {
          if (!stg.downstream_ops[d_idx]->NeedsWorkerLocalDrain()) {
            continue;
          }

          while (true) {
            if (ctx != nullptr) {
              if (Status st = ctx->CheckCancelled(); !st.ok()) {
                return st;
              }
            }

            for (size_t j = down_chunks.size(); j-- > d_idx;) {
              down_chunks[j].Reset();
            }

            DataChunk& out_chunk = down_chunks[d_idx];
            const size_t global_idx = concurrent_drain_op_idx + 1 + d_idx;
            Result<OperatorResult> op_drain = OperatorResult::FINISHED;
            if (track_telemetry && global_idx < op_plan_nodes_.size() &&
                op_plan_nodes_[global_idx] != nullptr) {
              const auto t0 = std::chrono::steady_clock::now();
              op_drain = stg.downstream_ops[d_idx]->Drain(&out_chunk);
              const auto t1 = std::chrono::steady_clock::now();
              local_down_ms[d_idx] +=
                  std::chrono::duration<double, std::milli>(t1 - t0).count();
              if (op_drain.ok()) {
                local_down_rows[d_idx] +=
                    static_cast<uint64_t>(out_chunk.size());
              }
            } else {
              op_drain = stg.downstream_ops[d_idx]->Drain(&out_chunk);
            }

            if (!op_drain.ok()) {
              return op_drain.status();
            }

            const OperatorResult status_tag = op_drain.value();
            size_t sub_cutoff = 0;
            if (out_chunk.size() > 0) {
              if (Status st = push_down(push_down, d_idx + 1, out_chunk,
                                        &sub_cutoff);
                  !st.ok()) {
                return st;
              }
            }

            if (sub_cutoff > 0) {
              down_drain_start = std::max(down_drain_start, sub_cutoff);
              if (down_drain_start > d_idx) {
                break;
              }
            }
            if (status_tag != OperatorResult::HAVE_MORE_OUTPUT) {
              break;
            }
          }

          if (down_drain_start > d_idx + 1) {
            d_idx = down_drain_start - 1;
          }
        }

        return Status::Ok();
      };

      Status drain_par_st = exec_ctx_->parallel_executor->RunParallel(
          drain_workers, exec_ctx_, drain_worker_fn);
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
  // `CombineAndFinalizeParallel` contract first (Phase 5.4b). Sinks that
  // decline (returning `false` for Guardrail G1/G2 small stages or non-radix
  // sinks) fall straight through to standard `CombineWorkerSinks()` +
  // `Finalize()`.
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

std::optional<size_t> Pipeline::FindEmptyBuildShortCircuitDrainStart() noexcept {
  if (empty_build_guards_.empty() ||
      (exec_ctx_ != nullptr && !exec_ctx_->enable_aqe)) {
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
      const size_t drain_start =
          (guard.guarded_op_idx == kGuardWholePipeline)
              ? kGuardWholePipeline
              : (guard.guarded_op_idx + 1);
      if (!max_drain_start.has_value() || drain_start > *max_drain_start) {
        max_drain_start = drain_start;
      }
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

  // Lock-free stage-local telemetry accumulator flushed ONCE via RAII on
  // scope exit (covering normal finish, short-circuit, early `LIMIT`,
  // cancellation, and runtime error without per-chunk mutex contention).
  LocalTelemetry local_tel;
  if (telemetry_ != nullptr) {
    local_tel.op_rows.assign(operators_.size(), 0);
    local_tel.op_ms.assign(operators_.size(), 0.0);
    local_tel.op_touched.assign(operators_.size(), 0);
  }
  struct LocalTelemetryFlushGuard {
    Pipeline* pipe;
    LocalTelemetry* tel;
    ~LocalTelemetryFlushGuard() noexcept { pipe->FlushLocalTelemetry(tel); }
  } local_tel_guard{this, &local_tel};

  // Stage-boundary AQE-1: short-circuit safe probe pipelines whose `INNER` /
  // `SEMI` build stage finalized with 0 valid hash keys.
  //   - If `*short_circuit_drain >= operators_.size()` (whole dependency
  //     pipeline, or no operators downstream of the triggered join), jump
  //     straight to `sink_->Finalize()` so ungrouped aggregates (`COUNT(*)`)
  //     still emit their default row.
  //   - If `*short_circuit_drain < operators_.size()` (e.g., a downstream
  //     `LEFT`/`FULL` `HashJoinProbeOp` sits after the empty `INNER` join),
  //     close `source_` and the skipped prefix immediately (0 RocksDB seeks)
  //     and enter the post-EOF drain loop starting at `*short_circuit_drain`!
  const std::optional<size_t> short_circuit_drain =
      FindEmptyBuildShortCircuitDrainStart();
  if (short_circuit_drain.has_value() &&
      *short_circuit_drain >= operators_.size()) {
    if (telemetry_ != nullptr && sink_plan_node_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      Status fin_st = sink_->Finalize();
      const auto t1 = std::chrono::steady_clock::now();
      local_tel.sink_ms +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      local_tel.sink_touched = true;
      return fin_st;
    }
    return sink_->Finalize();
  }

  // Morsel-driven parallel execution fast path when enabled by session GUC and
  // all stages satisfy the native virtual parallel contracts + expression
  // safety checks (bypassed when AQE-1 already skipped the source with 0 rows).
  if (!short_circuit_drain.has_value() && CanParallelizePipeline()) {
    uint32_t effective_cap = exec_ctx_->max_parallel_workers;
    if (worker_budget_override_ > 0) {
      effective_cap = std::min(effective_cap, worker_budget_override_);
    }
    uint32_t pool_cap = exec_ctx_->parallel_executor->max_concurrency();
    if (exec_ctx_->olap_gate != nullptr) {
      pool_cap = std::min(pool_cap,
                          exec_ctx_->olap_gate->RecommendedWorkerCap(pool_cap));
    }
    uint32_t num_workers = std::min<uint32_t>(effective_cap, pool_cap);

    // Unified Stage-Boundary AQE-4 + OLTP Protection Guardrails (G1 & G2):
    // dynamically size DOP for any materialized source reporting exact
    // finalized row count (`CteScanSource`, in-memory `HashAggSource`,
    // `DistinctSource`, `SortSource`, `UnionSource`) BEFORE creating
    // `GlobalSourceState`, keeping small stages strictly zero-allocation
    // sequential while scaling up large stages.
    if (exec_ctx_->enable_aqe) {
      if (auto actual_rows_opt = source_->ActualMaterializedRows();
          actual_rows_opt.has_value()) {
        const uint64_t threshold = static_cast<uint64_t>(
            std::max(1.0, exec_ctx_->min_parallel_rows));
        uint32_t adaptive_workers = 1;
        if (*actual_rows_opt >= threshold) {
          const uint64_t desired =
              std::max<uint64_t>(2, *actual_rows_opt / threshold);
          adaptive_workers =
              static_cast<uint32_t>(std::min<uint64_t>(num_workers, desired));
        }
        if (adaptive_workers != num_workers && telemetry_ != nullptr &&
            source_plan_node_ != nullptr) {
          telemetry_->RecordAqeAction(
              source_plan_node_,
              static_cast<uint8_t>(AqeActionFlags::DOP_ADJUSTED));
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
      // zero-allocation sequential execution loop below.
    }
  }

  // Allocate one reusable DataChunk for the source and one per streaming
  // operator, matching each stage's exact OutputTypes() schema and adaptive
  // batch capacity (`1..16` for single-row OLTP point lookups / small `VALUES`
  // / small unfiltered `LIMIT`, `1024` for OLAP scans or expanding operators).
  const size_t batch_cap = ComputeSequentialBatchCapacity();
  DataChunk source_chunk;
  source_chunk.Initialize(source_->OutputTypes(), batch_cap);

  std::vector<DataChunk> op_chunks(operators_.size());
  for (size_t i = 0; i < operators_.size(); ++i) {
    if (operators_[i] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Pipeline::Execute encountered null operator");
    }
    op_chunks[i].Initialize(operators_[i]->OutputTypes(), batch_cap);
  }

  size_t drain_start_idx = 0;

  if (short_circuit_drain.has_value()) {
    // Close skipped source and upstream operators `[0 .. *short_circuit_drain)`
    // immediately so zero source rows are read before draining downstream
    // `LEFT`/`FULL` joins.
    for (size_t i = 0; i < *short_circuit_drain; ++i) {
      if (operators_[i] != nullptr) {
        operators_[i]->Close();
      }
    }
    source_->Close();
    drain_start_idx = *short_circuit_drain;
  }

  while (!short_circuit_drain.has_value()) {
    // Check cooperative cancellation / statement deadline once per source batch
    // before resetting buffers and pulling up to 1024 rows from `source_`.
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Drop downstream shared references in reverse order before resetting
    // `source_chunk` to keep `buffer_.use_count() == 1` and avoid CoW clones.
    for (size_t i = op_chunks.size(); i-- > 0;) {
      op_chunks[i].Reset();
    }
    source_chunk.Reset();

    Result<SourceResult> src_res = SourceResult::FINISHED;
    if (telemetry_ != nullptr && source_plan_node_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      src_res = source_->GetData(&source_chunk);
      const auto t1 = std::chrono::steady_clock::now();
      local_tel.src_ms +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      if (src_res.ok()) {
        local_tel.src_rows += static_cast<uint64_t>(source_chunk.size());
      }
      local_tel.src_touched = true;
    } else {
      src_res = source_->GetData(&source_chunk);
    }

    if (!src_res.ok()) {
      return src_res.status();
    }

    const bool source_finished = (src_res.value() == SourceResult::FINISHED);
    if (source_chunk.size() == 0) {
      if (source_finished) {
        break;
      }
      continue;
    }

    size_t finished_cutoff = 0;
    if (Status st = PushThroughOperators(/*op_idx=*/0, source_chunk, &op_chunks,
                                         &finished_cutoff, &local_tel);
        !st.ok()) {
      return st;
    }

    if (finished_cutoff > 0) {
      drain_start_idx = std::max(drain_start_idx, finished_cutoff);
      break;
    }

    if (source_finished) {
      break;
    }
  }

  // Drain any post-EOF buffered operators (e.g., spilled Grace Hash Joins)
  // downstream of the early-termination cutoff `drain_start_idx`. Operators
  // before `drain_start_idx` (e.g., upstream of a satisfied `PhysicalLimit`)
  // are skipped cleanly, while operators downstream of `PhysicalLimit` still
  // emit all rows they buffered from the limited stream.
  for (size_t op_idx = drain_start_idx; op_idx < operators_.size(); ++op_idx) {
    while (true) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      // Reset downstream chunks in reverse order before reusing
      // `op_chunks[op_idx]` so zero-copy `Reference` handles drop refcounts
      // back to 1 (avoiding CoW clones in `Drain`).
      for (size_t j = op_chunks.size(); j-- > op_idx;) {
        op_chunks[j].Reset();
      }

      DataChunk& out_chunk = op_chunks[op_idx];
      const PhysicalPlanNode* op_node =
          (op_idx < op_plan_nodes_.size()) ? op_plan_nodes_[op_idx] : nullptr;

      Result<OperatorResult> drain_res = OperatorResult::FINISHED;
      if (telemetry_ != nullptr && op_node != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        drain_res = operators_[op_idx]->Drain(&out_chunk);
        const auto t1 = std::chrono::steady_clock::now();
        local_tel.op_ms[op_idx] +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (drain_res.ok()) {
          local_tel.op_rows[op_idx] += static_cast<uint64_t>(out_chunk.size());
        }
        local_tel.op_touched[op_idx] = 1u;
      } else {
        drain_res = operators_[op_idx]->Drain(&out_chunk);
      }

      if (!drain_res.ok()) {
        return drain_res.status();
      }

      const OperatorResult status_tag = drain_res.value();
      size_t downstream_cutoff = 0;
      if (out_chunk.size() > 0) {
        if (Status st = PushThroughOperators(op_idx + 1, out_chunk, &op_chunks,
                                             &downstream_cutoff, &local_tel);
            !st.ok()) {
          return st;
        }
      }

      if (downstream_cutoff > 0) {
        drain_start_idx = std::max(drain_start_idx, downstream_cutoff);
        if (drain_start_idx > op_idx) {
          break;
        }
      }

      if (status_tag != OperatorResult::HAVE_MORE_OUTPUT) {
        break;
      }
    }

    if (drain_start_idx > op_idx + 1) {
      op_idx = drain_start_idx - 1;
    }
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
    local_tel.sink_ms +=
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    local_tel.sink_touched = true;
    return fin_st;
  }

  return sink_->Finalize();
}

// =============================================================================
// Yield-on-Full Bounded ParallelGatherState (Streaming PullNextChunk)
// =============================================================================

struct Pipeline::ParallelGatherState {
  static constexpr size_t kGatherBurstChunks = 2;

  struct WorkerSlot {
    std::unique_ptr<PhysicalSource> source;
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    DataChunk source_chunk;
    std::vector<DataChunk> op_chunks;
    std::vector<uint8_t> op_has_more;
    std::vector<uint8_t> op_finished;
    bool source_exhausted = false;
    size_t local_drain_op_idx = 0;

    // Worker-local telemetry accumulated lock-free and flushed ONCE on close.
    uint64_t src_rows = 0;
    double src_ms = 0.0;
    std::vector<uint64_t> op_rows;
    std::vector<double> op_ms;
    bool closed = false;

    // Scheduling flags protected by `ParallelGatherState::mu`.
    bool in_flight = false;
    bool paused_for_backpressure = false;
    bool finished = false;
  };

  std::shared_ptr<GlobalSourceState> global_state;
  std::vector<LogicalType> output_types;
  uint32_t effective_workers = 0;
  uint64_t fair_key = 0;
  size_t capacity = 4;
  size_t high_water = 4;
  size_t low_water = 2;
  bool has_coordinator_drain = false;
  bool workers_telemetry_recorded = false;

  std::vector<WorkerSlot> slots;

  std::mutex mu;
  std::condition_variable not_empty_cv;
  std::condition_variable idle_cv;
  std::deque<DataChunk> ready_queue;
  std::vector<DataChunk> free_chunks;
  DataChunk consumer_chunk;
  bool has_consumer_chunk = false;

  size_t remaining_workers = 0;
  size_t active_in_flight = 0;
  std::atomic<bool> cancelled{false};
  bool has_error = false;
  Status first_error = Status::Ok();

  static void CloseWorkerSlot(
      WorkerSlot* slot, detail::PipelineTelemetryTable* telemetry,
      const PhysicalPlanNode* source_plan_node,
      const std::vector<const PhysicalPlanNode*>& op_plan_nodes) noexcept {
    if (slot == nullptr || slot->closed) {
      return;
    }
    slot->closed = true;

    for (auto& op : slot->ops) {
      if (op != nullptr) {
        op->Close();
      }
    }
    if (slot->source != nullptr) {
      slot->source->Close();
    }

    if (telemetry != nullptr) {
      std::vector<detail::PipelineTelemetryTable::StatDelta> deltas;
      deltas.reserve(1 + slot->ops.size());
      if (source_plan_node != nullptr &&
          (slot->src_rows > 0 || slot->src_ms > 0.0)) {
        deltas.push_back({source_plan_node, slot->src_rows, slot->src_ms});
      }
      for (size_t j = 0; j < slot->ops.size() && j < op_plan_nodes.size(); ++j) {
        if (op_plan_nodes[j] != nullptr &&
            (slot->op_rows[j] > 0 || slot->op_ms[j] > 0.0)) {
          deltas.push_back({op_plan_nodes[j], slot->op_rows[j], slot->op_ms[j]});
        }
      }
      if (!deltas.empty()) {
        telemetry->AddStatsBatch(deltas);
      }
    }

    slot->source_chunk.Clear();
    for (DataChunk& c : slot->op_chunks) {
      c.Clear();
    }
    slot->ops.clear();
    slot->source.reset();
  }

  // Pulls at most one non-empty transformed output chunk from `slot` (handling
  // `HAVE_MORE_OUTPUT` fan-out and `NeedsWorkerLocalDrain()` post-EOF draining).
  // On `HAVE_MORE_OUTPUT`, swaps the produced chunk into `*out_recycled` so the
  // worker immediately takes back the recycled buffer with zero copy.
  static Result<SourceResult> PullOneSlotChunk(
      WorkerSlot* slot, const ExecContext* exec_ctx,
      detail::PipelineTelemetryTable* telemetry,
      const PhysicalPlanNode* source_plan_node,
      const std::vector<const PhysicalPlanNode*>& op_plan_nodes,
      DataChunk* out_recycled) {
    while (true) {
      if (exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      // Resume from the deepest operator holding pending `HAVE_MORE_OUTPUT` rows.
      std::optional<size_t> resume_idx;
      for (size_t i = slot->ops.size(); i-- > 0;) {
        if (slot->op_has_more[i] != 0) {
          resume_idx = i;
          break;
        }
      }

      size_t start_op = 0;
      if (resume_idx.has_value()) {
        start_op = *resume_idx;
      } else {
        bool any_op_finished = false;
        for (uint8_t flag : slot->op_finished) {
          if (flag != 0) {
            any_op_finished = true;
            break;
          }
        }
        if (slot->source_exhausted || any_op_finished) {
          // Advance past operators that do not perform worker-local draining
          // (coordinator-only `NeedsParallelDrain()` operators like
          // `HashJoinProbeOp` drain on the coordinator after all workers finish).
          while (slot->local_drain_op_idx < slot->ops.size() &&
                 !slot->ops[slot->local_drain_op_idx]->NeedsWorkerLocalDrain()) {
            ++slot->local_drain_op_idx;
          }
          if (slot->local_drain_op_idx >= slot->ops.size()) {
            return SourceResult::FINISHED;
          }

          const size_t cur_drain = slot->local_drain_op_idx;
          for (size_t m = slot->op_chunks.size(); m-- > cur_drain;) {
            slot->op_chunks[m].Reset();
          }

          DataChunk& drain_out = slot->op_chunks[cur_drain];
          const PhysicalPlanNode* op_node =
              (cur_drain < op_plan_nodes.size()) ? op_plan_nodes[cur_drain]
                                                 : nullptr;

          Result<OperatorResult> drain_res = OperatorResult::FINISHED;
          if (telemetry != nullptr && op_node != nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            drain_res = slot->ops[cur_drain]->Drain(&drain_out);
            const auto t1 = std::chrono::steady_clock::now();
            slot->op_ms[cur_drain] +=
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (drain_res.ok()) {
              slot->op_rows[cur_drain] +=
                  static_cast<uint64_t>(drain_out.size());
            }
          } else {
            drain_res = slot->ops[cur_drain]->Drain(&drain_out);
          }

          if (!drain_res.ok()) {
            return drain_res.status();
          }
          if (drain_res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
            ++slot->local_drain_op_idx;
          }
          if (drain_out.size() == 0) {
            continue;
          }
          if (cur_drain + 1 == slot->ops.size()) {
            std::swap(*out_recycled, drain_out);
            return SourceResult::HAVE_MORE_OUTPUT;
          }
          start_op = cur_drain + 1;
        } else {
          for (size_t i = slot->op_chunks.size(); i-- > 0;) {
            slot->op_chunks[i].Reset();
          }
          slot->source_chunk.Reset();

          Result<SourceResult> src_res = SourceResult::FINISHED;
          if (telemetry != nullptr && source_plan_node != nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            src_res = slot->source->GetData(&slot->source_chunk);
            const auto t1 = std::chrono::steady_clock::now();
            slot->src_ms +=
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (src_res.ok()) {
              slot->src_rows +=
                  static_cast<uint64_t>(slot->source_chunk.size());
            }
          } else {
            src_res = slot->source->GetData(&slot->source_chunk);
          }

          if (!src_res.ok()) {
            return src_res.status();
          }
          if (src_res.value() == SourceResult::FINISHED) {
            slot->source_exhausted = true;
          }
          if (slot->source_chunk.size() == 0) {
            continue;
          }
          if (slot->ops.empty()) {
            std::swap(*out_recycled, slot->source_chunk);
            return SourceResult::HAVE_MORE_OUTPUT;
          }
          start_op = 0;
        }
      }

      for (size_t j = start_op; j < slot->ops.size(); ++j) {
        if (exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        for (size_t m = slot->op_chunks.size(); m-- > j;) {
          slot->op_chunks[m].Reset();
        }

        const DataChunk& input =
            (j == 0) ? slot->source_chunk : slot->op_chunks[j - 1];
        DataChunk& stage_out = slot->op_chunks[j];
        const PhysicalPlanNode* op_node =
            (j < op_plan_nodes.size()) ? op_plan_nodes[j] : nullptr;

        Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
        if (telemetry != nullptr && op_node != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          op_res = slot->ops[j]->Execute(input, &stage_out);
          const auto t1 = std::chrono::steady_clock::now();
          slot->op_ms[j] +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (op_res.ok()) {
            slot->op_rows[j] += static_cast<uint64_t>(stage_out.size());
          }
        } else {
          op_res = slot->ops[j]->Execute(input, &stage_out);
        }

        if (!op_res.ok()) {
          return op_res.status();
        }

        const OperatorResult tag = op_res.value();
        slot->op_has_more[j] =
            (tag == OperatorResult::HAVE_MORE_OUTPUT) ? 1u : 0u;
        if (tag == OperatorResult::FINISHED) {
          slot->op_finished[j] = 1u;
          for (size_t m = 0; m < j; ++m) {
            slot->op_has_more[m] = 0u;
          }
          slot->local_drain_op_idx =
              std::max(slot->local_drain_op_idx, j + 1);
        }

        if (stage_out.size() == 0) {
          break;
        }

        if (j + 1 == slot->ops.size()) {
          std::swap(*out_recycled, stage_out);
          return SourceResult::HAVE_MORE_OUTPUT;
        }
      }
    }
  }

  static void RunWorkerBurst(
      ParallelGatherState* g, size_t wid, bool on_pool_thread,
      const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
      const PhysicalPlanNode* source_plan_node,
      const std::vector<const PhysicalPlanNode*>& op_plan_nodes) {
    auto& slot = g->slots[wid];
    bool worker_eof = false;
    size_t produced = 0;

    while (produced < kGatherBurstChunks) {
      if (g->cancelled.load(std::memory_order_acquire)) {
        break;
      }
      if (exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          std::lock_guard<std::mutex> lk(g->mu);
          if (!g->has_error) {
            g->has_error = true;
            g->first_error = std::move(st);
            g->cancelled.store(true, std::memory_order_release);
          }
          break;
        }
      }

      DataChunk recycled;
      {
        std::lock_guard<std::mutex> lk(g->mu);
        if (g->cancelled.load(std::memory_order_acquire)) {
          break;
        }
        if (g->ready_queue.size() >= g->high_water) {
          break;
        }
        if (!g->free_chunks.empty()) {
          recycled = std::move(g->free_chunks.back());
          g->free_chunks.pop_back();
        } else {
          recycled.Initialize(g->output_types, kStandardVectorSize);
        }
      }

      auto res = PullOneSlotChunk(&slot, exec_ctx, telemetry, source_plan_node,
                                  op_plan_nodes, &recycled);
      if (!res.ok()) {
        std::lock_guard<std::mutex> lk(g->mu);
        recycled.Reset();
        g->free_chunks.push_back(std::move(recycled));
        if (!g->has_error) {
          g->has_error = true;
          g->first_error = res.status();
          g->cancelled.store(true, std::memory_order_release);
        }
        break;
      }

      if (res.value() == SourceResult::FINISHED) {
        std::lock_guard<std::mutex> lk(g->mu);
        recycled.Reset();
        g->free_chunks.push_back(std::move(recycled));
        worker_eof = true;
        break;
      }

      // Detach any column sharing a `VectorBuffer` with worker scratch chunks
      // (e.g. `PhysicalFilter` `DICTIONARY` slices or pass-through
      // `PhysicalProjection` refs) BEFORE crossing the queue boundary so worker
      // and consumer threads never race on `std::shared_ptr::use_count()`.
      if (!slot.ops.empty()) {
        const size_t nrows = recycled.size();
        for (size_t c = 0; c < recycled.column_count(); ++c) {
          Vector& col = recycled.data(c);
          if (col.HasSharedBuffer()) {
            if (col.vector_type() != VectorType::FLAT) {
              col.Flatten(nrows);
            } else {
              Vector detached(col.type(), std::max<size_t>(nrows, 1));
              for (size_t r = 0; r < nrows; ++r) {
                detached.CopySlotFrom(r, col, r);
              }
              col = std::move(detached);
            }
          }
        }
      }

      bool hit_high_water = false;
      {
        std::lock_guard<std::mutex> lk(g->mu);
        if (g->cancelled.load(std::memory_order_acquire)) {
          recycled.Reset();
          g->free_chunks.push_back(std::move(recycled));
          break;
        }
        g->ready_queue.push_back(std::move(recycled));
        g->not_empty_cv.notify_one();
        hit_high_water = (g->ready_queue.size() >= g->high_water);
      }
      ++produced;
      if (hit_high_water) {
        break;
      }
    }

    // Decide post-burst transition: finish/close, yield-on-full (ZERO pool
    // thread blocking!), or re-enqueue onto `ParallelExecutor` for DRR rotation.
    if (worker_eof || g->cancelled.load(std::memory_order_acquire)) {
      CloseWorkerSlot(&slot, telemetry, source_plan_node, op_plan_nodes);
      std::lock_guard<std::mutex> lk(g->mu);
      if (!slot.finished) {
        slot.finished = true;
        --g->remaining_workers;
      }
      slot.in_flight = false;
      slot.paused_for_backpressure = false;
      --g->active_in_flight;
      g->not_empty_cv.notify_all();
      g->idle_cv.notify_all();
      return;
    }

    bool re_enqueue = false;
    {
      std::lock_guard<std::mutex> lk(g->mu);
      if (g->cancelled.load(std::memory_order_acquire)) {
        // Fall through below to close slot cleanly outside `g->mu`.
      } else if (g->ready_queue.size() >= g->high_water || !on_pool_thread) {
        // Yield-on-Full: release the pool thread immediately without blocking
        // on any CV. Consumer resumes us once `ready_queue <= low_water`.
        slot.paused_for_backpressure = true;
        slot.in_flight = false;
        --g->active_in_flight;
        g->not_empty_cv.notify_all();
        g->idle_cv.notify_all();
        return;
      } else {
        // Keep `slot.in_flight == true` and `active_in_flight` held across
        // `SubmitAsync` so `CloseParallelGather` always waits for this burst.
        re_enqueue = true;
      }
    }

    if (!re_enqueue) {
      CloseWorkerSlot(&slot, telemetry, source_plan_node, op_plan_nodes);
      std::lock_guard<std::mutex> lk(g->mu);
      if (!slot.finished) {
        slot.finished = true;
        --g->remaining_workers;
      }
      slot.in_flight = false;
      slot.paused_for_backpressure = false;
      --g->active_in_flight;
      g->not_empty_cv.notify_all();
      g->idle_cv.notify_all();
      return;
    }

    const bool submitted = exec_ctx->parallel_executor->SubmitAsync(
        g->fair_key,
        [g, wid, exec_ctx, telemetry, source_plan_node, &op_plan_nodes]() {
          RunWorkerBurst(g, wid, /*on_pool_thread=*/true, exec_ctx, telemetry,
                         source_plan_node, op_plan_nodes);
        });
    if (!submitted) {
      std::lock_guard<std::mutex> lk(g->mu);
      slot.paused_for_backpressure = true;
      slot.in_flight = false;
      --g->active_in_flight;
      g->not_empty_cv.notify_all();
      g->idle_cv.notify_all();
    }
  }

  static void DispatchPausedWorkers(
      ParallelGatherState* g, std::unique_lock<std::mutex>* lk,
      const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
      const PhysicalPlanNode* source_plan_node,
      const std::vector<const PhysicalPlanNode*>& op_plan_nodes) {
    if (g->cancelled.load(std::memory_order_acquire) ||
        g->ready_queue.size() >= g->high_water) {
      return;
    }

    std::vector<size_t> to_launch;
    to_launch.reserve(g->slots.size());
    for (size_t wid = 0; wid < g->slots.size(); ++wid) {
      auto& slot = g->slots[wid];
      if (!slot.finished && !slot.in_flight && slot.paused_for_backpressure) {
        slot.in_flight = true;
        slot.paused_for_backpressure = false;
        ++g->active_in_flight;
        to_launch.push_back(wid);
      }
    }
    if (to_launch.empty()) {
      return;
    }

    lk->unlock();
    std::vector<size_t> failed;
    for (size_t wid : to_launch) {
      const bool submitted = exec_ctx->parallel_executor->SubmitAsync(
          g->fair_key,
          [g, wid, exec_ctx, telemetry, source_plan_node, &op_plan_nodes]() {
            RunWorkerBurst(g, wid, /*on_pool_thread=*/true, exec_ctx, telemetry,
                           source_plan_node, op_plan_nodes);
          });
      if (!submitted) {
        failed.push_back(wid);
      }
    }
    lk->lock();

    if (!failed.empty()) {
      for (size_t wid : failed) {
        auto& slot = g->slots[wid];
        slot.in_flight = false;
        slot.paused_for_backpressure = true;
        --g->active_in_flight;
      }
      g->not_empty_cv.notify_all();
      g->idle_cv.notify_all();
    }
  }
};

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

bool Pipeline::CanParallelizeStreamingGather() const noexcept {
  if (exec_ctx_ == nullptr || exec_ctx_->parallel_executor == nullptr ||
      exec_ctx_->max_parallel_workers <= 1) {
    return false;
  }
  if (worker_budget_override_ == 1) {
    return false;
  }
  if (ParallelExecutor::InParallelWorker()) {
    return false;
  }
  if (exec_ctx_->parallel_executor->max_concurrency() <= 1) {
    return false;
  }
  if (source_ == nullptr || !source_->SupportsParallel()) {
    return false;
  }
  // Order-preserving sources (e.g. `SortSource` without unordered work) stay
  // on sequential O(1) exact-order streaming.
  if (source_->RequiresParallelOrderPreservation()) {
    return false;
  }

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
  }

  if (PlanNodeHasUnsafeParallelExpr(source_plan_node_) ||
      PlanNodeHasUnsafeParallelExpr(source_->ParallelPrimaryPlanNode()) ||
      PlanNodeHasUnsafeParallelExpr(source_->ParallelExtraExprPlanNode())) {
    return false;
  }
  for (const PhysicalPlanNode* op_node : op_plan_nodes_) {
    if (PlanNodeHasUnsafeParallelExpr(op_node)) {
      return false;
    }
  }
  return true;
}

Result<bool> Pipeline::TryInitParallelGather() {
  if (!CanParallelizeStreamingGather()) {
    return false;
  }

  uint32_t effective_cap = exec_ctx_->max_parallel_workers;
  if (worker_budget_override_ > 0) {
    effective_cap = std::min(effective_cap, worker_budget_override_);
  }
  uint32_t pool_cap = exec_ctx_->parallel_executor->max_concurrency();
  if (exec_ctx_->olap_gate != nullptr) {
    pool_cap = std::min(pool_cap,
                        exec_ctx_->olap_gate->RecommendedWorkerCap(pool_cap));
  }
  uint32_t num_workers = std::min<uint32_t>(effective_cap, pool_cap);

  // Unified Stage-Boundary AQE-4 + G1 materialized-row threshold check.
  if (exec_ctx_->enable_aqe) {
    if (auto actual_rows_opt = source_->ActualMaterializedRows();
        actual_rows_opt.has_value()) {
      const uint64_t threshold =
          static_cast<uint64_t>(std::max(1.0, exec_ctx_->min_parallel_rows));
      if (*actual_rows_opt < threshold) {
        if (telemetry_ != nullptr) {
          const PhysicalPlanNode* primary =
              (source_->ParallelPrimaryPlanNode() != nullptr)
                  ? source_->ParallelPrimaryPlanNode()
                  : source_plan_node_;
          if (primary != nullptr) {
            telemetry_->RecordAqeAction(
                primary, static_cast<uint8_t>(AqeActionFlags::DOP_ADJUSTED));
          }
        }
        return false;
      }
      const uint64_t scaled =
          std::max<uint64_t>(1, *actual_rows_opt / threshold);
      if (scaled < static_cast<uint64_t>(num_workers)) {
        num_workers = static_cast<uint32_t>(scaled);
      }
    }
  }
  if (num_workers <= 1) {
    return false;
  }

  const size_t required_partition_keys =
      (!operators_.empty() && operators_[0] != nullptr)
          ? operators_[0]->RequiredSourcePartitionKeyCount()
          : 0;
  const ParallelSourceRequest source_req{
      num_workers, required_partition_keys, /*for_streaming_gather=*/true};

  auto gs_res = source_->CreateGlobalSourceState(source_req);
  if (!gs_res.ok()) {
    return gs_res.status();
  }
  std::shared_ptr<GlobalSourceState> global_state = std::move(gs_res.value());
  if (global_state == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Pipeline::TryInitParallelGather: null GlobalSourceState");
  }

  if (global_state->IsShortCircuited()) {
    global_state->Close();
    source_->Close();
    stream_.source_exhausted = true;
    stream_.drain_op_idx = 0;
    return false;
  }

  const uint32_t effective_workers =
      std::min(num_workers, global_state->EffectiveWorkers(num_workers));
  if (effective_workers <= 1) {
    global_state->Close();
    return false;
  }

  auto g = std::make_unique<ParallelGatherState>();
  g->global_state = std::move(global_state);
  g->output_types = operators_.empty() ? source_->OutputTypes()
                                       : operators_.back()->OutputTypes();
  g->effective_workers = effective_workers;
  g->fair_key = exec_ctx_->parallel_executor->NextFairKey();
  g->capacity = std::clamp<size_t>(static_cast<size_t>(effective_workers) * 2u,
                                   4u, 16u);
  g->high_water = g->capacity;
  g->low_water = g->capacity / 2u;
  g->remaining_workers = effective_workers;

  for (const auto& op : operators_) {
    if (op != nullptr && op->NeedsParallelDrain()) {
      g->has_coordinator_drain = true;
      break;
    }
  }

  // Pre-allocate bounded chunk free-list (`capacity + effective_workers + 1`)
  // so steady-state streaming Gather performs zero per-chunk heap allocations.
  const size_t pool_chunks = g->capacity + effective_workers + 1u;
  g->free_chunks.resize(pool_chunks);
  for (DataChunk& c : g->free_chunks) {
    c.Initialize(g->output_types, kStandardVectorSize);
  }

  g->slots.resize(effective_workers);
  for (uint32_t wid = 0; wid < effective_workers; ++wid) {
    auto& slot = g->slots[wid];
    slot.source = source_->CreateWorkerSource(g->global_state, wid);
    if (slot.source == nullptr) {
      for (uint32_t prev = 0; prev < wid; ++prev) {
        ParallelGatherState::CloseWorkerSlot(&g->slots[prev], nullptr, nullptr,
                                             {});
      }
      g->global_state->Close();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Pipeline::TryInitParallelGather: CreateWorkerSource returned null");
    }
    slot.source_chunk.Initialize(slot.source->OutputTypes(),
                                 kStandardVectorSize);
    slot.ops.reserve(operators_.size());
    slot.op_chunks.resize(operators_.size());
    slot.op_has_more.assign(operators_.size(), 0);
    slot.op_finished.assign(operators_.size(), 0);
    if (telemetry_ != nullptr) {
      slot.op_rows.assign(operators_.size(), 0);
      slot.op_ms.assign(operators_.size(), 0.0);
    }
    for (size_t j = 0; j < operators_.size(); ++j) {
      auto cloned = operators_[j]->CloneForWorker();
      if (cloned == nullptr) {
        for (uint32_t prev = 0; prev <= wid; ++prev) {
          ParallelGatherState::CloseWorkerSlot(&g->slots[prev], nullptr,
                                               nullptr, {});
        }
        g->global_state->Close();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Pipeline::TryInitParallelGather: CloneForWorker returned null");
      }
      slot.op_chunks[j].Initialize(cloned->OutputTypes(), kStandardVectorSize);
      slot.ops.push_back(std::move(cloned));
    }
    slot.paused_for_backpressure = true;
  }

  gather_ = std::move(g);
  stream_.initialized = true;

  // Launch the initial bounded bursts across all workers (`<= 2` chunks per
  // turn, yielding immediately when `ready_queue.size() >= high_water`).
  std::unique_lock<std::mutex> lk(gather_->mu);
  ParallelGatherState::DispatchPausedWorkers(gather_.get(), &lk, exec_ctx_,
                                             telemetry_, source_plan_node_,
                                             op_plan_nodes_);
  return true;
}

void Pipeline::CloseParallelGather() noexcept {
  if (gather_ == nullptr) {
    return;
  }

  ParallelGatherState* g = gather_.get();
  g->cancelled.store(true, std::memory_order_release);

  {
    std::unique_lock<std::mutex> lk(g->mu);
    g->not_empty_cv.notify_all();
    if (g->active_in_flight > 0) {
      lk.unlock();
      {
        ScopedBlockingWait blocking_wait;
        lk.lock();
        g->idle_cv.wait(lk, [&]() { return g->active_in_flight == 0; });
        lk.unlock();
      }
    }
  }

  for (auto& slot : g->slots) {
    ParallelGatherState::CloseWorkerSlot(&slot, telemetry_, source_plan_node_,
                                         op_plan_nodes_);
  }

  if (telemetry_ != nullptr && !g->workers_telemetry_recorded) {
    g->workers_telemetry_recorded = true;
    const PhysicalPlanNode* primary =
        (source_ != nullptr && source_->ParallelPrimaryPlanNode() != nullptr)
            ? source_->ParallelPrimaryPlanNode()
            : source_plan_node_;
    if (primary != nullptr) {
      telemetry_->RecordWorkersUsed(primary, g->effective_workers);
    }
    if (source_ != nullptr && source_->ParallelExtraExprPlanNode() != nullptr) {
      telemetry_->RecordWorkersUsed(source_->ParallelExtraExprPlanNode(),
                                    g->effective_workers);
    }
    for (const PhysicalPlanNode* op_node : op_plan_nodes_) {
      if (op_node != nullptr) {
        telemetry_->RecordWorkersUsed(op_node, g->effective_workers);
      }
    }
  }

  if (g->global_state != nullptr) {
    g->global_state->Close();
  }
  if (source_ != nullptr) {
    source_->Close();
  }

  g->consumer_chunk.Clear();
  g->ready_queue.clear();
  g->free_chunks.clear();
  g->slots.clear();
  gather_.reset();
}

Result<std::optional<SourceResult>> Pipeline::PullNextChunkParallelGather(
    DataChunk* out_chunk) {
  ParallelGatherState* g = gather_.get();

  // Recycle the previous consumer-owned chunk back to `free_chunks` once the
  // caller has dropped its `out_chunk` reference (`out_chunk->Clear()` ran at
  // the top of `PullNextChunk`).
  if (g->has_consumer_chunk) {
    g->consumer_chunk.Reset();
    std::lock_guard<std::mutex> lk(g->mu);
    g->free_chunks.push_back(std::move(g->consumer_chunk));
    g->has_consumer_chunk = false;
  }

  while (true) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        CloseStream();
        return st;
      }
    }

    size_t help_wid = g->slots.size();
    {
      std::unique_lock<std::mutex> lk(g->mu);

      if (g->has_error) {
        Status err = g->first_error;
        lk.unlock();
        CloseStream();
        return err;
      }

      if (!g->ready_queue.empty()) {
        g->consumer_chunk = std::move(g->ready_queue.front());
        g->ready_queue.pop_front();
        g->has_consumer_chunk = true;

        if (g->ready_queue.size() <= g->low_water &&
            !g->cancelled.load(std::memory_order_acquire)) {
          ParallelGatherState::DispatchPausedWorkers(
              g, &lk, exec_ctx_, telemetry_, source_plan_node_, op_plan_nodes_);
        }
        lk.unlock();
        out_chunk->Reference(g->consumer_chunk);
        return std::optional<SourceResult>{SourceResult::HAVE_MORE_OUTPUT};
      }

      if (g->remaining_workers == 0) {
        const bool need_drain = g->has_coordinator_drain;
        lk.unlock();

        // Tear down Gather workers and `global_state`, keeping coordinator
        // `operators_` open if a post-gather `Drain()` pass is required (e.g.,
        // `LEFT`/`FULL` unmatched build rows or spilled Grace-Hash partitions).
        CloseParallelGather();

        if (!need_drain) {
          CloseStream();
          return std::optional<SourceResult>{SourceResult::FINISHED};
        }

        // Prepare sequential drain buffers and return `std::nullopt` so
        // `PullNextChunk()` seamlessly enters its existing coordinator drain
        // state machine!
        stream_.op_chunks.resize(operators_.size());
        for (size_t i = 0; i < operators_.size(); ++i) {
          stream_.op_chunks[i].Initialize(operators_[i]->OutputTypes(),
                                          kStandardVectorSize);
        }
        stream_.op_has_more.assign(operators_.size(), 0);
        stream_.op_finished.assign(operators_.size(), 0);
        if (telemetry_ != nullptr) {
          stream_.local_tel.op_rows.assign(operators_.size(), 0);
          stream_.local_tel.op_ms.assign(operators_.size(), 0.0);
          stream_.local_tel.op_touched.assign(operators_.size(), 0);
        }
        stream_.source_exhausted = true;
        stream_.drain_op_idx = 0;
        return std::optional<SourceResult>{std::nullopt};
      }

      // Queue is empty and workers remain: wake any backpressure-paused workers.
      ParallelGatherState::DispatchPausedWorkers(
          g, &lk, exec_ctx_, telemetry_, source_plan_node_, op_plan_nodes_);

      if (!g->ready_queue.empty() || g->remaining_workers == 0 || g->has_error) {
        continue;
      }

      if (g->active_in_flight == 0) {
        // Pool is shutting down or refused submission: coordinator executes 1
        // burst inline to guarantee deadlock-free forward progress.
        for (size_t wid = 0; wid < g->slots.size(); ++wid) {
          if (!g->slots[wid].finished && !g->slots[wid].in_flight) {
            g->slots[wid].in_flight = true;
            g->slots[wid].paused_for_backpressure = false;
            ++g->active_in_flight;
            help_wid = wid;
            break;
          }
        }
      } else {
        // Release `g->mu` strictly before entering `ScopedBlockingWait` so
        // `WorkerPool::mu_` never nests inside `g->mu`.
        lk.unlock();
        {
          ScopedBlockingWait blocking_wait;
          lk.lock();
          g->not_empty_cv.wait(lk, [&]() {
            return !g->ready_queue.empty() || g->remaining_workers == 0 ||
                   g->has_error || g->active_in_flight == 0 ||
                   g->cancelled.load(std::memory_order_acquire);
          });
          lk.unlock();
        }
        continue;
      }
    }

    if (help_wid < g->slots.size()) {
      ParallelGatherState::RunWorkerBurst(
          g, help_wid, /*on_pool_thread=*/false, exec_ctx_, telemetry_,
          source_plan_node_, op_plan_nodes_);
    }
  }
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
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Pipeline::PullNextChunk called with null source");
    }

    // Stage-boundary AQE-1 short-circuit for streaming portals (checked once
    // on first pull so telemetry is never double-recorded). When operators
    // exist downstream of the triggered `INNER`/`SEMI` join (e.g., a
    // downstream `LEFT`/`FULL` join), skip the source and jump straight into
    // streaming drain starting at `*short_circuit_drain`.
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
    // zero-allocation sequential path).
    if (!short_circuit_drain.has_value()) {
      auto gather_init = TryInitParallelGather();
      if (!gather_init.ok()) {
        CloseStream();
        return gather_init.status();
      }
    }

    if (gather_ == nullptr) {
      const size_t batch_cap = ComputeSequentialBatchCapacity();
      stream_.source_chunk.Initialize(source_->OutputTypes(), batch_cap);
      stream_.op_chunks.resize(operators_.size());
      for (size_t i = 0; i < operators_.size(); ++i) {
        if (operators_[i] == nullptr) {
          CloseStream();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Pipeline::PullNextChunk encountered null operator");
        }
        stream_.op_chunks[i].Initialize(operators_[i]->OutputTypes(),
                                        batch_cap);
      }

      stream_.op_has_more.assign(operators_.size(), 0);
      stream_.op_finished.assign(operators_.size(), 0);
      if (telemetry_ != nullptr) {
        stream_.local_tel.op_rows.assign(operators_.size(), 0);
        stream_.local_tel.op_ms.assign(operators_.size(), 0.0);
        stream_.local_tel.op_touched.assign(operators_.size(), 0);
      }
      stream_.initialized = true;

      if (short_circuit_drain.has_value()) {
        for (size_t i = 0; i < *short_circuit_drain; ++i) {
          if (operators_[i] != nullptr) {
            operators_[i]->Close();
          }
        }
        source_->Close();
        stream_.source_exhausted = true;
        stream_.drain_op_idx = *short_circuit_drain;
      }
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
    // post-gather coordinator `Drain()` (`stream_.source_exhausted == true`).
  }

  while (true) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        CloseStream();
        return st;
      }
    }

    // Resume from the deepest operator that still holds pending
    // `HAVE_MORE_OUTPUT` fan-out rows for its current input chunk.
    std::optional<size_t> resume_idx;
    for (size_t i = operators_.size(); i-- > 0;) {
      if (stream_.op_has_more[i] != 0) {
        resume_idx = i;
        break;
      }
    }

    size_t start_op = 0;
    if (resume_idx.has_value()) {
      start_op = *resume_idx;
    } else {
      bool any_op_finished = false;
      for (uint8_t flag : stream_.op_finished) {
        if (flag != 0) {
          any_op_finished = true;
          break;
        }
      }
      if (stream_.source_exhausted || any_op_finished) {
        // Upstream source exhausted or an upstream operator finished early
        // (e.g., `PhysicalLimit`): drain any post-EOF operators strictly at or
        // after `stream_.drain_op_idx`.
        if (stream_.drain_op_idx >= operators_.size()) {
          CloseStream();
          return SourceResult::FINISHED;
        }

        const size_t cur_drain = stream_.drain_op_idx;
        for (size_t m = stream_.op_chunks.size(); m-- > cur_drain;) {
          stream_.op_chunks[m].Reset();
        }

        DataChunk& drain_out = stream_.op_chunks[cur_drain];
        const PhysicalPlanNode* op_node =
            (cur_drain < op_plan_nodes_.size()) ? op_plan_nodes_[cur_drain]
                                                : nullptr;

        Result<OperatorResult> drain_res = OperatorResult::FINISHED;
        if (telemetry_ != nullptr && op_node != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          drain_res = operators_[cur_drain]->Drain(&drain_out);
          const auto t1 = std::chrono::steady_clock::now();
          stream_.local_tel.op_ms[cur_drain] +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (drain_res.ok()) {
            stream_.local_tel.op_rows[cur_drain] +=
                static_cast<uint64_t>(drain_out.size());
          }
          stream_.local_tel.op_touched[cur_drain] = 1u;
        } else {
          drain_res = operators_[cur_drain]->Drain(&drain_out);
        }

        if (!drain_res.ok()) {
          CloseStream();
          return drain_res.status();
        }

        if (drain_res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
          ++stream_.drain_op_idx;
        }

        if (drain_out.size() == 0) {
          continue;
        }

        // If the draining operator is itself the terminal operator in this
        // pipeline, emit its chunk directly without entering the forwarding loop.
        if (cur_drain + 1 == operators_.size()) {
          out_chunk->Reference(drain_out);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        start_op = cur_drain + 1;
      } else {
        // Drop downstream shared references in reverse order before resetting
        // `source_chunk` to keep `buffer_.use_count() == 1` and avoid CoW clones.
        for (size_t i = stream_.op_chunks.size(); i-- > 0;) {
          stream_.op_chunks[i].Reset();
        }
        stream_.source_chunk.Reset();

        Result<SourceResult> src_res = SourceResult::FINISHED;
        if (telemetry_ != nullptr && source_plan_node_ != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          src_res = source_->GetData(&stream_.source_chunk);
          const auto t1 = std::chrono::steady_clock::now();
          stream_.local_tel.src_ms +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (src_res.ok()) {
            stream_.local_tel.src_rows +=
                static_cast<uint64_t>(stream_.source_chunk.size());
          }
          stream_.local_tel.src_touched = true;
        } else {
          src_res = source_->GetData(&stream_.source_chunk);
        }

        if (!src_res.ok()) {
          CloseStream();
          return src_res.status();
        }

        if (src_res.value() == SourceResult::FINISHED) {
          stream_.source_exhausted = true;
        }

        if (stream_.source_chunk.size() == 0) {
          // On `source_exhausted` with 0 rows, loop around into the drain phase
          // so post-EOF operators (e.g., spilled Grace Hash Join) emit cleanly.
          continue;
        }

        if (operators_.empty()) {
          out_chunk->Reference(stream_.source_chunk);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        start_op = 0;
      }
    }

    // Push the active batch forward through `operators_[start_op .. k - 1]`.
    for (size_t j = start_op; j < operators_.size(); ++j) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          CloseStream();
          return st;
        }
      }

      for (size_t m = stream_.op_chunks.size(); m-- > j;) {
        stream_.op_chunks[m].Reset();
      }

      const DataChunk& input =
          (j == 0) ? stream_.source_chunk : stream_.op_chunks[j - 1];
      DataChunk& stage_out = stream_.op_chunks[j];
      const PhysicalPlanNode* op_node =
          (j < op_plan_nodes_.size()) ? op_plan_nodes_[j] : nullptr;

      Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
      if (telemetry_ != nullptr && op_node != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        op_res = operators_[j]->Execute(input, &stage_out);
        const auto t1 = std::chrono::steady_clock::now();
        stream_.local_tel.op_ms[j] +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (op_res.ok()) {
          stream_.local_tel.op_rows[j] +=
              static_cast<uint64_t>(stage_out.size());
        }
        stream_.local_tel.op_touched[j] = 1u;
      } else {
        op_res = operators_[j]->Execute(input, &stage_out);
      }

      if (!op_res.ok()) {
        CloseStream();
        return op_res.status();
      }

      const OperatorResult tag = op_res.value();
      stream_.op_has_more[j] =
          (tag == OperatorResult::HAVE_MORE_OUTPUT) ? 1u : 0u;

      if (tag == OperatorResult::FINISHED) {
        stream_.op_finished[j] = 1u;
        // Stop pulling or draining upstream stages once a downstream operator
        // (e.g., `PhysicalLimit`) signals completion, while still allowing
        // downstream stages `m > j` to process emitted rows and drain.
        for (size_t m = 0; m < j; ++m) {
          stream_.op_has_more[m] = 0u;
        }
        stream_.drain_op_idx = std::max(stream_.drain_op_idx, j + 1);
      }

      // Skip downstream stages when an operator filters out 100% of a batch.
      if (stage_out.size() == 0) {
        break;
      }

      if (j + 1 == operators_.size()) {
        out_chunk->Reference(stage_out);
        return SourceResult::HAVE_MORE_OUTPUT;
      }
    }
  }
}

// =============================================================================
// PipelineExecutor
// =============================================================================

PipelineExecutor::PipelineExecutor(
    std::vector<std::unique_ptr<Pipeline>> pipelines,
    std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry,
    detail::PipelineTelemetryTable* active_telemetry,
    std::shared_ptr<ExecContext> exec_ctx, PhysicalPlanKind root_kind,
    const PhysicalPlanNode* root_plan_node, QueryResultSink* result_sink,
    PhysicalInsert* insert_sink, PhysicalUpdate* update_sink,
    PhysicalDelete* delete_sink,
    std::shared_ptr<DmlReturningState> dml_returning_state)
    : telemetry_(std::move(owned_telemetry)),
      active_telemetry_(active_telemetry),
      exec_ctx_(std::move(exec_ctx)),
      pipelines_(std::move(pipelines)),
      root_kind_(root_kind),
      root_plan_node_(root_plan_node),
      result_sink_(result_sink),
      insert_sink_(insert_sink),
      update_sink_(update_sink),
      delete_sink_(delete_sink),
      dml_returning_state_(std::move(dml_returning_state)) {
  // Default linear dependency metadata when constructed without explicit DAG
  // edges (`stage i` depends on `stage i - 1`).
  stage_meta_.resize(pipelines_.size());
  for (size_t i = 1; i < stage_meta_.size(); ++i) {
    stage_meta_[i].deps.push_back(i - 1);
  }
}

PipelineExecutor::PipelineExecutor(
    std::vector<PipelineStage> stages,
    std::unique_ptr<detail::PipelineTelemetryTable> owned_telemetry,
    detail::PipelineTelemetryTable* active_telemetry,
    std::shared_ptr<ExecContext> exec_ctx, PhysicalPlanKind root_kind,
    const PhysicalPlanNode* root_plan_node, QueryResultSink* result_sink,
    PhysicalInsert* insert_sink, PhysicalUpdate* update_sink,
    PhysicalDelete* delete_sink,
    std::shared_ptr<DmlReturningState> dml_returning_state,
    bool is_heavy_olap)
    : telemetry_(std::move(owned_telemetry)),
      active_telemetry_(active_telemetry),
      exec_ctx_(std::move(exec_ctx)),
      root_kind_(root_kind),
      root_plan_node_(root_plan_node),
      result_sink_(result_sink),
      insert_sink_(insert_sink),
      update_sink_(update_sink),
      delete_sink_(delete_sink),
      dml_returning_state_(std::move(dml_returning_state)),
      is_heavy_olap_(is_heavy_olap) {
  pipelines_.reserve(stages.size());
  stage_meta_.reserve(stages.size());
  for (PipelineStage& st : stages) {
    pipelines_.push_back(std::move(st.pipeline));
    stage_meta_.push_back(StageMeta{
        std::move(st.deps), st.must_run_serial, st.is_hash_join_build});
  }
}

bool PipelineExecutor::HasPotentialDagParallelism(
    size_t count) const noexcept {
  if (count <= 1 || stage_meta_.size() < count) {
    return false;
  }

  // O(N), zero-allocation G1 check: a DAG can overlap at least two stages iff
  // at least two non-serial stages exist AND the stages do not form a strict
  // sequential chain (`i - 1 ∈ deps[i]` for every `i > 0`).
  size_t non_serial_count = 0;
  bool strict_chain = true;
  for (size_t i = 0; i < count; ++i) {
    if (!stage_meta_[i].must_run_serial) {
      ++non_serial_count;
    }
    if (i > 0 && strict_chain) {
      const auto& d = stage_meta_[i].deps;
      if (std::find(d.begin(), d.end(), i - 1) == d.end()) {
        strict_chain = false;
      }
    }
  }
  return non_serial_count >= 2 && !strict_chain;
}

Status PipelineExecutor::RunStages(size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (pipelines_[i] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PipelineExecutor encountered null pipeline");
    }
  }

  // Guardrail G1 fast path: linear chains, single-stage plans, single-worker
  // sessions, or nested pool workers execute the direct sequential loop with
  // zero DAG mutex/CV/queue allocation.
  const bool can_run_dag =
      exec_ctx_ != nullptr && exec_ctx_->parallel_executor != nullptr &&
      exec_ctx_->max_parallel_workers > 1 &&
      exec_ctx_->parallel_executor->max_concurrency() > 1 &&
      !ParallelExecutor::InParallelWorker() &&
      HasPotentialDagParallelism(count);

  if (!can_run_dag) {
    for (size_t i = 0; i < count; ++i) {
      // Check cooperative cancellation between topological pipeline stages so
      // an already-cancelled query never starts the next dependency or root
      // stage.
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      if (Status st = pipelines_[i]->Execute(); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  // Coordinator-driven deadlock-free DAG scheduler:
  //   - Dispatches up to `min(ready_parallel - 1, W - 1 - active_bg)` sibling
  //     stages asynchronously onto `ParallelExecutor` with
  //     `worker_budget_override = 1` (and `g_in_parallel_worker == true` inside
  //     `WorkerLoop` prevents nested pool blocking).
  //   - Coordinator executes 1 stage inline with `max(1, W - active_bg)`
  //     intra-pipeline workers (so lone stages get full `W`-worker parallelism
  //     while forked siblings run concurrently without oversubscription).
  //   - `must_run_serial` stages execute exclusively on the coordinator thread
  //     only when `active_bg_count == 0`.
  uint32_t pool_cap = exec_ctx_->parallel_executor->max_concurrency();
  if (exec_ctx_->olap_gate != nullptr) {
    pool_cap = std::min(pool_cap,
                        exec_ctx_->olap_gate->RecommendedWorkerCap(pool_cap));
  }
  const uint32_t W =
      std::max<uint32_t>(1u, std::min<uint32_t>(exec_ctx_->max_parallel_workers,
                                                pool_cap));
  const uint64_t fair_key = exec_ctx_->parallel_executor->NextFairKey();

  std::vector<size_t> in_degree(count, 0);
  std::vector<std::vector<size_t>> dependents(count);
  for (size_t i = 0; i < count; ++i) {
    for (size_t dep : stage_meta_[i].deps) {
      if (dep < count) {
        ++in_degree[i];
        dependents[dep].push_back(i);
      }
    }
  }

  std::deque<size_t> ready_parallel;
  std::deque<size_t> ready_serial;
  for (size_t i = 0; i < count; ++i) {
    if (in_degree[i] == 0) {
      if (stage_meta_[i].must_run_serial) {
        ready_serial.push_back(i);
      } else {
        ready_parallel.push_back(i);
      }
    }
  }

  std::mutex dag_mu;
  std::condition_variable dag_cv;
  size_t completed_count = 0;
  size_t active_bg_count = 0;
  bool aborted = false;
  Status first_error = Status::Ok();

  auto finish_stage_locked = [&](size_t u, Status st) {
    if (!st.ok()) {
      if (!aborted) {
        aborted = true;
        first_error = std::move(st);
      }
      return;
    }

    ++completed_count;
    for (size_t v : dependents[u]) {
      if (--in_degree[v] == 0) {
        if (stage_meta_[v].must_run_serial) {
          ready_serial.push_back(v);
        } else {
          ready_parallel.push_back(v);
        }
      }
    }
  };

  while (true) {
    if (Status cancel_st = exec_ctx_->CheckCancelled(); !cancel_st.ok()) {
      std::lock_guard<std::mutex> lk(dag_mu);
      if (!aborted) {
        aborted = true;
        first_error = std::move(cancel_st);
      }
    }

    size_t coord_stage = count;
    uint32_t coord_budget = W;
    std::vector<size_t> bg_stages;

    {
      auto dag_ready = [&]() -> bool {
        if (aborted) {
          return active_bg_count == 0;
        }
        if (completed_count == count) {
          return active_bg_count == 0;
        }
        if (!ready_parallel.empty()) {
          return true;
        }
        if (!ready_serial.empty() && active_bg_count == 0) {
          return true;
        }
        // Defensive wakeup if a malformed cyclic DAG has zero runnable work.
        return active_bg_count == 0;
      };

      std::unique_lock<std::mutex> lk(dag_mu);
      while (!dag_ready()) {
        lk.unlock();
        {
          ScopedBlockingWait blocking_wait;
          lk.lock();
          dag_cv.wait(lk, dag_ready);
          lk.unlock();
        }
        lk.lock();
      }

      if (aborted) {
        return first_error;
      }
      if (completed_count == count) {
        return Status::Ok();
      }
      if (ready_parallel.empty() && ready_serial.empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineExecutor DAG scheduler detected unschedulable cycle");
      }

      if (!ready_parallel.empty()) {
        coord_stage = ready_parallel.front();
        ready_parallel.pop_front();

        const size_t max_bg_slots =
            (W > 1 && active_bg_count < static_cast<size_t>(W - 1))
                ? (static_cast<size_t>(W - 1) - active_bg_count)
                : 0;
        const size_t launch_n = std::min(ready_parallel.size(), max_bg_slots);
        bg_stages.reserve(launch_n);
        for (size_t k = 0; k < launch_n; ++k) {
          bg_stages.push_back(ready_parallel.front());
          ready_parallel.pop_front();
        }
        active_bg_count += bg_stages.size();
        coord_budget = (W > active_bg_count)
                           ? static_cast<uint32_t>(W - active_bg_count)
                           : 1u;
      } else {
        // `ready_serial` is non-empty and `active_bg_count == 0`.
        coord_stage = ready_serial.front();
        ready_serial.pop_front();
        coord_budget = W;
      }
    }

    for (size_t bg_idx : bg_stages) {
      pipelines_[bg_idx]->SetWorkerBudgetOverride(1u);
      const bool submitted = exec_ctx_->parallel_executor->SubmitAsync(
          fair_key, [this, bg_idx, &dag_mu, &dag_cv, &active_bg_count,
                     &aborted, &finish_stage_locked]() {
            {
              std::lock_guard<std::mutex> lk(dag_mu);
              if (aborted) {
                --active_bg_count;
                dag_cv.notify_all();
                return;
              }
            }

            Status st = Status::Ok();
            if (exec_ctx_ != nullptr) {
              st = exec_ctx_->CheckCancelled();
            }
            if (st.ok()) {
              st = pipelines_[bg_idx]->Execute();
            }

            {
              std::lock_guard<std::mutex> lk(dag_mu);
              --active_bg_count;
              finish_stage_locked(bg_idx, std::move(st));
              dag_cv.notify_all();
            }
          });

      if (!submitted) {
        // Pool is stopping: return `bg_idx` to `ready_parallel` so the
        // coordinator executes it inline without stalling.
        std::lock_guard<std::mutex> lk(dag_mu);
        --active_bg_count;
        ready_parallel.push_front(bg_idx);
        dag_cv.notify_all();
      }
    }

    pipelines_[coord_stage]->SetWorkerBudgetOverride(coord_budget);
    Status coord_st = pipelines_[coord_stage]->Execute();
    {
      std::lock_guard<std::mutex> lk(dag_mu);
      finish_stage_locked(coord_stage, std::move(coord_st));
      dag_cv.notify_all();
    }
  }
}

Status PipelineExecutor::Execute() {
  if (executed_ || dependencies_executed_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PipelineExecutor::Execute called more than once or "
                         "after streaming began");
  }

  // Acquire one bounded analytical slot for heavy OLAP plans BEFORE marking
  // `executed_` / launching stages. Nested subqueries, CTEs, and parallel
  // workers observe `exec_ctx_->olap_slot_acquired == true` and skip
  // re-acquiring, preventing any self-deadlock.
  OlapAdmissionGuard olap_guard;
  if (is_heavy_olap_ && exec_ctx_ != nullptr &&
      exec_ctx_->olap_gate != nullptr) {
    auto guard_res = exec_ctx_->olap_gate->Acquire(exec_ctx_);
    if (!guard_res.ok()) {
      return guard_res.status();
    }
    olap_guard = std::move(guard_res).value();
  }

  executed_ = true;

  if (Status st = RunStages(pipelines_.size()); !st.ok()) {
    return st;
  }

  if (active_telemetry_ != nullptr && root_plan_node_ != nullptr &&
      (root_kind_ == PhysicalPlanKind::INSERT ||
       root_kind_ == PhysicalPlanKind::UPDATE ||
       root_kind_ == PhysicalPlanKind::DELETE)) {
    active_telemetry_->AddStats(root_plan_node_, rows_affected(), 0.0);
  }

  return Status::Ok();
}

Status PipelineExecutor::ExecuteDependencies() {
  if (executed_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::ExecuteDependencies called after Execute()");
  }
  if (!IsStreamable()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::ExecuteDependencies called on non-streamable plan");
  }
  if (dependencies_executed_) {
    return Status::Ok();
  }

  const size_t dep_count = pipelines_.size() - 1;

  // Hold the analytical admission slot strictly around prerequisite breaker
  // execution (`HashJoin` build, `Sort`, `HashAgg`, CTEs) and release it
  // before returning a suspended `StreamingQueryState` to Asio.
  OlapAdmissionGuard olap_guard;
  if (is_heavy_olap_ && dep_count > 0 && exec_ctx_ != nullptr &&
      exec_ctx_->olap_gate != nullptr) {
    auto guard_res = exec_ctx_->olap_gate->Acquire(exec_ctx_);
    if (!guard_res.ok()) {
      return guard_res.status();
    }
    olap_guard = std::move(guard_res).value();
  }

  if (Status st = RunStages(dep_count); !st.ok()) {
    return st;
  }

  dependencies_executed_ = true;
  return Status::Ok();
}

Result<SourceResult> PipelineExecutor::PullNextChunk(DataChunk* out_chunk) {
  if (executed_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::PullNextChunk called after Execute()");
  }
  if (!IsStreamable()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::PullNextChunk called on non-streamable plan");
  }
  if (!dependencies_executed_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineExecutor::PullNextChunk called before ExecuteDependencies()");
  }

  Pipeline* root = pipelines_.back().get();
  if (root == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PipelineExecutor encountered null root pipeline");
  }
  return root->PullNextChunk(out_chunk);
}

void PipelineExecutor::CloseStream() noexcept {
  if (!pipelines_.empty() && pipelines_.back() != nullptr) {
    pipelines_.back()->CloseStream();
  }
}

std::vector<DataChunk> PipelineExecutor::TakeResultChunks(
    MemoryTracker* dst_tracker) {
  if (result_sink_ == nullptr) {
    return {};
  }
  return result_sink_->TakeChunks(dst_tracker);
}

uint64_t PipelineExecutor::result_row_count() const noexcept {
  if (result_sink_ == nullptr) {
    return 0;
  }
  return result_sink_->total_rows();
}

std::vector<std::vector<Value>> PipelineExecutor::TakeResultRows() {
  if (result_sink_ == nullptr) {
    return {};
  }
  return result_sink_->TakeRows();
}

const std::vector<std::vector<Value>>& PipelineExecutor::result_rows() const {
  static const std::vector<std::vector<Value>> kEmptyRows;
  if (result_sink_ == nullptr) {
    return kEmptyRows;
  }
  return result_sink_->rows();
}

uint64_t PipelineExecutor::rows_affected() const noexcept {
  if (insert_sink_ != nullptr) {
    return insert_sink_->rows_inserted();
  }
  if (update_sink_ != nullptr) {
    return update_sink_->rows_updated();
  }
  if (delete_sink_ != nullptr) {
    return delete_sink_->rows_deleted();
  }
  if (dml_returning_state_ != nullptr) {
    return dml_returning_state_->rows_affected;
  }
  return 0;
}

const std::vector<OperatorTelemetry>& PipelineExecutor::telemetry()
    const noexcept {
  static const std::vector<OperatorTelemetry> kEmptyTelemetry;
  if (active_telemetry_ == nullptr) {
    return kEmptyTelemetry;
  }
  return active_telemetry_->records;
}

}  // namespace rocksql
