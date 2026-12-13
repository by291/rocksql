// =============================================================================
// execution/pipeline_driver.cpp — Unified Iterative Push/Pull/Drain Driver
// =============================================================================
//
// Single iterative execution engine shared across sequential `Execute()`,
// sequential `PullNextChunk()`, parallel worker execution, concurrent parallel
// drain workers, coordinator post-parallel drain, and Yield-on-Full streaming
// `ParallelGatherState`.
// =============================================================================

#include "execution/pipeline_driver.hpp"

#include <algorithm>
#include <chrono>
#include <optional>
#include <utility>

namespace rocksql {

PipelineDriver::PipelineDriver(PipelineDriverConfig cfg)
    : source_(cfg.source),
      source_plan_(cfg.source_plan),
      ops_(cfg.ops.begin(), cfg.ops.end()),
      op_plan_nodes_(cfg.op_plan_nodes.begin(), cfg.op_plan_nodes.end()),
      exec_ctx_(cfg.exec_ctx),
      telemetry_(cfg.telemetry),
      drain_policy_(cfg.drain_policy),
      batch_capacity_(cfg.batch_capacity == 0 ? kStandardVectorSize
                                              : cfg.batch_capacity),
      record_touched_flags_(cfg.record_touched_flags),
      source_exhausted_(cfg.source == nullptr),
      drain_op_idx_(cfg.source == nullptr ? cfg.initial_drain_op_idx : 0) {
  if (telemetry_ != nullptr) {
    local_tel_.op_rows.assign(ops_.size(), 0);
    local_tel_.op_ms.assign(ops_.size(), 0.0);
    local_tel_.op_touched.assign(ops_.size(), 0);
  }
}

void PipelineDriver::EnsureInitialized() {
  if (initialized_) {
    return;
  }

  if (source_ != nullptr) {
    source_chunk_.Initialize(source_->OutputTypes(), batch_capacity_);
  }

  op_chunks_.resize(ops_.size());
  for (size_t i = 0; i < ops_.size(); ++i) {
    op_chunks_[i].Initialize(ops_[i]->OutputTypes(), batch_capacity_);
  }

  op_has_more_.assign(ops_.size(), 0);
  op_finished_.assign(ops_.size(), 0);
  initialized_ = true;
}

void PipelineDriver::EnterDrainOnlyMode(size_t drain_op_idx,
                                        size_t new_batch_capacity) {
  // Flush any prior pull-phase telemetry before resetting local counters so
  // stats are neither dropped nor double-counted across the mode transition.
  FlushTelemetry();
  local_tel_ = detail::LocalTelemetry{};

  source_ = nullptr;
  source_exhausted_ = true;
  finished_ = false;
  closed_ = false;
  drain_op_idx_ = drain_op_idx;
  batch_capacity_ =
      (new_batch_capacity == 0) ? kStandardVectorSize : new_batch_capacity;

  source_chunk_.Clear();
  op_chunks_.clear();
  op_chunks_.resize(ops_.size());
  for (size_t i = 0; i < ops_.size(); ++i) {
    op_chunks_[i].Initialize(ops_[i]->OutputTypes(), batch_capacity_);
  }

  op_has_more_.assign(ops_.size(), 0);
  op_finished_.assign(ops_.size(), 0);

  if (telemetry_ != nullptr) {
    local_tel_.op_rows.assign(ops_.size(), 0);
    local_tel_.op_ms.assign(ops_.size(), 0.0);
    local_tel_.op_touched.assign(ops_.size(), 0);
  }

  initialized_ = true;
}

void PipelineDriver::RecordSinkFinalizeTiming(const PhysicalPlanNode* sink_plan,
                                              double elapsed_ms) noexcept {
  if (sink_plan == nullptr || telemetry_ == nullptr) {
    return;
  }
  sink_plan_ = sink_plan;
  local_tel_.sink_ms += elapsed_ms;
  if (record_touched_flags_) {
    local_tel_.sink_touched = true;
  }
}

void PipelineDriver::FlushTelemetry() noexcept {
  detail::FlushLocalTelemetry(telemetry_, source_plan_, op_plan_nodes_,
                              sink_plan_, &local_tel_, record_touched_flags_);
}

void PipelineDriver::Close(bool close_operators) noexcept {
  if (closed_) {
    finished_ = true;
    return;
  }
  closed_ = true;
  finished_ = true;

  // Flush lock-free stage telemetry ONCE before releasing operators and source.
  FlushTelemetry();

  // Close operators strictly BEFORE `source_` so probe operators holding inner
  // iterators (such as `IndexNestedLoopProbeOp`) release them cleanly alongside
  // the driving scan iterator.
  if (close_operators) {
    for (PhysicalOperator* op : ops_) {
      if (op != nullptr) {
        op->Close();
      }
    }
    if (source_ != nullptr) {
      source_->Close();
    }
  }

  source_chunk_.Clear();
  for (DataChunk& chunk : op_chunks_) {
    chunk.Clear();
  }
  op_has_more_.clear();
  op_finished_.clear();
}

Result<DataChunk*> PipelineDriver::StepChunk() {
  if (finished_ || closed_) {
    return nullptr;
  }

  EnsureInitialized();

  while (true) {
    // Check cooperative cancellation / statement deadline before pulling a new
    // source batch, draining an operator, or resuming a fan-out operator.
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Step 1: Resume from the deepest operator still holding pending
    // `HAVE_MORE_OUTPUT` fan-out rows for its current input chunk.
    std::optional<size_t> resume_idx;
    for (size_t i = ops_.size(); i-- > 0;) {
      if (op_has_more_[i] != 0) {
        resume_idx = i;
        break;
      }
    }

    size_t start_op = 0;

    if (resume_idx.has_value()) {
      start_op = *resume_idx;
    } else {
      bool any_op_finished = false;
      for (uint8_t flag : op_finished_) {
        if (flag != 0) {
          any_op_finished = true;
          break;
        }
      }

      if (source_exhausted_ || any_op_finished) {
        // Step 2a: Post-EOF / post-early-termination drain pass.
        // In `WORKER_LOCAL_ONLY` mode, skip operators that do not perform
        // worker-local draining (e.g. `HashJoinProbeOp` drains on the
        // coordinator or in a dedicated concurrent drain phase after all
        // workers finish).
        if (drain_policy_ == DriverDrainPolicy::WORKER_LOCAL_ONLY) {
          while (drain_op_idx_ < ops_.size() &&
                 !ops_[drain_op_idx_]->NeedsWorkerLocalDrain()) {
            ++drain_op_idx_;
          }
        }

        if (drain_op_idx_ >= ops_.size()) {
          finished_ = true;
          return nullptr;
        }

        const size_t cur_drain = drain_op_idx_;

        // Reverse-order `Reset()` ensures downstream zero-copy `Reference()` /
        // `ReferenceAndSlice()` handles drop `VectorBuffer::use_count()` back
        // to `1` BEFORE `op_chunks_[cur_drain]` is overwritten by `Drain()`.
        for (size_t m = op_chunks_.size(); m-- > cur_drain;) {
          op_chunks_[m].Reset();
        }

        DataChunk& drain_out = op_chunks_[cur_drain];
        const PhysicalPlanNode* op_node = (cur_drain < op_plan_nodes_.size())
                                              ? op_plan_nodes_[cur_drain]
                                              : nullptr;

        Result<OperatorResult> drain_res = OperatorResult::FINISHED;
        if (telemetry_ != nullptr && op_node != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          drain_res = ops_[cur_drain]->Drain(&drain_out);
          const auto t1 = std::chrono::steady_clock::now();
          local_tel_.op_ms[cur_drain] +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (drain_res.ok()) {
            local_tel_.op_rows[cur_drain] +=
                static_cast<uint64_t>(drain_out.size());
          }
          if (record_touched_flags_) {
            local_tel_.op_touched[cur_drain] = 1u;
          }
        } else {
          drain_res = ops_[cur_drain]->Drain(&drain_out);
        }

        if (!drain_res.ok()) {
          return drain_res.status();
        }

        if (exec_ctx_ != nullptr &&
            exec_ctx_->state.workload_budget != nullptr) {
          exec_ctx_->state.workload_budget->OnBatchCheckpoint(
              /*rows_delta=*/0, /*spilled_now=*/false, &budget_last_clock_ns_,
              &budget_chunk_counter_);
        }

        if (drain_res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
          ++drain_op_idx_;
        }

        if (drain_out.size() == 0) {
          continue;
        }

        // If the draining operator is itself the terminal operator, emit its
        // chunk directly without entering the forwarding loop.
        if (cur_drain + 1 == ops_.size()) {
          return &drain_out;
        }

        start_op = cur_drain + 1;
      } else {
        // Step 2b: Pull the next batch from `source_`.
        // Reset downstream operator chunks in reverse order before resetting
        // `source_chunk_` so shared `VectorBuffer` refcounts drop to `1`.
        for (size_t i = op_chunks_.size(); i-- > 0;) {
          op_chunks_[i].Reset();
        }
        source_chunk_.Reset();

        Result<SourceResult> src_res = SourceResult::FINISHED;
        if (telemetry_ != nullptr && source_plan_ != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          src_res = source_->GetData(&source_chunk_);
          const auto t1 = std::chrono::steady_clock::now();
          local_tel_.src_ms +=
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (src_res.ok()) {
            local_tel_.src_rows += static_cast<uint64_t>(source_chunk_.size());
          }
          if (record_touched_flags_) {
            local_tel_.src_touched = true;
          }
        } else {
          src_res = source_->GetData(&source_chunk_);
        }

        if (!src_res.ok()) {
          return src_res.status();
        }

        if (exec_ctx_ != nullptr &&
            exec_ctx_->state.workload_budget != nullptr) {
          exec_ctx_->state.workload_budget->OnBatchCheckpoint(
              /*rows_delta=*/0, /*spilled_now=*/false, &budget_last_clock_ns_,
              &budget_chunk_counter_);
        }

        if (src_res.value() == SourceResult::FINISHED) {
          source_exhausted_ = true;
        }

        if (source_chunk_.size() == 0) {
          // On `source_exhausted_` with 0 rows, loop directly into post-EOF
          // drain so buffered operators (e.g. spilled Grace Hash Join or
          // `PhysicalWindowOperator`) flush cleanly.
          continue;
        }

        // Empty-pipeline fast path (`ops_.empty()`): `source_chunk_` is the
        // tail buffer itself.
        if (ops_.empty()) {
          return &source_chunk_;
        }

        start_op = 0;
      }
    }

    // Step 3: Push the active batch forward through `ops_[start_op .. N-1]`.
    for (size_t j = start_op; j < ops_.size(); ++j) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      // Reverse-order `Reset()` down to `j` keeps `input` (`source_chunk_` or
      // `op_chunks_[j - 1]`) untouched across `HAVE_MORE_OUTPUT` retries while
      // dropping all downstream shared references to `op_chunks_[j]`.
      for (size_t m = op_chunks_.size(); m-- > j;) {
        op_chunks_[m].Reset();
      }

      const DataChunk& input = (j == 0) ? source_chunk_ : op_chunks_[j - 1];
      DataChunk& stage_out = op_chunks_[j];
      const PhysicalPlanNode* op_node =
          (j < op_plan_nodes_.size()) ? op_plan_nodes_[j] : nullptr;

      Result<OperatorResult> op_res = OperatorResult::NEED_MORE_INPUT;
      if (telemetry_ != nullptr && op_node != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        op_res = ops_[j]->Execute(input, &stage_out);
        const auto t1 = std::chrono::steady_clock::now();
        local_tel_.op_ms[j] +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (op_res.ok()) {
          local_tel_.op_rows[j] += static_cast<uint64_t>(stage_out.size());
        }
        if (record_touched_flags_) {
          local_tel_.op_touched[j] = 1u;
        }
      } else {
        op_res = ops_[j]->Execute(input, &stage_out);
      }

      if (!op_res.ok()) {
        return op_res.status();
      }

      // Account fan-out continuation chunks (`HAVE_MORE_OUTPUT` resumes) so
      // high-fan-out operators (`NestedLoopJoin`, `RangeJoin`, skewed
      // `HashJoinProbeOp`, `Window`) over small inputs still trigger runtime
      // row/CPU demotion, memory reparenting, and 2ms cooperative yields.
      if (resume_idx.has_value() && j == *resume_idx && exec_ctx_ != nullptr &&
          exec_ctx_->state.workload_budget != nullptr) {
        exec_ctx_->state.workload_budget->OnBatchCheckpoint(
            stage_out.size(), /*spilled_now=*/false, &budget_last_clock_ns_,
            &budget_chunk_counter_);
      }

      const OperatorResult tag = op_res.value();
      op_has_more_[j] = (tag == OperatorResult::HAVE_MORE_OUTPUT) ? 1u : 0u;

      if (tag == OperatorResult::FINISHED) {
        // Stop pulling from `source_` and skip resuming or draining any
        // operator at `<= j`, while still forwarding `stage_out` (if non-empty)
        // and draining any downstream operators `> j`.
        op_finished_[j] = 1u;
        source_exhausted_ = true;
        for (size_t m = 0; m < j; ++m) {
          op_has_more_[m] = 0u;
        }
        drain_op_idx_ = std::max(drain_op_idx_, j + 1);
      }

      // Skip downstream operators when a selective operator filters out 100%
      // of a batch (e.g. `PhysicalFilter` or `LIMIT 0`).
      if (stage_out.size() == 0) {
        break;
      }

      if (j + 1 == ops_.size()) {
        return &stage_out;
      }
    }
  }
}

Result<SourceResult> PipelineDriver::NextChunk(DataChunk* out_chunk) {
  if (out_chunk == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineDriver::NextChunk called with null out_chunk");
  }

  // Drop caller-held zero-copy references BEFORE resetting internal stage
  // buffers so `VectorBuffer::use_count()` returns to `1` without CoW clones.
  out_chunk->Clear();

  auto chunk_res = StepChunk();
  if (!chunk_res.ok()) {
    return chunk_res.status();
  }

  DataChunk* tail = chunk_res.value();
  if (tail == nullptr) {
    return SourceResult::FINISHED;
  }

  out_chunk->Reference(*tail);
  return SourceResult::HAVE_MORE_OUTPUT;
}

Result<SourceResult> PipelineDriver::NextChunkSwap(DataChunk* out_recycled) {
  if (out_recycled == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PipelineDriver::NextChunkSwap called with null out_recycled");
  }

  auto chunk_res = StepChunk();
  if (!chunk_res.ok()) {
    return chunk_res.status();
  }

  DataChunk* tail = chunk_res.value();
  if (tail == nullptr) {
    return SourceResult::FINISHED;
  }

  // Swap the produced tail chunk directly with the caller's recycled buffer
  // (zero allocation in steady state), and detach any `VectorBuffer` aliased
  // with upstream operator scratch chunks before crossing a thread boundary.
  std::swap(*out_recycled, *tail);
  if (!ops_.empty()) {
    out_recycled->DetachSharedBuffers();
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

Status PipelineDriver::RunToSink(PhysicalSink* sink,
                                 const PhysicalPlanNode* sink_plan) {
  if (sink == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PipelineDriver::RunToSink called with null sink");
  }

  sink_plan_ = sink_plan;

  while (true) {
    auto chunk_res = StepChunk();
    if (!chunk_res.ok()) {
      return chunk_res.status();
    }

    DataChunk* tail = chunk_res.value();
    if (tail == nullptr) {
      return Status::Ok();
    }
    if (tail->size() == 0) {
      continue;
    }

    Result<SinkResult> sink_res = SinkResult::NEED_MORE_INPUT;
    if (telemetry_ != nullptr && sink_plan_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      sink_res = sink->Consume(*tail);
      const auto t1 = std::chrono::steady_clock::now();
      // Breaker sinks record `actual_rows` when their downstream Source emits;
      // DML sinks record `rows_affected()` upon completion in PipelineExecutor.
      local_tel_.sink_ms +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      if (record_touched_flags_) {
        local_tel_.sink_touched = true;
      }
    } else {
      sink_res = sink->Consume(*tail);
    }

    if (!sink_res.ok()) {
      return sink_res.status();
    }

    if (sink_res.value() == SinkResult::FINISHED) {
      // Sink completed early: skip pulling and draining all upstream stages.
      finished_ = true;
      return Status::Ok();
    }
  }
}

}  // namespace rocksql
