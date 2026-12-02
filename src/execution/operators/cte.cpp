// =============================================================================
// execution/operators/cte.cpp — Spillable Shared CTE Materialization & Scan
// =============================================================================
//
// Implements the physical operators backing shared materialized CTE DAGs:
//   - `CteMaterializeState`: owns a memory-tracked `TupleDataCollection` and,
//     once `work_mem` is exceeded, transitions cleanly to a disk-backed
//     `SequentialSpillFile` while dropping resident RAM.
//   - `CteMaterializeSink`: producer tail for `PhysicalCteAnchorNode::children[0]`
//     buffering chunks and flushing the spill file on `Finalize()`.
//   - `CteScanSource`: consumer leaf for `PhysicalCteScanNode` lazily resolving
//     `ExecContext::cte_registry[cte_id]` on first `GetData()` so concurrent
//     readers (self-joins, multi-ref joins, nested expression subqueries) each
//     open an independent positional-`pread()` `SequentialSpillFile::Reader`
//     strictly after `CteMaterializeSink::Finalize()`.
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "execution/pipeline.hpp"

namespace rocksql {

// =============================================================================
// CteMaterializeState
// =============================================================================

CteMaterializeState::CteMaterializeState(std::vector<LogicalType> types,
                                         const ExecContext* ctx,
                                         detail::PipelineTelemetryTable* tel,
                                         const PhysicalPlanNode* node)
    : tracker((ctx != nullptr) ? ctx->memory_manager : nullptr,
              (ctx != nullptr) ? ctx->work_mem_bytes : kDefaultWorkMemBytes),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr) ? ctx->spill_dir : std::string{}),
      layout(std::move(types)) {
  in_mem_tuples = std::make_unique<TupleDataCollection>(layout, &tracker);
}

CteMaterializeState::~CteMaterializeState() noexcept { Cleanup(); }

Status CteMaterializeState::SpillResidentToDisk() {
  if (spilled) {
    return Status::Ok();
  }

  spill_file.Configure(spill_dir, "cte_mat");

  const uint64_t resident_rows =
      (in_mem_tuples != nullptr) ? in_mem_tuples->RowCount() : 0;
  if (resident_rows > 0) {
    DataChunk batch;
    batch.Initialize(layout.types(), kStandardVectorSize);

    std::string serialize_buf;
    uint64_t cursor = 0;

    while (cursor < resident_rows) {
      if (exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      batch.Reset();
      const size_t take = static_cast<size_t>(
          std::min<uint64_t>(kStandardVectorSize, resident_rows - cursor));
      in_mem_tuples->GatherRangeToChunk(cursor, take, 0, layout.column_count(),
                                        &batch);

      for (size_t r = 0; r < batch.size(); ++r) {
        if (Status st = layout.SerializeChunkRow(batch, r, &serialize_buf);
            !st.ok()) {
          return st;
        }
        if (Status st = spill_file.AppendRecord(serialize_buf); !st.ok()) {
          return st;
        }
      }

      cursor += take;
    }
  }

  // Release resident RAM immediately so subsequent chunks stream directly to
  // disk under bounded memory.
  if (in_mem_tuples != nullptr) {
    in_mem_tuples->Reset();
    in_mem_tuples.reset();
  }

  spilled = true;
  return Status::Ok();
}

void CteMaterializeState::ReportTelemetry() noexcept {
  if (telemetry == nullptr || plan_node == nullptr) {
    return;
  }

  const uint64_t total_spilled = tracker.spilled_bytes();
  const uint32_t total_runs = tracker.spill_count();
  const uint64_t spilled_delta = (total_spilled >= reported_spilled_bytes)
                                     ? (total_spilled - reported_spilled_bytes)
                                     : 0;
  const uint32_t runs_delta = (total_runs >= reported_spill_runs)
                                  ? (total_runs - reported_spill_runs)
                                  : 0;

  if (tracker.peak_bytes() > 0 || spilled_delta > 0 || runs_delta > 0) {
    telemetry->RecordMemoryStats(plan_node, tracker.peak_bytes(), spilled_delta,
                                 runs_delta);
  }

  reported_spilled_bytes = total_spilled;
  reported_spill_runs = total_runs;
}

void CteMaterializeState::Cleanup() noexcept {
  if (in_mem_tuples != nullptr) {
    in_mem_tuples->Reset();
    in_mem_tuples.reset();
  }
  spill_file.Reset();
  ReportTelemetry();
  closed = true;
}

// =============================================================================
// CteMaterializeSink
// =============================================================================

CteMaterializeSink::CteMaterializeSink(
    std::shared_ptr<CteMaterializeState> state, const ExecContext* exec_ctx)
    : state_(std::move(state)), exec_ctx_(exec_ctx) {
  if (state_ != nullptr && state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
    state_->exec_ctx = exec_ctx_;
  }
}

Result<SinkResult> CteMaterializeSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CteMaterializeSink::Consume called with null state");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  if (!state_->spilled) {
    state_->in_mem_tuples->AppendChunk(chunk);
    state_->total_rows += row_count;

    if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill()) {
      if (Status st = state_->SpillResidentToDisk(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  for (size_t r = 0; r < row_count; ++r) {
    if (Status st = state_->layout.SerializeChunkRow(chunk, r, &serialize_buf_);
        !st.ok()) {
      state_->Cleanup();
      return st;
    }
    if (Status st = state_->spill_file.AppendRecord(serialize_buf_); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }
  state_->total_rows += row_count;

  return SinkResult::NEED_MORE_INPUT;
}

Status CteMaterializeSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CteMaterializeSink::Finalize called with null state");
  }

  if (state_->spilled) {
    if (Status st = state_->spill_file.Flush(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
    state_->tracker.RecordSpill(state_->spill_file.TotalDiskBytes(), 1);
  }

  state_->finalized = true;
  state_->ReportTelemetry();
  return Status::Ok();
}

// =============================================================================
// CteScanSource
// =============================================================================

CteScanSource::CteScanSource(uint64_t cte_id,
                             std::vector<LogicalType> output_types,
                             const ExecContext* exec_ctx)
    : cte_id_(cte_id),
      output_types_(std::move(output_types)),
      exec_ctx_(exec_ctx) {}

CteScanSource::~CteScanSource() { Close(); }

Result<SourceResult> CteScanSource::GetData(DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CteScanSource::GetData received null output");
  }

  if (closed_) {
    output->Reset();
    return SourceResult::FINISHED;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      Close();
      return st;
    }
  }

  // Lazily bind to `cte_registry[cte_id_]` on the first `GetData()` call so
  // `CteMaterializeSink::Finalize()` has guaranteed flushed the spill file
  // before we open an independent positional-`pread()` reader.
  if (!initialized_) {
    if (exec_ctx_ == nullptr || exec_ctx_->cte_registry == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CteScanSource: missing ExecContext cte_registry");
    }

    const auto it = exec_ctx_->cte_registry->find(cte_id_);
    if (it == exec_ctx_->cte_registry->end() || it->second == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "CteScanSource: materialized CTE id {} not found in registry",
          cte_id_);
    }

    state_ = it->second;
    if (state_->spilled && state_->total_rows > 0) {
      spill_reader_.emplace(state_->spill_file.NewReader());
      if (!spill_reader_->status().ok()) {
        Status err = spill_reader_->status();
        Close();
        return err;
      }
    }

    initialized_ = true;
  }

  output->Initialize(output_types_, kStandardVectorSize);

  if (state_->total_rows == 0) {
    Close();
    return SourceResult::FINISHED;
  }

  if (!state_->spilled) {
    if (state_->in_mem_tuples == nullptr || cursor_ >= state_->total_rows) {
      Close();
      return SourceResult::FINISHED;
    }

    const size_t take = static_cast<size_t>(
        std::min<uint64_t>(kStandardVectorSize, state_->total_rows - cursor_));
    state_->in_mem_tuples->GatherRangeToChunk(
        cursor_, take, 0, state_->layout.column_count(), output);
    cursor_ += take;
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  if (!spill_reader_.has_value() || !spill_reader_->Valid()) {
    if (spill_reader_.has_value() && !spill_reader_->status().ok()) {
      Status err = spill_reader_->status();
      Close();
      return err;
    }
    Close();
    return SourceResult::FINISHED;
  }

  const size_t ncols = output_types_.size();
  size_t produced = 0;

  while (produced < kStandardVectorSize && spill_reader_->Valid()) {
    if (Status st = state_->layout.DeserializeRowToChunk(
            spill_reader_->Payload(), 0, ncols, output, produced);
        !st.ok()) {
      Close();
      return st;
    }
    ++produced;
    spill_reader_->Next();
  }

  if (!spill_reader_->status().ok()) {
    Status err = spill_reader_->status();
    Close();
    return err;
  }

  output->SetCardinality(produced);
  if (produced == 0) {
    Close();
    return SourceResult::FINISHED;
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

void CteScanSource::Close() noexcept {
  spill_reader_.reset();
  state_.reset();
  closed_ = true;
}

}  // namespace rocksql
