// =============================================================================
// execution/operators/cte.cpp — Spillable Shared CTE Materialization & Scan
// =============================================================================
//
// Implements the physical operators backing shared materialized CTE DAGs:
//   - `CteMaterializeState`: owns a memory-tracked `TupleDataCollection` and,
//     once `work_mem` is exceeded, transitions cleanly to a disk-backed
//     `SpillStream` while dropping resident RAM.
//   - `CteMaterializeSink`: producer tail for `PhysicalCteAnchorNode::children[0]`
//     buffering chunks and flushing the spill file on `Finalize()`.
//   - `CteScanSource`: consumer leaf for `PhysicalCteScanNode` lazily resolving
//     `ExecContext::cte_registry[cte_id]` on first `GetData()` so concurrent
//     readers (self-joins, multi-ref joins, nested expression subqueries) each
//     open an independent positional-`pread()` `SpillStream::Reader`
//     strictly after `CteMaterializeSink::Finalize()`.
// =============================================================================

#include "execution/operators/cte_subquery_operators.hpp"
#include "execution/spill_partition_set.hpp"

#include <fmt/format.h>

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
    : tracker(MakeOperatorPool(
          ctx,
          (ctx != nullptr) ? ctx->config.work_mem_bytes : kDefaultWorkMemBytes,
          ((ctx != nullptr) ? ctx->config.work_mem_bytes
                            : kDefaultWorkMemBytes) > 0)),
      spill_scratch_pool(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                          /*is_spillable=*/false)),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr)
                    ? std::string(ctx->config.effective_spill_dir())
                    : std::string{}),
      layout(std::move(types)) {
  in_mem_tuples = std::make_unique<TupleDataCollection>(layout, &tracker);
}

CteMaterializeState::~CteMaterializeState() noexcept {
  Cleanup();
}

Status CteMaterializeState::SpillResidentToDisk() {
  if (spilled) {
    return Status::Ok();
  }

  spill_file.Configure(spill_dir, "cte_mat", SpillCompressionForExec(exec_ctx),
                       SpillEngineForExec(exec_ctx), &spill_scratch_pool);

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
  ReportSpillTelemetry(telemetry, plan_node, tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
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
  if (state_ != nullptr && state_->exec_ctx == nullptr &&
      exec_ctx_ != nullptr) {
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
    state_->tracker.RecordSpill(state_->spill_file.TotalUncompressedBytes(),
                                state_->spill_file.TotalDiskBytes(),
                                /*runs=*/1);
  }

  state_->finalized = true;
  state_->ReportTelemetry();
  return Status::Ok();
}

std::unique_ptr<PhysicalSink> CteMaterializeSink::CreateWorkerSink() const {
  // Worker-local `CteMaterializeState` shares `exec_ctx_->services.memory_pool`
  // without registering in `cte_registry` or touching coordinator telemetry.
  auto local = std::make_shared<CteMaterializeState>(
      state_->layout.types(), exec_ctx_, /*tel=*/nullptr, /*node=*/nullptr);
  if (state_ != nullptr) {
    local->tracker.AttachStageGroup(state_->tracker.EnsureStageGroup());
  }
  return std::make_unique<CteMaterializeSink>(std::move(local), exec_ctx_);
}

Status CteMaterializeSink::CombineTypedWorkers(
    std::span<CteMaterializeSink*> worker_sinks) {
  if (state_ == nullptr) {
    return Status::Ok();
  }

  auto cleanup_all = [&]() noexcept {
    for (CteMaterializeSink* w : worker_sinks) {
      if (w->state_ != nullptr) {
        w->state_->Cleanup();
      }
    }
    state_->Cleanup();
  };

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      cleanup_all();
      return st;
    }
  }

  bool any_spilled = state_->spilled;
  for (const CteMaterializeSink* w : worker_sinks) {
    if (w->state_ != nullptr && w->state_->spilled) {
      any_spilled = true;
    }
  }

  auto record_worker_peak = [&](const CteMaterializeState* ws) noexcept {
    if (ws != nullptr && state_->telemetry != nullptr &&
        state_->plan_node != nullptr && ws->tracker.PeakBytes() > 0) {
      state_->telemetry->RecordMemoryStats(state_->plan_node,
                                           ws->tracker.PeakBytes(), 0, 0);
    }
  };

  // Helper streaming one worker's rows (in-memory or spilled) directly into
  // `state_->spill_file` and releasing the worker immediately after.
  std::string ser_buf;
  auto absorb_into_spill = [&](CteMaterializeSink* w) -> Status {
    if (w == nullptr || w->state_ == nullptr) {
      return Status::Ok();
    }
    record_worker_peak(w->state_.get());
    if (!state_->spilled) {
      if (Status st = state_->SpillResidentToDisk(); !st.ok()) {
        return st;
      }
    }

    if (w->state_->spilled) {
      if (w->state_->spill_file.RecordCount() > 0) {
        if (Status st = w->state_->spill_file.Flush(); !st.ok()) {
          return st;
        }
        SpillStream::Reader reader = w->state_->spill_file.NewReader();
        if (!reader.status().ok()) {
          return reader.status();
        }
        size_t seen = 0;
        while (reader.Valid()) {
          if ((seen % 1024) == 0 && exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          if (Status st = state_->spill_file.AppendRecord(reader.Payload());
              !st.ok()) {
            return st;
          }
          ++state_->total_rows;
          ++seen;
          reader.Next();
        }
        if (!reader.status().ok()) {
          return reader.status();
        }
      }
    } else if (w->state_->in_mem_tuples != nullptr) {
      const uint64_t lcount = w->state_->in_mem_tuples->RowCount();
      for (uint64_t r = 0; r < lcount; ++r) {
        if ((r % 1024) == 0 && exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        if (Status st = state_->layout.SerializeRow(
                w->state_->in_mem_tuples->RowPtr(r), &ser_buf);
            !st.ok()) {
          return st;
        }
        if (Status st = state_->spill_file.AppendRecord(ser_buf); !st.ok()) {
          return st;
        }
        ++state_->total_rows;
      }
    }

    w->state_->Cleanup();
    return Status::Ok();
  };

  if (any_spilled) {
    if (!state_->spilled) {
      if (Status st = state_->SpillResidentToDisk(); !st.ok()) {
        cleanup_all();
        return st;
      }
    }
    for (CteMaterializeSink* w : worker_sinks) {
      if (Status st = absorb_into_spill(w); !st.ok()) {
        cleanup_all();
        return st;
      }
    }
    return Status::Ok();
  }

  // All workers stayed in-memory: copy compact rows in deterministic
  // `worker_id` order, transitioning cleanly to spill if `work_mem` is hit.
  for (CteMaterializeSink* w : worker_sinks) {
    if (w->state_ == nullptr) {
      continue;
    }

    if (state_->spilled) {
      if (Status st = absorb_into_spill(w); !st.ok()) {
        cleanup_all();
        return st;
      }
      continue;
    }

    if (w->state_->in_mem_tuples != nullptr) {
      const uint64_t lcount = w->state_->in_mem_tuples->RowCount();
      for (uint64_t r = 0; r < lcount; ++r) {
        if ((r % 1024) == 0 && exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            cleanup_all();
            return st;
          }
        }
        if (state_->spilled) {
          if (Status st = state_->layout.SerializeRow(
                  w->state_->in_mem_tuples->RowPtr(r), &ser_buf);
              !st.ok()) {
            cleanup_all();
            return st;
          }
          if (Status st = state_->spill_file.AppendRecord(ser_buf); !st.ok()) {
            cleanup_all();
            return st;
          }
          ++state_->total_rows;
          continue;
        }

        (void)state_->in_mem_tuples->AppendCompactRow(
            w->state_->in_mem_tuples->RowPtr(r));
        ++state_->total_rows;

        if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill()) {
          if (Status st = state_->SpillResidentToDisk(); !st.ok()) {
            cleanup_all();
            return st;
          }
        }
      }
    }
    record_worker_peak(w->state_.get());
    w->state_->Cleanup();
  }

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

CteScanSource::~CteScanSource() {
  Close();
}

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
    if (exec_ctx_ == nullptr || exec_ctx_->state.cte_registry == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CteScanSource: missing ExecContext cte_registry");
    }

    const auto it = exec_ctx_->state.cte_registry->find(cte_id_);
    if (it == exec_ctx_->state.cte_registry->end() || it->second == nullptr) {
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

std::optional<uint64_t> CteScanSource::ActualMaterializedRows() const noexcept {
  if (state_ != nullptr) {
    return state_->ActualOutputRows();
  }
  if (exec_ctx_ == nullptr || exec_ctx_->state.cte_registry == nullptr) {
    return std::nullopt;
  }
  auto it = exec_ctx_->state.cte_registry->find(cte_id_);
  if (it == exec_ctx_->state.cte_registry->end() || it->second == nullptr) {
    return std::nullopt;
  }
  return it->second->ActualOutputRows();
}

// =============================================================================
// Parallel CteScan (`CteScanGlobalState` & `CteScanWorkerSource`)
// =============================================================================

CteScanGlobalState::~CteScanGlobalState() noexcept {
  Close();
}

void CteScanGlobalState::Close() noexcept {
  std::lock_guard<std::mutex> lk(reader_mu);
  spill_reader.reset();
  reader_exhausted = true;
}

namespace {

class CteScanWorkerSource final : public PhysicalSource {
 public:
  explicit CteScanWorkerSource(std::shared_ptr<CteScanGlobalState> global)
      : global_(std::move(global)) {}

  ~CteScanWorkerSource() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  void Close() noexcept override { raw_records_.clear(); }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* output) override {
    if (output == nullptr || global_ == nullptr || global_->state == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CteScanWorkerSource::GetData null argument");
    }

    if (global_->exec_ctx != nullptr) {
      if (Status st = global_->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    output->Initialize(global_->output_types, kStandardVectorSize);
    const auto& st_ref = *global_->state;
    if (st_ref.total_rows == 0) {
      return SourceResult::FINISHED;
    }

    if (!st_ref.spilled) {
      if (st_ref.in_mem_tuples == nullptr) {
        return SourceResult::FINISHED;
      }
      const uint64_t start = global_->next_row.fetch_add(
          kStandardVectorSize, std::memory_order_acq_rel);
      if (start >= st_ref.total_rows) {
        return SourceResult::FINISHED;
      }
      const size_t take = static_cast<size_t>(
          std::min<uint64_t>(kStandardVectorSize, st_ref.total_rows - start));
      st_ref.in_mem_tuples->GatherRangeToChunk(
          start, take, 0, st_ref.layout.column_count(), output);
      return SourceResult::HAVE_MORE_OUTPUT;
    }

    // Spilled CTE: claim up to 1024 raw serialized records under a short mutex,
    // then deserialize in parallel across workers.
    raw_records_.clear();
    {
      std::lock_guard<std::mutex> lk(global_->reader_mu);
      if (!global_->reader_exhausted && global_->spill_reader.has_value()) {
        auto& reader = *global_->spill_reader;
        if (!reader.status().ok()) {
          Status err = reader.status();
          global_->spill_reader.reset();
          global_->reader_exhausted = true;
          return err;
        }
        raw_records_.reserve(kStandardVectorSize);
        while (raw_records_.size() < kStandardVectorSize && reader.Valid()) {
          const std::string_view p = reader.Payload();
          raw_records_.emplace_back(p.data(), p.size());
          reader.Next();
        }
        if (!reader.status().ok()) {
          Status err = reader.status();
          global_->spill_reader.reset();
          global_->reader_exhausted = true;
          return err;
        }
        if (!reader.Valid()) {
          global_->spill_reader.reset();
          global_->reader_exhausted = true;
        }
      }
    }

    if (raw_records_.empty()) {
      return SourceResult::FINISHED;
    }

    const size_t ncols = global_->output_types.size();
    for (size_t i = 0; i < raw_records_.size(); ++i) {
      if (Status st = st_ref.layout.DeserializeRowToChunk(raw_records_[i], 0,
                                                          ncols, output, i);
          !st.ok()) {
        return st;
      }
    }
    output->SetCardinality(raw_records_.size());
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::shared_ptr<CteScanGlobalState> global_;
  std::vector<std::string> raw_records_;
};

}  // namespace

Result<std::shared_ptr<CteScanGlobalState>> CteScanSource::CreateGlobalState()
    const {
  if (exec_ctx_ == nullptr || exec_ctx_->state.cte_registry == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CteScanSource::CreateGlobalState missing ExecContext cte_registry");
  }
  const auto it = exec_ctx_->state.cte_registry->find(cte_id_);
  if (it == exec_ctx_->state.cte_registry->end() || it->second == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "CteScanSource: materialized CTE id {} not found in registry", cte_id_);
  }

  auto global = std::make_shared<CteScanGlobalState>();
  global->state = it->second;
  global->output_types = output_types_;
  global->exec_ctx = exec_ctx_;

  if (global->state->spilled && global->state->total_rows > 0) {
    global->spill_reader.emplace(global->state->spill_file.NewReader());
    if (!global->spill_reader->status().ok()) {
      return global->spill_reader->status();
    }
  }
  return global;
}

Result<std::shared_ptr<GlobalSourceState>>
CteScanSource::CreateGlobalSourceState(const ParallelSourceRequest& /*req*/) {
  auto gs_res = CreateGlobalState();
  if (!gs_res.ok()) {
    return gs_res.status();
  }
  return std::shared_ptr<GlobalSourceState>(std::move(gs_res.value()));
}

std::unique_ptr<PhysicalSource> CteScanSource::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state,
    uint32_t /*worker_id*/) const {
  auto typed =
      std::static_pointer_cast<CteScanGlobalState>(std::move(global_state));
  return CreateWorkerSource(std::move(typed));
}

std::unique_ptr<PhysicalSource> CteScanSource::CreateWorkerSource(
    std::shared_ptr<CteScanGlobalState> global_state) const {
  return std::make_unique<CteScanWorkerSource>(std::move(global_state));
}

// =============================================================================
// WorkingTableState
// =============================================================================

namespace {

[[nodiscard]] OperatorMemoryPool MakeWorkingTableScratchPool(
    const ExecContext* ctx,
    const OperatorMemoryPool* external_tracker) noexcept {
  if (ctx != nullptr) {
    return MakeOperatorPool(ctx, /*work_mem_bytes=*/0, /*is_spillable=*/false);
  }
  if (external_tracker != nullptr && external_tracker->QueryPool() != nullptr) {
    return OperatorMemoryPool(external_tracker->QueryPool(),
                              /*work_mem_bytes=*/0, /*is_spillable=*/false);
  }
  if (external_tracker != nullptr) {
    return OperatorMemoryPool(external_tracker->Root(), /*work_mem_bytes=*/0,
                              /*is_spillable=*/false,
                              external_tracker->MemClass());
  }
  return MakeOperatorPool(nullptr, /*work_mem_bytes=*/0,
                          /*is_spillable=*/false);
}

}  // namespace

WorkingTableState::WorkingTableState(std::vector<LogicalType> types,
                                     const ExecContext* ctx,
                                     detail::PipelineTelemetryTable* tel,
                                     const PhysicalPlanNode* node,
                                     OperatorMemoryPool* external_tracker)
    : spill_scratch_pool(MakeWorkingTableScratchPool(ctx, external_tracker)),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr)
                    ? std::string(ctx->config.effective_spill_dir())
                    : std::string{}),
      layout(std::move(types)) {
  if (external_tracker != nullptr) {
    tracker = external_tracker;
    owns_tracker = false;
  } else {
    const uint64_t wm =
        (ctx != nullptr) ? ctx->config.work_mem_bytes : kDefaultWorkMemBytes;
    if (ctx != nullptr && ctx->state.query_memory_pool != nullptr &&
        (ctx->services.memory_pool == nullptr ||
         ctx->state.query_memory_pool->root() == ctx->services.memory_pool)) {
      owned_tracker.emplace(ctx->state.query_memory_pool, wm, wm > 0);
    } else {
      owned_tracker.emplace(
          (ctx != nullptr) ? ctx->services.memory_pool : nullptr, wm, wm > 0,
          ExecMemoryClass(ctx));
    }
    tracker = &(*owned_tracker);
    owns_tracker = true;
  }
  in_mem_tuples = std::make_unique<TupleDataCollection>(layout, tracker);
}

WorkingTableState::~WorkingTableState() noexcept {
  Cleanup();
}

Status WorkingTableState::SpillResidentToDisk() {
  if (spilled) {
    return Status::Ok();
  }

  spill_file.Configure(spill_dir, "cte_wt", SpillCompressionForExec(exec_ctx),
                       SpillEngineForExec(exec_ctx), &spill_scratch_pool);

  const uint64_t resident_rows =
      (in_mem_tuples != nullptr) ? in_mem_tuples->RowCount() : 0;
  if (resident_rows > 0) {
    DataChunk batch;
    batch.Initialize(layout.types(), kStandardVectorSize);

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

  if (in_mem_tuples != nullptr) {
    in_mem_tuples->Reset();
    in_mem_tuples.reset();
  }

  spilled = true;
  return Status::Ok();
}

Status WorkingTableState::AppendChunk(const DataChunk& chunk) {
  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return Status::Ok();
  }

  if (!spilled) {
    in_mem_tuples->AppendChunk(chunk);
    total_rows += row_count;
    if (!spill_dir.empty() && tracker->ShouldSpill()) {
      return SpillResidentToDisk();
    }
    return Status::Ok();
  }

  for (size_t r = 0; r < row_count; ++r) {
    if (Status st = layout.SerializeChunkRow(chunk, r, &serialize_buf);
        !st.ok()) {
      return st;
    }
    if (Status st = spill_file.AppendRecord(serialize_buf); !st.ok()) {
      return st;
    }
  }
  total_rows += row_count;
  return Status::Ok();
}

Status WorkingTableState::AppendChunkRow(const DataChunk& chunk,
                                         size_t row_idx) {
  if (!spilled) {
    (void)in_mem_tuples->AppendRow(chunk, row_idx);
    ++total_rows;
    if (!spill_dir.empty() && tracker->ShouldSpill()) {
      return SpillResidentToDisk();
    }
    return Status::Ok();
  }

  if (Status st = layout.SerializeChunkRow(chunk, row_idx, &serialize_buf);
      !st.ok()) {
    return st;
  }
  if (Status st = spill_file.AppendRecord(serialize_buf); !st.ok()) {
    return st;
  }
  ++total_rows;
  return Status::Ok();
}

Status WorkingTableState::AppendSerializedRow(std::string_view bytes) {
  if (!spilled) {
    auto id_res = in_mem_tuples->AppendSerializedRow(bytes);
    if (!id_res.ok()) {
      return id_res.status();
    }
    ++total_rows;
    if (!spill_dir.empty() && tracker->ShouldSpill()) {
      return SpillResidentToDisk();
    }
    return Status::Ok();
  }

  if (Status st = spill_file.AppendRecord(bytes); !st.ok()) {
    return st;
  }
  ++total_rows;
  return Status::Ok();
}

Status WorkingTableState::FinalizeForRead() {
  if (spilled) {
    if (Status st = spill_file.Flush(); !st.ok()) {
      return st;
    }
    tracker->RecordSpill(spill_file.TotalUncompressedBytes(),
                         spill_file.TotalDiskBytes(), /*runs=*/1);
  }
  finalized = true;
  ReportTelemetry();
  return Status::Ok();
}

void WorkingTableState::ReportTelemetry() noexcept {
  // When sharing `RecursiveUnionSource::tracker_`, telemetry is reported once
  // by `RecursiveUnionSource::ReportTelemetry()` so deltas are never double-
  // counted and peak memory reflects the true concurrent sum.
  if (!owns_tracker || tracker == nullptr) {
    return;
  }
  ReportSpillTelemetry(telemetry, plan_node, *tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
}

void WorkingTableState::Cleanup() noexcept {
  if (in_mem_tuples != nullptr) {
    in_mem_tuples->Reset();
    in_mem_tuples.reset();
  }
  spill_file.Reset();
  ReportTelemetry();
}

// =============================================================================
// WorkTableScanSource
// =============================================================================

WorkTableScanSource::WorkTableScanSource(uint64_t cte_id,
                                         std::vector<LogicalType> output_types,
                                         const ExecContext* exec_ctx)
    : cte_id_(cte_id),
      output_types_(std::move(output_types)),
      exec_ctx_(exec_ctx) {}

WorkTableScanSource::~WorkTableScanSource() {
  Close();
}

Result<SourceResult> WorkTableScanSource::GetData(DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "WorkTableScanSource::GetData received null output");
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

  if (!initialized_) {
    if (exec_ctx_ == nullptr ||
        exec_ctx_->state.work_table_registry == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "WorkTableScanSource: missing ExecContext work_table_registry");
    }

    const auto it = exec_ctx_->state.work_table_registry->find(cte_id_);
    if (it == exec_ctx_->state.work_table_registry->end() ||
        it->second == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "WorkTableScanSource: working table for CTE id {} not found",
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

void WorkTableScanSource::Close() noexcept {
  spill_reader_.reset();
  state_.reset();
  closed_ = true;
}

// =============================================================================
// RecursiveUnionSource
// =============================================================================

namespace {

[[nodiscard]] constexpr uint64_t RecursiveHashSeed(uint32_t depth) noexcept {
  return SpillHashSeedForDepth(depth);
}

[[nodiscard]] constexpr size_t RecursivePartitionOfHash(
    uint64_t hash) noexcept {
  return SpillPartitionOfHash(hash, RecursiveUnionSource::kNumPartitions);
}

}  // namespace

RecursiveUnionSource::RecursiveUnionSource(
    uint64_t cte_id, bool union_all, std::vector<LogicalType> output_types,
    const PhysicalPlanNode* anchor_plan, const PhysicalPlanNode* recursive_plan,
    const PhysicalPlanNode* plan_node, Transaction* txn, Catalog* catalog,
    detail::PipelineTelemetryTable* tel, const ExecContext* exec_ctx)
    : tracker_(MakeOperatorPool(
          exec_ctx,
          (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                : kDefaultWorkMemBytes,
          ((exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                 : kDefaultWorkMemBytes) > 0)),
      spill_scratch_pool_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                           /*is_spillable=*/false)),
      cte_id_(cte_id),
      union_all_(union_all),
      output_types_(std::move(output_types)),
      layout_(output_types_),
      anchor_plan_(anchor_plan),
      recursive_plan_(recursive_plan),
      plan_node_(plan_node),
      txn_(txn),
      catalog_(catalog),
      telemetry_(tel),
      exec_ctx_(exec_ctx),
      spill_dir_((exec_ctx != nullptr)
                     ? std::string(exec_ctx->config.effective_spill_dir())
                     : std::string{}),
      seen_ht_(&tracker_) {
  if (!union_all_) {
    in_mem_seen_ = std::make_unique<TupleDataCollection>(layout_, &tracker_);
  }
}

RecursiveUnionSource::~RecursiveUnionSource() {
  Close();
}

Status RecursiveUnionSource::StartAnchorExecutor() {
  if (anchor_plan_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RecursiveUnionSource: missing anchor plan");
  }

  next_working_table_ = std::make_shared<WorkingTableState>(
      output_types_, exec_ctx_, telemetry_, plan_node_, &tracker_);
  spill_emit_start_row_ = 0;

  const bool collect_tel = (telemetry_ != nullptr);
  auto exec_res = PipelineBuilder::BuildExecutor(*anchor_plan_, txn_, catalog_,
                                                 collect_tel, exec_ctx_);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  active_exec_ = std::move(exec_res).value();
  return active_exec_->ExecuteDependencies();
}

Status RecursiveUnionSource::StartRecursiveExecutor() {
  if (recursive_plan_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RecursiveUnionSource: missing recursive plan");
  }
  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  next_working_table_ = std::make_shared<WorkingTableState>(
      output_types_, exec_ctx_, telemetry_, plan_node_, &tracker_);
  spill_emit_start_row_ = 0;

  const bool collect_tel = (telemetry_ != nullptr);
  auto exec_res = PipelineBuilder::BuildExecutor(
      *recursive_plan_, txn_, catalog_, collect_tel, exec_ctx_);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  active_exec_ = std::move(exec_res).value();
  return active_exec_->ExecuteDependencies();
}

Status RecursiveUnionSource::SpillSeenSetToDisk() {
  if (seen_spilled_) {
    return Status::Ok();
  }

  const SpillCompressionCodec compress = SpillCompressionForExec(exec_ctx_);
  SpillEngine* engine = SpillEngineForExec(exec_ctx_);
  // CRITICAL INVARIANT: `seen_partitions_` and `cand_partitions_` MUST each
  // own a strictly separate `SpillBackingFile` (`shared_file = nullptr`).
  // `seen_partitions_` persists for the entire lifetime of the recursive union,
  // whereas `cand_partitions_` is reset and re-initialized with a brand-new
  // `SpillBackingFile` at the end of every `DedupSpilledIteration()` so
  // iteration `t`'s discarded duplicate candidates unlink immediately before
  // iteration `t + 1`.
  seen_partitions_.Init(kNumPartitions, spill_dir_, "rec_seen", compress,
                        engine, &spill_scratch_pool_);
  cand_partitions_.Init(kNumPartitions, spill_dir_, "rec_cand", compress,
                        engine, &spill_scratch_pool_);

  const uint64_t seen_rows =
      (in_mem_seen_ != nullptr) ? in_mem_seen_->RowCount() : 0;
  const uint64_t seed0 = RecursiveHashSeed(0);

  for (uint64_t id = 0; id < seen_rows; ++id) {
    if ((id & 1023u) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const uint8_t* row_ptr = in_mem_seen_->RowPtr(id);
    const uint64_t h = layout_.HashCompactRow(row_ptr, seed0, &jsonb_scratch_);
    const size_t p = RecursivePartitionOfHash(h);

    if (Status st = layout_.SerializeRow(row_ptr, &serialize_buf_); !st.ok()) {
      return st;
    }
    if (Status st = seen_partitions_.AppendRecord(p, serialize_buf_);
        !st.ok()) {
      return st;
    }
  }

  if (Status st = seen_partitions_.FlushAllAndRecord(&tracker_); !st.ok()) {
    return st;
  }
  seen_partitions_.ReleaseWriteBuffers();

  // Drop in-memory hash table & seen tuples immediately.
  seen_ht_.Reset();
  if (in_mem_seen_ != nullptr) {
    in_mem_seen_->Reset();
    in_mem_seen_.reset();
  }

  // Rows `[0 .. spill_emit_start_row_)` were ALREADY streamed to the consumer
  // earlier in this iteration; end-of-iteration spilled dedup will emit ONLY
  // newly discovered rows starting at `spill_emit_start_row_`.
  spill_emit_start_row_ =
      (next_working_table_ != nullptr) ? next_working_table_->total_rows : 0;
  seen_spilled_ = true;
  ReportTelemetry();
  return Status::Ok();
}

Status RecursiveUnionSource::ProcessChunkUnionDistinct(
    const DataChunk& in_chunk, DataChunk* out_chunk) {
  const size_t n = in_chunk.size();
  const uint64_t seed0 = RecursiveHashSeed(0);

  if (seen_spilled_) {
    // Spilled mode: partition all incoming candidate rows into
    // `cand_partitions_[0..15]`; novelty verification & emission happen once
    // the current iteration finishes.
    for (size_t r = 0; r < n; ++r) {
      const uint64_t h =
          layout_.HashChunkRow(in_chunk, r, seed0, &jsonb_scratch_);
      const size_t p = RecursivePartitionOfHash(h);
      if (Status st = layout_.SerializeChunkRow(in_chunk, r, &serialize_buf_);
          !st.ok()) {
        return st;
      }
      if (Status st = cand_partitions_.AppendRecord(p, serialize_buf_);
          !st.ok()) {
        return st;
      }
    }
    out_chunk->SetCardinality(0);
    return Status::Ok();
  }

  // In-memory fast path: deduplicate row-by-row against `in_mem_seen_` +
  // `seen_ht_`, collecting surviving rows to stream immediately.
  std::vector<uint64_t> newly_inserted_seen_ids;
  newly_inserted_seen_ids.reserve(n);

  for (size_t r = 0; r < n; ++r) {
    if (!seen_spilled_ && !spill_dir_.empty() && in_mem_seen_->RowCount() > 0 &&
        tracker_.ShouldSpill(seen_ht_.NextGrowthBytes())) {
      // Flush any rows accepted earlier in THIS chunk into `out_chunk` before
      // dropping `in_mem_seen_`, then spill `in_mem_seen_` to disk and route
      // the remaining rows `[r .. n)` into `cand_partitions_`.
      if (!newly_inserted_seen_ids.empty()) {
        in_mem_seen_->GatherToChunk(newly_inserted_seen_ids, 0,
                                    layout_.column_count(), out_chunk);
        newly_inserted_seen_ids.clear();
      } else {
        out_chunk->SetCardinality(0);
      }

      if (Status st = SpillSeenSetToDisk(); !st.ok()) {
        return st;
      }

      for (size_t rem = r; rem < n; ++rem) {
        const uint64_t h =
            layout_.HashChunkRow(in_chunk, rem, seed0, &jsonb_scratch_);
        const size_t p = RecursivePartitionOfHash(h);
        if (Status st =
                layout_.SerializeChunkRow(in_chunk, rem, &serialize_buf_);
            !st.ok()) {
          return st;
        }
        if (Status st = cand_partitions_.AppendRecord(p, serialize_buf_);
            !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }

    const uint64_t h =
        layout_.HashChunkRow(in_chunk, r, seed0, &jsonb_scratch_);
    const uint64_t* existing = seen_ht_.Find(h, [&](uint64_t row_id) {
      return layout_.EqualCompactRowToChunk(in_mem_seen_->RowPtr(row_id),
                                            in_chunk, r);
    });
    if (existing != nullptr) {
      continue;
    }

    const uint64_t new_id = in_mem_seen_->AppendRow(in_chunk, r);
    (void)seen_ht_.InsertUnique(h, new_id);
    if (Status st = next_working_table_->AppendChunkRow(in_chunk, r);
        !st.ok()) {
      return st;
    }
    newly_inserted_seen_ids.push_back(new_id);
  }

  if (!newly_inserted_seen_ids.empty()) {
    in_mem_seen_->GatherToChunk(newly_inserted_seen_ids, 0,
                                layout_.column_count(), out_chunk);
  } else {
    out_chunk->SetCardinality(0);
  }
  return Status::Ok();
}

Status RecursiveUnionSource::DedupPartitionRecursive(
    const SpillPartitionHandle* seen_handle,
    const SpillPartitionHandle& cand_handle, size_t root_seen_part_idx,
    uint32_t depth) {
  if (cand_handle.Empty()) {
    return Status::Ok();
  }

  const bool has_seen =
      (seen_handle != nullptr)
          ? !seen_handle->Empty()
          : (seen_partitions_.RecordCount(root_seen_part_idx) > 0);
  auto open_seen_reader = [&]() -> SpillPartitionHandle::Reader {
    return (seen_handle != nullptr)
               ? seen_handle->NewReader(&spill_scratch_pool_)
               : seen_partitions_.NewPartitionReader(root_seen_part_idx,
                                                     &spill_scratch_pool_);
  };

  const uint64_t seed = RecursiveHashSeed(depth);
  TupleDataCollection local_seen(layout_, &tracker_);
  LinearProbingHashTable local_ht(&tracker_);
  bool need_repartition = false;

  // 1. Load `seen` into `local_seen` + `local_ht`, checking `work_mem`
  //    before exceeding budget so skewed partitions re-partition recursively.
  if (has_seen) {
    SpillPartitionHandle::Reader reader = open_seen_reader();
    if (!reader.status().ok()) {
      return reader.status();
    }
    size_t loaded = 0;
    while (reader.Valid()) {
      if ((loaded & 1023u) == 0 && exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      if (depth < kMaxPartitionDepth && local_seen.RowCount() > 1 &&
          tracker_.ShouldSpill(local_ht.NextGrowthBytes())) {
        need_repartition = true;
        break;
      }

      auto id_res = local_seen.AppendSerializedRow(reader.Payload());
      if (!id_res.ok()) {
        return id_res.status();
      }
      const uint64_t id = id_res.value();
      const uint64_t h =
          layout_.HashCompactRow(local_seen.RowPtr(id), seed, &jsonb_scratch_);
      (void)local_ht.InsertUnique(h, id);

      ++loaded;
      reader.Next();
    }
    if (!reader.status().ok()) {
      return reader.status();
    }
  }

  if (need_repartition) {
    local_ht.Reset();
    local_seen.Reset();

    const uint32_t next_depth = depth + 1;
    const uint64_t next_seed = RecursiveHashSeed(next_depth);

    const SpillCompressionCodec compress = SpillCompressionForExec(exec_ctx_);
    SpillEngine* engine = SpillEngineForExec(exec_ctx_);
    // Share ONE local `SpillBackingFile` across `sub_seen` and `sub_cand`
    // (1 OS fd instead of 32 fds), then flush, release write buffers, extract
    // handles, and `.Reset()` BOTH writers strictly BEFORE recursing so write
    // buffers do not accumulate across recursion depths.
    auto sub_backing = std::make_shared<SpillBackingFile>(
        spill_dir_, fmt::format("rec_sub_d{}", next_depth), engine);
    PartitionedSpillWriter sub_seen;
    PartitionedSpillWriter sub_cand;
    sub_seen.Init(kNumPartitions, spill_dir_,
                  fmt::format("rec_subseen_d{}", next_depth), compress, engine,
                  &spill_scratch_pool_, sub_backing);
    sub_cand.Init(kNumPartitions, spill_dir_,
                  fmt::format("rec_subcand_d{}", next_depth), compress, engine,
                  &spill_scratch_pool_, sub_backing);
    sub_backing.reset();

    RowLayout::RowBuffer row_buf;

    // Re-partition `seen` into `sub_seen[0..15]`.
    if (has_seen) {
      SpillPartitionHandle::Reader sr = open_seen_reader();
      if (!sr.status().ok()) {
        return sr.status();
      }
      while (sr.Valid()) {
        if (Status st = layout_.DeserializeRowToBuffer(sr.Payload(), &row_buf);
            !st.ok()) {
          return st;
        }
        const uint64_t h =
            layout_.HashCompactRow(row_buf.Data(), next_seed, &jsonb_scratch_);
        const size_t s = RecursivePartitionOfHash(h);
        if (Status st = sub_seen.AppendRecord(s, sr.Payload()); !st.ok()) {
          return st;
        }
        sr.Next();
      }
      if (!sr.status().ok()) {
        return sr.status();
      }
    }

    // Re-partition `cand_handle` into `sub_cand[0..15]`.
    {
      SpillPartitionHandle::Reader cr =
          cand_handle.NewReader(&spill_scratch_pool_);
      if (!cr.status().ok()) {
        return cr.status();
      }
      while (cr.Valid()) {
        if (Status st = layout_.DeserializeRowToBuffer(cr.Payload(), &row_buf);
            !st.ok()) {
          return st;
        }
        const uint64_t h =
            layout_.HashCompactRow(row_buf.Data(), next_seed, &jsonb_scratch_);
        const size_t s = RecursivePartitionOfHash(h);
        if (Status st = sub_cand.AppendRecord(s, cr.Payload()); !st.ok()) {
          return st;
        }
        cr.Next();
      }
      if (!cr.status().ok()) {
        return cr.status();
      }
    }

    std::vector<SpillPartitionHandle> sub_seen_handles(kNumPartitions);
    std::vector<SpillPartitionHandle> sub_cand_handles(kNumPartitions);
    for (size_t s = 0; s < kNumPartitions; ++s) {
      if (sub_cand.RecordCount(s) == 0) {
        continue;
      }
      if (sub_seen.RecordCount(s) > 0) {
        if (Status st = sub_seen.FlushPartitionAndRecord(s, &tracker_);
            !st.ok()) {
          return st;
        }
      }
      if (Status st = sub_cand.FlushPartitionAndRecord(s, &tracker_);
          !st.ok()) {
        return st;
      }
      sub_seen_handles[s] = sub_seen.TakePartition(s);
      sub_cand_handles[s] = sub_cand.TakePartition(s);
    }
    sub_seen.ReleaseWriteBuffers();
    sub_cand.ReleaseWriteBuffers();
    sub_seen.Reset();
    sub_cand.Reset();

    for (size_t s = 0; s < kNumPartitions; ++s) {
      if (sub_cand_handles[s].Empty()) {
        continue;
      }
      if (Status st =
              DedupPartitionRecursive(&sub_seen_handles[s], sub_cand_handles[s],
                                      root_seen_part_idx, next_depth);
          !st.ok()) {
        return st;
      }
      sub_seen_handles[s].Reset();
      sub_cand_handles[s].Reset();
    }
    return Status::Ok();
  }

  // 2. Stream `cand_handle`: probe `local_ht`, insert novel rows into
  //    `local_ht` (deduping intra-iteration duplicates), persist them into
  //    `seen_partitions_[root_seen_part_idx]`, and append to
  //    `next_working_table_`.
  RowLayout::RowBuffer cand_buf;
  SpillPartitionHandle::Reader cand_reader =
      cand_handle.NewReader(&spill_scratch_pool_);
  if (!cand_reader.status().ok()) {
    return cand_reader.status();
  }
  size_t probed = 0;

  while (cand_reader.Valid()) {
    if ((probed & 1023u) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const std::string_view rec = cand_reader.Payload();
    if (Status st = layout_.DeserializeRowToBuffer(rec, &cand_buf); !st.ok()) {
      return st;
    }

    const uint64_t h =
        layout_.HashCompactRow(cand_buf.Data(), seed, &jsonb_scratch_);
    const uint64_t* found = local_ht.Find(h, [&](uint64_t row_id) {
      return layout_.EqualCompactRows(local_seen.RowPtr(row_id),
                                      cand_buf.Data());
    });

    if (found == nullptr) {
      auto new_id_res = local_seen.AppendSerializedRow(rec);
      if (!new_id_res.ok()) {
        return new_id_res.status();
      }
      (void)local_ht.InsertUnique(h, new_id_res.value());

      if (Status st = seen_partitions_.AppendRecord(root_seen_part_idx, rec);
          !st.ok()) {
        return st;
      }
      if (Status st = next_working_table_->AppendSerializedRow(rec); !st.ok()) {
        return st;
      }
    }

    ++probed;
    cand_reader.Next();
  }

  if (!cand_reader.status().ok()) {
    return cand_reader.status();
  }
  return Status::Ok();
}

Status RecursiveUnionSource::DedupSpilledIteration() {
  const SpillCompressionCodec compress = SpillCompressionForExec(exec_ctx_);
  SpillEngine* engine = SpillEngineForExec(exec_ctx_);

  // Flush candidate buffers and extract handles, then immediately reset
  // `cand_partitions_` so iteration `t`'s candidate `SpillBackingFile` unlinks
  // as soon as all candidate handles finish below (never retained by
  // `seen_partitions_`).
  if (Status st = cand_partitions_.FlushAll(); !st.ok()) {
    return st;
  }
  cand_partitions_.ReleaseWriteBuffers();

  std::vector<SpillPartitionHandle> cand_handles(kNumPartitions);
  for (size_t p = 0; p < kNumPartitions; ++p) {
    cand_handles[p] = cand_partitions_.TakePartition(p);
  }
  cand_partitions_.Reset();

  for (size_t p = 0; p < kNumPartitions; ++p) {
    if (cand_handles[p].Empty()) {
      continue;
    }

    if (seen_partitions_.RecordCount(p) > 0) {
      if (Status st = seen_partitions_.FlushPartition(p); !st.ok()) {
        return st;
      }
    }

    if (Status st = DedupPartitionRecursive(
            /*seen_handle=*/nullptr, cand_handles[p],
            /*root_seen_part_idx=*/p, /*depth=*/0);
        !st.ok()) {
      return st;
    }

    // Drop consumed candidate handle immediately so its backing file unlinks
    // as soon as the final partition finishes.
    cand_handles[p].Reset();

    // Flush newly appended records in `seen_partitions_` slot `p` and
    // idempotently record ONLY the flushed byte delta onto `tracker_`.
    if (seen_partitions_.RecordCount(p) > 0) {
      if (Status st = seen_partitions_.FlushPartitionAndRecord(p, &tracker_);
          !st.ok()) {
        return st;
      }
    }
  }

  // Reclaim write scratch on `seen_partitions_` and initialize a fresh,
  // strictly separate `SpillBackingFile` for iteration `t + 1`'s candidates.
  seen_partitions_.ReleaseWriteBuffers();
  cand_partitions_.Init(kNumPartitions, spill_dir_, "rec_cand", compress,
                        engine, &spill_scratch_pool_);

  ReportTelemetry();
  return Status::Ok();
}

Status RecursiveUnionSource::FinishIterationAndAdvance() {
  // Always close the finished sub-executor and drop the dead `working_table_`
  // BEFORE loading any spilled `seen_partitions_[p]` into RAM so old frontier
  // memory does not compete with dedup hash tables under tight `work_mem`.
  if (active_exec_ != nullptr) {
    active_exec_->CloseStream();
    active_exec_.reset();
  }
  if (working_table_ != nullptr) {
    working_table_->Cleanup();
    working_table_.reset();
  }
  if (exec_ctx_ != nullptr && exec_ctx_->state.work_table_registry != nullptr) {
    exec_ctx_->state.work_table_registry->erase(cte_id_);
  }

  if (seen_spilled_) {
    if (Status st = DedupSpilledIteration(); !st.ok()) {
      return st;
    }
    if (Status st = next_working_table_->FinalizeForRead(); !st.ok()) {
      return st;
    }

    if (next_working_table_->total_rows > spill_emit_start_row_) {
      emit_cursor_ = spill_emit_start_row_;
      emit_spill_reader_.reset();
      if (next_working_table_->spilled) {
        emit_spill_reader_.emplace(next_working_table_->spill_file.NewReader());
        if (!emit_spill_reader_->status().ok()) {
          return emit_spill_reader_->status();
        }
        for (uint64_t skip = 0;
             skip < spill_emit_start_row_ && emit_spill_reader_->Valid();
             ++skip) {
          emit_spill_reader_->Next();
        }
        if (!emit_spill_reader_->status().ok()) {
          return emit_spill_reader_->status();
        }
      }
      phase_ = Phase::EMIT_SPILLED_NEW;
      return Status::Ok();
    }

    // No newly discovered rows in spilled dedup: check whether any pre-spill
    // rows existed in `next_working_table_`.
    if (next_working_table_->total_rows == 0) {
      phase_ = Phase::DONE;
      return Status::Ok();
    }

    working_table_ = std::move(next_working_table_);
    (*exec_ctx_->state.work_table_registry)[cte_id_] = working_table_;
    phase_ = Phase::RECURSIVE_ITER;
    return Status::Ok();
  }

  if (Status st = next_working_table_->FinalizeForRead(); !st.ok()) {
    return st;
  }
  if (next_working_table_->total_rows == 0) {
    phase_ = Phase::DONE;
    return Status::Ok();
  }

  working_table_ = std::move(next_working_table_);
  (*exec_ctx_->state.work_table_registry)[cte_id_] = working_table_;
  phase_ = Phase::RECURSIVE_ITER;
  return Status::Ok();
}

Result<SourceResult> RecursiveUnionSource::GetData(DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RecursiveUnionSource::GetData received null output");
  }

  if (closed_ || phase_ == Phase::DONE) {
    output->Reset();
    return SourceResult::FINISHED;
  }

  if (exec_ctx_ == nullptr || exec_ctx_->state.work_table_registry == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RecursiveUnionSource: missing ExecContext work_table_registry");
  }

  while (true) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      Close();
      return st;
    }

    if (phase_ == Phase::DONE) {
      Close();
      output->Reset();
      return SourceResult::FINISHED;
    }

    if (phase_ == Phase::EMIT_SPILLED_NEW) {
      output->Initialize(output_types_, kStandardVectorSize);

      if (emit_cursor_ >= next_working_table_->total_rows) {
        emit_spill_reader_.reset();
        if (next_working_table_->total_rows == 0) {
          phase_ = Phase::DONE;
          continue;
        }
        working_table_ = std::move(next_working_table_);
        (*exec_ctx_->state.work_table_registry)[cte_id_] = working_table_;
        phase_ = Phase::RECURSIVE_ITER;
        continue;
      }

      if (!next_working_table_->spilled) {
        const size_t take = static_cast<size_t>(
            std::min<uint64_t>(kStandardVectorSize,
                               next_working_table_->total_rows - emit_cursor_));
        next_working_table_->in_mem_tuples->GatherRangeToChunk(
            emit_cursor_, take, 0, layout_.column_count(), output);
        emit_cursor_ += take;
        if (exec_ctx_->state.workload_budget != nullptr) {
          exec_ctx_->state.workload_budget->OnBatchCheckpoint(
              take, /*spilled_now=*/false, &budget_last_clock_ns_,
              &budget_chunk_counter_);
        }
        return SourceResult::HAVE_MORE_OUTPUT;
      }

      const size_t ncols = output_types_.size();
      size_t produced = 0;
      while (produced < kStandardVectorSize && emit_spill_reader_.has_value() &&
             emit_spill_reader_->Valid()) {
        if (Status st = layout_.DeserializeRowToChunk(
                emit_spill_reader_->Payload(), 0, ncols, output, produced);
            !st.ok()) {
          Close();
          return st;
        }
        ++produced;
        ++emit_cursor_;
        emit_spill_reader_->Next();
      }
      if (emit_spill_reader_.has_value() &&
          !emit_spill_reader_->status().ok()) {
        Status err = emit_spill_reader_->status();
        Close();
        return err;
      }

      output->SetCardinality(produced);
      if (produced > 0) {
        if (exec_ctx_->state.workload_budget != nullptr) {
          exec_ctx_->state.workload_budget->OnBatchCheckpoint(
              produced, /*spilled_now=*/false, &budget_last_clock_ns_,
              &budget_chunk_counter_);
        }
        return SourceResult::HAVE_MORE_OUTPUT;
      }
      emit_cursor_ = next_working_table_->total_rows;
      continue;
    }

    // `Phase::ANCHOR` or `Phase::RECURSIVE_ITER`: start sub-executor lazily if
    // not yet running.
    if (active_exec_ == nullptr) {
      Status start_st = (phase_ == Phase::ANCHOR) ? StartAnchorExecutor()
                                                  : StartRecursiveExecutor();
      if (!start_st.ok()) {
        Close();
        return start_st;
      }
    }

    auto pull_res = active_exec_->PullNextChunk(&scratch_chunk_);
    if (!pull_res.ok()) {
      Close();
      return pull_res.status();
    }

    if (pull_res.value() == SourceResult::FINISHED) {
      if (Status adv_st = FinishIterationAndAdvance(); !adv_st.ok()) {
        Close();
        return adv_st;
      }
      continue;
    }

    if (scratch_chunk_.size() == 0) {
      continue;
    }

    if (union_all_) {
      // `UNION ALL`: buffer chunk into `next_working_table_` and stream it
      // immediately to the consumer without waiting for iteration completion.
      if (Status st = next_working_table_->AppendChunk(scratch_chunk_);
          !st.ok()) {
        Close();
        return st;
      }
      *output = std::move(scratch_chunk_);
      if (exec_ctx_->state.workload_budget != nullptr) {
        exec_ctx_->state.workload_budget->OnBatchCheckpoint(
            output->size(), /*spilled_now=*/false, &budget_last_clock_ns_,
            &budget_chunk_counter_);
      }
      return SourceResult::HAVE_MORE_OUTPUT;
    }

    // `UNION` (distinct): deduplicate against global seen set.
    output->Initialize(output_types_, kStandardVectorSize);
    if (Status st = ProcessChunkUnionDistinct(scratch_chunk_, output);
        !st.ok()) {
      Close();
      return st;
    }
    if (exec_ctx_->state.workload_budget != nullptr) {
      exec_ctx_->state.workload_budget->OnBatchCheckpoint(
          scratch_chunk_.size(), /*spilled_now=*/false, &budget_last_clock_ns_,
          &budget_chunk_counter_);
    }
    if (output->size() > 0) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }
}

void RecursiveUnionSource::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry_, plan_node_, tracker_,
                       &reported_spilled_bytes_, &reported_spill_runs_,
                       &reported_spilled_uncompressed_bytes_);
}

void RecursiveUnionSource::Close() noexcept {
  if (closed_) {
    return;
  }

  if (active_exec_ != nullptr) {
    active_exec_->CloseStream();
    active_exec_.reset();
  }
  emit_spill_reader_.reset();

  if (working_table_ != nullptr) {
    working_table_->Cleanup();
    working_table_.reset();
  }
  if (next_working_table_ != nullptr) {
    next_working_table_->Cleanup();
    next_working_table_.reset();
  }
  if (exec_ctx_ != nullptr && exec_ctx_->state.work_table_registry != nullptr) {
    exec_ctx_->state.work_table_registry->erase(cte_id_);
  }

  seen_ht_.Reset();
  if (in_mem_seen_ != nullptr) {
    in_mem_seen_->Reset();
    in_mem_seen_.reset();
  }
  seen_partitions_.Reset();
  cand_partitions_.Reset();

  ReportTelemetry();
  closed_ = true;
}

}  // namespace rocksql
