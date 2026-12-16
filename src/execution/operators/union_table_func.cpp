// =============================================================================
// execution/operators/union_table_func.cpp — UNION & Table-Function Operators
// =============================================================================
//
// Implements:
//   - `PhysicalTableFuncSource`: Generic `TableFunction` driver.
//   - `UnionState` / `UnionSink` / `UnionSource`: Memory-tracked, spillable
//     `UNION ALL` materialization pipeline breaker backed by compact columnar
//     `TupleDataCollection`s and framed `SpillStream` (`LZ4`/`Zstd`).
//     - Each DAG branch `bi` writes lock-free into its own `branches[bi]`
//       buffer sharing a single `SpillableStageGroup`.
//     - Parallel workers combine deterministically in `worker_id` order
//       (`0 .. W-1`), seamlessly spilling if any worker or combined bytes
//       exceed `work_mem`.
//     - `UnionSource` emits rows in exact deterministic branch order
//       (`0 .. B-1`) via vectorized `GatherColumns` (in-memory) or
//       `SpillStream::Reader` (spilled), with lock-free parallel range
//       slicing whenever all branches stay resident.
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/spill_telemetry.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

namespace {

constexpr size_t kUnionCancelCheckStride = 1024;

// Gathers `[start_row .. start_row + count)` from `tuples` into `dst` starting
// at `dst_row_offset` without resetting `dst`.
void GatherContiguousRows(const TupleDataCollection& tuples, uint64_t start_row,
                          size_t count, size_t ncols, DataChunk* dst,
                          size_t dst_row_offset) {
  std::array<uint64_t, kStandardVectorSize> row_ids;
  size_t remaining = count;
  uint64_t cur_src = start_row;
  size_t cur_dst = dst_row_offset;

  while (remaining > 0) {
    const size_t step = std::min(remaining, row_ids.size());
    for (size_t i = 0; i < step; ++i) {
      row_ids[i] = cur_src + static_cast<uint64_t>(i);
    }
    tuples.GatherColumns(std::span<const uint64_t>(row_ids.data(), step), 0,
                         ncols, dst, cur_dst, 0);
    cur_src += static_cast<uint64_t>(step);
    cur_dst += step;
    remaining -= step;
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// PhysicalTableFuncSource (Generic TableFunction Driver)
// -----------------------------------------------------------------------------

PhysicalTableFuncSource::PhysicalTableFuncSource(
    const TableFunction* func, std::vector<std::unique_ptr<PhysicalExpr>> args,
    std::shared_ptr<const TableFuncBindData> bind_data,
    std::vector<LogicalType> output_types, const ExecContext* exec_ctx,
    std::vector<uint8_t> projected_columns,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node, bool with_ordinality)
    : tracker_(MakeOperatorPool(
          exec_ctx,
          (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes : 0u,
          /*is_spillable=*/false)),
      func_(func),
      args_(std::move(args)),
      bind_data_(std::move(bind_data)),
      output_types_(std::move(output_types)),
      projected_columns_(std::move(projected_columns)),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node),
      with_ordinality_(with_ordinality) {
  // Prepare a 1-row, 0-column dummy chunk used to evaluate scan-invariant
  // argument expressions (constants, `$n` parameters, pure scalar expressions)
  // once at execution startup.
  one_row_dummy_.Initialize(std::vector<LogicalType>{}, 1);
  one_row_dummy_.SetCardinality(1);
}

PhysicalTableFuncSource::~PhysicalTableFuncSource() noexcept {
  Close();
}

void PhysicalTableFuncSource::Close() noexcept {
  // Flush peak memory and custom EXPLAIN note BEFORE destroying `state_` and
  // releasing tracked reservations — `Pipeline::Execute()` and
  // `Pipeline::CloseStream()` invoke `Close()` while `PipelineExecutor` still
  // owns this source, strictly before `EXPLAIN (ANALYZE, BUFFERS)` reads
  // `PipelineTelemetryTable`.
  FlushTelemetryOnce();

  // Destroy `state_` explicitly while `tracker_` is guaranteed alive so any
  // `TrackedReservation` / `TrackedByteBuffer` owned by `state_` releases
  // cleanly back to `RootMemoryPool` on early `LIMIT` / cancellation / EOF.
  state_.reset();
}

void PhysicalTableFuncSource::FlushTelemetryOnce() noexcept {
  if (telemetry_flushed_) {
    return;
  }
  telemetry_flushed_ = true;

  if (telemetry_ == nullptr || plan_node_ == nullptr) {
    return;
  }

  const uint64_t peak = tracker_.PeakBytes();
  if (peak > 0u) {
    telemetry_->RecordMemoryStats(plan_node_, peak, /*spilled_bytes_delta=*/0,
                                  /*spill_runs_delta=*/0);
  }
  if (state_ != nullptr) {
    std::string note = state_->FormatTelemetry();
    if (!note.empty()) {
      telemetry_->SetCustomNote(plan_node_, std::move(note));
    }
  }
}

Result<SourceResult> PhysicalTableFuncSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalTableFuncSource::GetData called with null chunk");
  }
  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalTableFuncSource::GetData: column count mismatch");
  }
  if (func_ == nullptr || func_->init == nullptr || func_->scan == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalTableFuncSource::GetData: missing TableFunction descriptor "
        "or runtime hooks");
  }

  chunk->Reset();

  // If a prior `GetData()` call already failed during argument evaluation or
  // `TableFunction::init`, re-return the latched error immediately and NEVER
  // invoke `func_->scan` with an uninitialized/null `TableFuncState`.
  if (init_error_.has_value()) {
    return *init_error_;
  }

  if (!initialized_) {
    // Evaluate each bound argument expression once against the 1-row dummy
    // chunk and materialize its scalar `Value` for `TableFunction::init`.
    std::vector<Value> evaluated_args;
    evaluated_args.reserve(args_.size());

    for (const auto& arg : args_) {
      if (arg == nullptr) {
        init_error_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalTableFuncSource::GetData: null argument expression");
        return *init_error_;
      }

      Vector vec(arg->return_type, 1);
      if (Status st = ExpressionExecutor::Evaluate(*arg, one_row_dummy_, &vec,
                                                   exec_ctx_);
          !st.ok()) {
        init_error_ = std::move(st);
        return *init_error_;
      }
      evaluated_args.push_back(vec.GetValue(0));
    }

    FunctionContext fctx = (exec_ctx_ != nullptr)
                               ? exec_ctx_->AsFunctionContext()
                               : FunctionContext{};
    fctx.operator_pool = &tracker_;
    fctx.jsonpath_cache = &jsonpath_cache_;

    if (with_ordinality_) {
      if (output_types_.size() < 2u ||
          output_types_.back().id != TypeId::INT8) {
        init_error_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalTableFuncSource: WITH ORDINALITY requires trailing INT8 "
            "output column");
        return *init_error_;
      }

      const size_t base_cols = output_types_.size() - 1u;
      std::vector<LogicalType> base_types(output_types_.begin(),
                                          output_types_.begin() +
                                              static_cast<ptrdiff_t>(base_cols));
      if (!projected_columns_.empty() &&
          projected_columns_.size() >= base_cols) {
        fctx.projected_columns =
            std::span<const uint8_t>(projected_columns_.data(), base_cols);
      }

      inner_chunk_.Initialize(base_types, chunk->capacity());

      auto state_res =
          func_->init(*func_, evaluated_args, bind_data_.get(), base_types,
                      (exec_ctx_ != nullptr) ? &fctx : nullptr);
      if (!state_res.ok()) {
        init_error_ = state_res.status();
        FlushTelemetryOnce();
        return *init_error_;
      }
      if (state_res.value() == nullptr) {
        init_error_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalTableFuncSource::GetData: TableFunction::init returned "
            "null state");
        FlushTelemetryOnce();
        return *init_error_;
      }

      state_ = std::move(state_res.value());
      initialized_ = true;
    } else {
      fctx.projected_columns = projected_columns_;

      auto state_res =
          func_->init(*func_, evaluated_args, bind_data_.get(), output_types_,
                      (exec_ctx_ != nullptr) ? &fctx : nullptr);
      if (!state_res.ok()) {
        init_error_ = state_res.status();
        FlushTelemetryOnce();
        return *init_error_;
      }
      if (state_res.value() == nullptr) {
        init_error_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalTableFuncSource::GetData: TableFunction::init returned "
            "null state");
        FlushTelemetryOnce();
        return *init_error_;
      }

      state_ = std::move(state_res.value());
      initialized_ = true;
    }
  }

  if (with_ordinality_) {
    // Re-initialize `inner_chunk_` defensively if a caller passes a chunk
    // with a different capacity across `GetData()` calls.
    const size_t base_cols = output_types_.size() - 1u;
    if (inner_chunk_.capacity() != chunk->capacity()) {
      std::vector<LogicalType> base_types(
          output_types_.begin(),
          output_types_.begin() + static_cast<ptrdiff_t>(base_cols));
      inner_chunk_.Initialize(base_types, chunk->capacity());
    }

    // Scan the underlying `N` base columns into `inner_chunk_`, transfer
    // buffer ownership in O(1) via `std::swap`, and populate the trailing
    // 1-based `INT8` ordinality column.
    inner_chunk_.Reset();
    auto res = func_->scan(state_.get(), &inner_chunk_);
    if (!res.ok()) {
      FlushTelemetryOnce();
      return res.status();
    }
    if (!res.value()) {
      FlushTelemetryOnce();
      return SourceResult::FINISHED;
    }

    const size_t n_rows = inner_chunk_.size();
    for (size_t c = 0; c < base_cols; ++c) {
      std::swap(chunk->data(c), inner_chunk_.data(c));
    }

    Vector& ord_vec = chunk->data(base_cols);
    for (size_t r = 0; r < n_rows; ++r) {
      ord_vec.SetInt8(r, next_ordinality_++);
    }
    chunk->SetCardinality(n_rows);
  } else {
    auto res = func_->scan(state_.get(), chunk);
    if (!res.ok()) {
      FlushTelemetryOnce();
      return res.status();
    }

    if (!res.value()) {
      FlushTelemetryOnce();
      return SourceResult::FINISHED;
    }
  }

  if (chunk->size() > 0 && exec_ctx_ != nullptr &&
      exec_ctx_->state.workload_budget != nullptr) {
    exec_ctx_->state.workload_budget->OnBatchCheckpoint(
        chunk->size(), /*spilled_now=*/false, &budget_last_clock_ns_,
        &budget_chunk_counter_);
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

// -----------------------------------------------------------------------------
// UnionState
// -----------------------------------------------------------------------------

namespace {

[[nodiscard]] bool CanSpillUnionContext(const ExecContext* ctx) noexcept {
  if (ctx == nullptr) {
    return false;
  }
  const SpillEngine* engine = SpillEngineForExec(ctx);
  if (engine != nullptr && !engine->spill_dir().empty()) {
    return true;
  }
  return !ctx->config.spill_dir.empty();
}

}  // namespace

UnionState::BranchBuffer::BranchBuffer(
    std::vector<LogicalType> types, const ExecContext* ctx,
    std::shared_ptr<SpillableStageGroup> group)
    : tracker(MakeOperatorPool(
          ctx, CanSpillUnionContext(ctx) ? ctx->config.work_mem_bytes : 0u,
          CanSpillUnionContext(ctx) && ctx->config.work_mem_bytes > 0u,
          std::move(group))),
      spill_scratch_pool(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                          /*is_spillable=*/false)),
      layout(std::move(types)) {}

UnionState::BranchBuffer::~BranchBuffer() noexcept {
  Cleanup();
}

void UnionState::BranchBuffer::Cleanup() noexcept {
  in_mem_tuples.reset();
  spill_file.Reset();
  ser_buf.clear();
}

UnionState::UnionState(std::vector<LogicalType> types, const ExecContext* ctx,
                       detail::PipelineTelemetryTable* tel,
                       const PhysicalPlanNode* node)
    : output_types(std::move(types)),
      exec_ctx(ctx),
      telemetry(tel),
      plan_node(node) {
  if (ctx != nullptr && ctx->services.memory_pool != nullptr &&
      CanSpillUnionContext(ctx)) {
    stage_group =
        std::make_shared<SpillableStageGroup>(ctx->services.memory_pool);
  }
}

UnionState::~UnionState() noexcept {
  Cleanup();
}

void UnionState::InitBranches(uint32_t num_branches) {
  total_branches = (num_branches > 0) ? num_branches : 1u;
  use_branch_slots = true;
  branches.clear();
  branches.reserve(total_branches);
  for (uint32_t i = 0; i < total_branches; ++i) {
    branches.push_back(
        std::make_unique<BranchBuffer>(output_types, exec_ctx, stage_group));
  }
  completed_branches.store(0, std::memory_order_relaxed);
  finalized.store(false, std::memory_order_relaxed);
}

UnionState::BranchBuffer* UnionState::EnsureLegacyBranch() {
  if (legacy_branch == nullptr) {
    legacy_branch =
        std::make_unique<BranchBuffer>(output_types, exec_ctx, stage_group);
  }
  return legacy_branch.get();
}

bool UnionState::CanSpill() const noexcept {
  return CanSpillUnionContext(exec_ctx);
}

Status UnionState::SpillBranchToDisk(BranchBuffer* buf) {
  if (buf == nullptr || buf->spilled) {
    return Status::Ok();
  }

  std::string dir;
  SpillCompressionCodec codec = SpillCompressionCodec::LZ4;
  SpillEngine* engine = SpillEngineForExec(exec_ctx);
  if (exec_ctx != nullptr) {
    dir = (engine != nullptr && !engine->spill_dir().empty())
              ? engine->spill_dir()
              : exec_ctx->config.spill_dir;
    codec = exec_ctx->config.spill_compression;
  }

  if (dir.empty()) {
    return Status::Error(
        SqlState::OUT_OF_MEMORY,
        "UNION spill requested without configured spill directory");
  }

  buf->spill_file.Configure(std::move(dir), "union", codec, engine,
                            &buf->spill_scratch_pool);

  if (buf->in_mem_tuples != nullptr) {
    const uint64_t n = buf->in_mem_tuples->RowCount();
    for (uint64_t r = 0; r < n; ++r) {
      if ((r % kUnionCancelCheckStride) == 0 && exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          buf->Cleanup();
          return st;
        }
      }
      if (Status st = buf->layout.SerializeRow(buf->in_mem_tuples->RowPtr(r),
                                               &buf->ser_buf);
          !st.ok()) {
        buf->Cleanup();
        return st;
      }
      if (Status st = buf->spill_file.AppendRecord(buf->ser_buf); !st.ok()) {
        buf->Cleanup();
        return st;
      }
    }
    buf->in_mem_tuples.reset();
  }

  buf->spilled = true;
  return Status::Ok();
}

Status UnionState::AppendChunkToBranch(BranchBuffer* buf,
                                       const DataChunk& chunk) {
  if (buf == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UnionState::AppendChunkToBranch null branch buffer");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return Status::Ok();
  }

  if (buf->spilled) {
    for (size_t r = 0; r < row_count; ++r) {
      if (Status st = buf->layout.SerializeChunkRow(chunk, r, &buf->ser_buf);
          !st.ok()) {
        buf->Cleanup();
        return st;
      }
      if (Status st = buf->spill_file.AppendRecord(buf->ser_buf); !st.ok()) {
        buf->Cleanup();
        return st;
      }
    }
    buf->row_count += static_cast<uint64_t>(row_count);
    return Status::Ok();
  }

  // When spill storage is unavailable (e.g. minimal unit test without
  // `spill_dir`), enforce global `max_query_memory_bytes` before appending so
  // unbounded `UNION ALL` still fails cleanly with `53200 OUT_OF_MEMORY`.
  if (!CanSpill() && exec_ctx != nullptr &&
      exec_ctx->services.memory_pool != nullptr) {
    const uint64_t est = EstimateChunkSlicePayloadBytes(chunk, 0, row_count);
    if (est > 0) {
      if (!buf->tracker.TryReserveNonSpillable(est)) {
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "UNION materialization buffer exceeded max_query_memory_bytes");
      }
      buf->tracker.Release(est);
    }
  }

  if (buf->in_mem_tuples == nullptr) {
    buf->in_mem_tuples =
        std::make_unique<TupleDataCollection>(buf->layout, &buf->tracker);
  }

  buf->in_mem_tuples->AppendChunk(chunk);
  buf->row_count += static_cast<uint64_t>(row_count);

  if (CanSpill() && buf->tracker.ShouldSpill()) {
    if (Status st = SpillBranchToDisk(buf); !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

Status UnionState::FinalizeBranch(BranchBuffer* buf) {
  if (buf == nullptr) {
    return Status::Ok();
  }

  if (buf->spilled) {
    if (Status st = buf->spill_file.Flush(); !st.ok()) {
      buf->Cleanup();
      return st;
    }
    if (buf->spill_file.TotalDiskBytes() > 0) {
      buf->tracker.RecordSpill(buf->spill_file.TotalUncompressedBytes(),
                               buf->spill_file.TotalDiskBytes(), /*runs=*/1);
    }
  }

  ReportBranchTelemetry(buf);
  return Status::Ok();
}

void UnionState::ReportBranchTelemetry(BranchBuffer* buf) noexcept {
  if (buf == nullptr || telemetry == nullptr || plan_node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(tel_mu);
  const uint64_t peak = buf->tracker.PeakBytes();
  const uint64_t spilled_disk = buf->tracker.SpilledBytesDisk();
  const uint64_t spilled_raw = buf->tracker.SpilledBytesRaw();
  const uint32_t spill_runs = buf->tracker.SpillCount();

  if (peak > 0 || spilled_disk > 0 || spill_runs > 0) {
    telemetry->RecordMemoryStats(plan_node, peak, spilled_disk, spill_runs,
                                 spilled_raw);
  }
}

void UnionState::Cleanup() noexcept {
  if (legacy_branch != nullptr) {
    legacy_branch->Cleanup();
  }
  for (auto& br : branches) {
    if (br != nullptr) {
      br->Cleanup();
    }
  }
  closed = true;
}

bool UnionState::AnyBranchSpilled() const noexcept {
  if (!use_branch_slots) {
    return legacy_branch != nullptr && legacy_branch->spilled;
  }
  for (const auto& br : branches) {
    if (br != nullptr && br->spilled) {
      return true;
    }
  }
  return false;
}

// -----------------------------------------------------------------------------
// UnionSink & UnionSource
// -----------------------------------------------------------------------------

UnionSink::UnionSink(std::shared_ptr<UnionState> state, bool mark_finalized)
    : state_(std::move(state)),
      mark_finalized_(mark_finalized),
      use_branch_slot_(false) {}

UnionSink::UnionSink(std::shared_ptr<UnionState> state, uint32_t branch_idx,
                     uint32_t total_branches)
    : state_(std::move(state)),
      branch_idx_(branch_idx),
      total_branches_(total_branches),
      use_branch_slot_(true) {}

Result<UnionState::BranchBuffer*> UnionSink::TargetBranch() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UnionSink called with null UnionState");
  }
  if (use_branch_slot_) {
    if (branch_idx_ >= state_->branches.size() ||
        state_->branches[branch_idx_] == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "UnionSink: branch_idx out of bounds for UnionState");
    }
    return state_->branches[branch_idx_].get();
  }
  return state_->EnsureLegacyBranch();
}

Result<SinkResult> UnionSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UnionSink::Consume called with null state");
  }
  if (chunk.column_count() != state_->output_types.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UnionSink::Consume: chunk column count mismatch");
  }
  if (chunk.size() == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  auto target_res = TargetBranch();
  if (!target_res.ok()) {
    return target_res.status();
  }

  if (Status st = state_->AppendChunkToBranch(target_res.value(), chunk);
      !st.ok()) {
    return st;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status UnionSink::Finalize() {
  auto target_res = TargetBranch();
  if (!target_res.ok()) {
    return target_res.status();
  }

  if (Status st = state_->FinalizeBranch(target_res.value()); !st.ok()) {
    return st;
  }

  if (use_branch_slot_) {
    const uint32_t done =
        state_->completed_branches.fetch_add(1, std::memory_order_acq_rel) + 1;
    const uint32_t expected =
        (total_branches_ > 0) ? total_branches_ : state_->total_branches;
    if (done >= expected) {
      state_->finalized.store(true, std::memory_order_release);
    }
  } else if (mark_finalized_) {
    state_->finalized.store(true, std::memory_order_release);
  }

  return Status::Ok();
}

std::unique_ptr<PhysicalSink> UnionSink::CreateWorkerSink() const {
  std::shared_ptr<UnionState> local;
  if (state_ != nullptr) {
    local = std::make_shared<UnionState>(state_->output_types, state_->exec_ctx,
                                         /*tel=*/nullptr, /*node=*/nullptr);
    local->stage_group = state_->stage_group;
  } else {
    local = std::make_shared<UnionState>();
  }
  return std::make_unique<UnionSink>(std::move(local),
                                     /*mark_finalized=*/false);
}

Status UnionSink::CombineTypedWorkers(std::span<UnionSink*> worker_sinks) {
  if (state_ == nullptr) {
    return Status::Ok();
  }

  auto target_res = TargetBranch();
  if (!target_res.ok()) {
    return target_res.status();
  }
  UnionState::BranchBuffer* target = target_res.value();

  auto cleanup_workers = [&]() noexcept {
    for (UnionSink* w : worker_sinks) {
      if (w->state_ != nullptr) {
        w->state_->Cleanup();
      }
    }
  };

  if (state_->exec_ctx != nullptr) {
    if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
      cleanup_workers();
      target->Cleanup();
      return st;
    }
  }

  bool any_spilled = target->spilled;
  for (UnionSink* w : worker_sinks) {
    if (w->state_ != nullptr && w->state_->legacy_branch != nullptr) {
      if (w->state_->legacy_branch->spilled) {
        any_spilled = true;
      }
      if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
          w->state_->legacy_branch->tracker.PeakBytes() > 0) {
        std::lock_guard<std::mutex> lk(state_->tel_mu);
        state_->telemetry->RecordMemoryStats(
            state_->plan_node, w->state_->legacy_branch->tracker.PeakBytes(), 0,
            0);
      }
    }
  }

  // Helper streaming one worker's compact rows (in-memory or spilled) into
  // `target->spill_file` and releasing the worker immediately after.
  auto absorb_into_spill = [&](UnionState::BranchBuffer* src) -> Status {
    if (src == nullptr || src->row_count == 0) {
      return Status::Ok();
    }

    if (!target->spilled) {
      if (Status st = state_->SpillBranchToDisk(target); !st.ok()) {
        return st;
      }
    }

    if (src->spilled) {
      if (src->spill_file.RecordCount() > 0) {
        if (Status st = src->spill_file.Flush(); !st.ok()) {
          return st;
        }
        SpillStream::Reader reader = src->spill_file.NewReader();
        if (!reader.status().ok()) {
          return reader.status();
        }
        size_t seen = 0;
        while (reader.Valid()) {
          if ((seen % kUnionCancelCheckStride) == 0 &&
              state_->exec_ctx != nullptr) {
            if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          if (Status st = target->spill_file.AppendRecord(reader.Payload());
              !st.ok()) {
            return st;
          }
          ++target->row_count;
          ++seen;
          reader.Next();
        }
        if (!reader.status().ok()) {
          return reader.status();
        }
      }
    } else if (src->in_mem_tuples != nullptr) {
      const uint64_t lcount = src->in_mem_tuples->RowCount();
      for (uint64_t r = 0; r < lcount; ++r) {
        if ((r % kUnionCancelCheckStride) == 0 && state_->exec_ctx != nullptr) {
          if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        if (Status st = target->layout.SerializeRow(
                src->in_mem_tuples->RowPtr(r), &target->ser_buf);
            !st.ok()) {
          return st;
        }
        if (Status st = target->spill_file.AppendRecord(target->ser_buf);
            !st.ok()) {
          return st;
        }
        ++target->row_count;
      }
    }

    src->Cleanup();
    return Status::Ok();
  };

  if (any_spilled) {
    if (!target->spilled) {
      if (Status st = state_->SpillBranchToDisk(target); !st.ok()) {
        cleanup_workers();
        target->Cleanup();
        return st;
      }
    }
    for (UnionSink* w : worker_sinks) {
      UnionState::BranchBuffer* src =
          (w->state_ != nullptr) ? w->state_->legacy_branch.get() : nullptr;
      if (Status st = absorb_into_spill(src); !st.ok()) {
        cleanup_workers();
        target->Cleanup();
        return st;
      }
    }
    return Status::Ok();
  }

  // All workers stayed in-memory: merge compact rows in deterministic
  // `worker_id` order (`0 .. W-1`), transitioning seamlessly to spill if the
  // combined branch exceeds `work_mem`.
  for (UnionSink* w : worker_sinks) {
    UnionState::BranchBuffer* src =
        (w->state_ != nullptr) ? w->state_->legacy_branch.get() : nullptr;
    if (src == nullptr || src->row_count == 0) {
      continue;
    }

    if (target->spilled) {
      if (Status st = absorb_into_spill(src); !st.ok()) {
        cleanup_workers();
        target->Cleanup();
        return st;
      }
      continue;
    }

    if (src->in_mem_tuples != nullptr) {
      // When spill storage is disabled, verify the worker's footprint fits
      // inside `max_query_memory_bytes` before absorbing its rows into
      // `target` (safe because `target->tracker` uses `NON_SPILLABLE` bucket
      // whenever `!state_->CanSpill()`).
      if (!state_->CanSpill() && state_->exec_ctx != nullptr &&
          state_->exec_ctx->services.memory_pool != nullptr) {
        const uint64_t est = src->tracker.UsedBytes();
        if (est > 0) {
          if (!target->tracker.TryReserveNonSpillable(est)) {
            cleanup_workers();
            target->Cleanup();
            return Status::Error(
                SqlState::OUT_OF_MEMORY,
                "UNION materialization buffer exceeded max_query_memory_bytes");
          }
          target->tracker.Release(est);
        }
      }

      if (target->in_mem_tuples == nullptr) {
        target->in_mem_tuples = std::make_unique<TupleDataCollection>(
            target->layout, &target->tracker);
      }
      const uint64_t lcount = src->in_mem_tuples->RowCount();

      for (uint64_t r = 0; r < lcount; ++r) {
        if ((r % kUnionCancelCheckStride) == 0 && state_->exec_ctx != nullptr) {
          if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
            cleanup_workers();
            target->Cleanup();
            return st;
          }
        }

        if (target->spilled) {
          if (Status st = target->layout.SerializeRow(
                  src->in_mem_tuples->RowPtr(r), &target->ser_buf);
              !st.ok()) {
            cleanup_workers();
            target->Cleanup();
            return st;
          }
          if (Status st = target->spill_file.AppendRecord(target->ser_buf);
              !st.ok()) {
            cleanup_workers();
            target->Cleanup();
            return st;
          }
          ++target->row_count;
          continue;
        }

        (void)target->in_mem_tuples->AppendCompactRow(
            src->in_mem_tuples->RowPtr(r));
        ++target->row_count;

        if (state_->CanSpill() && target->tracker.ShouldSpill()) {
          if (Status st = state_->SpillBranchToDisk(target); !st.ok()) {
            cleanup_workers();
            target->Cleanup();
            return st;
          }
        }
      }
    }

    src->Cleanup();
  }

  return Status::Ok();
}

UnionSource::UnionSource(std::shared_ptr<UnionState> state,
                         std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

UnionSource::~UnionSource() noexcept {
  Close();
}

void UnionSource::Close() noexcept {
  spill_reader_.reset();
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

Result<SourceResult> UnionSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr || state_ == nullptr ||
      !state_->finalized.load(std::memory_order_acquire)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "UnionSource::GetData called with null chunk or unfinalized state");
  }

  if (state_->exec_ctx != nullptr) {
    if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
      Close();
      return st;
    }
  }

  chunk->Reset();
  const size_t ncols = output_types_.size();
  const size_t batch_cap =
      std::min<size_t>(kStandardVectorSize, chunk->capacity());
  if (batch_cap == 0) {
    Close();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "UnionSource::GetData called with zero-capacity chunk");
  }
  const size_t num_branches =
      state_->use_branch_slots ? state_->branches.size() : size_t{1};
  size_t out_idx = 0;

  while (branch_cursor_ < num_branches && out_idx < batch_cap) {
    UnionState::BranchBuffer* cur = state_->use_branch_slots
                                        ? state_->branches[branch_cursor_].get()
                                        : state_->legacy_branch.get();

    if (cur == nullptr || cur->row_count == 0) {
      spill_reader_.reset();
      ++branch_cursor_;
      cursor_ = 0;
      continue;
    }

    if (!cur->spilled) {
      if (cur->in_mem_tuples == nullptr ||
          cursor_ >= cur->in_mem_tuples->RowCount()) {
        ++branch_cursor_;
        cursor_ = 0;
        continue;
      }

      const size_t take = static_cast<size_t>(std::min<uint64_t>(
          batch_cap - out_idx, cur->in_mem_tuples->RowCount() - cursor_));
      GatherContiguousRows(*cur->in_mem_tuples, cursor_, take, ncols, chunk,
                           out_idx);
      out_idx += take;
      cursor_ += static_cast<uint64_t>(take);

      if (cursor_ >= cur->in_mem_tuples->RowCount()) {
        // Release each drained branch's memory promptly once fully emitted.
        cur->Cleanup();
        ++branch_cursor_;
        cursor_ = 0;
      }
      continue;
    }

    // Spilled branch path: stream deserialized records from `SpillStream`.
    if (!spill_reader_.has_value()) {
      spill_reader_.emplace(cur->spill_file.NewReader());
      if (!spill_reader_->status().ok()) {
        Status err = spill_reader_->status();
        Close();
        return err;
      }
    }

    while (out_idx < batch_cap && spill_reader_->Valid()) {
      if (Status st = cur->layout.DeserializeRowToChunk(
              spill_reader_->Payload(), 0, ncols, chunk, out_idx);
          !st.ok()) {
        Close();
        return st;
      }
      ++out_idx;
      ++cursor_;
      spill_reader_->Next();
    }

    if (!spill_reader_->status().ok()) {
      Status err = spill_reader_->status();
      Close();
      return err;
    }

    if (!spill_reader_->Valid()) {
      spill_reader_.reset();
      cur->Cleanup();
      ++branch_cursor_;
      cursor_ = 0;
    }
  }

  if (out_idx == 0) {
    Close();
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(out_idx);
  return SourceResult::HAVE_MORE_OUTPUT;
}

namespace {

struct UnionGlobalState final : public GlobalSourceState {
  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    return state == nullptr || total_rows == 0;
  }

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    if (state == nullptr || total_rows <= 1) {
      return 1;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(requested, total_rows));
  }

  std::shared_ptr<UnionState> state;
  std::vector<LogicalType> output_types;

  // Prefix sums of per-branch sizes when `state->use_branch_slots == true`.
  // `branch_offsets.size() == branches.size() + 1`, with
  // `branch_offsets.back() == total_rows`.
  std::vector<uint64_t> branch_offsets;
  uint64_t total_rows = 0;
  std::atomic<uint64_t> next_row{0};
};

class UnionWorkerSource final : public PhysicalSource {
 public:
  explicit UnionWorkerSource(std::shared_ptr<UnionGlobalState> global)
      : global_(std::move(global)) {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (chunk == nullptr || global_ == nullptr || global_->state == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "UnionWorkerSource::GetData null argument");
    }

    const size_t batch_cap =
        std::min<size_t>(kStandardVectorSize, chunk->capacity());
    if (batch_cap == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "UnionWorkerSource::GetData called with zero-capacity chunk");
    }

    const uint64_t total = global_->total_rows;
    const uint64_t start =
        global_->next_row.fetch_add(batch_cap, std::memory_order_relaxed);
    if (start >= total) {
      chunk->Reset();
      return SourceResult::FINISHED;
    }

    const uint64_t end = std::min<uint64_t>(start + batch_cap, total);
    const size_t count = static_cast<size_t>(end - start);
    const size_t ncols = global_->output_types.size();

    chunk->Reset();
    if (!global_->state->use_branch_slots) {
      const auto& tuples = *global_->state->legacy_branch->in_mem_tuples;
      GatherContiguousRows(tuples, start, count, ncols, chunk, 0);
    } else {
      // Locate starting branch via prefix offsets and gather linearly across
      // branch boundaries in deterministic `0 .. B-1` order.
      const auto& offsets = global_->branch_offsets;
      size_t bi = static_cast<size_t>(
          std::upper_bound(offsets.begin(), offsets.end(), start) -
          offsets.begin() - 1);
      uint64_t local_pos = start - offsets[bi];
      size_t copied = 0;

      while (copied < count && bi < global_->state->branches.size()) {
        const UnionState::BranchBuffer* br = global_->state->branches[bi].get();
        const uint64_t bcount = (br != nullptr && br->in_mem_tuples != nullptr)
                                    ? br->in_mem_tuples->RowCount()
                                    : 0;
        if (local_pos >= bcount) {
          ++bi;
          local_pos = 0;
          continue;
        }
        const size_t take = static_cast<size_t>(
            std::min<uint64_t>(count - copied, bcount - local_pos));
        GatherContiguousRows(*br->in_mem_tuples, local_pos, take, ncols, chunk,
                             copied);
        copied += take;
        local_pos += static_cast<uint64_t>(take);
      }
    }

    chunk->SetCardinality(count);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::shared_ptr<UnionGlobalState> global_;
};

}  // namespace

Result<std::shared_ptr<GlobalSourceState>> UnionSource::CreateGlobalSourceState(
    const ParallelSourceRequest& /*req*/) {
  if (state_ == nullptr || !state_->finalized.load(std::memory_order_acquire)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "UnionSource::CreateGlobalSourceState called with unfinalized state");
  }
  if (state_->AnyBranchSpilled()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "UnionSource::CreateGlobalSourceState cannot parallelize spilled "
        "UnionState");
  }

  auto gs = std::make_shared<UnionGlobalState>();
  gs->state = state_;
  gs->output_types = output_types_;

  if (state_->use_branch_slots) {
    gs->branch_offsets.reserve(state_->branches.size() + 1);
    uint64_t acc = 0;
    gs->branch_offsets.push_back(0);
    for (const auto& br : state_->branches) {
      acc += (br != nullptr) ? br->row_count : 0;
      gs->branch_offsets.push_back(acc);
    }
    gs->total_rows = acc;
  } else {
    gs->total_rows = (state_->legacy_branch != nullptr)
                         ? state_->legacy_branch->row_count
                         : 0;
  }

  return gs;
}

std::unique_ptr<PhysicalSource> UnionSource::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state,
    uint32_t /*worker_id*/) const {
  auto typed =
      std::static_pointer_cast<UnionGlobalState>(std::move(global_state));
  return std::make_unique<UnionWorkerSource>(std::move(typed));
}

}  // namespace rocksql
