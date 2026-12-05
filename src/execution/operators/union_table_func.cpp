// =============================================================================
// execution/operators/union_table_func.cpp — UNION & Table-Function Operators
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// PhysicalTableFuncSource (Generic TableFunction Driver)
// -----------------------------------------------------------------------------

PhysicalTableFuncSource::PhysicalTableFuncSource(
    const TableFunction* func, std::vector<std::unique_ptr<BoundExpr>> args,
    std::shared_ptr<const TableFuncBindData> bind_data,
    std::vector<LogicalType> output_types, const ExecContext* exec_ctx)
    : func_(func),
      args_(std::move(args)),
      bind_data_(std::move(bind_data)),
      output_types_(std::move(output_types)),
      exec_ctx_(exec_ctx) {
  // Prepare a 1-row, 0-column dummy chunk used to evaluate scan-invariant
  // argument expressions (constants, `$n` parameters, pure scalar expressions)
  // once at execution startup.
  one_row_dummy_.Initialize(std::vector<LogicalType>{}, 1);
  one_row_dummy_.SetCardinality(1);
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

    auto state_res = func_->init(*func_, evaluated_args, bind_data_.get(),
                                 output_types_, exec_ctx_);
    if (!state_res.ok()) {
      init_error_ = state_res.status();
      return *init_error_;
    }
    if (state_res.value() == nullptr) {
      init_error_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalTableFuncSource::GetData: TableFunction::init returned "
          "null state");
      return *init_error_;
    }

    state_ = std::move(state_res.value());
    initialized_ = true;
  }

  return func_->scan(state_.get(), chunk);
}

// -----------------------------------------------------------------------------
// UnionSink & UnionSource
// -----------------------------------------------------------------------------

UnionSink::UnionSink(std::shared_ptr<UnionState> state, bool mark_finalized)
    : state_(std::move(state)), mark_finalized_(mark_finalized) {}

Result<SinkResult> UnionSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UnionSink::Consume called with null state");
  }
  if (chunk.column_count() != state_->output_types.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UnionSink::Consume: chunk column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  state_->rows.reserve(state_->rows.size() + row_count);
  for (size_t r = 0; r < row_count; ++r) {
    state_->rows.push_back(ExtractChunkRow(chunk, r, state_->output_types));
  }
  return SinkResult::NEED_MORE_INPUT;
}

Status UnionSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UnionSink::Finalize called with null state");
  }
  if (mark_finalized_) {
    state_->finalized = true;
  }
  return Status::Ok();
}

std::unique_ptr<PhysicalSink> UnionSink::CreateWorkerSink() const {
  auto local = std::make_shared<UnionState>();
  if (state_ != nullptr) {
    local->output_types = state_->output_types;
  }
  return std::make_unique<UnionSink>(std::move(local),
                                     /*mark_finalized=*/false);
}

Status UnionSink::CombineWorkerSinks(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) {
  if (state_ == nullptr || worker_sinks == nullptr) {
    return Status::Ok();
  }

  // Append worker buffers in deterministic `worker_id` order (`0 .. W-1`),
  // preserving `SupportsOrderedParallelCombine() == true`.
  size_t total_extra = 0;
  for (const auto& s : *worker_sinks) {
    if (const auto* w = dynamic_cast<const UnionSink*>(s.get())) {
      if (w->state_ != nullptr) {
        total_extra += w->state_->rows.size();
      }
    }
  }

  state_->rows.reserve(state_->rows.size() + total_extra);
  for (auto& s : *worker_sinks) {
    auto* w = dynamic_cast<UnionSink*>(s.get());
    if (w == nullptr || w->state_ == nullptr) {
      continue;
    }
    for (auto& row : w->state_->rows) {
      state_->rows.push_back(std::move(row));
    }
    w->state_->rows.clear();
  }
  return Status::Ok();
}

UnionSource::UnionSource(std::shared_ptr<UnionState> state,
                         std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Result<SourceResult> UnionSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UnionSource::GetData called with unfinalized state");
  }
  return EmitMaterializedRows(state_->rows, output_types_.size(), &cursor_,
                              chunk);
}

namespace {

struct UnionGlobalState final : public GlobalSourceState {
  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    return state == nullptr || state->rows.empty();
  }

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    if (state == nullptr || state->rows.size() <= 1) {
      return 1;
    }
    return static_cast<uint32_t>(
        std::min<uint64_t>(requested, state->rows.size()));
  }

  std::shared_ptr<UnionState> state;
  std::vector<LogicalType> output_types;
  std::atomic<size_t> next_row{0};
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

    const size_t total = global_->state->rows.size();
    const size_t start =
        global_->next_row.fetch_add(kStandardVectorSize,
                                    std::memory_order_relaxed);
    if (start >= total) {
      chunk->Reset();
      return SourceResult::FINISHED;
    }

    const size_t end = std::min(start + kStandardVectorSize, total);
    const size_t count = end - start;
    const size_t ncols = global_->output_types.size();

    chunk->Reset();
    for (size_t i = 0; i < count; ++i) {
      const auto& row = global_->state->rows[start + i];
      for (size_t c = 0; c < ncols; ++c) {
        chunk->data(c).SetValue(i, row[c]);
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
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "UnionSource::CreateGlobalSourceState called with unfinalized state");
  }
  auto gs = std::make_shared<UnionGlobalState>();
  gs->state = state_;
  gs->output_types = output_types_;
  return gs;
}

std::unique_ptr<PhysicalSource> UnionSource::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state,
    uint32_t /*worker_id*/) const {
  auto typed = std::static_pointer_cast<UnionGlobalState>(
      std::move(global_state));
  return std::make_unique<UnionWorkerSource>(std::move(typed));
}

}  // namespace rocksql
