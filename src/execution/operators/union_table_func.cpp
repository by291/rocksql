// =============================================================================
// execution/operators/union_table_func.cpp — UNION & Table-Function Operators
// =============================================================================

#include "execution/scan_operators.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// PhysicalTableFuncSource (`generate_series`)
// -----------------------------------------------------------------------------

PhysicalTableFuncSource::PhysicalTableFuncSource(
    std::string func_name, std::vector<std::unique_ptr<BoundExpr>> args,
    std::vector<LogicalType> output_types, const ExecContext* exec_ctx)
    : func_name_(std::move(func_name)),
      args_(std::move(args)),
      output_types_(std::move(output_types)),
      exec_ctx_(exec_ctx) {
  one_row_dummy_.Initialize(std::vector<LogicalType>{}, 1);
  one_row_dummy_.SetCardinality(1);
}

Result<SourceResult> PhysicalTableFuncSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalTableFuncSource::GetData called with null chunk");
  }
  if (chunk->column_count() != output_types_.size() ||
      output_types_.size() != 1) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalTableFuncSource::GetData: column count mismatch");
  }

  chunk->Reset();

  if (!initialized_) {
    initialized_ = true;
    if (func_name_ != "generate_series" || args_.size() < 2 ||
        args_.size() > 3) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "feature not supported: table function '" +
                               func_name_ + "'");
    }

    auto eval_int_arg = [&](const BoundExpr& expr, bool* out_null,
                            int64_t* out_val) -> Status {
      Vector vec(expr.return_type, 1);
      if (Status st = ExpressionExecutor::Evaluate(expr, one_row_dummy_, &vec,
                                                   exec_ctx_);
          !st.ok()) {
        return st;
      }
      if (vec.IsNull(0)) {
        *out_null = true;
        return Status::Ok();
      }
      *out_null = false;
      *out_val = (vec.type().id == TypeId::INT4)
                     ? static_cast<int64_t>(vec.GetInt4(0))
                     : vec.GetInt8(0);
      return Status::Ok();
    };

    bool start_null = false;
    bool stop_null = false;
    bool step_null = false;
    if (Status st = eval_int_arg(*args_[0], &start_null, &current_);
        !st.ok()) {
      return st;
    }
    if (Status st = eval_int_arg(*args_[1], &stop_null, &stop_); !st.ok()) {
      return st;
    }
    if (args_.size() == 3) {
      if (Status st = eval_int_arg(*args_[2], &step_null, &step_); !st.ok()) {
        return st;
      }
    } else {
      step_ = 1;
    }

    if (start_null || stop_null || step_null) {
      empty_ = true;
      return SourceResult::FINISHED;
    }
    if (step_ == 0) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "step size cannot equal zero");
    }
    if ((step_ > 0 && current_ > stop_) || (step_ < 0 && current_ < stop_)) {
      empty_ = true;
      return SourceResult::FINISHED;
    }
  }

  if (empty_) {
    return SourceResult::FINISHED;
  }

  size_t emitted = 0;
  const bool want_int4 = (output_types_[0].id == TypeId::INT4);
  while (emitted < kStandardVectorSize && !empty_) {
    if (want_int4) {
      chunk->data(0).SetInt4(emitted, static_cast<int32_t>(current_));
    } else {
      chunk->data(0).SetInt8(emitted, current_);
    }
    ++emitted;

    int64_t next = 0;
    if (__builtin_add_overflow(current_, step_, &next) ||
        (step_ > 0 && next > stop_) || (step_ < 0 && next < stop_)) {
      empty_ = true;
    } else {
      current_ = next;
    }
  }

  chunk->SetCardinality(emitted);
  return (emitted > 0) ? SourceResult::HAVE_MORE_OUTPUT
                       : SourceResult::FINISHED;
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

}  // namespace rocksql
