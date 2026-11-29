// =============================================================================
// execution/operators/nested_loop_join.cpp — Vectorized Nested-Loop Join
// =============================================================================
//
// Implements `PhysicalNestedLoopJoin` (`CROSS`, `INNER`, `LEFT`, `RIGHT`,
// `FULL`) for unconditional Cartesian products and non-equi predicates:
//
//   1. `NestedLoopBuildSink` (`children[1]` right side):
//      Materializes all right-side tuples (including 0-column pruned chunks so
//      cardinality is preserved accurately for `COUNT(*)` / `SELECT a.id`),
//      allocating `right_matched` flags when `right_outer == true`.
//
//   2. `NestedLoopProbeOp` (inline streaming probe for `CROSS` / `INNER` /
//      `LEFT`) and `NestedLoopProbeSink` (probe collector when `right_outer ==
//      true`):
//      Pairs incoming `left_input` batches (`<= 1024` rows) against materialized
//      `right_rows` in bounded `kStandardVectorSize` candidate rounds using
//      `OperatorResult::HAVE_MORE_OUTPUT`, evaluates `condition` via
//      `ExpressionExecutor::Select` when present, tracks `left_matched_` and
//      `right_matched`, and handles empty left/right outer-join cases.
//
//   3. `NestedLoopUnmatchedSource` (when `right_outer == true`, i.e., `RIGHT`
//      or `FULL`):
//      Drains probe-phase batches followed by every unmatched right-side row
//      NULL-padded on left columns.
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// NestedLoopBuildSink
// -----------------------------------------------------------------------------

NestedLoopBuildSink::NestedLoopBuildSink(
    std::shared_ptr<NestedLoopJoinState> state)
    : state_(std::move(state)) {}

Result<SinkResult> NestedLoopBuildSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopBuildSink::Consume called with null state");
  }

  if (chunk.column_count() != state_->right_types.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopBuildSink::Consume: chunk column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  state_->right_rows.reserve(state_->right_rows.size() + row_count);
  for (size_t r = 0; r < row_count; ++r) {
    state_->right_rows.push_back(
        ExtractChunkRow(chunk, r, state_->right_types));
  }
  if (state_->right_outer) {
    state_->right_matched.resize(state_->right_rows.size(), 0);
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status NestedLoopBuildSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopBuildSink::Finalize called with null state");
  }

  state_->build_finalized = true;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// NestedLoopProbeOp
// -----------------------------------------------------------------------------

NestedLoopProbeOp::NestedLoopProbeOp(
    std::shared_ptr<NestedLoopJoinState> state,
    std::unique_ptr<BoundExpr> condition,
    const ExecContext* exec_ctx)
    : state_(std::move(state)),
      condition_(std::move(condition)),
      exec_ctx_(exec_ctx) {
  if (state_ != nullptr && condition_ != nullptr) {
    if (state_->join_type == JoinType::SEMI ||
        state_->join_type == JoinType::ANTI) {
      std::vector<LogicalType> cand_types;
      cand_types.reserve(state_->left_types.size() +
                         state_->right_types.size());
      cand_types.insert(cand_types.end(), state_->left_types.begin(),
                        state_->left_types.end());
      cand_types.insert(cand_types.end(), state_->right_types.begin(),
                        state_->right_types.end());
      cand_chunk_.Initialize(cand_types, kStandardVectorSize);
    } else {
      cand_chunk_.Initialize(state_->output_types, kStandardVectorSize);
    }
  }
}

void NestedLoopProbeOp::ResetInputCursor() noexcept {
  has_active_input_ = false;
  left_cursor_ = 0;
  right_cursor_ = 0;
  left_matched_.clear();
}

Result<OperatorResult> NestedLoopProbeOp::ExecuteSemiAnti(
    const DataChunk& input, DataChunk* output) {
  const size_t input_count = input.size();
  const bool is_semi = (state_->join_type == JoinType::SEMI);

  // Empty build side: SEMI emits 0 rows; ANTI emits every left row once.
  if (state_->right_rows.empty()) {
    if (is_semi) {
      output->SetCardinality(0);
    } else {
      for (size_t r = 0; r < input_count; ++r) {
        CopyChunkRowToChunk(input, r, output, r, 0);
      }
      output->SetCardinality(input_count);
    }
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Unconditional non-empty build side: every left row matches at least once.
  if (condition_ == nullptr) {
    if (is_semi) {
      for (size_t r = 0; r < input_count; ++r) {
        CopyChunkRowToChunk(input, r, output, r, 0);
      }
      output->SetCardinality(input_count);
    } else {
      output->SetCardinality(0);
    }
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  const size_t left_cols = state_->left_types.size();
  std::vector<uint8_t> matched(input_count, 0);
  size_t l_cursor = 0;
  size_t r_cursor = 0;

  while (l_cursor < input_count) {
    // Check cooperative cancellation once per candidate batch round (<= 1024
    // pairs) so selective SEMI/ANTI nested-loop joins abort promptly without
    // finishing the entire input chunk.
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        ResetInputCursor();
        return st;
      }
    }

    cand_left_rows_.clear();
    cand_right_indices_.clear();

    while (l_cursor < input_count &&
           cand_left_rows_.size() < kStandardVectorSize) {
      if (matched[l_cursor] != 0) {
        ++l_cursor;
        r_cursor = 0;
        continue;
      }

      const size_t avail = state_->right_rows.size() - r_cursor;
      const size_t take =
          std::min(avail, kStandardVectorSize - cand_left_rows_.size());
      for (size_t i = 0; i < take; ++i) {
        cand_left_rows_.push_back(l_cursor);
        cand_right_indices_.push_back(r_cursor + i);
      }
      r_cursor += take;

      if (r_cursor == state_->right_rows.size()) {
        ++l_cursor;
        r_cursor = 0;
      }
    }

    if (cand_left_rows_.empty()) {
      break;
    }

    cand_chunk_.Reset();
    const size_t cand_count = cand_left_rows_.size();
    for (size_t i = 0; i < cand_count; ++i) {
      CopyChunkRowToChunk(input, cand_left_rows_[i], &cand_chunk_, i, 0);
      WriteRowValuesToChunk(state_->right_rows[cand_right_indices_[i]],
                            &cand_chunk_, i, left_cols);
    }
    cand_chunk_.SetCardinality(cand_count);

    SelectionVector sel;
    auto sel_res =
        ExpressionExecutor::Select(*condition_, cand_chunk_, &sel, exec_ctx_);
    if (!sel_res.ok()) {
      ResetInputCursor();
      return sel_res.status();
    }

    const size_t matched_count = sel_res.value();
    for (size_t i = 0; i < matched_count; ++i) {
      matched[cand_left_rows_[sel.indices[i]]] = 1;
    }
  }

  size_t out_row = 0;
  for (size_t r = 0; r < input_count; ++r) {
    const bool is_match = (matched[r] != 0);
    const bool emit = is_semi ? is_match : !is_match;
    if (emit) {
      CopyChunkRowToChunk(input, r, output, out_row, 0);
      ++out_row;
    }
  }

  output->SetCardinality(out_row);
  ResetInputCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> NestedLoopProbeOp::Execute(const DataChunk& input,
                                                  DataChunk* output) {
  if (output == nullptr || state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopProbeOp::Execute called with null output or state");
  }

  if (!state_->build_finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopProbeOp::Execute called before build phase finalized");
  }

  if (input.column_count() != state_->left_types.size() ||
      output->column_count() != state_->output_types.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopProbeOp::Execute: input/output column count mismatch");
  }

  output->Reset();

  const size_t input_count = input.size();
  if (input_count == 0) {
    ResetInputCursor();
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (state_->join_type == JoinType::SEMI ||
      state_->join_type == JoinType::ANTI) {
    return ExecuteSemiAnti(input, output);
  }

  const size_t left_cols = state_->left_types.size();
  const size_t right_cols = state_->right_types.size();

  // Fast path when the materialized right side is completely empty:
  //   - `CROSS` / `INNER` / `RIGHT` emit 0 rows for every left batch.
  //   - `LEFT` / `FULL` emit every left row once padded with NULL right cols.
  if (state_->right_rows.empty()) {
    if (!state_->left_outer) {
      ResetInputCursor();
      output->SetCardinality(0);
      return OperatorResult::NEED_MORE_INPUT;
    }

    for (size_t r = 0; r < input_count; ++r) {
      CopyChunkRowToChunk(input, r, output, r, 0);
      NullPadChunkCols(output, r, left_cols, right_cols);
    }
    output->SetCardinality(input_count);
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (!has_active_input_) {
    left_cursor_ = 0;
    right_cursor_ = 0;
    left_matched_.assign(input_count, 0);
    has_active_input_ = true;
  }

  size_t out_row = 0;
  while (left_cursor_ < input_count) {
    // Check cooperative cancellation once per `kStandardVectorSize` candidate
    // batch round so highly selective non-equi joins (where `out_row == 0`
    // keeps looping internally) abort immediately on cancel or timeout.
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        ResetInputCursor();
        return st;
      }
    }

    cand_left_rows_.clear();
    cand_right_indices_.clear();
    finished_left_rows_.clear();

    while (left_cursor_ < input_count &&
           cand_left_rows_.size() < kStandardVectorSize) {
      const size_t avail = state_->right_rows.size() - right_cursor_;
      const size_t take =
          std::min(avail, kStandardVectorSize - cand_left_rows_.size());
      for (size_t i = 0; i < take; ++i) {
        cand_left_rows_.push_back(left_cursor_);
        cand_right_indices_.push_back(right_cursor_ + i);
      }
      right_cursor_ += take;

      if (right_cursor_ == state_->right_rows.size()) {
        if (state_->left_outer) {
          finished_left_rows_.push_back(left_cursor_);
        }
        ++left_cursor_;
        right_cursor_ = 0;
      }
    }

    out_row = 0;
    const size_t cand_count = cand_left_rows_.size();

    if (condition_ == nullptr) {
      for (size_t i = 0; i < cand_count; ++i) {
        const size_t l_row = cand_left_rows_[i];
        const size_t r_idx = cand_right_indices_[i];
        left_matched_[l_row] = 1;
        if (state_->right_outer) {
          state_->right_matched[r_idx] = 1;
        }
        CopyChunkRowToChunk(input, l_row, output, out_row, 0);
        WriteRowValuesToChunk(state_->right_rows[r_idx], output, out_row,
                              left_cols);
        ++out_row;
      }
    } else {
      cand_chunk_.Reset();
      for (size_t i = 0; i < cand_count; ++i) {
        CopyChunkRowToChunk(input, cand_left_rows_[i], &cand_chunk_, i, 0);
        WriteRowValuesToChunk(state_->right_rows[cand_right_indices_[i]],
                              &cand_chunk_, i, left_cols);
      }
      cand_chunk_.SetCardinality(cand_count);

      SelectionVector sel;
      auto sel_res = ExpressionExecutor::Select(*condition_, cand_chunk_, &sel,
                                                exec_ctx_);
      if (!sel_res.ok()) {
        ResetInputCursor();
        return sel_res.status();
      }

      const size_t matched_count = sel_res.value();
      for (size_t i = 0; i < matched_count; ++i) {
        const uint32_t cand_idx = sel.indices[i];
        const size_t l_row = cand_left_rows_[cand_idx];
        const size_t r_idx = cand_right_indices_[cand_idx];
        left_matched_[l_row] = 1;
        if (state_->right_outer) {
          state_->right_matched[r_idx] = 1;
        }
        CopyChunkRowToChunk(cand_chunk_, cand_idx, output, out_row, 0);
        ++out_row;
      }

      for (size_t l_row : finished_left_rows_) {
        if (left_matched_[l_row] == 0) {
          CopyChunkRowToChunk(input, l_row, output, out_row, 0);
          NullPadChunkCols(output, out_row, left_cols, right_cols);
          ++out_row;
        }
      }
    }

    output->SetCardinality(out_row);
    if (out_row > 0) {
      break;
    }
  }

  if (left_cursor_ < input_count) {
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  ResetInputCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

// -----------------------------------------------------------------------------
// NestedLoopProbeSink
// -----------------------------------------------------------------------------

NestedLoopProbeSink::NestedLoopProbeSink(
    std::shared_ptr<NestedLoopJoinState> state,
    std::unique_ptr<BoundExpr> condition,
    const ExecContext* exec_ctx)
    : state_(state),
      probe_op_(std::move(state), std::move(condition), exec_ctx),
      exec_ctx_(exec_ctx) {}

Result<SinkResult> NestedLoopProbeSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopProbeSink::Consume called with null state");
  }

  // Check cooperative cancellation before driving `probe_op_` across the next
  // probe chunk (which also checks per `kStandardVectorSize` candidate round).
  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (Status st = CollectProbeOperatorChunks(
          &probe_op_, chunk, state_->output_types, &state_->probe_output_chunks);
      !st.ok()) {
    return st;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status NestedLoopProbeSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopProbeSink::Finalize called with null state");
  }

  state_->probe_finalized = true;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// NestedLoopUnmatchedSource
// -----------------------------------------------------------------------------

NestedLoopUnmatchedSource::NestedLoopUnmatchedSource(
    std::shared_ptr<NestedLoopJoinState> state,
    std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Result<SourceResult> NestedLoopUnmatchedSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr || state_ == nullptr || !state_->build_finalized ||
      !state_->probe_finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopUnmatchedSource::GetData called with unfinalized state");
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopUnmatchedSource::GetData: chunk column count mismatch");
  }

  chunk->Reset();

  if (DrainBufferedDataChunk(&state_->probe_output_chunks, &probe_chunk_cursor_,
                             chunk)) {
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  const size_t left_cols = state_->left_types.size();
  size_t out_row = 0;
  while (right_cursor_ < state_->right_rows.size() &&
         out_row < kStandardVectorSize) {
    const size_t r_idx = right_cursor_++;
    if (state_->right_matched[r_idx] != 0) {
      continue;
    }

    NullPadChunkCols(chunk, out_row, 0, left_cols);
    WriteRowValuesToChunk(state_->right_rows[r_idx], chunk, out_row, left_cols);
    ++out_row;
  }

  if (out_row == 0) {
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(out_row);
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql
