// =============================================================================
// execution/operators/dependent_join.cpp — O(1)-RAM Streaming Correlated Apply
// =============================================================================
//
// Implements `DependentJoinOp` backing `PhysicalDependentJoinNode` for
// `LATERAL` table functions (e.g., `FROM t, generate_series(1, t.n)`),
// un-unnestable `LATERAL` subqueries (dynamic `LIMIT`/`OFFSET`, `GROUPING
// SETS`, `RecursiveUnion`), and general correlated fallback plans:
//   - Streams incoming outer chunks from `children[0]`, pushing each outer row
//     onto `active_outer_stack_` (`outer_depth == 1`) and executing the
//     precompiled `children[1]` subplan incrementally via
//     `ExecuteDependencies()` + `PullNextChunk(&active_right_chunk_)`.
//   - Strictly O(1) memory per outer row (at most one `kStandardVectorSize`
//     right-side `DataChunk` resident at a time; zero `active_right_rows_`
//     materialization or right-side `Value` boxing).
//   - Immediate short-circuit & stream teardown for `SEMI`/`ANTI` (first
//     passing row), `MARK` (first `TRUE` under 3VL or first passing row under
//     2VL), and `SINGLE` (immediate `21000 CARDINALITY_VIOLATION` on 2nd match).
//   - Deterministically closes `active_right_exec_` in `ResetInputCursor()` and
//     `Close()` so early `LIMIT`, cancellation, errors, or portal close never
//     leak inner `TxnIterator`s or spill files.
// =============================================================================

#include "execution/operators/cte_subquery_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

DependentJoinOp::DependentJoinOp(
    JoinType join_type, const PhysicalPlanNode* right_plan,
    std::unique_ptr<PhysicalExpr> condition,
    std::unique_ptr<PhysicalExpr> mark_test_expr, bool mark_null_aware,
    std::vector<LogicalType> left_types, std::vector<LogicalType> right_types,
    std::vector<LogicalType> output_types, Transaction* txn, Catalog* catalog,
    bool collect_telemetry, const ExecContext* exec_ctx)
    : join_type_(join_type),
      right_plan_(right_plan),
      condition_(std::move(condition)),
      mark_test_expr_(std::move(mark_test_expr)),
      mark_null_aware_(mark_null_aware),
      left_types_(std::move(left_types)),
      right_types_(std::move(right_types)),
      output_types_(std::move(output_types)),
      txn_(txn),
      catalog_(catalog),
      collect_telemetry_(collect_telemetry),
      exec_ctx_(exec_ctx),
      cond_exec_(exec_ctx),
      mark_exec_(exec_ctx) {
  if (condition_ != nullptr) {
    cond_exec_.AddExpression(*condition_);
  }
  if (mark_test_expr_ != nullptr) {
    mark_exec_.AddExpression(*mark_test_expr_);
  }

  active_right_chunk_.Initialize(right_types_, kStandardVectorSize);

  if (condition_ != nullptr || mark_test_expr_ != nullptr) {
    std::vector<LogicalType> cand_types;
    cand_types.reserve(left_types_.size() + right_types_.size());
    cand_types.insert(cand_types.end(), left_types_.begin(), left_types_.end());
    cand_types.insert(cand_types.end(), right_types_.begin(),
                      right_types_.end());
    cand_chunk_.Initialize(cand_types, kStandardVectorSize);
  }
}

DependentJoinOp::~DependentJoinOp() noexcept { Close(); }

void DependentJoinOp::CloseActiveRightStream() noexcept {
  if (active_right_exec_ != nullptr) {
    active_right_exec_->CloseStream();
    active_right_exec_.reset();
  }
  active_right_chunk_.Reset();
  active_right_chunk_.SetCardinality(0);
  right_pass_count_ = 0;
  right_pass_cursor_ = 0;
}

void DependentJoinOp::ResetInputCursor() noexcept {
  CloseActiveRightStream();
  has_active_input_ = false;
  left_cursor_ = 0;
  active_left_loaded_ = false;
  active_left_matched_ = false;
}

void DependentJoinOp::Close() noexcept { ResetInputCursor(); }

Status DependentJoinOp::OpenRightStreamForRow(const DataChunk& input,
                                              size_t l_row) {
  CloseActiveRightStream();

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  // Build the correlated outer-row stack in place without invalidating any
  // active executor (we closed `active_right_exec_` above).
  active_outer_stack_.clear();
  if (exec_ctx_ != nullptr && exec_ctx_->state.outer_rows != nullptr) {
    active_outer_stack_.reserve(exec_ctx_->state.outer_rows->size() + 1);
    active_outer_stack_.insert(active_outer_stack_.end(),
                               exec_ctx_->state.outer_rows->begin(),
                               exec_ctx_->state.outer_rows->end());
  }
  active_outer_stack_.push_back(ExtractChunkRow(input, l_row, left_types_));

  active_row_ctx_ = ExecContext{};
  if (exec_ctx_ != nullptr) {
    active_row_ctx_ = *exec_ctx_;
  }
  active_row_ctx_.config.txn = txn_;
  active_row_ctx_.services.catalog = catalog_;
  active_row_ctx_.state.outer_rows = &active_outer_stack_;

  // Disable inner parallelism inside per-row correlated LATERAL loops and
  // isolate runtime filters per inner execution.
  active_row_ctx_.config.max_parallel_workers = 0;
  active_row_ctx_.state.runtime_filters.reset();

  // Shallow-copy `cte_registry` and `work_table_registry` so enclosing CTEs
  // remain visible while local CTEs inside `right_plan_` are isolated per
  // outer row and cleaned up immediately when `active_right_exec_` closes.
  if (exec_ctx_ != nullptr && exec_ctx_->state.cte_registry != nullptr) {
    active_row_ctx_.state.cte_registry =
        std::make_shared<CteExecRegistry>(*exec_ctx_->state.cte_registry);
  } else {
    active_row_ctx_.state.cte_registry = std::make_shared<CteExecRegistry>();
  }

  if (exec_ctx_ != nullptr && exec_ctx_->state.work_table_registry != nullptr) {
    active_row_ctx_.state.work_table_registry =
        std::make_shared<WorkTableRegistry>(
            *exec_ctx_->state.work_table_registry);
  } else {
    active_row_ctx_.state.work_table_registry =
        std::make_shared<WorkTableRegistry>();
  }

  auto exec_res = PipelineBuilder::BuildExecutor(
      *right_plan_, txn_, catalog_, collect_telemetry_, &active_row_ctx_);
  if (!exec_res.ok()) {
    return exec_res.status();
  }

  active_right_exec_ = std::move(exec_res).value();
  if (!active_right_exec_->IsStreamable()) {
    CloseActiveRightStream();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DependentJoinOp: correlated right subplan is not streamable");
  }

  if (Status st = active_right_exec_->ExecuteDependencies(); !st.ok()) {
    CloseActiveRightStream();
    return st;
  }

  return Status::Ok();
}

Result<bool> DependentJoinOp::PullNextPassingRightBatch(const DataChunk& input,
                                                        size_t l_row) {
  right_pass_count_ = 0;
  right_pass_cursor_ = 0;

  if (active_right_exec_ == nullptr) {
    return false;
  }

  const size_t left_cols = left_types_.size();
  const size_t right_cols = right_types_.size();

  while (true) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        CloseActiveRightStream();
        return st;
      }
    }

    auto pull_res = active_right_exec_->PullNextChunk(&active_right_chunk_);
    if (!pull_res.ok()) {
      CloseActiveRightStream();
      return pull_res.status();
    }

    if (pull_res.value() == SourceResult::FINISHED) {
      CloseActiveRightStream();
      return false;
    }

    const size_t batch_n = active_right_chunk_.size();
    if (batch_n == 0) {
      continue;
    }

    if (condition_ == nullptr) {
      right_pass_sel_.indices.resize(batch_n);
      for (size_t i = 0; i < batch_n; ++i) {
        right_pass_sel_.indices[i] = static_cast<uint32_t>(i);
      }
      right_pass_count_ = batch_n;
      right_pass_cursor_ = 0;
      return true;
    }

    // Evaluate join `condition_` in 2VL against `[input[l_row], right_chunk]`.
    cand_chunk_.Reset();
    for (size_t i = 0; i < batch_n; ++i) {
      CopyChunkRowToChunk(input, l_row, &cand_chunk_, i, 0);
      if (right_cols > 0) {
        CopyChunkRowToChunk(active_right_chunk_, i, &cand_chunk_, i, left_cols);
      }
    }
    cand_chunk_.SetCardinality(batch_n);

    auto sel_res = cond_exec_.Select(cand_chunk_, &right_pass_sel_);
    if (!sel_res.ok()) {
      CloseActiveRightStream();
      return sel_res.status();
    }

    const size_t pass_n = sel_res.value();
    if (pass_n > 0) {
      right_pass_count_ = pass_n;
      right_pass_cursor_ = 0;
      return true;
    }
  }
}

Result<OperatorResult> DependentJoinOp::Execute(const DataChunk& input,
                                                DataChunk* output) {
  if (output == nullptr || right_plan_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DependentJoinOp::Execute called with null output or right plan");
  }

  output->Reset();
  const size_t input_count = input.size();
  if (input_count == 0) {
    ResetInputCursor();
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (!has_active_input_) {
    ResetInputCursor();
    has_active_input_ = true;
  }

  const size_t left_cols = left_types_.size();
  const size_t right_cols = right_types_.size();
  size_t out_row = 0;

  while (left_cursor_ < input_count && out_row < kStandardVectorSize) {
    if (!active_left_loaded_) {
      if (Status st = OpenRightStreamForRow(input, left_cursor_); !st.ok()) {
        ResetInputCursor();
        return st;
      }
      active_left_loaded_ = true;
      active_left_matched_ = false;
    }

    // 1. `SEMI` / `ANTI`: pull until the very first passing right row, then
    //    short-circuit and close the inner stream immediately.
    if (join_type_ == JoinType::SEMI || join_type_ == JoinType::ANTI) {
      auto has_match_res = PullNextPassingRightBatch(input, left_cursor_);
      if (!has_match_res.ok()) {
        ResetInputCursor();
        return has_match_res.status();
      }
      const bool matched = has_match_res.value();
      CloseActiveRightStream();

      const bool emit = (join_type_ == JoinType::SEMI) ? matched : !matched;
      if (emit) {
        CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
        ++out_row;
      }

      ++left_cursor_;
      active_left_loaded_ = false;
      continue;
    }

    // 2. `MARK`: 2VL short-circuits on the first passing row; 3VL streams
    //    passing batches evaluating `mark_test_expr_` and short-circuits the
    //    moment `mark_state == 2` (`TRUE`).
    if (join_type_ == JoinType::MARK) {
      CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
      Vector& mark_out = output->data(left_cols);

      if (!mark_null_aware_ || mark_test_expr_ == nullptr) {
        auto has_match_res = PullNextPassingRightBatch(input, left_cursor_);
        if (!has_match_res.ok()) {
          ResetInputCursor();
          return has_match_res.status();
        }
        mark_out.SetBool(out_row, has_match_res.value());
        CloseActiveRightStream();
      } else {
        uint8_t mark_state = 0;  // 0 = FALSE, 1 = NULL, 2 = TRUE
        while (mark_state != 2) {
          auto has_batch_res = PullNextPassingRightBatch(input, left_cursor_);
          if (!has_batch_res.ok()) {
            ResetInputCursor();
            return has_batch_res.status();
          }
          if (!has_batch_res.value()) {
            break;
          }

          cand_chunk_.Reset();
          for (size_t i = 0; i < right_pass_count_; ++i) {
            const size_t r_idx = right_pass_sel_.indices[i];
            CopyChunkRowToChunk(input, left_cursor_, &cand_chunk_, i, 0);
            if (right_cols > 0) {
              CopyChunkRowToChunk(active_right_chunk_, r_idx, &cand_chunk_, i,
                                  left_cols);
            }
          }
          cand_chunk_.SetCardinality(right_pass_count_);

          if (Status st =
                  mark_exec_.EvaluateExpression(0, cand_chunk_, &mark_vec_);
              !st.ok()) {
            mark_vec_.ReleaseSharedRef();
            ResetInputCursor();
            return st;
          }

          for (size_t i = 0; i < right_pass_count_; ++i) {
            if (mark_vec_.type().id == TypeId::SQL_NULL ||
                mark_vec_.IsNull(i)) {
              if (mark_state == 0) {
                mark_state = 1;
              }
            } else if (mark_vec_.GetBool(i)) {
              mark_state = 2;
              break;
            }
          }
          mark_vec_.ReleaseSharedRef();
        }
        CloseActiveRightStream();

        if (mark_state == 2) {
          mark_out.SetBool(out_row, true);
        } else if (mark_state == 1) {
          mark_out.SetNull(out_row);
        } else {
          mark_out.SetBool(out_row, false);
        }
      }

      ++out_row;
      ++left_cursor_;
      active_left_loaded_ = false;
      continue;
    }

    // 3. `SINGLE`: stream until at most 1 matching row is found; abort
    //    immediately with `21000 CARDINALITY_VIOLATION` as soon as a 2nd
    //    matching row arrives.
    if (join_type_ == JoinType::SINGLE) {
      size_t match_count = 0;
      std::vector<Value> single_row;

      while (true) {
        auto has_batch_res = PullNextPassingRightBatch(input, left_cursor_);
        if (!has_batch_res.ok()) {
          ResetInputCursor();
          return has_batch_res.status();
        }
        if (!has_batch_res.value()) {
          break;
        }

        match_count += right_pass_count_;
        if (match_count > 1) {
          ResetInputCursor();
          return Status::Error(
              SqlState::CARDINALITY_VIOLATION,
              "more than one row returned by a subquery used as an expression");
        }

        if (right_cols > 0) {
          single_row = ExtractChunkRow(active_right_chunk_,
                                       right_pass_sel_.indices[0],
                                       right_types_);
        }
      }
      CloseActiveRightStream();

      CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
      if (right_cols > 0) {
        if (match_count == 1) {
          WriteRowValuesToChunk(single_row, output, out_row, left_cols);
        } else {
          NullPadChunkCols(output, out_row, left_cols, right_cols);
        }
      }

      ++out_row;
      ++left_cursor_;
      active_left_loaded_ = false;
      continue;
    }

    // 4. `INNER` / `LEFT` (and `CROSS` normalized to `INNER`): stream one
    //    passing right chunk at a time across `HAVE_MORE_OUTPUT` resumptions
    //    with zero right-side `Value` boxing.
    if (right_pass_cursor_ == right_pass_count_) {
      auto has_batch_res = PullNextPassingRightBatch(input, left_cursor_);
      if (!has_batch_res.ok()) {
        ResetInputCursor();
        return has_batch_res.status();
      }

      if (!has_batch_res.value()) {
        if (join_type_ == JoinType::LEFT && !active_left_matched_) {
          CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
          if (right_cols > 0) {
            NullPadChunkCols(output, out_row, left_cols, right_cols);
          }
          ++out_row;
        }
        ++left_cursor_;
        active_left_loaded_ = false;
        active_left_matched_ = false;
        continue;
      }
    }

    while (right_pass_cursor_ < right_pass_count_ &&
           out_row < kStandardVectorSize) {
      const size_t r_idx = right_pass_sel_.indices[right_pass_cursor_];
      CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
      if (right_cols > 0) {
        CopyChunkRowToChunk(active_right_chunk_, r_idx, output, out_row,
                            left_cols);
      }
      active_left_matched_ = true;
      ++right_pass_cursor_;
      ++out_row;
    }
  }

  output->SetCardinality(out_row);
  if (left_cursor_ < input_count) {
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  ResetInputCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

}  // namespace rocksql
