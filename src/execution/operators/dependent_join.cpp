// =============================================================================
// execution/operators/dependent_join.cpp — Streaming Correlated Apply Operator
// =============================================================================
//
// Implements `DependentJoinOp` backing `PhysicalDependentJoinNode` for
// `LATERAL` table functions (e.g., `FROM t, generate_series(1, t.n)`),
// un-unnestable `LATERAL` subqueries (dynamic `LIMIT`/`OFFSET`, `GROUPING
// SETS`, `RecursiveUnion`), and general correlated fallback plans:
//   - Streams incoming outer chunks from `children[0]`, pushing each outer row
//     onto `ExecContext::outer_rows` at `outer_depth == 1` and executing the
//     precompiled `children[1]` subplan via `PipelineBuilder::BuildExecutor`.
//   - Shallow-copies `cte_registry` and `work_table_registry` per outer row so
//     enclosing outer CTEs stay visible (zero data copy) while CTEs defined
//     inside `children[1]` remain strictly isolated per outer row.
//   - Supports `INNER`, `LEFT`, `SEMI`, `ANTI`, `SINGLE` (raising SQLSTATE
//     `21000` on `> 1` matches), and `MARK` (2VL `EXISTS` and 3VL `IN`/`ANY`).
//   - Handles unbounded fan-out via `OperatorResult::HAVE_MORE_OUTPUT`, checks
//     `ExecContext::CheckCancelled()` on every outer row, and clears buffered
//     state deterministically in `Close()`.
// =============================================================================

#include "execution/operators/cte_subquery_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

DependentJoinOp::DependentJoinOp(
    JoinType join_type, const PhysicalPlanNode* right_plan,
    std::unique_ptr<BoundExpr> condition,
    std::unique_ptr<BoundExpr> mark_test_expr, bool mark_null_aware,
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

void DependentJoinOp::ResetInputCursor() noexcept {
  has_active_input_ = false;
  left_cursor_ = 0;
  active_right_rows_.clear();
  right_cursor_ = 0;
  active_left_loaded_ = false;
  active_left_matched_ = false;
}

void DependentJoinOp::Close() noexcept { ResetInputCursor(); }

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
    left_cursor_ = 0;
    active_right_rows_.clear();
    right_cursor_ = 0;
    active_left_loaded_ = false;
    active_left_matched_ = false;
    has_active_input_ = true;
  }

  const size_t left_cols = left_types_.size();
  const size_t right_cols = right_types_.size();

  // Reusable outer-row scope stack preserving any enclosing ancestor scopes.
  std::vector<std::vector<Value>> outer_stack;
  if (exec_ctx_ != nullptr && exec_ctx_->state.outer_rows != nullptr) {
    outer_stack.reserve(exec_ctx_->state.outer_rows->size() + 1);
    outer_stack.insert(outer_stack.end(), exec_ctx_->state.outer_rows->begin(),
                       exec_ctx_->state.outer_rows->end());
  }
  outer_stack.emplace_back();

  auto run_right_for_row = [&](size_t l_row) -> Status {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    outer_stack.back() = ExtractChunkRow(input, l_row, left_types_);

    ExecContext row_ctx;
    if (exec_ctx_ != nullptr) {
      row_ctx = *exec_ctx_;
    }
    row_ctx.config.txn = txn_;
    row_ctx.services.catalog = catalog_;
    row_ctx.state.outer_rows = &outer_stack;
    // Disable inner parallelism inside per-row correlated LATERAL loops and
    // isolate runtime filters per inner execution.
    row_ctx.config.max_parallel_workers = 0;
    row_ctx.state.runtime_filters.reset();

    // Shallow-copy `cte_registry` and `work_table_registry` so enclosing CTEs
    // remain visible while local CTEs inside `right_plan_` are isolated per
    // outer row and cleaned up immediately when `exec` destructs.
    if (exec_ctx_ != nullptr && exec_ctx_->state.cte_registry != nullptr) {
      row_ctx.state.cte_registry =
          std::make_shared<CteExecRegistry>(*exec_ctx_->state.cte_registry);
    } else {
      row_ctx.state.cte_registry = std::make_shared<CteExecRegistry>();
    }
    if (exec_ctx_ != nullptr && exec_ctx_->state.work_table_registry != nullptr) {
      row_ctx.state.work_table_registry =
          std::make_shared<WorkTableRegistry>(*exec_ctx_->state.work_table_registry);
    } else {
      row_ctx.state.work_table_registry = std::make_shared<WorkTableRegistry>();
    }

    auto exec_res = PipelineBuilder::BuildExecutor(
        *right_plan_, txn_, catalog_, collect_telemetry_, &row_ctx);
    if (!exec_res.ok()) {
      return exec_res.status();
    }
    if (Status st = exec_res.value()->Execute(); !st.ok()) {
      return st;
    }

    std::vector<std::vector<Value>> raw_rows =
        exec_res.value()->TakeResultRows();

    // Filter `raw_rows` by `condition_` (2VL) when present.
    if (condition_ == nullptr || raw_rows.empty()) {
      active_right_rows_ = std::move(raw_rows);
      return Status::Ok();
    }

    active_right_rows_.clear();
    size_t offset = 0;
    while (offset < raw_rows.size()) {
      const size_t batch_n =
          std::min(kStandardVectorSize, raw_rows.size() - offset);
      cand_chunk_.Reset();
      for (size_t i = 0; i < batch_n; ++i) {
        CopyChunkRowToChunk(input, l_row, &cand_chunk_, i, 0);
        WriteRowValuesToChunk(raw_rows[offset + i], &cand_chunk_, i, left_cols);
      }
      cand_chunk_.SetCardinality(batch_n);

      auto sel_res = cond_exec_.Select(cand_chunk_, &cond_sel_);
      if (!sel_res.ok()) {
        return sel_res.status();
      }
      const size_t pass_n = sel_res.value();
      for (size_t i = 0; i < pass_n; ++i) {
        active_right_rows_.push_back(
            std::move(raw_rows[offset + cond_sel_.indices[i]]));
      }
      offset += batch_n;
    }

    return Status::Ok();
  };

  size_t out_row = 0;
  while (left_cursor_ < input_count && out_row < kStandardVectorSize) {
    if (!active_left_loaded_) {
      if (Status st = run_right_for_row(left_cursor_); !st.ok()) {
        ResetInputCursor();
        return st;
      }
      right_cursor_ = 0;
      active_left_loaded_ = true;
      active_left_matched_ = !active_right_rows_.empty();
    }

    if (join_type_ == JoinType::SEMI || join_type_ == JoinType::ANTI) {
      const bool emit = (join_type_ == JoinType::SEMI) ? active_left_matched_
                                                       : !active_left_matched_;
      if (emit) {
        CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
        ++out_row;
      }
      ++left_cursor_;
      active_left_loaded_ = false;
      active_right_rows_.clear();
      continue;
    }

    if (join_type_ == JoinType::MARK) {
      CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
      Vector& mark_out = output->data(left_cols);

      if (active_right_rows_.empty()) {
        mark_out.SetBool(out_row, false);
      } else if (!mark_null_aware_ || mark_test_expr_ == nullptr) {
        mark_out.SetBool(out_row, true);
      } else {
        // Evaluate `mark_test_expr_` (3VL) across all surviving right rows.
        uint8_t mark_state = 0;  // 0 = FALSE, 1 = NULL, 2 = TRUE
        size_t offset = 0;
        while (offset < active_right_rows_.size() && mark_state != 2) {
          const size_t batch_n =
              std::min(kStandardVectorSize, active_right_rows_.size() - offset);
          cand_chunk_.Reset();
          for (size_t i = 0; i < batch_n; ++i) {
            CopyChunkRowToChunk(input, left_cursor_, &cand_chunk_, i, 0);
            WriteRowValuesToChunk(active_right_rows_[offset + i], &cand_chunk_,
                                  i, left_cols);
          }
          cand_chunk_.SetCardinality(batch_n);

          if (Status st =
                  mark_exec_.EvaluateExpression(0, cand_chunk_, &mark_vec_);
              !st.ok()) {
            mark_vec_.ReleaseSharedRef();
            ResetInputCursor();
            return st;
          }
          for (size_t i = 0; i < batch_n; ++i) {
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
          offset += batch_n;
        }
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
      active_right_rows_.clear();
      continue;
    }

    if (join_type_ == JoinType::SINGLE) {
      if (active_right_rows_.size() > 1) {
        ResetInputCursor();
        return Status::Error(
            SqlState::CARDINALITY_VIOLATION,
            "more than one row returned by a subquery used as an expression");
      }
      CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
      if (right_cols > 0) {
        if (active_right_rows_.size() == 1) {
          WriteRowValuesToChunk(active_right_rows_[0], output, out_row,
                                left_cols);
        } else {
          NullPadChunkCols(output, out_row, left_cols, right_cols);
        }
      }
      ++out_row;
      ++left_cursor_;
      active_left_loaded_ = false;
      active_right_rows_.clear();
      continue;
    }

    // `INNER` / `LEFT` (and `CROSS` normalized to `INNER`).
    if (active_right_rows_.empty()) {
      if (join_type_ == JoinType::LEFT) {
        CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
        if (right_cols > 0) {
          NullPadChunkCols(output, out_row, left_cols, right_cols);
        }
        ++out_row;
      }
      ++left_cursor_;
      active_left_loaded_ = false;
      continue;
    }

    while (right_cursor_ < active_right_rows_.size() &&
           out_row < kStandardVectorSize) {
      CopyChunkRowToChunk(input, left_cursor_, output, out_row, 0);
      if (right_cols > 0) {
        WriteRowValuesToChunk(active_right_rows_[right_cursor_], output,
                              out_row, left_cols);
      }
      ++right_cursor_;
      ++out_row;
    }

    if (right_cursor_ == active_right_rows_.size()) {
      ++left_cursor_;
      active_left_loaded_ = false;
      active_right_rows_.clear();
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
