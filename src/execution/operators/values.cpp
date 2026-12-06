// =============================================================================
// execution/operators/values.cpp — Vectorized Inline Tuple Source
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

#include "execution/expression_executor.hpp"

namespace rocksql {

PhysicalValues::PhysicalValues(
    std::vector<LogicalType> output_types,
    std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows,
    const ExecContext* exec_ctx)
    : output_types_(std::move(output_types)),
      rows_(std::move(rows)),
      exec_ctx_(exec_ctx) {
  // Single-row zero-column dummy chunk used by `ExpressionExecutor::Evaluate`
  // when evaluating non-constant expressions inside `INSERT VALUES` tuples
  // (e.g., `1 / 0` or checked casts left unfolded by Planner).
  one_row_dummy_.Initialize(std::vector<LogicalType>{}, 1);
  one_row_dummy_.SetCardinality(1);
}

Result<SourceResult> PhysicalValues::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalValues::GetData called with null chunk");
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalValues::GetData: chunk column count mismatch");
  }

  chunk->Reset();

  if (row_cursor_ >= rows_.size()) {
    return SourceResult::FINISHED;
  }

  size_t batch_cap = kStandardVectorSize;
  if (chunk->capacity() > 0) {
    batch_cap = std::min(batch_cap, chunk->capacity());
  }

  const size_t remaining = rows_.size() - row_cursor_;
  const size_t batch_size = std::min(remaining, batch_cap);

  std::vector<Vector> eval_vecs;
  eval_vecs.reserve(output_types_.size());
  for (LogicalType t : output_types_) {
    eval_vecs.emplace_back(t, 1);
  }

  for (size_t out_row = 0; out_row < batch_size; ++out_row) {
    const auto& row_exprs = rows_[row_cursor_ + out_row];
    if (row_exprs.size() != output_types_.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalValues::GetData: row expression arity mismatch");
    }

    for (size_t c = 0; c < output_types_.size(); ++c) {
      const std::unique_ptr<BoundExpr>& cell = row_exprs[c];
      if (cell == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalValues::GetData encountered null cell expression");
      }

      if (cell->kind == BoundExprKind::CONSTANT) {
        const Value& val = static_cast<const BoundConstantExpr&>(*cell).value;
        chunk->data(c).SetValue(out_row, val);
      } else {
        eval_vecs[c].Reset(1);
        if (Status st = ExpressionExecutor::Evaluate(
                *cell, one_row_dummy_, &eval_vecs[c], exec_ctx_);
            !st.ok()) {
          return st;
        }
        chunk->data(c).SetValue(out_row, eval_vecs[c].GetValue(0));
      }
    }
  }

  row_cursor_ += batch_size;
  chunk->SetCardinality(batch_size);
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql
