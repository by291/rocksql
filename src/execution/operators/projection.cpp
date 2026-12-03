// =============================================================================
// execution/operators/projection.cpp — Vectorized Projection Operator
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <cstddef>
#include <utility>

#include "execution/expression_executor.hpp"

namespace rocksql {

PhysicalProjection::PhysicalProjection(
    std::vector<std::unique_ptr<BoundExpr>> expressions,
    std::vector<LogicalType> output_types,
    const ExecContext* exec_ctx)
    : expressions_(std::move(expressions)),
      output_types_(std::move(output_types)),
      exec_ctx_(exec_ctx) {}

Result<OperatorResult> PhysicalProjection::Execute(const DataChunk& input,
                                                 DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalProjection::Execute called with null output chunk");
  }

  if (output->column_count() != expressions_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalProjection::Execute: output column count mismatch");
  }

  output->Reset();

  const size_t row_count = input.size();
  if (row_count == 0) {
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  for (size_t c = 0; c < expressions_.size(); ++c) {
    if (expressions_[c] == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalProjection::Execute encountered null expression");
    }
    if (Status st = ExpressionExecutor::Evaluate(*expressions_[c], input,
                                                 &output->data(c), exec_ctx_);
        !st.ok()) {
      return st;
    }
  }

  output->SetCardinality(row_count);
  return OperatorResult::NEED_MORE_INPUT;
}

}  // namespace rocksql
