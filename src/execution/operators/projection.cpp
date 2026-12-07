// =============================================================================
// execution/operators/projection.cpp — Vectorized Projection Operator
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <cstddef>
#include <utility>

#include "execution/expression_executor.hpp"

namespace rocksql {

PhysicalProjection::PhysicalProjection(
    std::vector<std::unique_ptr<PhysicalExpr>> expressions,
    std::vector<LogicalType> output_types,
    const ExecContext* exec_ctx)
    : expressions_(std::move(expressions)),
      output_types_(std::move(output_types)),
      exec_ctx_(exec_ctx),
      expr_exec_(exec_ctx) {
  // Register every non-null projection expression once so `ExpressionState`
  // trees and compiled LIKE/RE2 caches persist across chunks. If any slot is
  // null, `Execute()` surfaces an explicit `INTERNAL_ERROR`.
  bool all_non_null = true;
  for (const auto& expr : expressions_) {
    if (expr == nullptr) {
      all_non_null = false;
      break;
    }
  }
  if (all_non_null) {
    for (const auto& expr : expressions_) {
      expr_exec_.AddExpression(*expr);
    }
  }
}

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

  if (expr_exec_.expression_count() != expressions_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalProjection::Execute encountered null expression");
  }

  if (Status st = expr_exec_.Evaluate(input, output); !st.ok()) {
    return st;
  }

  return OperatorResult::NEED_MORE_INPUT;
}

}  // namespace rocksql
