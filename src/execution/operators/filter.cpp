// =============================================================================
// execution/operators/filter.cpp — Lazy SelectionVector Filter Operator
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <cstddef>
#include <utility>

#include "execution/expression_executor.hpp"

namespace rocksql {

PhysicalFilter::PhysicalFilter(std::unique_ptr<PhysicalExpr> predicate,
                               std::vector<LogicalType> output_types,
                               const ExecContext* exec_ctx)
    : predicate_(std::move(predicate)),
      output_types_(std::move(output_types)),
      exec_ctx_(exec_ctx),
      expr_exec_(exec_ctx) {
  if (predicate_ != nullptr) {
    expr_exec_.AddExpression(*predicate_);
  }
}

Result<OperatorResult> PhysicalFilter::Execute(const DataChunk& input,
                                               DataChunk* output) {
  if (output == nullptr || predicate_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalFilter::Execute called with null output or predicate");
  }

  if (output->column_count() != input.column_count()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalFilter::Execute: input/output column count mismatch");
  }

  output->Reset();

  const size_t input_count = input.size();
  if (input_count == 0) {
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Evaluate SQL three-valued boolean predicate using the persistent stateful
  // executor so intermediate buffers and compiled LIKE/RE2 patterns persist
  // across chunks: only rows evaluating strictly to non-NULL `true` enter
  // `sel_`; `false` and `NULL` are excluded.
  auto matched_res = expr_exec_.Select(input, &sel_);
  if (!matched_res.ok()) {
    return matched_res.status();
  }

  const size_t matched = matched_res.value();
  if (matched == 0) {
    // All rows in this chunk were filtered out. Return NEED_MORE_INPUT with
    // cardinality 0 so Pipeline skips downstream stages and keeps scanning!
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Zero-copy transfer from `input` to `output`:
  //   - When every row matched, `Reference()` preserves FLAT/CONSTANT layouts.
  //   - Otherwise `ReferenceAndSlice()` wraps each column in a shallow
  //     DICTIONARY view (composing selection indices if already DICTIONARY).
  if (matched == input_count) {
    for (size_t c = 0; c < input.column_count(); ++c) {
      output->data(c).Reference(input.data(c));
    }
  } else {
    for (size_t c = 0; c < input.column_count(); ++c) {
      output->data(c).ReferenceAndSlice(input.data(c), sel_, matched);
    }
  }

  output->SetCardinality(matched);
  return OperatorResult::NEED_MORE_INPUT;
}

}  // namespace rocksql
