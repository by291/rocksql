// =============================================================================
// execution/operators/limit.cpp — Zero-Copy Streaming LIMIT / OFFSET Operator
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace rocksql {

PhysicalLimit::PhysicalLimit(std::optional<int64_t> limit,
                             std::optional<int64_t> offset,
                             std::vector<LogicalType> output_types)
    : remaining_offset_(offset.has_value() && *offset > 0 ? *offset : 0),
      remaining_limit_(limit.has_value()
                           ? std::optional<int64_t>(*limit > 0 ? *limit : 0)
                           : std::nullopt),
      output_types_(std::move(output_types)) {}

Result<OperatorResult> PhysicalLimit::Execute(const DataChunk& input,
                                              DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalLimit::Execute called with null output");
  }

  if (output->column_count() != input.column_count() ||
      output->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalLimit::Execute: input/output column count mismatch");
  }

  output->Reset();

  // Short-circuit immediately for `LIMIT 0` (even if `OFFSET > 0`), triggering
  // early pipeline termination without consuming subsequent source batches.
  if (remaining_limit_.has_value() && *remaining_limit_ == 0) {
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  const size_t input_count = input.size();
  if (input_count == 0) {
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Skip rows while `remaining_offset_ > 0`.
  size_t start_idx = 0;
  if (remaining_offset_ > 0) {
    if (static_cast<uint64_t>(remaining_offset_) >= input_count) {
      remaining_offset_ -= static_cast<int64_t>(input_count);
      output->SetCardinality(0);
      return OperatorResult::NEED_MORE_INPUT;
    }

    start_idx = static_cast<size_t>(remaining_offset_);
    remaining_offset_ = 0;
  }

  const size_t available = input_count - start_idx;
  size_t take = available;
  if (remaining_limit_.has_value()) {
    take = std::min(available, static_cast<size_t>(*remaining_limit_));
    *remaining_limit_ -= static_cast<int64_t>(take);
  }

  // Zero-copy view transfer: pass through `Reference()` when slicing the entire
  // chunk, or build a shallow `SelectionVector` slice over `[start_idx, start_idx + take)`.
  if (start_idx == 0 && take == input_count) {
    for (size_t c = 0; c < input.column_count(); ++c) {
      output->data(c).Reference(input.data(c));
    }
  } else {
    SelectionVector sel;
    sel.resize(take);
    for (size_t i = 0; i < take; ++i) {
      sel.indices[i] = static_cast<uint32_t>(start_idx + i);
    }
    for (size_t c = 0; c < input.column_count(); ++c) {
      output->data(c).ReferenceAndSlice(input.data(c), sel, take);
    }
  }

  output->SetCardinality(take);

  // Return `FINISHED` as soon as the limit budget hits 0; `Pipeline::Execute()`
  // forwards this final non-empty slice downstream and then stops pulling.
  if (remaining_limit_.has_value() && *remaining_limit_ == 0) {
    return OperatorResult::FINISHED;
  }
  return OperatorResult::NEED_MORE_INPUT;
}

}  // namespace rocksql
