// =============================================================================
// execution/operators/distinct.cpp — Hash Duplicate Elimination Breaker
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "execution/tuple_utils.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// DistinctSink
// -----------------------------------------------------------------------------

DistinctSink::DistinctSink(std::shared_ptr<DistinctState> state,
                           std::vector<LogicalType> schema_types)
    : state_(std::move(state)), schema_types_(std::move(schema_types)) {}

Result<SinkResult> DistinctSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DistinctSink::Consume called with null state");
  }

  const size_t col_count = chunk.column_count();
  if (col_count != schema_types_.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DistinctSink::Consume: chunk column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  std::string key_buf;
  for (size_t r = 0; r < row_count; ++r) {
    // Encode the full tuple via `KeyCodec::EncodeValueAsc` per column so
    // PostgreSQL distinctness (`NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`,
    // and embedded `\0` in `TEXT`) matches storage/index semantics identically.
    EncodeTupleKey(chunk, r, &key_buf);
    if (!state_->seen_keys.insert(key_buf).second) {
      continue;
    }

    state_->rows.push_back(ExtractChunkRow(chunk, r, schema_types_));
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status DistinctSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DistinctSink::Finalize called with null state");
  }

  // Release hash-set bucket memory once deduplication is complete.
  std::unordered_set<std::string>{}.swap(state_->seen_keys);
  state_->finalized = true;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// DistinctSource
// -----------------------------------------------------------------------------

DistinctSource::DistinctSource(std::shared_ptr<DistinctState> state,
                               std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Result<SourceResult> DistinctSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DistinctSource::GetData called with unfinalized state");
  }
  return EmitMaterializedRows(state_->rows, output_types_.size(), &cursor_,
                              chunk);
}

}  // namespace rocksql
