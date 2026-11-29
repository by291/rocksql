// =============================================================================
// execution/operators/sort.cpp — Blocking Sort Breaker (`SortSink` & `SortSource`)
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// SortSink
// -----------------------------------------------------------------------------

SortSink::SortSink(std::shared_ptr<SortState> state,
                   std::vector<BoundOrderByItem> order_by,
                   std::vector<LogicalType> schema_types,
                   const ExecContext* exec_ctx)
    : state_(std::move(state)),
      order_by_(std::move(order_by)),
      schema_types_(std::move(schema_types)),
      exec_ctx_(exec_ctx) {
  if (state_ != nullptr) {
    state_->is_desc.reserve(order_by_.size());
    state_->nulls_first.reserve(order_by_.size());
    for (const BoundOrderByItem& ob : order_by_) {
      state_->is_desc.push_back(ob.is_desc);
      state_->nulls_first.push_back(ob.nulls_first);
    }
  }
}

Result<SinkResult> SortSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SortSink::Consume called with null state");
  }

  const size_t col_count = chunk.column_count();
  if (col_count != schema_types_.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SortSink::Consume: chunk column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  // Evaluate every `ORDER BY` key expression across the incoming batch once.
  std::vector<Vector> key_vecs;
  key_vecs.reserve(order_by_.size());
  for (const BoundOrderByItem& ob : order_by_) {
    if (ob.expr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SortSink::Consume encountered null order_by expr");
    }
    key_vecs.emplace_back(ob.expr->return_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(*ob.expr, chunk,
                                                 &key_vecs.back(), exec_ctx_);
        !st.ok()) {
      return st;
    }
  }

  // Materialize payload rows together with their evaluated sort key tuples.
  state_->payload_rows.reserve(state_->payload_rows.size() + row_count);
  state_->sort_keys.reserve(state_->sort_keys.size() + row_count);

  for (size_t r = 0; r < row_count; ++r) {
    std::vector<Value> keys;
    keys.reserve(key_vecs.size());
    for (const Vector& kv : key_vecs) {
      keys.push_back(kv.GetValue(r));
    }

    state_->payload_rows.push_back(ExtractChunkRow(chunk, r, schema_types_));
    state_->sort_keys.push_back(std::move(keys));
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status SortSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SortSink::Finalize called with null state");
  }

  if (state_->finalized) {
    return Status::Ok();
  }

  const size_t n = state_->payload_rows.size();
  std::vector<size_t> perm(n);
  std::iota(perm.begin(), perm.end(), 0);

  // Sort an index permutation via `std::stable_sort` so equal keys preserve
  // arrival order and large row vectors are never swapped during sorting.
  // Each key column respects exact PostgreSQL NULL placement (`ASC NULLS LAST`,
  // `DESC NULLS FIRST`, or explicit `NULLS FIRST/LAST` overrides).
  const auto& keys = state_->sort_keys;
  const auto& is_desc = state_->is_desc;
  const auto& nulls_first = state_->nulls_first;
  const size_t num_keys = is_desc.size();

  std::stable_sort(perm.begin(), perm.end(),
                   [&](size_t lhs, size_t rhs) noexcept {
                     const auto& lk = keys[lhs];
                     const auto& rk = keys[rhs];
                     for (size_t k = 0; k < num_keys; ++k) {
                       const int cmp = CompareSortValues(lk[k], rk[k],
                                                         is_desc[k],
                                                         nulls_first[k]);
                       if (cmp != 0) {
                         return cmp < 0;
                       }
                     }
                     return false;
                   });

  // Materialize sorted order in one O(n) move pass and release sort key memory.
  std::vector<std::vector<Value>> sorted;
  sorted.reserve(n);
  for (size_t idx : perm) {
    sorted.push_back(std::move(state_->payload_rows[idx]));
  }
  state_->payload_rows = std::move(sorted);
  std::vector<std::vector<Value>>{}.swap(state_->sort_keys);

  state_->finalized = true;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// SortSource
// -----------------------------------------------------------------------------

SortSource::SortSource(std::shared_ptr<SortState> state,
                       std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Result<SourceResult> SortSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SortSource::GetData called with unfinalized state");
  }
  return EmitMaterializedRows(state_->payload_rows, output_types_.size(),
                              &cursor_, chunk);
}

}  // namespace rocksql
