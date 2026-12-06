// =============================================================================
// execution/operators/virtual_scan.cpp — Vectorized Virtual `pg_catalog` Scan
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace rocksql {

PhysicalVirtualScan::PhysicalVirtualScan(
    const VirtualTable* table, std::vector<uint32_t> projected_col_indices,
    const Catalog* catalog, const ExecContext* exec_ctx)
    : virtual_table_(table),
      projected_col_indices_(std::move(projected_col_indices)),
      catalog_(catalog),
      exec_ctx_(exec_ctx) {
  output_types_.reserve(projected_col_indices_.size());
  for (uint32_t col_idx : projected_col_indices_) {
    if (virtual_table_ != nullptr && col_idx < virtual_table_->columns.size()) {
      output_types_.push_back(virtual_table_->columns[col_idx].type);
    } else {
      output_types_.push_back(LogicalType{TypeId::INVALID});
    }
  }
}

Result<SourceResult> PhysicalVirtualScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || catalog_ == nullptr || virtual_table_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalVirtualScan::GetData called with null chunk, catalog, or "
        "virtual table");
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= virtual_table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalVirtualScan: projected column index out of bounds");
    }
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalVirtualScan::GetData: chunk column count mismatch");
  }

  chunk->Reset();

  // Lazily snapshot live catalog state once on first pull so all output chunks
  // observe a consistent point-in-time view of `Catalog`.
  if (!materialized_) {
    const CatalogView cat_view =
        (exec_ctx_ != nullptr && exec_ctx_->services.catalog != nullptr)
            ? exec_ctx_->CatalogView()
            : CatalogView(catalog_);
    rows_ = MaterializeVirtualTableRows(virtual_table_, cat_view,
                                        projected_col_indices_);
    materialized_ = true;
  }

  if (row_cursor_ >= rows_.size()) {
    return SourceResult::FINISHED;
  }

  const size_t remaining = rows_.size() - row_cursor_;
  const size_t batch_size = std::min(remaining, kStandardVectorSize);

  // Supports 0-column pruning (`SELECT COUNT(*) FROM pg_catalog.pg_class`)
  // seamlessly: inner column loop runs 0 times while `SetCardinality` still
  // communicates exact batch cardinality downstream.
  for (size_t out_row = 0; out_row < batch_size; ++out_row) {
    const std::vector<Value>& row_vals = rows_[row_cursor_ + out_row];
    for (size_t c = 0; c < row_vals.size(); ++c) {
      chunk->data(c).SetValue(out_row, row_vals[c]);
    }
  }

  row_cursor_ += batch_size;
  chunk->SetCardinality(batch_size);
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql
