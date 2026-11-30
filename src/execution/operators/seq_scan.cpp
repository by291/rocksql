// =============================================================================
// execution/operators/seq_scan.cpp — MVCC Vectorized Sequential Table Scan
// =============================================================================

#include "execution/scan_operators.hpp"

#include <utility>

#include "catalog/catalog.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {

PhysicalSeqScan::PhysicalSeqScan(
    std::shared_ptr<const TableCatalogEntry> table,
    std::vector<uint32_t> projected_col_indices, const Transaction* txn)
    : table_(std::move(table)),
      projected_col_indices_(std::move(projected_col_indices)),
      txn_(txn) {
  if (table_ != nullptr) {
    full_schema_types_.reserve(table_->columns.size());
    for (const ColumnDef& col : table_->columns) {
      full_schema_types_.push_back(col.type);
    }

    output_types_.reserve(projected_col_indices_.size());
    for (uint32_t col_idx : projected_col_indices_) {
      if (col_idx < table_->columns.size()) {
        output_types_.push_back(table_->columns[col_idx].type);
      } else {
        output_types_.push_back(LogicalType{TypeId::INVALID});
      }
    }
  }
}

PhysicalSeqScan::~PhysicalSeqScan() = default;

void PhysicalSeqScan::Close() noexcept { iter_.reset(); }

Result<SourceResult> PhysicalSeqScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::GetData called with null chunk, table, or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan: projected column index out of bounds");
    }
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::GetData: chunk column count mismatch");
  }

  chunk->Reset();

  if (!initialized_) {
    const std::string table_prefix =
        KeyCodec::EncodeTablePrefix(table_->table_id);
    iter_ = txn_->ScanPrefix(table_prefix);
    if (!iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan failed to open MVCC prefix iterator");
    }
    initialized_ = true;
  }

  if (!iter_->status().ok()) {
    return iter_->status();
  }

  size_t row_count = 0;
  while (row_count < kStandardVectorSize && iter_->Valid()) {
    // Decode only the pruned columns retained by Planner's column-pruning pass.
    // Note: `projected_col_indices_` may be empty (e.g., `SELECT 1 FROM t`), in
    // which case `DecodeRow` still validates the row header while `row_count`
    // advances so downstream `PhysicalProjection` receives accurate cardinality.
    auto decoded = RowCodec::DecodeRow(iter_->Value(), full_schema_types_,
                                       projected_col_indices_);
    if (!decoded.ok()) {
      return decoded.status();
    }

    const std::vector<Value>& row_vals = decoded.value();
    for (size_t c = 0; c < row_vals.size(); ++c) {
      chunk->data(c).SetValue(row_count, row_vals[c]);
    }

    ++row_count;
    iter_->Next();
    if (!iter_->status().ok()) {
      return iter_->status();
    }
  }

  if (row_count == 0) {
    iter_.reset();
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(row_count);
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql
