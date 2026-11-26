// =============================================================================
// execution/operators/delete.cpp — Index-Aware MVCC Delete Sink
// =============================================================================

#include "execution/operator.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "storage/key_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {

PhysicalDelete::PhysicalDelete(std::shared_ptr<const TableCatalogEntry> table,
                               Transaction* txn)
    : table_(std::move(table)), txn_(txn) {}

Result<SinkResult> PhysicalDelete::Consume(const DataChunk& chunk) {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalDelete::Consume called with null table or txn");
  }

  const size_t total_cols = table_->columns.size();
  if (chunk.column_count() != total_cols) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalDelete::Consume: expected full table width chunk");
  }

  std::vector<Value> row_vals;
  std::vector<Value> pk_vals;
  std::vector<Value> idx_vals;
  std::vector<bool> idx_is_desc;

  for (size_t r = 0; r < chunk.size(); ++r) {
    row_vals.clear();
    row_vals.reserve(total_cols);
    for (size_t c = 0; c < total_cols; ++c) {
      row_vals.push_back(chunk.data(c).GetValue(r));
    }

    pk_vals.clear();
    pk_vals.reserve(table_->pk_col_indices.size());
    for (uint32_t pk_idx : table_->pk_col_indices) {
      pk_vals.push_back(row_vals[pk_idx]);
    }

    // Buffer tombstone for the clustered table row PK. Because `TxnIterator`
    // scans `(RocksDB @ read_ts_) MERGE txn_write_set_` and ignores
    // `stmt_write_set_`, buffering deletes in `Consume()` never perturbs the
    // upstream scan.
    txn_->BufferDelete(
        KeyCodec::EncodeTableLogicalKey(table_->table_id, pk_vals));

    // Buffer tombstones for every attached secondary and unique index entry.
    for (const IndexCatalogEntry& idx : table_->indexes) {
      idx_vals.clear();
      idx_is_desc.clear();
      idx_vals.reserve(idx.key_columns.size());
      idx_is_desc.reserve(idx.key_columns.size());

      for (const IndexColumnDef& kc : idx.key_columns) {
        idx_vals.push_back(row_vals[kc.col_idx]);
        idx_is_desc.push_back(kc.is_desc);
      }

      if (idx.is_unique) {
        bool has_null = false;
        txn_->BufferDelete(KeyCodec::EncodeUniqueIndexKey(
            table_->table_id, idx.index_id, idx_vals, idx_is_desc, pk_vals,
            &has_null));
      } else {
        txn_->BufferDelete(KeyCodec::EncodeNonUniqueIndexKey(
            table_->table_id, idx.index_id, idx_vals, idx_is_desc, pk_vals));
      }
    }

    ++rows_deleted_;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalDelete::Finalize() { return Status::Ok(); }

}  // namespace rocksql
