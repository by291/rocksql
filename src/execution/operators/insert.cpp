// =============================================================================
// execution/operators/insert.cpp — Constraint-Validating MVCC Insert Sink
// =============================================================================

#include "execution/operator.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {

PhysicalInsert::PhysicalInsert(std::shared_ptr<const TableCatalogEntry> table,
                               Transaction* txn, Catalog* catalog)
    : table_(std::move(table)), txn_(txn), catalog_(catalog) {}

Result<SinkResult> PhysicalInsert::Consume(const DataChunk& chunk) {
  if (table_ == nullptr || txn_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalInsert::Consume called with null table, txn, or catalog");
  }

  const size_t total_cols = table_->columns.size();
  const size_t user_col_count =
      (table_->has_hidden_rowid && total_cols > 0) ? (total_cols - 1)
                                                   : total_cols;

  if (chunk.column_count() != user_col_count) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalInsert::Consume: chunk width does not match user columns");
  }

  std::vector<Value> full_row_values;
  std::vector<Value> pk_values;

  for (size_t r = 0; r < chunk.size(); ++r) {
    full_row_values.clear();
    full_row_values.reserve(total_cols);

    // 1. Extract user column values and enforce NOT NULL constraints (23502).
    for (size_t c = 0; c < user_col_count; ++c) {
      const ColumnDef& col_def = table_->columns[c];
      Value val = chunk.data(c).GetValue(r);

      if (!col_def.nullable && val.IsNull()) {
        return Status::Error(
            SqlState::NOT_NULL_VIOLATION,
            "null value in column \"" + col_def.name + "\" of relation \"" +
                table_->table_name + "\" violates not-null constraint");
      }

      if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
        val = Value::Null(col_def.type);
      }

      full_row_values.push_back(std::move(val));
    }

    // 2. Allocate persistent monotonic hidden `_rowid` when the table has no
    // user-defined PRIMARY KEY so every table maps uniformly to PK storage.
    if (table_->has_hidden_rowid) {
      auto rowid_res = catalog_->AllocateRowId(table_->table_id);
      if (!rowid_res.ok()) {
        return rowid_res.status();
      }
      full_row_values.push_back(Value::MakeInt8(rowid_res.value()));
    }

    // 3. Encode the MemComparable logical primary key and check uniqueness
    // against BOTH:
    //   (a) `txn_->HasPendingStatementWrite(pk_key)` for duplicate keys within
    //       the same multi-row `INSERT` (`stmt_write_set_` is hidden from Get),
    //   (b) `txn_->Get(pk_key)` for rows already visible in committed RocksDB
    //       state or earlier statements of this transaction.
    pk_values.clear();
    pk_values.reserve(table_->pk_col_indices.size());
    for (uint32_t pk_idx : table_->pk_col_indices) {
      pk_values.push_back(full_row_values[pk_idx]);
    }

    std::string pk_key =
        KeyCodec::EncodeTableLogicalKey(table_->table_id, pk_values);

    if (txn_->HasPendingStatementWrite(pk_key)) {
      return Status::Error(
          SqlState::UNIQUE_VIOLATION,
          "duplicate key value violates unique constraint \"" +
              table_->table_name + "_pkey\"");
    }

    auto existing = txn_->Get(pk_key);
    if (!existing.ok()) {
      return existing.status();
    }
    if (existing.value().has_value()) {
      return Status::Error(
          SqlState::UNIQUE_VIOLATION,
          "duplicate key value violates unique constraint \"" +
              table_->table_name + "_pkey\"");
    }

    // 4. Encode the live row payload and buffer into `stmt_write_set_`. On any
    // error later in the batch, `Session` calls `RollbackStatement()` + `Abort()`
    // so zero partial rows commit.
    std::string encoded_row =
        RowCodec::EncodeLiveRow(table_->schema_version, full_row_values);
    txn_->BufferPut(std::move(pk_key), std::move(encoded_row),
                    WriteIntent::INSERT);
    ++rows_inserted_;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalInsert::Finalize() { return Status::Ok(); }

}  // namespace rocksql
