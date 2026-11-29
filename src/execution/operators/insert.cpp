// =============================================================================
// execution/operators/insert.cpp — Constraint & Index-Aware MVCC Insert Sink
// =============================================================================

#include "execution/dml_operators.hpp"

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
  std::vector<Value> idx_values;
  std::vector<bool> idx_is_desc;

  struct StagedIndexPut {
    std::string key;
    std::string value;
  };
  std::vector<StagedIndexPut> staged_index_puts;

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

    auto pending_pk = txn_->HasPendingStatementWrite(pk_key);
    if (!pending_pk.ok()) {
      return pending_pk.status();
    }
    if (pending_pk.value()) {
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

    // 4. Encode and validate every secondary and unique index entry for this
    // row BEFORE buffering anything into `stmt_write_set_` for the current row.
    // Unique indexes containing any NULL column receive a `0x00` discriminator
    // with appended PK so multiple NULL rows remain distinct per PostgreSQL,
    // while all-non-NULL unique keys (`0x01`) omit PK and enforce `23505`
    // against both `stmt_write_set_` and `txn_->Get()`.
    staged_index_puts.clear();
    staged_index_puts.reserve(table_->indexes.size());

    for (const IndexCatalogEntry& idx : table_->indexes) {
      idx_values.clear();
      idx_is_desc.clear();
      idx_values.reserve(idx.key_columns.size());
      idx_is_desc.reserve(idx.key_columns.size());

      for (const IndexColumnDef& kc : idx.key_columns) {
        idx_values.push_back(full_row_values[kc.col_idx]);
        idx_is_desc.push_back(kc.is_desc);
      }

      if (idx.is_unique) {
        bool has_null = false;
        std::string idx_key = KeyCodec::EncodeUniqueIndexKey(
            table_->table_id, idx.index_id, idx_values, idx_is_desc, pk_values,
            &has_null);

        if (!has_null) {
          auto pending_idx = txn_->HasPendingStatementWrite(idx_key);
          if (!pending_idx.ok()) {
            return pending_idx.status();
          }
          if (pending_idx.value()) {
            return Status::Error(
                SqlState::UNIQUE_VIOLATION,
                "duplicate key value violates unique constraint \"" +
                    idx.index_name + "\"");
          }

          auto existing_idx = txn_->Get(idx_key);
          if (!existing_idx.ok()) {
            return existing_idx.status();
          }
          if (existing_idx.value().has_value()) {
            return Status::Error(
                SqlState::UNIQUE_VIOLATION,
                "duplicate key value violates unique constraint \"" +
                    idx.index_name + "\"");
          }
        }

        std::string idx_val = KeyCodec::EncodeIndexValue(
            /*is_unique_non_null=*/!has_null, pk_values);
        staged_index_puts.push_back(
            StagedIndexPut{std::move(idx_key), std::move(idx_val)});
      } else {
        std::string idx_key = KeyCodec::EncodeNonUniqueIndexKey(
            table_->table_id, idx.index_id, idx_values, idx_is_desc, pk_values);
        std::string idx_val =
            KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_values);
        staged_index_puts.push_back(
            StagedIndexPut{std::move(idx_key), std::move(idx_val)});
      }
    }

    // 5. Encode the live row payload and buffer PK + all index entries into
    // `stmt_write_set_` with `WriteIntent::INSERT` so commit-time conflict
    // detection enforces concurrent `23505` on both PK and unique indexes.
    std::string encoded_row =
        RowCodec::EncodeLiveRow(table_->schema_version, full_row_values);
    if (Status st = txn_->BufferPut(std::move(pk_key), std::move(encoded_row),
                                    WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
    for (StagedIndexPut& idx_put : staged_index_puts) {
      if (Status st = txn_->BufferPut(std::move(idx_put.key),
                                      std::move(idx_put.value),
                                      WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
    }

    ++rows_inserted_;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalInsert::Finalize() { return Status::Ok(); }

}  // namespace rocksql
