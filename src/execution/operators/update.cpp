// =============================================================================
// execution/operators/update.cpp — Halloween-Safe Two-Phase MVCC Update Sink
// =============================================================================

#include "execution/operator.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

struct EncodedIndexRecord {
  std::string key;
  std::string val;
  bool is_unique_non_null = false;
};

// Extracts ordered primary-key values and encodes the table logical key.
std::string EncodePkFromRow(const TableCatalogEntry& table,
                            std::span<const Value> row,
                            std::vector<Value>* out_pk_vals) {
  out_pk_vals->clear();
  out_pk_vals->reserve(table.pk_col_indices.size());
  for (uint32_t pk_idx : table.pk_col_indices) {
    out_pk_vals->push_back(row[pk_idx]);
  }
  return KeyCodec::EncodeTableLogicalKey(table.table_id, *out_pk_vals);
}

// Encodes `(logical_key, encoded_val, is_unique_non_null)` for one index on
// `row` given `pk_vals`.
EncodedIndexRecord EncodeIndexFromRow(uint32_t table_id,
                                      const IndexCatalogEntry& idx,
                                      std::span<const Value> row,
                                      std::span<const Value> pk_vals) {
  std::vector<Value> idx_vals;
  std::vector<bool> is_desc;
  idx_vals.reserve(idx.key_columns.size());
  is_desc.reserve(idx.key_columns.size());

  for (const IndexColumnDef& kc : idx.key_columns) {
    idx_vals.push_back(row[kc.col_idx]);
    is_desc.push_back(kc.is_desc);
  }

  EncodedIndexRecord rec;
  if (idx.is_unique) {
    bool has_null = false;
    rec.key = KeyCodec::EncodeUniqueIndexKey(table_id, idx.index_id, idx_vals,
                                             is_desc, pk_vals, &has_null);
    rec.is_unique_non_null = !has_null;
    rec.val = KeyCodec::EncodeIndexValue(rec.is_unique_non_null, pk_vals);
  } else {
    rec.key = KeyCodec::EncodeNonUniqueIndexKey(
        table_id, idx.index_id, idx_vals, is_desc, pk_vals);
    rec.is_unique_non_null = false;
    rec.val = KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_vals);
  }

  return rec;
}

}  // namespace

PhysicalUpdate::PhysicalUpdate(std::shared_ptr<const TableCatalogEntry> table,
                               std::vector<BoundUpdateAssignment> assignments,
                               Transaction* txn,
                               const ExecContext* exec_ctx)
    : table_(std::move(table)),
      assignments_(std::move(assignments)),
      txn_(txn),
      exec_ctx_(exec_ctx) {}

Result<SinkResult> PhysicalUpdate::Consume(const DataChunk& chunk) {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate::Consume called with null table or txn");
  }

  const size_t total_cols = table_->columns.size();
  if (chunk.column_count() != total_cols) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate::Consume: expected full table width chunk");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  // 1. Evaluate every `SET col = expr` expression vectorized over `chunk`.
  std::vector<Vector> assigned_vecs;
  assigned_vecs.reserve(assignments_.size());
  for (const BoundUpdateAssignment& assign : assignments_) {
    if (assign.col_idx >= total_cols || assign.value == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalUpdate::Consume: invalid assignment column or expression");
    }

    const LogicalType target_type = table_->columns[assign.col_idx].type;
    assigned_vecs.emplace_back(target_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(*assign.value, chunk,
                                                 &assigned_vecs.back(),
                                                 exec_ctx_);
        !st.ok()) {
      return st;
    }
  }

  // 2. Materialize `(old_row, new_row)` pairs without writing to `txn_` yet,
  // enforcing `NOT NULL` (`23502`) immediately and deferring statement-wide
  // PK/unique conflict checks to `Finalize()` (making multi-row PK/unique
  // shifts like `UPDATE t SET id = id + 1` completely Halloween-safe).
  pending_updates_.reserve(pending_updates_.size() + row_count);
  for (size_t r = 0; r < row_count; ++r) {
    PendingUpdateRow pending;
    pending.old_row.reserve(total_cols);
    for (size_t c = 0; c < total_cols; ++c) {
      pending.old_row.push_back(chunk.data(c).GetValue(r));
    }

    pending.new_row = pending.old_row;
    for (size_t a = 0; a < assignments_.size(); ++a) {
      const uint32_t col_idx = assignments_[a].col_idx;
      Value val = assigned_vecs[a].GetValue(r);
      if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
        val = Value::Null(table_->columns[col_idx].type);
      }
      pending.new_row[col_idx] = std::move(val);
    }

    for (size_t c = 0; c < total_cols; ++c) {
      const ColumnDef& col_def = table_->columns[c];
      if (!col_def.nullable && pending.new_row[c].IsNull()) {
        return Status::Error(
            SqlState::NOT_NULL_VIOLATION,
            "null value in column \"" + col_def.name + "\" of relation \"" +
                table_->table_name + "\" violates not-null constraint");
      }
    }

    pending_updates_.push_back(std::move(pending));
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalUpdate::Finalize() {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate::Finalize called with null table or txn");
  }

  if (pending_updates_.empty()) {
    return Status::Ok();
  }

  const size_t num_rows = pending_updates_.size();
  const size_t num_indexes = table_->indexes.size();

  struct RowMutationPlan {
    std::string old_pk_key;
    std::string new_pk_key;
    std::string new_encoded_row;
    std::vector<EncodedIndexRecord> old_idx;
    std::vector<EncodedIndexRecord> new_idx;
  };

  std::vector<RowMutationPlan> plans;
  plans.reserve(num_rows);

  std::unordered_set<std::string> vacated_pk_keys;
  std::vector<std::unordered_set<std::string>> vacated_unique_keys(num_indexes);
  std::vector<std::unordered_set<std::string>> vacated_idx_keys(num_indexes);

  std::vector<Value> old_pk_vals;
  std::vector<Value> new_pk_vals;

  // Phase A: Precompute old/new PKs, index keys/values, and the sets of old
  // keys vacated by rows in this statement (`old_key != new_key`).
  for (const PendingUpdateRow& row : pending_updates_) {
    RowMutationPlan plan;
    plan.old_pk_key = EncodePkFromRow(*table_, row.old_row, &old_pk_vals);
    plan.new_pk_key = EncodePkFromRow(*table_, row.new_row, &new_pk_vals);
    plan.new_encoded_row =
        RowCodec::EncodeLiveRow(table_->schema_version, row.new_row);

    if (plan.old_pk_key != plan.new_pk_key) {
      vacated_pk_keys.insert(plan.old_pk_key);
    }

    plan.old_idx.reserve(num_indexes);
    plan.new_idx.reserve(num_indexes);
    for (size_t idx_i = 0; idx_i < num_indexes; ++idx_i) {
      const IndexCatalogEntry& idx = table_->indexes[idx_i];
      EncodedIndexRecord old_rec =
          EncodeIndexFromRow(table_->table_id, idx, row.old_row, old_pk_vals);
      EncodedIndexRecord new_rec =
          EncodeIndexFromRow(table_->table_id, idx, row.new_row, new_pk_vals);

      if (old_rec.key != new_rec.key) {
        vacated_idx_keys[idx_i].insert(old_rec.key);
        if (old_rec.is_unique_non_null) {
          vacated_unique_keys[idx_i].insert(old_rec.key);
        }
      }

      plan.old_idx.push_back(std::move(old_rec));
      plan.new_idx.push_back(std::move(new_rec));
    }

    plans.push_back(std::move(plan));
  }

  // Phase B: Validate PK and unique-index constraints BEFORE buffering any
  // mutation into `txn_`.
  //   - Two updated rows targeting the same PK (or non-NULL unique key) always
  //     fail with `23505`, even if one of the rows started at that key.
  //   - A target key differing from the row's own old key collides with
  //     `txn_->Get(target)` ONLY if that key was NOT vacated by another updated
  //     row in the same statement. Thus `UPDATE items SET id = id + 1` on
  //     {1, 2, 3} succeeds cleanly while `UPDATE items SET id = 2 WHERE id = 1`
  //     raises `23505`.
  {
    std::unordered_set<std::string> seen_target_pks;
    seen_target_pks.reserve(num_rows);

    for (const RowMutationPlan& plan : plans) {
      if (!seen_target_pks.insert(plan.new_pk_key).second) {
        return Status::Error(
            SqlState::UNIQUE_VIOLATION,
            "duplicate key value violates unique constraint \"" +
                table_->table_name + "_pkey\"");
      }

      if (plan.old_pk_key != plan.new_pk_key &&
          !vacated_pk_keys.contains(plan.new_pk_key)) {
        auto existing = txn_->Get(plan.new_pk_key);
        if (!existing.ok()) {
          return existing.status();
        }
        if (existing.value().has_value()) {
          return Status::Error(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint \"" +
                  table_->table_name + "_pkey\"");
        }
      }
    }
  }

  for (size_t idx_i = 0; idx_i < num_indexes; ++idx_i) {
    const IndexCatalogEntry& idx = table_->indexes[idx_i];
    if (!idx.is_unique) {
      continue;
    }

    std::unordered_set<std::string> seen_target_unique;
    seen_target_unique.reserve(num_rows);

    for (const RowMutationPlan& plan : plans) {
      const EncodedIndexRecord& old_rec = plan.old_idx[idx_i];
      const EncodedIndexRecord& new_rec = plan.new_idx[idx_i];
      if (!new_rec.is_unique_non_null) {
        continue;
      }

      if (!seen_target_unique.insert(new_rec.key).second) {
        return Status::Error(
            SqlState::UNIQUE_VIOLATION,
            "duplicate key value violates unique constraint \"" +
                idx.index_name + "\"");
      }

      if (old_rec.key != new_rec.key &&
          !vacated_unique_keys[idx_i].contains(new_rec.key)) {
        auto existing = txn_->Get(new_rec.key);
        if (!existing.ok()) {
          return existing.status();
        }
        if (existing.value().has_value()) {
          return Status::Error(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint \"" +
                  idx.index_name + "\"");
        }
      }
    }
  }

  // Phase C1: Buffer tombstones for all vacated old PK and index keys FIRST so
  // any subsequent `BufferPut` overwriting a vacated key in Phase C2 cleanly
  // transitions to `WriteIntent::UPDATE_OR_DELETE` (and avoids deleting a key
  // written by another row in the same statement).
  for (const RowMutationPlan& plan : plans) {
    if (plan.old_pk_key != plan.new_pk_key) {
      txn_->BufferDelete(plan.old_pk_key);
    }
    for (size_t idx_i = 0; idx_i < num_indexes; ++idx_i) {
      if (plan.old_idx[idx_i].key != plan.new_idx[idx_i].key) {
        txn_->BufferDelete(plan.old_idx[idx_i].key);
      }
    }
  }

  // Phase C2: Buffer puts for all updated rows and changed index entries.
  //   - Keys that already existed in the statement's pre-update snapshot
  //     (unchanged PK, unique index with updated embedded PK value, or keys
  //     vacated by another row in this statement) receive
  //     `WriteIntent::UPDATE_OR_DELETE` for First-Committer-Wins (`40001`).
  //   - Genuinely brand-new PKs or unique keys receive `WriteIntent::INSERT` so
  //     concurrent inserts into the same new key fail with `23505` at commit.
  for (RowMutationPlan& plan : plans) {
    const WriteIntent pk_intent =
        (plan.old_pk_key == plan.new_pk_key ||
         vacated_pk_keys.contains(plan.new_pk_key))
            ? WriteIntent::UPDATE_OR_DELETE
            : WriteIntent::INSERT;
    txn_->BufferPut(std::move(plan.new_pk_key),
                    std::move(plan.new_encoded_row), pk_intent);

    for (size_t idx_i = 0; idx_i < num_indexes; ++idx_i) {
      EncodedIndexRecord& old_rec = plan.old_idx[idx_i];
      EncodedIndexRecord& new_rec = plan.new_idx[idx_i];

      if (old_rec.key == new_rec.key) {
        // Note: on a non-NULL unique index, `key` excludes the PK while `val`
        // embeds `pk_vals`. If PK shifted while the unique key stayed fixed,
        // `old_rec.val != new_rec.val`, so we must refresh the index value!
        if (old_rec.val == new_rec.val) {
          continue;
        }
        txn_->BufferPut(std::move(new_rec.key), std::move(new_rec.val),
                        WriteIntent::UPDATE_OR_DELETE);
      } else {
        const WriteIntent idx_intent =
            vacated_idx_keys[idx_i].contains(new_rec.key)
                ? WriteIntent::UPDATE_OR_DELETE
                : WriteIntent::INSERT;
        txn_->BufferPut(std::move(new_rec.key), std::move(new_rec.val),
                        idx_intent);
      }
    }
  }

  rows_updated_ = num_rows;
  pending_updates_.clear();
  return Status::Ok();
}

}  // namespace rocksql
