// =============================================================================
// execution/operators/delete.cpp — Pessimistic Row-Locking MVCC Delete Sink
// =============================================================================

#include "execution/dml_operators.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "execution/operators/epq_helpers.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {

PhysicalDelete::PhysicalDelete(
    std::shared_ptr<const TableCatalogEntry> table, Transaction* txn,
    std::unique_ptr<BoundExpr> where_predicate, const ExecContext* exec_ctx,
    std::shared_ptr<DmlReturningState> returning_state)
    : table_(std::move(table)),
      txn_(txn),
      where_predicate_(std::move(where_predicate)),
      exec_ctx_(exec_ctx),
      returning_state_(std::move(returning_state)) {
  if (table_ != nullptr) {
    detail::BuildFullTableSchemaTypes(*table_, &full_schema_types_,
                                      &all_col_indices_);
    const size_t total = table_->columns.size();
    user_col_count_ =
        (table_->has_hidden_rowid && total > 0) ? (total - 1) : total;
  }
}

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

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->lock_timeout_ms : 0;

  std::vector<Value> row_vals;
  std::vector<Value> pk_vals;

  for (size_t r = 0; r < chunk.size(); ++r) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    row_vals.clear();
    row_vals.reserve(total_cols);
    for (size_t c = 0; c < total_cols; ++c) {
      row_vals.push_back(chunk.data(c).GetValue(r));
    }

    const std::string old_pk_key =
        detail::EncodePkFromRowValues(*table_, row_vals, &pk_vals);

    const size_t row_lock_mark = txn_->CaptureLockUndoMark();
    auto lock_res = txn_->AcquireRowLock(
        old_pk_key, table_->table_id, RowLockMode::EXCLUSIVE,
        LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }

    auto epq_res = detail::CheckPostLockRow(
        full_schema_types_, all_col_indices_, old_pk_key,
        /*allow_single_table_epq=*/true, where_predicate_.get(), txn_,
        exec_ctx_);
    if (!epq_res.ok()) {
      return epq_res.status();
    }

    if (epq_res.value().action == detail::PostLockCheckAction::SKIP_ROW) {
      txn_->RollbackLocksToMark(row_lock_mark);
      continue;
    }

    std::optional<uint64_t> epq_conflict_ts;
    if (epq_res.value().action == detail::PostLockCheckAction::REFRESHED) {
      // Critical EPQ Index Tombstone Invariant:
      // Replace stale `row_vals` with `fresh_row` so if a concurrent UPDATE
      // changed an indexed column before our lock was granted, DELETE
      // tombstones the NEW secondary/unique index keys (and advances per-key
      // conflict timestamps for both PK and index keys).
      epq_conflict_ts = epq_res.value().commit_ts;
      row_vals = std::move(epq_res.value().fresh_row);
    }

    // Buffer tombstone for the clustered table row PK. Because `TxnIterator`
    // scans `(RocksDB @ read_ts_) MERGE txn_write_set_` and ignores
    // `stmt_write_set_`, buffering deletes in `Consume()` never perturbs the
    // upstream scan.
    if (Status st = txn_->BufferDelete(old_pk_key); !st.ok()) {
      return st;
    }
    if (epq_conflict_ts.has_value()) {
      if (Status st = txn_->RecordReadCommittedConflictTs(old_pk_key,
                                                         *epq_conflict_ts);
          !st.ok()) {
        return st;
      }
    }

    // Buffer tombstones for every attached secondary and unique index entry
    // derived from the authoritative (possibly EPQ-refreshed) `row_vals`.
    for (const IndexCatalogEntry& idx : table_->indexes) {
      const detail::EncodedIndexRecord idx_rec =
          detail::EncodeIndexRecordFromRow(table_->table_id, idx, row_vals,
                                           pk_vals);
      if (Status st = txn_->BufferDelete(idx_rec.key); !st.ok()) {
        return st;
      }
      if (epq_conflict_ts.has_value()) {
        if (Status st = txn_->RecordReadCommittedConflictTs(idx_rec.key,
                                                           *epq_conflict_ts);
            !st.ok()) {
          return st;
        }
      }
    }

    if (returning_state_ != nullptr) {
      returning_state_->AppendRow(
          std::span<const Value>(row_vals.data(), user_col_count_));
    }

    ++rows_deleted_;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalDelete::Finalize() {
  if (returning_state_ != nullptr) {
    returning_state_->MarkFinalized(rows_deleted_);
  }
  return Status::Ok();
}

}  // namespace rocksql
