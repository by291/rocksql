// =============================================================================
// execution/operators/update.cpp — Pessimistic Row-Locking MVCC Update Sink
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
#include "execution/operators/epq_helpers.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

Status EvaluateAssignmentsOverChunk(
    const TableCatalogEntry& table,
    std::span<const BoundUpdateAssignment> assignments, const DataChunk& chunk,
    const ExecContext* exec_ctx, std::vector<Vector>* out_vecs) {
  const size_t total_cols = table.columns.size();
  const size_t row_count = chunk.size();
  out_vecs->clear();
  out_vecs->reserve(assignments.size());

  for (const BoundUpdateAssignment& assign : assignments) {
    if (assign.col_idx >= total_cols || assign.value == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalUpdate::Consume: invalid assignment column or expression");
    }

    const LogicalType target_type = table.columns[assign.col_idx].type;
    out_vecs->emplace_back(target_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(*assign.value, chunk,
                                                 &out_vecs->back(), exec_ctx);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status ApplyAssignedValuesAndCheckNotNull(
    const TableCatalogEntry& table,
    std::span<const BoundUpdateAssignment> assignments,
    std::span<const Vector> assigned_vecs, size_t vec_row,
    std::span<const Value> old_row, std::vector<Value>* out_new_row) {
  const size_t total_cols = table.columns.size();
  out_new_row->assign(old_row.begin(), old_row.end());

  for (size_t a = 0; a < assignments.size(); ++a) {
    const uint32_t col_idx = assignments[a].col_idx;
    Value val = assigned_vecs[a].GetValue(vec_row);
    if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
      val = Value::Null(table.columns[col_idx].type);
    }
    (*out_new_row)[col_idx] = std::move(val);
  }

  for (size_t c = 0; c < total_cols; ++c) {
    const ColumnDef& col_def = table.columns[c];
    if (!col_def.nullable && (*out_new_row)[c].IsNull()) {
      return Status::Error(
          SqlState::NOT_NULL_VIOLATION,
          "null value in column \"" + col_def.name + "\" of relation \"" +
              table.table_name + "\" violates not-null constraint");
    }
  }

  return Status::Ok();
}

}  // namespace

PhysicalUpdate::PhysicalUpdate(std::shared_ptr<const TableCatalogEntry> table,
                               std::vector<BoundUpdateAssignment> assignments,
                               Transaction* txn,
                               std::unique_ptr<BoundExpr> where_predicate,
                               const ExecContext* exec_ctx)
    : table_(std::move(table)),
      assignments_(std::move(assignments)),
      txn_(txn),
      where_predicate_(std::move(where_predicate)),
      exec_ctx_(exec_ctx) {
  if (table_ != nullptr) {
    detail::BuildFullTableSchemaTypes(*table_, &full_schema_types_,
                                      &all_col_indices_);
  }
}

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

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->lock_timeout_ms : 0;

  // Phase 1: Acquire an EXCLUSIVE row lock on every candidate `old_pk_key`
  // BEFORE evaluating `SET` assignments so:
  //   - `REPEATABLE READ` immediately detects concurrent updates (`40001`).
  //   - `READ COMMITTED` skips rows concurrently deleted or moved out of
  //     `WHERE` (avoiding spurious `SET` faults such as `/ 0` on skipped rows)
  //     and re-evaluates `SET` against the fresh committed row.
  struct RowEvalPrep {
    bool skipped = false;
    bool epq_refreshed = false;
    std::vector<Value> fresh_row;
  };
  std::vector<RowEvalPrep> prep(row_count);
  std::vector<uint32_t> unrefreshed_rows;
  unrefreshed_rows.reserve(row_count);
  bool any_skipped = false;
  bool any_epq_refreshed = false;

  std::vector<Value> pk_vals;
  pk_vals.reserve(table_->pk_col_indices.size());

  for (size_t r = 0; r < row_count; ++r) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    pk_vals.clear();
    for (uint32_t pk_idx : table_->pk_col_indices) {
      pk_vals.push_back(chunk.data(pk_idx).GetValue(r));
    }
    const std::string old_pk_key =
        KeyCodec::EncodeTableLogicalKey(table_->table_id, pk_vals);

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

    switch (epq_res.value().action) {
      case detail::PostLockCheckAction::SKIP_ROW:
        txn_->RollbackLocksToMark(row_lock_mark);
        prep[r].skipped = true;
        any_skipped = true;
        break;

      case detail::PostLockCheckAction::REFRESHED:
        if (Status st = txn_->RecordReadCommittedConflictTs(
                old_pk_key, epq_res.value().commit_ts);
            !st.ok()) {
          return st;
        }
        if (Status st = detail::RecordRowIndexConflictTs(
                *table_, epq_res.value().fresh_row, pk_vals,
                epq_res.value().commit_ts, txn_);
            !st.ok()) {
          return st;
        }
        prep[r].epq_refreshed = true;
        prep[r].fresh_row = std::move(epq_res.value().fresh_row);
        any_epq_refreshed = true;
        break;

      case detail::PostLockCheckAction::KEEP_ORIGINAL:
        unrefreshed_rows.push_back(static_cast<uint32_t>(r));
        break;
    }
  }

  // Phase 2: Evaluate `SET` assignments and enforce `NOT NULL` (`23502`),
  // buffering `(old_row, new_row)` into `pending_updates_` without mutating
  // `txn_` yet (preserving Halloween safety and atomic PK shifts).
  if (!any_skipped && !any_epq_refreshed) {
    // Uncontended vectorized fast path over the full incoming chunk.
    std::vector<Vector> assigned_vecs;
    if (Status st = EvaluateAssignmentsOverChunk(
            *table_, assignments_, chunk, exec_ctx_, &assigned_vecs);
        !st.ok()) {
      return st;
    }

    pending_updates_.reserve(pending_updates_.size() + row_count);
    for (size_t r = 0; r < row_count; ++r) {
      PendingUpdateRow pending;
      pending.old_row.reserve(total_cols);
      for (size_t c = 0; c < total_cols; ++c) {
        pending.old_row.push_back(chunk.data(c).GetValue(r));
      }

      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, assigned_vecs, r, pending.old_row,
              &pending.new_row);
          !st.ok()) {
        return st;
      }
      pending_updates_.push_back(std::move(pending));
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  // Contended EPQ path: slice surviving non-refreshed rows into one vectorized
  // batch, and evaluate `SET` per row on a 1-row `DataChunk` for concurrently
  // updated rows so `SET bal = bal + 10` sees `fresh_row` values (`150 -> 160`).
  std::vector<Vector> fast_assigned_vecs;
  if (!unrefreshed_rows.empty()) {
    DataChunk fast_chunk;
    fast_chunk.Initialize(full_schema_types_, unrefreshed_rows.size());
    SelectionVector fast_sel{unrefreshed_rows};
    for (size_t c = 0; c < total_cols; ++c) {
      fast_chunk.data(c).ReferenceAndSlice(chunk.data(c), fast_sel,
                                           unrefreshed_rows.size());
    }
    fast_chunk.SetCardinality(unrefreshed_rows.size());
    if (Status st = EvaluateAssignmentsOverChunk(
            *table_, assignments_, fast_chunk, exec_ctx_, &fast_assigned_vecs);
        !st.ok()) {
      return st;
    }
  }

  DataChunk epq_chunk;
  std::vector<Vector> epq_assigned_vecs;
  pending_updates_.reserve(pending_updates_.size() + row_count);

  for (size_t r = 0, fast_idx = 0; r < row_count; ++r) {
    if (prep[r].skipped) {
      continue;
    }

    PendingUpdateRow pending;
    if (!prep[r].epq_refreshed) {
      pending.old_row.reserve(total_cols);
      for (size_t c = 0; c < total_cols; ++c) {
        pending.old_row.push_back(chunk.data(c).GetValue(r));
      }
      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, fast_assigned_vecs, fast_idx++,
              pending.old_row, &pending.new_row);
          !st.ok()) {
        return st;
      }
    } else {
      pending.old_row = std::move(prep[r].fresh_row);
      detail::PopulateOneRowChunk(full_schema_types_, pending.old_row,
                                  &epq_chunk);
      if (Status st = EvaluateAssignmentsOverChunk(
              *table_, assignments_, epq_chunk, exec_ctx_, &epq_assigned_vecs);
          !st.ok()) {
        return st;
      }
      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, epq_assigned_vecs, /*vec_row=*/0,
              pending.old_row, &pending.new_row);
          !st.ok()) {
        return st;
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
    std::vector<detail::EncodedIndexRecord> old_idx;
    std::vector<detail::EncodedIndexRecord> new_idx;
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
    plan.old_pk_key =
        detail::EncodePkFromRowValues(*table_, row.old_row, &old_pk_vals);
    plan.new_pk_key =
        detail::EncodePkFromRowValues(*table_, row.new_row, &new_pk_vals);
    plan.new_encoded_row =
        RowCodec::EncodeLiveRow(table_->schema_version, row.new_row);

    if (plan.old_pk_key != plan.new_pk_key) {
      vacated_pk_keys.insert(plan.old_pk_key);
    }

    plan.old_idx.reserve(num_indexes);
    plan.new_idx.reserve(num_indexes);
    for (size_t idx_i = 0; idx_i < num_indexes; ++idx_i) {
      const IndexCatalogEntry& idx = table_->indexes[idx_i];
      detail::EncodedIndexRecord old_rec = detail::EncodeIndexRecordFromRow(
          table_->table_id, idx, row.old_row, old_pk_vals);
      detail::EncodedIndexRecord new_rec = detail::EncodeIndexRecordFromRow(
          table_->table_id, idx, row.new_row, new_pk_vals);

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

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->lock_timeout_ms : 0;

  // Phase B: Lock destination PKs and validate PK / unique-index constraints
  // BEFORE buffering any mutation into `txn_`.
  //   - When a row changes PK (`new_pk_key != old_pk_key`), acquire an
  //     EXCLUSIVE lock on `new_pk_key` first so concurrent writers targeting
  //     the same destination PK serialize orderly (with deadlock/timeout
  //     support), leaving `txn_->Get(new_pk_key)` + `Commit()`'s
  //     `WriteIntent::INSERT` `23505` validation intact.
  //   - Two updated rows targeting the same PK (or non-NULL unique key) always
  //     fail with `23505`, even if one of the rows started at that key.
  //   - A target key differing from the row's own old key collides with
  //     `txn_->Get(target)` ONLY if that key was NOT vacated by another updated
  //     row in the same statement.
  // Phase B: Validate destination PK and UNIQUE index constraints across the
  // entire statement before writing anything.
  //
  // Check whether a non-vacated destination PK or unique-index key currently
  // exists:
  //   - If the current transaction already wrote `key` in an earlier statement,
  //     `txn_->Get(key)` reflects our own RYOW state (live insert or tombstone).
  //   - Under `REPEATABLE_READ`, snapshot visibility (`txn_->Get`) governs
  //     pre-commit uniqueness checks (concurrent inserts are still caught at
  //     `Commit()` with `23505`).
  //   - Under `READ_COMMITTED`, after waiting on row locks and running EPQ, a
  //     concurrent transaction may have tombstoned (or inserted) `key` after
  //     this statement's initial `read_ts_`. Reading the latest committed
  //     version prevents both false `23505` when reusing a newly vacated key
  //     and deferred `23505` on a concurrently inserted key.
  auto key_exists_for_unique_check =
      [&](const std::string& key) -> Result<bool> {
    auto has_local = txn_->HasLocalWrite(key);
    if (!has_local.ok()) {
      return has_local.status();
    }
    if (has_local.value() ||
        txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
      auto existing = txn_->Get(key);
      if (!existing.ok()) {
        return existing.status();
      }
      return existing.value().has_value();
    }

    auto latest = txn_->GetLatestCommittedRow(key);
    if (!latest.ok()) {
      return latest.status();
    }
    return latest.value().exists && !latest.value().is_tombstone;
  };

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

      if (plan.old_pk_key != plan.new_pk_key) {
        if (exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        auto dst_lock = txn_->AcquireRowLock(
            plan.new_pk_key, table_->table_id, RowLockMode::EXCLUSIVE,
            LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
        if (!dst_lock.ok()) {
          return dst_lock.status();
        }
      }

      if (plan.old_pk_key != plan.new_pk_key &&
          !vacated_pk_keys.contains(plan.new_pk_key)) {
        auto exists = key_exists_for_unique_check(plan.new_pk_key);
        if (!exists.ok()) {
          return exists.status();
        }
        if (exists.value()) {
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
      const detail::EncodedIndexRecord& old_rec = plan.old_idx[idx_i];
      const detail::EncodedIndexRecord& new_rec = plan.new_idx[idx_i];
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
        auto exists = key_exists_for_unique_check(new_rec.key);
        if (!exists.ok()) {
          return exists.status();
        }
        if (exists.value()) {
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
  // transitions to `WriteIntent::UPDATE_OR_DELETE`.
  for (const RowMutationPlan& plan : plans) {
    if (plan.old_pk_key != plan.new_pk_key) {
      if (Status st = txn_->BufferDelete(plan.old_pk_key); !st.ok()) {
        return st;
      }
    }
    for (size_t idx_i = 0; idx_i < num_indexes; ++idx_i) {
      if (plan.old_idx[idx_i].key != plan.new_idx[idx_i].key) {
        if (Status st = txn_->BufferDelete(plan.old_idx[idx_i].key); !st.ok()) {
          return st;
        }
      }
    }
  }

  // Phase C2: Buffer puts for all updated rows and changed index entries.
  for (RowMutationPlan& plan : plans) {
    const WriteIntent pk_intent =
        (plan.old_pk_key == plan.new_pk_key ||
         vacated_pk_keys.contains(plan.new_pk_key))
            ? WriteIntent::UPDATE_OR_DELETE
            : WriteIntent::INSERT;
    if (Status st = txn_->BufferPut(std::move(plan.new_pk_key),
                                    std::move(plan.new_encoded_row), pk_intent);
        !st.ok()) {
      return st;
    }

    for (size_t idx_i = 0; idx_i < num_indexes; ++idx_i) {
      detail::EncodedIndexRecord& old_rec = plan.old_idx[idx_i];
      detail::EncodedIndexRecord& new_rec = plan.new_idx[idx_i];

      if (old_rec.key == new_rec.key) {
        if (old_rec.val == new_rec.val) {
          continue;
        }
        if (Status st = txn_->BufferPut(std::move(new_rec.key),
                                        std::move(new_rec.val),
                                        WriteIntent::UPDATE_OR_DELETE);
            !st.ok()) {
          return st;
        }
      } else {
        const WriteIntent idx_intent =
            vacated_idx_keys[idx_i].contains(new_rec.key)
                ? WriteIntent::UPDATE_OR_DELETE
                : WriteIntent::INSERT;
        if (Status st = txn_->BufferPut(std::move(new_rec.key),
                                        std::move(new_rec.val), idx_intent);
            !st.ok()) {
          return st;
        }
      }
    }
  }

  rows_updated_ = num_rows;
  pending_updates_.clear();
  return Status::Ok();
}

}  // namespace rocksql
