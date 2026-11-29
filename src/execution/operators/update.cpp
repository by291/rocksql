// =============================================================================
// execution/operators/update.cpp — Two-Path MVCC Update Sink
// =============================================================================

#include "execution/dml_operators.hpp"
#include "execution/operators/update_plan_buffer.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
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

// =============================================================================
// PhysicalUpdate
// =============================================================================

PhysicalUpdate::PhysicalUpdate(
    std::shared_ptr<const TableCatalogEntry> table,
    std::vector<BoundUpdateAssignment> assignments, Transaction* txn,
    std::unique_ptr<BoundExpr> where_predicate, const ExecContext* exec_ctx,
    std::shared_ptr<DmlReturningState> returning_state)
    : table_(std::move(table)),
      assignments_(std::move(assignments)),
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
    user_col_indices_.reserve(user_col_count_);
    for (size_t c = 0; c < user_col_count_; ++c) {
      user_col_indices_.push_back(static_cast<uint32_t>(c));
    }

    std::vector<bool> assigned_col_mask(table_->columns.size(), false);
    for (const BoundUpdateAssignment& assign : assignments_) {
      if (assign.col_idx < assigned_col_mask.size()) {
        assigned_col_mask[assign.col_idx] = true;
      }
    }

    for (uint32_t pk_idx : table_->pk_col_indices) {
      if (pk_idx < assigned_col_mask.size() && assigned_col_mask[pk_idx]) {
        modifies_pk_ = true;
        break;
      }
    }

    for (size_t idx_i = 0; idx_i < table_->indexes.size(); ++idx_i) {
      const IndexCatalogEntry& idx = table_->indexes[idx_i];
      bool idx_col_modified = false;
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (kc.col_idx < assigned_col_mask.size() &&
            assigned_col_mask[kc.col_idx]) {
          idx_col_modified = true;
          break;
        }
      }
      if (idx.is_unique && idx_col_modified) {
        modifies_unique_index_ = true;
      }
      // Modifying the primary key changes every index's embedded `pk_vals`
      // (both key suffix on non-unique / NULL-unique entries and value payload
      // on non-NULL unique entries), so untouched indexes can be skipped ONLY
      // when neither PK nor that index's columns are updated.
      if (modifies_pk_ || idx_col_modified) {
        affected_index_indices_.push_back(idx_i);
      }
    }

    if (txn_ != nullptr && (modifies_pk_ || modifies_unique_index_)) {
      slow_path_buffer_ = std::make_unique<UpdatePlanBuffer>(
          table_.get(), txn_, modifies_pk_, affected_index_indices_);
    }
  }
}

PhysicalUpdate::~PhysicalUpdate() {
  if (slow_path_buffer_ != nullptr) {
    slow_path_buffer_->Reset();
  }
}

Status PhysicalUpdate::ApplyStreamingUpdateRow(std::span<const Value> old_row,
                                               std::span<const Value> new_row,
                                               std::vector<Value>* pk_vals) {
  // Fast-path invariant: `!modifies_pk_ && !modifies_unique_index_`, so
  // `old_pk_key == new_pk_key`, no unique index keys change, and every
  // affected non-unique index key includes immutable `pk_vals`, preventing
  // intra-statement collisions. `TxnIterator` reads only `(RocksDB @ read_ts_)
  // MERGE committed_` and never observes `stmt_write_set_`, so streaming
  // directly into `txn_` preserves Halloween immunity with O(1) memory.
  const std::string old_pk_key =
      detail::EncodePkFromRowValues(*table_, old_row, pk_vals);
  std::string new_encoded_row =
      RowCodec::EncodeLiveRow(table_->schema_version, new_row);

  if (Status st = txn_->BufferPut(old_pk_key, std::move(new_encoded_row),
                                  WriteIntent::UPDATE_OR_DELETE);
      !st.ok()) {
    return st;
  }

  for (size_t idx_i : affected_index_indices_) {
    const IndexCatalogEntry& idx = table_->indexes[idx_i];
    detail::EncodedIndexRecord old_rec = detail::EncodeIndexRecordFromRow(
        table_->table_id, idx, old_row, *pk_vals);
    detail::EncodedIndexRecord new_rec = detail::EncodeIndexRecordFromRow(
        table_->table_id, idx, new_row, *pk_vals);

    if (old_rec.key != new_rec.key) {
      if (Status st = txn_->BufferDelete(std::move(old_rec.key)); !st.ok()) {
        return st;
      }
      if (Status st = txn_->BufferPut(std::move(new_rec.key),
                                      std::move(new_rec.val),
                                      WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
    } else if (old_rec.val != new_rec.val) {
      if (Status st = txn_->BufferPut(std::move(new_rec.key),
                                      std::move(new_rec.val),
                                      WriteIntent::UPDATE_OR_DELETE);
          !st.ok()) {
        return st;
      }
    }
  }

  if (returning_state_ != nullptr) {
    returning_state_->AppendRow(new_row.subspan(0, user_col_count_));
  }

  ++rows_updated_;
  return Status::Ok();
}

Status PhysicalUpdate::EmitOrBufferRow(std::span<const Value> old_row,
                                       std::span<const Value> new_row,
                                       std::vector<Value>* old_pk_vals,
                                       std::vector<Value>* new_pk_vals) {
  if (!modifies_pk_ && !modifies_unique_index_) {
    return ApplyStreamingUpdateRow(old_row, new_row, old_pk_vals);
  }
  assert(slow_path_buffer_ != nullptr);
  return slow_path_buffer_->Append(old_row, new_row, old_pk_vals, new_pk_vals);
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

  struct ConsumeErrorResetGuard {
    UpdatePlanBuffer* buf = nullptr;
    bool succeeded = false;
    ~ConsumeErrorResetGuard() {
      if (!succeeded && buf != nullptr) {
        buf->Reset();
      }
    }
  } err_guard{slow_path_buffer_.get()};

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

  // Phase 2: Evaluate `SET` assignments and enforce `NOT NULL` (`23502`), then
  // immediately stream (fast path) or compactly stage/spill (slow path).
  std::vector<Value> old_row_buf;
  std::vector<Value> new_row_buf;
  std::vector<Value> new_pk_vals;
  old_row_buf.reserve(total_cols);
  new_row_buf.reserve(total_cols);
  new_pk_vals.reserve(table_->pk_col_indices.size());

  if (!any_skipped && !any_epq_refreshed) {
    // Uncontended vectorized fast path over the full incoming chunk.
    std::vector<Vector> assigned_vecs;
    if (Status st = EvaluateAssignmentsOverChunk(
            *table_, assignments_, chunk, exec_ctx_, &assigned_vecs);
        !st.ok()) {
      return st;
    }

    for (size_t r = 0; r < row_count; ++r) {
      old_row_buf.clear();
      for (size_t c = 0; c < total_cols; ++c) {
        old_row_buf.push_back(chunk.data(c).GetValue(r));
      }

      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, assigned_vecs, r, old_row_buf,
              &new_row_buf);
          !st.ok()) {
        return st;
      }

      if (Status st =
              EmitOrBufferRow(old_row_buf, new_row_buf, &pk_vals, &new_pk_vals);
          !st.ok()) {
        return st;
      }
    }

    err_guard.succeeded = true;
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

  for (size_t r = 0, fast_idx = 0; r < row_count; ++r) {
    if (prep[r].skipped) {
      continue;
    }

    if (!prep[r].epq_refreshed) {
      old_row_buf.clear();
      for (size_t c = 0; c < total_cols; ++c) {
        old_row_buf.push_back(chunk.data(c).GetValue(r));
      }
      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, fast_assigned_vecs, fast_idx++,
              old_row_buf, &new_row_buf);
          !st.ok()) {
        return st;
      }
    } else {
      old_row_buf = std::move(prep[r].fresh_row);
      detail::PopulateOneRowChunk(full_schema_types_, old_row_buf, &epq_chunk);
      if (Status st = EvaluateAssignmentsOverChunk(
              *table_, assignments_, epq_chunk, exec_ctx_, &epq_assigned_vecs);
          !st.ok()) {
        return st;
      }
      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, epq_assigned_vecs, /*vec_row=*/0,
              old_row_buf, &new_row_buf);
          !st.ok()) {
        return st;
      }
    }

    if (Status st =
            EmitOrBufferRow(old_row_buf, new_row_buf, &pk_vals, &new_pk_vals);
        !st.ok()) {
      return st;
    }
  }

  err_guard.succeeded = true;
  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalUpdate::Finalize() {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate::Finalize called with null table or txn");
  }

  if (!modifies_pk_ && !modifies_unique_index_) {
    if (returning_state_ != nullptr) {
      returning_state_->MarkFinalized(rows_updated_);
    }
    return Status::Ok();
  }

  if (Status st = FinalizeSlowPath(); !st.ok()) {
    return st;
  }

  if (returning_state_ != nullptr) {
    returning_state_->MarkFinalized(rows_updated_);
  }
  return Status::Ok();
}

Status PhysicalUpdate::FinalizeSlowPath() {
  assert(slow_path_buffer_ != nullptr);

  struct SpillResetGuard {
    UpdatePlanBuffer* buf = nullptr;
    ~SpillResetGuard() {
      if (buf != nullptr) {
        buf->Reset();
      }
    }
  } reset_guard{slow_path_buffer_.get()};

  if (slow_path_buffer_->row_count() == 0) {
    return Status::Ok();
  }

  // Step B0: Check intra-statement uniqueness across spilled + in-memory
  // targets BEFORE acquiring destination PK locks in Step B1 so invalid
  // multi-row collisions fail fast without blocking on destination row locks.
  if (Status st = slow_path_buffer_->CheckIntraStatementDuplicates();
      !st.ok()) {
    return st;
  }

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->lock_timeout_ms : 0;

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

  // Step B1: Stream plans to lock changed destination PKs and verify external
  // uniqueness for all non-vacated destination PK and UNIQUE index keys
  // before buffering any mutation into `txn_`.
  if (slow_path_buffer_->modifies_pk()) {
    const Status pk_st = slow_path_buffer_->ForEachPlan(
        [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
          if (plan.old_pk_key == plan.new_pk_key) {
            return Status::Ok();
          }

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

          auto vac_res = slow_path_buffer_->VacatedContains(plan.new_pk_key);
          if (!vac_res.ok()) {
            return vac_res.status();
          }
          if (!vac_res.value()) {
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
          return Status::Ok();
        });
    if (!pk_st.ok()) {
      return pk_st;
    }
  }

  const auto& affected_idx = slow_path_buffer_->affected_index_indices();
  const auto& unique_pos = slow_path_buffer_->unique_affected_positions();
  if (!unique_pos.empty()) {
    const Status uq_st = slow_path_buffer_->ForEachPlan(
        [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
          if (exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          for (size_t j : unique_pos) {
            const detail::EncodedIndexRecord& old_rec = plan.old_idx[j];
            const detail::EncodedIndexRecord& new_rec = plan.new_idx[j];
            if (!new_rec.is_unique_non_null || old_rec.key == new_rec.key) {
              continue;
            }

            auto vac_res = slow_path_buffer_->VacatedContains(new_rec.key);
            if (!vac_res.ok()) {
              return vac_res.status();
            }
            if (!vac_res.value()) {
              auto exists = key_exists_for_unique_check(new_rec.key);
              if (!exists.ok()) {
                return exists.status();
              }
              if (exists.value()) {
                const IndexCatalogEntry& idx =
                    table_->indexes[affected_idx[j]];
                return Status::Error(
                    SqlState::UNIQUE_VIOLATION,
                    "duplicate key value violates unique constraint \"" +
                        idx.index_name + "\"");
              }
            }
          }
          return Status::Ok();
        });
    if (!uq_st.ok()) {
      return uq_st;
    }
  }

  // Step C1: Buffer tombstones for all vacated old PK and affected index keys
  // FIRST so any subsequent `BufferPut` overwriting a vacated key in Step C2
  // cleanly transitions to `WriteIntent::UPDATE_OR_DELETE`.
  // Note: copy keys instead of moving out of `plan` so in-memory `plans_mem_`
  // retains intact `old_pk_key` / `old_idx` comparisons during Step C2.
  const Status c1_st = slow_path_buffer_->ForEachPlan(
      [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
        if (plan.old_pk_key != plan.new_pk_key) {
          if (Status st = txn_->BufferDelete(plan.old_pk_key); !st.ok()) {
            return st;
          }
        }
        for (size_t j = 0; j < plan.old_idx.size(); ++j) {
          if (plan.old_idx[j].key != plan.new_idx[j].key) {
            if (Status st = txn_->BufferDelete(plan.old_idx[j].key); !st.ok()) {
              return st;
            }
          }
        }
        return Status::Ok();
      });
  if (!c1_st.ok()) {
    return c1_st;
  }

  // Step C2: Buffer puts for all updated rows and changed affected index
  // entries with exact `WriteIntent`. When `RETURNING` is requested, decode
  // the user-visible columns from `plan.new_encoded_row` BEFORE moving it into
  // `txn_->BufferPut` and append them only after all puts for this row succeed.
  // Because Step C2 runs strictly after all intra-statement and external
  // uniqueness checks (Steps B0–B2) pass, a `23505` abort never leaks rows.
  const Status c2_st = slow_path_buffer_->ForEachPlan(
      [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
        std::vector<Value> decoded_user_row;
        if (returning_state_ != nullptr) {
          auto dec_res = RowCodec::DecodeRow(
              plan.new_encoded_row, full_schema_types_, user_col_indices_);
          if (!dec_res.ok()) {
            return dec_res.status();
          }
          decoded_user_row = std::move(dec_res.value());
        }

        WriteIntent pk_intent = WriteIntent::UPDATE_OR_DELETE;
        if (plan.old_pk_key != plan.new_pk_key) {
          auto vac_res = slow_path_buffer_->VacatedContains(plan.new_pk_key);
          if (!vac_res.ok()) {
            return vac_res.status();
          }
          pk_intent = vac_res.value() ? WriteIntent::UPDATE_OR_DELETE
                                      : WriteIntent::INSERT;
        }
        if (Status st = txn_->BufferPut(std::move(plan.new_pk_key),
                                        std::move(plan.new_encoded_row),
                                        pk_intent);
            !st.ok()) {
          return st;
        }

        for (size_t j = 0; j < plan.old_idx.size(); ++j) {
          const detail::EncodedIndexRecord& old_rec = plan.old_idx[j];
          detail::EncodedIndexRecord& new_rec = plan.new_idx[j];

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
            auto vac_res = slow_path_buffer_->VacatedContains(new_rec.key);
            if (!vac_res.ok()) {
              return vac_res.status();
            }
            const WriteIntent idx_intent = vac_res.value()
                                               ? WriteIntent::UPDATE_OR_DELETE
                                               : WriteIntent::INSERT;
            if (Status st = txn_->BufferPut(std::move(new_rec.key),
                                            std::move(new_rec.val), idx_intent);
                !st.ok()) {
              return st;
            }
          }
        }

        if (returning_state_ != nullptr) {
          returning_state_->AppendRow(decoded_user_row);
        }

        return Status::Ok();
      });
  if (!c2_st.ok()) {
    return c2_st;
  }

  rows_updated_ = slow_path_buffer_->row_count();
  return Status::Ok();
}

}  // namespace rocksql
