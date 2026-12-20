// =============================================================================
// execution/operators/delete.cpp — Pessimistic Row-Locking MVCC Delete Sink
// =============================================================================

#include "execution/operators/cagg_dirty_hook.hpp"
#include "execution/operators/dml_operators.hpp"
#include "execution/operators/dml_target_pk_set.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "execution/fk_enforcer.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {

PhysicalDelete::PhysicalDelete(
    std::shared_ptr<const TableCatalogEntry> table, Transaction* txn,
    std::unique_ptr<PhysicalExpr> where_predicate, const ExecContext* exec_ctx,
    std::shared_ptr<DmlReturningState> returning_state, bool has_from_clause,
    std::vector<uint32_t> target_col_slots,
    std::vector<uint32_t> extra_returning_col_slots, Catalog* catalog,
    std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs,
    std::vector<CompiledInlineIndex> inline_indexes)
    : table_(std::move(table)),
      txn_(txn),
      where_predicate_(std::move(where_predicate)),
      exec_ctx_(exec_ctx),
      returning_state_(std::move(returning_state)),
      has_from_clause_(has_from_clause),
      target_col_slots_(std::move(target_col_slots)),
      extra_returning_col_slots_(std::move(extra_returning_col_slots)),
      inline_indexes_(std::move(inline_indexes)),
      catalog_(
          catalog != nullptr
              ? catalog
              : (exec_ctx != nullptr ? exec_ctx->services.catalog : nullptr)),
      fk_cascade_exprs_(std::move(fk_cascade_exprs)) {
  if (table_ != nullptr) {
    detail::BuildFullTableSchemaTypes(*table_, &full_schema_types_,
                                      &all_col_indices_);
    const size_t total = table_->columns.size();
    user_col_count_ =
        (table_->has_hidden_rowid && total > 0) ? (total - 1) : total;
    if (!inline_indexes_.empty()) {
      user_schema_types_.reserve(user_col_count_);
      for (size_t c = 0; c < user_col_count_; ++c) {
        user_schema_types_.push_back(table_->columns[c].type);
      }
    }

    // Default to identity column mapping `[0 .. total-1]` for plain single-table
    // `DELETE` so joined `DELETE ... USING` and plain `DELETE` share one slot
    // extraction path.
    if (target_col_slots_.empty()) {
      target_col_slots_.reserve(total);
      for (size_t c = 0; c < total; ++c) {
        target_col_slots_.push_back(static_cast<uint32_t>(c));
      }
    }

    if (txn_ != nullptr && catalog_ != nullptr) {
      has_incoming_fks_ = !catalog_
                               ->ListReferencingForeignKeys(
                                   table_->table_id, CatalogReadContext{txn_})
                               .empty();
      if (has_incoming_fks_) {
        fk_enforcer_ = std::make_unique<FkEnforcer>(txn_, catalog_, exec_ctx_,
                                                    fk_cascade_exprs_);
      }
    }
  }
}

PhysicalDelete::~PhysicalDelete() = default;

Result<SinkResult> PhysicalDelete::Consume(const DataChunk& chunk) {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalDelete::Consume called with null table or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  const Catalog* const eff_catalog =
      (catalog_ != nullptr)
          ? catalog_
          : ((exec_ctx_ != nullptr) ? exec_ctx_->services.catalog : nullptr);
  if (eff_catalog != nullptr) {
    if (Status st =
            eff_catalog->CheckTableWriteCompatible(table_->table_id, *txn_);
        !st.ok()) {
      return st;
    }
  }

  constexpr uint32_t kPrunedSlot = UINT32_MAX;
  const size_t total_cols = table_->columns.size();
  if (target_col_slots_.size() != total_cols) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalDelete::Consume: target_col_slots size mismatch");
  }

  for (size_t c = 0; c < total_cols; ++c) {
    const uint32_t slot = target_col_slots_[c];
    if (slot == kPrunedSlot) {
      if (has_from_clause_) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalDelete::Consume: pruned slot unexpected in DELETE USING");
      }
      continue;
    }
    if (slot >= chunk.column_count()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalDelete::Consume: target_col_slot out of range");
    }
  }

  for (uint32_t pk_idx : table_->pk_col_indices) {
    if (pk_idx >= total_cols || target_col_slots_[pk_idx] == kPrunedSlot) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalDelete::Consume: missing required primary key column slot");
    }
  }

  bool has_inline_indexes = false;
  for (const IndexCatalogEntry& idx : table_->indexes) {
    if (!idx.IsInlineIndex()) {
      continue;
    }
    has_inline_indexes = true;
    for (uint32_t ref_cid : idx.AllReferencedColumnIds(*table_)) {
      const auto cidx = table_->FindColumnIndexById(ref_cid);
      if (!cidx.has_value() || *cidx >= total_cols ||
          target_col_slots_[*cidx] == kPrunedSlot) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalDelete::Consume: missing required index column slot");
      }
    }
  }

  if (has_incoming_fks_ && catalog_ != nullptr) {
    for (const auto& [child_tbl, fk] : catalog_->ListReferencingForeignKeys(
             table_->table_id, CatalogReadContext{txn_})) {
      (void)child_tbl;
      for (uint32_t ref_cid : fk.ref_col_ids) {
        const auto pidx = table_->FindColumnIndexById(ref_cid);
        if (pidx.has_value() &&
            (*pidx >= total_cols || target_col_slots_[*pidx] == kPrunedSlot)) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalDelete::Consume: missing required FK referenced column "
              "slot");
        }
      }
    }
  }

  if (has_from_clause_) {
    for (uint32_t slot : extra_returning_col_slots_) {
      if (slot >= chunk.column_count()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalDelete::Consume: extra_returning_col_slot out of range");
      }
    }
  }
  if (returning_state_ != nullptr &&
      returning_state_->output_types.size() !=
          user_col_count_ + extra_returning_col_slots_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalDelete::Consume: RETURNING output type count mismatch");
  }

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  const auto cagg_bindings =
      detail::ResolveCaggDirtyBindings(catalog_, txn_, *table_);

  // Zero-full-row-boxing fast path when `table_` has no
  // secondary indexes, no incoming FKs, no dependent Continuous Aggregates,
  // and no `RETURNING` clause — extract ONLY the primary key values directly
  // from `target_col_slots_` without allocating or populating a
  // `total_cols`-wide `std::vector<Value>`.
  const bool pk_only_fast_path = !has_inline_indexes && !has_incoming_fks_ &&
                                 returning_state_ == nullptr &&
                                 cagg_bindings.empty();

  const uint32_t write_sid = table_->effective_storage_id();
  txn_->RecordStorageTableMapping(write_sid, table_->table_id);

  std::vector<Value> row_vals;
  std::vector<Value> pk_vals;
  std::vector<Value> returning_row;
  pk_vals.reserve(table_->pk_col_indices.size());

  for (size_t r = 0; r < chunk.size(); ++r) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    pk_vals.clear();
    for (uint32_t pk_idx : table_->pk_col_indices) {
      pk_vals.push_back(chunk.data(target_col_slots_[pk_idx]).GetValue(r));
    }
    const std::string old_pk_key =
        KeyCodec::EncodeTableLogicalKey(write_sid, pk_vals);

    // PostgreSQL `DELETE ... USING` deduplication: when multiple joined `USING`
    // rows match the same target row, delete the target row at most once (on
    // the first match) and skip subsequent duplicates without re-locking.
    // Backed by spillable `DmlTargetPkSet` to bound RAM on large joins.
    if (has_from_clause_) {
      if (seen_target_pks_ == nullptr) {
        seen_target_pks_ = std::make_unique<DmlTargetPkSet>(exec_ctx_, txn_);
      }
      auto first_res = seen_target_pks_->MarkAndCheckFirstSeen(old_pk_key);
      if (!first_res.ok()) {
        return first_res.status();
      }
      if (!first_res.value()) {
        continue;
      }
    }

    const size_t row_lock_mark = txn_->CaptureLockUndoMark();
    auto lock_res = txn_->AcquireRowLock(
        old_pk_key, table_->table_id, RowLockMode::EXCLUSIVE,
        LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }

    // Multi-table `DELETE ... USING` cannot safely run single-table EPQ because
    // re-evaluating the joined `USING` predicate would require re-joining the
    // updated row; pass `allow_single_table_epq = !has_from_clause_` so any
    // concurrent update surfaces `40001` cleanly (while concurrent delete still
    // resolves as `SKIP_ROW` under `READ COMMITTED`).
    auto epq_res = detail::CheckPostLockRow(
        *table_, full_schema_types_, all_col_indices_, old_pk_key,
        /*allow_single_table_epq=*/!has_from_clause_, where_predicate_.get(),
        txn_, exec_ctx_);
    if (!epq_res.ok()) {
      return epq_res.status();
    }

    if (epq_res.value().action == detail::PostLockCheckAction::SKIP_ROW) {
      txn_->RollbackLocksToMark(row_lock_mark);
      continue;
    }

    std::optional<uint64_t> epq_conflict_ts;
    std::string old_raw_row;
    if (epq_res.value().action == detail::PostLockCheckAction::REFRESHED) {
      epq_conflict_ts = epq_res.value().commit_ts;
      old_raw_row = std::move(epq_res.value().fresh_raw_row);
      if (!pk_only_fast_path) {
        // Critical EPQ Index Tombstone Invariant:
        // Replace stale `row_vals` with `fresh_row` so if a concurrent UPDATE
        // changed an indexed column before our lock was granted, DELETE
        // tombstones the NEW secondary/unique index keys (and advances per-key
        // conflict timestamps for both PK and index keys).
        row_vals = std::move(epq_res.value().fresh_row);
      }
    } else {
      if (table_->HasToastEligibleColumn()) {
        // Fetch compact `cf_data` row bytes (hits block cache / write buffer;
        // zero `cf_blob` reads) solely to extract and tombstone external TOAST
        // pointers.
        auto raw_res = txn_->Get(old_pk_key);
        if (!raw_res.ok()) {
          return raw_res.status();
        }
        if (raw_res.value().has_value()) {
          old_raw_row = std::move(*raw_res.value());
        }
      }
      if (!pk_only_fast_path) {
        row_vals.clear();
        row_vals.reserve(total_cols);
        for (size_t c = 0; c < total_cols; ++c) {
          const uint32_t slot = target_col_slots_[c];
          if (slot == kPrunedSlot) {
            row_vals.push_back(Value::Null(table_->columns[c].type));
          } else {
            row_vals.push_back(chunk.data(slot).GetValue(r));
          }
        }
      }
    }

    // Buffer tombstones for any external `cf_blob` entries referenced by this
    // row (zero `cf_blob` reads; UDT MVCC GC reclaims old blobs once
    // `full_history_ts_low` advances past commit_ts).
    if (Status st =
            detail::BufferDeleteRowExternalBlobs(*table_, old_raw_row, txn_);
        !st.ok()) {
      return st;
    }

    // Buffer tombstone for the clustered table row PK (2-byte `{0x00, 0x00}`
    // cold-patch tombstone on `COLD` tiered partitions; RocksDB UDT delete on
    // hot/regular tables). Because `TxnIterator` ignores `stmt_write_set_`,
    // buffering deletes in `Consume()` never perturbs the upstream scan.
    if (Status st = detail::BufferTableRowDelete(*table_, old_pk_key, txn_);
        !st.ok()) {
      return st;
    }
    if (epq_conflict_ts.has_value()) {
      if (Status st =
              txn_->RecordReadCommittedConflictTs(old_pk_key, *epq_conflict_ts);
          !st.ok()) {
        return st;
      }
    }

    if (pk_only_fast_path) {
      ++rows_deleted_;
      continue;
    }

    detail::RecordCaggDirtyRow(txn_, cagg_bindings, row_vals);

    // Buffer tombstones for every attached synchronous inline index entry
    // derived from the authoritative (possibly EPQ-refreshed) `row_vals`.
    DataChunk reusable_idx_chunk;
    for (const IndexCatalogEntry& idx : table_->indexes) {
      if (!idx.IsInlineIndex()) {
        continue;
      }
      if (idx.IsGin()) {
        const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(inline_indexes_, idx.index_id);
        if (compiled == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PhysicalDelete: missing CompiledInlineIndex "
                               "for GIN index");
        }
        auto keys_res = EvalGinIndexKeys(*compiled, user_schema_types_,
                                         row_vals, exec_ctx_,
                                         &reusable_idx_chunk);
        if (!keys_res.ok()) {
          return keys_res.status();
        }
        for (const std::string& gk : keys_res.value()) {
          std::string del_key =
              KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk, pk_vals);
          if (Status st = txn_->BufferDelete(del_key); !st.ok()) {
            return st;
          }
          if (epq_conflict_ts.has_value()) {
            if (Status st = txn_->RecordReadCommittedConflictTs(
                    del_key, *epq_conflict_ts);
                !st.ok()) {
              return st;
            }
          }
        }
        continue;
      }

      std::optional<detail::EncodedIndexRecord> idx_opt;
      if (const CompiledInlineIndex* compiled =
              FindCompiledInlineIndex(inline_indexes_, idx.index_id);
          compiled != nullptr && !compiled->IsPlainBtree()) {
        auto eval_res = EvalBtreeIndexRecord(*compiled, write_sid,
                                             user_schema_types_, row_vals,
                                             pk_vals, exec_ctx_,
                                             &reusable_idx_chunk);
        if (!eval_res.ok()) {
          return eval_res.status();
        }
        idx_opt = std::move(eval_res).value();
      } else {
        idx_opt = detail::EncodeIndexRecordFromRow(write_sid, idx, row_vals,
                                                   pk_vals);
      }
      if (!idx_opt.has_value()) {
        continue;
      }
      if (Status st = txn_->BufferDelete(idx_opt->key); !st.ok()) {
        return st;
      }
      if (epq_conflict_ts.has_value()) {
        if (Status st = txn_->RecordReadCommittedConflictTs(idx_opt->key,
                                                            *epq_conflict_ts);
            !st.ok()) {
          return st;
        }
      }
    }

    if (fk_enforcer_ != nullptr && has_incoming_fks_) {
      if (Status st = fk_enforcer_->RecordParentDelete(table_, row_vals);
          !st.ok()) {
        return st;
      }
    }

    if (returning_state_ != nullptr) {
      if (extra_returning_col_slots_.empty()) {
        if (Status st = returning_state_->AppendRow(
                std::span<const Value>(row_vals.data(), user_col_count_));
            !st.ok()) {
          return st;
        }
      } else {
        returning_row.clear();
        returning_row.reserve(user_col_count_ +
                              extra_returning_col_slots_.size());
        returning_row.insert(
            returning_row.end(), row_vals.begin(),
            row_vals.begin() + static_cast<std::ptrdiff_t>(user_col_count_));
        for (uint32_t slot : extra_returning_col_slots_) {
          returning_row.push_back(chunk.data(slot).GetValue(r));
        }
        if (Status st = returning_state_->AppendRow(returning_row); !st.ok()) {
          return st;
        }
      }
    }

    ++rows_deleted_;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalDelete::Finalize() {
  if (table_ != nullptr && txn_ != nullptr) {
    const Catalog* const eff_catalog =
        (catalog_ != nullptr)
            ? catalog_
            : ((exec_ctx_ != nullptr) ? exec_ctx_->services.catalog : nullptr);
    if (eff_catalog != nullptr) {
      if (Status st =
              eff_catalog->CheckTableWriteCompatible(table_->table_id, *txn_);
          !st.ok()) {
        return st;
      }
    }
  }
  if (fk_enforcer_ != nullptr) {
    if (Status st = fk_enforcer_->FinalizeAndVerify(); !st.ok()) {
      return st;
    }
  }
  if (returning_state_ != nullptr && !defer_returning_finalize_) {
    if (Status st = returning_state_->MarkFinalized(rows_deleted_); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

}  // namespace rocksql
