// =============================================================================
// execution/fk_enforcer_cascade.cpp — FK Cascade Wave Delete & Update Execution
// =============================================================================
//
// Isolates write-side cascading referential actions from `fk_enforcer.cpp`:
//   - `ValidateChildChecks()`: enforces pre-bound child `CHECK` constraints
//     (`23514`) without runtime parser/binder calls.
//   - `ApplyChildWaveDelete()`: acquires `EXCLUSIVE` locks, runs hot/cold
//     post-lock freshness verification (`RC` EPQ vs `RR`/`SER` `40001`),
//     buffers row/TOAST/index tombstones, marks CAGG dirty rows, and appends
//     grandchild delete events.
//   - `ApplyChildWaveUpdate()`: two-phase wave execution for `SET NULL`,
//     `SET DEFAULT`, and `ON UPDATE CASCADE` (lock & validate -> tombstone old
//     keys/indexes -> lock & check destination uniqueness in ascending
//     `index_id -> pk` order -> write updated row/TOAST/index entries & enqueue
//     outgoing FK checks + grandchild update events).
// =============================================================================

#include "execution/fk_enforcer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/base/status.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/fk_enforcer_internal.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/operators/cagg_dirty_hook.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "plan/physical_expr.hpp"
#include "storage/key_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

size_t UserColCount(const TableCatalogEntry& tbl) noexcept {
  return (tbl.has_hidden_rowid && !tbl.columns.empty())
             ? (tbl.columns.size() - 1)
             : tbl.columns.size();
}

// Validates all pre-lowered `CHECK` constraints on `table` for a single full row.
Status ValidateChildChecks(
    const TableCatalogEntry& table, std::span<const Value> full_row,
    const std::shared_ptr<const PhysicalFkCascadeExprMap>& fk_cascade_exprs,
    const ExecContext* exec_ctx) {
  if (table.check_constraints.empty()) {
    return Status::Ok();
  }

  if (fk_cascade_exprs == nullptr) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "FkEnforcer: missing pre-bound CHECK expressions for child relation "
        "\"{}\"",
        table.table_name);
  }
  const auto it = fk_cascade_exprs->find(table.table_id);
  if (it == fk_cascade_exprs->end() ||
      it->second.check_constraints.size() != table.check_constraints.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "FkEnforcer: incomplete pre-bound CHECK expressions for child relation "
        "\"{}\"",
        table.table_name);
  }

  const size_t user_cnt = UserColCount(table);
  std::vector<LogicalType> user_types;
  user_types.reserve(user_cnt);
  for (size_t c = 0; c < user_cnt; ++c) {
    user_types.push_back(table.columns[c].type);
  }

  const std::span<const Value> user_row(full_row.data(), user_cnt);
  for (const PhysicalCheckConstraint& chk : it->second.check_constraints) {
    auto eval_res =
        fk_detail::EvalOneRow(*chk.expr, user_types, user_row, exec_ctx);
    if (!eval_res.ok()) {
      return eval_res.status();
    }
    if (!eval_res.value().IsNull() && !eval_res.value().GetBool()) {
      return Status::Errorf(
          SqlState::CHECK_VIOLATION,
          "new row for relation \"{}\" violates check constraint \"{}\"",
          table.table_name, chk.name);
    }
  }
  return Status::Ok();
}

}  // namespace

// =============================================================================
// Cascading Child DELETE & Two-Phase Wave UPDATE
// =============================================================================

Status FkEnforcer::ApplyChildWaveDelete(
    const std::shared_ptr<const TableCatalogEntry>& child_table,
    const ForeignKeyConstraintDef& fk,
    const std::vector<MatchedChildRow>& matches,
    std::vector<ParentEvent>* next_wave, TrackedReservation* next_wave_res) {
  if (matches.empty()) {
    return Status::Ok();
  }

  std::vector<LogicalType> full_types;
  std::vector<uint32_t> all_indices;
  detail::BuildFullTableSchemaTypes(*child_table, &full_types, &all_indices);

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  std::span<const CompiledInlineIndex> child_inline_idxs;
  std::vector<LogicalType> child_user_types;
  if (fk_cascade_exprs_ != nullptr) {
    if (const auto cit = fk_cascade_exprs_->find(child_table->table_id);
        cit != fk_cascade_exprs_->end() &&
        !cit->second.inline_indexes.empty()) {
      child_inline_idxs = cit->second.inline_indexes;
      const size_t c_user_cols = UserColCount(*child_table);
      child_user_types.reserve(c_user_cols);
      for (size_t c = 0; c < c_user_cols; ++c) {
        child_user_types.push_back(child_table->columns[c].type);
      }
    }
  }

  std::vector<Value> pk_vals;
  for (const MatchedChildRow& m : matches) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const std::string token =
        fk_detail::MakeRowToken(child_table->table_id, m.pk_key);
    if (deleted_row_tokens_.contains(token)) {
      continue;
    }
    if (m.from_post_snapshot_commit &&
        txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to concurrent child modification "
          "during foreign key cascade");
    }

    const size_t lock_mark = txn_->CaptureLockUndoMark();
    auto lock_res = txn_->AcquireRowLock(
        m.pk_key, child_table->table_id, RowLockMode::EXCLUSIVE,
        LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }

    // Post-lock freshness verification for non-local rows.
    std::vector<Value> eff_row = m.row_values;
    std::string old_raw_row;
    auto has_stmt = txn_->HasPendingStatementWrite(m.pk_key);
    if (!has_stmt.ok()) {
      return has_stmt.status();
    }
    auto has_local = txn_->HasLocalWrite(m.pk_key);
    if (!has_local.ok()) {
      return has_local.status();
    }

    if (!has_stmt.value() && !has_local.value()) {
      if (child_table->IsTieredCold()) {
        auto cold_post = VerifyColdChildPostLock(
            *child_table, fk, m, full_types, all_indices, /*for_delete=*/true);
        if (!cold_post.ok()) {
          return cold_post.status();
        }
        if (cold_post.value().outcome == ColdChildPostLockOutcome::SKIP_ROW) {
          txn_->RollbackLocksToMark(lock_mark);
          continue;
        }
        eff_row = std::move(cold_post.value().eff_row);
        old_raw_row = std::move(cold_post.value().old_raw_row);
        if (cold_post.value().outcome == ColdChildPostLockOutcome::REFRESHED) {
          if (Status st = txn_->RecordReadCommittedConflictTs(
                  m.pk_key, cold_post.value().commit_ts);
              !st.ok()) {
            return st;
          }
        }
      } else {
        auto latest = txn_->GetLatestCommittedRow(m.pk_key);
        if (!latest.ok()) {
          return latest.status();
        }
        if (!latest.value().exists || latest.value().is_tombstone) {
          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
              latest.value().exists &&
              latest.value().commit_ts > txn_->read_ts()) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent delete on child "
                "table");
          }
          txn_->RollbackLocksToMark(lock_mark);
          continue;
        }
        old_raw_row = latest.value().value;
        if (latest.value().commit_ts > txn_->read_ts()) {
          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update on child "
                "table");
          }
          SnapshotToastResolver snap_resolver(
              txn_->storage_access(),
              std::max(latest.value().commit_ts, txn_->read_ts()));
          auto fresh = DecodeTableRow(*child_table, latest.value().value,
                                      full_types, all_indices, &snap_resolver);
          if (!fresh.ok()) {
            return fresh.status();
          }
          if (!fk_detail::ChildRowMatchesConvertedKey(
                  *child_table, fk, fresh.value(), m.expected_child_vals)) {
            txn_->RollbackLocksToMark(lock_mark);
            continue;
          }
          eff_row = std::move(fresh).value();
          if (Status st = txn_->RecordReadCommittedConflictTs(
                  m.pk_key, latest.value().commit_ts);
              !st.ok()) {
            return st;
          }
          (void)detail::EncodePkFromRowValues(*child_table, eff_row, &pk_vals);
          if (Status st = detail::RecordRowIndexConflictTs(
                  *child_table, eff_row, pk_vals, latest.value().commit_ts,
                  txn_, child_inline_idxs, child_user_types, exec_ctx_);
              !st.ok()) {
            return st;
          }
        }
      }
    } else if (child_table->HasToastEligibleColumn()) {
      auto cur_raw = txn_->GetIncludingStatement(m.pk_key);
      if (!cur_raw.ok()) {
        return cur_raw.status();
      }
      if (cur_raw.value().has_value()) {
        old_raw_row = std::move(*cur_raw.value());
      }
    }

    const uint64_t tok_bytes = deleted_row_tokens_.contains(token)
                                   ? 0u
                                   : fk_detail::EstimateHashTokenBytes(token);
    const uint64_t ev_bytes =
        sizeof(ParentEvent) + fk_detail::EstimateValueVecBytes(eff_row);
    if (tok_bytes > 0u) {
      if (Status st = deleted_tokens_res_.TryAdd(tok_bytes); !st.ok()) {
        return st;
      }
    }
    if (next_wave_res != nullptr) {
      if (Status st = next_wave_res->TryAdd(ev_bytes); !st.ok()) {
        deleted_tokens_res_.Release(tok_bytes);
        return st;
      }
    }

    (void)detail::EncodePkFromRowValues(*child_table, eff_row, &pk_vals);
    if (Status st = detail::BufferDeleteRowExternalBlobs(*child_table,
                                                         old_raw_row, txn_);
        !st.ok()) {
      deleted_tokens_res_.Release(tok_bytes);
      if (next_wave_res != nullptr) {
        next_wave_res->Release(ev_bytes);
      }
      return st;
    }
    if (Status st = detail::BufferTableRowDelete(*child_table, m.pk_key, txn_);
        !st.ok()) {
      deleted_tokens_res_.Release(tok_bytes);
      if (next_wave_res != nullptr) {
        next_wave_res->Release(ev_bytes);
      }
      return st;
    }
    detail::RecordCaggDirtyTableRow(txn_, catalog_, *child_table, eff_row);
    const uint32_t csid = child_table->effective_storage_id();
    txn_->RecordStorageTableMapping(csid, child_table->table_id);
    DataChunk reusable_idx_chunk;
    for (const IndexCatalogEntry& idx : child_table->indexes) {
      if (!idx.IsInlineIndex()) {
        continue;
      }
      if (idx.IsGin()) {
        const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(child_inline_idxs, idx.index_id);
        if (compiled == nullptr) {
          deleted_tokens_res_.Release(tok_bytes);
          if (next_wave_res != nullptr) {
            next_wave_res->Release(ev_bytes);
          }
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer delete: missing CompiledInlineIndex for GIN index");
        }
        auto keys_res = EvalGinIndexKeys(*compiled, child_user_types, eff_row,
                                         exec_ctx_, &reusable_idx_chunk);
        if (!keys_res.ok()) {
          deleted_tokens_res_.Release(tok_bytes);
          if (next_wave_res != nullptr) {
            next_wave_res->Release(ev_bytes);
          }
          return keys_res.status();
        }
        for (const std::string& gk : keys_res.value()) {
          if (Status st = txn_->BufferDelete(
                  KeyCodec::EncodeGinIndexKey(csid, idx.index_id, gk, pk_vals));
              !st.ok()) {
            deleted_tokens_res_.Release(tok_bytes);
            if (next_wave_res != nullptr) {
              next_wave_res->Release(ev_bytes);
            }
            return st;
          }
        }
        continue;
      }
      std::optional<detail::EncodedIndexRecord> rec_opt;
      if (const CompiledInlineIndex* compiled =
              FindCompiledInlineIndex(child_inline_idxs, idx.index_id);
          compiled != nullptr && !compiled->IsPlainBtree()) {
        auto eval_res =
            EvalBtreeIndexRecord(*compiled, csid, child_user_types, eff_row,
                                 pk_vals, exec_ctx_, &reusable_idx_chunk);
        if (!eval_res.ok()) {
          deleted_tokens_res_.Release(tok_bytes);
          if (next_wave_res != nullptr) {
            next_wave_res->Release(ev_bytes);
          }
          return eval_res.status();
        }
        rec_opt = std::move(eval_res).value();
      } else {
        rec_opt = detail::EncodeIndexRecordFromRow(csid, idx, eff_row, pk_vals);
      }
      if (!rec_opt.has_value()) {
        continue;
      }
      if (Status st = txn_->BufferDelete(rec_opt->key); !st.ok()) {
        deleted_tokens_res_.Release(tok_bytes);
        if (next_wave_res != nullptr) {
          next_wave_res->Release(ev_bytes);
        }
        return st;
      }
    }

    deleted_row_tokens_.insert(token);
    next_wave->push_back(
        ParentEvent{/*is_delete=*/true, child_table, std::move(eff_row), {}});
  }

  return Status::Ok();
}

Status FkEnforcer::ApplyChildWaveUpdate(
    const std::shared_ptr<const TableCatalogEntry>& child_table,
    const ForeignKeyConstraintDef& fk, ForeignKeyAction action,
    const std::vector<ChildWaveUpdateSpec>& specs,
    std::vector<ParentEvent>* next_wave, TrackedReservation* next_wave_res) {
  if (specs.empty()) {
    return Status::Ok();
  }

  std::vector<LogicalType> full_types;
  std::vector<uint32_t> all_indices;
  detail::BuildFullTableSchemaTypes(*child_table, &full_types, &all_indices);

  // Resolve pre-lowered column `DEFAULT` expressions once when
  // `action == SET_DEFAULT` (zero runtime `Parser`/`Binder` calls).
  std::vector<const PhysicalExpr*> bound_defaults;
  std::vector<uint32_t> child_fk_col_indices;
  child_fk_col_indices.reserve(fk.col_ids.size());
  for (uint32_t cid : fk.col_ids) {
    const auto cidx = child_table->FindColumnIndexById(cid);
    if (!cidx.has_value()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "FkEnforcer: child FK col_id missing");
    }
    child_fk_col_indices.push_back(*cidx);
  }

  if (action == ForeignKeyAction::SET_DEFAULT) {
    bound_defaults.resize(child_fk_col_indices.size(), nullptr);
    const PhysicalFkCascadeTableExprs* child_exprs = nullptr;
    if (fk_cascade_exprs_ != nullptr) {
      if (auto it = fk_cascade_exprs_->find(child_table->table_id);
          it != fk_cascade_exprs_->end()) {
        child_exprs = &it->second;
      }
    }

    for (size_t i = 0; i < child_fk_col_indices.size(); ++i) {
      const ColumnDef& col = child_table->columns[child_fk_col_indices[i]];
      if (col.default_expr_sql.has_value()) {
        if (child_exprs == nullptr) {
          return Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer: missing pre-bound DEFAULT expression for "
              "\"{}\".\"{}\"",
              child_table->table_name, col.name);
        }
        const auto def_it = child_exprs->col_defaults.find(col.col_id);
        if (def_it == child_exprs->col_defaults.end() ||
            def_it->second == nullptr) {
          return Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer: missing pre-bound DEFAULT expression for "
              "\"{}\".\"{}\"",
              child_table->table_name, col.name);
        }
        bound_defaults[i] = def_it->second.get();
      }
    }
  }

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  struct PlannedChildMutation {
    std::string old_pk_key;
    std::string new_pk_key;
    std::string old_raw_row;
    std::vector<Value> old_row;
    std::vector<Value> new_row;
    std::vector<Value> old_pk_vals;
    std::vector<Value> new_pk_vals;
  };

  std::vector<PlannedChildMutation> plan;
  TrackedReservation plan_res(&tracker_);
  plan.reserve(specs.size());

  std::span<const CompiledInlineIndex> child_inline_idxs;
  std::vector<LogicalType> child_idx_user_types;
  if (fk_cascade_exprs_ != nullptr) {
    if (const auto cit = fk_cascade_exprs_->find(child_table->table_id);
        cit != fk_cascade_exprs_->end() &&
        !cit->second.inline_indexes.empty()) {
      child_inline_idxs = cit->second.inline_indexes;
      const size_t c_user_cols = UserColCount(*child_table);
      child_idx_user_types.reserve(c_user_cols);
      for (size_t c = 0; c < c_user_cols; ++c) {
        child_idx_user_types.push_back(child_table->columns[c].type);
      }
    }
  }

  // Phase A: Lock every matched child row, verify post-lock freshness, compute
  // new FK column values, and enforce `NOT NULL` (`23502`) & `CHECK` (`23514`).
  for (const ChildWaveUpdateSpec& spec : specs) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const MatchedChildRow& m = spec.match;
    if (deleted_row_tokens_.contains(
            fk_detail::MakeRowToken(child_table->table_id, m.pk_key))) {
      continue;
    }
    if (m.from_post_snapshot_commit &&
        txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to concurrent child modification "
          "during foreign key cascade");
    }

    const size_t lock_mark = txn_->CaptureLockUndoMark();
    auto lock_res = txn_->AcquireRowLock(
        m.pk_key, child_table->table_id, RowLockMode::EXCLUSIVE,
        LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }

    std::vector<Value> old_row = m.row_values;
    std::string old_raw_row;
    auto has_stmt = txn_->HasPendingStatementWrite(m.pk_key);
    if (!has_stmt.ok()) {
      return has_stmt.status();
    }
    auto has_local = txn_->HasLocalWrite(m.pk_key);
    if (!has_local.ok()) {
      return has_local.status();
    }

    if (!has_stmt.value() && !has_local.value()) {
      if (child_table->IsTieredCold()) {
        auto cold_post = VerifyColdChildPostLock(
            *child_table, fk, m, full_types, all_indices, /*for_delete=*/false);
        if (!cold_post.ok()) {
          return cold_post.status();
        }
        if (cold_post.value().outcome == ColdChildPostLockOutcome::SKIP_ROW) {
          txn_->RollbackLocksToMark(lock_mark);
          continue;
        }
        old_row = std::move(cold_post.value().eff_row);
        old_raw_row = std::move(cold_post.value().old_raw_row);
        if (cold_post.value().outcome == ColdChildPostLockOutcome::REFRESHED) {
          if (Status st = txn_->RecordReadCommittedConflictTs(
                  m.pk_key, cold_post.value().commit_ts);
              !st.ok()) {
            return st;
          }
        }
      } else {
        auto latest = txn_->GetLatestCommittedRow(m.pk_key);
        if (!latest.ok()) {
          return latest.status();
        }
        if (!latest.value().exists || latest.value().is_tombstone) {
          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
              latest.value().exists &&
              latest.value().commit_ts > txn_->read_ts()) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent delete on child "
                "table");
          }
          txn_->RollbackLocksToMark(lock_mark);
          continue;
        }
        if (child_table->HasToastEligibleColumn()) {
          old_raw_row = latest.value().value;
        }
        if (latest.value().commit_ts > txn_->read_ts()) {
          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update on child "
                "table");
          }
          SnapshotToastResolver snap_resolver(
              txn_->storage_access(),
              std::max(latest.value().commit_ts, txn_->read_ts()));
          auto fresh = DecodeTableRow(*child_table, latest.value().value,
                                      full_types, all_indices, &snap_resolver);
          if (!fresh.ok()) {
            return fresh.status();
          }
          if (!fk_detail::ChildRowMatchesConvertedKey(
                  *child_table, fk, fresh.value(), m.expected_child_vals)) {
            txn_->RollbackLocksToMark(lock_mark);
            continue;
          }
          old_row = std::move(fresh).value();
          if (Status st = txn_->RecordReadCommittedConflictTs(
                  m.pk_key, latest.value().commit_ts);
              !st.ok()) {
            return st;
          }
          std::vector<Value> fresh_pks;
          (void)detail::EncodePkFromRowValues(*child_table, old_row,
                                              &fresh_pks);
          if (Status st = detail::RecordRowIndexConflictTs(
                  *child_table, old_row, fresh_pks, latest.value().commit_ts,
                  txn_, child_inline_idxs, child_idx_user_types, exec_ctx_);
              !st.ok()) {
            return st;
          }
        }
      }
    } else if (child_table->HasToastEligibleColumn()) {
      auto cur_raw = txn_->GetIncludingStatement(m.pk_key);
      if (!cur_raw.ok()) {
        return cur_raw.status();
      }
      if (cur_raw.value().has_value()) {
        old_raw_row = std::move(*cur_raw.value());
      }
    }

    std::vector<Value> new_row = old_row;
    for (size_t i = 0; i < child_fk_col_indices.size(); ++i) {
      const uint32_t cidx = child_fk_col_indices[i];
      const ColumnDef& col = child_table->columns[cidx];

      if (action == ForeignKeyAction::SET_NULL) {
        new_row[cidx] = Value::Null(col.type);
      } else if (action == ForeignKeyAction::SET_DEFAULT) {
        if (col.identity != IdentityKind::NONE && col.identity_seq_id != 0) {
          auto nv = catalog_->NextVal(col.identity_seq_id, txn_);
          if (!nv.ok()) {
            return nv.status();
          }
          if (col.type.id == TypeId::INT4) {
            if (nv.value() < std::numeric_limits<int32_t>::min() ||
                nv.value() > std::numeric_limits<int32_t>::max()) {
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "integer out of range");
            }
            new_row[cidx] = Value::MakeInt4(static_cast<int32_t>(nv.value()));
          } else {
            new_row[cidx] = Value::MakeInt8(nv.value());
          }
        } else if (bound_defaults[i] != nullptr) {
          auto eval_res =
              fk_detail::EvalOneRow(*bound_defaults[i], {}, {}, exec_ctx_);
          if (!eval_res.ok()) {
            return eval_res.status();
          }
          new_row[cidx] = std::move(eval_res).value();
        } else {
          new_row[cidx] = Value::Null(col.type);
        }
      } else {
        // `ON UPDATE CASCADE`: cast the parent's new value directly into the
        // child column type, propagating overflow (`22003`) or cast errors.
        const Value& pnew = spec.new_parent_key_vals[i];
        if (pnew.IsNull()) {
          new_row[cidx] = Value::Null(col.type);
        } else if (pnew.Type() == col.type) {
          new_row[cidx] = pnew;
        } else {
          PhysicalCastExpr cast_expr(
              std::make_unique<PhysicalConstantExpr>(pnew), col.type);
          auto cast_res = fk_detail::EvalOneRow(cast_expr, {}, {}, exec_ctx_);
          if (!cast_res.ok()) {
            return cast_res.status();
          }
          new_row[cidx] = std::move(cast_res).value();
        }
      }
    }

    // Recompute any child `GENERATED ALWAYS AS (...) STORED` columns whose
    // referenced base columns were mutated by this FK cascade action.
    if (fk_cascade_exprs_ != nullptr) {
      const auto it = fk_cascade_exprs_->find(child_table->table_id);
      if (it != fk_cascade_exprs_->end() &&
          !it->second.generated_cols.empty()) {
        const size_t user_c = UserColCount(*child_table);
        std::vector<LogicalType> child_user_types;
        child_user_types.reserve(user_c);
        for (size_t c = 0; c < user_c; ++c) {
          child_user_types.push_back(child_table->columns[c].type);
        }
        if (Status st = detail::EvaluateGeneratedColumns(
                *child_table, it->second.generated_cols, child_user_types,
                &new_row, exec_ctx_);
            !st.ok()) {
          return st;
        }
      }
    }

    // Enforce `NOT NULL` (`23502`) across all columns of `child_table`.
    for (size_t c = 0; c < child_table->columns.size(); ++c) {
      if (!child_table->columns[c].nullable && new_row[c].IsNull()) {
        return Status::Errorf(
            SqlState::NOT_NULL_VIOLATION,
            "null value in column \"{}\" of relation \"{}\" violates not-null "
            "constraint",
            child_table->columns[c].name, child_table->table_name);
      }
    }

    // Enforce all pre-bound `CHECK` constraints (`23514`).
    if (Status st = ValidateChildChecks(*child_table, new_row,
                                        fk_cascade_exprs_, exec_ctx_);
        !st.ok()) {
      return st;
    }

    PlannedChildMutation pm;
    pm.old_pk_key =
        detail::EncodePkFromRowValues(*child_table, old_row, &pm.old_pk_vals);
    pm.new_pk_key =
        detail::EncodePkFromRowValues(*child_table, new_row, &pm.new_pk_vals);
    pm.old_raw_row = std::move(old_raw_row);
    pm.old_row = std::move(old_row);
    pm.new_row = std::move(new_row);
    const uint64_t pm_bytes = sizeof(PlannedChildMutation) +
                              pm.old_pk_key.capacity() +
                              pm.new_pk_key.capacity() +
                              fk_detail::EstimateValueVecBytes(pm.old_row) +
                              fk_detail::EstimateValueVecBytes(pm.new_row) +
                              fk_detail::EstimateValueVecBytes(pm.old_pk_vals) +
                              fk_detail::EstimateValueVecBytes(pm.new_pk_vals);
    if (Status st = plan_res.TryAdd(pm_bytes); !st.ok()) {
      return st;
    }
    plan.push_back(std::move(pm));
  }

  // Phase B: Tombstone ALL vacated old PK keys and old index keys first so
  // batch shifts like `1->2, 2->3` on a `UNIQUE` or PK FK column never falsely
  // collide with each other.
  const uint32_t csid = child_table->effective_storage_id();
  txn_->RecordStorageTableMapping(csid, child_table->table_id);
  DataChunk reusable_idx_chunk;
  auto eval_child_idx = [&](const IndexCatalogEntry& idx,
                            std::span<const Value> row,
                            std::span<const Value> pk_vals)
      -> Result<std::optional<detail::EncodedIndexRecord>> {
    if (const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(child_inline_idxs, idx.index_id);
        compiled != nullptr && !compiled->IsPlainBtree()) {
      return EvalBtreeIndexRecord(*compiled, csid, child_idx_user_types, row,
                                  pk_vals, exec_ctx_, &reusable_idx_chunk);
    }
    return std::optional<detail::EncodedIndexRecord>{
        detail::EncodeIndexRecordFromRow(csid, idx, row, pk_vals)};
  };

  for (size_t idx = 0; idx < plan.size(); ++idx) {
    if (exec_ctx_ != nullptr && (idx & 255u) == 0u) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const PlannedChildMutation& pm = plan[idx];
    if (pm.old_pk_key != pm.new_pk_key) {
      if (Status st =
              detail::BufferTableRowDelete(*child_table, pm.old_pk_key, txn_);
          !st.ok()) {
        return st;
      }
    }
    for (const IndexCatalogEntry& cidx : child_table->indexes) {
      if (!cidx.IsInlineIndex()) {
        continue;
      }
      if (cidx.IsGin()) {
        const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(child_inline_idxs, cidx.index_id);
        if (compiled == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer update Phase B: missing CompiledInlineIndex for GIN "
              "index");
        }
        auto old_keys_res =
            EvalGinIndexKeys(*compiled, child_idx_user_types, pm.old_row,
                             exec_ctx_, &reusable_idx_chunk);
        if (!old_keys_res.ok()) {
          return old_keys_res.status();
        }
        for (const std::string& gk : old_keys_res.value()) {
          if (Status st = txn_->BufferDelete(KeyCodec::EncodeGinIndexKey(
                  csid, cidx.index_id, gk, pm.old_pk_vals));
              !st.ok()) {
            return st;
          }
        }
        continue;
      }
      auto old_res = eval_child_idx(cidx, pm.old_row, pm.old_pk_vals);
      if (!old_res.ok()) {
        return old_res.status();
      }
      if (!old_res.value().has_value()) {
        continue;
      }
      if (Status st = txn_->BufferDelete(old_res.value()->key); !st.ok()) {
        return st;
      }
    }
  }

  // Phase C: Enforce canonical `unique idx (asc index_id) -> pk` EXCLUSIVE
  // destination row locking, check uniqueness against both local mutations and
  // `GetLatestCommittedRow` (recording `RecordReadCommittedConflictTs` when
  // overwriting a post-snapshot tombstone under `READ COMMITTED`), and buffer
  // updated rows & index entries.
  auto check_and_prepare_dst_unique =
      [&](const std::string& key,
          const std::string& constraint_name) -> Status {
    auto has_stmt = txn_->HasPendingStatementWrite(key);
    if (!has_stmt.ok()) {
      return has_stmt.status();
    }
    auto has_local = txn_->HasLocalWrite(key);
    if (!has_local.ok()) {
      return has_local.status();
    }
    if (has_stmt.value() || has_local.value()) {
      auto cur = txn_->GetIncludingStatement(key);
      if (!cur.ok()) {
        return cur.status();
      }
      if (cur.value().has_value()) {
        return Status::Errorf(
            SqlState::UNIQUE_VIOLATION,
            "duplicate key value violates unique constraint \"{}\"",
            constraint_name);
      }
      return Status::Ok();
    }

    if (child_table->IsTieredCold() && key.size() >= 6 &&
        static_cast<uint8_t>(key[0]) == KeyCodec::kTablePrefix) {
      return CheckColdChildDestPkUnique(*child_table, key, constraint_name);
    }
    auto latest = txn_->GetLatestCommittedRow(key);
    if (!latest.ok()) {
      return latest.status();
    }
    if (latest.value().exists && !latest.value().is_tombstone) {
      if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
          latest.value().commit_ts > txn_->read_ts()) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent insert on child "
            "unique key during foreign key cascade");
      }
      return Status::Errorf(
          SqlState::UNIQUE_VIOLATION,
          "duplicate key value violates unique constraint \"{}\"",
          constraint_name);
    }
    if (latest.value().exists && latest.value().is_tombstone &&
        latest.value().commit_ts > txn_->read_ts()) {
      if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
        auto snap = txn_->GetIncludingStatement(key);
        if (!snap.ok()) {
          return snap.status();
        }
        if (snap.value().has_value()) {
          return Status::Errorf(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint \"{}\"",
              constraint_name);
        }
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent delete on child "
            "unique key during foreign key cascade");
      }
      if (Status st = txn_->RecordReadCommittedConflictTs(
              key, latest.value().commit_ts);
          !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  };

  for (size_t idx = 0; idx < plan.size(); ++idx) {
    if (exec_ctx_ != nullptr && (idx & 255u) == 0u) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const PlannedChildMutation& pm = plan[idx];
    // 1. Pre-compute new index entries and lock non-NULL UNIQUE index keys in
    //    ascending `index_id` order STRICTLY BEFORE locking `pm.new_pk_key`.
    std::vector<detail::EncodedIndexRecord> new_idx_recs;
    new_idx_recs.reserve(child_table->indexes.size());
    struct UniqueDstCheck {
      uint32_t index_id = 0;
      std::string key;
      std::string name;
    };
    std::vector<UniqueDstCheck> unique_dsts;
    for (const IndexCatalogEntry& cidx : child_table->indexes) {
      if (!cidx.IsInlineIndex()) {
        continue;
      }
      if (cidx.IsGin()) {
        const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(child_inline_idxs, cidx.index_id);
        if (compiled == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "FkEnforcer update Phase C: missing CompiledInlineIndex for GIN "
              "index");
        }
        auto new_keys_res =
            EvalGinIndexKeys(*compiled, child_idx_user_types, pm.new_row,
                             exec_ctx_, &reusable_idx_chunk);
        if (!new_keys_res.ok()) {
          return new_keys_res.status();
        }
        for (const std::string& gk : new_keys_res.value()) {
          new_idx_recs.push_back(detail::EncodedIndexRecord{
              KeyCodec::EncodeGinIndexKey(csid, cidx.index_id, gk,
                                          pm.new_pk_vals),
              std::string{},
              /*is_unique_non_null=*/false,
          });
        }
        continue;
      }
      auto new_res = eval_child_idx(cidx, pm.new_row, pm.new_pk_vals);
      if (!new_res.ok()) {
        return new_res.status();
      }
      if (!new_res.value().has_value()) {
        continue;
      }
      detail::EncodedIndexRecord new_rec = std::move(*new_res.value());
      if (new_rec.is_unique_non_null) {
        unique_dsts.push_back(
            UniqueDstCheck{cidx.index_id, new_rec.key, cidx.index_name});
      }
      new_idx_recs.push_back(std::move(new_rec));
    }

    std::sort(unique_dsts.begin(), unique_dsts.end(),
              [](const UniqueDstCheck& a, const UniqueDstCheck& b) {
                if (a.index_id != b.index_id) {
                  return a.index_id < b.index_id;
                }
                return a.key < b.key;
              });

    for (const UniqueDstCheck& u : unique_dsts) {
      auto u_lock = txn_->AcquireRowLock(
          u.key, child_table->table_id, RowLockMode::EXCLUSIVE,
          LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
      if (!u_lock.ok()) {
        return u_lock.status();
      }
      if (Status st = check_and_prepare_dst_unique(u.key, u.name); !st.ok()) {
        return st;
      }
    }

    // 2. Lock and validate destination PK key (if PK changed).
    if (pm.new_pk_key != pm.old_pk_key) {
      auto dst_lock = txn_->AcquireRowLock(
          pm.new_pk_key, child_table->table_id, RowLockMode::EXCLUSIVE,
          LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
      if (!dst_lock.ok()) {
        return dst_lock.status();
      }
      const std::string pk_name = child_table->EffectivePkName();
      if (Status st = check_and_prepare_dst_unique(
              pm.new_pk_key,
              pk_name.empty() ? (child_table->table_name + "_pkey") : pk_name);
          !st.ok()) {
        return st;
      }
    }

    const WriteIntent intent = (pm.new_pk_key == pm.old_pk_key)
                                   ? WriteIntent::UPDATE_OR_DELETE
                                   : WriteIntent::INSERT;
    std::vector<PreservedToastCell> preserved_toast;
    std::vector<std::string> old_blobs_to_delete;
    if (child_table->HasToastEligibleColumn() && !pm.old_raw_row.empty()) {
      std::vector<uint8_t> modified_mask(child_table->columns.size(), 0u);
      for (uint32_t cidx : child_fk_col_indices) {
        if (cidx < modified_mask.size()) {
          modified_mask[cidx] = 1u;
        }
      }
      if (fk_cascade_exprs_ != nullptr) {
        if (const auto it = fk_cascade_exprs_->find(child_table->table_id);
            it != fk_cascade_exprs_->end()) {
          for (const CompiledGeneratedCol& gc : it->second.generated_cols) {
            if (gc.col_idx < modified_mask.size()) {
              modified_mask[gc.col_idx] = 1u;
            }
          }
        }
      }
      if (Status st = detail::AnalyzeOldRowToastCells(
              *child_table, full_types, pm.old_raw_row, modified_mask,
              &preserved_toast, &old_blobs_to_delete);
          !st.ok()) {
        return st;
      }
    }

    auto enc_row_res = detail::EncodeTableRowWithToastAndStageBlobs(
        *child_table, pm.new_row, txn_, preserved_toast);
    if (!enc_row_res.ok()) {
      return enc_row_res.status();
    }
    std::string enc_row = std::move(enc_row_res).value();
    if (Status st = txn_->BufferPut(pm.new_pk_key, std::move(enc_row), intent);
        !st.ok()) {
      return st;
    }
    detail::RecordCaggDirtyTableRowPair(txn_, catalog_, *child_table,
                                        pm.old_row, pm.new_row);
    for (std::string& old_blob_key : old_blobs_to_delete) {
      if (Status st = txn_->BufferDelete(std::move(old_blob_key)); !st.ok()) {
        return st;
      }
    }

    for (detail::EncodedIndexRecord& rec : new_idx_recs) {
      if (Status st =
              txn_->BufferPut(rec.key, std::move(rec.val), WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
    }

    // Phase D: Record updated child row for outgoing FK checks (critical for
    // `SET DEFAULT` and secondary FKs on `child_table`), and enqueue a parent
    // update event for any grandchildren referencing `child_table`.
    if (!child_table->foreign_keys.empty()) {
      const uint64_t chk_bytes = sizeof(ChildCheckItem) +
                                 pm.new_pk_key.capacity() +
                                 fk_detail::EstimateValueVecBytes(pm.new_row);
      if (Status st = child_checks_res_.TryAdd(chk_bytes); !st.ok()) {
        return st;
      }
      child_checks_.push_back(
          ChildCheckItem{child_table, pm.new_pk_key, pm.new_row});
    }
    const uint64_t next_bytes = sizeof(ParentEvent) +
                                fk_detail::EstimateValueVecBytes(pm.old_row) +
                                fk_detail::EstimateValueVecBytes(pm.new_row);
    if (next_wave_res != nullptr) {
      if (Status st = next_wave_res->TryAdd(next_bytes); !st.ok()) {
        return st;
      }
    }
    next_wave->push_back(
        ParentEvent{/*is_delete=*/false, child_table, pm.old_row, pm.new_row});
  }

  return Status::Ok();
}

}  // namespace rocksql
