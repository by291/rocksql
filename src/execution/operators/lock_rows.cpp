// =============================================================================
// execution/operators/lock_rows.cpp — PhysicalLockRows & Shared EPQ Helpers
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog.hpp"
#include "catalog/partition_directory.hpp"
#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "execution/expression_executor.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace detail {

void BuildFullTableSchemaTypes(const TableCatalogEntry& table,
                               std::vector<LogicalType>* out_types,
                               std::vector<uint32_t>* out_col_indices) {
  assert(out_types != nullptr && out_col_indices != nullptr);
  const size_t total_cols = table.columns.size();
  out_types->clear();
  out_types->reserve(total_cols);
  out_col_indices->clear();
  out_col_indices->reserve(total_cols);

  for (size_t c = 0; c < total_cols; ++c) {
    out_types->push_back(table.columns[c].type);
    out_col_indices->push_back(static_cast<uint32_t>(c));
  }
}

std::string EncodePkFromRowValues(const TableCatalogEntry& table,
                                  std::span<const Value> row,
                                  std::vector<Value>* out_pk_vals) {
  out_pk_vals->clear();
  out_pk_vals->reserve(table.pk_col_indices.size());
  for (uint32_t pk_idx : table.pk_col_indices) {
    out_pk_vals->push_back(row[pk_idx]);
  }
  return KeyCodec::EncodeTableLogicalKey(table.effective_storage_id(),
                                         *out_pk_vals);
}

EncodedIndexRecord EncodeIndexRecordFromRow(uint32_t table_id,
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
    rec.key = KeyCodec::EncodeNonUniqueIndexKey(table_id, idx.index_id,
                                                idx_vals, is_desc, pk_vals);
    rec.is_unique_non_null = false;
    rec.val = KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_vals);
  }

  return rec;
}

Status RecordRowIndexConflictTs(
    const TableCatalogEntry& table, std::span<const Value> row,
    std::span<const Value> pk_vals, uint64_t conflict_ts, Transaction* txn,
    std::span<const CompiledInlineIndex> inline_indexes,
    std::span<const LogicalType> user_schema_types,
    const ExecContext* exec_ctx) {
  if (txn == nullptr) {
    return Status::Ok();
  }
  const uint32_t sid = table.effective_storage_id();
  txn->RecordStorageTableMapping(sid, table.table_id);
  DataChunk reusable_chunk;
  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.IsInlineIndex()) {
      continue;
    }
    if (idx.IsGin()) {
      const CompiledInlineIndex* compiled =
          FindCompiledInlineIndex(inline_indexes, idx.index_id);
      if (compiled == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RecordRowIndexConflictTs: missing CompiledInlineIndex for GIN "
            "index");
      }
      auto keys_res = EvalGinIndexKeys(*compiled, user_schema_types, row,
                                       exec_ctx, &reusable_chunk);
      if (!keys_res.ok()) {
        return keys_res.status();
      }
      for (const std::string& gk : keys_res.value()) {
        const std::string gin_key =
            KeyCodec::EncodeGinIndexKey(sid, idx.index_id, gk, pk_vals);
        if (Status st =
                txn->RecordReadCommittedConflictTs(gin_key, conflict_ts);
            !st.ok()) {
          return st;
        }
      }
      continue;
    }
    if (const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(inline_indexes, idx.index_id);
        compiled != nullptr && !compiled->IsPlainBtree()) {
      auto rec_res =
          EvalBtreeIndexRecord(*compiled, sid, user_schema_types, row, pk_vals,
                               exec_ctx, &reusable_chunk);
      if (!rec_res.ok()) {
        return rec_res.status();
      }
      if (!rec_res.value().has_value()) {
        continue;
      }
      if (Status st = txn->RecordReadCommittedConflictTs(rec_res.value()->key,
                                                         conflict_ts);
          !st.ok()) {
        return st;
      }
      continue;
    }

    if (!idx.IsPlainBtree()) {
      continue;
    }
    const EncodedIndexRecord rec =
        EncodeIndexRecordFromRow(sid, idx, row, pk_vals);
    if (Status st = txn->RecordReadCommittedConflictTs(rec.key, conflict_ts);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

void PopulateOneRowChunk(std::span<const LogicalType> schema_types,
                         std::span<const Value> row, DataChunk* chunk) {
  assert(chunk != nullptr);
  if (chunk->column_count() != schema_types.size() || chunk->capacity() < 1) {
    chunk->Initialize(schema_types, /*capacity=*/1);
  } else {
    chunk->Reset();
  }
  WriteRowValuesToChunk(row, chunk, /*dst_row=*/0, /*dst_col_offset=*/0);
  chunk->SetCardinality(1);
}

Result<PostLockCheckResult> CheckPostLockRow(
    const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema_types,
    std::span<const uint32_t> all_col_indices, std::string_view logical_key,
    bool allow_single_table_epq, const PhysicalExpr* epq_predicate,
    Transaction* txn, const ExecContext* exec_ctx) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CheckPostLockRow called with null txn");
  }

  // If O(1) `TRUNCATE TABLE` swapped `table.storage_id` at a commit timestamp
  // strictly newer than `txn->read_ts()`, every row scanned from the prior
  // storage generation was concurrently deleted:
  //   - `REPEATABLE READ` / `SERIALIZABLE` raise `40001 SERIALIZATION_FAILURE`
  //     strictly before consulting `HasLocalWrite` as defense-in-depth.
  //   - `READ COMMITTED` skips the row (`SKIP_ROW`).
  if (table.effective_storage_id_for_read_ts(txn->read_ts()) !=
      table.effective_storage_id()) {
    if (txn->isolation_level() != IsolationLevel::READ_COMMITTED) {
      return Status::Error(
          SqlState::SERIALIZATION_FAILURE,
          "could not serialize access due to concurrent update");
    }
    return PostLockCheckResult{PostLockCheckAction::SKIP_ROW, 0, {}, {}};
  }

  // Rows already modified earlier inside this same transaction hold an
  // EXCLUSIVE lock from that earlier statement, so no concurrent transaction
  // could have committed a newer version in RocksDB since.
  auto has_local = txn->HasLocalWrite(logical_key);
  if (!has_local.ok()) {
    return has_local.status();
  }
  if (has_local.value()) {
    return PostLockCheckResult{PostLockCheckAction::KEEP_ORIGINAL, 0, {}, {}};
  }

  // Fast O(1) conflict-free short-circuit: the upstream scan already confirmed
  // this row was live at `txn->read_ts()`. Any concurrent transaction that
  // modified `logical_key` and released its row lock MUST have updated
  // `TableWriteTsTracker` and published `watermark_->Complete(commit_ts)`
  // strictly before releasing row locks in `TxnManager::Commit()`. Therefore,
  // if no commit has been published after `read_ts()` (or none touched
  // `table.table_id`), no newer committed version can exist — skip the
  // redundant `RocksEngine::GetAtTimestamp` probe completely.
  if (txn->VisibleTs() <= txn->read_ts() ||
      !txn->HasTableWritesAfter(table.table_id)) {
    return PostLockCheckResult{PostLockCheckAction::KEEP_ORIGINAL, 0, {}, {}};
  }

  auto latest_res = txn->GetLatestCommittedRow(logical_key);
  if (!latest_res.ok()) {
    return latest_res.status();
  }
  const Transaction::LatestCommittedRow& latest = latest_res.value();

  if (!latest.exists || latest.commit_ts <= txn->read_ts()) {
    return PostLockCheckResult{PostLockCheckAction::KEEP_ORIGINAL, 0, {}, {}};
  }

  // Concurrent modification committed strictly after our statement/txn
  // snapshot began:
  //   - REPEATABLE READ and SERIALIZABLE must fail immediately with 40001
  //     (snapshot / serializable isolation never re-evaluates newer tuples).
  //   - READ COMMITTED runs single-table EvalPlanQual (EPQ) re-check.
  if (txn->isolation_level() != IsolationLevel::READ_COMMITTED) {
    return Status::Error(SqlState::SERIALIZATION_FAILURE,
                         "could not serialize access due to concurrent update");
  }

  if (latest.is_tombstone || RowCodec::IsColdPatchTombstone(latest.value)) {
    return PostLockCheckResult{PostLockCheckAction::SKIP_ROW, 0, {}, {}};
  }

  if (!allow_single_table_epq) {
    // Multi-table join EPQ is not supported, so
    // concurrent live updates to join rows serialize cleanly via 40001.
    return Status::Error(SqlState::SERIALIZATION_FAILURE,
                         "could not serialize access due to concurrent update");
  }

  // Post-snapshot committed rows under READ COMMITTED may reference newly
  // written `cf_blob` entries whose commit timestamp exceeds `txn->read_ts()`.
  // Resolve external TOAST pointers at `max(latest.commit_ts, txn->read_ts())`.
  const uint64_t toast_read_ts = std::max(latest.commit_ts, txn->read_ts());
  SnapshotToastResolver toast_resolver(txn->storage_access(), toast_read_ts);
  auto decoded_res = DecodeTableRow(table, latest.value, full_schema_types,
                                    all_col_indices, &toast_resolver);
  if (!decoded_res.ok()) {
    return decoded_res.status();
  }
  std::vector<Value> fresh_row = std::move(decoded_res).value();

  if (epq_predicate != nullptr) {
    DataChunk epq_chunk;
    PopulateOneRowChunk(full_schema_types, fresh_row, &epq_chunk);

    SelectionVector sel;
    auto sel_res =
        ExpressionExecutor::Select(*epq_predicate, epq_chunk, &sel, exec_ctx);
    if (!sel_res.ok()) {
      return sel_res.status();
    }
    if (sel_res.value() == 0) {
      return PostLockCheckResult{PostLockCheckAction::SKIP_ROW, 0, {}, {}};
    }
  }

  return PostLockCheckResult{PostLockCheckAction::REFRESHED, latest.commit_ts,
                             std::move(fresh_row), latest.value};
}

Result<std::string> EncodeTableRowWithToastAndStageBlobs(
    const TableCatalogEntry& table, std::span<const Value> row_vals,
    Transaction* txn, std::span<const PreservedToastCell> preserved) {
  if (!table.HasToastEligibleColumn()) {
    return RowCodec::EncodeLiveRow(table.schema_version, row_vals);
  }
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "EncodeTableRowWithToastAndStageBlobs: null transaction");
  }

  const size_t n = table.columns.size();
  std::vector<uint32_t> col_ids;
  col_ids.reserve(n);
  for (const ColumnDef& col : table.columns) {
    col_ids.push_back(col.col_id);
  }

  auto encoded_res = ToastCodec::EncodeRowWithToast(
      table.schema_version, table.effective_storage_id(), col_ids, row_vals,
      table.toast_options, txn->storage_access(), preserved);
  if (!encoded_res.ok()) {
    return encoded_res.status();
  }

  ToastEncodedRow encoded = std::move(encoded_res).value();
  for (auto& [blob_key, blob_payload] : encoded.new_blobs) {
    if (Status st = txn->BufferPut(std::move(blob_key), std::move(blob_payload),
                                   WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
  }
  return std::move(encoded.encoded_row);
}

Status AnalyzeOldRowToastCells(
    const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema_types,
    std::string_view old_raw_row, std::span<const uint8_t> modified_mask,
    std::vector<PreservedToastCell>* out_preserved,
    std::vector<std::string>* out_old_blob_keys_to_delete,
    std::vector<Value>* inout_row_for_missing_defaults) {
  if (out_preserved != nullptr) {
    out_preserved->clear();
  }
  if (out_old_blob_keys_to_delete != nullptr) {
    out_old_blob_keys_to_delete->clear();
  }
  if (!table.HasToastEligibleColumn() || old_raw_row.empty() ||
      RowCodec::IsColdPatchTombstone(old_raw_row)) {
    return Status::Ok();
  }

  const size_t total_cols = table.columns.size();
  if (modified_mask.size() != total_cols) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AnalyzeOldRowToastCells: modified_mask size mismatch");
  }

  std::vector<uint32_t> toast_cols;
  toast_cols.reserve(total_cols);
  for (size_t c = 0; c < total_cols; ++c) {
    if (IsToastEligibleType(table.columns[c].type.id)) {
      toast_cols.push_back(static_cast<uint32_t>(c));
    }
  }
  if (toast_cols.empty()) {
    return Status::Ok();
  }

  if (out_preserved != nullptr) {
    out_preserved->assign(total_cols, PreservedToastCell{});
  }

  bool any_preserved = false;
  Status st = ForEachTableRowCellEx(
      table, old_raw_row, full_schema_types, toast_cols,
      [&](size_t pos, const LogicalType& /*col_type*/, bool is_null,
          std::string_view cell, bool is_toasted) -> Status {
        const uint32_t col_idx = toast_cols[pos];
        if (modified_mask[col_idx] != 0u) {
          if (!is_null && is_toasted && !cell.empty() &&
              static_cast<uint8_t>(cell[0]) ==
                  static_cast<uint8_t>(ToastCellTag::EXTERNAL_POINTER)) {
            auto ptr_res = ExternalToastPointer::Decode(cell);
            if (!ptr_res.ok()) {
              return ptr_res.status();
            }
            if (out_old_blob_keys_to_delete != nullptr) {
              out_old_blob_keys_to_delete->push_back(ptr_res.value().BlobKey());
            }
          }
          return Status::Ok();
        }

        const ColumnDef& col_def = table.columns[col_idx];
        if (!col_def.nullable && is_null) {
          return Status::Error(SqlState::NOT_NULL_VIOLATION,
                               "null value in column \"" + col_def.name +
                                   "\" of relation \"" + table.table_name +
                                   "\" violates not-null constraint");
        }
        if (out_preserved != nullptr) {
          (*out_preserved)[col_idx] = PreservedToastCell{
              .use_raw = true,
              .is_null = is_null,
              .is_toasted = is_toasted,
              .raw_cell = cell,
          };
          any_preserved = true;
        }
        return Status::Ok();
      },
      [&](size_t pos, const Value& default_val) -> Status {
        const uint32_t col_idx = toast_cols[pos];
        if (modified_mask[col_idx] != 0u) {
          return Status::Ok();
        }
        const ColumnDef& col_def = table.columns[col_idx];
        if (!col_def.nullable && default_val.IsNull()) {
          return Status::Error(SqlState::NOT_NULL_VIOLATION,
                               "null value in column \"" + col_def.name +
                                   "\" of relation \"" + table.table_name +
                                   "\" violates not-null constraint");
        }
        if (inout_row_for_missing_defaults != nullptr &&
            col_idx < inout_row_for_missing_defaults->size()) {
          (*inout_row_for_missing_defaults)[col_idx] = default_val;
        }
        return Status::Ok();
      });
  if (!st.ok()) {
    return st;
  }

  if (out_preserved != nullptr && !any_preserved) {
    out_preserved->clear();
  }
  return Status::Ok();
}

Status BufferDeleteRowExternalBlobs(const TableCatalogEntry& table,
                                    std::string_view raw_row,
                                    Transaction* txn) {
  if (!table.HasToastEligibleColumn() || raw_row.empty() ||
      RowCodec::IsColdPatchTombstone(raw_row) ||
      !RowCodec::HasToastMeta(raw_row)) {
    return Status::Ok();
  }
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BufferDeleteRowExternalBlobs: null transaction");
  }

  std::vector<ExternalToastPointer> ptrs;
  if (Status st = ToastCodec::ExtractExternalToastPointers(raw_row, &ptrs);
      !st.ok()) {
    return st;
  }
  for (const ExternalToastPointer& ptr : ptrs) {
    if (Status st = txn->BufferDelete(ptr.BlobKey()); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status BufferTableRowDelete(const TableCatalogEntry& table, std::string pk_key,
                            Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BufferTableRowDelete: null transaction");
  }
  if (table.IsTieredCold()) {
    return txn->BufferPut(std::move(pk_key),
                          std::string(RowCodec::ColdPatchTombstoneView()),
                          WriteIntent::COLD_DELETE);
  }
  return txn->BufferDelete(std::move(pk_key));
}

Result<bool> ColdPkExistsAtSnapshot(const TableCatalogEntry& table,
                                    const Transaction* txn,
                                    const ExecContext* exec_ctx,
                                    std::string_view logical_pk_key) {
  if (!table.IsTieredCold() || logical_pk_key.size() < 6 ||
      static_cast<uint8_t>(logical_pk_key[0]) != KeyCodec::kTablePrefix) {
    return false;
  }
  if (exec_ctx == nullptr || exec_ctx->services.columnar_manager == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColdPkExistsAtSnapshot: ColumnarManager unavailable for cold tiered "
        "partition");
  }
  auto res = exec_ctx->services.columnar_manager->LookupColdRowByPk(
      table, txn, txn->read_ts(), logical_pk_key.substr(6), {},
      /*include_statement=*/false, kOltpScanReadOptions);
  if (!res.ok()) {
    return res.status();
  }
  return res.value().status == ColdPkLookupStatus::FOUND_IN_PATCH ||
         res.value().status == ColdPkLookupStatus::FOUND_IN_COLD_PAX;
}

Result<bool> FetchColdRowForPostLockUpdate(
    const TableCatalogEntry& table, const Transaction* txn,
    const ExecContext* exec_ctx, std::string_view logical_pk_key,
    std::span<const uint32_t> all_col_indices, std::vector<Value>* out_full_row,
    std::string* out_raw_row) {
  if (exec_ctx == nullptr || exec_ctx->services.columnar_manager == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "FetchColdRowForPostLockUpdate: ColumnarManager unavailable for cold "
        "tiered partition");
  }
  if (logical_pk_key.size() < 6) {
    return false;
  }
  auto res = exec_ctx->services.columnar_manager->LookupColdRowByPk(
      table, txn, txn->read_ts(), logical_pk_key.substr(6), all_col_indices,
      /*include_statement=*/false, kOltpScanReadOptions);
  if (!res.ok()) {
    return res.status();
  }
  if (res.value().status == ColdPkLookupStatus::NOT_FOUND ||
      res.value().status == ColdPkLookupStatus::TOMBSTONED_IN_PATCH) {
    return false;
  }
  *out_full_row = std::move(res.value().decoded_needed);
  if (res.value().status == ColdPkLookupStatus::FOUND_IN_PATCH) {
    *out_raw_row = std::move(res.value().raw_row_value);
  } else {
    out_raw_row->clear();
  }
  return true;
}

Status EvaluateCheckConstraints(
    const TableCatalogEntry& table,
    std::span<const PhysicalCheckConstraint> check_constraints,
    std::span<const LogicalType> user_schema_types,
    std::span<const Value> row_vals, const ExecContext* exec_ctx) {
  if (check_constraints.empty()) {
    return Status::Ok();
  }

  DataChunk row_chunk;
  PopulateOneRowChunk(user_schema_types,
                      row_vals.subspan(0, user_schema_types.size()),
                      &row_chunk);

  for (const PhysicalCheckConstraint& chk : check_constraints) {
    if (chk.expr == nullptr) {
      continue;
    }

    Vector res_vec(LogicalType{TypeId::BOOLEAN}, 1);
    if (Status st = ExpressionExecutor::Evaluate(*chk.expr, row_chunk, &res_vec,
                                                 exec_ctx);
        !st.ok()) {
      return st;
    }

    // Per SQL standard and PostgreSQL, `CHECK` fails ONLY on non-NULL `false`
    // (`true` and `NULL`/UNKNOWN both pass).
    if (!res_vec.IsNull(0) && !res_vec.GetBool(0)) {
      return Status::Errorf(
          SqlState::CHECK_VIOLATION,
          "new row for relation \"{}\" violates check constraint \"{}\"",
          table.table_name, chk.name);
    }
  }

  return Status::Ok();
}

Status EvaluatePartitionBoundConstraint(const TableCatalogEntry& table,
                                        std::span<const Value> row_vals,
                                        Catalog* catalog, Transaction* txn) {
  if (!table.IsPartitionChild() || !table.partition_bound.has_value()) {
    return Status::Ok();
  }

  const size_t arity = table.self_partition_key_col_indices.size();
  if (arity == 0 || table.self_partition_strategy == PartitionStrategy::NONE) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "partition child \"{}\" is missing derived partition key metadata",
        table.table_name);
  }

  std::vector<std::string> encoded_storage;
  encoded_storage.reserve(arity);
  std::vector<std::optional<std::string_view>> key_views;
  key_views.reserve(arity);

  for (uint32_t col_idx : table.self_partition_key_col_indices) {
    if (col_idx >= row_vals.size()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "partition key column index {} out of bounds for \"{}\"", col_idx,
          table.table_name);
    }
    const Value& val = row_vals[col_idx];
    if (val.IsNull()) {
      key_views.push_back(std::nullopt);
      continue;
    }

    Value canonical = val;
    if (canonical.Type().id == TypeId::FLOAT8 && canonical.GetFloat8() == 0.0) {
      canonical = Value::MakeFloat8(0.0);
    }
    std::string enc;
    KeyCodec::EncodeValueAsc(canonical, &enc);
    encoded_storage.push_back(std::move(enc));
    key_views.emplace_back(encoded_storage.back());
  }

  bool matches = false;
  if (table.partition_bound->is_default) {
    if (catalog == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "EvaluatePartitionBoundConstraint: null Catalog for DEFAULT child");
    }
    auto dir = catalog->GetPartitionDirectory(table.parent_table_id, txn);
    if (dir == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "missing PartitionDirectory for parent of DEFAULT partition \"{}\"",
          table.table_name);
    }
    matches = dir->RowMatchesChild(table.table_id, key_views);
  } else {
    matches = RowMatchesPartitionBound(table.self_partition_strategy,
                                       *table.partition_bound, key_views);
  }

  if (!matches) {
    return Status::Errorf(
        SqlState::CHECK_VIOLATION,
        "new row for relation \"{}\" violates partition constraint",
        table.table_name);
  }
  return Status::Ok();
}

Status EvaluateGeneratedColumns(const TableCatalogEntry& table,
                                std::span<const CompiledGeneratedCol> gen_cols,
                                std::span<const LogicalType> user_schema_types,
                                std::vector<Value>* row_vals,
                                const ExecContext* exec_ctx) {
  if (gen_cols.empty()) {
    return Status::Ok();
  }
  if (row_vals == nullptr || row_vals->size() < user_schema_types.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "EvaluateGeneratedColumns: row width smaller than user schema");
  }

  DataChunk row_chunk;
  PopulateOneRowChunk(
      user_schema_types,
      std::span<const Value>(row_vals->data(), user_schema_types.size()),
      &row_chunk);

  for (const CompiledGeneratedCol& gc : gen_cols) {
    if (gc.expr == nullptr || gc.col_idx >= table.columns.size() ||
        gc.col_idx >= row_vals->size()) {
      continue;
    }

    const LogicalType& target_type = table.columns[gc.col_idx].type;
    Vector out_vec(target_type, 1);
    if (Status st = ExpressionExecutor::Evaluate(*gc.expr, row_chunk, &out_vec,
                                                 exec_ctx);
        !st.ok()) {
      return st;
    }

    Value v = out_vec.GetValue(0);
    if (v.IsNull() && v.Type().id == TypeId::SQL_NULL) {
      v = Value::Null(target_type);
    }
    (*row_vals)[gc.col_idx] = std::move(v);
  }

  return Status::Ok();
}

}  // namespace detail

PhysicalLockRows::PhysicalLockRows(
    std::vector<RowLockPlanTarget> targets, bool single_base_table_epq,
    std::vector<std::pair<uint32_t, uint32_t>> epq_base_col_map,
    std::unique_ptr<PhysicalExpr> epq_filter_predicate,
    bool single_row_streaming, std::vector<LogicalType> output_types,
    Transaction* txn, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node, const Catalog* catalog)
    : targets_(std::move(targets)),
      single_base_table_epq_(single_base_table_epq),
      epq_base_col_map_(std::move(epq_base_col_map)),
      epq_filter_predicate_(std::move(epq_filter_predicate)),
      single_row_streaming_(single_row_streaming),
      output_types_(std::move(output_types)),
      txn_(txn),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node),
      catalog_(catalog) {
  if (single_base_table_epq_ && !targets_.empty() &&
      targets_[0].table != nullptr) {
    detail::BuildFullTableSchemaTypes(
        *targets_[0].table, &epq_full_schema_types_, &epq_all_col_indices_);
  }
}

Result<OperatorResult> PhysicalLockRows::Execute(const DataChunk& input,
                                                 DataChunk* output) {
  if (output == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalLockRows::Execute called with null output or txn");
  }

  if (output->column_count() != input.column_count() ||
      output->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalLockRows::Execute: input/output column count mismatch");
  }

  const Catalog* const eff_catalog =
      (catalog_ != nullptr)
          ? catalog_
          : ((exec_ctx_ != nullptr) ? exec_ctx_->services.catalog : nullptr);
  for (const RowLockPlanTarget& target : targets_) {
    if (target.table != nullptr && !target.table->IsPartitionedParent()) {
      if (Status st =
              Catalog::CheckTableSnapshotCompatible(*target.table, *txn_);
          !st.ok()) {
        return st;
      }
      if (eff_catalog != nullptr) {
        if (Status st = eff_catalog->CheckTableWriteCompatible(
                target.table->table_id, *txn_);
            !st.ok()) {
          return st;
        }
      }
    }
  }

  // Per-call cache of validated concrete child partition tables when locking
  // rows through a partitioned parent (`target.table->IsPartitionedParent()`).
  ankerl::unordered_dense::map<uint32_t,
                               std::shared_ptr<const TableCatalogEntry>>
      validated_children;

  output->Reset();

  const size_t input_count = input.size();
  if (input_count == 0) {
    input_cursor_ = 0;
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  const bool record_lock_wait =
      (telemetry_ != nullptr && plan_node_ != nullptr);
  double call_lock_wait_ms = 0.0;
  struct LockWaitFlushGuard {
    detail::PipelineTelemetryTable* telemetry = nullptr;
    const PhysicalPlanNode* plan_node = nullptr;
    double* lock_wait_ms = nullptr;

    ~LockWaitFlushGuard() noexcept {
      if (telemetry != nullptr && plan_node != nullptr &&
          lock_wait_ms != nullptr && *lock_wait_ms > 0.0) {
        telemetry->AddProfileStats(plan_node, /*io_wait_ms=*/0.0, *lock_wait_ms,
                                   0, 0, 0, 0, 0);
      }
    }
  } lock_wait_guard{record_lock_wait ? telemetry_ : nullptr, plan_node_,
                    &call_lock_wait_ms};

  std::vector<Value> pk_vals;
  size_t out_row = 0;

  while (input_cursor_ < input_count) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const size_t r = input_cursor_;

    // Capture a per-row lock undo mark BEFORE locking any target for row `r`.
    // On a self-join (`t a JOIN t b ... FOR UPDATE SKIP LOCKED`), if row 2
    // re-entrantly acquires a lock on `a=k1` already held from row 1 and then
    // `b=k3` returns SKIPPED, unwinding strictly to `row_lock_mark` releases
    // only locks newly acquired/upgraded by row 2 without touching row 1's lock.
    const size_t row_lock_mark = txn_->CaptureLockUndoMark();
    bool row_skipped = false;
    std::optional<std::vector<Value>> refreshed_single_row;

    for (const RowLockPlanTarget& target : targets_) {
      if (target.table == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalLockRows::Execute encountered null target table");
      }

      const TableCatalogEntry* lock_table = target.table.get();
      if (target.table->IsPartitionedParent()) {
        if (target.partition_id_col_slot == UINT32_MAX ||
            target.partition_id_col_slot >= input.column_count()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalLockRows::Execute: missing partition_id_col_slot for "
              "partitioned parent");
        }
        const Value tid_val =
            input.data(target.partition_id_col_slot).GetValue(r);
        if (tid_val.IsNull()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalLockRows::Execute: null partition table_id");
        }
        const uint32_t child_tid = static_cast<uint32_t>(tid_val.GetInt4());
        auto vit = validated_children.find(child_tid);
        if (vit == validated_children.end()) {
          if (eff_catalog == nullptr) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "PhysicalLockRows::Execute: null catalog resolving partition");
          }
          auto c_res = eff_catalog->GetTableById(child_tid);
          if (!c_res.ok() || c_res.value() == nullptr) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "PhysicalLockRows::Execute: unknown child partition table_id");
          }
          const std::shared_ptr<const TableCatalogEntry>& child_tbl =
              c_res.value();
          if (Status st =
                  Catalog::CheckTableSnapshotCompatible(*child_tbl, *txn_);
              !st.ok()) {
            return st;
          }
          if (Status st =
                  eff_catalog->CheckTableWriteCompatible(child_tid, *txn_);
              !st.ok()) {
            return st;
          }
          vit = validated_children.emplace(child_tid, child_tbl).first;
        }
        lock_table = vit->second.get();
      }

      pk_vals.clear();
      pk_vals.reserve(target.pk_col_positions.size());
      for (uint32_t pk_pos : target.pk_col_positions) {
        if (pk_pos >= input.column_count()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalLockRows::Execute: pk_col_position out of range");
        }
        pk_vals.push_back(input.data(pk_pos).GetValue(r));
      }

      const uint32_t sid = lock_table->effective_storage_id();
      txn_->RecordStorageTableMapping(sid, lock_table->table_id);
      const std::string logical_key =
          KeyCodec::EncodeTableLogicalKey(sid, pk_vals);

      const auto lock_t0 = record_lock_wait
                               ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
      auto lock_res =
          txn_->AcquireRowLock(logical_key, lock_table->table_id, target.mode,
                               target.wait_policy, activity, lock_timeout_ms);
      if (record_lock_wait) {
        call_lock_wait_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - lock_t0)
                                 .count();
      }
      if (!lock_res.ok()) {
        return lock_res.status();
      }

      if (lock_res.value() == LockAcquireOutcome::SKIPPED) {
        txn_->RollbackLocksToMark(row_lock_mark);
        row_skipped = true;
        break;
      }

      auto epq_res = detail::CheckPostLockRow(
          *lock_table, epq_full_schema_types_, epq_all_col_indices_,
          logical_key, single_base_table_epq_, epq_filter_predicate_.get(),
          txn_, exec_ctx_);
      if (!epq_res.ok()) {
        return epq_res.status();
      }

      if (epq_res.value().action == detail::PostLockCheckAction::SKIP_ROW) {
        txn_->RollbackLocksToMark(row_lock_mark);
        row_skipped = true;
        break;
      }

      if (epq_res.value().action == detail::PostLockCheckAction::REFRESHED) {
        if (Status st = txn_->RecordReadCommittedConflictTs(
                logical_key, epq_res.value().commit_ts);
            !st.ok()) {
          return st;
        }
        refreshed_single_row = std::move(epq_res.value().fresh_row);
      }
    }

    ++input_cursor_;
    if (row_skipped) {
      continue;
    }

    CopyChunkRowToChunk(input, r, output, out_row, /*dst_col_offset=*/0);
    if (refreshed_single_row.has_value()) {
      for (const auto& [child_pos, table_col_idx] : epq_base_col_map_) {
        if (child_pos >= output->column_count() ||
            table_col_idx >= refreshed_single_row->size()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalLockRows::Execute: EPQ column mapping out of range");
        }
        const Value& fresh_val = (*refreshed_single_row)[table_col_idx];
        if (fresh_val.IsNull()) {
          output->data(child_pos).SetNull(out_row);
        } else {
          output->data(child_pos).SetValue(out_row, fresh_val);
        }
      }
    }
    ++out_row;

    // Critical LIMIT Streaming Invariant:
    // When `LIMIT` or `OFFSET` sits above `PhysicalLockRows`, emit strictly 1
    // locked row per `Execute()` call via `HAVE_MORE_OUTPUT` so downstream
    // `PhysicalLimit` returns `FINISHED` as soon as `LIMIT N` is satisfied,
    // preventing over-locking later rows in the 1024-row input batch.
    if (single_row_streaming_ ||
        (out_row == output->capacity() && input_cursor_ < input_count)) {
      output->SetCardinality(out_row);
      if (input_cursor_ < input_count) {
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      input_cursor_ = 0;
      return OperatorResult::NEED_MORE_INPUT;
    }
  }

  output->SetCardinality(out_row);
  input_cursor_ = 0;
  return OperatorResult::NEED_MORE_INPUT;
}

}  // namespace rocksql
