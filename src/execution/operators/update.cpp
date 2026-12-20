// =============================================================================
// execution/operators/update.cpp — Two-Path MVCC Update Sink
// =============================================================================

#include "execution/operators/dml_operators.hpp"
#include "execution/operators/dml_target_pk_set.hpp"
#include "execution/operators/update_plan_buffer.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "execution/expression_executor.hpp"
#include "execution/fk_enforcer.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/operators/cagg_dirty_hook.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Execution-layer adapter encoding one updated live row directly from columnar
// `DataChunk` + `assigned_vecs` via storage-decoupled `RowCodec::LiveRowBuilder`
// without boxing `total_cols` `Value`s or copying unchanged `TEXT`/`BYTEA`/
// `JSONB` strings. Also validates every `NOT NULL` constraint (`23502`) before
// the caller buffers any writes.
//
// Precondition: `!has_from_clause` so every base-table column `c` resides at
// direct slot `c` inside `chunk`.
Status EncodeLiveRowFromChunk(const TableCatalogEntry& table,
                              const DataChunk& chunk,
                              std::span<const Vector> assigned_vecs,
                              std::span<const int32_t> col_to_assign_idx,
                              std::span<const UnifiedVectorFormat> chunk_fmts,
                              std::span<const UnifiedVectorFormat> assign_fmts,
                              size_t row_idx, std::string* out_encoded) {
  const size_t total_cols = table.columns.size();
  assert(total_cols <= std::numeric_limits<uint16_t>::max());

  RowCodec::LiveRowBuilder builder;
  builder.Begin(table.schema_version, static_cast<uint16_t>(total_cols),
                out_encoded);

  for (size_t c = 0; c < total_cols; ++c) {
    const ColumnDef& col_def = table.columns[c];
    const int32_t a_idx = col_to_assign_idx[c];
    const Vector& src_vec = (a_idx >= 0)
                                ? assigned_vecs[static_cast<size_t>(a_idx)]
                                : chunk.data(c);
    const UnifiedVectorFormat& ufmt =
        (a_idx >= 0) ? assign_fmts[static_cast<size_t>(a_idx)] : chunk_fmts[c];
    const uint32_t phys_idx = ufmt.get_index(row_idx);

    if (!ufmt.IsValid(phys_idx)) {
      if (!col_def.nullable) {
        return Status::Error(SqlState::NOT_NULL_VIOLATION,
                             "null value in column \"" + col_def.name +
                                 "\" of relation \"" + table.table_name +
                                 "\" violates not-null constraint");
      }
      builder.AppendNull();
      continue;
    }

    switch (col_def.type.id) {
      case TypeId::BOOLEAN:
        builder.AppendBool(ufmt.GetData<uint8_t>()[phys_idx] != 0);
        break;
      case TypeId::INT4:
        builder.AppendInt4(ufmt.GetData<int32_t>()[phys_idx]);
        break;
      case TypeId::INT8:
        builder.AppendInt8(ufmt.GetData<int64_t>()[phys_idx]);
        break;
      case TypeId::FLOAT8:
        builder.AppendFloat8(ufmt.GetData<double>()[phys_idx]);
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA:
      case TypeId::JSONB:
      case TypeId::JSONPATH:
      case TypeId::VECTOR:
      case TypeId::GEOMETRY:
        builder.AppendRawBytes(ufmt.GetData<std::string_view>()[phys_idx]);
        break;
      case TypeId::NUMERIC:
        builder.AppendNumeric(ufmt.GetData<Int128>()[phys_idx]);
        break;
      case TypeId::DATE:
        builder.AppendDate(ufmt.GetData<int32_t>()[phys_idx]);
        break;
      case TypeId::TIMESTAMP:
        builder.AppendTimestamp(ufmt.GetData<int64_t>()[phys_idx]);
        break;
      case TypeId::TIMESTAMPTZ:
        builder.AppendTimestampTz(ufmt.GetData<int64_t>()[phys_idx]);
        break;
      case TypeId::INTERVAL:
        builder.AppendInterval(ufmt.GetData<PgInterval>()[phys_idx]);
        break;
      case TypeId::UUID:
        builder.AppendUuid(ufmt.GetData<PgUuid>()[phys_idx]);
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        Value comp = src_vec.GetValue(row_idx);
        builder.AppendCompositeValue(comp);
        break;
      }
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalUpdate: unexpected SQL_NULL/INVALID column type");
    }
  }

  builder.Finish();
  return Status::Ok();
}

// Encodes one secondary index record strictly from the index's key columns and
// `pk_vals` without boxing untouched table columns.
detail::EncodedIndexRecord EncodeIndexRecordFromColumnarRow(
    const TableCatalogEntry& table, const IndexCatalogEntry& idx,
    const DataChunk& chunk, std::span<const Vector> assigned_vecs,
    std::span<const int32_t> col_to_assign_idx, size_t row_idx,
    bool use_assigned, std::span<const Value> pk_vals) {
  std::vector<Value> idx_vals;
  std::vector<bool> is_desc;
  idx_vals.reserve(idx.key_columns.size());
  is_desc.reserve(idx.key_columns.size());

  for (const IndexColumnDef& kc : idx.key_columns) {
    const int32_t a_idx = use_assigned ? col_to_assign_idx[kc.col_idx] : -1;
    Value val =
        (a_idx >= 0)
            ? assigned_vecs[static_cast<size_t>(a_idx)].GetValue(row_idx)
            : chunk.data(kc.col_idx).GetValue(row_idx);
    if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
      val = Value::Null(table.columns[kc.col_idx].type);
    }
    idx_vals.push_back(std::move(val));
    is_desc.push_back(kc.is_desc);
  }

  const uint32_t write_sid = table.effective_storage_id();
  detail::EncodedIndexRecord rec;
  if (idx.is_unique) {
    bool has_null = false;
    rec.key = KeyCodec::EncodeUniqueIndexKey(write_sid, idx.index_id, idx_vals,
                                             is_desc, pk_vals, &has_null);
    rec.is_unique_non_null = !has_null;
    rec.val = KeyCodec::EncodeIndexValue(rec.is_unique_non_null, pk_vals);
  } else {
    rec.key = KeyCodec::EncodeNonUniqueIndexKey(write_sid, idx.index_id,
                                                idx_vals, is_desc, pk_vals);
    rec.is_unique_non_null = false;
    rec.val = KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_vals);
  }
  return rec;
}

// `ToastResolver` supporting `FinalizeSlowPath()` decoding of both newly
// staged statement blobs (`include_statement == true`) and preserved external
// pointers from post-snapshot `READ COMMITTED` EPQ refreshes
// (`epq_commit_ts > txn->read_ts()`).
class EpqAwareTxnToastResolver final : public ToastResolver {
 public:
  EpqAwareTxnToastResolver(const Transaction* txn, bool include_statement,
                           uint64_t epq_commit_ts) noexcept
      : txn_(txn),
        include_statement_(include_statement),
        epq_commit_ts_(epq_commit_ts) {}

  [[nodiscard]] Result<std::optional<std::string>> GetBlob(
      std::string_view blob_key) const override {
    if (txn_ == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "EpqAwareTxnToastResolver: null transaction");
    }
    auto res = txn_->GetBlob(blob_key, include_statement_);
    if (!res.ok() || res.value().has_value()) {
      return res;
    }
    if (epq_commit_ts_ > txn_->read_ts() && txn_->storage_access() != nullptr) {
      return txn_->storage_access()->GetBlobAtTimestamp(blob_key,
                                                        epq_commit_ts_);
    }
    return res;
  }

  [[nodiscard]] Result<std::vector<std::optional<std::string>>> MultiGetBlobs(
      std::span<const std::string_view> blob_keys) const override {
    if (txn_ == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "EpqAwareTxnToastResolver: null transaction");
    }
    auto res = txn_->MultiGetBlobs(blob_keys, include_statement_);
    if (!res.ok() || epq_commit_ts_ <= txn_->read_ts() ||
        txn_->storage_access() == nullptr) {
      return res;
    }
    std::vector<std::optional<std::string>> out = std::move(res).value();
    std::vector<size_t> missing_idx;
    std::vector<std::string_view> missing_keys;
    for (size_t i = 0; i < out.size(); ++i) {
      if (!out[i].has_value()) {
        missing_idx.push_back(i);
        missing_keys.push_back(blob_keys[i]);
      }
    }
    if (!missing_keys.empty()) {
      auto snap_res = txn_->storage_access()->MultiGetBlobsAtTimestamp(
          missing_keys, epq_commit_ts_);
      if (!snap_res.ok()) {
        return snap_res.status();
      }
      for (size_t i = 0; i < missing_idx.size(); ++i) {
        out[missing_idx[i]] = std::move(snap_res.value()[i]);
      }
    }
    return out;
  }

 private:
  const Transaction* txn_ = nullptr;
  bool include_statement_ = false;
  uint64_t epq_commit_ts_ = 0;
};

Status ApplyAssignedValuesAndCheckNotNull(
    const TableCatalogEntry& table,
    std::span<const PhysicalUpdateAssignment> assignments,
    std::span<const Vector> assigned_vecs, size_t vec_row,
    std::span<const Value> old_row,
    std::span<const CompiledGeneratedCol> affected_generated_cols,
    std::span<const LogicalType> user_schema_types,
    const ExecContext* exec_ctx, std::vector<Value>* out_new_row,
    std::span<const uint8_t> skip_detoast_columns = {},
    std::span<const uint8_t> modified_col_mask = {}) {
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

  if (Status gen_st = detail::EvaluateGeneratedColumns(
          table, affected_generated_cols, user_schema_types, out_new_row,
          exec_ctx);
      !gen_st.ok()) {
    return gen_st;
  }

  for (size_t c = 0; c < total_cols; ++c) {
    const ColumnDef& col_def = table.columns[c];
    if (!col_def.nullable && (*out_new_row)[c].IsNull()) {
      // Unmodified skipped TOAST columns hold a placeholder NULL in the scan
      // chunk; their NOT NULL invariant is validated directly against
      // `old_raw_row` inside `AnalyzeOldRowToastCells()`.
      const bool deferred_toast_check =
          c < skip_detoast_columns.size() && skip_detoast_columns[c] != 0u &&
          c < modified_col_mask.size() && modified_col_mask[c] == 0u;
      if (deferred_toast_check) {
        continue;
      }
      return Status::Error(SqlState::NOT_NULL_VIOLATION,
                           "null value in column \"" + col_def.name +
                               "\" of relation \"" + table.table_name +
                               "\" violates not-null constraint");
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
    std::vector<PhysicalUpdateAssignment> assignments, Transaction* txn,
    std::unique_ptr<PhysicalExpr> where_predicate, const ExecContext* exec_ctx,
    std::shared_ptr<DmlReturningState> returning_state, bool has_from_clause,
    std::vector<uint32_t> target_col_slots,
    std::vector<uint32_t> extra_returning_col_slots,
    std::vector<PhysicalCheckConstraint> check_constraints, Catalog* catalog,
    std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs,
    std::vector<CompiledGeneratedCol> generated_cols,
    std::vector<CompiledInlineIndex> inline_indexes,
    std::vector<uint8_t> skip_detoast_columns)
    : table_(std::move(table)),
      assignments_(std::move(assignments)),
      assignment_exec_(exec_ctx),
      skip_detoast_columns_(std::move(skip_detoast_columns)),
      txn_(txn),
      where_predicate_(std::move(where_predicate)),
      exec_ctx_(exec_ctx),
      returning_state_(std::move(returning_state)),
      has_from_clause_(has_from_clause),
      target_col_slots_(std::move(target_col_slots)),
      extra_returning_col_slots_(std::move(extra_returning_col_slots)),
      check_constraints_(std::move(check_constraints)),
      generated_cols_(std::move(generated_cols)),
      inline_indexes_(std::move(inline_indexes)),
      fk_cascade_exprs_(std::move(fk_cascade_exprs)),
      catalog_(
          catalog != nullptr
              ? catalog
              : (exec_ctx != nullptr ? exec_ctx->services.catalog : nullptr)) {
  if (table_ != nullptr) {
    detail::BuildFullTableSchemaTypes(*table_, &full_schema_types_,
                                      &all_col_indices_);

    const size_t total = table_->columns.size();
    user_col_count_ =
        (table_->has_hidden_rowid && total > 0) ? (total - 1) : total;
    user_col_indices_.reserve(user_col_count_);
    const bool need_user_schema_types = !check_constraints_.empty() ||
                                        !generated_cols_.empty() ||
                                        !inline_indexes_.empty();
    if (need_user_schema_types) {
      user_schema_types_.reserve(user_col_count_);
    }
    for (size_t c = 0; c < user_col_count_; ++c) {
      user_col_indices_.push_back(static_cast<uint32_t>(c));
      if (need_user_schema_types) {
        user_schema_types_.push_back(table_->columns[c].type);
      }
    }

    // Plain single-table `UPDATE` receives full table-width chunks in schema
    // order, so defaulting `target_col_slots_` to `[0 .. total-1]` lets every
    // column lookup in `Consume()` use one uniform slot indirection path.
    if (target_col_slots_.empty()) {
      target_col_slots_.reserve(total);
      for (size_t c = 0; c < total; ++c) {
        target_col_slots_.push_back(static_cast<uint32_t>(c));
      }
    }

    // For `UPDATE ... FROM ... RETURNING`, cache the LogicalTypes and 0-based
    // decode indices of the extra joined `FROM` columns appended after target
    // user columns so `FinalizeSlowPath()` can decode `returning_extra_encoded`
    // even after plans spill to disk.
    if (returning_state_ != nullptr && !extra_returning_col_slots_.empty() &&
        returning_state_->output_types.size() ==
            user_col_count_ + extra_returning_col_slots_.size()) {
      extra_returning_types_.assign(
          returning_state_->output_types.begin() +
              static_cast<std::ptrdiff_t>(user_col_count_),
          returning_state_->output_types.end());
      extra_returning_indices_.reserve(extra_returning_types_.size());
      for (size_t i = 0; i < extra_returning_types_.size(); ++i) {
        extra_returning_indices_.push_back(static_cast<uint32_t>(i));
      }
    }

    std::vector<bool> assigned_col_mask(table_->columns.size(), false);
    col_to_assign_idx_.assign(table_->columns.size(), -1);
    bool all_assigns_valid = true;
    for (size_t a = 0; a < assignments_.size(); ++a) {
      const PhysicalUpdateAssignment& assign = assignments_[a];
      if (assign.col_idx < assigned_col_mask.size() &&
          assign.value != nullptr) {
        assigned_col_mask[assign.col_idx] = true;
        col_to_assign_idx_[assign.col_idx] = static_cast<int32_t>(a);
        assignment_exec_.AddExpression(*assign.value);
      } else {
        all_assigns_valid = false;
      }
    }
    assignment_exec_ready_ = all_assigns_valid;

    // Cascade dirty columns from base assignments into dependent
    // `GENERATED ALWAYS AS (...) STORED` columns BEFORE evaluating
    // `modifies_pk_`, `modifies_unique_index_`, `affected_index_indices_`,
    // and FK checks so updating a base column automatically triggers PK,
    // unique-index, and secondary-index maintenance on any dependent generated
    // column (Review Focus #1).
    for (const CompiledGeneratedCol& gc : generated_cols_) {
      bool gc_affected =
          (gc.col_idx < assigned_col_mask.size() && assigned_col_mask[gc.col_idx]);
      if (!gc_affected) {
        for (uint32_t ref_idx : gc.referenced_col_indices) {
          if (ref_idx < assigned_col_mask.size() &&
              assigned_col_mask[ref_idx]) {
            gc_affected = true;
            break;
          }
        }
      }
      if (gc_affected) {
        affected_generated_cols_.push_back(gc.Clone());
        if (gc.col_idx < assigned_col_mask.size()) {
          assigned_col_mask[gc.col_idx] = true;
        }
      }
    }

    modified_col_mask_.assign(table_->columns.size(), 0u);
    for (size_t c = 0; c < assigned_col_mask.size(); ++c) {
      modified_col_mask_[c] = assigned_col_mask[c] ? 1u : 0u;
    }

    for (uint32_t pk_idx : table_->pk_col_indices) {
      if (pk_idx < assigned_col_mask.size() && assigned_col_mask[pk_idx]) {
        modifies_pk_ = true;
        break;
      }
    }

    for (size_t idx_i = 0; idx_i < table_->indexes.size(); ++idx_i) {
      const IndexCatalogEntry& idx = table_->indexes[idx_i];
      if (!idx.IsInlineIndex()) {
        continue;
      }
      bool idx_col_modified = false;
      for (uint32_t ref_cid : idx.AllReferencedColumnIds(*table_)) {
        const auto cidx = table_->FindColumnIndexById(ref_cid);
        if (cidx.has_value() && *cidx < assigned_col_mask.size() &&
            assigned_col_mask[*cidx]) {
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
      // when neither PK nor any column referenced by the index's keys or
      // partial predicate is updated.
      if (modifies_pk_ || idx_col_modified) {
        affected_index_indices_.push_back(idx_i);
        if (!idx.IsPlainBtree()) {
          any_affected_non_plain_index_ = true;
        }
      }
    }

    if (txn_ != nullptr && (modifies_pk_ || modifies_unique_index_)) {
      const SpillCompressionCodec spill_codec =
          (exec_ctx_ != nullptr) ? exec_ctx_->config.spill_compression
                                 : SpillCompressionCodec::LZ4;
      slow_path_buffer_ = std::make_unique<UpdatePlanBuffer>(
          table_.get(), txn_, modifies_pk_, affected_index_indices_,
          spill_codec, exec_ctx_, inline_indexes_, user_schema_types_);
    }

    // Lazily instantiate `FkEnforcer` ONLY when this `UPDATE` assigns at least
    // one outgoing FK column or at least one column referenced by an incoming
    // child FK (zero overhead for non-FK column updates).
    for (const ForeignKeyConstraintDef& fk : table_->foreign_keys) {
      for (uint32_t cid : fk.col_ids) {
        const auto cidx = table_->FindColumnIndexById(cid);
        if (cidx.has_value() && *cidx < assigned_col_mask.size() &&
            assigned_col_mask[*cidx]) {
          modifies_outgoing_fk_ = true;
          break;
        }
      }
      if (modifies_outgoing_fk_) {
        break;
      }
    }

    if (catalog_ != nullptr) {
      for (const auto& [child_tbl, fk] : catalog_->ListReferencingForeignKeys(
               table_->table_id, CatalogReadContext{txn_})) {
        (void)child_tbl;
        for (uint32_t ref_cid : fk.ref_col_ids) {
          const auto pidx = table_->FindColumnIndexById(ref_cid);
          if (pidx.has_value() && *pidx < assigned_col_mask.size() &&
              assigned_col_mask[*pidx]) {
            has_incoming_fks_ = true;
            break;
          }
        }
        if (has_incoming_fks_) {
          break;
        }
      }
    }

    if (txn_ != nullptr && catalog_ != nullptr &&
        (modifies_outgoing_fk_ || has_incoming_fks_)) {
      fk_enforcer_ = std::make_unique<FkEnforcer>(txn_, catalog_, exec_ctx_,
                                                  fk_cascade_exprs_);
    }
  }
}

PhysicalUpdate::~PhysicalUpdate() {
  if (slow_path_buffer_ != nullptr) {
    slow_path_buffer_->Reset();
  }
}

Status PhysicalUpdate::EvaluateAssignments(const DataChunk& chunk,
                                           std::vector<Vector>* out_vecs) {
  if (!assignment_exec_ready_ ||
      assignment_exec_.expression_count() != assignments_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate::Consume: invalid assignment column or expression");
  }

  const size_t row_count = chunk.size();
  out_vecs->clear();
  out_vecs->reserve(assignments_.size());

  for (size_t a = 0; a < assignments_.size(); ++a) {
    const LogicalType target_type =
        table_->columns[assignments_[a].col_idx].type;
    out_vecs->emplace_back(target_type, row_count);
    if (Status st =
            assignment_exec_.EvaluateExpression(a, chunk, &out_vecs->back());
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status PhysicalUpdate::ApplyStreamingUpdateRow(
    std::span<const Value> old_row, std::span<const Value> new_row,
    std::vector<Value>* pk_vals, std::span<const Value> extra_returning_vals,
    std::string_view cached_old_pk_key,
    std::span<const PreservedToastCell> preserved_toast,
    std::span<const std::string> old_blob_keys_to_delete) {
  // Fast-path invariant: `!modifies_pk_ && !modifies_unique_index_`, so
  // `old_pk_key == new_pk_key`, no unique index keys change, and every
  // affected non-unique index key includes immutable `pk_vals`, preventing
  // intra-statement collisions. `TxnIterator` reads only `(RocksDB @ read_ts_)
  // MERGE committed_` and never observes `stmt_write_set_`, so streaming
  // directly into `txn_` preserves Halloween immunity with O(1) memory.
  std::string encoded_pk_fallback;
  std::string_view old_pk_key = cached_old_pk_key;
  if (old_pk_key.empty() || !affected_index_indices_.empty()) {
    // Populate `pk_vals` when needed by affected indexes (or when caller did
    // not supply a cached key).
    if (old_pk_key.empty()) {
      encoded_pk_fallback =
          detail::EncodePkFromRowValues(*table_, old_row, pk_vals);
      old_pk_key = encoded_pk_fallback;
    } else {
      pk_vals->clear();
      for (uint32_t pk_idx : table_->pk_col_indices) {
        pk_vals->push_back(old_row[pk_idx]);
      }
    }
  }

  auto enc_res = detail::EncodeTableRowWithToastAndStageBlobs(
      *table_, new_row, txn_, preserved_toast);
  if (!enc_res.ok()) {
    return enc_res.status();
  }
  std::string new_encoded_row = std::move(enc_res).value();

  if (Status st =
          txn_->BufferPut(std::string(old_pk_key), std::move(new_encoded_row),
                          WriteIntent::UPDATE_OR_DELETE);
      !st.ok()) {
    return st;
  }
  detail::RecordCaggDirtyTableRowPair(txn_, catalog_, *table_, old_row,
                                      new_row);

  for (const std::string& old_blob_key : old_blob_keys_to_delete) {
    if (Status st = txn_->BufferDelete(old_blob_key); !st.ok()) {
      return st;
    }
  }

  const uint32_t write_sid = table_->effective_storage_id();
  txn_->RecordStorageTableMapping(write_sid, table_->table_id);

  DataChunk reusable_idx_chunk;
  for (size_t idx_i : affected_index_indices_) {
    const IndexCatalogEntry& idx = table_->indexes[idx_i];
    if (idx.IsGin()) {
      const CompiledInlineIndex* compiled =
          FindCompiledInlineIndex(inline_indexes_, idx.index_id);
      if (compiled == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalUpdate: missing CompiledInlineIndex for GIN index");
      }
      auto old_keys_res =
          EvalGinIndexKeys(*compiled, user_schema_types_, old_row, exec_ctx_,
                           &reusable_idx_chunk);
      if (!old_keys_res.ok()) {
        return old_keys_res.status();
      }
      auto new_keys_res =
          EvalGinIndexKeys(*compiled, user_schema_types_, new_row, exec_ctx_,
                           &reusable_idx_chunk);
      if (!new_keys_res.ok()) {
        return new_keys_res.status();
      }
      if (Status st = EmitGinIndexDiff(*compiled, write_sid, *pk_vals, *pk_vals,
                                       old_keys_res.value(),
                                       new_keys_res.value(), txn_);
          !st.ok()) {
        return st;
      }
      continue;
    }

    std::optional<detail::EncodedIndexRecord> old_opt;
    std::optional<detail::EncodedIndexRecord> new_opt;

    if (const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(inline_indexes_, idx.index_id);
        compiled != nullptr && !compiled->IsPlainBtree()) {
      auto old_res = EvalBtreeIndexRecord(*compiled, write_sid,
                                          user_schema_types_, old_row, *pk_vals,
                                          exec_ctx_, &reusable_idx_chunk);
      if (!old_res.ok()) {
        return old_res.status();
      }
      auto new_res = EvalBtreeIndexRecord(*compiled, write_sid,
                                          user_schema_types_, new_row, *pk_vals,
                                          exec_ctx_, &reusable_idx_chunk);
      if (!new_res.ok()) {
        return new_res.status();
      }
      old_opt = std::move(old_res).value();
      new_opt = std::move(new_res).value();
    } else {
      old_opt =
          detail::EncodeIndexRecordFromRow(write_sid, idx, old_row, *pk_vals);
      new_opt =
          detail::EncodeIndexRecordFromRow(write_sid, idx, new_row, *pk_vals);
    }

    if (!old_opt.has_value() && !new_opt.has_value()) {
      continue;
    }
    if (old_opt.has_value() && !new_opt.has_value()) {
      if (Status st = txn_->BufferDelete(std::move(old_opt->key)); !st.ok()) {
        return st;
      }
      continue;
    }
    if (!old_opt.has_value() && new_opt.has_value()) {
      if (Status st = txn_->BufferPut(std::move(new_opt->key),
                                      std::move(new_opt->val),
                                      WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
      continue;
    }

    if (old_opt->key != new_opt->key) {
      if (Status st = txn_->BufferDelete(std::move(old_opt->key)); !st.ok()) {
        return st;
      }
      if (Status st = txn_->BufferPut(std::move(new_opt->key),
                                      std::move(new_opt->val),
                                      WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
    } else if (old_opt->val != new_opt->val) {
      if (Status st = txn_->BufferPut(std::move(new_opt->key),
                                      std::move(new_opt->val),
                                      WriteIntent::UPDATE_OR_DELETE);
          !st.ok()) {
        return st;
      }
    }
  }

  if (returning_state_ != nullptr) {
    if (extra_returning_vals.empty()) {
      if (Status st =
              returning_state_->AppendRow(new_row.subspan(0, user_col_count_));
          !st.ok()) {
        return st;
      }
    } else {
      std::vector<Value> ret_row;
      ret_row.reserve(user_col_count_ + extra_returning_vals.size());
      ret_row.insert(
          ret_row.end(), new_row.begin(),
          new_row.begin() + static_cast<std::ptrdiff_t>(user_col_count_));
      ret_row.insert(ret_row.end(), extra_returning_vals.begin(),
                     extra_returning_vals.end());
      if (Status st = returning_state_->AppendRow(ret_row); !st.ok()) {
        return st;
      }
    }
  }

  ++rows_updated_;
  return Status::Ok();
}

Status PhysicalUpdate::EmitOrBufferRow(
    std::span<const Value> old_row, std::span<const Value> new_row,
    std::vector<Value>* old_pk_vals, std::vector<Value>* new_pk_vals,
    std::span<const Value> extra_returning_vals,
    std::string_view cached_old_pk_key, std::string_view old_raw_row,
    std::span<const PreservedToastCell> preserved_toast,
    std::span<const std::string> old_blob_keys_to_delete,
    uint64_t epq_commit_ts) {
  Status st = Status::Ok();
  if (!modifies_pk_ && !modifies_unique_index_) {
    st = ApplyStreamingUpdateRow(old_row, new_row, old_pk_vals,
                                 extra_returning_vals, cached_old_pk_key,
                                 preserved_toast, old_blob_keys_to_delete);
  } else {
    assert(slow_path_buffer_ != nullptr);
    st = slow_path_buffer_->Append(old_row, new_row, old_pk_vals, new_pk_vals,
                                   extra_returning_vals, old_raw_row,
                                   preserved_toast, old_blob_keys_to_delete,
                                   epq_commit_ts);
  }
  if (!st.ok()) {
    return st;
  }

  if (fk_enforcer_ != nullptr) {
    if (modifies_outgoing_fk_) {
      if (Status st = fk_enforcer_->RecordChildRow(
              table_, std::vector<Value>(new_row.begin(), new_row.end()));
          !st.ok()) {
        return st;
      }
    }
    if (has_incoming_fks_) {
      if (Status st = fk_enforcer_->RecordParentUpdate(
              table_, std::vector<Value>(old_row.begin(), old_row.end()),
              std::vector<Value>(new_row.begin(), new_row.end()));
          !st.ok()) {
        return st;
      }
    }
  }
  return Status::Ok();
}

Result<SinkResult> PhysicalUpdate::Consume(const DataChunk& chunk) {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate::Consume called with null table or txn");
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

  const size_t total_cols = table_->columns.size();
  if (!has_from_clause_) {
    if (chunk.column_count() != total_cols) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalUpdate::Consume: expected full table width chunk");
    }
  } else {
    if (target_col_slots_.size() != total_cols) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalUpdate::Consume: target_col_slots size mismatch");
    }
    for (uint32_t slot : target_col_slots_) {
      if (slot >= chunk.column_count()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalUpdate::Consume: target_col_slot out of range");
      }
    }
    for (uint32_t slot : extra_returning_col_slots_) {
      if (slot >= chunk.column_count()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalUpdate::Consume: extra_returning_col_slot out of range");
      }
    }
    if (returning_state_ != nullptr && !extra_returning_col_slots_.empty() &&
        extra_returning_types_.size() != extra_returning_col_slots_.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalUpdate::Consume: RETURNING extra output type count "
          "mismatch");
    }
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
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  // Phase 1: Acquire an EXCLUSIVE row lock on every candidate `old_pk_key`
  // BEFORE evaluating `SET` assignments so:
  //   - Duplicate target PK matches from `UPDATE ... FROM` are deduplicated
  //     immediately without re-locking or re-running EPQ.
  //   - `REPEATABLE READ` (and multi-table `UPDATE ... FROM` under RC)
  //     immediately detects concurrent updates (`40001`).
  //   - Single-table `READ COMMITTED` skips rows concurrently deleted or moved
  //     out of `WHERE` (avoiding spurious `SET` faults such as `/ 0` on
  //     skipped rows) and re-evaluates `SET` against the fresh committed row.
  struct RowEvalPrep {
    bool skipped = false;
    bool epq_refreshed = false;
    uint64_t epq_commit_ts = 0;
    std::string old_pk_key;
    std::vector<Value> fresh_row;
    std::string fresh_raw_row;
  };
  std::vector<RowEvalPrep> prep(row_count);
  std::vector<uint32_t> unrefreshed_rows;
  unrefreshed_rows.reserve(row_count);
  bool any_skipped = false;
  bool any_epq_refreshed = false;

  const uint32_t write_sid = table_->effective_storage_id();
  txn_->RecordStorageTableMapping(write_sid, table_->table_id);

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
      pk_vals.push_back(chunk.data(target_col_slots_[pk_idx]).GetValue(r));
    }
    const std::string old_pk_key =
        KeyCodec::EncodeTableLogicalKey(write_sid, pk_vals);

    // PostgreSQL `UPDATE ... FROM` semantics: when multiple joined `FROM` rows
    // match the same target row, only the first matched row updates the target;
    // subsequent matches are silently skipped. Backed by spillable
    // `DmlTargetPkSet` so huge multi-table updates stay bounded in RAM.
    if (has_from_clause_) {
      if (seen_target_pks_ == nullptr) {
        seen_target_pks_ = std::make_unique<DmlTargetPkSet>(exec_ctx_, txn_);
      }
      auto first_res = seen_target_pks_->MarkAndCheckFirstSeen(old_pk_key);
      if (!first_res.ok()) {
        return first_res.status();
      }
      if (!first_res.value()) {
        prep[r].skipped = true;
        any_skipped = true;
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

    // Multi-table `UPDATE ... FROM` disables single-table EPQ refresh because
    // re-evaluating the joined `FROM` predicate and `SET` expressions against
    // a newly updated target row requires re-joining; concurrent updates fail
    // cleanly with `40001` while concurrent deletes resolve as `SKIP_ROW`.
    auto epq_res = detail::CheckPostLockRow(
        *table_, full_schema_types_, all_col_indices_, old_pk_key,
        /*allow_single_table_epq=*/!has_from_clause_, where_predicate_.get(),
        txn_, exec_ctx_);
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
                epq_res.value().commit_ts, txn_, inline_indexes_,
                user_schema_types_, exec_ctx_);
            !st.ok()) {
          return st;
        }
        prep[r].epq_refreshed = true;
        prep[r].epq_commit_ts = epq_res.value().commit_ts;
        prep[r].old_pk_key = old_pk_key;
        prep[r].fresh_row = std::move(epq_res.value().fresh_row);
        prep[r].fresh_raw_row = std::move(epq_res.value().fresh_raw_row);
        any_epq_refreshed = true;
        break;

      case detail::PostLockCheckAction::KEEP_ORIGINAL:
        prep[r].old_pk_key = old_pk_key;
        unrefreshed_rows.push_back(static_cast<uint32_t>(r));
        break;
    }
  }

  // Phase 2: Evaluate `SET` assignments and enforce `NOT NULL` (`23502`), then
  // immediately stream (fast path) or compactly stage/spill (slow path).
  std::vector<Value> old_row_buf;
  std::vector<Value> new_row_buf;
  std::vector<Value> new_pk_vals;
  std::vector<Value> extra_ret_buf;
  old_row_buf.reserve(total_cols);
  new_row_buf.reserve(total_cols);
  new_pk_vals.reserve(table_->pk_col_indices.size());
  extra_ret_buf.reserve(extra_returning_col_slots_.size());

  auto extract_extra_returning = [&](size_t r) {
    extra_ret_buf.clear();
    if (returning_state_ != nullptr && !extra_returning_col_slots_.empty()) {
      for (uint32_t slot : extra_returning_col_slots_) {
        extra_ret_buf.push_back(chunk.data(slot).GetValue(r));
      }
    }
  };

  if (!any_skipped && !any_epq_refreshed) {
    // Uncontended vectorized fast path over the full incoming chunk.
    std::vector<Vector> assigned_vecs;
    if (Status st = EvaluateAssignments(chunk, &assigned_vecs); !st.ok()) {
      return st;
    }

    // Zero-full-row-boxing streaming fast path strictly
    // guarded on single-table non-PK, non-UNIQUE-index updates without CHECK
    // constraints, FK checks, or `RETURNING`. Encodes directly from columnar
    // `DataChunk` + `assigned_vecs` via `RowCodec::LiveRowBuilder` and reuses
    // Phase 1's cached `old_pk_key`.
    const bool can_use_unboxed_fast_path =
        !has_from_clause_ && !modifies_pk_ && !modifies_unique_index_ &&
        !table_->HasToastEligibleColumn() && check_constraints_.empty() &&
        !table_->IsPartitionChild() && affected_generated_cols_.empty() &&
        !any_affected_non_plain_index_ && !modifies_outgoing_fk_ &&
        !has_incoming_fks_ && returning_state_ == nullptr;

    if (can_use_unboxed_fast_path) {
      std::vector<UnifiedVectorFormat> chunk_fmts(total_cols);
      for (size_t c = 0; c < total_cols; ++c) {
        if (col_to_assign_idx_[c] < 0) {
          chunk.data(c).ToUnifiedFormat(row_count, &chunk_fmts[c]);
        }
      }
      std::vector<UnifiedVectorFormat> assign_fmts(assigned_vecs.size());
      for (size_t a = 0; a < assigned_vecs.size(); ++a) {
        assigned_vecs[a].ToUnifiedFormat(row_count, &assign_fmts[a]);
      }

      const auto cagg_bindings =
          detail::ResolveCaggDirtyBindings(catalog_, txn_, *table_);

      for (size_t r = 0; r < row_count; ++r) {
        std::string new_encoded_row;
        if (Status st = EncodeLiveRowFromChunk(
                *table_, chunk, assigned_vecs, col_to_assign_idx_, chunk_fmts,
                assign_fmts, r, &new_encoded_row);
            !st.ok()) {
          return st;
        }

        if (Status st = txn_->BufferPut(std::move(prep[r].old_pk_key),
                                        std::move(new_encoded_row),
                                        WriteIntent::UPDATE_OR_DELETE);
            !st.ok()) {
          return st;
        }

        if (!cagg_bindings.empty()) {
          TxnCaggDirtyTracker& tracker = txn_->cagg_dirty_tracker();
          for (const detail::CaggDirtyBinding& b : cagg_bindings) {
            if (b.ts_col_idx < chunk.column_count()) {
              const Value old_v = chunk.data(b.ts_col_idx).GetValue(r);
              if (const auto ts =
                      detail::ExtractCaggTimestampValue(old_v, b.ts_type_id);
                  ts.has_value()) {
                tracker.RecordTimestamp(b.cagg_id, *ts);
              }
              const int32_t aidx = (b.ts_col_idx < col_to_assign_idx_.size())
                                       ? col_to_assign_idx_[b.ts_col_idx]
                                       : -1;
              if (aidx >= 0) {
                const Value new_v = assigned_vecs[aidx].GetValue(r);
                if (const auto ts =
                        detail::ExtractCaggTimestampValue(new_v, b.ts_type_id);
                    ts.has_value()) {
                  tracker.RecordTimestamp(b.cagg_id, *ts);
                }
              }
            }
          }
        }

        if (!affected_index_indices_.empty()) {
          pk_vals.clear();
          for (uint32_t pk_idx : table_->pk_col_indices) {
            pk_vals.push_back(chunk.data(pk_idx).GetValue(r));
          }
          for (size_t idx_i : affected_index_indices_) {
            const IndexCatalogEntry& idx = table_->indexes[idx_i];
            detail::EncodedIndexRecord old_rec =
                EncodeIndexRecordFromColumnarRow(
                    *table_, idx, chunk, assigned_vecs, col_to_assign_idx_, r,
                    /*use_assigned=*/false, pk_vals);
            detail::EncodedIndexRecord new_rec =
                EncodeIndexRecordFromColumnarRow(
                    *table_, idx, chunk, assigned_vecs, col_to_assign_idx_, r,
                    /*use_assigned=*/true, pk_vals);

            if (old_rec.key != new_rec.key) {
              if (Status st = txn_->BufferDelete(std::move(old_rec.key));
                  !st.ok()) {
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
        }

        ++rows_updated_;
      }

      err_guard.succeeded = true;
      return SinkResult::NEED_MORE_INPUT;
    }

    std::string old_raw_row_buf;
    std::vector<PreservedToastCell> preserved_toast;
    std::vector<std::string> old_blobs_to_delete;
    for (size_t r = 0; r < row_count; ++r) {
      old_row_buf.clear();
      for (size_t c = 0; c < total_cols; ++c) {
        old_row_buf.push_back(chunk.data(target_col_slots_[c]).GetValue(r));
      }

      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, assigned_vecs, r, old_row_buf,
              affected_generated_cols_, user_schema_types_, exec_ctx_,
              &new_row_buf, skip_detoast_columns_, modified_col_mask_);
          !st.ok()) {
        return st;
      }

      old_raw_row_buf.clear();
      preserved_toast.clear();
      old_blobs_to_delete.clear();
      if (table_->HasToastEligibleColumn()) {
        auto raw_res = txn_->Get(prep[r].old_pk_key);
        if (!raw_res.ok()) {
          return raw_res.status();
        }
        if (raw_res.value().has_value()) {
          old_raw_row_buf = std::move(*raw_res.value());
        }
        if (Status st = detail::AnalyzeOldRowToastCells(
                *table_, full_schema_types_, old_raw_row_buf,
                modified_col_mask_, &preserved_toast, &old_blobs_to_delete,
                &new_row_buf);
            !st.ok()) {
          return st;
        }
      }

      if (Status chk_st = detail::EvaluateCheckConstraints(
              *table_, check_constraints_, user_schema_types_, new_row_buf,
              exec_ctx_);
          !chk_st.ok()) {
        return chk_st;
      }
      if (Status part_st = detail::EvaluatePartitionBoundConstraint(
              *table_, new_row_buf, catalog_, txn_);
          !part_st.ok()) {
        return part_st;
      }

      extract_extra_returning(r);
      if (Status st = EmitOrBufferRow(
              old_row_buf, new_row_buf, &pk_vals, &new_pk_vals, extra_ret_buf,
              prep[r].old_pk_key, old_raw_row_buf, preserved_toast,
              old_blobs_to_delete, /*epq_commit_ts=*/0);
          !st.ok()) {
        return st;
      }
    }

    err_guard.succeeded = true;
    return SinkResult::NEED_MORE_INPUT;
  }

  // Contended EPQ or `UPDATE ... FROM` deduplicated path: slice surviving
  // non-refreshed rows into one vectorized batch preserving the full incoming
  // chunk width (`chunk.types()`) so joined `FROM` columns stay at their
  // lowered physical slots for `EvaluateAssignments`, and evaluate
  // `SET` per row on a 1-row `DataChunk` for single-table EPQ refreshed rows.
  std::vector<Vector> fast_assigned_vecs;
  if (!unrefreshed_rows.empty()) {
    DataChunk fast_chunk;
    fast_chunk.Initialize(chunk.types(), unrefreshed_rows.size());
    SelectionVector fast_sel{unrefreshed_rows};
    for (size_t c = 0; c < chunk.column_count(); ++c) {
      fast_chunk.data(c).ReferenceAndSlice(chunk.data(c), fast_sel,
                                           unrefreshed_rows.size());
    }
    fast_chunk.SetCardinality(unrefreshed_rows.size());
    if (Status st = EvaluateAssignments(fast_chunk, &fast_assigned_vecs);
        !st.ok()) {
      return st;
    }
  }

  DataChunk epq_chunk;
  std::vector<Vector> epq_assigned_vecs;
  std::string old_raw_row_buf;
  std::vector<PreservedToastCell> preserved_toast;
  std::vector<std::string> old_blobs_to_delete;

  for (size_t r = 0, fast_idx = 0; r < row_count; ++r) {
    if (prep[r].skipped) {
      continue;
    }

    old_raw_row_buf.clear();
    preserved_toast.clear();
    old_blobs_to_delete.clear();

    if (!prep[r].epq_refreshed) {
      old_row_buf.clear();
      for (size_t c = 0; c < total_cols; ++c) {
        old_row_buf.push_back(chunk.data(target_col_slots_[c]).GetValue(r));
      }
      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, fast_assigned_vecs, fast_idx++,
              old_row_buf, affected_generated_cols_, user_schema_types_,
              exec_ctx_, &new_row_buf, skip_detoast_columns_,
              modified_col_mask_);
          !st.ok()) {
        return st;
      }
      if (table_->HasToastEligibleColumn()) {
        auto raw_res = txn_->Get(prep[r].old_pk_key);
        if (!raw_res.ok()) {
          return raw_res.status();
        }
        if (raw_res.value().has_value()) {
          old_raw_row_buf = std::move(*raw_res.value());
        }
      }
    } else {
      old_row_buf = std::move(prep[r].fresh_row);
      old_raw_row_buf = std::move(prep[r].fresh_raw_row);
      detail::PopulateOneRowChunk(full_schema_types_, old_row_buf, &epq_chunk);
      if (Status st = EvaluateAssignments(epq_chunk, &epq_assigned_vecs);
          !st.ok()) {
        return st;
      }
      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, epq_assigned_vecs, /*vec_row=*/0,
              old_row_buf, affected_generated_cols_, user_schema_types_,
              exec_ctx_, &new_row_buf);
          !st.ok()) {
        return st;
      }
    }

    if (table_->HasToastEligibleColumn()) {
      if (Status st = detail::AnalyzeOldRowToastCells(
              *table_, full_schema_types_, old_raw_row_buf, modified_col_mask_,
              &preserved_toast, &old_blobs_to_delete, &new_row_buf);
          !st.ok()) {
        return st;
      }
    }

    if (Status chk_st = detail::EvaluateCheckConstraints(
            *table_, check_constraints_, user_schema_types_, new_row_buf,
            exec_ctx_);
        !chk_st.ok()) {
      return chk_st;
    }
    if (Status part_st = detail::EvaluatePartitionBoundConstraint(
            *table_, new_row_buf, catalog_, txn_);
        !part_st.ok()) {
      return part_st;
    }

    extract_extra_returning(r);
    if (Status st = EmitOrBufferRow(
            old_row_buf, new_row_buf, &pk_vals, &new_pk_vals, extra_ret_buf,
            prep[r].old_pk_key, old_raw_row_buf, preserved_toast,
            old_blobs_to_delete, prep[r].epq_commit_ts);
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

  if (!modifies_pk_ && !modifies_unique_index_) {
    if (fk_enforcer_ != nullptr) {
      if (Status st = fk_enforcer_->FinalizeAndVerify(); !st.ok()) {
        return st;
      }
    }
    if (returning_state_ != nullptr && !defer_returning_finalize_) {
      if (Status st = returning_state_->MarkFinalized(rows_updated_);
          !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  if (Status st = FinalizeSlowPath(); !st.ok()) {
    return st;
  }

  if (fk_enforcer_ != nullptr) {
    if (Status st = fk_enforcer_->FinalizeAndVerify(); !st.ok()) {
      return st;
    }
  }

  if (returning_state_ != nullptr && !defer_returning_finalize_) {
    if (Status st = returning_state_->MarkFinalized(rows_updated_); !st.ok()) {
      return st;
    }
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
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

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
    // Check current-statement pending writes FIRST so cross-partition
    // `UPDATE` Phase-1 deletes (`PendingWriteKind::DELETE`) vacate keys in the
    // destination partition cleanly, while earlier Phase-1 puts
    // (`PendingWriteKind::PUT`) are caught immediately as `23505`.
    auto pending = txn_->GetPendingStatementWriteState(key);
    if (!pending.ok()) {
      return pending.status();
    }
    if (pending.value() == PendingWriteKind::DELETE) {
      return false;
    }
    if (pending.value() == PendingWriteKind::PUT) {
      return true;
    }

    auto has_local = txn_->HasLocalWrite(key);
    if (!has_local.ok()) {
      return has_local.status();
    }
    if (has_local.value() ||
        txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
      if (table_->IsTieredCold() && key.size() >= 6 &&
          static_cast<uint8_t>(key[0]) == KeyCodec::kTablePrefix) {
        return detail::ColdPkExistsAtSnapshot(*table_, txn_, exec_ctx_, key);
      }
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
    if (table_->IsTieredCold() && key.size() >= 6 &&
        static_cast<uint8_t>(key[0]) == KeyCodec::kTablePrefix) {
      if (latest.value().exists && latest.value().commit_ts > txn_->read_ts()) {
        return !latest.value().is_tombstone &&
               !RowCodec::IsColdPatchTombstone(latest.value().value);
      }
      return detail::ColdPkExistsAtSnapshot(*table_, txn_, exec_ctx_, key);
    }
    return latest.value().exists && !latest.value().is_tombstone;
  };

  // Step B1: Stream plans to lock and verify external uniqueness for all
  // non-vacated destination UNIQUE secondary index keys FIRST (in ascending
  // `index_id` order), then lock and verify changed destination PKs SECOND,
  // preserving canonical `unique idx -> pk` lock ordering with concurrent
  // `INSERT ... ON CONFLICT` sessions before buffering any writes into `txn_`.
  const auto& affected_idx = slow_path_buffer_->affected_index_indices();
  const auto& unique_pos = slow_path_buffer_->unique_affected_positions();
  if (!unique_pos.empty()) {
    std::vector<size_t> sorted_unique_pos(unique_pos.begin(), unique_pos.end());
    std::sort(sorted_unique_pos.begin(), sorted_unique_pos.end(),
              [&](size_t a, size_t b) {
                return table_->indexes[affected_idx[a]].index_id <
                       table_->indexes[affected_idx[b]].index_id;
              });

    const Status uq_st = slow_path_buffer_->ForEachPlan(
        [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
          if (exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          for (size_t j : sorted_unique_pos) {
            const std::optional<detail::EncodedIndexRecord>& old_opt =
                plan.old_idx[j];
            const std::optional<detail::EncodedIndexRecord>& new_opt =
                plan.new_idx[j];
            if (!new_opt.has_value() || !new_opt->is_unique_non_null) {
              continue;
            }
            if (old_opt.has_value() && old_opt->key == new_opt->key) {
              continue;
            }

            auto dst_idx_lock = txn_->AcquireRowLock(
                new_opt->key, table_->table_id, RowLockMode::EXCLUSIVE,
                LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
            if (!dst_idx_lock.ok()) {
              return dst_idx_lock.status();
            }

            auto vac_res = slow_path_buffer_->VacatedContains(new_opt->key);
            if (!vac_res.ok()) {
              return vac_res.status();
            }
            if (!vac_res.value()) {
              auto exists = key_exists_for_unique_check(new_opt->key);
              if (!exists.ok()) {
                return exists.status();
              }
              if (exists.value()) {
                const IndexCatalogEntry& idx = table_->indexes[affected_idx[j]];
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

  // Step C1: Buffer tombstones for all vacated old PK and affected index keys
  // FIRST so any subsequent `BufferPut` overwriting a vacated key in Step C2
  // cleanly transitions to `WriteIntent::UPDATE_OR_DELETE`.
  // Note: copy keys instead of moving out of `plan` so in-memory `plans_mem_`
  // retains intact `old_pk_key` / `old_idx` comparisons during Step C2.
  const bool has_affected_gin = slow_path_buffer_->has_affected_gin_indexes();
  const bool modifies_pk = slow_path_buffer_->modifies_pk();
  const uint32_t write_sid = table_->effective_storage_id();
  if (has_affected_gin) {
    txn_->RecordStorageTableMapping(write_sid, table_->table_id);
  }
  DataChunk reusable_gin_chunk;
  std::vector<Value> gin_old_pk_vals;
  std::vector<Value> gin_new_pk_vals;

  Status c1_st = slow_path_buffer_->ForEachPlan(
      [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
        if (plan.old_pk_key != plan.new_pk_key) {
          if (Status st =
                  detail::BufferTableRowDelete(*table_, plan.old_pk_key, txn_);
              !st.ok()) {
            return st;
          }
        }
        for (size_t j = 0; j < plan.old_idx.size(); ++j) {
          const std::optional<detail::EncodedIndexRecord>& old_opt =
              plan.old_idx[j];
          const std::optional<detail::EncodedIndexRecord>& new_opt =
              plan.new_idx[j];
          if (old_opt.has_value() &&
              (!new_opt.has_value() || old_opt->key != new_opt->key)) {
            if (Status st = txn_->BufferDelete(old_opt->key); !st.ok()) {
              return st;
            }
          }
        }

        for (const std::string& old_blob_key : plan.old_blob_keys_to_delete) {
          if (Status st = txn_->BufferDelete(old_blob_key); !st.ok()) {
            return st;
          }
        }

        // Two-phase PK-swap safety: when PKs shift across rows (e.g.
        // `UPDATE t SET id = 3 - id`), delete ALL vacated GIN keys in Step C1
        // before Step C2 puts ANY new GIN keys so row 2's delete can never
        // clobber row 1's newly inserted `(term, pk=2)` entry!
        if (has_affected_gin && modifies_pk) {
          EpqAwareTxnToastResolver old_toast_resolver(
              txn_, /*include_statement=*/false, plan.epq_commit_ts);
          auto old_row_res = DecodeTableRow(
              *table_, plan.old_encoded_row, full_schema_types_,
              all_col_indices_, &old_toast_resolver);
          if (!old_row_res.ok()) {
            return old_row_res.status();
          }
          const std::vector<Value>& old_row = old_row_res.value();
          (void)detail::EncodePkFromRowValues(*table_, old_row,
                                              &gin_old_pk_vals);
          for (size_t idx_i : affected_index_indices_) {
            const IndexCatalogEntry& idx = table_->indexes[idx_i];
            if (!idx.IsGin()) {
              continue;
            }
            const CompiledInlineIndex* compiled =
                FindCompiledInlineIndex(inline_indexes_, idx.index_id);
            if (compiled == nullptr) {
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "PhysicalUpdate Step C1: missing "
                                   "CompiledInlineIndex for GIN index");
            }
            auto old_keys_res =
                EvalGinIndexKeys(*compiled, user_schema_types_, old_row,
                                 exec_ctx_, &reusable_gin_chunk);
            if (!old_keys_res.ok()) {
              return old_keys_res.status();
            }
            for (const std::string& gk : old_keys_res.value()) {
              if (Status st = txn_->BufferDelete(KeyCodec::EncodeGinIndexKey(
                      write_sid, idx.index_id, gk, gin_old_pk_vals));
                  !st.ok()) {
                return st;
              }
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
  // the user-visible columns from `plan.new_encoded_row` (plus any staged
  // extra `FROM` columns in `plan.returning_extra_encoded`) BEFORE moving it
  // into `txn_->BufferPut` and append them only after all puts for this row
  // succeed. Because Step C2 runs strictly after all intra-statement and
  // external uniqueness checks (Steps B0–B2) pass, a `23505` abort never leaks
  // rows.
  Status c2_st = slow_path_buffer_->ForEachPlan(
      [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
        std::vector<Value> decoded_user_row;
        EpqAwareTxnToastResolver new_toast_resolver(
            txn_, /*include_statement=*/true, plan.epq_commit_ts);
        if (returning_state_ != nullptr) {
          auto dec_res = DecodeTableRow(*table_, plan.new_encoded_row,
                                        full_schema_types_, user_col_indices_,
                                        &new_toast_resolver);
          if (!dec_res.ok()) {
            return dec_res.status();
          }
          decoded_user_row = std::move(dec_res.value());

          if (!extra_returning_types_.empty()) {
            auto extra_res = RowCodec::DecodeRow(plan.returning_extra_encoded,
                                                 extra_returning_types_,
                                                 extra_returning_indices_);
            if (!extra_res.ok()) {
              return extra_res.status();
            }
            decoded_user_row.reserve(decoded_user_row.size() +
                                     extra_res.value().size());
            for (Value& v : extra_res.value()) {
              decoded_user_row.push_back(std::move(v));
            }
          }
        }

        // Decode GIN rows BEFORE `std::move(plan.new_encoded_row)` below!
        if (has_affected_gin) {
          auto new_row_res = DecodeTableRow(*table_, plan.new_encoded_row,
                                            full_schema_types_,
                                            all_col_indices_,
                                            &new_toast_resolver);
          if (!new_row_res.ok()) {
            return new_row_res.status();
          }
          const std::vector<Value>& new_row = new_row_res.value();
          (void)detail::EncodePkFromRowValues(*table_, new_row,
                                              &gin_new_pk_vals);

          if (modifies_pk) {
            // Step C1 already deleted all vacated GIN keys across every plan.
            for (size_t idx_i : affected_index_indices_) {
              const IndexCatalogEntry& idx = table_->indexes[idx_i];
              if (!idx.IsGin()) {
                continue;
              }
              const CompiledInlineIndex* compiled =
                  FindCompiledInlineIndex(inline_indexes_, idx.index_id);
              if (compiled == nullptr) {
                return Status::Error(SqlState::INTERNAL_ERROR,
                                     "PhysicalUpdate Step C2: missing "
                                     "CompiledInlineIndex for GIN index");
              }
              auto new_keys_res =
                  EvalGinIndexKeys(*compiled, user_schema_types_, new_row,
                                   exec_ctx_, &reusable_gin_chunk);
              if (!new_keys_res.ok()) {
                return new_keys_res.status();
              }
              for (const std::string& gk : new_keys_res.value()) {
                if (Status st = txn_->BufferPut(
                        KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk,
                                                    gin_new_pk_vals),
                        std::string{}, WriteIntent::INSERT);
                    !st.ok()) {
                  return st;
                }
              }
            }
          } else {
            // PK unchanged (slow path triggered by UNIQUE B-Tree column):
            // emit strictly the minimal symmetric diff per affected GIN index.
            EpqAwareTxnToastResolver old_toast_resolver(
                txn_, /*include_statement=*/false, plan.epq_commit_ts);
            auto old_row_res = DecodeTableRow(
                *table_, plan.old_encoded_row, full_schema_types_,
                all_col_indices_, &old_toast_resolver);
            if (!old_row_res.ok()) {
              return old_row_res.status();
            }
            const std::vector<Value>& old_row = old_row_res.value();
            for (size_t idx_i : affected_index_indices_) {
              const IndexCatalogEntry& idx = table_->indexes[idx_i];
              if (!idx.IsGin()) {
                continue;
              }
              const CompiledInlineIndex* compiled =
                  FindCompiledInlineIndex(inline_indexes_, idx.index_id);
              if (compiled == nullptr) {
                return Status::Error(SqlState::INTERNAL_ERROR,
                                     "PhysicalUpdate Step C2: missing "
                                     "CompiledInlineIndex for GIN index");
              }
              auto old_keys_res =
                  EvalGinIndexKeys(*compiled, user_schema_types_, old_row,
                                   exec_ctx_, &reusable_gin_chunk);
              if (!old_keys_res.ok()) {
                return old_keys_res.status();
              }
              auto new_keys_res =
                  EvalGinIndexKeys(*compiled, user_schema_types_, new_row,
                                   exec_ctx_, &reusable_gin_chunk);
              if (!new_keys_res.ok()) {
                return new_keys_res.status();
              }
              if (Status st = EmitGinIndexDiff(
                      *compiled, write_sid, gin_new_pk_vals, gin_new_pk_vals,
                      old_keys_res.value(), new_keys_res.value(), txn_);
                  !st.ok()) {
                return st;
              }
            }
          }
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
        const auto slow_cagg_bindings =
            detail::ResolveCaggDirtyBindings(catalog_, txn_, *table_);
        if (!slow_cagg_bindings.empty()) {
          // `ts_col` is always fixed-width non-TOAST (`TIMESTAMP`/`TIMESTAMPTZ`/
          // `INT8`), so decoding without a TOAST resolver is O(1) and exact.
          auto old_r = DecodeTableRow(*table_, plan.old_encoded_row,
                                      full_schema_types_, all_col_indices_);
          if (old_r.ok()) {
            detail::RecordCaggDirtyRow(txn_, slow_cagg_bindings, old_r.value());
          }
          auto new_r = DecodeTableRow(*table_, plan.new_encoded_row,
                                      full_schema_types_, all_col_indices_);
          if (new_r.ok()) {
            detail::RecordCaggDirtyRow(txn_, slow_cagg_bindings, new_r.value());
          }
        }
        if (Status st =
                txn_->BufferPut(std::move(plan.new_pk_key),
                                std::move(plan.new_encoded_row), pk_intent);
            !st.ok()) {
          return st;
        }

        for (size_t j = 0; j < plan.old_idx.size(); ++j) {
          const std::optional<detail::EncodedIndexRecord>& old_opt =
              plan.old_idx[j];
          std::optional<detail::EncodedIndexRecord>& new_opt = plan.new_idx[j];

          if (!new_opt.has_value()) {
            continue;
          }

          if (old_opt.has_value() && old_opt->key == new_opt->key) {
            if (old_opt->val == new_opt->val) {
              continue;
            }
            if (Status st = txn_->BufferPut(std::move(new_opt->key),
                                            std::move(new_opt->val),
                                            WriteIntent::UPDATE_OR_DELETE);
                !st.ok()) {
              return st;
            }
          } else {
            auto vac_res = slow_path_buffer_->VacatedContains(new_opt->key);
            if (!vac_res.ok()) {
              return vac_res.status();
            }
            const WriteIntent idx_intent = vac_res.value()
                                               ? WriteIntent::UPDATE_OR_DELETE
                                               : WriteIntent::INSERT;
            if (Status st = txn_->BufferPut(std::move(new_opt->key),
                                            std::move(new_opt->val), idx_intent);
                !st.ok()) {
              return st;
            }
          }
        }

        if (returning_state_ != nullptr) {
          if (Status st = returning_state_->AppendRow(decoded_user_row);
              !st.ok()) {
            return st;
          }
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
