// =============================================================================
// execution/operators/sidecar_scan_helper.cpp — Shared Sidecar Scan Primitives
// =============================================================================
//
// Out-of-line implementations for `rocksql::sidecar_scan` helpers shared by
// `PhysicalVectorIndexScan`, `PhysicalBm25IndexScan`, and
// `PhysicalTrigramIndexScan`.
// =============================================================================

#include "execution/operators/sidecar_scan_helper.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/vector/vector.hpp"

namespace rocksql::sidecar_scan {

SidecarScanSchema BuildSidecarScanSchema(
    const TableCatalogEntry* table,
    std::span<const uint32_t> projected_col_indices, bool emit_metric_col) {
  SidecarScanSchema schema;
  if (table == nullptr) {
    return schema;
  }

  const size_t ncols = table->columns.size();
  schema.full_schema_types.reserve(ncols);
  schema.all_col_indices.reserve(ncols);
  for (uint32_t i = 0; i < static_cast<uint32_t>(ncols); ++i) {
    schema.full_schema_types.push_back(table->columns[i].type);
    schema.all_col_indices.push_back(i);
  }

  schema.output_types.reserve(projected_col_indices.size() +
                              (emit_metric_col ? 1u : 0u));
  for (uint32_t col_idx : projected_col_indices) {
    schema.output_types.push_back(ResolveProjectedColumnType(*table, col_idx));
  }
  if (emit_metric_col) {
    schema.output_types.push_back(LogicalType{TypeId::FLOAT8});
  }

  return schema;
}

Result<Value> EvalScalarOnce(const PhysicalExpr& expr,
                             const ExecContext* exec_ctx) {
  DataChunk empty_chunk;
  empty_chunk.Initialize({}, 1);
  empty_chunk.SetCardinality(1);

  Vector out_vec(expr.return_type, 1);
  if (Status st =
          ExpressionExecutor::Evaluate(expr, empty_chunk, &out_vec, exec_ctx);
      !st.ok()) {
    return st;
  }

  return out_vec.GetValue(0);
}

Result<SidecarTablePrefix> PrepareSidecarScanPrefix(
    const Transaction& txn, const TableCatalogEntry& table,
    bool record_ssi_if_serializable) {
  if (Status compat_st = Catalog::CheckTableSnapshotCompatible(table, txn);
      !compat_st.ok()) {
    return compat_st;
  }

  SidecarTablePrefix out;
  out.eff_storage_id = table.effective_storage_id_for_read_ts(txn.read_ts());
  if (out.eff_storage_id != table.table_id) {
    // Register physical-to-logical table mapping whenever an O(1) `TRUNCATE`
    // has rotated storage generations so SSI and write-ts tracking always key
    // by logical `table_id`.
    txn.RecordStorageTableMapping(out.eff_storage_id, table.table_id);
  }

  out.tbl_prefix = KeyCodec::EncodeTablePrefix(out.eff_storage_id);
  out.tbl_upper = KeyCodec::PrefixUpperBound(out.tbl_prefix);
  out.is_historical_generation =
      (out.eff_storage_id != table.effective_storage_id());

  // Under `SERIALIZABLE`, acquire a prefix SIRead lock so concurrent inserts
  // of matching or higher-ranked rows are detected cleanly as SSI conflicts.
  if (record_ssi_if_serializable &&
      txn.isolation_level() == IsolationLevel::SERIALIZABLE) {
    if (Status ssi_st = txn.RecordSsiReadRange(out.tbl_prefix, out.tbl_upper);
        !ssi_st.ok()) {
      return ssi_st;
    }
  }

  return out;
}

Status EvaluateResidualFilterBatch(
    ExpressionExecutor* filter_exec,
    std::span<const LogicalType> full_schema_types,
    std::span<const std::vector<Value>> decoded_rows,
    std::vector<uint32_t>* passing_pos, uint64_t* filter_rejected_out) {
  if (passing_pos == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "EvaluateResidualFilterBatch: null passing_pos output");
  }

  passing_pos->clear();
  const size_t nrows = decoded_rows.size();
  if (nrows == 0u) {
    return Status::Ok();
  }

  if (filter_exec == nullptr) {
    passing_pos->resize(nrows);
    for (size_t r = 0; r < nrows; ++r) {
      (*passing_pos)[r] = static_cast<uint32_t>(r);
    }
    return Status::Ok();
  }

  // Materialize the decoded full-schema rows into a columnar `DataChunk` so
  // `filter_exec->Select` runs vectorized across the entire batch.
  DataChunk filter_chunk;
  filter_chunk.Initialize(full_schema_types, nrows);
  const size_t ncols = full_schema_types.size();
  for (size_t r = 0; r < nrows; ++r) {
    for (size_t c = 0; c < ncols; ++c) {
      filter_chunk.data(c).SetValue(r, decoded_rows[r][c]);
    }
  }
  filter_chunk.SetCardinality(nrows);

  SelectionVector sel;
  sel.indices.resize(nrows);
  auto match_res = filter_exec->Select(filter_chunk, &sel);
  if (!match_res.ok()) {
    return match_res.status();
  }

  const size_t matched = match_res.value();
  if (filter_rejected_out != nullptr) {
    *filter_rejected_out += static_cast<uint64_t>(nrows - matched);
  }

  passing_pos->assign(
      sel.indices.begin(),
      sel.indices.begin() + static_cast<std::ptrdiff_t>(matched));
  return Status::Ok();
}

Status VerifyAndFetchBaseRows(
    const Transaction& txn, const TableCatalogEntry& table,
    std::string_view tbl_prefix,
    std::span<const std::string_view> candidate_pks,
    std::span<const LogicalType> full_schema_types,
    std::span<const uint32_t> all_col_indices,
    std::span<const uint32_t> projected_col_indices,
    ExpressionExecutor* filter_exec, bool require_full_row,
    bool allow_zero_col_fast_path, uint64_t* mvcc_filtered_out,
    uint64_t* filter_rejected_out, VerifiedBaseRowBatch* out) {
  if (out == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "VerifyAndFetchBaseRows: null output batch");
  }

  out->candidate_indices.clear();
  out->rows.clear();
  out->rows_are_full_schema = false;
  out->zero_col_only = false;

  if (candidate_pks.empty()) {
    return Status::Ok();
  }

  // Build full logical keys `tbl_prefix || pk` for batched `MultiGet`.
  std::vector<std::string> full_keys;
  std::vector<std::string_view> key_views;
  full_keys.reserve(candidate_pks.size());
  key_views.reserve(candidate_pks.size());
  for (std::string_view pk : candidate_pks) {
    std::string full_key;
    full_key.reserve(tbl_prefix.size() + pk.size());
    full_key.append(tbl_prefix);
    full_key.append(pk);
    full_keys.push_back(std::move(full_key));
    key_views.emplace_back(full_keys.back());
  }

  auto mg_res = txn.MultiGet(key_views, kOltpScanReadOptions);
  if (!mg_res.ok()) {
    return mg_res.status();
  }
  const auto& payloads = mg_res.value();

  // Zero-column `COUNT(*)` existence-only fast path: skip `DecodeTableRow`
  // entirely when no columns need projection, no residual filter remains, and
  // the caller does not require full-row decoding for reranking.
  const bool zero_col_fast_path = allow_zero_col_fast_path &&
                                  projected_col_indices.empty() &&
                                  filter_exec == nullptr && !require_full_row;
  if (zero_col_fast_path) {
    out->zero_col_only = true;
    out->candidate_indices.reserve(payloads.size());
    for (size_t i = 0; i < payloads.size(); ++i) {
      if (!payloads[i].has_value()) {
        if (mvcc_filtered_out != nullptr) {
          ++(*mvcc_filtered_out);
        }
        continue;
      }
      out->candidate_indices.push_back(i);
    }
    return Status::Ok();
  }

  // Decode surviving MVCC-visible payloads using full schema when a residual
  // filter or exact reranking needs unprojected columns, or projected-only
  // columns otherwise.
  const bool decode_full = (filter_exec != nullptr) || require_full_row;
  std::vector<uint32_t> storage_proj_cols;
  bool has_virtual_part_id = false;
  if (!decode_full) {
    for (uint32_t col_idx : projected_col_indices) {
      if (col_idx == kPartitionTableIdColIdx) {
        has_virtual_part_id = true;
      } else {
        storage_proj_cols.push_back(col_idx);
      }
    }
  }
  const std::span<const uint32_t> decode_cols =
      decode_full ? all_col_indices
                  : (has_virtual_part_id
                         ? std::span<const uint32_t>(storage_proj_cols)
                         : projected_col_indices);
  out->rows_are_full_schema = decode_full;

  std::vector<size_t> live_indices;
  std::vector<std::vector<Value>> decoded_rows;
  live_indices.reserve(payloads.size());
  decoded_rows.reserve(payloads.size());

  TxnToastResolver toast_resolver(&txn, /*include_statement=*/false,
                                  kOltpScanReadOptions);
  for (size_t i = 0; i < payloads.size(); ++i) {
    if (!payloads[i].has_value()) {
      if (mvcc_filtered_out != nullptr) {
        ++(*mvcc_filtered_out);
      }
      continue;
    }

    auto row_res = DecodeTableRow(table, *payloads[i], full_schema_types,
                                  decode_cols, &toast_resolver);
    if (!row_res.ok()) {
      return row_res.status();
    }
    if (!decode_full && has_virtual_part_id) {
      std::vector<Value> reassembled;
      reassembled.reserve(projected_col_indices.size());
      size_t src_pos = 0;
      const Value part_tid_val =
          Value::MakeInt4(static_cast<int32_t>(table.table_id));
      for (uint32_t col_idx : projected_col_indices) {
        if (col_idx == kPartitionTableIdColIdx) {
          reassembled.push_back(part_tid_val);
        } else {
          reassembled.push_back(std::move(row_res.value()[src_pos++]));
        }
      }
      decoded_rows.push_back(std::move(reassembled));
    } else {
      decoded_rows.push_back(std::move(row_res).value());
    }
    live_indices.push_back(i);
  }

  if (live_indices.empty()) {
    return Status::Ok();
  }

  // Fast path without residual filter: transfer all live decoded rows directly
  // without an extra compaction pass.
  if (filter_exec == nullptr) {
    out->candidate_indices = std::move(live_indices);
    out->rows = std::move(decoded_rows);
    return Status::Ok();
  }

  std::vector<uint32_t> passing_pos;
  if (Status st = EvaluateResidualFilterBatch(filter_exec, full_schema_types,
                                              decoded_rows, &passing_pos,
                                              filter_rejected_out);
      !st.ok()) {
    return st;
  }

  out->candidate_indices.reserve(passing_pos.size());
  out->rows.reserve(passing_pos.size());
  for (uint32_t pos : passing_pos) {
    out->candidate_indices.push_back(live_indices[pos]);
    out->rows.push_back(std::move(decoded_rows[pos]));
  }

  return Status::Ok();
}

}  // namespace rocksql::sidecar_scan
