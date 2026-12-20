// =============================================================================
// execution/operators/sidecar_scan_helper.hpp — Shared Sidecar Scan Primitives
// =============================================================================
//
// Centralizes the execution scaffolding shared by the three sidecar index scan
// operators (`PhysicalVectorIndexScan`, `PhysicalBm25IndexScan`, and
// `PhysicalTrigramIndexScan`):
//   1. Schema & output-type construction (`BuildSidecarScanSchema`).
//   2. One-shot constant/parameter scalar evaluation (`EvalScalarOnce`).
//   3. Table prefix encoding, historical `TRUNCATE` generation detection,
//      `storage_id -> table_id` mapping registration, and `SERIALIZABLE` SSI
//      prefix locking (`PrepareSidecarScanPrefix`).
//   4. Manager-agnostic sidecar catch-up (`TryCatchUpSidecar<ManagerT, IndexT>`).
//   5. O(W) Read-Your-Own-Writes (`TxnWriteBuffer`) overlay scanning with O(1)
//      clean-table short-circuit (`ScanUncommittedTableRows`).
//   6. Batched `Transaction::MultiGet` MVCC verification, optional zero-column
//      `COUNT(*)` fast path, and vectorized `residual_filter_` evaluation
//      (`EvaluateResidualFilterBatch`, `VerifyAndFetchBaseRows`).
//   7. Batched exact full-table fallback scanning with cooperative cancellation
//      and optional deferred filtering for BM25 corpus-IDF statistics
//      (`RunFullTableFallbackScan`).
//   8. Top-K `nth_element`/`sort` offset+limit truncation (`FinalizeTopKResults`)
//      and `DataChunk` emission including zero-column `COUNT(*)` cardinality
//      handling (`EmitSidecarResultBatch`).
//
// Compile-Firewall Invariants (enforced by `scripts/check_layer_deps.py`):
//   - This header MUST NEVER include `vector_index/`, `text_index/`,
//     `columnar/`, or `<rocksdb/...>` headers.
//   - This header is PRIVATE to `sidecar_scan_helper.cpp`, the three sidecar
//     scan operator `.cpp` TUs, and `tests/unit/sidecar_scan_helper_test.cpp`;
//     no `.hpp` file under `src/` may include it.
// =============================================================================

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "plan/physical_expr.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql::sidecar_scan {

// Saturating `a + b` for `limit + offset` calculations that must never wrap
// when a query specifies `LIMIT ALL` (`UINT64_MAX`) alongside a non-zero
// `OFFSET`.
[[nodiscard]] inline uint64_t SaturatingAddU64(uint64_t a,
                                               uint64_t b) noexcept {
  if (b > std::numeric_limits<uint64_t>::max() - a) {
    return std::numeric_limits<uint64_t>::max();
  }
  return a + b;
}

// Precomputed table schema and output projection metadata shared by all three
// sidecar scan constructors.
struct SidecarScanSchema {
  std::vector<LogicalType> full_schema_types;
  std::vector<uint32_t> all_col_indices;
  std::vector<LogicalType> output_types;
};

// Builds `full_schema_types`, `all_col_indices`, and `output_types` (projected
// columns followed by an optional `FLOAT8` metric column when `emit_metric_col`
// is true) from `table`. Safe when `table == nullptr` (returns empty vectors).
[[nodiscard]] SidecarScanSchema BuildSidecarScanSchema(
    const TableCatalogEntry* table,
    std::span<const uint32_t> projected_col_indices, bool emit_metric_col);

// Concrete result row POD matching the field contract required by
// `FinalizeTopKResults<RowT, Compare>` and `EmitSidecarResultBatch<RowT>`.
// Scan operator `.hpp` headers keep an identical private `ResultRow` struct so
// they never need to include `sidecar_scan_helper.hpp` or `txn/txn.hpp`.
struct SidecarResultRow {
  std::vector<Value> projected_vals;
  bool metric_is_null = false;
  double metric = 0.0;
  std::string logical_pk;
};

// Evaluates a column-free scalar/parameter `PhysicalExpr` once against a 1-row
// empty `DataChunk`.
[[nodiscard]] Result<Value> EvalScalarOnce(const PhysicalExpr& expr,
                                           const ExecContext* exec_ctx);

// Encoded physical prefix state for a single sidecar scan snapshot.
struct SidecarTablePrefix {
  uint32_t eff_storage_id = 0;
  std::string tbl_prefix;
  std::string tbl_upper;
  // True when `txn.read_ts()` predates an O(1) `TRUNCATE TABLE` generation
  // rotation (`eff_storage_id != table.effective_storage_id()`). Callers must
  // route historical generations to exact fallback scan rather than the live
  // sidecar index built on the current storage generation.
  bool is_historical_generation = false;
};

// Resolves `table`'s effective physical `storage_id` for `txn.read_ts()`,
// registers `RecordStorageTableMapping(eff_storage_id, table.table_id)` when
// rotated, encodes `[tbl_prefix, tbl_upper)`, and acquires a prefix SIRead
// range lock when `record_ssi_if_serializable` is true and `txn` runs under
// `IsolationLevel::SERIALIZABLE`.
[[nodiscard]] Result<SidecarTablePrefix> PrepareSidecarScanPrefix(
    const Transaction& txn, const TableCatalogEntry& table,
    bool record_ssi_if_serializable);

// Waits up to `timeout_ms` for sidecar index `(index_id, expected_artifact_id)`
// managed by `mgr` to catch up to `read_ts`, then fetches its shared handle and
// re-verifies `artifact_id()`.
//
// Returns:
//   - Non-null `std::shared_ptr<IndexT>` when caught up and ready for snapshot
//     search.
//   - Null `std::shared_ptr<IndexT>` (with `Status::Ok()`) when `mgr == null`,
//     catch-up timed out / evicted / resyncing, or the artifact generation
//     rotated — signaling the caller to fall back cleanly to exact scan.
//   - Non-OK `Status` on hard errors such as cooperative query cancellation.
template <typename ManagerT, typename IndexT>
[[nodiscard]] Result<std::shared_ptr<IndexT>> TryCatchUpSidecar(
    ManagerT* mgr, uint32_t index_id, uint64_t expected_artifact_id,
    uint64_t read_ts, uint64_t timeout_ms, const SessionActivity* activity) {
  if (mgr == nullptr) {
    return std::shared_ptr<IndexT>{};
  }

  auto caught_up_res =
      mgr->WaitForVisibleTs(index_id, expected_artifact_id, read_ts, timeout_ms,
                            activity, /*cancel_flag=*/nullptr);
  if (!caught_up_res.ok()) {
    return caught_up_res.status();
  }
  if (!caught_up_res.value()) {
    return std::shared_ptr<IndexT>{};
  }

  auto idx = mgr->GetIndex(index_id);
  if (idx == nullptr || idx->artifact_id() != expected_artifact_id) {
    return std::shared_ptr<IndexT>{};
  }

  return idx;
}

// Evaluates `filter_exec` vectorized over `decoded_rows` (each containing all
// columns matching `full_schema_types`), writes surviving 0-based row indices
// into `*passing_pos`, and increments `*filter_rejected_out` (when non-null) by
// the number of rejected rows. When `filter_exec == nullptr`, populates
// `*passing_pos` with `[0, decoded_rows.size())`.
[[nodiscard]] Status EvaluateResidualFilterBatch(
    ExpressionExecutor* filter_exec,
    std::span<const LogicalType> full_schema_types,
    std::span<const std::vector<Value>> decoded_rows,
    std::vector<uint32_t>* passing_pos, uint64_t* filter_rejected_out);

// Output of `VerifyAndFetchBaseRows` for a batch of sidecar candidate PKs.
struct VerifiedBaseRowBatch {
  // Indices into the caller's `candidate_pks` span that survived both MVCC
  // existence check and optional `residual_filter_`.
  std::vector<size_t> candidate_indices;

  // Decoded row values aligned 1-to-1 with `candidate_indices` (empty when
  // `zero_col_only` is true).
  std::vector<std::vector<Value>> rows;

  // True when `rows[r]` was decoded against `all_col_indices` (index by catalog
  // column id); false when `rows[r]` already holds strictly
  // `projected_col_indices` in output projection order.
  bool rows_are_full_schema = false;

  // True when the zero-column `COUNT(*)` existence-only fast path ran and
  // skipped `DecodeTableRow` entirely.
  bool zero_col_only = false;
};

// Projects `projected_col_indices` out of `row` when `rows_are_full_schema` is
// true, or moves `row` directly when it was already decoded to the projected
// column list.
[[nodiscard]] inline std::vector<Value> ExtractProjectedValues(
    std::vector<Value>&& row, bool rows_are_full_schema,
    std::span<const uint32_t> projected_col_indices, uint32_t table_id = 0) {
  if (!rows_are_full_schema) {
    return std::move(row);
  }

  std::vector<Value> projected;
  projected.reserve(projected_col_indices.size());
  for (uint32_t col_idx : projected_col_indices) {
    if (col_idx == kPartitionTableIdColIdx) {
      projected.push_back(Value::MakeInt4(static_cast<int32_t>(table_id)));
    } else {
      projected.push_back(row[col_idx]);
    }
  }
  return projected;
}

// Performs batched `Transaction::MultiGet` MVCC verification and optional
// vectorized `residual_filter_` evaluation for `candidate_pks`.
//
// Decoding strategy:
//   - Zero-column `COUNT(*)` fast path: when `allow_zero_col_fast_path &&
//     projected_col_indices.empty() && filter_exec == nullptr &&
//     !require_full_row`, skips `DecodeTableRow` completely and returns only
//     live `candidate_indices` with `out->zero_col_only = true`.
//   - Full-row decode (`rows_are_full_schema = true`): used whenever
//     `filter_exec != nullptr || require_full_row`.
//   - Projected-only decode (`rows_are_full_schema = false`): used otherwise to
//     avoid decoding unreferenced columns.
[[nodiscard]] Status VerifyAndFetchBaseRows(
    const Transaction& txn, const TableCatalogEntry& table,
    std::string_view tbl_prefix,
    std::span<const std::string_view> candidate_pks,
    std::span<const LogicalType> full_schema_types,
    std::span<const uint32_t> all_col_indices,
    std::span<const uint32_t> projected_col_indices,
    ExpressionExecutor* filter_exec, bool require_full_row,
    bool allow_zero_col_fast_path, uint64_t* mvcc_filtered_out,
    uint64_t* filter_rejected_out, VerifiedBaseRowBatch* out);

// Scans this transaction's committed-statement local writes in
// `[tbl_prefix, tbl_upper)` to build an O(W) Read-Your-Own-Writes (RYOW)
// overlay.
//
// Invariants:
//   - Short-circuits in O(1) via `txn.HasWritesInPrefix(tbl_prefix)` when the
//     transaction has no writes in this table.
//   - Inserts EVERY local PK (both `PUT` and `DELETE` tombstones) into
//     `*superseded_pks` BEFORE skipping `entry.is_delete`, so rows deleted in
//     the current transaction can never resurrect from committed sidecar
//     segments or delta stores.
//   - Decodes strictly `decode_cols` for live `PUT` entries and invokes
//     `on_live_row(std::string&& logical_pk, std::vector<Value>&& row_vals)`
//     which returns `Status`.
template <typename PkSetT, typename OnLiveRowFn>
[[nodiscard]] Status ScanUncommittedTableRows(
    const Transaction& txn, const TableCatalogEntry& table,
    std::string_view tbl_prefix, std::string_view tbl_upper,
    std::span<const LogicalType> full_schema_types,
    std::span<const uint32_t> decode_cols, PkSetT* superseded_pks,
    OnLiveRowFn&& on_live_row) {
  if (superseded_pks == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ScanUncommittedTableRows: null superseded_pks output");
  }

  auto has_writes_res = txn.HasWritesInPrefix(tbl_prefix);
  if (!has_writes_res.ok()) {
    return has_writes_res.status();
  }
  if (!has_writes_res.value()) {
    return Status::Ok();
  }

  TxnToastResolver toast_resolver(&txn, /*include_statement=*/false,
                                  kOltpScanReadOptions);
  auto wb_iter = txn.NewCommittedDataIterator(tbl_prefix, tbl_upper);
  for (; wb_iter->Valid(); wb_iter->Next()) {
    const std::string_view key = wb_iter->Key();
    if (!key.starts_with(tbl_prefix)) {
      break;
    }

    std::string pk(key.substr(tbl_prefix.size()));
    superseded_pks->insert(pk);

    const WriteEntry& entry = wb_iter->Entry();
    if (entry.is_delete) {
      continue;
    }

    auto row_res = DecodeTableRow(table, entry.value, full_schema_types,
                                  decode_cols, &toast_resolver);
    if (!row_res.ok()) {
      return row_res.status();
    }

    if (Status st = on_live_row(std::move(pk), std::move(row_res).value());
        !st.ok()) {
      return st;
    }
  }

  if (!wb_iter->status().ok()) {
    return wb_iter->status();
  }

  return Status::Ok();
}

// Executes a batched MVCC full-table fallback scan over `table` at
// `txn.read_ts()` in `kStandardVectorSize` chunks, checking cooperative query
// cancellation every 256 scanned rows.
//
// Filtering modes:
//   - `filter_inside_helper == true`: evaluates `filter_exec` vectorized over
//     each full batch via `EvaluateResidualFilterBatch` and invokes
//     `on_batch(batch_pks, batch_rows, passing_pos)` with only passing row
//     indices.
//   - `filter_inside_helper == false`: delivers ALL decoded rows in each batch
//     (`passing_pos = [0..batch_rows.size())`) without running `filter_exec`.
//     Used by `PhysicalBm25IndexScan::ExecuteExactFallback` so table-wide BM25
//     corpus IDF stats (`live_docs`, `total_weighted_len`, `term_dfs`) are
//     accumulated across ALL live rows before vectorized residual filtering.
template <typename OnBatchFn>
[[nodiscard]] Status RunFullTableFallbackScan(
    const Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx, std::span<const LogicalType> full_schema_types,
    std::span<const uint32_t> all_col_indices, ExpressionExecutor* filter_exec,
    bool filter_inside_helper, uint64_t* filter_rejected_out,
    OnBatchFn&& on_batch) {
  if (Status compat_st = Catalog::CheckTableSnapshotCompatible(table, txn);
      !compat_st.ok()) {
    return compat_st;
  }

  const uint32_t eff_storage_id =
      table.effective_storage_id_for_read_ts(txn.read_ts());
  if (eff_storage_id != table.table_id) {
    txn.RecordStorageTableMapping(eff_storage_id, table.table_id);
  }
  const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(eff_storage_id);

  const SessionActivity* activity =
      (exec_ctx != nullptr) ? exec_ctx->services.activity : nullptr;
  auto iter = txn.ScanPrefix(tbl_prefix, kOlapScanReadOptions, activity);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RunFullTableFallbackScan: null ScanPrefix iterator");
  }

  std::vector<std::string> batch_pks;
  std::vector<std::vector<Value>> batch_rows;
  std::vector<uint32_t> passing_pos;
  batch_pks.reserve(kStandardVectorSize);
  batch_rows.reserve(kStandardVectorSize);
  passing_pos.reserve(kStandardVectorSize);

  auto flush_batch = [&]() -> Status {
    if (batch_rows.empty()) {
      return Status::Ok();
    }

    if (filter_inside_helper) {
      if (Status st = EvaluateResidualFilterBatch(
              filter_exec, full_schema_types, batch_rows, &passing_pos,
              filter_rejected_out);
          !st.ok()) {
        return st;
      }
    } else {
      passing_pos.resize(batch_rows.size());
      for (size_t r = 0; r < batch_rows.size(); ++r) {
        passing_pos[r] = static_cast<uint32_t>(r);
      }
    }

    if (!passing_pos.empty()) {
      if (Status st = on_batch(batch_pks, batch_rows, passing_pos); !st.ok()) {
        return st;
      }
    }

    batch_pks.clear();
    batch_rows.clear();
    return Status::Ok();
  };

  TxnToastResolver toast_resolver(&txn, /*include_statement=*/false,
                                  kOlapScanReadOptions);
  uint64_t scanned = 0;
  for (; iter->Valid(); iter->Next()) {
    if ((scanned++ & 0xFFu) == 0u && exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const std::string_view key = iter->LogicalKey();
    if (!key.starts_with(tbl_prefix)) {
      break;
    }

    auto row_res = DecodeTableRow(table, iter->Value(), full_schema_types,
                                  all_col_indices, &toast_resolver);
    if (!row_res.ok()) {
      return row_res.status();
    }

    batch_pks.emplace_back(key.substr(tbl_prefix.size()));
    batch_rows.push_back(std::move(row_res).value());
    if (batch_rows.size() >= kStandardVectorSize) {
      if (Status st = flush_batch(); !st.ok()) {
        return st;
      }
    }
  }

  if (!iter->status().ok()) {
    return iter->status();
  }

  return flush_batch();
}

// Orders `*rows` by `comp` and truncates to the exact `[offset, offset + limit)`
// window using `std::nth_element` + `std::sort` so large candidate sets pay
// O(N + (limit + offset) log(limit + offset)) rather than a full sort.
template <typename RowT, typename Compare>
void FinalizeTopKResults(std::vector<RowT>* rows, uint64_t limit,
                         uint64_t offset, Compare&& comp) {
  if (rows == nullptr || rows->empty()) {
    return;
  }
  if (limit == 0u) {
    rows->clear();
    return;
  }

  const uint64_t need = SaturatingAddU64(limit, offset);
  if (rows->size() > need) {
    const auto cut = rows->begin() + static_cast<std::ptrdiff_t>(need);
    std::nth_element(rows->begin(), cut, rows->end(), comp);
    rows->resize(static_cast<size_t>(need));
  }

  std::sort(rows->begin(), rows->end(), comp);

  if (offset >= rows->size()) {
    rows->clear();
    return;
  }

  if (offset > 0u) {
    rows->erase(rows->begin(),
                rows->begin() + static_cast<std::ptrdiff_t>(offset));
  }
  if (rows->size() > limit) {
    rows->resize(static_cast<size_t>(limit));
  }
}

// Emits the next `kStandardVectorSize` batch of materialized sidecar scan rows
// into `*chunk`, advancing `*emit_pos`.
//
// `RowT` must expose `.projected_vals`, `.metric_is_null`, and `.metric`.
// Properly supports zero-column `COUNT(*)` scans (`output_types.empty()`) by
// setting `chunk->SetCardinality(n)` without initializing column vectors.
template <typename RowT>
[[nodiscard]] SourceResult EmitSidecarResultBatch(
    std::span<const RowT> results, std::span<const LogicalType> output_types,
    std::span<const uint32_t> projected_col_indices, bool emit_metric_col,
    size_t* emit_pos, DataChunk* chunk) {
  if (*emit_pos >= results.size()) {
    chunk->Reset();
    chunk->SetCardinality(0);
    return SourceResult::FINISHED;
  }

  const size_t remaining = results.size() - *emit_pos;
  const size_t batch = std::min(remaining, kStandardVectorSize);

  chunk->Initialize(output_types, batch);
  if (!output_types.empty()) {
    const size_t proj_cols = projected_col_indices.size();
    for (size_t i = 0; i < batch; ++i) {
      const RowT& row = results[*emit_pos + i];
      for (size_t c = 0; c < proj_cols; ++c) {
        chunk->data(c).SetValue(i, row.projected_vals[c]);
      }
      if (emit_metric_col) {
        if (row.metric_is_null) {
          chunk->data(proj_cols).SetValue(i, Value::Null());
        } else {
          chunk->data(proj_cols).SetValue(i, Value::MakeFloat8(row.metric));
        }
      }
    }
  }

  chunk->SetCardinality(batch);
  *emit_pos += batch;
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql::sidecar_scan
