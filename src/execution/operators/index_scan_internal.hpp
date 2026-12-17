// =============================================================================
// execution/operators/index_scan_internal.hpp — Private IndexScan Shared Helpers
// =============================================================================
//
// Private implementation header shared exclusively by the three
// `PhysicalIndexScan` translation units (`index_scan_bounds.cpp`,
// `index_scan.cpp`, and `index_scan_parallel.cpp`). Enforced by
// `scripts/check_layer_deps.py` Rule 2ac.
// =============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql::index_scan_detail {

// Non-owning immutable decode descriptor shared across `ExecuteMultiKeyPointBatch`
// and `ExecuteRangeScanBatch` for both serial `PhysicalIndexScan` and parallel
// `IndexScanWorkerSource`.
struct IndexDecodeContext {
  const TableCatalogEntry* table = nullptr;
  const IndexCatalogEntry* index = nullptr;  // nullptr for clustered PK scans
  bool is_covering = false;
  std::span<const uint32_t> projected_col_indices;
  std::span<const LogicalType> full_schema_types;
  std::span<const LogicalType> pk_types;
  std::span<const LogicalType> idx_types;
  const std::vector<bool>* idx_is_desc = nullptr;
  std::span<const PhysicalIndexScan::CoveringSlot> covering_slots;
  const Transaction* txn = nullptr;
  ScanReadOptions read_opts = kOltpScanReadOptions;
  const ToastResolver* toast_resolver = nullptr;
  std::span<const uint8_t> skip_detoast_columns;
};

// Only track `point_keys_` + `batch_pk_keys_` when combined capacity exceeds
// 64 KiB so small OLTP index scans pay zero `OperatorMemoryPool` overhead.
inline constexpr uint64_t kIndexScanKeyTrackThresholdBytes = 64ULL << 10;

// Decodes a covering index `(logical_key, encoded_val)` directly into `chunk`
// at `dst_row` using `KeyCodec::ForEachKeyCell` without boxing `idx_vals` or
// `pk_vals` into temporary `std::vector<Value>` buffers.
[[nodiscard]] Status DecodeCoveringIndexEntryToChunk(
    std::string_view logical_key, std::string_view encoded_val, bool is_unique,
    std::span<const LogicalType> idx_types,
    const std::vector<bool>& idx_is_desc, std::span<const LogicalType> pk_types,
    std::span<const PhysicalIndexScan::CoveringSlot> covering_slots,
    DataChunk* chunk, size_t dst_row);

// Shared profile, toast & RF telemetry flush used by both
// `PhysicalIndexScan::Close()` and `IndexScanWorkerSource::Close()`.
void FlushIndexScanProfile(detail::PipelineTelemetryTable* telemetry,
                           const PhysicalPlanNode* plan_node,
                           RocksPerfAccum* perf_accum,
                           uint64_t* local_rf_filtered_rows = nullptr,
                           uint64_t* toast_fetches = nullptr,
                           uint64_t* toast_bytes_read = nullptr) noexcept;

[[nodiscard]] uint64_t EstimateKeyVecBytes(
    const std::vector<std::string>& keys) noexcept;

[[nodiscard]] Status SyncKeyVecReservation(
    const std::vector<std::string>& point_keys,
    const std::vector<std::string>& batch_keys, TrackedReservation* keys_res);

// Encodes `resolved` point lookups into sorted, deduplicated RocksDB logical
// keys (`out_keys`), reversing order when `reverse_for_backward` is true.
[[nodiscard]] Status BuildSortedPointKeys(
    const TableCatalogEntry& table, uint32_t storage_id,
    const PhysicalIndexScanSpec& spec, const std::vector<bool>& idx_is_desc,
    std::span<const PhysicalIndexScan::ResolvedRange> resolved,
    bool reverse_for_backward, std::vector<std::string>* out_keys,
    TrackedReservation* keys_res = nullptr,
    const std::vector<std::string>* batch_keys = nullptr);

// Unified multi-key point-lookup `MultiGet` + decode kernel shared across:
//   1. `PhysicalIndexScan::BatchPointLookup` (BKA INLJ),
//   2. `PhysicalIndexScan::GetDataPointLookup` (serial `slice_len > 1`),
//   3. `IndexScanWorkerSource::GetDataPointSlice` (parallel `POINT_MULTI_GET`).
[[nodiscard]] Status ExecuteMultiKeyPointBatch(
    const IndexDecodeContext& ctx, std::span<const std::string_view> key_views,
    DataChunk* chunk, size_t* io_row_count,
    std::vector<std::string>* batch_pk_keys, RocksPerfAccum* perf_accum,
    std::vector<uint32_t>* out_key_to_output_row = nullptr,
    TrackedReservation* keys_res = nullptr,
    const std::vector<std::string>* point_keys = nullptr);

// Shared Runtime Filter resolution, exact IN-list point-lookup tightening,
// and Min/Max range tightening invoked identically by sequential
// `ApplyRuntimeFiltersToResolvedRanges()` and parallel
// `ApplyRuntimeFiltersToRangesCopy()`.
void ApplyRuntimeFiltersToRangesShared(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    size_t output_col_count, const ExecContext* exec_ctx,
    const std::vector<RuntimeFilterProbeSpec>& rf_probes,
    std::vector<PhysicalIndexScan::ResolvedRange>* resolved_ranges,
    std::vector<PhysicalIndexScan::ActiveRuntimeFilter>* active_rfs,
    std::string* jsonb_scratch);

// Unified range-scan decode + Runtime Filter retry kernel shared across serial
// `PhysicalIndexScan::GetDataRangeScan` and parallel
// `IndexScanWorkerSource::GetDataRangeMorsel`.
//
// Invariants:
//   - Runs the `while (true)` RF retry loop internally so 100%-filtered chunks
//     never leak out as empty `HAVE_MORE_OUTPUT`.
//   - Checks cooperative cancellation before each batch and periodically during
//     long scans, invoking `on_cancelled()` to deterministically tear down
//     active iterators / `DynamicRangeQueue` slots before returning
//     `QUERY_CANCELED`.
//   - Invokes `on_batch_keys_collected()` strictly BEFORE the non-covering base
//     table `MultiGet` so parallel `MaybeSplitActive` overlaps work stealing
//     with base-row I/O.
template <typename EnsureValidIterFn, typename OnRowAdvancedFn,
          typename OnBatchKeysCollectedFn, typename OnCancelledFn>
[[nodiscard]] Result<SourceResult> ExecuteRangeScanBatch(
    const IndexDecodeContext& ctx, size_t batch_cap,
    std::span<const ActiveRuntimeFilter> active_rfs,
    const ExecContext* exec_ctx, DataChunk* chunk,
    std::vector<std::string>* batch_pk_keys, std::string* rf_jsonb_scratch,
    RocksPerfAccum* perf_accum, uint64_t* out_rf_filtered_rows,
    EnsureValidIterFn&& ensure_valid_iter, OnRowAdvancedFn&& on_row_advanced,
    OnBatchKeysCollectedFn&& on_batch_keys_collected,
    OnCancelledFn&& on_cancelled, TrackedReservation* keys_res = nullptr,
    const std::vector<std::string>* point_keys = nullptr,
    int64_t* budget_last_clock_ns = nullptr,
    uint32_t* budget_chunk_counter = nullptr) {
  constexpr size_t kRangeCancelStride = 256;
  static const std::vector<std::string> kEmptyKeys;
  const std::vector<std::string>& pkeys =
      (point_keys != nullptr) ? *point_keys : kEmptyKeys;
  auto clear_batch_pk_keys = [&]() noexcept {
    batch_pk_keys->clear();
    std::vector<std::string>().swap(*batch_pk_keys);
    (void)SyncKeyVecReservation(pkeys, *batch_pk_keys, keys_res);
  };

  while (true) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        clear_batch_pk_keys();
        on_cancelled();
        return st;
      }
    }

    chunk->Reset();

    auto first_it_res = ensure_valid_iter();
    if (!first_it_res.ok()) {
      clear_batch_pk_keys();
      on_cancelled();
      return first_it_res.status();
    }
    TxnIterator* it = first_it_res.value();
    if (it == nullptr) {
      return SourceResult::FINISHED;
    }

    if (ctx.index != nullptr && !ctx.is_covering) {
      // Non-covering secondary index range scan: collect up to `batch_cap` PKs
      // across ranges in exact index order, invoke `on_batch_keys_collected()`
      // (parallel split hook) BEFORE base-table I/O, then fetch base rows via
      // ONE batched `Transaction::MultiGet`.
      batch_pk_keys->clear();
      if (keys_res != nullptr) {
        const uint64_t pre_total =
            EstimateKeyVecBytes(pkeys) +
            static_cast<uint64_t>(batch_cap) * sizeof(std::string);
        if (pre_total > kIndexScanKeyTrackThresholdBytes) {
          const uint64_t cur = keys_res->reserved_bytes();
          if (pre_total > cur) {
            if (Status st = keys_res->TryAdd(pre_total - cur); !st.ok()) {
              clear_batch_pk_keys();
              on_cancelled();
              return st;
            }
          }
        }
      }
      batch_pk_keys->reserve(batch_cap);

      uint64_t unsynced_pk_bytes = 0u;
      while (batch_pk_keys->size() < batch_cap) {
        if ((batch_pk_keys->size() % kRangeCancelStride) == 0 &&
            !batch_pk_keys->empty() && exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            clear_batch_pk_keys();
            on_cancelled();
            return st;
          }
        }

        auto it_res = ensure_valid_iter();
        if (!it_res.ok()) {
          clear_batch_pk_keys();
          on_cancelled();
          return it_res.status();
        }
        it = it_res.value();
        if (it == nullptr) {
          break;
        }

        const uint32_t read_sid =
            ctx.table->effective_storage_id_for_read_ts(ctx.txn->read_ts());
        std::string table_pk_key;
        if (Status st = KeyCodec::BuildTableLogicalKeyFromIndexEntry(
                read_sid, it->LogicalKey(), it->Value(), ctx.index->is_unique,
                ctx.idx_types, *ctx.idx_is_desc, ctx.pk_types, &table_pk_key);
            !st.ok()) {
          clear_batch_pk_keys();
          on_cancelled();
          return st;
        }

        const uint64_t pk_cap = static_cast<uint64_t>(table_pk_key.capacity());
        batch_pk_keys->push_back(std::move(table_pk_key));
        unsynced_pk_bytes += pk_cap;
        if (keys_res != nullptr &&
            (pk_cap >= 4096u || unsynced_pk_bytes >= 4096u ||
             (batch_pk_keys->size() & 63u) == 0u)) {
          if (Status st =
                  SyncKeyVecReservation(pkeys, *batch_pk_keys, keys_res);
              !st.ok()) {
            clear_batch_pk_keys();
            on_cancelled();
            return st;
          }
          unsynced_pk_bytes = 0u;
        }
        on_row_advanced();

        it->Next();
        if (!it->status().ok()) {
          Status err = it->status();
          clear_batch_pk_keys();
          on_cancelled();
          return err;
        }
      }

      on_batch_keys_collected();

      if (batch_pk_keys->empty()) {
        clear_batch_pk_keys();
        return SourceResult::FINISHED;
      }
      if (keys_res != nullptr) {
        if (Status st = SyncKeyVecReservation(pkeys, *batch_pk_keys, keys_res);
            !st.ok()) {
          clear_batch_pk_keys();
          on_cancelled();
          return st;
        }
      }

      std::vector<std::string_view> pk_views;
      pk_views.reserve(batch_pk_keys->size());
      for (const std::string& pk : *batch_pk_keys) {
        pk_views.emplace_back(pk);
      }

      if (perf_accum != nullptr) {
        perf_accum->RecordMultiGet(pk_views.size());
      }
      const ScanReadOptions base_opts =
          (exec_ctx != nullptr && exec_ctx->IsWorkloadDemoted())
              ? kOlapScanReadOptions
              : ctx.read_opts;
      auto base_res = ctx.txn->MultiGet(pk_views, base_opts);
      if (!base_res.ok()) {
        clear_batch_pk_keys();
        on_cancelled();
        return base_res.status();
      }
      const auto& base_rows = base_res.value();

      std::vector<std::string_view> raw_views;
      raw_views.reserve(base_rows.size());
      for (size_t r = 0; r < base_rows.size(); ++r) {
        if (!base_rows[r].has_value()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalIndexScan: secondary index entry references missing "
              "table row");
        }
        raw_views.emplace_back(*base_rows[r]);
      }

      if (Status st = DecodeLiveRowBatchToChunk(
              raw_views, *ctx.table, ctx.full_schema_types,
              ctx.projected_col_indices, chunk, ctx.toast_resolver,
              ctx.skip_detoast_columns);
          !st.ok()) {
        return st;
      }
      chunk->SetCardinality(base_rows.size());
    } else {
      // Primary Key and covering secondary index range scans decode directly
      // from `TxnIterator` with zero extra base-table lookups. When scanning a
      // clustered PK table with unskipped projected TOAST columns, buffer the
      // compact raw rows first so external blobs resolve in one `MultiGetBlobs`.
      bool batch_pk_toast = false;
      if (ctx.index == nullptr && ctx.table != nullptr &&
          ctx.table->HasToastEligibleColumn()) {
        for (uint32_t col_idx : ctx.projected_col_indices) {
          if (col_idx < ctx.table->columns.size() &&
              IsToastEligibleType(ctx.table->columns[col_idx].type.id) &&
              !(col_idx < ctx.skip_detoast_columns.size() &&
                ctx.skip_detoast_columns[col_idx] != 0)) {
            batch_pk_toast = true;
            break;
          }
        }
      }

      std::vector<std::string> pk_raw_rows;
      if (batch_pk_toast) {
        pk_raw_rows.reserve(std::min<size_t>(batch_cap, 64u));
      }

      size_t row_count = 0;
      while (row_count < batch_cap) {
        if ((row_count % kRangeCancelStride) == 0 && row_count > 0 &&
            exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            on_cancelled();
            return st;
          }
        }

        auto it_res = ensure_valid_iter();
        if (!it_res.ok()) {
          return it_res.status();
        }
        it = it_res.value();
        if (it == nullptr) {
          break;
        }

        if (ctx.index == nullptr) {
          if (batch_pk_toast) {
            pk_raw_rows.emplace_back(it->Value());
          } else {
            if (Status st = DecodeLiveRowToChunk(
                    it->Value(), *ctx.table, ctx.full_schema_types,
                    ctx.projected_col_indices, chunk, row_count,
                    ctx.toast_resolver, ctx.skip_detoast_columns);
                !st.ok()) {
              return st;
            }
          }
          ++row_count;
        } else if (ctx.projected_col_indices.empty()) {
          ++row_count;
        } else {
          if (Status st = DecodeCoveringIndexEntryToChunk(
                  it->LogicalKey(), it->Value(), ctx.index->is_unique,
                  ctx.idx_types, *ctx.idx_is_desc, ctx.pk_types,
                  ctx.covering_slots, chunk, row_count);
              !st.ok()) {
            return st;
          }
          ++row_count;
        }
        on_row_advanced();

        it->Next();
        if (!it->status().ok()) {
          on_cancelled();
          return it->status();
        }
      }

      on_batch_keys_collected();

      if (row_count == 0) {
        return SourceResult::FINISHED;
      }

      if (batch_pk_toast) {
        std::vector<std::string_view> raw_views;
        raw_views.reserve(pk_raw_rows.size());
        for (const std::string& row : pk_raw_rows) {
          raw_views.emplace_back(row);
        }
        if (Status st = DecodeLiveRowBatchToChunk(
                raw_views, *ctx.table, ctx.full_schema_types,
                ctx.projected_col_indices, chunk, ctx.toast_resolver,
                ctx.skip_detoast_columns);
            !st.ok()) {
          return st;
        }
      }

      chunk->SetCardinality(row_count);
    }

    if (exec_ctx != nullptr && exec_ctx->state.workload_budget != nullptr &&
        chunk->size() > 0) {
      exec_ctx->state.workload_budget->OnBatchCheckpoint(
          chunk->size(), /*spilled_now=*/false, budget_last_clock_ns,
          budget_chunk_counter);
    }

    if (scan_detail::ApplyRuntimeFiltersToChunk(
            active_rfs, chunk, rf_jsonb_scratch, out_rf_filtered_rows)) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }
}

}  // namespace rocksql::index_scan_detail
