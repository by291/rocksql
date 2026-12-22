// =============================================================================
// execution/operators/index_scan.cpp — Single-Worker MVCC Index Scan Execution
// =============================================================================
//
// Implements single-worker `PhysicalIndexScan` lifecycle, Batched Key Access
// (`BatchPointLookup`), serial point-lookup execution (`InitPointLookups`,
// `GetDataPointLookup`), and serial range-scan execution (`InitRangeScans`,
// `AdvanceToNextValidRange`, `GetDataRangeScan`).
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "columnar/columnar_manager.hpp"
#include "execution/operators/index_scan_internal.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "plan/plan_types.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

using index_scan_detail::BuildSortedPointKeys;
using index_scan_detail::DecodeCoveringIndexEntryToChunk;
using index_scan_detail::ExecuteMultiKeyPointBatch;
using index_scan_detail::ExecuteRangeScanBatch;
using index_scan_detail::FlushIndexScanProfile;
using index_scan_detail::IndexDecodeContext;
using index_scan_detail::SyncKeyVecReservation;

}  // namespace

PhysicalIndexScan::PhysicalIndexScan(
    std::shared_ptr<const TableCatalogEntry> table, PhysicalIndexScanSpec spec,
    std::vector<uint32_t> projected_col_indices, const Transaction* txn,
    const ExecContext* exec_ctx, std::vector<RuntimeFilterProbeSpec> rf_probes,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node, size_t max_batch_rows,
    bool preserve_order, std::optional<ScanReadOptions> read_opts_override,
    std::vector<uint8_t> skip_detoast_columns)
    : table_(std::move(table)),
      spec_(std::move(spec)),
      projected_col_indices_(std::move(projected_col_indices)),
      txn_(txn),
      exec_ctx_(exec_ctx),
      tracker_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                /*is_spillable=*/false)),
      keys_res_(&tracker_),
      rf_probes_(std::move(rf_probes)),
      telemetry_(telemetry),
      plan_node_(plan_node),
      max_batch_rows_(max_batch_rows),
      preserve_order_(preserve_order),
      read_opts_(read_opts_override.has_value()
                     ? *read_opts_override
                     : scan_detail::SelectScanReadOptions(
                           plan_node, /*is_parallel=*/false,
                           /*null_plan_is_cold=*/
                           !spec_.AllPointLookups() ||
                               spec_.ranges.size() >=
                                   static_cast<size_t>(
                                       scan_detail::kColdScanCacheBypassRows))),
      has_read_opts_override_(read_opts_override.has_value()),
      skip_detoast_columns_(std::move(skip_detoast_columns)) {
  if (table_ == nullptr) {
    return;
  }

  full_schema_types_.reserve(table_->columns.size());
  for (const ColumnDef& col : table_->columns) {
    full_schema_types_.push_back(col.type);
  }

  output_types_.reserve(projected_col_indices_.size());
  for (uint32_t col_idx : projected_col_indices_) {
    output_types_.push_back(ResolveProjectedColumnType(*table_, col_idx));
  }

  pk_types_.reserve(table_->pk_col_indices.size());
  for (uint32_t pk_col : table_->pk_col_indices) {
    if (pk_col < table_->columns.size()) {
      pk_types_.push_back(table_->columns[pk_col].type);
    }
  }

  if (spec_.index.has_value()) {
    const IndexCatalogEntry& idx = *spec_.index;
    idx_types_.reserve(idx.key_columns.size());
    idx_is_desc_.reserve(idx.key_columns.size());

    for (const IndexColumnDef& kc : idx.key_columns) {
      idx_types_.push_back(kc.KeyType(*table_));
      idx_is_desc_.push_back(kc.is_desc);
    }

    // Precompute direct `(idx_vals | pk_vals)` slot mapping for covering scans
    // so `GetData` extracts projected columns without base-table lookups.
    if (spec_.is_covering) {
      covering_slots_.reserve(projected_col_indices_.size());
      for (uint32_t col_idx : projected_col_indices_) {
        if (col_idx == kPartitionTableIdColIdx) {
          covering_slots_.push_back(
              CoveringSlot{false, 0, true, table_->table_id});
          continue;
        }
        bool found = false;
        for (size_t k = 0; k < idx.key_columns.size(); ++k) {
          if (!idx.key_columns[k].is_expression &&
              idx.key_columns[k].col_idx == col_idx) {
            covering_slots_.push_back(CoveringSlot{true, k});
            found = true;
            break;
          }
        }
        if (!found) {
          for (size_t p = 0; p < table_->pk_col_indices.size(); ++p) {
            if (table_->pk_col_indices[p] == col_idx) {
              covering_slots_.push_back(CoveringSlot{false, p});
              found = true;
              break;
            }
          }
        }
        if (!found) {
          covering_slots_valid_ = false;
          break;
        }
      }
    }
  }
}

PhysicalIndexScan::~PhysicalIndexScan() {
  Close();
}

void PhysicalIndexScan::Close() noexcept {
  iter_.reset();
  batch_pk_keys_.clear();
  std::vector<std::string>().swap(batch_pk_keys_);
  point_keys_.clear();
  std::vector<std::string>().swap(point_keys_);
  keys_res_.Reset();
  active_rfs_.clear();
  rf_resolved_ = false;
  rf_always_false_ = false;
  FlushIndexScanProfile(telemetry_, plan_node_, &perf_accum_,
                        /*local_rf_filtered_rows=*/nullptr, &toast_fetches_,
                        &toast_bytes_read_);
}

bool PhysicalIndexScan::IsSinglePointLookupSpec() const noexcept {
  // BKA probing batches a whole outer chunk against one unique full-key lookup
  // (preserving BKA even when Runtime Filters are attached by evaluating them
  // via non-slicing mask remapping inside `BatchPointLookup()`).
  if (table_ == nullptr) {
    return false;
  }

  if (spec_.ranges.size() != 1u) {
    return false;
  }

  const PhysicalIndexScanRange& rng = spec_.ranges[0];
  if (!rng.is_point_lookup || rng.range_low.has_value() ||
      rng.range_high.has_value() || rng.eq_prefix_exprs.empty()) {
    return false;
  }

  if (!spec_.index.has_value()) {
    // Hidden `_rowid` tables cannot be addressed by full PK equality in SQL.
    return !table_->has_hidden_rowid &&
           rng.eq_prefix_exprs.size() == table_->pk_col_indices.size();
  }

  return spec_.index->is_unique &&
         rng.eq_prefix_exprs.size() == spec_.index->key_columns.size();
}

Status PhysicalIndexScan::BatchPointLookup(
    std::span<const Vector> eq_key_vecs, size_t outer_count,
    DataChunk* out_inner_chunk, std::vector<uint32_t>* out_outer_to_inner_row,
    uint64_t* out_total_hits) {
  // 1. Validate all `GetData()` preconditions upfront so BKA inherits the
  //    exact same schema, snapshot, covering-slot, and capacity safety checks.
  if (table_ == nullptr || txn_ == nullptr || out_inner_chunk == nullptr ||
      out_outer_to_inner_row == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup called with null argument");
  }

  if (!IsSinglePointLookupSpec()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup requires a single-range full-key "
        "unique point lookup spec");
  }

  if (table_->IsTieredCold()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup cannot probe a cold tiered "
        "partition directly");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan::BatchPointLookup: projected column index out of "
          "bounds");
    }
  }

  if (out_inner_chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup: chunk column count mismatch");
  }

  if (spec_.is_covering &&
      (!spec_.index.has_value() || !covering_slots_valid_)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup: invalid covering index slot "
        "mapping");
  }

  const size_t key_arity = spec_.ranges[0].eq_prefix_exprs.size();
  if (eq_key_vecs.size() != key_arity) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup: key vector arity mismatch");
  }

  if (outer_count > out_inner_chunk->capacity()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::BatchPointLookup: outer_count exceeds "
        "out_inner_chunk capacity");
  }

  out_inner_chunk->Reset();
  out_outer_to_inner_row->assign(outer_count, kNoMatch);
  if (out_total_hits != nullptr) {
    *out_total_hits = 0;
  }

  if (outer_count == 0) {
    return Status::Ok();
  }

  // 1b. Resolve attached Runtime Filters lazily once per scan lifecycle. If
  //     any filter is proven `AlwaysFalse` (empty / all-NULL build side),
  //     short-circuit before issuing any RocksDB `MultiGet` lookups.
  if (!rf_probes_.empty() && !rf_resolved_) {
    rf_always_false_ = scan_detail::ResolveActiveRuntimeFilters(
        rf_probes_, output_types_.size(), exec_ctx_, &active_rfs_);
    rf_resolved_ = true;
  }
  if (rf_always_false_) {
    return Status::Ok();
  }

  // 2. Encode non-NULL outer probe keys and deduplicate identical logical keys
  //    so duplicate outer join keys share one RocksDB lookup and one decoded
  //    inner row inside `out_inner_chunk`.
  std::vector<std::string> unique_keys;
  unique_keys.reserve(outer_count);

  std::unordered_map<std::string, uint32_t> key_to_unique;
  key_to_unique.reserve(outer_count);

  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  std::vector<uint32_t> outer_to_unique(outer_count, kNoMatch);
  std::vector<Value> key_vals(key_arity);

  for (size_t r = 0; r < outer_count; ++r) {
    bool has_null = false;
    for (size_t k = 0; k < key_arity; ++k) {
      Value v = eq_key_vecs[k].GetValue(r);
      if (v.IsNull()) {
        has_null = true;
        break;
      }
      key_vals[k] = std::move(v);
    }
    if (has_null) {
      continue;
    }

    std::string encoded_key =
        !spec_.index.has_value()
            ? KeyCodec::EncodeTableLogicalKey(read_sid, key_vals)
            : KeyCodec::EncodeIndexSearchPrefix(read_sid, spec_.index->index_id,
                                                /*is_unique=*/true, key_vals,
                                                idx_is_desc_);

    auto [it, inserted] = key_to_unique.emplace(
        encoded_key, static_cast<uint32_t>(unique_keys.size()));
    if (inserted) {
      unique_keys.push_back(std::move(encoded_key));
    }
    outer_to_unique[r] = it->second;
  }

  if (unique_keys.empty()) {
    return Status::Ok();
  }

  ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);

  // 3. Issue a single sorted/deduplicated `Transaction::MultiGet` batch for all
  //    distinct probe keys via the unified multi-key decode kernel (preserving
  //    SSI SIRead locks, RYOW visibility, and exact `unique_to_inner` mapping).
  std::vector<std::string_view> unique_views;
  unique_views.reserve(unique_keys.size());
  for (const std::string& k : unique_keys) {
    unique_views.emplace_back(k);
  }

  const ScanReadOptions eff_read_opts =
      (!has_read_opts_override_ &&
       ((exec_ctx_ != nullptr && exec_ctx_->IsWorkloadDemoted()) ||
        unique_keys.size() >=
            static_cast<size_t>(scan_detail::kColdScanCacheBypassRows)))
          ? kOlapScanReadOptions
          : read_opts_;

  TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                  eff_read_opts);
  const IndexDecodeContext decode_ctx{
      table_.get(),
      spec_.index.has_value() ? &(*spec_.index) : nullptr,
      spec_.is_covering,
      projected_col_indices_,
      full_schema_types_,
      pk_types_,
      idx_types_,
      &idx_is_desc_,
      covering_slots_,
      txn_,
      eff_read_opts,
      &toast_resolver,
      skip_detoast_columns_,
  };

  std::vector<uint32_t> unique_to_inner;
  size_t inner_row_count = 0;
  Status batch_st = ExecuteMultiKeyPointBatch(
      decode_ctx, unique_views, out_inner_chunk, &inner_row_count,
      &batch_pk_keys_, telemetry_ != nullptr ? &perf_accum_ : nullptr,
      &unique_to_inner, &keys_res_, &point_keys_);
  toast_fetches_ += toast_resolver.toast_fetches();
  toast_bytes_read_ += toast_resolver.toast_bytes();
  if (!batch_st.ok()) {
    return batch_st;
  }

  out_inner_chunk->SetCardinality(inner_row_count);

  // 3b. Evaluate active Runtime Filters over `out_inner_chunk` WITHOUT slicing
  //     in-place so `unique_to_inner` / `out_outer_to_inner_row` indices stay
  //     1:1 aligned with `out_inner_chunk` and `inner_filter_passed_`.
  std::vector<uint8_t> inner_rf_passed;
  if (!active_rfs_.empty() && inner_row_count > 0) {
    SelectionVector rf_sel;
    uint32_t surviving_count = 0;
    scan_detail::RunRuntimeFilterCascadeMask(*out_inner_chunk, active_rfs_,
                                             &rf_sel, &surviving_count,
                                             &rf_jsonb_scratch_);
    inner_rf_passed.assign(inner_row_count, 0u);
    for (uint32_t i = 0; i < surviving_count; ++i) {
      const uint32_t idx = rf_sel.indices[i];
      if (idx < inner_row_count) {
        inner_rf_passed[idx] = 1u;
      }
    }
  }

  // 4. Map every outer row to its deduplicated inner row slot and compute the
  //    exact pre-dedup hit count for `EXPLAIN ANALYZE` `actual_rows` parity,
  //    remapping any RF-rejected inner row to `kNoMatch`.
  uint64_t total_hits = 0;
  uint64_t rf_filtered_hits = 0;
  for (size_t r = 0; r < outer_count; ++r) {
    const uint32_t u = outer_to_unique[r];
    if (u == kNoMatch) {
      continue;
    }
    const uint32_t inner_row = unique_to_inner[u];
    if (inner_row != kNoMatch) {
      if (!inner_rf_passed.empty() && inner_rf_passed[inner_row] == 0u) {
        (*out_outer_to_inner_row)[r] = kNoMatch;
        ++rf_filtered_hits;
        continue;
      }
      (*out_outer_to_inner_row)[r] = inner_row;
      ++total_hits;
    }
  }

  if (rf_filtered_hits > 0 && telemetry_ != nullptr && plan_node_ != nullptr) {
    telemetry_->AddRfFilteredRows(plan_node_, rf_filtered_hits);
  }

  if (out_total_hits != nullptr) {
    *out_total_hits = total_hits;
  }

  if (exec_ctx_ != nullptr && exec_ctx_->state.workload_budget != nullptr &&
      outer_count > 0) {
    exec_ctx_->state.workload_budget->OnBatchCheckpoint(
        outer_count, /*spilled_now=*/false, &budget_last_clock_ns_,
        &budget_chunk_counter_);
  }
  return Status::Ok();
}

void PhysicalIndexScan::ResetForResolvedRanges(
    std::vector<ResolvedRange> ranges) noexcept {
  iter_.reset();
  point_keys_.clear();
  point_cursor_ = 0;
  batch_pk_keys_.clear();
  (void)SyncKeyVecReservation(point_keys_, batch_pk_keys_, &keys_res_);
  scan_ranges_.clear();
  range_cursor_ = 0;
  active_rfs_.clear();
  rf_resolved_ = false;
  rf_always_false_ = false;
  initialized_ = false;
  resolved_ranges_ = std::move(ranges);
  bounds_evaluated_ = true;
}

bool PhysicalIndexScan::AllResolvedPointLookups() const noexcept {
  if (resolved_ranges_.empty()) {
    return false;
  }
  for (const ResolvedRange& rng : resolved_ranges_) {
    if (!rng.is_point_lookup) {
      return false;
    }
  }
  return true;
}

Result<SourceResult> PhysicalIndexScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::GetData called with null chunk, table, or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx != kPartitionTableIdColIdx &&
        col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: projected column index out of bounds");
    }
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::GetData: chunk column count mismatch");
  }

  if (spec_.is_covering &&
      (!spec_.index.has_value() || !covering_slots_valid_)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: invalid covering index slot mapping");
  }

  chunk->Reset();

  // Evaluate bound expressions (which may execute nested scalar `InitPlan`
  // subqueries) strictly BEFORE opening `ScopedRocksPerfGuard` so inner
  // subquery RocksDB stats are never double-counted into this `IndexScan`.
  if (Status st = EnsureBoundsEvaluated(); !st.ok()) {
    return st;
  }

  if (resolved_ranges_.empty()) {
    return SourceResult::FINISHED;
  }

  ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);

  if (AllResolvedPointLookups()) {
    while (true) {
      chunk->Reset();
      auto res = GetDataPointLookup(chunk);
      if (!res.ok() || res.value() == SourceResult::FINISHED) {
        return res;
      }
      if (FilterOutputChunkByRuntimeFilters(chunk)) {
        return SourceResult::HAVE_MORE_OUTPUT;
      }
    }
  }
  return GetDataRangeScan(chunk);
}

Status PhysicalIndexScan::InitPointLookups() {
  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  if (Status st = BuildSortedPointKeys(
          *table_, read_sid, spec_, idx_is_desc_, resolved_ranges_,
          spec_.scan_direction == ScanDirection::BACKWARD, &point_keys_,
          &keys_res_, &batch_pk_keys_);
      !st.ok()) {
    return st;
  }
  point_cursor_ = 0;
  return Status::Ok();
}

Result<SourceResult> PhysicalIndexScan::GetDataPointLookup(DataChunk* chunk) {
  if (!initialized_) {
    if (Status st = InitPointLookups(); !st.ok()) {
      return st;
    }
    initialized_ = true;
  }

  size_t batch_cap = (max_batch_rows_ > 0)
                         ? std::min(max_batch_rows_, kStandardVectorSize)
                         : kStandardVectorSize;
  if (chunk->capacity() > 0) {
    batch_cap = std::min(batch_cap, chunk->capacity());
  }
  size_t row_count = 0;

  const ScanReadOptions eff_read_opts =
      (!has_read_opts_override_ &&
       ((exec_ctx_ != nullptr && exec_ctx_->IsWorkloadDemoted()) ||
        point_keys_.size() >=
            static_cast<size_t>(scan_detail::kColdScanCacheBypassRows)))
          ? kOlapScanReadOptions
          : read_opts_;

  // Fetch up to `batch_cap - row_count` point keys per round. Single-key OLTP
  // point lookups (`slice_len == 1`) invoke `Transaction::Get()` directly to
  // bypass `MultiGet` vector/sort allocations; multi-key `IN (...)` / `OR`
  // lookups batch via `Transaction::MultiGet` while strictly preserving
  // `point_keys_` order (`ASC` or `DESC`).
  while (row_count < batch_cap && point_cursor_ < point_keys_.size()) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const size_t slice_len =
        std::min(batch_cap - row_count, point_keys_.size() - point_cursor_);
    const size_t slice_start = point_cursor_;
    point_cursor_ += slice_len;

    // Cold tiered PK point-lookup path (`PointPlanner` point `UPDATE`/`DELETE`
    // and single/multi-PK equality): probe `S_patch` + RYOW + cold `.pax`
    // segments via `ColumnarManager::LookupColdRowByPk()`.
    if (!spec_.index.has_value() && table_->IsTieredCold()) {
      if (exec_ctx_ == nullptr ||
          exec_ctx_->services.columnar_manager == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan: ColumnarManager unavailable for cold tiered "
            "partition");
      }

      std::vector<uint32_t> lookup_cols;
      lookup_cols.reserve(projected_col_indices_.size());
      for (uint32_t col_idx : projected_col_indices_) {
        if (col_idx != kPartitionTableIdColIdx) {
          lookup_cols.push_back(col_idx);
        }
      }

      for (size_t i = 0; i < slice_len; ++i) {
        const std::string_view lk = point_keys_[slice_start + i];
        if (lk.size() < 6) {
          continue;
        }
        auto cold_res = exec_ctx_->services.columnar_manager->LookupColdRowByPk(
            *table_, txn_, txn_->read_ts(), lk.substr(6), lookup_cols,
            /*include_statement=*/false, eff_read_opts);
        if (!cold_res.ok()) {
          return cold_res.status();
        }
        if (cold_res.value().status == ColdPkLookupStatus::NOT_FOUND ||
            cold_res.value().status ==
                ColdPkLookupStatus::TOMBSTONED_IN_PATCH) {
          continue;
        }

        const auto& vals = cold_res.value().decoded_needed;
        size_t val_pos = 0;
        for (size_t out_c = 0; out_c < projected_col_indices_.size(); ++out_c) {
          if (projected_col_indices_[out_c] == kPartitionTableIdColIdx) {
            chunk->data(out_c).SetValue(
                row_count,
                Value::MakeInt4(static_cast<int32_t>(table_->table_id)));
          } else {
            chunk->data(out_c).SetValue(row_count, vals[val_pos++]);
          }
        }
        ++row_count;
      }
      continue;
    }

    // 1-key fast path: direct `Transaction::Get()` with zero intermediate
    // `key_views` / `MultiGet` result vectors or key sorting.
    if (slice_len == 1) {
      const std::string_view lk = point_keys_[slice_start];
      TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                      eff_read_opts);

      if (!spec_.index.has_value()) {
        auto row_res = txn_->Get(lk, eff_read_opts);
        if (!row_res.ok()) {
          return row_res.status();
        }
        if (row_res.value().has_value()) {
          Status st = DecodeLiveRowToChunk(
              *row_res.value(), *table_, full_schema_types_,
              projected_col_indices_, chunk, row_count, &toast_resolver,
              skip_detoast_columns_);
          toast_fetches_ += toast_resolver.toast_fetches();
          toast_bytes_read_ += toast_resolver.toast_bytes();
          if (!st.ok()) {
            return st;
          }
          ++row_count;
        }
        continue;
      }

      auto idx_res = txn_->Get(lk, eff_read_opts);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      if (!idx_res.value().has_value()) {
        continue;
      }

      if (spec_.is_covering) {
        if (projected_col_indices_.empty()) {
          ++row_count;
          continue;
        }

        if (Status st = DecodeCoveringIndexEntryToChunk(
                lk, *idx_res.value(), /*is_unique=*/true, idx_types_,
                idx_is_desc_, pk_types_, covering_slots_, chunk, row_count);
            !st.ok()) {
          return st;
        }
        ++row_count;
        continue;
      }

      const uint32_t read_sid =
          table_->effective_storage_id_for_read_ts(txn_->read_ts());
      std::string pk_key;
      if (Status st = KeyCodec::BuildTableLogicalKeyFromIndexEntry(
              read_sid, lk, *idx_res.value(), /*is_unique=*/true, idx_types_,
              idx_is_desc_, pk_types_, &pk_key);
          !st.ok()) {
        return st;
      }
      auto base_res = txn_->Get(pk_key, eff_read_opts);
      if (!base_res.ok()) {
        return base_res.status();
      }
      if (!base_res.value().has_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan: secondary index entry references missing table "
            "row");
      }

      Status st =
          DecodeLiveRowToChunk(*base_res.value(), *table_, full_schema_types_,
                               projected_col_indices_, chunk, row_count,
                               &toast_resolver, skip_detoast_columns_);
      toast_fetches_ += toast_resolver.toast_fetches();
      toast_bytes_read_ += toast_resolver.toast_bytes();
      if (!st.ok()) {
        return st;
      }
      ++row_count;
      continue;
    }

    std::vector<std::string_view> key_views;
    key_views.reserve(slice_len);
    for (size_t i = 0; i < slice_len; ++i) {
      key_views.emplace_back(point_keys_[slice_start + i]);
    }

    TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                    eff_read_opts);
    const IndexDecodeContext decode_ctx{
        table_.get(),
        spec_.index.has_value() ? &(*spec_.index) : nullptr,
        spec_.is_covering,
        projected_col_indices_,
        full_schema_types_,
        pk_types_,
        idx_types_,
        &idx_is_desc_,
        covering_slots_,
        txn_,
        eff_read_opts,
        &toast_resolver,
        skip_detoast_columns_,
    };
    Status batch_st = ExecuteMultiKeyPointBatch(
        decode_ctx, key_views, chunk, &row_count, &batch_pk_keys_,
        telemetry_ != nullptr ? &perf_accum_ : nullptr,
        /*out_key_to_output_row=*/nullptr, &keys_res_, &point_keys_);
    toast_fetches_ += toast_resolver.toast_fetches();
    toast_bytes_read_ += toast_resolver.toast_bytes();
    if (!batch_st.ok()) {
      return batch_st;
    }
  }

  if (row_count == 0) {
    return SourceResult::FINISHED;
  }

  if (exec_ctx_ != nullptr && exec_ctx_->state.workload_budget != nullptr) {
    exec_ctx_->state.workload_budget->OnBatchCheckpoint(
        row_count, /*spilled_now=*/false, &budget_last_clock_ns_,
        &budget_chunk_counter_);
  }

  chunk->SetCardinality(row_count);
  return SourceResult::HAVE_MORE_OUTPUT;
}

Status PhysicalIndexScan::InitRangeScans() {
  if (table_->IsTieredCold()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::InitRangeScans cannot scan a cold tiered "
        "partition directly");
  }

  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  if (Status st = BuildCoalescedScanRanges(*table_, spec_, resolved_ranges_,
                                           &scan_ranges_, read_sid);
      !st.ok()) {
    return st;
  }
  range_cursor_ = 0;
  return Status::Ok();
}

Status PhysicalIndexScan::AdvanceToNextValidRange() {
  iter_.reset();

  if (!has_read_opts_override_ && exec_ctx_ != nullptr &&
      exec_ctx_->IsWorkloadDemoted()) {
    read_opts_ = kOlapScanReadOptions;
  }

  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  while (range_cursor_ < scan_ranges_.size()) {
    const ScanRange& rng = scan_ranges_[range_cursor_++];
    iter_ = txn_->ScanRange(rng.start_key, rng.end_key, spec_.scan_direction,
                            read_opts_, activity);
    if (!iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan failed to open MVCC range iterator");
    }
    if (!iter_->status().ok()) {
      return iter_->status();
    }
    if (iter_->Valid()) {
      return Status::Ok();
    }
  }

  iter_.reset();
  return Status::Ok();
}

Result<SourceResult> PhysicalIndexScan::GetDataRangeScan(DataChunk* chunk) {
  if (!initialized_) {
    if (Status st = InitRangeScans(); !st.ok()) {
      return st;
    }
    initialized_ = true;
  }

  if (iter_ != nullptr && !iter_->status().ok()) {
    return iter_->status();
  }

  size_t batch_cap = (max_batch_rows_ > 0)
                         ? std::min(max_batch_rows_, kStandardVectorSize)
                         : kStandardVectorSize;
  if (chunk->capacity() > 0) {
    batch_cap = std::min(batch_cap, chunk->capacity());
  }

  TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                  read_opts_);
  const IndexDecodeContext decode_ctx{
      table_.get(),
      spec_.index.has_value() ? &(*spec_.index) : nullptr,
      spec_.is_covering,
      projected_col_indices_,
      full_schema_types_,
      pk_types_,
      idx_types_,
      &idx_is_desc_,
      covering_slots_,
      txn_,
      read_opts_,
      &toast_resolver,
      skip_detoast_columns_,
  };

  uint64_t batch_rf_filtered = 0;
  auto ensure_valid_iter = [&]() -> Result<TxnIterator*> {
    // Dynamic cache-bypass switch: if runtime demotion tripped mid-range while
    // scanning forward with `fill_cache == true`, reopen from the next unread
    // key with `kOlapScanReadOptions` (`fill_cache = false`).
    if (!has_read_opts_override_ && read_opts_.fill_cache &&
        exec_ctx_ != nullptr && exec_ctx_->IsWorkloadDemoted() &&
        spec_.scan_direction == ScanDirection::FORWARD && iter_ != nullptr &&
        iter_->Valid() && range_cursor_ > 0 &&
        range_cursor_ <= scan_ranges_.size()) {
      std::string resume_key(iter_->LogicalKey());
      read_opts_ = kOlapScanReadOptions;
      iter_ = txn_->ScanRangeNoSsi(
          resume_key, scan_ranges_[range_cursor_ - 1].end_key,
          ScanDirection::FORWARD, read_opts_, exec_ctx_->services.activity);
      if (!iter_) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan failed to reopen demoted MVCC range iterator");
      }
      if (!iter_->status().ok()) {
        return iter_->status();
      }
    }

    if (iter_ == nullptr || !iter_->Valid()) {
      if (Status st = AdvanceToNextValidRange(); !st.ok()) {
        return st;
      }
    }
    return (iter_ != nullptr && iter_->Valid()) ? iter_.get() : nullptr;
  };
  auto noop_hook = []() noexcept {
  };
  auto on_cancelled = [&]() noexcept {
    iter_.reset();
  };

  auto res = ExecuteRangeScanBatch(
      decode_ctx, batch_cap, active_rfs_, exec_ctx_, chunk, &batch_pk_keys_,
      &rf_jsonb_scratch_, telemetry_ != nullptr ? &perf_accum_ : nullptr,
      &batch_rf_filtered, ensure_valid_iter, noop_hook, noop_hook, on_cancelled,
      &keys_res_, &point_keys_, &budget_last_clock_ns_, &budget_chunk_counter_);

  toast_fetches_ += toast_resolver.toast_fetches();
  toast_bytes_read_ += toast_resolver.toast_bytes();
  if (batch_rf_filtered > 0 && telemetry_ != nullptr && plan_node_ != nullptr) {
    telemetry_->AddRfFilteredRows(plan_node_, batch_rf_filtered);
  }
  return res;
}

}  // namespace rocksql
