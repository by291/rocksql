// =============================================================================
// execution/operators/multi_index_scan.cpp — Multi-Index PK-RID Merge Scan
// =============================================================================
//
// Implements `PhysicalMultiIndexScan` combining `2..8` MVCC-visible index
// branches (`PK` or secondary/unique) without premature base-table `Get()`
// calls:
//   - Phase 1: Evaluates each branch via shared `PhysicalIndexScan::
//     EvaluateSpecRanges` + `BuildCoalescedScanRanges`, scans index entries
//     under `txn_->ScanRange` (recording SSI SIRead locks), and collects
//     encoded Primary Key byte keys governed by `MemoryTracker::TryReserve`.
//     * `BITMAP_AND` 0-range short-circuit: immediately returns 0 rows if any
//       branch evaluates to 0 ranges (e.g., `$1 = NULL` or inverted bounds).
//     * `BITMAP_AND` 0-PK short-circuit: after running `ScanRange` (recording
//       SSI lock), stops immediately if a branch yields 0 PKs.
//     * `work_mem` fallback: on `TryReserve` failure, immediately frees all PK
//       vectors, switches to `fallback_seq_scan_ = true`, streams base table
//       rows into full-width `fallback_scratch_`, evaluates `fallback_predicate_`
//       via `ExpressionExecutor::Select`, and projects `projected_col_indices_`.
//   - Phase 2: Combines PK byte keys via sorted deduplicated union
//     (`BITMAP_OR`) or smallest-first sorted `std::set_intersection`
//     (`BITMAP_AND`).
//   - Phase 3: Fetches surviving PKs in clustered ascending key order via
//     `txn_->Get(pk_key)` (or skips `txn_->Get` on the zero-col `COUNT(*)`
//     fast path when `projected_col_indices_.empty() && active_rfs_.empty()`).
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 1024;

[[nodiscard]] uint64_t PkKeyTrackedBytes(const std::string& pk_key) noexcept {
  return static_cast<uint64_t>(sizeof(std::string) + pk_key.capacity());
}

}  // namespace

PhysicalMultiIndexScan::PhysicalMultiIndexScan(
    std::shared_ptr<const TableCatalogEntry> table,
    MultiIndexCombineOp combine_op, std::vector<IndexScanSpec> branches,
    std::vector<uint32_t> projected_col_indices,
    std::unique_ptr<BoundExpr> fallback_predicate, const Transaction* txn,
    const ExecContext* exec_ctx, std::vector<RuntimeFilterProbeSpec> rf_probes,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : tracker_((exec_ctx != nullptr) ? exec_ctx->services.memory_manager : nullptr,
               (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                     : kDefaultWorkMemBytes,
               ExecMemoryClass(exec_ctx)),
      table_(std::move(table)),
      combine_op_(combine_op),
      branches_(std::move(branches)),
      projected_col_indices_(std::move(projected_col_indices)),
      fallback_predicate_(std::move(fallback_predicate)),
      fallback_exec_(exec_ctx),
      txn_(txn),
      exec_ctx_(exec_ctx),
      rf_probes_(std::move(rf_probes)),
      telemetry_(telemetry),
      plan_node_(plan_node) {
  if (fallback_predicate_ != nullptr) {
    fallback_exec_.AddExpression(*fallback_predicate_);
  }

  if (table_ == nullptr) {
    return;
  }

  full_schema_types_.reserve(table_->columns.size());
  full_col_indices_.reserve(table_->columns.size());
  for (uint32_t c = 0; c < static_cast<uint32_t>(table_->columns.size()); ++c) {
    full_schema_types_.push_back(table_->columns[c].type);
    full_col_indices_.push_back(c);
  }

  output_types_.reserve(projected_col_indices_.size());
  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx < table_->columns.size()) {
      output_types_.push_back(table_->columns[col_idx].type);
    } else {
      output_types_.push_back(LogicalType{TypeId::INVALID});
    }
  }

  pk_types_.reserve(table_->pk_col_indices.size());
  for (uint32_t pk_col : table_->pk_col_indices) {
    if (pk_col < table_->columns.size()) {
      pk_types_.push_back(table_->columns[pk_col].type);
    }
  }
}

PhysicalMultiIndexScan::~PhysicalMultiIndexScan() { Close(); }

void PhysicalMultiIndexScan::ReleasePkMemory() noexcept {
  merged_pk_keys_.clear();
  std::vector<std::string>().swap(merged_pk_keys_);
  pk_cursor_ = 0;
  if (tracked_pk_bytes_ > 0) {
    tracker_.Release(tracked_pk_bytes_);
    tracked_pk_bytes_ = 0;
  }
}

void PhysicalMultiIndexScan::ReportTelemetry() noexcept {
  if (telemetry_reported_ || telemetry_ == nullptr || plan_node_ == nullptr) {
    return;
  }
  const uint64_t peak = tracker_.peak_bytes();
  if (peak > 0) {
    telemetry_->RecordMemoryStats(plan_node_, peak, /*spilled_bytes=*/0,
                                  /*spill_runs=*/0);
  }
  telemetry_reported_ = true;
}

void PhysicalMultiIndexScan::Close() noexcept {
  fallback_iter_.reset();
  ReleasePkMemory();
  ReportTelemetry();

  if (telemetry_ != nullptr && plan_node_ != nullptr && perf_accum_.HasAny()) {
    telemetry_->AddProfileStats(
        plan_node_, perf_accum_.io_wait_ms, /*lock_wait_ms=*/0.0,
        perf_accum_.multiget_calls, perf_accum_.multiget_keys,
        perf_accum_.block_cache_hits, perf_accum_.block_cache_misses,
        perf_accum_.storage_bytes_read);
    perf_accum_.Reset();
  }
}

Status PhysicalMultiIndexScan::EnterSeqScanFallback() {
  ReleasePkMemory();
  fallback_seq_scan_ = true;
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalMultiIndexScan fallback missing table/txn");
  }
  const std::string start_key = KeyCodec::EncodeTablePrefix(table_->table_id);
  const std::string end_key = KeyCodec::PrefixUpperBound(start_key);
  {
    ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);
    fallback_iter_ = txn_->ScanRange(start_key, end_key, ScanDirection::FORWARD,
                                     kOlapScanReadOptions);
  }
  if (!fallback_iter_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalMultiIndexScan failed to open fallback SeqScan iterator");
  }
  if (!fallback_iter_->status().ok()) {
    return fallback_iter_->status();
  }
  initialized_ = true;
  return Status::Ok();
}

Status PhysicalMultiIndexScan::InitializeAndCollectPks() {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalMultiIndexScan missing table or txn");
  }

  // Activate Runtime Filters and check for `IsAlwaysFalse()` short-circuit.
  active_rfs_.clear();
  if (!rf_probes_.empty() && exec_ctx_ != nullptr &&
      exec_ctx_->config.enable_runtime_filter &&
      exec_ctx_->state.runtime_filters != nullptr) {
    for (const RuntimeFilterProbeSpec& spec : rf_probes_) {
      if (spec.IsComposite()) {
        bool valid = true;
        for (uint32_t pcol : spec.probe_col_indices) {
          if (pcol >= output_types_.size()) {
            valid = false;
            break;
          }
        }
        if (!valid) {
          continue;
        }
      } else if (spec.probe_col_idx >= output_types_.size()) {
        continue;
      }
      auto state = exec_ctx_->state.runtime_filters->Find(spec.filter_id);
      if (state == nullptr || !state->published) {
        continue;
      }
      if (state->IsAlwaysFalse()) {
        initialized_ = true;
        return Status::Ok();
      }
      active_rfs_.push_back(ActiveRuntimeFilter{
          std::move(state), spec.probe_col_idx, spec.table_col_idx,
          spec.probe_col_indices, spec.table_col_indices});
    }
  }

  if (branches_.empty()) {
    initialized_ = true;
    return Status::Ok();
  }

  // Evaluate bounds and build coalesced RocksDB ranges for every branch FIRST
  // so `BITMAP_AND` short-circuits immediately with 0 scans if any branch
  // resolves to 0 ranges (e.g., `$1 = NULL` or inverted bounds).
  std::vector<std::vector<PhysicalIndexScan::ScanRange>> all_branch_ranges;
  all_branch_ranges.reserve(branches_.size());
  for (const IndexScanSpec& spec : branches_) {
    std::vector<PhysicalIndexScan::ResolvedRange> resolved;
    if (Status st =
            PhysicalIndexScan::EvaluateSpecRanges(spec, exec_ctx_, &resolved);
        !st.ok()) {
      return st;
    }
    std::vector<PhysicalIndexScan::ScanRange> scan_ranges;
    if (Status st = PhysicalIndexScan::BuildCoalescedScanRanges(
            *table_, spec, resolved, &scan_ranges);
        !st.ok()) {
      return st;
    }
    if (combine_op_ == MultiIndexCombineOp::BITMAP_AND && scan_ranges.empty()) {
      initialized_ = true;
      return Status::Ok();
    }
    all_branch_ranges.push_back(std::move(scan_ranges));
  }

  const bool can_fallback = (fallback_predicate_ != nullptr);
  std::vector<std::vector<std::string>> branch_pks(branches_.size());
  uint64_t temp_tracked_bytes = 0;

  auto release_temp = [&]() noexcept {
    branch_pks.clear();
    if (temp_tracked_bytes > 0) {
      tracker_.Release(temp_tracked_bytes);
      temp_tracked_bytes = 0;
    }
  };

  size_t total_scanned = 0;

  // Scope `ScopedRocksPerfGuard` strictly AFTER `EvaluateSpecRanges` above so
  // nested scalar `InitPlan` subqueries inside branch bounds are never
  // double-counted into this `MultiIndexScan`.
  {
    ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);
    for (size_t b = 0; b < branches_.size(); ++b) {
      const IndexScanSpec& spec = branches_[b];
      const auto& scan_ranges = all_branch_ranges[b];

      std::vector<LogicalType> idx_types;
      std::vector<bool> idx_is_desc;
      if (spec.index.has_value()) {
        idx_types.reserve(spec.index->key_columns.size());
        idx_is_desc.reserve(spec.index->key_columns.size());
        for (const IndexColumnDef& kc : spec.index->key_columns) {
          idx_types.push_back(table_->columns[kc.col_idx].type);
          idx_is_desc.push_back(kc.is_desc);
        }
      }

      for (const PhysicalIndexScan::ScanRange& rng : scan_ranges) {
        auto iter = txn_->ScanRange(rng.start_key, rng.end_key,
                                    ScanDirection::FORWARD);
        if (!iter) {
          release_temp();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalMultiIndexScan failed to open MVCC branch iterator");
        }
        if (!iter->status().ok()) {
          Status err = iter->status();
          release_temp();
          return err;
        }

        while (iter->Valid()) {
          if ((total_scanned++ % kCancelCheckStride) == 0 &&
              exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              release_temp();
              return st;
            }
          }

          std::string pk_key;
          if (!spec.index.has_value()) {
            pk_key = std::string(iter->LogicalKey());
          } else {
            auto decoded = KeyCodec::DecodeIndexEntry(
                iter->LogicalKey(), iter->Value(), spec.index->is_unique,
                idx_types, idx_is_desc, pk_types_);
            if (!decoded.ok()) {
              Status err = decoded.status();
              release_temp();
              return err;
            }
            pk_key = KeyCodec::EncodeTableLogicalKey(table_->table_id,
                                                     decoded.value().pk_vals);
          }

          const uint64_t need_bytes = PkKeyTrackedBytes(pk_key);
          if (!tracker_.TryReserve(need_bytes)) {
            if (can_fallback) {
              release_temp();
              return EnterSeqScanFallback();
            }
            tracker_.Reserve(need_bytes);
          }
          temp_tracked_bytes += need_bytes;
          branch_pks[b].push_back(std::move(pk_key));

          iter->Next();
          if (!iter->status().ok()) {
            Status err = iter->status();
            release_temp();
            return err;
          }
        }
      }

      // For `BITMAP_AND`, if this branch yielded 0 PKs (its `ScanRange` already
      // recorded any required SSI SIRead lock!), short-circuit to 0 rows now.
      if (combine_op_ == MultiIndexCombineOp::BITMAP_AND &&
          branch_pks[b].empty()) {
        release_temp();
        initialized_ = true;
        return Status::Ok();
      }
    }
  }

  // Phase 2: Combine per-branch PK sets into sorted deduplicated
  // `merged_pk_keys_` (ascending MemComparable PK byte order).
  if (combine_op_ == MultiIndexCombineOp::BITMAP_OR) {
    size_t total_count = 0;
    for (const auto& v : branch_pks) {
      total_count += v.size();
    }
    merged_pk_keys_.reserve(total_count);
    for (auto& v : branch_pks) {
      for (auto& pk : v) {
        merged_pk_keys_.push_back(std::move(pk));
      }
      v.clear();
    }
    std::sort(merged_pk_keys_.begin(), merged_pk_keys_.end());
    merged_pk_keys_.erase(
        std::unique(merged_pk_keys_.begin(), merged_pk_keys_.end()),
        merged_pk_keys_.end());
  } else {
    // `BITMAP_AND`: sort + dedup each branch, then intersect smallest-first.
    for (auto& v : branch_pks) {
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    std::vector<size_t> order(branch_pks.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return branch_pks[a].size() < branch_pks[b].size();
    });

    std::vector<std::string> acc = std::move(branch_pks[order[0]]);
    std::vector<std::string> next;
    for (size_t i = 1; i < order.size() && !acc.empty(); ++i) {
      const auto& rhs = branch_pks[order[i]];
      next.clear();
      next.reserve(std::min(acc.size(), rhs.size()));
      std::set_intersection(acc.begin(), acc.end(), rhs.begin(), rhs.end(),
                            std::back_inserter(next));
      acc.swap(next);
    }
    merged_pk_keys_ = std::move(acc);
  }

  // Re-baseline tracked memory strictly to surviving `merged_pk_keys_`.
  uint64_t final_bytes = 0;
  for (const std::string& pk : merged_pk_keys_) {
    final_bytes += PkKeyTrackedBytes(pk);
  }
  if (temp_tracked_bytes > final_bytes) {
    tracker_.Release(temp_tracked_bytes - final_bytes);
  } else if (final_bytes > temp_tracked_bytes) {
    tracker_.Reserve(final_bytes - temp_tracked_bytes);
  }
  tracked_pk_bytes_ = final_bytes;
  pk_cursor_ = 0;
  initialized_ = true;
  return Status::Ok();
}

bool PhysicalMultiIndexScan::FilterOutputChunkByRuntimeFilters(
    DataChunk* chunk) {
  if (active_rfs_.empty() || chunk->size() == 0) {
    return chunk->size() > 0;
  }

  const size_t row_count = chunk->size();
  SelectionVector sel_a;
  SelectionVector sel_b;
  const SelectionVector* cur_sel = nullptr;
  size_t cur_count = row_count;
  bool use_b = false;

  for (const ActiveRuntimeFilter& rf : active_rfs_) {
    SelectionVector* dst = use_b ? &sel_b : &sel_a;
    if (rf.IsComposite()) {
      cur_count = rf.state->FilterChunkComposite(
          *chunk, rf.probe_col_indices, cur_sel, cur_count, dst,
          &rf_jsonb_scratch_);
    } else {
      cur_count = rf.state->FilterChunk(*chunk, rf.probe_col_idx, cur_sel,
                                        cur_count, dst, &rf_jsonb_scratch_);
    }
    cur_sel = dst;
    use_b = !use_b;
    if (cur_count == 0) {
      break;
    }
  }

  const uint64_t filtered_out = static_cast<uint64_t>(row_count - cur_count);
  if (filtered_out > 0 && telemetry_ != nullptr && plan_node_ != nullptr) {
    telemetry_->AddRfFilteredRows(plan_node_, filtered_out);
  }

  if (cur_count == 0) {
    chunk->Reset();
    return false;
  }
  if (cur_count < row_count && cur_sel != nullptr) {
    chunk->Slice(*cur_sel, cur_count);
  }
  return true;
}

Result<SourceResult> PhysicalMultiIndexScan::GetDataFallbackSeqScan(
    DataChunk* chunk) {
  if (!fallback_scratch_init_) {
    fallback_scratch_.Initialize(full_schema_types_, kStandardVectorSize);
    fallback_scratch_init_ = true;
  }

  while (fallback_iter_ != nullptr && fallback_iter_->Valid()) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        Close();
        return st;
      }
    }

    fallback_scratch_.Reset();
    size_t raw_rows = 0;
    Status iter_err = Status::Ok();
    {
      ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);
      while (raw_rows < kStandardVectorSize && fallback_iter_->Valid()) {
        if (Status st = DecodeLiveRowToChunk(
                fallback_iter_->Value(), *table_, full_schema_types_,
                full_col_indices_, &fallback_scratch_, raw_rows);
            !st.ok()) {
          iter_err = std::move(st);
          break;
        }
        ++raw_rows;
        fallback_iter_->Next();
        if (!fallback_iter_->status().ok()) {
          iter_err = fallback_iter_->status();
          break;
        }
      }
    }
    if (!iter_err.ok()) {
      Close();
      return iter_err;
    }

    if (raw_rows == 0) {
      break;
    }
    fallback_scratch_.SetCardinality(raw_rows);

    if (fallback_predicate_ == nullptr ||
        fallback_exec_.expression_count() != 1) {
      Close();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalMultiIndexScan fallback missing predicate");
    }

    auto sel_res = fallback_exec_.Select(fallback_scratch_, &fallback_sel_);
    if (!sel_res.ok()) {
      Close();
      return sel_res.status();
    }
    const size_t matched = sel_res.value();
    if (matched == 0) {
      continue;
    }

    chunk->Reset();
    if (!projected_col_indices_.empty()) {
      for (size_t out_c = 0; out_c < projected_col_indices_.size(); ++out_c) {
        const uint32_t src_c = projected_col_indices_[out_c];
        const Vector& src_vec = fallback_scratch_.data(src_c);
        Vector& dst_vec = chunk->data(out_c);
        for (size_t i = 0; i < matched; ++i) {
          dst_vec.SetValue(i, src_vec.GetValue(fallback_sel_.indices[i]));
        }
      }
    }
    chunk->SetCardinality(matched);

    if (FilterOutputChunkByRuntimeFilters(chunk)) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }

  Close();
  return SourceResult::FINISHED;
}

Result<SourceResult> PhysicalMultiIndexScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalMultiIndexScan::GetData called with null chunk, table, or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalMultiIndexScan: projected column index out of bounds");
    }
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalMultiIndexScan::GetData: chunk column count mismatch");
  }

  chunk->Reset();

  if (!initialized_) {
    if (Status st = InitializeAndCollectPks(); !st.ok()) {
      Close();
      return st;
    }
  }

  if (fallback_seq_scan_) {
    return GetDataFallbackSeqScan(chunk);
  }

  while (pk_cursor_ < merged_pk_keys_.size()) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        Close();
        return st;
      }
    }

    chunk->Reset();
    const size_t batch_len =
        std::min(kStandardVectorSize, merged_pk_keys_.size() - pk_cursor_);
    const size_t batch_start = pk_cursor_;
    pk_cursor_ += batch_len;

    const bool zero_col_fast =
        projected_col_indices_.empty() && active_rfs_.empty();

    if (!zero_col_fast) {
      // Fetch all surviving PKs in this batch via ONE sorted `MultiGet` call
      // (`merged_pk_keys_` is already monotonically sorted ascending).
      std::vector<std::string_view> pk_views;
      pk_views.reserve(batch_len);
      for (size_t i = 0; i < batch_len; ++i) {
        pk_views.emplace_back(merged_pk_keys_[batch_start + i]);
      }

      Result<std::vector<std::optional<std::string>>> rows_res =
          Status::Ok();
      {
        ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);
        if (telemetry_ != nullptr) {
          perf_accum_.RecordMultiGet(pk_views.size());
        }
        rows_res = txn_->MultiGet(pk_views);
      }
      if (!rows_res.ok()) {
        Close();
        return rows_res.status();
      }
      const auto& rows = rows_res.value();

      for (size_t i = 0; i < batch_len; ++i) {
        if (!rows[i].has_value()) {
          Close();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalMultiIndexScan: index entry references missing table "
              "row");
        }

        if (Status st = DecodeLiveRowToChunk(
                *rows[i], *table_, full_schema_types_, projected_col_indices_,
                chunk, i);
            !st.ok()) {
          Close();
          return st;
        }
      }
    }

    if (batch_len == 0) {
      break;
    }
    chunk->SetCardinality(batch_len);

    if (FilterOutputChunkByRuntimeFilters(chunk)) {
      if (pk_cursor_ >= merged_pk_keys_.size()) {
        ReleasePkMemory();
        ReportTelemetry();
      }
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }

  Close();
  return SourceResult::FINISHED;
}

}  // namespace rocksql
