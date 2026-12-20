// =============================================================================
// execution/operators/index_scan_parallel.cpp — Parallel IndexScan Morsel Workers
// =============================================================================
//
// Implements native parallel `PhysicalIndexScan` coordination and workers:
//   - `IndexScanGlobalState` (`POINT_MULTI_GET` slices & `RANGE_MORSELS`
//     work-stealing `DynamicRangeQueue`),
//   - `IndexScanWorkerSource` (per-worker point lookup & range morsel scans),
//   - `PhysicalIndexScan::CreateGlobalSourceState` & `CreateWorkerSource`.
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "execution/operators/index_scan_internal.hpp"
#include "execution/pipeline.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

using index_scan_detail::ApplyRuntimeFiltersToRangesShared;
using index_scan_detail::BuildSortedPointKeys;
using index_scan_detail::ExecuteMultiKeyPointBatch;
using index_scan_detail::ExecuteRangeScanBatch;
using index_scan_detail::FlushIndexScanProfile;
using index_scan_detail::IndexDecodeContext;

// Shared coordinator-side Runtime Filter resolution & range-tightening helper
// matching `PhysicalIndexScan::ApplyRuntimeFiltersToResolvedRanges()` exactly
// without mutating `PhysicalIndexScan` member state (so `EffectiveWorkers <= 1`
// falls back cleanly to sequential `GetData()`).
void ApplyRuntimeFiltersToRangesCopy(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    size_t output_col_count, const ExecContext* exec_ctx,
    const std::vector<RuntimeFilterProbeSpec>& rf_probes,
    std::vector<PhysicalIndexScan::ResolvedRange>* resolved_ranges,
    std::vector<PhysicalIndexScan::ActiveRuntimeFilter>* active_rfs) {
  std::string jsonb_scratch;
  ApplyRuntimeFiltersToRangesShared(table, spec, output_col_count, exec_ctx,
                                    rf_probes, resolved_ranges, active_rfs,
                                    &jsonb_scratch);
}

// Shared immutable/morsel-coordinating state for parallel `PhysicalIndexScan`.
// Supports:
//   - `POINT_MULTI_GET`: large `IN` / `OR` point lookup lists (`>= 256` keys)
//     dispatched in lock-free slices to parallel `Transaction::MultiGet` calls
//     (thread-safe under `SsiManager::OnReadPoint` mutex and read-only
//     `TxnWriteBuffer::FindCommitted`).
//   - `RANGE_MORSELS`: coalesced multi-range scans OR wide single-range PK /
//     secondary-index scans split across SSTs via
//     `RocksEngine::CollectRangeSplitKeys`, with SSI read ranges registered
//     ONCE on the coordinator before workers open lock-free `ScanRangeNoSsi`.
struct IndexScanGlobalState final : public GlobalSourceState {
  enum class Mode : uint8_t {
    POINT_MULTI_GET = 0,
    RANGE_MORSELS = 1,
  };

  explicit IndexScanGlobalState(const ExecContext* ctx) noexcept
      : tracker(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                 /*is_spillable=*/false)),
        keys_res(&tracker) {
    exec_ctx = ctx;
  }

  ~IndexScanGlobalState() noexcept override { Close(); }

  void Close() noexcept override {
    range_queue.Close();
    point_keys.clear();
    std::vector<std::string>().swap(point_keys);
    keys_res.Reset();
  }

  // Declared BEFORE `point_keys` so `keys_res` releases tracked bytes
  // before `tracker` destructs.
  OperatorMemoryPool tracker;
  TrackedReservation keys_res;

  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    return short_circuited;
  }

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    return std::min<uint32_t>(requested, effective_workers_cap);
  }

  std::shared_ptr<const TableCatalogEntry> table;
  std::optional<IndexCatalogEntry> index;
  bool is_covering = false;
  ScanDirection scan_direction = ScanDirection::FORWARD;
  std::vector<uint32_t> projected_col_indices;
  std::vector<LogicalType> full_schema_types;
  std::vector<LogicalType> output_types;
  std::vector<LogicalType> pk_types;
  std::vector<LogicalType> idx_types;
  std::vector<bool> idx_is_desc;
  std::vector<PhysicalIndexScan::CoveringSlot> covering_slots;
  const Transaction* txn = nullptr;
  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  std::vector<PhysicalIndexScan::ActiveRuntimeFilter> active_rfs;

  Mode mode = Mode::RANGE_MORSELS;
  bool short_circuited = false;
  uint32_t effective_workers_cap = 1;

  // Parallel IndexScan workers always bypass shared BlockCache
  // (`is_parallel == true` -> `kOlapScanReadOptions`).
  ScanReadOptions read_opts = kOlapScanReadOptions;
  std::vector<uint8_t> skip_detoast_columns;

  // Point-lookup parallel slice state.
  std::vector<std::string> point_keys;
  size_t point_stride = 256;
  std::atomic<size_t> next_point_idx{0};

  // Skew-resilient dynamic work-stealing range-morsel queue.
  DynamicRangeQueue range_queue;
};

class IndexScanWorkerSource final : public PhysicalSource {
 public:
  explicit IndexScanWorkerSource(std::shared_ptr<IndexScanGlobalState> global,
                                 uint32_t worker_id = 0)
      : global_(std::move(global)),
        worker_id_(worker_id),
        tracker_(
            MakeOperatorPool(global_ != nullptr ? global_->exec_ctx : nullptr,
                             /*work_mem_bytes=*/0, /*is_spillable=*/false)),
        keys_res_(&tracker_) {}

  ~IndexScanWorkerSource() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  void Close() noexcept override {
    ReleaseRangeSlot();
    batch_pk_keys_.clear();
    std::vector<std::string>().swap(batch_pk_keys_);
    keys_res_.Reset();
    if (global_ != nullptr) {
      FlushIndexScanProfile(global_->telemetry, global_->plan_node,
                            &perf_accum_, &local_rf_filtered_rows_,
                            &local_toast_fetches_, &local_toast_bytes_read_);
    }
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (chunk == nullptr || global_ == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "IndexScanWorkerSource::GetData called with null argument");
    }

    ScopedRocksPerfGuard perf_guard(global_->telemetry != nullptr,
                                    &perf_accum_);

    if (global_->mode == IndexScanGlobalState::Mode::POINT_MULTI_GET) {
      while (true) {
        chunk->Reset();
        auto res = GetDataPointSlice(chunk);
        if (!res.ok() || res.value() == SourceResult::FINISHED) {
          return res;
        }
        if (scan_detail::ApplyRuntimeFiltersToChunk(global_->active_rfs, chunk,
                                                    &rf_jsonb_scratch_,
                                                    &local_rf_filtered_rows_)) {
          return SourceResult::HAVE_MORE_OUTPUT;
        }
      }
    }

    return GetDataRangeMorsel(chunk);
  }

 private:
  [[nodiscard]] IndexDecodeContext MakeDecodeContext(
      const ToastResolver* toast_resolver) const noexcept {
    return IndexDecodeContext{
        global_->table.get(),
        global_->index.has_value() ? &(*global_->index) : nullptr,
        global_->is_covering,
        global_->projected_col_indices,
        global_->full_schema_types,
        global_->pk_types,
        global_->idx_types,
        &global_->idx_is_desc,
        global_->covering_slots,
        global_->txn,
        global_->read_opts,
        toast_resolver,
        global_->skip_detoast_columns,
    };
  }

  void ReleaseRangeSlot() noexcept {
    iter_.reset();
    if (range_active_ && global_ != nullptr &&
        global_->mode == IndexScanGlobalState::Mode::RANGE_MORSELS) {
      range_active_ = false;
      global_->range_queue.MarkWorkerInactive(worker_id_);
    }
  }

  [[nodiscard]] Result<SourceResult> GetDataPointSlice(DataChunk* chunk) {
    TxnToastResolver toast_resolver(global_->txn, /*include_statement=*/false,
                                    global_->read_opts);
    const IndexDecodeContext decode_ctx = MakeDecodeContext(&toast_resolver);
    const size_t batch_cap =
        (chunk->capacity() > 0)
            ? std::min(kStandardVectorSize, chunk->capacity())
            : kStandardVectorSize;
    size_t row_count = 0;

    while (row_count < batch_cap) {
      if (global_->exec_ctx != nullptr) {
        if (Status st = global_->exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      if (cur_point_pos_ >= cur_point_end_) {
        const size_t start = global_->next_point_idx.fetch_add(
            global_->point_stride, std::memory_order_relaxed);
        if (start >= global_->point_keys.size()) {
          break;
        }
        cur_point_pos_ = start;
        cur_point_end_ =
            std::min(start + global_->point_stride, global_->point_keys.size());
      }

      const size_t slice_len =
          std::min(batch_cap - row_count, cur_point_end_ - cur_point_pos_);
      const size_t slice_start = cur_point_pos_;
      cur_point_pos_ += slice_len;

      std::vector<std::string_view> key_views;
      key_views.reserve(slice_len);
      for (size_t i = 0; i < slice_len; ++i) {
        key_views.emplace_back(global_->point_keys[slice_start + i]);
      }

      Status batch_st = ExecuteMultiKeyPointBatch(
          decode_ctx, key_views, chunk, &row_count, &batch_pk_keys_,
          global_->telemetry != nullptr ? &perf_accum_ : nullptr,
          /*out_key_to_output_row=*/nullptr, &keys_res_);
      local_toast_fetches_ += toast_resolver.toast_fetches();
      local_toast_bytes_read_ += toast_resolver.toast_bytes();
      toast_resolver.ResetTelemetry();
      if (!batch_st.ok()) {
        return batch_st;
      }
    }

    if (row_count == 0) {
      return SourceResult::FINISHED;
    }
    if (global_->exec_ctx != nullptr &&
        global_->exec_ctx->state.workload_budget != nullptr) {
      global_->exec_ctx->state.workload_budget->OnBatchCheckpoint(
          row_count, /*spilled_now=*/false, &budget_last_clock_ns_,
          &budget_chunk_counter_);
    }
    chunk->SetCardinality(row_count);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  [[nodiscard]] bool ActiveIterInBounds() const noexcept {
    if (iter_ == nullptr || !iter_->Valid()) {
      return false;
    }
    if (global_->scan_direction == ScanDirection::FORWARD &&
        !local_end_.empty() && iter_->LogicalKey() >= local_end_) {
      return false;
    }
    return true;
  }

  [[nodiscard]] Status ClaimNextValidRange() {
    ReleaseRangeSlot();

    while (true) {
      KeyRange rng;
      if (!global_->range_queue.ClaimRange(worker_id_, &rng)) {
        return Status::Ok();
      }

      range_active_ = true;
      local_end_ = rng.end_key;
      rows_in_range_ = 0;

      const SessionActivity* activity =
          (global_->exec_ctx != nullptr) ? global_->exec_ctx->services.activity
                                         : nullptr;
      iter_ = global_->txn->ScanRangeNoSsi(rng.start_key, rng.end_key,
                                           global_->scan_direction,
                                           global_->read_opts, activity);
      if (!iter_) {
        ReleaseRangeSlot();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "IndexScanWorkerSource failed to open MVCC range iterator");
      }
      if (!iter_->status().ok()) {
        Status err = iter_->status();
        ReleaseRangeSlot();
        return err;
      }
      if (ActiveIterInBounds()) {
        return Status::Ok();
      }
      ReleaseRangeSlot();
    }
  }

  [[nodiscard]] Result<SourceResult> GetDataRangeMorsel(DataChunk* chunk) {
    TxnToastResolver toast_resolver(global_->txn, /*include_statement=*/false,
                                    global_->read_opts);
    const IndexDecodeContext decode_ctx = MakeDecodeContext(&toast_resolver);

    auto ensure_valid_iter = [&]() -> Result<TxnIterator*> {
      if (!ActiveIterInBounds()) {
        if (Status st = ClaimNextValidRange(); !st.ok()) {
          return st;
        }
      }
      return ActiveIterInBounds() ? iter_.get() : nullptr;
    };

    auto on_row_advanced = [&]() noexcept {
      ++rows_in_range_;
    };

    // Invoked after collecting keys and BEFORE non-covering base-table
    // `MultiGet`, preserving work-stealing overlap with I/O.
    auto on_batch_keys_collected = [&]() {
      if (range_active_ && global_->scan_direction == ScanDirection::FORWARD &&
          ActiveIterInBounds()) {
        global_->range_queue.MaybeSplitActive(worker_id_, iter_->LogicalKey(),
                                              &local_end_, rows_in_range_);
      }
    };

    auto on_cancelled = [&]() noexcept {
      ReleaseRangeSlot();
    };

    const size_t batch_cap =
        (chunk->capacity() > 0)
            ? std::min(kStandardVectorSize, chunk->capacity())
            : kStandardVectorSize;
    auto res = ExecuteRangeScanBatch(
        decode_ctx, batch_cap, global_->active_rfs, global_->exec_ctx, chunk,
        &batch_pk_keys_, &rf_jsonb_scratch_,
        global_->telemetry != nullptr ? &perf_accum_ : nullptr,
        &local_rf_filtered_rows_, ensure_valid_iter, on_row_advanced,
        on_batch_keys_collected, on_cancelled, &keys_res_,
        /*point_keys=*/nullptr, &budget_last_clock_ns_, &budget_chunk_counter_);
    local_toast_fetches_ += toast_resolver.toast_fetches();
    local_toast_bytes_read_ += toast_resolver.toast_bytes();
    return res;
  }

  std::shared_ptr<IndexScanGlobalState> global_;
  uint32_t worker_id_ = 0;
  std::unique_ptr<TxnIterator> iter_;
  std::string local_end_;
  uint64_t rows_in_range_ = 0;
  bool range_active_ = false;
  int64_t budget_last_clock_ns_ = 0;
  uint32_t budget_chunk_counter_ = 0;
  OperatorMemoryPool tracker_;
  TrackedReservation keys_res_;
  std::vector<std::string> batch_pk_keys_;
  size_t cur_point_pos_ = 0;
  size_t cur_point_end_ = 0;
  std::string rf_jsonb_scratch_;
  uint64_t local_rf_filtered_rows_ = 0;
  RocksPerfAccum perf_accum_;
  uint64_t local_toast_fetches_ = 0;
  uint64_t local_toast_bytes_read_ = 0;
};

}  // namespace

Result<std::shared_ptr<GlobalSourceState>>
PhysicalIndexScan::CreateGlobalSourceState(const ParallelSourceRequest& req) {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::CreateGlobalSourceState called with null table or "
        "txn");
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
  if (spec_.is_covering &&
      (!spec_.index.has_value() || !covering_slots_valid_)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: invalid covering index slot mapping");
  }

  auto global = std::make_shared<IndexScanGlobalState>(exec_ctx_);
  global->table = table_;
  global->index = spec_.index;
  global->is_covering = spec_.is_covering;
  global->scan_direction = spec_.scan_direction;
  global->projected_col_indices = projected_col_indices_;
  global->full_schema_types = full_schema_types_;
  global->output_types = output_types_;
  global->pk_types = pk_types_;
  global->idx_types = idx_types_;
  global->idx_is_desc = idx_is_desc_;
  global->covering_slots = covering_slots_;
  global->txn = txn_;
  global->exec_ctx = exec_ctx_;
  global->telemetry = telemetry_;
  global->plan_node = plan_node_;
  global->skip_detoast_columns = skip_detoast_columns_;

  // Evaluate bounds into a local copy so an `EffectiveWorkers <= 1` fallback
  // leaves `this` completely untouched for sequential `GetData()`.
  std::vector<ResolvedRange> resolved;
  if (Status st = EvaluateSpecRanges(spec_, exec_ctx_, &resolved); !st.ok()) {
    return st;
  }

  ApplyRuntimeFiltersToRangesCopy(*table_, spec_, output_types_.size(),
                                  exec_ctx_, rf_probes_, &resolved,
                                  &global->active_rfs);

  if (resolved.empty()) {
    global->short_circuited = true;
    return global;
  }

  bool all_points = true;
  for (const ResolvedRange& rng : resolved) {
    if (!rng.is_point_lookup) {
      all_points = false;
      break;
    }
  }

  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  // Branch A: Point lookups (`WHERE pk IN (...)` / `WHERE u IN (...)`).
  // Guardrail G1 keeps single-key and small `IN` (< 256 keys) strictly
  // sequential (`effective_workers_cap = 1`, zero SSI work performed here).
  if (all_points) {
    if (Status st = BuildSortedPointKeys(
            *table_, read_sid, spec_, idx_is_desc_, resolved,
            /*reverse_for_backward=*/false, &global->point_keys,
            &global->keys_res);
        !st.ok()) {
      return st;
    }

    if (global->point_keys.empty()) {
      global->short_circuited = true;
      return global;
    }

    if (global->point_keys.size() < kMinParallelIndexPointKeys) {
      // Cache evaluated bounds & active RFs onto `this` before sequential
      // fallback so `GetData()` skips a redundant second `EvaluateSpecRanges`.
      resolved_ranges_ = std::move(resolved);
      active_rfs_ = std::move(global->active_rfs);
      bounds_evaluated_ = true;
      global->effective_workers_cap = 1;
      return global;
    }

    global->mode = IndexScanGlobalState::Mode::POINT_MULTI_GET;
    const size_t desired_slices =
        static_cast<size_t>(std::max<uint32_t>(1, req.max_workers)) * 4;
    global->point_stride = std::clamp<size_t>(
        (global->point_keys.size() + desired_slices - 1) / desired_slices, 64,
        kStandardVectorSize);
    const size_t total_slices =
        (global->point_keys.size() + global->point_stride - 1) /
        global->point_stride;
    global->effective_workers_cap = static_cast<uint32_t>(
        std::min<size_t>(req.max_workers, std::max<size_t>(2, total_slices)));
    return global;
  }

  // Branch B: Range scans — coalesce overlapping ranges, then split wide
  // ranges across SST interior keys via `RocksEngine::CollectRangeSplitKeys`.
  std::vector<ScanRange> coalesced;
  if (Status st = BuildCoalescedScanRanges(*table_, spec_, resolved, &coalesced,
                                           read_sid);
      !st.ok()) {
    return st;
  }

  if (coalesced.empty()) {
    global->short_circuited = true;
    return global;
  }

  const size_t target_morsels =
      static_cast<size_t>(std::max<uint32_t>(1, req.max_workers)) * 4;
  std::vector<KeyRange> initial_ranges;
  bool sst_splits_found = false;

  if (txn_->storage_access() != nullptr && req.max_workers > 1 &&
      coalesced.size() < target_morsels) {
    const size_t splits_per_range = std::max<size_t>(
        2, (target_morsels + coalesced.size() - 1) / coalesced.size());
    initial_ranges.reserve(coalesced.size() * splits_per_range);
    for (const ScanRange& rng : coalesced) {
      std::vector<std::string> splits =
          txn_->storage_access()->CollectRangeSplitKeys(
              rng.start_key, rng.end_key, splits_per_range);
      if (splits.empty()) {
        initial_ranges.push_back(KeyRange{rng.start_key, rng.end_key});
      } else {
        sst_splits_found = true;
        std::string cur_start = rng.start_key;
        for (std::string& sk : splits) {
          initial_ranges.push_back(KeyRange{std::move(cur_start), sk});
          cur_start = std::move(sk);
        }
        initial_ranges.push_back(KeyRange{std::move(cur_start), rng.end_key});
      }
    }
  } else {
    initial_ranges.reserve(coalesced.size());
    for (const ScanRange& rng : coalesced) {
      initial_ranges.push_back(KeyRange{rng.start_key, rng.end_key});
    }
  }

  // Guardrail G1: narrow single-SST / single-range scans fall back zero-cost
  // to sequential BEFORE recording SSI locks or opening iterators. Persist
  // already-evaluated `resolved` bounds & active RFs onto `this` so sequential
  // `GetData()` never re-evaluates scalar range expressions a second time.
  if (initial_ranges.size() <= 1) {
    resolved_ranges_ = std::move(resolved);
    active_rfs_ = std::move(global->active_rfs);
    bounds_evaluated_ = true;
    global->effective_workers_cap = 1;
    return global;
  }

  // Register SSI SIRead range ONCE on coordinator for every original coalesced
  // range so worker threads safely use lock-free `ScanRangeNoSsi()`.
  for (const ScanRange& rng : coalesced) {
    if (Status st = txn_->RecordSsiReadRange(rng.start_key, rng.end_key);
        !st.ok()) {
      return st;
    }
  }

  // Size `DynamicRangeQueue` slots for the full `req.max_workers` budget BEFORE
  // `OverPartitionInitial()` expands `PendingSize()` so every spawned worker
  // (`0 .. effective_workers_cap - 1`) has a valid `ActiveSlot` for proactive
  // splitting and peer work-stealing.
  const uint32_t max_slot_workers = std::max<uint32_t>(1u, req.max_workers);
  global->mode = IndexScanGlobalState::Mode::RANGE_MORSELS;
  global->range_queue.Init(std::move(initial_ranges), max_slot_workers,
                           /*allow_wait=*/!req.for_streaming_gather, exec_ctx_);
  if (sst_splits_found && global->scan_direction == ScanDirection::FORWARD) {
    global->range_queue.OverPartitionInitial(target_morsels);
  }
  global->effective_workers_cap = static_cast<uint32_t>(
      std::min<size_t>(req.max_workers, global->range_queue.PendingSize()));
  return global;
}

std::unique_ptr<PhysicalSource> PhysicalIndexScan::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state, uint32_t worker_id) const {
  auto typed =
      std::static_pointer_cast<IndexScanGlobalState>(std::move(global_state));
  return std::make_unique<IndexScanWorkerSource>(std::move(typed), worker_id);
}

}  // namespace rocksql
