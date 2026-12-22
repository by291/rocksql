// =============================================================================
// execution/scan/row_store_scan_session.cpp — RocksDB Row-Store TableScanSession
// =============================================================================

#include "execution/scan/row_store_scan_session.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <limits>
#include <span>
#include <utility>

#include "catalog/catalog.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

// Computes an adaptive soft byte limit for `RawRowArena` batching based on
// live remaining pool headroom: when remaining headroom is tight (`<= 4 MiB`),
// stops multi-row batches around `max(32 KiB, avail / 8)` so concurrent scan
// workers stay below the cap; when headroom is ample (`> 4 MiB`), preserves
// full `normal_limit` batches and relies on `RawRowArena::Clear()` shrinking
// back to `<= 256 KiB` after each batch.
[[nodiscard]] size_t ComputeRowStoreSoftArenaLimit(
    const OperatorMemoryPool* pool, size_t normal_limit) noexcept {
  if (pool == nullptr || pool->Root() == nullptr ||
      pool->Root()->MaxQueryMemoryBytes() == 0u) {
    return normal_limit;
  }

  const RootMemoryPool* root = pool->Root();
  const uint64_t tier_cap =
      (pool->MemClass() == MemoryClass::STANDARD && root->OlapCapBytes() > 0u)
          ? root->OlapCapBytes()
          : root->MaxQueryMemoryBytes();
  const uint64_t used = root->TotalTrackedBytes();
  const uint64_t avail = (tier_cap > used) ? (tier_cap - used) : 0u;

  constexpr uint64_t kTightHeadroomThreshold = 4ULL * 1024ULL * 1024ULL;
  if (avail <= kTightHeadroomThreshold) {
    const uint64_t tight_cap =
        std::max<uint64_t>(32ULL * 1024ULL, avail / 8ULL);
    return std::min<size_t>(normal_limit, static_cast<size_t>(tight_cap));
  }

  return normal_limit;
}

// Computes a narrowed half-open table key range `[out_start, out_end)` by
// intersecting pre-encoded MemComparable Min/Max bounds from every pushed
// single-column Runtime Filter targeting `table.pk_col_indices[0]`.
// Sets `*out_empty = true` when multi-RF intersection proves `min > max`.
void ComputeNarrowedTableRangeFromPushedRfs(
    const TableCatalogEntry& table, uint32_t storage_id,
    std::span<const PushedRuntimeFilter> pushed_rfs, std::string* out_start,
    std::string* out_end, bool* out_empty) {
  const std::string table_prefix = KeyCodec::EncodeTablePrefix(storage_id);
  *out_start = table_prefix;
  *out_end = KeyCodec::PrefixUpperBound(table_prefix);
  *out_empty = false;

  if (table.has_hidden_rowid || table.pk_col_indices.empty() ||
      pushed_rfs.empty()) {
    return;
  }

  const uint32_t leading_pk_col = table.pk_col_indices[0];
  if (leading_pk_col >= table.columns.size()) {
    return;
  }

  std::optional<std::string_view> tight_min_enc;
  std::optional<std::string_view> tight_max_enc;

  for (const PushedRuntimeFilter& rf : pushed_rfs) {
    if (rf.col_idx != leading_pk_col || !rf.encoded_min_key.has_value() ||
        !rf.encoded_max_key.has_value()) {
      continue;
    }

    if (!tight_min_enc.has_value() || *rf.encoded_min_key > *tight_min_enc) {
      tight_min_enc = *rf.encoded_min_key;
    }
    if (!tight_max_enc.has_value() || *rf.encoded_max_key < *tight_max_enc) {
      tight_max_enc = *rf.encoded_max_key;
    }
  }

  if (!tight_min_enc.has_value() || !tight_max_enc.has_value()) {
    return;
  }

  if (*tight_min_enc > *tight_max_enc) {
    *out_empty = true;
    return;
  }

  std::string lo = table_prefix;
  lo.append(*tight_min_enc);
  if (lo > *out_start) {
    *out_start = std::move(lo);
  }

  std::string hi_prefix = table_prefix;
  hi_prefix.append(*tight_max_enc);
  std::string hi = KeyCodec::PrefixUpperBound(hi_prefix);
  if (hi < *out_end) {
    *out_end = std::move(hi);
  }

  if (*out_start >= *out_end) {
    *out_empty = true;
  }
}

// Probes the MVCC+RYOW-visible minimum and maximum logical keys inside
// `[narrowed_start, narrowed_end)` via two O(log N) seeks using
// `kOlapScanReadOptions` (zero block-cache pollution). Returns `false` when no
// visible row exists in the range.
[[nodiscard]] Result<bool> ProbeRangeFirstLastKeys(
    const Transaction* txn, const std::string& narrowed_start,
    const std::string& narrowed_end, const SessionActivity* activity,
    std::string* out_first, std::string* out_last) {
  auto fwd =
      txn->ScanRangeNoSsi(narrowed_start, narrowed_end, ScanDirection::FORWARD,
                          kOlapScanReadOptions, activity);
  if (!fwd) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RowStoreScanSession: failed to open forward key-bound probe iterator");
  }
  if (!fwd->status().ok()) {
    return fwd->status();
  }
  if (!fwd->Valid()) {
    return false;
  }
  *out_first = std::string(fwd->LogicalKey());
  fwd.reset();

  auto bwd =
      txn->ScanRangeNoSsi(narrowed_start, narrowed_end, ScanDirection::BACKWARD,
                          kOlapScanReadOptions, activity);
  if (!bwd) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RowStoreScanSession: failed to open backward key-bound probe "
        "iterator");
  }
  if (!bwd->status().ok()) {
    return bwd->status();
  }
  if (!bwd->Valid()) {
    return false;
  }
  *out_last = std::string(bwd->LogicalKey());
  bwd.reset();

  return (*out_first <= *out_last);
}

// Computes sorted, prefix-free interior split keys strictly inside
// `(first_key, last_key)` by seeding with any SST `seed_splits` inside that
// span and breadth-first bisecting via `KeyCodec::ComputeMidpointKey` until
// reaching `target_morsels` sub-intervals (or exhausting splittable gaps).
[[nodiscard]] std::vector<std::string> BuildBalancedInteriorSplitKeys(
    std::string_view first_key, std::string_view last_key,
    std::span<const std::string> seed_splits, size_t target_morsels,
    uint32_t max_depth = 8) {
  if (first_key >= last_key || target_morsels <= 1) {
    return {};
  }

  std::deque<KeyRange> intervals;
  std::string cur_lo(first_key);
  for (const std::string& sk : seed_splits) {
    if (sk > cur_lo && sk < last_key) {
      intervals.push_back(KeyRange{std::move(cur_lo), sk});
      cur_lo = sk;
    }
  }
  intervals.push_back(KeyRange{std::move(cur_lo), std::string(last_key)});

  for (uint32_t depth = 0;
       depth < max_depth && intervals.size() < target_morsels; ++depth) {
    const size_t round_count = intervals.size();
    bool any_split = false;

    for (size_t i = 0; i < round_count; ++i) {
      KeyRange cur = std::move(intervals.front());
      intervals.pop_front();

      if (intervals.size() + 1 < target_morsels) {
        auto mid = KeyCodec::ComputeMidpointKey(cur.start_key, cur.end_key);
        if (mid.has_value()) {
          intervals.push_back(KeyRange{std::move(cur.start_key), *mid});
          intervals.push_back(
              KeyRange{std::move(*mid), std::move(cur.end_key)});
          any_split = true;
          continue;
        }
      }

      intervals.push_back(std::move(cur));
    }

    if (!any_split) {
      break;
    }
  }

  std::vector<std::string> interior;
  if (intervals.size() <= 1) {
    return interior;
  }
  interior.reserve(intervals.size() - 1);
  for (size_t i = 0; i + 1 < intervals.size(); ++i) {
    interior.push_back(intervals[i].end_key);
  }
  std::sort(interior.begin(), interior.end());
  interior.erase(std::unique(interior.begin(), interior.end()), interior.end());
  return interior;
}

// Evaluates all pushed Runtime Filters on `chunk` over `row_count` rows,
// narrowing `*out_sel` and `*out_count` in place.
void RunPushedRuntimeFilterCascade(
    std::span<const PushedRuntimeFilter> pushed_rfs, const DataChunk& chunk,
    uint32_t row_count, SelectionVector* out_sel, uint32_t* out_count) {
  out_sel->clear();
  *out_count = row_count;
  if (row_count == 0 || pushed_rfs.empty()) {
    return;
  }

  for (const PushedRuntimeFilter& rf : pushed_rfs) {
    if (rf.always_false) {
      *out_count = 0;
      out_sel->clear();
      return;
    }
    if (rf.eval_fn) {
      rf.eval_fn(chunk, out_sel, out_count);
      if (*out_count == 0) {
        return;
      }
    }
  }
}

}  // namespace

// =============================================================================
// WorkerState
// =============================================================================

RowStoreScanSession::WorkerState::WorkerState(
    const ExecContext* exec_ctx, const PhysicalExpr* residual_filter)
    : tracker(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                               /*is_spillable=*/false)),
      raw_arena(&tracker),
      filter_exec(exec_ctx) {
  if (residual_filter != nullptr) {
    filter_exec.AddExpression(*residual_filter);
  }
}

RowStoreScanSession::WorkerState::~WorkerState() noexcept {
  range_iter.reset();
  raw_arena.Release();
}

// =============================================================================
// Lifecycle (`Open` / `Close` / `OpenWorker` / `CloseWorker`)
// =============================================================================

RowStoreScanSession::RowStoreScanSession(RowStoreScanOptions opts) noexcept
    : opts_(std::move(opts)) {}

RowStoreScanSession::~RowStoreScanSession() noexcept {
  Close();
}

Status RowStoreScanSession::Open(const TableScanRequest& req) {
  Close();

  if (req.table == nullptr || req.txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RowStoreScanSession::Open called with null table or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*req.table, *req.txn);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : req.projected_col_indices) {
    if (col_idx != kPartitionTableIdColIdx &&
        col_idx >= req.table->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowStoreScanSession: projected column index out of bounds");
    }
  }

  table_ = req.table;
  txn_ = req.txn;
  projected_col_indices_ = req.projected_col_indices;
  pushed_predicates_ = req.pushed_predicates;
  pushed_rfs_ = req.pushed_rfs;
  preserve_order_ = req.preserve_order;
  max_batch_rows_ =
      (req.max_batch_rows > 0) ? req.max_batch_rows : kStandardVectorSize;
  workload_budget_ = req.workload_budget;
  activity_ = req.activity;
  cancel_flag_ = req.cancel_flag;

  full_schema_types_.reserve(table_->columns.size());
  for (const ColumnDef& col : table_->columns) {
    full_schema_types_.push_back(col.type);
  }

  output_types_.reserve(projected_col_indices_.size());
  for (uint32_t col_idx : projected_col_indices_) {
    output_types_.push_back(ResolveProjectedColumnType(*table_, col_idx));
  }

  read_opts_ = req.read_opts_override.has_value() ? *req.read_opts_override
                                                  : opts_.initial_read_opts;
  if (!opts_.has_read_opts_override && opts_.exec_ctx != nullptr &&
      opts_.exec_ctx->IsWorkloadDemoted()) {
    read_opts_ = kOlapScanReadOptions;
  }

  // Short-circuit immediately if any pushed Runtime Filter proved empty build.
  for (const PushedRuntimeFilter& rf : pushed_rfs_) {
    if (rf.always_false) {
      short_circuited_ = true;
      opened_ = true;
      return Status::Ok();
    }
  }

  // Resolve MVCC-accurate physical `storage_id` for `txn_->read_ts()` and
  // register the storage-to-table mapping so SSI predicate locks key by logical
  // `table_id`.
  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  // Narrow scan key range using leading-PK Min/Max Runtime Filters.
  bool range_empty = false;
  ComputeNarrowedTableRangeFromPushedRfs(*table_, read_sid, pushed_rfs_,
                                         &narrowed_start_, &narrowed_end_,
                                         &range_empty);
  if (range_empty) {
    short_circuited_ = true;
    opened_ = true;
    return Status::Ok();
  }

  // Build two-stage late-materialization and inline Stage-1 pushed-predicate
  // plans once for lock-free sharing across all workers.
  BuildLateMatPlan();

  const bool want_parallel = opts_.is_parallel_request && !preserve_order_ &&
                             opts_.requested_workers > 1;
  if (!want_parallel) {
    mode_ = Mode::SERIAL;
    opened_ = true;
    return Status::Ok();
  }

  // Parallel coordinator initialization:
  //   1. Register narrowed SIRead range ONCE; workers open lock-free
  //      `ScanRangeNoSsi`.
  if (Status st = txn_->RecordSsiReadRange(narrowed_start_, narrowed_end_);
      !st.ok()) {
    return st;
  }

  //   2. Collect byte-weighted SST split keys clipped strictly inside
  //      `(narrowed_start_, narrowed_end_)`, then build balanced Mode A
  //      interior split keys or fall back to Mode B shared iterator.
  const uint32_t eff_workers = std::max<uint32_t>(1, opts_.requested_workers);
  const size_t target_morsels = static_cast<size_t>(eff_workers) * 4;

  std::vector<std::string> split_keys;
  if (txn_->storage_access() != nullptr) {
    std::vector<std::string> raw_splits =
        txn_->storage_access()->CollectTableSplitKeys(read_sid, target_morsels);
    split_keys.reserve(raw_splits.size());
    for (std::string& sk : raw_splits) {
      if (sk > narrowed_start_ && sk < narrowed_end_) {
        split_keys.push_back(std::move(sk));
      }
    }
  }

  const uint64_t cfg_min_par =
      (opts_.exec_ctx != nullptr &&
       opts_.exec_ctx->config.min_parallel_rows > 0.0)
          ? static_cast<uint64_t>(opts_.exec_ctx->config.min_parallel_rows)
          : 0u;
  const uint64_t single_sst_mode_a_threshold =
      std::max<uint64_t>(cfg_min_par, 8192u);

  const bool multi_sst_mode_a =
      (!split_keys.empty() && split_keys.size() + 1 >= opts_.requested_workers);
  const bool single_sst_mode_a =
      (!multi_sst_mode_a &&
       opts_.estimated_rows >=
           static_cast<double>(single_sst_mode_a_threshold));

  std::vector<std::string> mode_a_splits;
  if (multi_sst_mode_a || single_sst_mode_a) {
    std::string first_key;
    std::string last_key;
    auto probe_res = ProbeRangeFirstLastKeys(
        txn_, narrowed_start_, narrowed_end_, activity_, &first_key, &last_key);
    if (!probe_res.ok()) {
      return probe_res.status();
    }
    if (!probe_res.value()) {
      short_circuited_ = true;
      opened_ = true;
      return Status::Ok();
    }

    mode_a_splits = BuildBalancedInteriorSplitKeys(first_key, last_key,
                                                   split_keys, target_morsels);
    if (mode_a_splits.empty() && multi_sst_mode_a) {
      mode_a_splits = std::move(split_keys);
    }
  }

  if (!mode_a_splits.empty()) {
    mode_ = Mode::PARALLEL_MODE_A;
    std::vector<KeyRange> initial_ranges;
    initial_ranges.reserve(mode_a_splits.size() + 1);
    std::string cur_start = narrowed_start_;
    for (std::string& sk : mode_a_splits) {
      initial_ranges.push_back(KeyRange{std::move(cur_start), sk});
      cur_start = std::move(sk);
    }
    initial_ranges.push_back(KeyRange{std::move(cur_start), narrowed_end_});
    range_queue_.Init(std::move(initial_ranges), eff_workers,
                      opts_.allow_dynamic_wait, opts_.exec_ctx);
  } else {
    mode_ = Mode::PARALLEL_MODE_B;
    iter_exhausted_ = false;
    RocksPerfAccum init_perf;
    {
      ScopedRocksPerfGuard init_guard(opts_.collect_perf, &init_perf);
      shared_iter_ =
          txn_->ScanRangeNoSsi(narrowed_start_, narrowed_end_,
                               ScanDirection::FORWARD, read_opts_, activity_);
    }
    if (init_perf.HasAny()) {
      std::lock_guard<std::mutex> lk(workers_mu_);
      closed_metrics_.perf_accum.io_wait_ms += init_perf.io_wait_ms;
      closed_metrics_.perf_accum.multiget_calls += init_perf.multiget_calls;
      closed_metrics_.perf_accum.multiget_keys += init_perf.multiget_keys;
      closed_metrics_.perf_accum.block_cache_hits += init_perf.block_cache_hits;
      closed_metrics_.perf_accum.block_cache_misses +=
          init_perf.block_cache_misses;
      closed_metrics_.perf_accum.storage_bytes_read +=
          init_perf.storage_bytes_read;
    }
    if (!shared_iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowStoreScanSession::Open failed to open shared MVCC iterator");
    }
    if (!shared_iter_->status().ok()) {
      return shared_iter_->status();
    }
  }

  opened_ = true;
  return Status::Ok();
}

size_t RowStoreScanSession::RecommendedWorkers(
    size_t max_workers) const noexcept {
  if (short_circuited_ || preserve_order_ || max_workers <= 1) {
    return 1;
  }
  if (mode_ == Mode::PARALLEL_MODE_A) {
    const size_t pending = range_queue_.PendingSize();
    if (pending > 0) {
      return std::max<size_t>(1, std::min(max_workers, pending));
    }
  }
  return std::max<size_t>(1, max_workers);
}

Status RowStoreScanSession::OpenWorker(size_t worker_id, size_t num_workers) {
  if (!opened_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RowStoreScanSession::OpenWorker: session not open");
  }

  std::lock_guard<std::mutex> lk(workers_mu_);
  const size_t needed = std::max(worker_id + 1, num_workers);
  if (workers_.size() < needed) {
    workers_.resize(needed);
  }

  auto w = std::make_unique<WorkerState>(opts_.exec_ctx, opts_.residual_filter);
  w->opened = true;
  w->worker_id = worker_id;
  if (!extra_stage1_types_.empty()) {
    w->extra_stage1_chunk.Initialize(extra_stage1_types_, max_batch_rows_);
  }

  workers_[worker_id] = std::move(w);
  return Status::Ok();
}

void RowStoreScanSession::CloseWorker(size_t worker_id) noexcept {
  std::lock_guard<std::mutex> lk(workers_mu_);
  if (worker_id < workers_.size() && workers_[worker_id] != nullptr) {
    ReleaseWorkerResources(workers_[worker_id].get());
    MergeWorkerStatsLocked(*workers_[worker_id]);
    workers_[worker_id].reset();
  }
}

TableScanTelemetry RowStoreScanSession::Telemetry() const {
  std::lock_guard<std::mutex> lk(workers_mu_);
  TableScanTelemetry agg = closed_telemetry_;
  for (const std::unique_ptr<WorkerState>& w : workers_) {
    if (w == nullptr) {
      continue;
    }
    agg.rows_scanned += w->telemetry.rows_scanned;
    agg.rows_filtered_pushed += w->telemetry.rows_filtered_pushed;
    agg.rows_filtered_rf += w->telemetry.rows_filtered_rf;
  }
  return agg;
}

RowStoreSessionMetrics RowStoreScanSession::Metrics() const {
  std::lock_guard<std::mutex> lk(workers_mu_);
  RowStoreSessionMetrics agg = closed_metrics_;
  for (const std::unique_ptr<WorkerState>& w : workers_) {
    if (w == nullptr) {
      continue;
    }
    agg.scan_rows += w->metrics.scan_rows;
    agg.scan_ms += w->metrics.scan_ms;
    agg.filter_rows += w->metrics.filter_rows;
    agg.filter_ms += w->metrics.filter_ms;
    agg.perf_accum.io_wait_ms += w->metrics.perf_accum.io_wait_ms;
    agg.perf_accum.multiget_calls += w->metrics.perf_accum.multiget_calls;
    agg.perf_accum.multiget_keys += w->metrics.perf_accum.multiget_keys;
    agg.perf_accum.block_cache_hits += w->metrics.perf_accum.block_cache_hits;
    agg.perf_accum.block_cache_misses +=
        w->metrics.perf_accum.block_cache_misses;
    agg.perf_accum.storage_bytes_read +=
        w->metrics.perf_accum.storage_bytes_read;
    agg.toast_fetches += w->metrics.toast_fetches;
    agg.toast_bytes_read += w->metrics.toast_bytes_read;
  }
  return agg;
}

void RowStoreScanSession::Close() noexcept {
  {
    std::lock_guard<std::mutex> lk(workers_mu_);
    for (std::unique_ptr<WorkerState>& w : workers_) {
      if (w != nullptr) {
        ReleaseWorkerResources(w.get());
        MergeWorkerStatsLocked(*w);
        w.reset();
      }
    }
    workers_.clear();
  }

  range_queue_.Close();
  serial_iter_.reset();
  serial_iter_opened_ = false;
  {
    std::lock_guard<std::mutex> lk(iter_mu_);
    shared_iter_.reset();
    iter_exhausted_ = true;
  }

  early_targets_.clear();
  late_targets_.clear();
  extra_stage1_targets_.clear();
  extra_stage1_types_.clear();
  bound_pushed_preds_.clear();
  full_schema_types_.clear();
  output_types_.clear();
  table_.reset();
  txn_ = nullptr;
  workload_budget_.reset();
  activity_ = nullptr;
  cancel_flag_ = nullptr;
  opened_ = false;
  short_circuited_ = false;
  use_two_stage_ = false;
  use_inline_pushed_filter_ = false;
  batch_decode_single_stage_ = false;
}

// =============================================================================
// Chunk Production (`NextChunk`)
// =============================================================================

Status RowStoreScanSession::NextChunk(size_t worker_id, DataChunk* out) {
  if (out == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RowStoreScanSession::NextChunk: null output chunk");
  }

  if (short_circuited_) {
    out->Reset();
    return Status::Ok();
  }

  WorkerState* w = nullptr;
  {
    std::lock_guard<std::mutex> lk(workers_mu_);
    if (worker_id < workers_.size() && workers_[worker_id] != nullptr &&
        workers_[worker_id]->opened) {
      w = workers_[worker_id].get();
    }
  }
  if (w == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RowStoreScanSession::NextChunk: worker not open");
  }

  const auto call_t0 = opts_.time_filter
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
  double call_filter_ms = 0.0;

  struct ScanTimingGuard {
    bool enabled = false;
    std::chrono::steady_clock::time_point t0;
    double* filter_ms = nullptr;
    double* scan_ms_acc = nullptr;

    ~ScanTimingGuard() noexcept {
      if (enabled) {
        const double total_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
        *scan_ms_acc += std::max(0.0, total_ms - *filter_ms);
      }
    }
  } timing_guard{opts_.time_filter, call_t0, &call_filter_ms,
                 &w->metrics.scan_ms};

  ScopedRocksPerfGuard perf_guard(opts_.collect_perf, &w->metrics.perf_accum);

  if (mode_ == Mode::SERIAL) {
    if (Status st = EnsureSerialIterOpen(); !st.ok()) {
      ReleaseWorkerResources(w);
      return st;
    }
    if (serial_iter_ == nullptr) {
      out->Reset();
      return Status::Ok();
    }
    if (!serial_iter_->status().ok()) {
      Status err = serial_iter_->status();
      ReleaseWorkerResources(w);
      return err;
    }
  }

  size_t batch_cap = max_batch_rows_;
  if (out->capacity() > 0) {
    batch_cap = std::min(batch_cap, out->capacity());
  }

  while (true) {
    if (Status st = CheckCancelled(); !st.ok()) {
      ReleaseWorkerResources(w);
      return st;
    }

    out->Reset();

    Result<FetchedBatch> fetch_res = FetchedBatch{};
    if (mode_ == Mode::SERIAL) {
      fetch_res = FetchSerialBatch(w, out, batch_cap);
    } else if (mode_ == Mode::PARALLEL_MODE_A) {
      fetch_res = FetchModeABatch(w, out, batch_cap);
    } else {
      fetch_res = FetchModeBBatch(w, batch_cap);
    }

    if (!fetch_res.ok()) {
      ReleaseWorkerResources(w);
      return fetch_res.status();
    }

    const FetchedBatch batch = fetch_res.value();
    const size_t total_seen = batch.row_count + batch.rows_rejected_inline;

    if (total_seen > 0 && workload_budget_ != nullptr) {
      workload_budget_->OnBatchCheckpoint(total_seen, /*spilled_now=*/false,
                                          &w->budget_last_clock_ns,
                                          &w->budget_chunk_counter);
    }

    if (batch.rows_rejected_inline > 0) {
      w->telemetry.rows_scanned += batch.rows_rejected_inline;
      w->telemetry.rows_filtered_pushed += batch.rows_rejected_inline;
      w->metrics.scan_rows += batch.rows_rejected_inline;
    }

    if (batch.exhausted || batch.row_count == 0) {
      w->raw_arena.Clear();
      out->Reset();
      return Status::Ok();
    }

    Result<bool> keep_res = false;
    double batch_filter_ms = 0.0;
    if (use_two_stage_) {
      keep_res = ExecuteTwoStageBatch(w, batch, out, &batch_filter_ms);
    } else {
      keep_res = FinishSingleStageChunk(w, batch, out, &batch_filter_ms);
    }

    call_filter_ms += batch_filter_ms;
    w->metrics.filter_ms += batch_filter_ms;
    w->raw_arena.Clear();

    if (!keep_res.ok()) {
      ReleaseWorkerResources(w);
      return keep_res.status();
    }
    if (!keep_res.value()) {
      continue;
    }

    return Status::Ok();
  }
}

// =============================================================================
// Private Helpers
// =============================================================================

Status RowStoreScanSession::CheckCancelled() const {
  if (opts_.exec_ctx != nullptr) {
    if (Status st = opts_.exec_ctx->CheckCancelled(); !st.ok()) {
      return st;
    }
  }
  if (activity_ != nullptr) {
    if (Status st = activity_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }
  if (cancel_flag_ != nullptr &&
      cancel_flag_->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "canceling statement due to user request");
  }
  return Status::Ok();
}

void RowStoreScanSession::BuildLateMatPlan() {
  early_targets_.clear();
  late_targets_.clear();
  extra_stage1_targets_.clear();
  extra_stage1_types_.clear();
  bound_pushed_preds_.clear();
  use_two_stage_ = false;
  use_inline_pushed_filter_ = false;

  const size_t n_proj = projected_col_indices_.size();
  std::vector<uint8_t> is_early(n_proj, 0u);

  // Map table `col_idx -> first output slot` for binding pushed predicates and
  // single-column Runtime Filters cleanly into Stage 1.
  std::vector<uint32_t> table_col_to_out_slot(
      table_->columns.size(), std::numeric_limits<uint32_t>::max());
  for (size_t out_c = 0; out_c < n_proj; ++out_c) {
    const uint32_t tcol = projected_col_indices_[out_c];
    if (tcol < table_col_to_out_slot.size() &&
        table_col_to_out_slot[tcol] == std::numeric_limits<uint32_t>::max()) {
      table_col_to_out_slot[tcol] = static_cast<uint32_t>(out_c);
    }
  }

  for (uint32_t slot : opts_.extra_early_output_slots) {
    if (slot < n_proj) {
      is_early[slot] = 1u;
    }
  }

  for (const PushedRuntimeFilter& rf : pushed_rfs_) {
    if (rf.col_idx != PushedRuntimeFilter::kCompositeColSentinel &&
        rf.col_idx < table_col_to_out_slot.size()) {
      const uint32_t slot = table_col_to_out_slot[rf.col_idx];
      if (slot < n_proj) {
        is_early[slot] = 1u;
      }
    }
  }

  // Bind pushed column predicates into projected output slots (or extra
  // Stage-1 scratch slots when the predicate column is not projected).
  std::vector<uint32_t> table_col_to_extra_slot(
      table_->columns.size(), std::numeric_limits<uint32_t>::max());
  for (size_t pi = 0; pi < pushed_predicates_.size(); ++pi) {
    const PushedColumnPredicate& pred = pushed_predicates_[pi];
    if (pred.col_idx >= table_->columns.size()) {
      continue;
    }

    const uint32_t out_slot = table_col_to_out_slot[pred.col_idx];
    if (out_slot < n_proj) {
      is_early[out_slot] = 1u;
      bound_pushed_preds_.push_back(BoundPushedPred{pi, out_slot, false});
    } else {
      uint32_t extra_slot = table_col_to_extra_slot[pred.col_idx];
      if (extra_slot == std::numeric_limits<uint32_t>::max()) {
        extra_slot = static_cast<uint32_t>(extra_stage1_targets_.size());
        table_col_to_extra_slot[pred.col_idx] = extra_slot;
        extra_stage1_targets_.push_back(
            ProjectedColumnTarget{pred.col_idx, extra_slot});
        extra_stage1_types_.push_back(table_->columns[pred.col_idx].type);
      }
      bound_pushed_preds_.push_back(BoundPushedPred{pi, extra_slot, true});
    }
  }

  if (opts_.residual_filter != nullptr) {
    VisitPhysicalExpr(*opts_.residual_filter, [&](const PhysicalExpr& e) {
      if (e.kind == PhysicalExprKind::COLUMN_REF) {
        const auto& col = static_cast<const PhysicalColumnRefExpr&>(e);
        if (col.col_idx < n_proj) {
          is_early[col.col_idx] = 1u;
        }
      }
    });
  }

  const bool has_any_filter = !bound_pushed_preds_.empty() ||
                              !pushed_rfs_.empty() ||
                              opts_.residual_filter != nullptr;
  auto has_unskipped_toast_proj = [&]() -> bool {
    if (table_ == nullptr || !table_->HasToastEligibleColumn()) {
      return false;
    }
    for (uint32_t col_idx : projected_col_indices_) {
      if (col_idx < table_->columns.size() &&
          IsToastEligibleType(table_->columns[col_idx].type.id) &&
          !(col_idx < opts_.skip_detoast_columns.size() &&
            opts_.skip_detoast_columns[col_idx] != 0)) {
        return true;
      }
    }
    return false;
  };

  if (!has_any_filter) {
    batch_decode_single_stage_ = has_unskipped_toast_proj();
    return;
  }

  early_targets_.reserve(n_proj);
  late_targets_.reserve(n_proj);
  for (size_t out_c = 0; out_c < n_proj; ++out_c) {
    ProjectedColumnTarget tgt{projected_col_indices_[out_c],
                              static_cast<uint32_t>(out_c)};
    if (is_early[out_c] != 0u) {
      early_targets_.push_back(tgt);
    } else {
      late_targets_.push_back(tgt);
    }
  }

  use_two_stage_ = !late_targets_.empty();

  // Inline Stage-1 pushed-predicate rejection runs BEFORE `RawRowArena::Append`
  // whenever pushed predicates exist and no Runtime Filters need pre-predicate
  // RF row accounting, preventing Stage-1 rejected rows from ever copying or
  // decoding unprojected/deferred wide payload columns.
  use_inline_pushed_filter_ =
      !bound_pushed_preds_.empty() && pushed_rfs_.empty();

  // When scanning a table with projected TOAST-eligible columns in single-stage
  // mode (no Stage-2 deferral and no inline pre-arena filter), stage raw rows
  // into `RawRowArena` first so `FinishSingleStageChunk` issues one batched
  // `MultiGetBlobs` call per chunk instead of per-row `GetBlob` lookups.
  batch_decode_single_stage_ = !use_two_stage_ && !use_inline_pushed_filter_ &&
                               has_unskipped_toast_proj();
}

Status RowStoreScanSession::EnsureSerialIterOpen() {
  if (serial_iter_opened_) {
    return Status::Ok();
  }

  serial_iter_opened_ = true;
  serial_iter_ = txn_->ScanRange(narrowed_start_, narrowed_end_,
                                 ScanDirection::FORWARD, read_opts_, activity_);
  if (!serial_iter_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RowStoreScanSession failed to open MVCC range iterator");
  }
  return serial_iter_->status();
}

bool RowStoreScanSession::EvalInlinePushedPreds(const DataChunk& dst,
                                                const DataChunk& extra_chunk,
                                                size_t row_pos) const {
  const uint32_t r = static_cast<uint32_t>(row_pos);
  for (const BoundPushedPred& bp : bound_pushed_preds_) {
    const Vector& vec = bp.in_extra_scratch ? extra_chunk.data(bp.slot_idx)
                                            : dst.data(bp.slot_idx);
    if (!EvalPushedPredicateOnRow(pushed_predicates_[bp.pred_idx], vec, r)) {
      return false;
    }
  }
  return true;
}

Result<RowStoreScanSession::FetchedBatch> RowStoreScanSession::FetchSerialBatch(
    WorkerState* w, DataChunk* dst, size_t cap) {
  // Dynamic cache-bypass switch: if runtime MLFQ demotion tripped on a prior
  // batch while scanning with `fill_cache == true`, seamlessly reopen the
  // forward iterator from the next unread key with `kOlapScanReadOptions`.
  if (!opts_.has_read_opts_override && read_opts_.fill_cache &&
      opts_.exec_ctx != nullptr && opts_.exec_ctx->IsWorkloadDemoted() &&
      serial_iter_ != nullptr && serial_iter_->Valid()) {
    std::string resume_key(serial_iter_->LogicalKey());
    read_opts_ = kOlapScanReadOptions;
    serial_iter_ =
        txn_->ScanRangeNoSsi(resume_key, narrowed_end_, ScanDirection::FORWARD,
                             read_opts_, activity_);
    if (!serial_iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowStoreScanSession failed to reopen demoted MVCC range iterator");
    }
    if (!serial_iter_->status().ok()) {
      return serial_iter_->status();
    }
  }

  RawRowArena* arena = &w->raw_arena;
  size_t rejected_inline = 0;

  if (use_two_stage_) {
    arena->Clear();
    if (Status st = arena->ReserveRows(std::min<size_t>(cap, 16u)); !st.ok()) {
      return st;
    }
    if (!extra_stage1_targets_.empty()) {
      w->extra_stage1_chunk.Reset();
    }

    const size_t soft_limit = ComputeRowStoreSoftArenaLimit(
        arena->bytes.pool(), RawRowArena::kMaxRetainedBytes);
    TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                    read_opts_);
    auto flush_toast = [&]() noexcept {
      w->metrics.toast_fetches += toast_resolver.toast_fetches();
      w->metrics.toast_bytes_read += toast_resolver.toast_bytes();
      toast_resolver.ResetTelemetry();
    };

    while (arena->size() < cap && serial_iter_->Valid()) {
      const std::string_view val = serial_iter_->Value();
      const size_t dst_row = arena->size();

      if (!use_inline_pushed_filter_ && !arena->empty() &&
          arena->bytes.size() + val.size() > soft_limit) {
        break;
      }

      if (Status st = DecodeLiveRowColumnsToChunk(
              val, *table_, full_schema_types_, early_targets_, dst, dst_row,
              &toast_resolver, opts_.skip_detoast_columns);
          !st.ok()) {
        flush_toast();
        return st;
      }
      if (!extra_stage1_targets_.empty()) {
        if (Status st = DecodeLiveRowColumnsToChunk(
                val, *table_, full_schema_types_, extra_stage1_targets_,
                &w->extra_stage1_chunk, dst_row, &toast_resolver,
                opts_.skip_detoast_columns);
            !st.ok()) {
          flush_toast();
          return st;
        }
      }

      if (use_inline_pushed_filter_ &&
          !EvalInlinePushedPreds(*dst, w->extra_stage1_chunk, dst_row)) {
        // Stage-1 rejected row: skip copying raw wide payload bytes into
        // `RawRowArena` and never decode deferred late columns!
        ++rejected_inline;
        serial_iter_->Next();
        if (!serial_iter_->status().ok()) {
          flush_toast();
          return serial_iter_->status();
        }
        continue;
      }

      if (use_inline_pushed_filter_ && !arena->empty() &&
          arena->bytes.size() + val.size() > soft_limit) {
        break;
      }

      if (Status st = arena->Append(val); !st.ok()) {
        if (!arena->empty() && st.sql_state() == SqlState::OUT_OF_MEMORY) {
          break;
        }
        flush_toast();
        return st;
      }

      serial_iter_->Next();
      if (!serial_iter_->status().ok()) {
        flush_toast();
        return serial_iter_->status();
      }
    }
    flush_toast();

    if (arena->empty()) {
      serial_iter_.reset();
      return FetchedBatch{0, rejected_inline, true, true};
    }
    return FetchedBatch{arena->size(), rejected_inline,
                        /*early_already_decoded=*/true, /*exhausted=*/false};
  }

  // Path B (batched TOAST): stage raw compact `cf_data` rows into `RawRowArena`
  // so `FinishSingleStageChunk` resolves external TOAST pointers in one batched
  // `MultiGetBlobs` call per chunk.
  if (batch_decode_single_stage_) {
    arena->Clear();
    if (Status st = arena->ReserveRows(std::min<size_t>(cap, 16u)); !st.ok()) {
      return st;
    }
    const size_t soft_limit = ComputeRowStoreSoftArenaLimit(
        arena->bytes.pool(), RawRowArena::kMaxRetainedBytes);

    while (arena->size() < cap && serial_iter_->Valid()) {
      const std::string_view val = serial_iter_->Value();
      if (!arena->empty() && arena->bytes.size() + val.size() > soft_limit) {
        break;
      }
      if (Status st = arena->Append(val); !st.ok()) {
        if (!arena->empty() && st.sql_state() == SqlState::OUT_OF_MEMORY) {
          break;
        }
        return st;
      }
      serial_iter_->Next();
      if (!serial_iter_->status().ok()) {
        return serial_iter_->status();
      }
    }

    if (arena->empty()) {
      serial_iter_.reset();
      return FetchedBatch{0, 0, /*early_already_decoded=*/false,
                          /*exhausted=*/true};
    }
    return FetchedBatch{arena->size(), 0, /*early_already_decoded=*/false,
                        /*exhausted=*/false};
  }

  // Path B: single-stage direct decode of all projected columns (with optional
  // inline Stage-1 pushed predicate evaluation when `use_inline_pushed_filter_`
  // is active).
  if (!extra_stage1_targets_.empty()) {
    w->extra_stage1_chunk.Reset();
  }
  TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                  read_opts_);
  auto flush_toast = [&]() noexcept {
    w->metrics.toast_fetches += toast_resolver.toast_fetches();
    w->metrics.toast_bytes_read += toast_resolver.toast_bytes();
    toast_resolver.ResetTelemetry();
  };
  size_t row_count = 0;
  while (row_count < cap && serial_iter_->Valid()) {
    const std::string_view val = serial_iter_->Value();
    if (Status st = DecodeLiveRowToChunk(
            val, *table_, full_schema_types_, projected_col_indices_, dst,
            row_count, &toast_resolver, opts_.skip_detoast_columns);
        !st.ok()) {
      flush_toast();
      return st;
    }
    if (!extra_stage1_targets_.empty()) {
      if (Status st = DecodeLiveRowColumnsToChunk(
              val, *table_, full_schema_types_, extra_stage1_targets_,
              &w->extra_stage1_chunk, row_count, &toast_resolver,
              opts_.skip_detoast_columns);
          !st.ok()) {
        flush_toast();
        return st;
      }
    }

    if (use_inline_pushed_filter_ &&
        !EvalInlinePushedPreds(*dst, w->extra_stage1_chunk, row_count)) {
      ++rejected_inline;
      serial_iter_->Next();
      if (!serial_iter_->status().ok()) {
        flush_toast();
        return serial_iter_->status();
      }
      continue;
    }

    ++row_count;
    serial_iter_->Next();
    if (!serial_iter_->status().ok()) {
      flush_toast();
      return serial_iter_->status();
    }
  }
  flush_toast();

  if (row_count == 0) {
    serial_iter_.reset();
    return FetchedBatch{0, rejected_inline, true, true};
  }
  return FetchedBatch{row_count, rejected_inline,
                      /*early_already_decoded=*/true, /*exhausted=*/false};
}

Status RowStoreScanSession::EnsureModeARangeValid(WorkerState* w) {
  while (w->range_iter == nullptr || !w->range_iter->Valid() ||
         w->range_iter->LogicalKey() >= w->local_end) {
    if (w->range_iter != nullptr && !w->range_iter->status().ok()) {
      return w->range_iter->status();
    }
    w->range_iter.reset();
    if (w->range_active) {
      w->range_active = false;
      range_queue_.MarkWorkerInactive(static_cast<uint32_t>(w->worker_id));
    }

    KeyRange rng;
    if (!range_queue_.ClaimRange(static_cast<uint32_t>(w->worker_id), &rng)) {
      return Status::Ok();
    }

    w->range_active = true;
    w->local_end = rng.end_key;
    w->rows_in_range = 0;

    ScanReadOptions range_opts = read_opts_;
    if (!opts_.has_read_opts_override && range_opts.fill_cache &&
        opts_.exec_ctx != nullptr && opts_.exec_ctx->IsWorkloadDemoted()) {
      range_opts = kOlapScanReadOptions;
    }
    w->range_iter_fill_cache = range_opts.fill_cache;

    w->range_iter =
        txn_->ScanRangeNoSsi(rng.start_key, rng.end_key, ScanDirection::FORWARD,
                             range_opts, activity_);
    if (!w->range_iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowStoreScanSession failed to open Mode A MVCC range iterator");
    }
    if (!w->range_iter->status().ok()) {
      return w->range_iter->status();
    }
  }
  return Status::Ok();
}

Result<RowStoreScanSession::FetchedBatch> RowStoreScanSession::FetchModeABatch(
    WorkerState* w, DataChunk* dst, size_t cap) {
  // Dynamic mid-range cache-bypass switch on runtime MLFQ demotion.
  if (!opts_.has_read_opts_override && w->range_iter_fill_cache &&
      opts_.exec_ctx != nullptr && opts_.exec_ctx->IsWorkloadDemoted() &&
      w->range_iter != nullptr && w->range_iter->Valid() &&
      w->range_iter->LogicalKey() < w->local_end) {
    std::string resume_key(w->range_iter->LogicalKey());
    w->range_iter_fill_cache = false;
    w->range_iter =
        txn_->ScanRangeNoSsi(resume_key, w->local_end, ScanDirection::FORWARD,
                             kOlapScanReadOptions, activity_);
    if (!w->range_iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowStoreScanSession failed to reopen demoted Mode A iterator");
    }
    if (!w->range_iter->status().ok()) {
      return w->range_iter->status();
    }
  }

  RawRowArena* arena = &w->raw_arena;
  size_t mode_a_soft_limit = RawRowArena::kMaxRetainedBytes;
  if (use_two_stage_ || batch_decode_single_stage_) {
    arena->Clear();
    if (Status st = arena->ReserveRows(std::min<size_t>(cap, 16u)); !st.ok()) {
      return st;
    }
    mode_a_soft_limit = ComputeRowStoreSoftArenaLimit(
        arena->bytes.pool(), RawRowArena::kMaxRetainedBytes);
  }
  if (!extra_stage1_targets_.empty()) {
    w->extra_stage1_chunk.Reset();
  }

  size_t row_count = 0;
  size_t rejected_inline = 0;
  TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                  read_opts_);
  auto flush_toast = [&]() noexcept {
    w->metrics.toast_fetches += toast_resolver.toast_fetches();
    w->metrics.toast_bytes_read += toast_resolver.toast_bytes();
    toast_resolver.ResetTelemetry();
  };

  while (row_count < cap) {
    if (Status st = EnsureModeARangeValid(w); !st.ok()) {
      flush_toast();
      return st;
    }
    if (w->range_iter == nullptr || !w->range_iter->Valid()) {
      break;
    }

    const std::string_view val = w->range_iter->Value();
    if (use_two_stage_) {
      if (!use_inline_pushed_filter_ && !arena->empty() &&
          arena->bytes.size() + val.size() > mode_a_soft_limit) {
        break;
      }
      if (Status st = DecodeLiveRowColumnsToChunk(
              val, *table_, full_schema_types_, early_targets_, dst, row_count,
              &toast_resolver, opts_.skip_detoast_columns);
          !st.ok()) {
        flush_toast();
        return st;
      }
      if (!extra_stage1_targets_.empty()) {
        if (Status st = DecodeLiveRowColumnsToChunk(
                val, *table_, full_schema_types_, extra_stage1_targets_,
                &w->extra_stage1_chunk, row_count, &toast_resolver,
                opts_.skip_detoast_columns);
            !st.ok()) {
          flush_toast();
          return st;
        }
      }

      if (use_inline_pushed_filter_ &&
          !EvalInlinePushedPreds(*dst, w->extra_stage1_chunk, row_count)) {
        ++rejected_inline;
        ++w->rows_in_range;
        w->range_iter->Next();
        if (!w->range_iter->status().ok()) {
          flush_toast();
          return w->range_iter->status();
        }
        continue;
      }

      if (use_inline_pushed_filter_ && !arena->empty() &&
          arena->bytes.size() + val.size() > mode_a_soft_limit) {
        break;
      }

      if (Status st = arena->Append(val); !st.ok()) {
        if (!arena->empty() && st.sql_state() == SqlState::OUT_OF_MEMORY) {
          break;
        }
        flush_toast();
        return st;
      }
    } else if (batch_decode_single_stage_) {
      if (!arena->empty() &&
          arena->bytes.size() + val.size() > mode_a_soft_limit) {
        break;
      }
      if (Status st = arena->Append(val); !st.ok()) {
        if (!arena->empty() && st.sql_state() == SqlState::OUT_OF_MEMORY) {
          break;
        }
        flush_toast();
        return st;
      }
    } else {
      if (Status st = DecodeLiveRowToChunk(
              val, *table_, full_schema_types_, projected_col_indices_, dst,
              row_count, &toast_resolver, opts_.skip_detoast_columns);
          !st.ok()) {
        flush_toast();
        return st;
      }
      if (!extra_stage1_targets_.empty()) {
        if (Status st = DecodeLiveRowColumnsToChunk(
                val, *table_, full_schema_types_, extra_stage1_targets_,
                &w->extra_stage1_chunk, row_count, &toast_resolver,
                opts_.skip_detoast_columns);
            !st.ok()) {
          flush_toast();
          return st;
        }
      }

      if (use_inline_pushed_filter_ &&
          !EvalInlinePushedPreds(*dst, w->extra_stage1_chunk, row_count)) {
        ++rejected_inline;
        ++w->rows_in_range;
        w->range_iter->Next();
        if (!w->range_iter->status().ok()) {
          flush_toast();
          return w->range_iter->status();
        }
        continue;
      }
    }

    ++row_count;
    ++w->rows_in_range;
    w->range_iter->Next();
    if (!w->range_iter->status().ok()) {
      flush_toast();
      return w->range_iter->status();
    }
  }
  flush_toast();

  // Chunk-boundary dynamic work-stealing split check.
  if (w->range_active && w->range_iter != nullptr && w->range_iter->Valid() &&
      w->range_iter->LogicalKey() < w->local_end) {
    range_queue_.MaybeSplitActive(static_cast<uint32_t>(w->worker_id),
                                  w->range_iter->LogicalKey(), &w->local_end,
                                  w->rows_in_range);
  }

  return FetchedBatch{row_count, rejected_inline,
                      /*early_already_decoded=*/!batch_decode_single_stage_,
                      /*exhausted=*/(row_count == 0)};
}

Result<RowStoreScanSession::FetchedBatch> RowStoreScanSession::FetchModeBBatch(
    WorkerState* w, size_t cap) {
  RawRowArena* arena = &w->raw_arena;
  arena->Clear();
  {
    std::lock_guard<std::mutex> lk(iter_mu_);
    if (iter_exhausted_ || shared_iter_ == nullptr) {
      return FetchedBatch{0, 0, false, true};
    }
    if (!shared_iter_->status().ok()) {
      Status err = shared_iter_->status();
      shared_iter_.reset();
      iter_exhausted_ = true;
      return err;
    }

    // Dynamic Mode B cache-bypass switch under `iter_mu_`.
    if (!opts_.has_read_opts_override && read_opts_.fill_cache &&
        opts_.exec_ctx != nullptr && opts_.exec_ctx->IsWorkloadDemoted() &&
        shared_iter_->Valid()) {
      std::string resume_key(shared_iter_->LogicalKey());
      read_opts_ = kOlapScanReadOptions;
      shared_iter_ =
          txn_->ScanRangeNoSsi(resume_key, narrowed_end_,
                               ScanDirection::FORWARD, read_opts_, activity_);
      if (!shared_iter_) {
        iter_exhausted_ = true;
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RowStoreScanSession failed to reopen demoted Mode B iterator");
      }
      if (!shared_iter_->status().ok()) {
        Status err = shared_iter_->status();
        shared_iter_.reset();
        iter_exhausted_ = true;
        return err;
      }
    }

    if (Status st = arena->ReserveRows(std::min<size_t>(cap, 16u)); !st.ok()) {
      return st;
    }
    const size_t mode_b_soft_bytes = ComputeRowStoreSoftArenaLimit(
        arena->bytes.pool(), std::numeric_limits<size_t>::max());

    while (arena->size() < cap && shared_iter_->Valid()) {
      const std::string_view val = shared_iter_->Value();
      if (!arena->empty() &&
          arena->bytes.size() + val.size() > mode_b_soft_bytes) {
        break;
      }
      if (Status st = arena->Append(val); !st.ok()) {
        if (!arena->empty() && st.sql_state() == SqlState::OUT_OF_MEMORY) {
          break;
        }
        return st;
      }
      shared_iter_->Next();
      if (!shared_iter_->status().ok()) {
        Status err = shared_iter_->status();
        shared_iter_.reset();
        iter_exhausted_ = true;
        return err;
      }
    }

    if (!shared_iter_->Valid()) {
      shared_iter_.reset();
      iter_exhausted_ = true;
    }
  }

  return FetchedBatch{arena->size(), 0, /*early_already_decoded=*/false,
                      /*exhausted=*/arena->empty()};
}

Result<bool> RowStoreScanSession::ExecuteTwoStageBatch(
    WorkerState* w, const FetchedBatch& batch, DataChunk* chunk,
    double* call_filter_ms) {
  const RawRowArena& raw_arena = w->raw_arena;
  const size_t row_count = raw_arena.size();
  const bool need_batch_pushed =
      !bound_pushed_preds_.empty() &&
      (!batch.early_already_decoded || !use_inline_pushed_filter_);

  if (!batch.early_already_decoded) {
    if (!extra_stage1_targets_.empty()) {
      w->extra_stage1_chunk.Reset();
    }
    std::vector<std::string_view> row_views;
    row_views.reserve(row_count);
    for (size_t r = 0; r < row_count; ++r) {
      row_views.push_back(raw_arena.Row(r));
    }
    TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                    read_opts_);
    Status st = DecodeLiveRowBatchColumnsToChunk(
        row_views, *table_, full_schema_types_, early_targets_, chunk,
        &toast_resolver, opts_.skip_detoast_columns);
    if (st.ok() && !extra_stage1_targets_.empty()) {
      st = DecodeLiveRowBatchColumnsToChunk(
          row_views, *table_, full_schema_types_, extra_stage1_targets_,
          &w->extra_stage1_chunk, &toast_resolver, opts_.skip_detoast_columns);
    }
    w->metrics.toast_fetches += toast_resolver.toast_fetches();
    w->metrics.toast_bytes_read += toast_resolver.toast_bytes();
    if (!st.ok()) {
      return st;
    }
  }

  chunk->SetCardinality(row_count);
  if (!extra_stage1_targets_.empty()) {
    w->extra_stage1_chunk.SetCardinality(row_count);
  }
  w->telemetry.rows_scanned += row_count;

  std::array<uint32_t, kStandardVectorSize> raw_idx_a;
  std::array<uint32_t, kStandardVectorSize> raw_idx_b;
  size_t cur_count = row_count;

  // 1. Run pushed Runtime Filters first so RF telemetry matches pre-predicate
  //    probe counts accurately.
  if (!pushed_rfs_.empty()) {
    SelectionVector rf_sel;
    uint32_t rf_out_count = 0;
    RunPushedRuntimeFilterCascade(pushed_rfs_, *chunk,
                                  static_cast<uint32_t>(row_count), &rf_sel,
                                  &rf_out_count);
    w->telemetry.rows_filtered_rf += (row_count - rf_out_count);
    w->metrics.scan_rows += rf_out_count;
    cur_count = rf_out_count;
    if (cur_count == 0) {
      return false;
    }

    if (cur_count < row_count && !rf_sel.empty()) {
      for (const ProjectedColumnTarget& t : early_targets_) {
        chunk->data(t.out_col_idx).Slice(rf_sel, cur_count);
      }
      chunk->SetCardinality(cur_count);
      if (!extra_stage1_targets_.empty()) {
        w->extra_stage1_chunk.Slice(rf_sel, cur_count);
      }
      for (size_t i = 0; i < cur_count; ++i) {
        raw_idx_a[i] = rf_sel.indices[i];
      }
    } else {
      for (size_t i = 0; i < cur_count; ++i) {
        raw_idx_a[i] = static_cast<uint32_t>(i);
      }
    }
  } else {
    w->metrics.scan_rows += row_count;
    for (size_t i = 0; i < row_count; ++i) {
      raw_idx_a[i] = static_cast<uint32_t>(i);
    }
  }

  const uint32_t* cur_raw_idx = raw_idx_a.data();

  // 2. Run pushed column predicates on batch when not already filtered inline
  //    (parallel Mode B or scans combining RFs + pushed predicates).
  if (need_batch_pushed) {
    const auto t0 = opts_.time_filter ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    SelectionVector pred_sel;
    uint32_t pred_count = static_cast<uint32_t>(cur_count);
    for (const BoundPushedPred& bp : bound_pushed_preds_) {
      const Vector& vec = bp.in_extra_scratch
                              ? w->extra_stage1_chunk.data(bp.slot_idx)
                              : chunk->data(bp.slot_idx);
      const uint32_t before = pred_count;
      EvalPushedPredicateOnVector(pushed_predicates_[bp.pred_idx], vec,
                                  static_cast<uint32_t>(cur_count), &pred_sel,
                                  &pred_count);
      w->telemetry.rows_filtered_pushed += (before - pred_count);
      if (pred_count == 0) {
        break;
      }
    }
    if (opts_.time_filter) {
      const auto t1 = std::chrono::steady_clock::now();
      *call_filter_ms +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    if (pred_count == 0) {
      return false;
    }

    if (pred_count < cur_count && !pred_sel.empty()) {
      for (const ProjectedColumnTarget& t : early_targets_) {
        chunk->data(t.out_col_idx).Slice(pred_sel, pred_count);
      }
      chunk->SetCardinality(pred_count);
      for (size_t i = 0; i < pred_count; ++i) {
        raw_idx_b[i] = cur_raw_idx[pred_sel.indices[i]];
      }
      cur_raw_idx = raw_idx_b.data();
      cur_count = pred_count;
    }
  }

  // 3. Run residual `PhysicalExpr` filter (if any).
  size_t final_count = cur_count;
  const uint32_t* final_raw_idx = cur_raw_idx;
  std::array<uint32_t, kStandardVectorSize> raw_idx_c;

  if (w->filter_exec.expression_count() == 1) {
    Result<size_t> sel_res = 0u;
    if (opts_.time_filter) {
      const auto t0 = std::chrono::steady_clock::now();
      sel_res = w->filter_exec.Select(*chunk, &w->filter_sel);
      const auto t1 = std::chrono::steady_clock::now();
      *call_filter_ms +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
      sel_res = w->filter_exec.Select(*chunk, &w->filter_sel);
    }

    if (!sel_res.ok()) {
      return sel_res.status();
    }

    final_count = sel_res.value();
    if (final_count == 0) {
      return false;
    }

    if (final_count < cur_count) {
      for (const ProjectedColumnTarget& t : early_targets_) {
        chunk->data(t.out_col_idx).Slice(w->filter_sel, final_count);
      }
      chunk->SetCardinality(final_count);
      for (size_t i = 0; i < final_count; ++i) {
        raw_idx_c[i] = cur_raw_idx[w->filter_sel.indices[i]];
      }
      final_raw_idx = raw_idx_c.data();
    }
  }

  w->metrics.filter_rows += final_count;

  // 4. Stage 2: batch-decode deferred late payload columns ONLY for surviving
  //    rows so all external TOAST pointers resolve in one `MultiGetBlobs` call.
  std::vector<std::string_view> survivor_views;
  survivor_views.reserve(final_count);
  for (size_t i = 0; i < final_count; ++i) {
    survivor_views.push_back(raw_arena.Row(final_raw_idx[i]));
  }
  TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                  read_opts_);
  Status late_st = DecodeLiveRowBatchColumnsToChunk(
      survivor_views, *table_, full_schema_types_, late_targets_, chunk,
      &toast_resolver, opts_.skip_detoast_columns);
  w->metrics.toast_fetches += toast_resolver.toast_fetches();
  w->metrics.toast_bytes_read += toast_resolver.toast_bytes();
  if (!late_st.ok()) {
    return late_st;
  }

  return true;
}

Result<bool> RowStoreScanSession::FinishSingleStageChunk(
    WorkerState* w, const FetchedBatch& batch, DataChunk* chunk,
    double* call_filter_ms) {
  const size_t row_count = batch.row_count;
  const bool need_batch_pushed =
      !bound_pushed_preds_.empty() &&
      (!batch.early_already_decoded || !use_inline_pushed_filter_);

  if (!batch.early_already_decoded) {
    if (!extra_stage1_targets_.empty()) {
      w->extra_stage1_chunk.Reset();
    }
    std::vector<std::string_view> row_views;
    row_views.reserve(w->raw_arena.size());
    for (size_t i = 0; i < w->raw_arena.size(); ++i) {
      row_views.push_back(w->raw_arena.Row(i));
    }
    TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                    read_opts_);
    Status dec_st = DecodeLiveRowBatchToChunk(
        row_views, *table_, full_schema_types_, projected_col_indices_, chunk,
        &toast_resolver, opts_.skip_detoast_columns);
    if (dec_st.ok() && !extra_stage1_targets_.empty()) {
      dec_st = DecodeLiveRowBatchColumnsToChunk(
          row_views, *table_, full_schema_types_, extra_stage1_targets_,
          &w->extra_stage1_chunk, &toast_resolver, opts_.skip_detoast_columns);
    }
    w->metrics.toast_fetches += toast_resolver.toast_fetches();
    w->metrics.toast_bytes_read += toast_resolver.toast_bytes();
    if (!dec_st.ok()) {
      return dec_st;
    }
  }

  chunk->SetCardinality(row_count);
  if (!extra_stage1_targets_.empty()) {
    w->extra_stage1_chunk.SetCardinality(row_count);
  }
  w->telemetry.rows_scanned += row_count;

  size_t cur_count = row_count;

  if (!pushed_rfs_.empty()) {
    SelectionVector rf_sel;
    uint32_t rf_out_count = 0;
    RunPushedRuntimeFilterCascade(pushed_rfs_, *chunk,
                                  static_cast<uint32_t>(row_count), &rf_sel,
                                  &rf_out_count);
    w->telemetry.rows_filtered_rf += (row_count - rf_out_count);
    w->metrics.scan_rows += rf_out_count;
    cur_count = rf_out_count;
    if (cur_count == 0) {
      chunk->Reset();
      return false;
    }
    if (cur_count < row_count && !rf_sel.empty()) {
      chunk->Slice(rf_sel, cur_count);
      if (!extra_stage1_targets_.empty()) {
        w->extra_stage1_chunk.Slice(rf_sel, cur_count);
      }
    }
  } else {
    w->metrics.scan_rows += row_count;
  }

  if (need_batch_pushed) {
    const auto t0 = opts_.time_filter ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    SelectionVector pred_sel;
    uint32_t pred_count = static_cast<uint32_t>(cur_count);
    for (const BoundPushedPred& bp : bound_pushed_preds_) {
      const Vector& vec = bp.in_extra_scratch
                              ? w->extra_stage1_chunk.data(bp.slot_idx)
                              : chunk->data(bp.slot_idx);
      const uint32_t before = pred_count;
      EvalPushedPredicateOnVector(pushed_predicates_[bp.pred_idx], vec,
                                  static_cast<uint32_t>(cur_count), &pred_sel,
                                  &pred_count);
      w->telemetry.rows_filtered_pushed += (before - pred_count);
      if (pred_count == 0) {
        break;
      }
    }
    if (opts_.time_filter) {
      const auto t1 = std::chrono::steady_clock::now();
      *call_filter_ms +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    if (pred_count == 0) {
      chunk->Reset();
      return false;
    }
    if (pred_count < cur_count && !pred_sel.empty()) {
      chunk->Slice(pred_sel, pred_count);
      cur_count = pred_count;
    }
  }

  if (w->filter_exec.expression_count() == 1) {
    Result<size_t> sel_res = 0u;
    if (opts_.time_filter) {
      const auto t0 = std::chrono::steady_clock::now();
      sel_res = w->filter_exec.Select(*chunk, &w->filter_sel);
      const auto t1 = std::chrono::steady_clock::now();
      *call_filter_ms +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
      sel_res = w->filter_exec.Select(*chunk, &w->filter_sel);
    }

    if (!sel_res.ok()) {
      return sel_res.status();
    }

    const size_t final_count = sel_res.value();
    if (final_count == 0) {
      chunk->Reset();
      return false;
    }
    if (final_count < cur_count) {
      chunk->Slice(w->filter_sel, final_count);
      cur_count = final_count;
    }
  }

  w->metrics.filter_rows += cur_count;
  return true;
}

void RowStoreScanSession::ReleaseWorkerResources(WorkerState* w) noexcept {
  if (w == nullptr) {
    return;
  }
  w->range_iter.reset();
  if (w->range_active && mode_ == Mode::PARALLEL_MODE_A) {
    w->range_active = false;
    range_queue_.MarkWorkerInactive(static_cast<uint32_t>(w->worker_id));
  }
  w->raw_arena.Release();
}

void RowStoreScanSession::MergeWorkerStatsLocked(
    const WorkerState& w) noexcept {
  closed_telemetry_.rows_scanned += w.telemetry.rows_scanned;
  closed_telemetry_.rows_filtered_pushed += w.telemetry.rows_filtered_pushed;
  closed_telemetry_.rows_filtered_rf += w.telemetry.rows_filtered_rf;

  closed_metrics_.scan_rows += w.metrics.scan_rows;
  closed_metrics_.scan_ms += w.metrics.scan_ms;
  closed_metrics_.filter_rows += w.metrics.filter_rows;
  closed_metrics_.filter_ms += w.metrics.filter_ms;
  closed_metrics_.perf_accum.io_wait_ms += w.metrics.perf_accum.io_wait_ms;
  closed_metrics_.perf_accum.multiget_calls +=
      w.metrics.perf_accum.multiget_calls;
  closed_metrics_.perf_accum.multiget_keys +=
      w.metrics.perf_accum.multiget_keys;
  closed_metrics_.perf_accum.block_cache_hits +=
      w.metrics.perf_accum.block_cache_hits;
  closed_metrics_.perf_accum.block_cache_misses +=
      w.metrics.perf_accum.block_cache_misses;
  closed_metrics_.perf_accum.storage_bytes_read +=
      w.metrics.perf_accum.storage_bytes_read;
  closed_metrics_.toast_fetches += w.metrics.toast_fetches;
  closed_metrics_.toast_bytes_read += w.metrics.toast_bytes_read;
}

}  // namespace rocksql
