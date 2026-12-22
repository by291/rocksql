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
//     encoded Primary Key byte keys governed by `OperatorMemoryPool::TryReserve`.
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
#include "execution/spill_telemetry.hpp"
#include "execution/tuple_utils.hpp"
#include "runtime/sorted_spill_file.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 1024;

[[nodiscard]] uint64_t PkKeyTrackedBytes(const std::string& pk_key) noexcept {
  return static_cast<uint64_t>(sizeof(std::string) + pk_key.capacity());
}

[[nodiscard]] SpillEngine* ResolveMisSpillEngine(
    const ExecContext* ctx, std::string* out_dir) noexcept {
  if (ctx == nullptr) {
    return nullptr;
  }
  SpillEngine* engine = SpillEngineForExec(ctx);
  if (engine == nullptr) {
    return nullptr;
  }
  if (!engine->spill_dir().empty()) {
    if (out_dir != nullptr) {
      *out_dir = engine->spill_dir();
    }
    return engine;
  }
  if (!ctx->config.effective_spill_dir().empty()) {
    if (out_dir != nullptr) {
      *out_dir = ctx->config.effective_spill_dir();
    }
    return engine;
  }
  return nullptr;
}

}  // namespace

struct PhysicalMultiIndexScan::MultiIndexSpillState {
  struct VecMemorySource final : public SpillMergeCursor::MemorySource {
    std::vector<std::string> keys;
    size_t idx = 0;

    [[nodiscard]] bool Valid() const noexcept override {
      return idx < keys.size();
    }
    [[nodiscard]] std::string_view Key() const noexcept override {
      return keys[idx];
    }
    void Next() override { ++idx; }
  };

  // `BITMAP_OR` spilled runs + optional sorted in-memory tail + dedup cursor.
  SortedSpillFile or_file;
  uint8_t or_file_configured = 0;
  std::unique_ptr<VecMemorySource> or_mem_source;
  std::unique_ptr<SpillMergeCursor> or_cursor;
  bool has_prev_or_pk = false;
  std::string prev_or_pk;

  // `BITMAP_AND` per-branch spilled runs + in-memory tails + intersection state.
  std::vector<SortedSpillFile> branch_files;
  std::vector<uint8_t> branch_files_configured;
  std::vector<VecMemorySource> branch_mem_sources;
  std::vector<std::unique_ptr<SpillMergeCursor>> branch_cursors;
  bool intersection_init = false;
  bool intersection_exhausted = false;
  std::vector<std::string> branch_cur_keys;
  std::vector<uint8_t> branch_valid;

  void Reset() noexcept {
    // Destroy cursors strictly BEFORE resetting backing `SortedSpillFile`s.
    or_cursor.reset();
    or_mem_source.reset();
    or_file.Reset();
    or_file_configured = 0;

    branch_cursors.clear();
    branch_mem_sources.clear();
    for (SortedSpillFile& f : branch_files) {
      f.Reset();
    }
    branch_files.clear();
    branch_files_configured.clear();
    branch_cur_keys.clear();
    branch_valid.clear();
    has_prev_or_pk = false;
    prev_or_pk.clear();
    intersection_init = false;
    intersection_exhausted = true;
  }

  ~MultiIndexSpillState() noexcept { Reset(); }
};

PhysicalMultiIndexScan::PhysicalMultiIndexScan(
    std::shared_ptr<const TableCatalogEntry> table,
    MultiIndexCombineOp combine_op, std::vector<PhysicalIndexScanSpec> branches,
    std::vector<uint32_t> projected_col_indices,
    std::unique_ptr<PhysicalExpr> fallback_predicate, const Transaction* txn,
    const ExecContext* exec_ctx, std::vector<RuntimeFilterProbeSpec> rf_probes,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node,
    std::vector<uint8_t> skip_detoast_columns)
    : tracker_(MakeOperatorPool(
          exec_ctx,
          (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                : kDefaultWorkMemBytes,
          ((exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                 : kDefaultWorkMemBytes) > 0)),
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
      plan_node_(plan_node),
      read_opts_(scan_detail::SelectScanReadOptions(
          plan_node, /*is_parallel=*/false, /*null_plan_is_cold=*/true)),
      skip_detoast_columns_(std::move(skip_detoast_columns)) {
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
    output_types_.push_back(ResolveProjectedColumnType(*table_, col_idx));
  }

  pk_types_.reserve(table_->pk_col_indices.size());
  for (uint32_t pk_col : table_->pk_col_indices) {
    if (pk_col < table_->columns.size()) {
      pk_types_.push_back(table_->columns[pk_col].type);
    }
  }
}

PhysicalMultiIndexScan::~PhysicalMultiIndexScan() {
  Close();
}

void PhysicalMultiIndexScan::ReleasePkMemory() noexcept {
  spill_state_.reset();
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
  const uint64_t peak = tracker_.PeakBytes();
  const uint64_t total_spilled = tracker_.SpilledBytesDisk();
  const uint32_t total_runs = tracker_.SpillCount();
  const uint64_t total_raw = tracker_.SpilledBytesRaw();

  const uint64_t spilled_delta = (total_spilled >= reported_spilled_bytes_)
                                     ? (total_spilled - reported_spilled_bytes_)
                                     : 0u;
  const uint32_t runs_delta = (total_runs >= reported_spill_runs_)
                                  ? (total_runs - reported_spill_runs_)
                                  : 0u;
  const uint64_t raw_delta =
      (total_raw >= reported_spilled_uncompressed_bytes_)
          ? (total_raw - reported_spilled_uncompressed_bytes_)
          : 0u;

  if (peak > 0u || spilled_delta > 0u || runs_delta > 0u || raw_delta > 0u) {
    telemetry_->RecordMemoryStats(plan_node_, peak, spilled_delta, runs_delta,
                                  raw_delta);
  }
  reported_spilled_bytes_ = total_spilled;
  reported_spill_runs_ = total_runs;
  reported_spilled_uncompressed_bytes_ = total_raw;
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

  if (telemetry_ != nullptr && plan_node_ != nullptr &&
      (toast_fetches_ > 0 || toast_bytes_read_ > 0)) {
    telemetry_->AddToastStats(plan_node_, toast_fetches_, toast_bytes_read_);
    toast_fetches_ = 0;
    toast_bytes_read_ = 0;
  }
}

Status PhysicalMultiIndexScan::EnterSeqScanFallback() {
  ReleasePkMemory();
  fallback_seq_scan_ = true;
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalMultiIndexScan fallback missing table/txn");
  }
  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  const std::string start_key = KeyCodec::EncodeTablePrefix(read_sid);
  const std::string end_key = KeyCodec::PrefixUpperBound(start_key);
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  {
    ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);
    fallback_iter_ = txn_->ScanRange(start_key, end_key, ScanDirection::FORWARD,
                                     kOlapScanReadOptions, activity);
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
  if (scan_detail::ResolveActiveRuntimeFilters(rf_probes_, output_types_.size(),
                                               exec_ctx_, &active_rfs_)) {
    initialized_ = true;
    return Status::Ok();
  }

  if (branches_.empty()) {
    initialized_ = true;
    return Status::Ok();
  }

  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  // Evaluate bounds and build coalesced RocksDB ranges for every branch FIRST
  // so `BITMAP_AND` short-circuits immediately with 0 scans if any branch
  // resolves to 0 ranges (e.g., `$1 = NULL` or inverted bounds).
  std::vector<std::vector<PhysicalIndexScan::ScanRange>> all_branch_ranges;
  all_branch_ranges.reserve(branches_.size());
  for (const PhysicalIndexScanSpec& spec : branches_) {
    std::vector<PhysicalIndexScan::ResolvedRange> resolved;
    if (Status st =
            PhysicalIndexScan::EvaluateSpecRanges(spec, exec_ctx_, &resolved);
        !st.ok()) {
      return st;
    }
    std::vector<PhysicalIndexScan::ScanRange> scan_ranges;
    if (Status st = PhysicalIndexScan::BuildCoalescedScanRanges(
            *table_, spec, resolved, &scan_ranges, read_sid);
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
  std::vector<uint64_t> branch_tracked(branches_.size(), 0u);
  uint64_t temp_tracked_bytes = 0;

  auto release_temp = [&]() noexcept {
    branch_pks.clear();
    branch_tracked.clear();
    if (temp_tracked_bytes > 0) {
      tracker_.Release(temp_tracked_bytes);
      temp_tracked_bytes = 0;
    }
  };

  auto spill_vec_to_file =
      [&](std::vector<std::string>& vec, uint64_t& vec_tracked,
          SortedSpillFile* file, uint8_t* configured, const std::string& prefix,
          SpillEngine* engine, const std::string& dir) -> Status {
    if (vec.empty()) {
      return Status::Ok();
    }
    std::sort(vec.begin(), vec.end());
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());

    if (*configured == 0) {
      file->Configure(dir, prefix, engine, &tracker_);
      *configured = 1;
    }

    uint64_t raw_bytes = 0u;
    for (const std::string& pk : vec) {
      raw_bytes += static_cast<uint64_t>(8u + pk.size());
    }
    const uint64_t before_disk = file->TotalDiskBytes();
    size_t emit_idx = 0;
    Status st = file->AppendSortedRun(
        [&](std::string_view* out_key, std::string_view* out_val) -> bool {
          if (emit_idx >= vec.size()) {
            return false;
          }
          *out_key = vec[emit_idx++];
          *out_val = std::string_view{};
          return true;
        });
    if (!st.ok()) {
      return st;
    }
    const uint64_t after_disk = file->TotalDiskBytes();
    const uint64_t disk_delta =
        (after_disk >= before_disk) ? (after_disk - before_disk) : 0u;
    tracker_.RecordSpill(raw_bytes, disk_delta, 1u);

    if (file->RunCount() >= SortedSpillFile::kMaxRunsBeforeCompaction) {
      Status c_st = file->CompactRuns(
          [](std::string_view, std::string_view) { return std::string{}; });
      if (!c_st.ok()) {
        return c_st;
      }
    }

    std::vector<std::string>().swap(vec);
    const uint64_t rel = std::min(vec_tracked, temp_tracked_bytes);
    if (rel > 0u) {
      tracker_.Release(rel);
      temp_tracked_bytes -= rel;
    }
    vec_tracked = 0u;
    return Status::Ok();
  };

  auto spill_for_room = [&](uint64_t need_bytes) -> Status {
    std::string dir;
    SpillEngine* engine = ResolveMisSpillEngine(exec_ctx_, &dir);
    if (engine == nullptr) {
      return Status::Error(
          SqlState::OUT_OF_MEMORY,
          "PhysicalMultiIndexScan exceeded memory limit without SpillEngine");
    }
    if (spill_state_ == nullptr) {
      spill_state_ = std::make_unique<MultiIndexSpillState>();
      if (combine_op_ == MultiIndexCombineOp::BITMAP_AND) {
        spill_state_->branch_files.resize(branches_.size());
        spill_state_->branch_files_configured.assign(branches_.size(), 0);
      }
    }

    if (combine_op_ == MultiIndexCombineOp::BITMAP_OR) {
      for (size_t j = 0; j < branch_pks.size(); ++j) {
        if (!branch_pks[j].empty()) {
          if (Status st = spill_vec_to_file(
                  branch_pks[j], branch_tracked[j], &spill_state_->or_file,
                  &spill_state_->or_file_configured, "mis_or", engine, dir);
              !st.ok()) {
            return st;
          }
        }
      }
    } else {
      // Flush largest branch buffers until room exists for `need_bytes` or all
      // branch buffers have been spilled cleanly to per-branch `SortedSpillFile`s.
      while (temp_tracked_bytes > 0u) {
        size_t max_j = 0u;
        uint64_t max_bytes = 0u;
        for (size_t j = 0; j < branch_tracked.size(); ++j) {
          if (branch_tracked[j] > max_bytes && !branch_pks[j].empty()) {
            max_bytes = branch_tracked[j];
            max_j = j;
          }
        }
        if (max_bytes == 0u) {
          break;
        }
        if (Status st = spill_vec_to_file(
                branch_pks[max_j], branch_tracked[max_j],
                &spill_state_->branch_files[max_j],
                &spill_state_->branch_files_configured[max_j],
                "mis_and_" + std::to_string(max_j), engine, dir);
            !st.ok()) {
          return st;
        }
        if (tracker_.TryReserve(need_bytes)) {
          return Status::Ok();
        }
      }
    }

    if (!tracker_.TryReserve(need_bytes)) {
      return Status::Errorf(
          SqlState::OUT_OF_MEMORY,
          "PhysicalMultiIndexScan exceeded memory limit ({} bytes needed)",
          need_bytes);
    }
    return Status::Ok();
  };

  size_t total_scanned = 0;

  // Scope `ScopedRocksPerfGuard` strictly AFTER `EvaluateSpecRanges` above so
  // nested scalar `InitPlan` subqueries inside branch bounds are never
  // double-counted into this `MultiIndexScan`.
  {
    ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);
    for (size_t b = 0; b < branches_.size(); ++b) {
      const PhysicalIndexScanSpec& spec = branches_[b];
      const auto& scan_ranges = all_branch_ranges[b];

      std::vector<LogicalType> idx_types;
      std::vector<bool> idx_is_desc;
      if (spec.index.has_value()) {
        idx_types.reserve(spec.index->key_columns.size());
        idx_is_desc.reserve(spec.index->key_columns.size());
        for (const IndexColumnDef& kc : spec.index->key_columns) {
          idx_types.push_back(kc.KeyType(*table_));
          idx_is_desc.push_back(kc.is_desc);
        }
      }

      const SessionActivity* activity =
          (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
      for (const PhysicalIndexScan::ScanRange& rng : scan_ranges) {
        const ScanReadOptions branch_opts =
            (exec_ctx_ != nullptr && exec_ctx_->IsWorkloadDemoted())
                ? kOlapScanReadOptions
                : read_opts_;
        auto iter =
            txn_->ScanRange(rng.start_key, rng.end_key, ScanDirection::FORWARD,
                            branch_opts, activity);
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
            if (total_scanned > 1 &&
                exec_ctx_->state.workload_budget != nullptr) {
              exec_ctx_->state.workload_budget->OnBatchCheckpoint(
                  kCancelCheckStride, /*spilled_now=*/false,
                  &budget_last_clock_ns_, &budget_chunk_counter_);
            }
          }

          std::string pk_key;
          if (!spec.index.has_value()) {
            pk_key = std::string(iter->LogicalKey());
          } else {
            if (Status st = KeyCodec::BuildTableLogicalKeyFromIndexEntry(
                    read_sid, iter->LogicalKey(), iter->Value(),
                    spec.index->is_unique, idx_types, idx_is_desc, pk_types_,
                    &pk_key);
                !st.ok()) {
              release_temp();
              return st;
            }
          }

          const uint64_t need_bytes = PkKeyTrackedBytes(pk_key);
          if (!tracker_.TryReserve(need_bytes)) {
            if (can_fallback) {
              spill_state_.reset();
              release_temp();
              return EnterSeqScanFallback();
            }
            if (Status st = spill_for_room(need_bytes); !st.ok()) {
              release_temp();
              spill_state_.reset();
              return st;
            }
          }
          temp_tracked_bytes += need_bytes;
          branch_tracked[b] += need_bytes;
          branch_pks[b].push_back(std::move(pk_key));

          iter->Next();
          if (!iter->status().ok()) {
            Status err = iter->status();
            release_temp();
            return err;
          }
        }
      }

      // For `BITMAP_AND`, if this branch yielded 0 PKs across both RAM and
      // spilled runs (its `ScanRange` already recorded any required SSI SIRead
      // lock!), short-circuit to 0 rows now.
      const bool has_spilled_branch =
          (spill_state_ != nullptr && b < spill_state_->branch_files.size() &&
           spill_state_->branch_files[b].HasRuns());
      if (combine_op_ == MultiIndexCombineOp::BITMAP_AND &&
          branch_pks[b].empty() && !has_spilled_branch) {
        release_temp();
        spill_state_.reset();
        initialized_ = true;
        return Status::Ok();
      }
    }
  }

  // Spilled path: open streaming merge / multi-branch intersection cursors in
  // `spill_state_` rather than materializing the full PK bitmap in RAM.
  if (spill_state_ != nullptr) {
    if (combine_op_ == MultiIndexCombineOp::BITMAP_OR) {
      // Find the last non-empty in-memory tail to pass as `or_mem_source`;
      // flush any earlier non-empty branch buffers cleanly into `or_file`.
      std::string dir;
      SpillEngine* engine = ResolveMisSpillEngine(exec_ctx_, &dir);
      std::ptrdiff_t last_non_empty = -1;
      for (size_t j = 0; j < branch_pks.size(); ++j) {
        if (!branch_pks[j].empty()) {
          last_non_empty = static_cast<std::ptrdiff_t>(j);
        }
      }
      for (size_t j = 0; j < branch_pks.size(); ++j) {
        if (branch_pks[j].empty() ||
            static_cast<std::ptrdiff_t>(j) == last_non_empty) {
          continue;
        }
        if (engine == nullptr) {
          release_temp();
          spill_state_.reset();
          return Status::Error(SqlState::OUT_OF_MEMORY,
                               "PhysicalMultiIndexScan exceeded memory limit "
                               "without SpillEngine");
        }
        if (Status st = spill_vec_to_file(
                branch_pks[j], branch_tracked[j], &spill_state_->or_file,
                &spill_state_->or_file_configured, "mis_or", engine, dir);
            !st.ok()) {
          release_temp();
          spill_state_.reset();
          return st;
        }
      }
      if (last_non_empty >= 0) {
        const size_t idx = static_cast<size_t>(last_non_empty);
        auto& tail = branch_pks[idx];
        std::sort(tail.begin(), tail.end());
        tail.erase(std::unique(tail.begin(), tail.end()), tail.end());
        uint64_t final_tail_bytes = 0u;
        for (const std::string& pk : tail) {
          final_tail_bytes += PkKeyTrackedBytes(pk);
        }
        if (temp_tracked_bytes > final_tail_bytes) {
          tracker_.Release(temp_tracked_bytes - final_tail_bytes);
          temp_tracked_bytes = final_tail_bytes;
        }
        spill_state_->or_mem_source =
            std::make_unique<MultiIndexSpillState::VecMemorySource>();
        spill_state_->or_mem_source->keys = std::move(tail);
      }
      tracked_pk_bytes_ = temp_tracked_bytes;
      temp_tracked_bytes = 0u;
      spill_state_->or_cursor = std::make_unique<SpillMergeCursor>(
          spill_state_->or_file, MergeOrder::OLDEST_FIRST, "", "",
          spill_state_->or_mem_source.get());
      if (!spill_state_->or_cursor->status().ok()) {
        Status err = spill_state_->or_cursor->status();
        ReleasePkMemory();
        return err;
      }
    } else {
      const size_t n_branches = branches_.size();
      spill_state_->branch_mem_sources.resize(n_branches);
      spill_state_->branch_cursors.resize(n_branches);
      uint64_t surviving_bytes = 0u;
      for (size_t b = 0; b < n_branches; ++b) {
        std::sort(branch_pks[b].begin(), branch_pks[b].end());
        branch_pks[b].erase(
            std::unique(branch_pks[b].begin(), branch_pks[b].end()),
            branch_pks[b].end());
        for (const std::string& pk : branch_pks[b]) {
          surviving_bytes += PkKeyTrackedBytes(pk);
        }
        spill_state_->branch_mem_sources[b].keys = std::move(branch_pks[b]);
        if (spill_state_->branch_files[b].HasRuns()) {
          spill_state_->branch_cursors[b] = std::make_unique<SpillMergeCursor>(
              spill_state_->branch_files[b], MergeOrder::OLDEST_FIRST, "", "",
              &spill_state_->branch_mem_sources[b]);
          if (!spill_state_->branch_cursors[b]->status().ok()) {
            Status err = spill_state_->branch_cursors[b]->status();
            ReleasePkMemory();
            return err;
          }
        }
      }
      if (temp_tracked_bytes > surviving_bytes) {
        tracker_.Release(temp_tracked_bytes - surviving_bytes);
        temp_tracked_bytes = surviving_bytes;
      }
      tracked_pk_bytes_ = temp_tracked_bytes;
      temp_tracked_bytes = 0u;
      spill_state_->branch_cur_keys.resize(n_branches);
      spill_state_->branch_valid.assign(n_branches, 0);
      spill_state_->intersection_init = false;
      spill_state_->intersection_exhausted = false;
    }

    pk_cursor_ = 0;
    initialized_ = true;
    return Status::Ok();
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
    const uint64_t delta = final_bytes - temp_tracked_bytes;
    if (!tracker_.TryReserve(delta)) {
      if (can_fallback) {
        merged_pk_keys_.clear();
        std::vector<std::string>().swap(merged_pk_keys_);
        tracker_.Release(temp_tracked_bytes);
        return EnterSeqScanFallback();
      }
      std::string dir;
      SpillEngine* engine = ResolveMisSpillEngine(exec_ctx_, &dir);
      if (engine == nullptr) {
        merged_pk_keys_.clear();
        std::vector<std::string>().swap(merged_pk_keys_);
        tracker_.Release(temp_tracked_bytes);
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "PhysicalMultiIndexScan exceeded memory limit without SpillEngine");
      }
      spill_state_ = std::make_unique<MultiIndexSpillState>();
      if (Status st = spill_vec_to_file(
              merged_pk_keys_, temp_tracked_bytes, &spill_state_->or_file,
              &spill_state_->or_file_configured, "mis_or", engine, dir);
          !st.ok()) {
        ReleasePkMemory();
        return st;
      }
      tracked_pk_bytes_ = temp_tracked_bytes;
      temp_tracked_bytes = 0u;
      spill_state_->or_cursor = std::make_unique<SpillMergeCursor>(
          spill_state_->or_file, MergeOrder::OLDEST_FIRST);
      if (!spill_state_->or_cursor->status().ok()) {
        Status err = spill_state_->or_cursor->status();
        ReleasePkMemory();
        return err;
      }
      pk_cursor_ = 0;
      initialized_ = true;
      return Status::Ok();
    }
  }
  tracked_pk_bytes_ = final_bytes;
  pk_cursor_ = 0;
  initialized_ = true;
  return Status::Ok();
}

bool PhysicalMultiIndexScan::FilterOutputChunkByRuntimeFilters(
    DataChunk* chunk) {
  uint64_t filtered_out = 0;
  const bool keep = scan_detail::ApplyRuntimeFiltersToChunk(
      active_rfs_, chunk, &rf_jsonb_scratch_, &filtered_out);
  if (filtered_out > 0 && telemetry_ != nullptr && plan_node_ != nullptr) {
    telemetry_->AddRfFilteredRows(plan_node_, filtered_out);
  }
  return keep;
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
      TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                      kOlapScanReadOptions);
      std::vector<std::string> batch_raw;
      batch_raw.reserve(64u);
      while (raw_rows < kStandardVectorSize && fallback_iter_->Valid()) {
        batch_raw.emplace_back(fallback_iter_->Value());
        ++raw_rows;
        fallback_iter_->Next();
        if (!fallback_iter_->status().ok()) {
          iter_err = fallback_iter_->status();
          break;
        }
      }
      if (iter_err.ok() && !batch_raw.empty()) {
        std::vector<std::string_view> raw_views;
        raw_views.reserve(batch_raw.size());
        for (const std::string& row : batch_raw) {
          raw_views.emplace_back(row);
        }
        iter_err = DecodeLiveRowBatchToChunk(
            raw_views, *table_, full_schema_types_, full_col_indices_,
            &fallback_scratch_, &toast_resolver, skip_detoast_columns_);
      }
      toast_fetches_ += toast_resolver.toast_fetches();
      toast_bytes_read_ += toast_resolver.toast_bytes();
    }
    if (!iter_err.ok()) {
      Close();
      return iter_err;
    }

    if (raw_rows == 0) {
      break;
    }
    if (exec_ctx_ != nullptr && exec_ctx_->state.workload_budget != nullptr) {
      exec_ctx_->state.workload_budget->OnBatchCheckpoint(
          raw_rows, /*spilled_now=*/false, &budget_last_clock_ns_,
          &budget_chunk_counter_);
    }
    fallback_scratch_.SetCardinality(raw_rows);

    if (fallback_predicate_ == nullptr ||
        fallback_exec_.expression_count() != 1) {
      Close();
      return Status::Error(SqlState::INTERNAL_ERROR,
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
        Vector& dst_vec = chunk->data(out_c);
        if (src_c == kPartitionTableIdColIdx) {
          const Value tid_val =
              Value::MakeInt4(static_cast<int32_t>(table_->table_id));
          for (size_t i = 0; i < matched; ++i) {
            dst_vec.SetValue(i, tid_val);
          }
          continue;
        }
        const Vector& src_vec = fallback_scratch_.data(src_c);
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

Result<SourceResult> PhysicalMultiIndexScan::GetDataSpilled(DataChunk* chunk) {
  auto next_branch_unique_key = [&](size_t b, std::string* out_key,
                                    bool* has_out) -> Status {
    auto& cursor = spill_state_->branch_cursors[b];
    auto& mem = spill_state_->branch_mem_sources[b];
    const bool check_prev = (*has_out);
    std::string prev_key;
    if (check_prev) {
      prev_key = std::move(*out_key);
    }
    while (true) {
      if (cursor != nullptr) {
        if (!cursor->status().ok()) {
          return cursor->status();
        }
        if (!cursor->Valid()) {
          *has_out = false;
          return Status::Ok();
        }
        // Copy `cursor->Key()` BEFORE `cursor->Next()` overwrites `cur_key_`.
        const std::string_view candidate = cursor->Key();
        const bool is_new = (!check_prev || candidate != prev_key);
        if (is_new) {
          out_key->assign(candidate.data(), candidate.size());
        }
        cursor->Next();
        if (!cursor->status().ok()) {
          return cursor->status();
        }
        if (is_new) {
          *has_out = true;
          return Status::Ok();
        }
      } else {
        if (!mem.Valid()) {
          *has_out = false;
          return Status::Ok();
        }
        const std::string_view candidate = mem.Key();
        const bool is_new = (!check_prev || candidate != prev_key);
        if (is_new) {
          out_key->assign(candidate.data(), candidate.size());
        }
        mem.Next();
        if (is_new) {
          *has_out = true;
          return Status::Ok();
        }
      }
    }
  };

  auto decode_pk_batch = [&](std::span<const std::string> batch_pks) -> Status {
    const size_t batch_len = batch_pks.size();
    const bool zero_col_fast =
        projected_col_indices_.empty() && active_rfs_.empty();
    if (!zero_col_fast) {
      std::vector<std::string_view> pk_views;
      pk_views.reserve(batch_len);
      for (const std::string& pk : batch_pks) {
        pk_views.emplace_back(pk);
      }

      Result<std::vector<std::optional<std::string>>> rows_res = Status::Ok();
      {
        ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);
        if (telemetry_ != nullptr) {
          perf_accum_.RecordMultiGet(pk_views.size());
        }
        rows_res = txn_->MultiGet(pk_views, kOlapScanReadOptions);
      }
      if (!rows_res.ok()) {
        return rows_res.status();
      }
      const auto& rows = rows_res.value();

      std::vector<std::string_view> raw_views;
      raw_views.reserve(batch_len);
      for (size_t i = 0; i < batch_len; ++i) {
        if (!rows[i].has_value()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalMultiIndexScan: index entry references missing table "
              "row");
        }
        raw_views.emplace_back(*rows[i]);
      }

      TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                      kOlapScanReadOptions);
      Status dec_st = DecodeLiveRowBatchToChunk(
          raw_views, *table_, full_schema_types_, projected_col_indices_, chunk,
          &toast_resolver, skip_detoast_columns_);
      toast_fetches_ += toast_resolver.toast_fetches();
      toast_bytes_read_ += toast_resolver.toast_bytes();
      if (!dec_st.ok()) {
        return dec_st;
      }
    }
    chunk->SetCardinality(batch_len);
    if (exec_ctx_ != nullptr && exec_ctx_->state.workload_budget != nullptr &&
        batch_len > 0) {
      exec_ctx_->state.workload_budget->OnBatchCheckpoint(
          batch_len, /*spilled_now=*/false, &budget_last_clock_ns_,
          &budget_chunk_counter_);
    }
    return Status::Ok();
  };

  const size_t batch_cap =
      (chunk->capacity() > 0) ? std::min(kStandardVectorSize, chunk->capacity())
                              : kStandardVectorSize;
  std::vector<std::string> batch_pks;
  batch_pks.reserve(batch_cap);

  while (true) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        Close();
        return st;
      }
    }

    chunk->Reset();
    batch_pks.clear();

    // Consume `or_cursor` whenever present (covering both `BITMAP_OR` spill
    // merges and Phase 2 `BITMAP_AND` intersection overflows).
    if (spill_state_->or_cursor != nullptr) {
      SpillMergeCursor* cur = spill_state_->or_cursor.get();
      while (cur != nullptr && batch_pks.size() < batch_cap) {
        if (!cur->status().ok()) {
          Status err = cur->status();
          Close();
          return err;
        }
        if (!cur->Valid()) {
          break;
        }
        const std::string_view key = cur->Key();
        if (!spill_state_->has_prev_or_pk || key != spill_state_->prev_or_pk) {
          spill_state_->prev_or_pk.assign(key.data(), key.size());
          spill_state_->has_prev_or_pk = true;
          batch_pks.push_back(spill_state_->prev_or_pk);
        }
        cur->Next();
        if (!cur->status().ok()) {
          Status err = cur->status();
          Close();
          return err;
        }
      }
    } else {
      const size_t n_branches = spill_state_->branch_cursors.size();
      if (n_branches > 0 && !spill_state_->intersection_exhausted) {
        if (!spill_state_->intersection_init) {
          for (size_t b = 0; b < n_branches; ++b) {
            bool has = false;
            if (Status st = next_branch_unique_key(
                    b, &spill_state_->branch_cur_keys[b], &has);
                !st.ok()) {
              Close();
              return st;
            }
            spill_state_->branch_valid[b] = has ? 1 : 0;
            if (!has) {
              spill_state_->intersection_exhausted = true;
              break;
            }
          }
          spill_state_->intersection_init = true;
        }

        while (!spill_state_->intersection_exhausted &&
               batch_pks.size() < batch_cap) {
          size_t max_b = 0;
          for (size_t b = 1; b < n_branches; ++b) {
            if (spill_state_->branch_cur_keys[b] >
                spill_state_->branch_cur_keys[max_b]) {
              max_b = b;
            }
          }
          bool all_equal = true;
          for (size_t b = 0; b < n_branches; ++b) {
            if (spill_state_->branch_cur_keys[b] <
                spill_state_->branch_cur_keys[max_b]) {
              all_equal = false;
              while (spill_state_->branch_valid[b] != 0 &&
                     spill_state_->branch_cur_keys[b] <
                         spill_state_->branch_cur_keys[max_b]) {
                bool has = true;
                if (Status st = next_branch_unique_key(
                        b, &spill_state_->branch_cur_keys[b], &has);
                    !st.ok()) {
                  Close();
                  return st;
                }
                spill_state_->branch_valid[b] = has ? 1 : 0;
              }
              if (spill_state_->branch_valid[b] == 0) {
                spill_state_->intersection_exhausted = true;
                break;
              }
            }
          }
          if (spill_state_->intersection_exhausted) {
            break;
          }
          if (!all_equal) {
            continue;
          }
          batch_pks.push_back(spill_state_->branch_cur_keys[0]);
          for (size_t b = 0; b < n_branches; ++b) {
            bool has = true;
            if (Status st = next_branch_unique_key(
                    b, &spill_state_->branch_cur_keys[b], &has);
                !st.ok()) {
              Close();
              return st;
            }
            spill_state_->branch_valid[b] = has ? 1 : 0;
            if (!has) {
              spill_state_->intersection_exhausted = true;
            }
          }
        }
      }
    }

    if (batch_pks.empty()) {
      break;
    }

    if (Status st = decode_pk_batch(batch_pks); !st.ok()) {
      Close();
      return st;
    }

    if (FilterOutputChunkByRuntimeFilters(chunk)) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }

  Close();
  return SourceResult::FINISHED;
}

Result<SourceResult> PhysicalMultiIndexScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || table_ == nullptr || txn_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalMultiIndexScan::GetData called with null "
                         "chunk, table, or txn");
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

  if (spill_state_ != nullptr) {
    return GetDataSpilled(chunk);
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

      Result<std::vector<std::optional<std::string>>> rows_res = Status::Ok();
      {
        ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);
        if (telemetry_ != nullptr) {
          perf_accum_.RecordMultiGet(pk_views.size());
        }
        const ScanReadOptions mget_opts =
            (read_opts_.fill_cache &&
             (exec_ctx_ == nullptr || !exec_ctx_->IsWorkloadDemoted()) &&
             merged_pk_keys_.size() <
                 static_cast<size_t>(scan_detail::kColdScanCacheBypassRows))
                ? read_opts_
                : kOlapScanReadOptions;
        rows_res = txn_->MultiGet(pk_views, mget_opts);
      }
      if (!rows_res.ok()) {
        Close();
        return rows_res.status();
      }
      const auto& rows = rows_res.value();

      std::vector<std::string_view> raw_views;
      raw_views.reserve(batch_len);
      for (size_t i = 0; i < batch_len; ++i) {
        if (!rows[i].has_value()) {
          Close();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalMultiIndexScan: index entry references missing table "
              "row");
        }
        raw_views.emplace_back(*rows[i]);
      }

      const ScanReadOptions toast_opts =
          (read_opts_.fill_cache &&
           (exec_ctx_ == nullptr || !exec_ctx_->IsWorkloadDemoted()) &&
           merged_pk_keys_.size() <
               static_cast<size_t>(scan_detail::kColdScanCacheBypassRows))
              ? read_opts_
              : kOlapScanReadOptions;
      TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                      toast_opts);
      Status dec_st = DecodeLiveRowBatchToChunk(
          raw_views, *table_, full_schema_types_, projected_col_indices_, chunk,
          &toast_resolver, skip_detoast_columns_);
      toast_fetches_ += toast_resolver.toast_fetches();
      toast_bytes_read_ += toast_resolver.toast_bytes();
      if (!dec_st.ok()) {
        Close();
        return dec_st;
      }
    }

    if (batch_len == 0) {
      break;
    }
    if (exec_ctx_ != nullptr && exec_ctx_->state.workload_budget != nullptr) {
      exec_ctx_->state.workload_budget->OnBatchCheckpoint(
          batch_len, /*spilled_now=*/false, &budget_last_clock_ns_,
          &budget_chunk_counter_);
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
