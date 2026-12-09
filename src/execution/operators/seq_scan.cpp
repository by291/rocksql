// =============================================================================
// execution/operators/seq_scan.cpp — MVCC Vectorized Sequential Table Scan
// =============================================================================
//
// Implements:
//   1. Shared scan Runtime Filter helpers (`scan_detail::ResolveActiveRuntimeFilters`
//      and `scan_detail::ApplyRuntimeFiltersToChunk`) reused across `SeqScan`,
//      `IndexScan`, and `MultiIndexScan`.
//   2. Unified `detail::SeqScanBatchKernel` driving BOTH sequential
//      `PhysicalSeqScan` and parallel `SeqScanWorkerSource` (Mode A lock-free
//      range morsels + Mode B mutex-guarded raw value arena):
//        - PK-Prefix Min/Max Runtime Filter Range Narrowing
//          (`ComputeNarrowedTableRange`), with instant 0-seek short-circuit on
//          disjoint multi-RF bounds (`min > max`) and SST split-key clipping.
//        - Two-Stage Late Materialization (`ComputeLateMatPlan` +
//          `ExecuteTwoStageBatch` / `FinishSingleStageChunk`): decodes only
//          RF/filter columns in Stage 1 and deferred wide payload columns in
//          Stage 2 exclusively for surviving rows.
//        - Clean Disjoint Telemetry: accounts `scan_ms` vs `filter_eval_ms`
//          independently when a pure `PhysicalFilter` is fused, flushing via
//          one `AddStatsBatch()` + `AddProfileStats()` + `AddRfFilteredRows()`
//          on `Close()`.
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "planner/physical_expr_visitor.hpp"
#include "catalog/catalog.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

// Runs the active Runtime Filter cascade over `chunk` (`row_count` rows).
// Returns the surviving count and sets `*out_sel` to the final selection vector
// (or `nullptr` if `active_rfs` is empty).
size_t RunRuntimeFilterCascade(std::span<const ActiveRuntimeFilter> active_rfs,
                               const DataChunk& chunk, size_t row_count,
                               SelectionVector* sel_a, SelectionVector* sel_b,
                               const SelectionVector** out_sel,
                               std::string* jsonb_scratch) {
  const SelectionVector* cur_sel = nullptr;
  size_t cur_count = row_count;
  bool use_b = false;

  for (const ActiveRuntimeFilter& rf : active_rfs) {
    SelectionVector* dst = use_b ? sel_b : sel_a;
    if (rf.IsComposite()) {
      cur_count = rf.state->FilterChunkComposite(
          chunk, rf.probe_col_indices, cur_sel, cur_count, dst, jsonb_scratch);
    } else {
      cur_count = rf.state->FilterChunk(chunk, rf.probe_col_idx, cur_sel,
                                        cur_count, dst, jsonb_scratch);
    }
    cur_sel = dst;
    use_b = !use_b;
    if (cur_count == 0) {
      break;
    }
  }

  *out_sel = cur_sel;
  return cur_count;
}

// Partitions `projected_col_indices` into:
//   - `early_targets`: columns referenced by `active_rfs` or `pushed_filter`
//     (decoded in Stage 1 before predicate evaluation).
//   - `late_targets`: remaining projected columns (decoded in Stage 2 ONLY for
//     rows that survive both Runtime Filters and `pushed_filter`).
//
// Sets `*use_two_stage = (!active_rfs.empty() || pushed_filter != nullptr) &&
// !late_targets->empty()`. When `active_rfs` + `pushed_filter` cover 100% of
// projected columns (`late_targets->empty()`), Path B runs single-stage decode
// and STILL evaluates `pushed_filter`.
void ComputeLateMatPlan(std::span<const uint32_t> projected_col_indices,
                        std::span<const ActiveRuntimeFilter> active_rfs,
                        const PhysicalExpr* pushed_filter,
                        std::vector<ProjectedColumnTarget>* early_targets,
                        std::vector<ProjectedColumnTarget>* late_targets,
                        bool* use_two_stage) {
  early_targets->clear();
  late_targets->clear();
  *use_two_stage = false;

  const size_t n_proj = projected_col_indices.size();
  if (n_proj == 0 || (active_rfs.empty() && pushed_filter == nullptr)) {
    return;
  }

  std::vector<uint8_t> is_early(n_proj, 0u);
  for (const ActiveRuntimeFilter& rf : active_rfs) {
    if (rf.IsComposite()) {
      for (uint32_t pcol : rf.probe_col_indices) {
        if (pcol < n_proj) {
          is_early[pcol] = 1u;
        }
      }
    } else if (rf.probe_col_idx < n_proj) {
      is_early[rf.probe_col_idx] = 1u;
    }
  }

  if (pushed_filter != nullptr) {
    VisitPhysicalExpr(*pushed_filter, [&](const PhysicalExpr& e) {
      if (e.kind == PhysicalExprKind::COLUMN_REF) {
        const auto& col = static_cast<const PhysicalColumnRefExpr&>(e);
        if (col.col_idx < n_proj) {
          is_early[col.col_idx] = 1u;
        }
      }
    });
  }

  early_targets->reserve(n_proj);
  late_targets->reserve(n_proj);
  for (size_t out_c = 0; out_c < n_proj; ++out_c) {
    ProjectedColumnTarget tgt{projected_col_indices[out_c],
                              static_cast<uint32_t>(out_c)};
    if (is_early[out_c] != 0u) {
      early_targets->push_back(tgt);
    } else {
      late_targets->push_back(tgt);
    }
  }

  *use_two_stage = !late_targets->empty();
}

// Computes a narrowed half-open table key range `[out_start, out_end)` by
// intersecting Min/Max bounds from every active Runtime Filter targeting the
// leading Primary Key column `table.pk_col_indices[0]`.
//
// Invariants:
//   - Skips hidden `_rowid` tables (no SQL predicate references `_rowid`).
//   - Relies on `RuntimeFilterState::SupportsMinMax(type)` matching
//     `KeyCodec::EncodeValueAsc` byte order across all 12 supported types.
//   - Uses `PrefixUpperBound(table_prefix + EncodeValueAsc(tight_max))` for
//     `out_end` so composite PK suffixes `(tight_max, pk1, ...)` are preserved.
//   - Sets `*out_empty = true` when multi-RF intersection proves `min > max`.
void ComputeNarrowedTableRange(const TableCatalogEntry& table,
                               uint32_t storage_id,
                               std::span<const ActiveRuntimeFilter> active_rfs,
                               std::string* out_start, std::string* out_end,
                               bool* out_empty) {
  const std::string table_prefix = KeyCodec::EncodeTablePrefix(storage_id);
  *out_start = table_prefix;
  *out_end = KeyCodec::PrefixUpperBound(table_prefix);
  *out_empty = false;

  if (table.has_hidden_rowid || table.pk_col_indices.empty() ||
      active_rfs.empty()) {
    return;
  }

  const uint32_t leading_pk_col = table.pk_col_indices[0];
  if (leading_pk_col >= table.columns.size()) {
    return;
  }

  const LogicalType leading_pk_type = table.columns[leading_pk_col].type;
  if (!RuntimeFilterState::SupportsMinMax(leading_pk_type)) {
    return;
  }

  std::optional<Value> tight_min;
  std::optional<Value> tight_max;

  for (const ActiveRuntimeFilter& rf : active_rfs) {
    if (rf.IsComposite() || rf.table_col_idx != leading_pk_col ||
        rf.state == nullptr || !rf.state->min_max_valid ||
        rf.state->key_type != leading_pk_type) {
      continue;
    }

    if (!tight_min.has_value() ||
        CompareNonNullPgValues(rf.state->min_val, *tight_min) > 0) {
      tight_min = rf.state->min_val;
    }
    if (!tight_max.has_value() ||
        CompareNonNullPgValues(rf.state->max_val, *tight_max) < 0) {
      tight_max = rf.state->max_val;
    }
  }

  if (!tight_min.has_value() || !tight_max.has_value()) {
    return;
  }

  if (CompareNonNullPgValues(*tight_min, *tight_max) > 0) {
    *out_empty = true;
    return;
  }

  std::string lo = table_prefix;
  KeyCodec::EncodeValueAsc(*tight_min, &lo);
  if (lo > *out_start) {
    *out_start = std::move(lo);
  }

  std::string hi_prefix = table_prefix;
  KeyCodec::EncodeValueAsc(*tight_max, &hi_prefix);
  std::string hi = KeyCodec::PrefixUpperBound(hi_prefix);
  if (hi < *out_end) {
    *out_end = std::move(hi);
  }

  if (*out_start >= *out_end) {
    *out_empty = true;
  }
}

// Computes an adaptive soft byte limit for `RawRowArena` batching based on
// live remaining pool headroom: when remaining headroom is tight (`<= 4 MiB`),
// stops multi-row batches around `max(32 KiB, avail / 8)` so concurrent scan
// workers stay below the cap; when headroom is ample (`> 4 MiB`), preserves
// full `normal_limit` batches and relies on `RawRowArena::Clear()` shrinking
// back to `<= 256 KiB` after each batch.
[[nodiscard]] size_t ComputeSeqScanSoftArenaLimit(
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
    const uint64_t tight_cap = std::max<uint64_t>(32ULL * 1024ULL, avail / 8ULL);
    return std::min<size_t>(normal_limit, static_cast<size_t>(tight_cap));
  }
  return normal_limit;
}

// Evaluates Path A (two-stage late materialization) over a non-empty raw arena:
//   1. Stage 1: when `!early_already_decoded` (parallel Mode B), decode
//      `early_targets` from `raw_arena` (validating row headers even when
//      `early_targets.empty()`). Sequential Path A and parallel Mode A decode
//      `early_targets` inline directly from `iter->Value()` BEFORE `Next()`
//      (`early_already_decoded == true`).
//   2. Run `active_rfs` (if any) and unconditionally compact `early_targets`
//      + record `surviving_raw_idx` BEFORE `pushed_filter`.
//   3. Run `pushed_filter` (if non-null), timing strictly into `*filter_ms_out`,
//      compacting `early_targets` and composing `surviving_raw_idx`.
//   4. Stage 2: decode `late_targets` from `raw_arena` ONLY for surviving rows.
// Returns `true` iff `chunk` holds >= 1 surviving row (`false` if batch was
// completely pruned and caller should pull the next batch).
[[nodiscard]] Result<bool> ExecuteTwoStageBatch(
    const PhysicalSeqScan::RawRowArena& raw_arena, bool early_already_decoded,
    const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema_types,
    std::span<const ProjectedColumnTarget> early_targets,
    std::span<const ProjectedColumnTarget> late_targets,
    std::span<const ActiveRuntimeFilter> active_rfs,
    ExpressionExecutor* filter_exec, SelectionVector* filter_sel,
    DataChunk* chunk, std::string* rf_jsonb_scratch, uint64_t* rf_filtered_out,
    uint64_t* scan_rows_out, uint64_t* filter_rows_out, double* filter_ms_out,
    bool time_filter) {
  const size_t row_count = raw_arena.size();

  if (!early_already_decoded) {
    for (size_t r = 0; r < row_count; ++r) {
      if (Status st = DecodeLiveRowColumnsToChunk(
              raw_arena.Row(r), table, full_schema_types, early_targets, chunk,
              r);
          !st.ok()) {
        return st;
      }
    }
  }
  chunk->SetCardinality(row_count);

  std::array<uint32_t, kStandardVectorSize> raw_idx_a;
  std::array<uint32_t, kStandardVectorSize> raw_idx_b;
  size_t cur_count = row_count;

  if (!active_rfs.empty()) {
    SelectionVector sel_a;
    SelectionVector sel_b;
    const SelectionVector* cur_sel = nullptr;
    cur_count = RunRuntimeFilterCascade(active_rfs, *chunk, row_count, &sel_a,
                                        &sel_b, &cur_sel, rf_jsonb_scratch);

    *rf_filtered_out += static_cast<uint64_t>(row_count - cur_count);
    *scan_rows_out += static_cast<uint64_t>(cur_count);
    if (cur_count == 0) {
      return false;
    }

    if (cur_count < row_count && cur_sel != nullptr) {
      for (const ProjectedColumnTarget& t : early_targets) {
        chunk->data(t.out_col_idx).Slice(*cur_sel, cur_count);
      }
      chunk->SetCardinality(cur_count);
      for (size_t i = 0; i < cur_count; ++i) {
        raw_idx_a[i] = cur_sel->indices[i];
      }
    } else {
      for (size_t i = 0; i < cur_count; ++i) {
        raw_idx_a[i] = static_cast<uint32_t>(i);
      }
    }
  } else {
    *scan_rows_out += static_cast<uint64_t>(row_count);
    for (size_t i = 0; i < row_count; ++i) {
      raw_idx_a[i] = static_cast<uint32_t>(i);
    }
  }

  const uint32_t* final_raw_idx = raw_idx_a.data();
  size_t final_count = cur_count;

  if (filter_exec != nullptr && filter_exec->expression_count() == 1 &&
      filter_sel != nullptr) {
    Result<size_t> sel_res = 0u;
    if (time_filter) {
      const auto t0 = std::chrono::steady_clock::now();
      sel_res = filter_exec->Select(*chunk, filter_sel);
      const auto t1 = std::chrono::steady_clock::now();
      *filter_ms_out +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
      sel_res = filter_exec->Select(*chunk, filter_sel);
    }

    if (!sel_res.ok()) {
      return sel_res.status();
    }

    final_count = sel_res.value();
    *filter_rows_out += static_cast<uint64_t>(final_count);
    if (final_count == 0) {
      return false;
    }

    if (final_count < cur_count) {
      for (const ProjectedColumnTarget& t : early_targets) {
        chunk->data(t.out_col_idx).Slice(*filter_sel, final_count);
      }
      chunk->SetCardinality(final_count);
      for (size_t i = 0; i < final_count; ++i) {
        raw_idx_b[i] = raw_idx_a[filter_sel->indices[i]];
      }
      final_raw_idx = raw_idx_b.data();
    }
  }

  // Stage 2: decode deferred late payload columns ONLY for surviving rows.
  for (size_t i = 0; i < final_count; ++i) {
    if (Status st = DecodeLiveRowColumnsToChunk(
            raw_arena.Row(final_raw_idx[i]), table, full_schema_types,
            late_targets, chunk, i);
        !st.ok()) {
      return st;
    }
  }

  return true;
}

// Evaluates Path B (single-stage decode already completed into `chunk`) by
// running any active Runtime Filters and ALWAYS evaluating `pushed_filter`
// when non-null.
[[nodiscard]] Result<bool> FinishSingleStageChunk(
    size_t row_count, std::span<const ActiveRuntimeFilter> active_rfs,
    ExpressionExecutor* filter_exec, SelectionVector* filter_sel,
    DataChunk* chunk, std::string* rf_jsonb_scratch, uint64_t* rf_filtered_out,
    uint64_t* scan_rows_out, uint64_t* filter_rows_out, double* filter_ms_out,
    bool time_filter) {
  chunk->SetCardinality(row_count);
  size_t cur_count = row_count;

  if (!active_rfs.empty()) {
    uint64_t filtered_now = 0;
    const bool keep = scan_detail::ApplyRuntimeFiltersToChunk(
        active_rfs, chunk, rf_jsonb_scratch, &filtered_now);
    *rf_filtered_out += filtered_now;
    cur_count = keep ? chunk->size() : 0;
    *scan_rows_out += static_cast<uint64_t>(cur_count);
    if (!keep) {
      return false;
    }
  } else {
    *scan_rows_out += static_cast<uint64_t>(row_count);
  }

  if (filter_exec != nullptr && filter_exec->expression_count() == 1 &&
      filter_sel != nullptr) {
    Result<size_t> sel_res = 0u;
    if (time_filter) {
      const auto t0 = std::chrono::steady_clock::now();
      sel_res = filter_exec->Select(*chunk, filter_sel);
      const auto t1 = std::chrono::steady_clock::now();
      *filter_ms_out +=
          std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
      sel_res = filter_exec->Select(*chunk, filter_sel);
    }

    if (!sel_res.ok()) {
      return sel_res.status();
    }

    const size_t final_count = sel_res.value();
    *filter_rows_out += static_cast<uint64_t>(final_count);
    if (final_count == 0) {
      return false;
    }
    if (final_count < cur_count) {
      chunk->Slice(*filter_sel, final_count);
    }
  }

  return true;
}

// Probes the MVCC+RYOW-visible minimum and maximum logical keys inside
// `[narrowed_start, narrowed_end)` via two O(log N) seeks using
// `kOlapScanReadOptions` (zero block-cache pollution). Returns `false` when no
// visible row exists in the range.
[[nodiscard]] Result<bool> ProbeRangeFirstLastKeys(
    const Transaction* txn, const std::string& narrowed_start,
    const std::string& narrowed_end, const SessionActivity* activity,
    std::string* out_first, std::string* out_last) {
  auto fwd = txn->ScanRangeNoSsi(narrowed_start, narrowed_end,
                                 ScanDirection::FORWARD, kOlapScanReadOptions,
                                 activity);
  if (!fwd) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan: failed to open forward key-bound probe iterator");
  }
  if (!fwd->status().ok()) {
    return fwd->status();
  }
  if (!fwd->Valid()) {
    return false;
  }
  *out_first = std::string(fwd->LogicalKey());
  fwd.reset();

  auto bwd = txn->ScanRangeNoSsi(narrowed_start, narrowed_end,
                                 ScanDirection::BACKWARD, kOlapScanReadOptions,
                                 activity);
  if (!bwd) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan: failed to open backward key-bound probe iterator");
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
// Callers keep the outer scan bounds `[narrowed_start, ..., narrowed_end)` so
// the final row and uncommitted RYOW rows outside `[first_key, last_key]` are
// never dropped.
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

// Descriptor returned by a serial or parallel Mode A/B batch fetcher into
// `SeqScanBatchKernel::RunBatch`.
struct FetchedRowBatch {
  size_t row_count = 0;
  bool early_already_decoded = false;
  bool exhausted = false;
};

}  // namespace

// =============================================================================
// Shared Scan Runtime Filter Helpers (`scan_detail`)
// =============================================================================

namespace scan_detail {

bool ResolveActiveRuntimeFilters(
    std::span<const RuntimeFilterProbeSpec> rf_probes, size_t output_col_count,
    const ExecContext* exec_ctx,
    std::vector<ActiveRuntimeFilter>* out_active_rfs) {
  out_active_rfs->clear();
  if (rf_probes.empty() || exec_ctx == nullptr ||
      !exec_ctx->config.enable_runtime_filter ||
      exec_ctx->state.runtime_filters == nullptr) {
    return false;
  }

  for (const RuntimeFilterProbeSpec& spec : rf_probes) {
    if (spec.IsComposite()) {
      bool valid = true;
      for (uint32_t pcol : spec.probe_col_indices) {
        if (pcol >= output_col_count) {
          valid = false;
          break;
        }
      }
      if (!valid) {
        continue;
      }
    } else if (spec.probe_col_idx >= output_col_count) {
      continue;
    }

    auto state = exec_ctx->state.runtime_filters->Find(spec.filter_id);
    if (state == nullptr || !state->published) {
      continue;
    }
    if (state->IsAlwaysFalse()) {
      out_active_rfs->clear();
      return true;
    }
    out_active_rfs->push_back(ActiveRuntimeFilter{
        std::move(state), spec.probe_col_idx, spec.table_col_idx,
        spec.probe_col_indices, spec.table_col_indices});
  }
  return false;
}

void RunRuntimeFilterCascadeMask(
    const DataChunk& chunk, std::span<const ActiveRuntimeFilter> active_rfs,
    SelectionVector* out_sel, uint32_t* out_count,
    std::string* jsonb_scratch) {
  out_sel->clear();
  const size_t row_count = chunk.size();
  if (row_count == 0 || active_rfs.empty()) {
    *out_count = static_cast<uint32_t>(row_count);
    return;
  }

  SelectionVector sel_a;
  SelectionVector sel_b;
  const SelectionVector* cur_sel = nullptr;
  const size_t cur_count = RunRuntimeFilterCascade(
      active_rfs, chunk, row_count, &sel_a, &sel_b, &cur_sel, jsonb_scratch);

  if (cur_sel == &sel_a) {
    *out_sel = std::move(sel_a);
  } else if (cur_sel == &sel_b) {
    *out_sel = std::move(sel_b);
  }
  *out_count = static_cast<uint32_t>(cur_count);
}

bool ApplyRuntimeFiltersToChunk(std::span<const ActiveRuntimeFilter> active_rfs,
                                DataChunk* chunk, std::string* jsonb_scratch,
                                uint64_t* out_filtered_rows) {
  if (chunk == nullptr || chunk->size() == 0) {
    return false;
  }
  if (active_rfs.empty()) {
    return true;
  }

  const size_t row_count = chunk->size();
  SelectionVector sel;
  uint32_t cur_count = 0;
  RunRuntimeFilterCascadeMask(*chunk, active_rfs, &sel, &cur_count,
                              jsonb_scratch);

  if (out_filtered_rows != nullptr) {
    *out_filtered_rows += static_cast<uint64_t>(row_count - cur_count);
  }

  if (cur_count == 0) {
    chunk->Reset();
    return false;
  }
  if (cur_count < row_count) {
    chunk->Slice(sel, cur_count);
  }
  return true;
}

}  // namespace scan_detail

// =============================================================================
// Unified SeqScan Batch Kernel (`detail::SeqScanBatchKernel`)
// =============================================================================

namespace detail {

// Drives both sequential `PhysicalSeqScan` and parallel `SeqScanWorkerSource`
// (Mode A & Mode B) through a single two-stage / single-stage batch loop,
// timing guard, RocksDB perf profiler, and disjoint telemetry flusher.
class SeqScanBatchKernel {
 public:
  SeqScanBatchKernel(const TableCatalogEntry* table,
                     const std::vector<uint32_t>* projected_col_indices,
                     const std::vector<LogicalType>* full_schema_types,
                     const PhysicalExpr* pushed_filter,
                     const ExecContext* exec_ctx,
                     detail::PipelineTelemetryTable* telemetry,
                     const PhysicalPlanNode* plan_node,
                     const PhysicalPlanNode* filter_plan_node,
                     bool accumulate_rf_locally)
      : table_(table),
        projected_col_indices_(projected_col_indices),
        full_schema_types_(full_schema_types),
        pushed_filter_(pushed_filter),
        exec_ctx_(exec_ctx),
        telemetry_(telemetry),
        plan_node_(plan_node),
        filter_plan_node_(filter_plan_node),
        accumulate_rf_locally_(accumulate_rf_locally),
        filter_exec_(exec_ctx),
        tracker_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                  /*is_spillable=*/false)),
        raw_arena_(&tracker_) {
    if (pushed_filter_ != nullptr) {
      filter_exec_.AddExpression(*pushed_filter_);
    }
  }

  void ConfigureLateMat(const std::vector<ProjectedColumnTarget>* early_targets,
                        const std::vector<ProjectedColumnTarget>* late_targets,
                        const std::vector<ActiveRuntimeFilter>* active_rfs,
                        bool use_two_stage) noexcept {
    early_targets_ = early_targets;
    late_targets_ = late_targets;
    active_rfs_ = active_rfs;
    use_two_stage_ = use_two_stage;
  }

  [[nodiscard]] bool use_two_stage() const noexcept { return use_two_stage_; }

  // Releases `raw_arena_` on error/cancel WITHOUT marking `telemetry_flushed_`
  // so `ScanTimingGuard` still accounts for the final call before `Close()`
  // flushes telemetry once.
  void ReleaseBuffers() noexcept { raw_arena_.Release(); }

  // Flushes accumulated RF filtered rows, `RocksPerfAccum`, and disjoint
  // scan-vs-fused-filter telemetry once on `Close()`.
  void FlushAndClose() noexcept {
    raw_arena_.Release();
    if (telemetry_ == nullptr) {
      return;
    }

    if (local_rf_filtered_ > 0 && plan_node_ != nullptr) {
      telemetry_->AddRfFilteredRows(plan_node_, local_rf_filtered_);
      local_rf_filtered_ = 0;
    }

    if (plan_node_ != nullptr && perf_accum_.HasAny()) {
      telemetry_->AddProfileStats(
          plan_node_, perf_accum_.io_wait_ms, /*lock_wait_ms=*/0.0,
          perf_accum_.multiget_calls, perf_accum_.multiget_keys,
          perf_accum_.block_cache_hits, perf_accum_.block_cache_misses,
          perf_accum_.storage_bytes_read);
      perf_accum_.Reset();
    }

    if (!telemetry_flushed_ && pushed_filter_ != nullptr) {
      telemetry_flushed_ = true;
      std::array<detail::PipelineTelemetryTable::StatDelta, 2> deltas;
      size_t count = 0;
      if (plan_node_ != nullptr) {
        deltas[count++] = {plan_node_, local_scan_rows_, local_scan_ms_};
      }
      if (filter_plan_node_ != nullptr) {
        deltas[count++] = {filter_plan_node_, local_filter_rows_,
                           local_filter_ms_};
      }
      if (count > 0) {
        telemetry_->AddStatsBatch(
            std::span<const detail::PipelineTelemetryTable::StatDelta>(
                deltas.data(), count));
      }
    }
  }

  // Runs one `GetData()` invocation over `ensure_init` + `fetch_batch`:
  //   - `ensure_init()` runs INSIDE `ScanTimingGuard` and `ScopedRocksPerfGuard`
  //     so lazy `txn_->ScanRange(...)` (`DBIter` creation + `Seek()`) captures
  //     RocksDB block-cache/I/O counters and scan timing accurately. Returns
  //     `true` to continue scanning, or `false` to finish immediately.
  //   - `fetch_batch(chunk, &raw_arena_, batch_cap)` returns
  //     `Result<FetchedRowBatch>`.
  //   - `on_error_or_cancel()` releases caller iterators + `ReleaseBuffers()`
  //     strictly without flipping `telemetry_flushed_`.
  template <typename EnsureInitFn, typename FetchFn, typename OnCleanupFn>
  [[nodiscard]] Result<SourceResult> RunBatch(
      size_t batch_cap, DataChunk* chunk, EnsureInitFn&& ensure_init,
      FetchFn&& fetch_batch, OnCleanupFn&& on_error_or_cancel) {
    const bool self_time = (pushed_filter_ != nullptr && telemetry_ != nullptr);
    const auto call_t0 = self_time ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
    double call_filter_ms = 0.0;

    struct ScanTimingGuard {
      bool enabled = false;
      std::chrono::steady_clock::time_point t0;
      double* filter_ms = nullptr;
      double* scan_ms_acc = nullptr;

      ~ScanTimingGuard() noexcept {
        if (enabled) {
          const double total_ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
          *scan_ms_acc += std::max(0.0, total_ms - *filter_ms);
        }
      }
    } timing_guard{self_time, call_t0, &call_filter_ms, &local_scan_ms_};
    ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf_accum_);

    auto init_res = ensure_init();
    if (!init_res.ok()) {
      on_error_or_cancel();
      return init_res.status();
    }
    if (!init_res.value()) {
      chunk->Reset();
      return SourceResult::FINISHED;
    }

    const std::span<const ActiveRuntimeFilter> active_rfs =
        (active_rfs_ != nullptr) ? std::span<const ActiveRuntimeFilter>(*active_rfs_)
                                 : std::span<const ActiveRuntimeFilter>{};
    const std::span<const ProjectedColumnTarget> early_targets =
        (early_targets_ != nullptr)
            ? std::span<const ProjectedColumnTarget>(*early_targets_)
            : std::span<const ProjectedColumnTarget>{};
    const std::span<const ProjectedColumnTarget> late_targets =
        (late_targets_ != nullptr)
            ? std::span<const ProjectedColumnTarget>(*late_targets_)
            : std::span<const ProjectedColumnTarget>{};

    while (true) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          on_error_or_cancel();
          return st;
        }
      }

      chunk->Reset();

      auto fetch_res = fetch_batch(chunk, &raw_arena_, batch_cap);
      if (!fetch_res.ok()) {
        on_error_or_cancel();
        return fetch_res.status();
      }
      const FetchedRowBatch batch = fetch_res.value();
      if (batch.exhausted || batch.row_count == 0) {
        return SourceResult::FINISHED;
      }

      if (exec_ctx_ != nullptr && exec_ctx_->state.workload_budget != nullptr) {
        exec_ctx_->state.workload_budget->OnBatchCheckpoint(
            batch.row_count, /*spilled_now=*/false, &budget_last_clock_ns_,
            &budget_chunk_counter_);
      }

      uint64_t batch_rf_filtered = 0;
      double batch_filter_ms = 0.0;
      Result<bool> keep_res = false;

      if (use_two_stage_) {
        keep_res = ExecuteTwoStageBatch(
            raw_arena_, batch.early_already_decoded, *table_,
            *full_schema_types_, early_targets, late_targets, active_rfs,
            pushed_filter_ != nullptr ? &filter_exec_ : nullptr, &filter_sel_,
            chunk, &rf_jsonb_scratch_, &batch_rf_filtered, &local_scan_rows_,
            &local_filter_rows_, &batch_filter_ms, self_time);
      } else {
        // Parallel Mode B single-stage path fetches raw payloads under
        // `iter_mu` and decodes all projected columns lock-free here.
        if (!batch.early_already_decoded) {
          for (size_t i = 0; i < raw_arena_.size(); ++i) {
            if (Status st = DecodeLiveRowToChunk(
                    raw_arena_.Row(i), *table_, *full_schema_types_,
                    *projected_col_indices_, chunk, i);
                !st.ok()) {
              on_error_or_cancel();
              return st;
            }
          }
        }
        keep_res = FinishSingleStageChunk(
            batch.row_count, active_rfs,
            pushed_filter_ != nullptr ? &filter_exec_ : nullptr, &filter_sel_,
            chunk, &rf_jsonb_scratch_, &batch_rf_filtered, &local_scan_rows_,
            &local_filter_rows_, &batch_filter_ms, self_time);
      }

      call_filter_ms += batch_filter_ms;
      local_filter_ms_ += batch_filter_ms;
      raw_arena_.Clear();
      if (batch_rf_filtered > 0) {
        if (accumulate_rf_locally_) {
          local_rf_filtered_ += batch_rf_filtered;
        } else if (telemetry_ != nullptr && plan_node_ != nullptr) {
          telemetry_->AddRfFilteredRows(plan_node_, batch_rf_filtered);
        }
      }

      if (!keep_res.ok()) {
        on_error_or_cancel();
        return keep_res.status();
      }
      if (!keep_res.value()) {
        continue;
      }
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }

 private:
  const TableCatalogEntry* table_ = nullptr;
  const std::vector<uint32_t>* projected_col_indices_ = nullptr;
  const std::vector<LogicalType>* full_schema_types_ = nullptr;
  const PhysicalExpr* pushed_filter_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  const PhysicalPlanNode* filter_plan_node_ = nullptr;
  bool accumulate_rf_locally_ = false;

  const std::vector<ProjectedColumnTarget>* early_targets_ = nullptr;
  const std::vector<ProjectedColumnTarget>* late_targets_ = nullptr;
  const std::vector<ActiveRuntimeFilter>* active_rfs_ = nullptr;
  bool use_two_stage_ = false;

  ExpressionExecutor filter_exec_;
  SelectionVector filter_sel_;
  OperatorMemoryPool tracker_;
  PhysicalSeqScan::RawRowArena raw_arena_;
  std::string rf_jsonb_scratch_;

  uint64_t local_rf_filtered_ = 0;
  uint64_t local_scan_rows_ = 0;
  double local_scan_ms_ = 0.0;
  uint64_t local_filter_rows_ = 0;
  double local_filter_ms_ = 0.0;
  bool telemetry_flushed_ = false;
  int64_t budget_last_clock_ns_ = 0;
  uint32_t budget_chunk_counter_ = 0;
  RocksPerfAccum perf_accum_;
};

}  // namespace detail

// =============================================================================
// Sequential `PhysicalSeqScan`
// =============================================================================

PhysicalSeqScan::PhysicalSeqScan(
    std::shared_ptr<const TableCatalogEntry> table,
    std::vector<uint32_t> projected_col_indices, const Transaction* txn,
    std::vector<RuntimeFilterProbeSpec> rf_probes, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node, std::unique_ptr<PhysicalExpr> pushed_filter,
    const PhysicalPlanNode* filter_plan_node, bool preserve_order,
    size_t max_batch_rows, std::optional<ScanReadOptions> read_opts_override)
    : table_(std::move(table)),
      projected_col_indices_(std::move(projected_col_indices)),
      txn_(txn),
      rf_probes_(std::move(rf_probes)),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node),
      pushed_filter_(std::move(pushed_filter)),
      filter_plan_node_(filter_plan_node),
      preserve_order_(preserve_order),
      max_batch_rows_(max_batch_rows),
      read_opts_(read_opts_override.has_value()
                     ? *read_opts_override
                     : scan_detail::SelectScanReadOptions(
                           plan_node, /*is_parallel=*/false,
                           /*null_plan_is_cold=*/true)),
      has_read_opts_override_(read_opts_override.has_value()) {
  if (table_ != nullptr) {
    full_schema_types_.reserve(table_->columns.size());
    for (const ColumnDef& col : table_->columns) {
      full_schema_types_.push_back(col.type);
    }

    output_types_.reserve(projected_col_indices_.size());
    for (uint32_t col_idx : projected_col_indices_) {
      if (col_idx < table_->columns.size()) {
        output_types_.push_back(table_->columns[col_idx].type);
      } else {
        output_types_.push_back(LogicalType{TypeId::INVALID});
      }
    }
  }

  if (exec_ctx_ != nullptr) {
    min_parallel_rows_ = exec_ctx_->config.min_parallel_rows;
    if (exec_ctx_->services.catalog != nullptr && table_ != nullptr) {
      const Transaction* stats_txn =
          (txn_ != nullptr) ? txn_ : exec_ctx_->config.txn;
      const bool cleared_in_txn =
          (stats_txn != nullptr &&
           stats_txn->ddl_journal().HasClearedStatsForTable(table_->table_id));
      if (!cleared_in_txn &&
          exec_ctx_->services.catalog->GetTableStatsVersion(table_->table_id) >
              0u) {
        // Consult `LiveTableStatsView::EffectiveRowCount()` so both bulk loads
        // and bulk deletes committed since the last `ANALYZE` drive accurate
        // parallel scan gating immediately without waiting for `AUTO-ANALYZE`.
        const LiveTableStatsView live =
            exec_ctx_->services.catalog->GetLiveTableStats(table_->table_id,
                                                           stats_txn);
        if (live.base != nullptr) {
          has_table_stats_ = true;
          estimated_rows_ = static_cast<double>(live.EffectiveRowCount());
        }
      }
    }
  }

  kernel_ = std::make_unique<detail::SeqScanBatchKernel>(
      table_.get(), &projected_col_indices_, &full_schema_types_,
      pushed_filter_.get(), exec_ctx_, telemetry_, plan_node_,
      filter_plan_node_, /*accumulate_rf_locally=*/false);
}

PhysicalSeqScan::~PhysicalSeqScan() { Close(); }

void PhysicalSeqScan::Close() noexcept {
  iter_.reset();
  if (kernel_ != nullptr) {
    kernel_->FlushAndClose();
  }
}

Result<SourceResult> PhysicalSeqScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::GetData called with null chunk, table, or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan: projected column index out of bounds");
    }
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::GetData: chunk column count mismatch");
  }

  // Clamp per-batch fetch count to `max_batch_rows_` (when unfiltered) and
  // `chunk->capacity()` so small-LIMIT / adaptive-chunk pipelines never exceed
  // allocated vector capacity.
  size_t batch_cap = kStandardVectorSize;
  if (max_batch_rows_ > 0 && pushed_filter_ == nullptr && rf_probes_.empty()) {
    batch_cap = std::min(batch_cap, max_batch_rows_);
  }
  if (chunk->capacity() > 0) {
    batch_cap = std::min(batch_cap, chunk->capacity());
  }

  auto ensure_init = [&]() -> Result<bool> {
    if (!initialized_) {
      rf_short_circuited_ = scan_detail::ResolveActiveRuntimeFilters(
          rf_probes_, output_types_.size(), exec_ctx_, &active_rfs_);
      initialized_ = true;
      if (rf_short_circuited_) {
        return false;
      }

      // Resolve MVCC-accurate physical `storage_id` for `txn_->read_ts()` and
      // register the mapping so SSI predicate locks key by logical `table_id`.
      const uint32_t read_sid =
          table_->effective_storage_id_for_read_ts(txn_->read_ts());
      txn_->RecordStorageTableMapping(read_sid, table_->table_id);

      // Narrow the table scan key range when active Runtime Filters constrain
      // the leading Primary Key column (`pk_col_indices[0]`).
      std::string narrowed_start;
      std::string narrowed_end;
      bool range_empty = false;
      ComputeNarrowedTableRange(*table_, read_sid, active_rfs_, &narrowed_start,
                                &narrowed_end, &range_empty);
      if (range_empty) {
        rf_short_circuited_ = true;
        return false;
      }

      // Build the two-stage late-materialization plan AFTER RF resolution.
      ComputeLateMatPlan(projected_col_indices_, active_rfs_,
                         pushed_filter_.get(), &early_targets_, &late_targets_,
                         &use_two_stage_);
      kernel_->ConfigureLateMat(&early_targets_, &late_targets_, &active_rfs_,
                                use_two_stage_);

      narrowed_end_ = narrowed_end;
      if (!has_read_opts_override_ && exec_ctx_ != nullptr &&
          exec_ctx_->IsWorkloadDemoted()) {
        read_opts_ = kOlapScanReadOptions;
      }

      const SessionActivity* activity =
          (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
      iter_ = txn_->ScanRange(narrowed_start, narrowed_end,
                              ScanDirection::FORWARD, read_opts_, activity);
      if (!iter_) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalSeqScan failed to open MVCC range iterator");
      }
    }

    if (rf_short_circuited_ || iter_ == nullptr) {
      return false;
    }
    if (!iter_->status().ok()) {
      return iter_->status();
    }
    return true;
  };

  auto fetch_serial =
      [&](DataChunk* dst, RawRowArena* arena,
          size_t cap) -> Result<FetchedRowBatch> {
    // Dynamic cache-bypass switch: if runtime MLFQ demotion tripped on a prior
    // batch while scanning an unanalyzed or underestimated table with
    // `fill_cache == true`, seamlessly reopen the forward iterator from the
    // next unread key with `kOlapScanReadOptions` (`fill_cache = false`).
    if (!has_read_opts_override_ && read_opts_.fill_cache &&
        exec_ctx_ != nullptr && exec_ctx_->IsWorkloadDemoted() &&
        iter_ != nullptr && iter_->Valid()) {
      std::string resume_key(iter_->LogicalKey());
      read_opts_ = kOlapScanReadOptions;
      iter_ = txn_->ScanRangeNoSsi(resume_key, narrowed_end_,
                                   ScanDirection::FORWARD, read_opts_,
                                   exec_ctx_->services.activity);
      if (!iter_) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalSeqScan failed to reopen demoted MVCC range iterator");
      }
      if (!iter_->status().ok()) {
        return iter_->status();
      }
    }

    if (use_two_stage_) {
      // Path A: decode `early_targets_` inline zero-copy directly from
      // `iter_->Value()` BEFORE `iter_->Next()` and append raw bytes to
      // `arena` for Stage 2 late-column decode of surviving rows.
      // Stop batching cleanly once `RawRowArena` has buffered >= 1 row and
      // either exceeds `kMaxRetainedBytes` (256 KiB) or hits the query cap,
      // leaving `iter_` positioned at the unconsumed row for the next batch.
      arena->Clear();
      if (Status st = arena->ReserveRows(std::min<size_t>(cap, 16u));
          !st.ok()) {
        return st;
      }
      const size_t soft_limit = ComputeSeqScanSoftArenaLimit(
          arena->bytes.pool(), RawRowArena::kMaxRetainedBytes);
      while (arena->size() < cap && iter_->Valid()) {
        const std::string_view val = iter_->Value();
        if (!arena->empty() && arena->bytes.size() + val.size() > soft_limit) {
          break;
        }
        if (Status st = DecodeLiveRowColumnsToChunk(
                val, *table_, full_schema_types_, early_targets_, dst,
                arena->size());
            !st.ok()) {
          return st;
        }
        if (Status st = arena->Append(val); !st.ok()) {
          if (!arena->empty() &&
              st.sql_state() == SqlState::OUT_OF_MEMORY) {
            break;
          }
          return st;
        }
        iter_->Next();
        if (!iter_->status().ok()) {
          return iter_->status();
        }
      }
      if (arena->empty()) {
        iter_.reset();
        return FetchedRowBatch{0, true, true};
      }
      return FetchedRowBatch{arena->size(), /*early_already_decoded=*/true,
                             /*exhausted=*/false};
    }

    // Path B: single-stage direct decode of all projected columns.
    size_t row_count = 0;
    while (row_count < cap && iter_->Valid()) {
      if (Status st = DecodeLiveRowToChunk(iter_->Value(), *table_,
                                           full_schema_types_,
                                           projected_col_indices_, dst,
                                           row_count);
          !st.ok()) {
        return st;
      }
      ++row_count;
      iter_->Next();
      if (!iter_->status().ok()) {
        return iter_->status();
      }
    }
    if (row_count == 0) {
      iter_.reset();
      return FetchedRowBatch{0, true, true};
    }
    return FetchedRowBatch{row_count, /*early_already_decoded=*/true,
                           /*exhausted=*/false};
  };

  auto on_cleanup = [&]() noexcept {
    iter_.reset();
    kernel_->ReleaseBuffers();
  };

  return kernel_->RunBatch(batch_cap, chunk, ensure_init, fetch_serial,
                           on_cleanup);
}

// =============================================================================
// Parallel Morsel-Driven SeqScan (`SeqScanGlobalState` & `SeqScanWorkerSource`)
// =============================================================================

SeqScanGlobalState::~SeqScanGlobalState() noexcept { Close(); }

void SeqScanGlobalState::Close() noexcept {
  range_queue.Close();
  std::lock_guard<std::mutex> lk(iter_mu);
  shared_iter.reset();
  iter_exhausted = true;
}

namespace {

class SeqScanWorkerSource final : public PhysicalSource {
 public:
  explicit SeqScanWorkerSource(std::shared_ptr<SeqScanGlobalState> global,
                               uint32_t worker_id = 0)
      : global_(std::move(global)),
        worker_id_(worker_id),
        kernel_(global_ != nullptr ? global_->table.get() : nullptr,
                global_ != nullptr ? &global_->projected_col_indices : nullptr,
                global_ != nullptr ? &global_->full_schema_types : nullptr,
                global_ != nullptr ? global_->pushed_filter.get() : nullptr,
                global_ != nullptr ? global_->exec_ctx : nullptr,
                global_ != nullptr ? global_->telemetry : nullptr,
                global_ != nullptr ? global_->plan_node : nullptr,
                global_ != nullptr ? global_->filter_plan_node : nullptr,
                /*accumulate_rf_locally=*/true) {
    if (global_ != nullptr) {
      kernel_.ConfigureLateMat(&global_->early_targets, &global_->late_targets,
                               &global_->active_rfs, global_->use_two_stage);
    }
  }

  ~SeqScanWorkerSource() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  void Close() noexcept override {
    ReleaseBuffers();
    kernel_.FlushAndClose();
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (chunk == nullptr || global_ == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SeqScanWorkerSource::GetData null argument");
    }

    if (global_->short_circuited) {
      chunk->Reset();
      Close();
      return SourceResult::FINISHED;
    }

    auto fetch_parallel =
        [&](DataChunk* dst, PhysicalSeqScan::RawRowArena* arena,
            size_t cap) -> Result<FetchedRowBatch> {
      if (global_->use_range_morsels) {
        return FetchModeABatch(dst, arena, cap);
      }
      return FetchModeBBatch(arena, cap);
    };

    const size_t batch_cap =
        (chunk->capacity() > 0)
            ? std::min(kStandardVectorSize, chunk->capacity())
            : kStandardVectorSize;
    auto ensure_init = []() -> Result<bool> { return true; };
    auto on_cleanup = [&]() noexcept { ReleaseBuffers(); };

    return kernel_.RunBatch(batch_cap, chunk, ensure_init, fetch_parallel,
                            on_cleanup);
  }

 private:
  // Releases worker-local iterator and raw batch buffers on error/cancel
  // without marking `telemetry_flushed_ = true`, so `ScanTimingGuard` still
  // accounts for the final call before `Close()` flushes telemetry once.
  void ReleaseBuffers() noexcept {
    range_iter_.reset();
    if (range_active_ && global_ != nullptr && global_->use_range_morsels) {
      range_active_ = false;
      global_->range_queue.MarkWorkerInactive(worker_id_);
    }
    kernel_.ReleaseBuffers();
  }

  [[nodiscard]] Status EnsureModeARangeValid() {
    while (range_iter_ == nullptr || !range_iter_->Valid() ||
           range_iter_->LogicalKey() >= local_end_) {
      if (range_iter_ != nullptr && !range_iter_->status().ok()) {
        return range_iter_->status();
      }
      range_iter_.reset();
      if (range_active_) {
        range_active_ = false;
        global_->range_queue.MarkWorkerInactive(worker_id_);
      }

      KeyRange rng;
      if (!global_->range_queue.ClaimRange(worker_id_, &rng)) {
        return Status::Ok();
      }

      range_active_ = true;
      local_end_ = rng.end_key;
      rows_in_range_ = 0;

      // Dynamically drop BlockCache fills for newly claimed ranges once the
      // query has been demoted out of `L0_OLTP`, unless an explicit caller
      // override pinned `read_opts`.
      ScanReadOptions range_opts = global_->read_opts;
      if (!global_->has_read_opts_override && range_opts.fill_cache &&
          global_->exec_ctx != nullptr &&
          global_->exec_ctx->IsWorkloadDemoted()) {
        range_opts = kOlapScanReadOptions;
      }
      range_iter_fill_cache_ = range_opts.fill_cache;

      const SessionActivity* activity =
          (global_->exec_ctx != nullptr) ? global_->exec_ctx->services.activity
                                         : nullptr;
      range_iter_ = global_->txn->ScanRangeNoSsi(
          rng.start_key, rng.end_key, ScanDirection::FORWARD, range_opts,
          activity);
      if (!range_iter_) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "SeqScanWorkerSource failed to open MVCC range iterator");
      }
      if (!range_iter_->status().ok()) {
        return range_iter_->status();
      }
    }
    return Status::Ok();
  }

  // Unified Mode A fetcher covering both two-stage (inline early decode +
  // raw arena copy) and single-stage (inline full decode) with chunk-boundary
  // dynamic work-stealing (`MaybeSplitActive`).
  [[nodiscard]] Result<FetchedRowBatch> FetchModeABatch(
      DataChunk* chunk, PhysicalSeqScan::RawRowArena* arena, size_t cap) {
    // Dynamic mid-range cache-bypass switch: if runtime MLFQ demotion tripped
    // while scanning a large SST range that opened with `fill_cache == true`,
    // seamlessly reopen this worker's iterator at the next unread key with
    // `kOlapScanReadOptions` (`fill_cache = false`).
    if (!global_->has_read_opts_override && range_iter_fill_cache_ &&
        global_->exec_ctx != nullptr &&
        global_->exec_ctx->IsWorkloadDemoted() && range_iter_ != nullptr &&
        range_iter_->Valid() && range_iter_->LogicalKey() < local_end_) {
      std::string resume_key(range_iter_->LogicalKey());
      range_iter_fill_cache_ = false;
      range_iter_ = global_->txn->ScanRangeNoSsi(
          resume_key, local_end_, ScanDirection::FORWARD, kOlapScanReadOptions,
          global_->exec_ctx->services.activity);
      if (!range_iter_) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "SeqScanWorkerSource failed to reopen demoted MVCC range iterator");
      }
      if (!range_iter_->status().ok()) {
        return range_iter_->status();
      }
    }

    const bool two_stage = global_->use_two_stage;
    size_t mode_a_soft_limit = PhysicalSeqScan::RawRowArena::kMaxRetainedBytes;
    if (two_stage) {
      arena->Clear();
      if (Status st = arena->ReserveRows(std::min<size_t>(cap, 16u));
          !st.ok()) {
        return st;
      }
      mode_a_soft_limit = ComputeSeqScanSoftArenaLimit(
          arena->bytes.pool(), PhysicalSeqScan::RawRowArena::kMaxRetainedBytes);
    }

    size_t row_count = 0;
    while (row_count < cap) {
      if (Status st = EnsureModeARangeValid(); !st.ok()) {
        return st;
      }
      if (range_iter_ == nullptr || !range_iter_->Valid()) {
        break;
      }

      const std::string_view val = range_iter_->Value();
      if (two_stage) {
        if (!arena->empty() &&
            arena->bytes.size() + val.size() > mode_a_soft_limit) {
          break;
        }
        if (Status st = DecodeLiveRowColumnsToChunk(
                val, *global_->table, global_->full_schema_types,
                global_->early_targets, chunk, row_count);
            !st.ok()) {
          return st;
        }
        if (Status st = arena->Append(val); !st.ok()) {
          if (!arena->empty() &&
              st.sql_state() == SqlState::OUT_OF_MEMORY) {
            break;
          }
          return st;
        }
      } else {
        if (Status st = DecodeLiveRowToChunk(
                val, *global_->table, global_->full_schema_types,
                global_->projected_col_indices, chunk, row_count);
            !st.ok()) {
          return st;
        }
      }

      ++row_count;
      ++rows_in_range_;
      range_iter_->Next();
      if (!range_iter_->status().ok()) {
        return range_iter_->status();
      }
    }

    // Chunk-boundary dynamic split check: victim owns `local_end_` exclusively
    // and splits strictly after the unconsumed `LogicalKey()`.
    if (range_active_ && range_iter_ != nullptr && range_iter_->Valid() &&
        range_iter_->LogicalKey() < local_end_) {
      global_->range_queue.MaybeSplitActive(
          worker_id_, range_iter_->LogicalKey(), &local_end_, rows_in_range_);
    }

    return FetchedRowBatch{row_count, /*early_already_decoded=*/true,
                           /*exhausted=*/(row_count == 0)};
  }

  // Mode B fetcher: copies raw value payloads under `iter_mu` into `arena` and
  // returns `early_already_decoded = false` so `SeqScanBatchKernel` decodes
  // lock-free OUTSIDE `iter_mu`.
  [[nodiscard]] Result<FetchedRowBatch> FetchModeBBatch(
      PhysicalSeqScan::RawRowArena* arena, size_t cap) {
    arena->Clear();
    {
      std::lock_guard<std::mutex> lk(global_->iter_mu);
      if (global_->iter_exhausted || global_->shared_iter == nullptr) {
        return FetchedRowBatch{0, false, true};
      }
      if (!global_->shared_iter->status().ok()) {
        Status err = global_->shared_iter->status();
        global_->shared_iter.reset();
        global_->iter_exhausted = true;
        return err;
      }

      // Dynamic Mode B cache-bypass switch under `iter_mu`: once runtime
      // demotion trips mid-scan, reopen the shared iterator at the next unread
      // key with `kOlapScanReadOptions` (`fill_cache = false`) while preserving
      // the coordinator's narrowed key bounds and single SSI read registration.
      if (!global_->has_read_opts_override && global_->read_opts.fill_cache &&
          global_->exec_ctx != nullptr &&
          global_->exec_ctx->IsWorkloadDemoted() &&
          global_->shared_iter->Valid()) {
        std::string resume_key(global_->shared_iter->LogicalKey());
        global_->read_opts = kOlapScanReadOptions;
        global_->shared_iter = global_->txn->ScanRangeNoSsi(
            resume_key, global_->narrowed_end, ScanDirection::FORWARD,
            global_->read_opts, global_->exec_ctx->services.activity);
        if (!global_->shared_iter) {
          global_->iter_exhausted = true;
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "SeqScanWorkerSource failed to reopen demoted shared MVCC "
              "iterator");
        }
        if (!global_->shared_iter->status().ok()) {
          Status err = global_->shared_iter->status();
          global_->shared_iter.reset();
          global_->iter_exhausted = true;
          return err;
        }
      }

      if (Status st = arena->ReserveRows(std::min<size_t>(cap, 16u));
          !st.ok()) {
        return st;
      }
      const size_t mode_b_soft_bytes = ComputeSeqScanSoftArenaLimit(
          arena->bytes.pool(), std::numeric_limits<size_t>::max());
      while (arena->size() < cap && global_->shared_iter->Valid()) {
        const std::string_view val = global_->shared_iter->Value();
        if (!arena->empty() &&
            arena->bytes.size() + val.size() > mode_b_soft_bytes) {
          break;
        }
        if (Status st = arena->Append(val); !st.ok()) {
          if (!arena->empty() &&
              st.sql_state() == SqlState::OUT_OF_MEMORY) {
            break;
          }
          return st;
        }
        global_->shared_iter->Next();
        if (!global_->shared_iter->status().ok()) {
          Status err = global_->shared_iter->status();
          global_->shared_iter.reset();
          global_->iter_exhausted = true;
          return err;
        }
      }

      if (!global_->shared_iter->Valid()) {
        global_->shared_iter.reset();
        global_->iter_exhausted = true;
      }
    }

    return FetchedRowBatch{arena->size(), /*early_already_decoded=*/false,
                           /*exhausted=*/arena->empty()};
  }

  // Declared FIRST so `global_->pushed_filter` outlives `kernel_`'s
  // `ExpressionExecutor` during destruction.
  std::shared_ptr<SeqScanGlobalState> global_;
  uint32_t worker_id_ = 0;
  detail::SeqScanBatchKernel kernel_;
  std::unique_ptr<TxnIterator> range_iter_;
  std::string local_end_;
  uint64_t rows_in_range_ = 0;
  bool range_active_ = false;
  bool range_iter_fill_cache_ = false;
};

}  // namespace

Result<std::shared_ptr<SeqScanGlobalState>> PhysicalSeqScan::CreateGlobalState(
    uint32_t num_workers, bool allow_dynamic_wait) const {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::CreateGlobalState called with null table or txn");
  }
  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }
  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan: projected column index out of bounds");
    }
  }

  auto global = std::make_shared<SeqScanGlobalState>();
  global->table = table_;
  global->projected_col_indices = projected_col_indices_;
  global->full_schema_types = full_schema_types_;
  global->output_types = output_types_;
  global->txn = txn_;
  global->exec_ctx = exec_ctx_;
  global->telemetry = telemetry_;
  global->plan_node = plan_node_;
  global->pushed_filter =
      pushed_filter_ != nullptr ? pushed_filter_->Clone() : nullptr;
  global->filter_plan_node = filter_plan_node_;
  global->has_read_opts_override = has_read_opts_override_;
  global->read_opts = read_opts_;
  if (!has_read_opts_override_ && exec_ctx_ != nullptr &&
      exec_ctx_->IsWorkloadDemoted()) {
    global->read_opts = kOlapScanReadOptions;
  }

  // 1. Resolve published Runtime Filters once on coordinator.
  if (scan_detail::ResolveActiveRuntimeFilters(
          rf_probes_, output_types_.size(), exec_ctx_, &global->active_rfs)) {
    global->short_circuited = true;
    return global;
  }

  // 2. Resolve MVCC-accurate physical `storage_id` for `txn_->read_ts()` and
  //    narrow table scan range using leading PK Min/Max Runtime Filters.
  //    On disjoint multi-RF bounds (`min > max`), short-circuit immediately
  //    BEFORE `RecordSsiReadRange` and split-key collection (0 seeks, 0 locks).
  const uint32_t read_sid =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid, table_->table_id);

  std::string narrowed_start;
  std::string narrowed_end;
  bool range_empty = false;
  ComputeNarrowedTableRange(*table_, read_sid, global->active_rfs,
                            &narrowed_start, &narrowed_end, &range_empty);
  if (range_empty) {
    global->short_circuited = true;
    global->active_rfs.clear();
    return global;
  }
  global->narrowed_end = narrowed_end;

  // 3. Build the two-stage late-materialization plan AFTER RF resolution so
  //    every worker shares the exact same immutable plan lock-free.
  ComputeLateMatPlan(global->projected_col_indices, global->active_rfs,
                     global->pushed_filter.get(), &global->early_targets,
                     &global->late_targets, &global->use_two_stage);

  // 4. Register narrowed SIRead range ONCE on coordinator; workers use
  //    lock-free `ScanRangeNoSsi`.
  if (Status st = txn_->RecordSsiReadRange(narrowed_start, narrowed_end);
      !st.ok()) {
    return st;
  }

  // 5. Collect byte-weighted SST split keys clipped strictly inside
  //    `(narrowed_start, narrowed_end)`, then build balanced Mode A morsels:
  //      - Multi-SST path: probe MVCC+RYOW `[first_key, last_key]` strictly to
  //        compute balanced interior pre-split keys (avoiding 6-byte bare
  //        prefix skew on head/tail morsels) while keeping outer bounds pinned
  //        to `[narrowed_start, narrowed_end)`.
  //      - Single-SST / large MemTable path: when `CollectTableSplitKeys()`
  //        yields too few splits AND `est_rows >= max(min_parallel_rows, 8192)`,
  //        probe `[first_key, last_key]` and bisect interior keys via
  //        `KeyCodec::ComputeMidpointKey` into Mode A morsels, removing the
  //        Mode A -> Mode B cliff while keeping small tables on Mode B.
  const uint32_t eff_workers = std::max<uint32_t>(1, num_workers);
  const size_t target_morsels = static_cast<size_t>(eff_workers) * 4;

  std::vector<std::string> split_keys;
  if (txn_->storage_access() != nullptr && num_workers > 1) {
    std::vector<std::string> raw_splits =
        txn_->storage_access()->CollectTableSplitKeys(read_sid, target_morsels);
    split_keys.reserve(raw_splits.size());
    for (std::string& sk : raw_splits) {
      if (sk > narrowed_start && sk < narrowed_end) {
        split_keys.push_back(std::move(sk));
      }
    }
  }

  const double est_rows =
      (estimated_rows_ > 0.0)
          ? estimated_rows_
          : (plan_node_ != nullptr ? plan_node_->estimated_rows : 0.0);
  const uint64_t cfg_min_par =
      (exec_ctx_ != nullptr && exec_ctx_->config.min_parallel_rows > 0.0)
          ? static_cast<uint64_t>(exec_ctx_->config.min_parallel_rows)
          : 0u;
  const uint64_t single_sst_mode_a_threshold =
      std::max<uint64_t>(cfg_min_par, 8192u);

  const bool multi_sst_mode_a =
      (!split_keys.empty() && split_keys.size() + 1 >= num_workers);
  const bool single_sst_mode_a =
      (!multi_sst_mode_a && num_workers > 1 &&
       est_rows >= static_cast<double>(single_sst_mode_a_threshold));

  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  std::vector<std::string> mode_a_splits;
  if (multi_sst_mode_a || single_sst_mode_a) {
    std::string first_key;
    std::string last_key;
    auto probe_res = ProbeRangeFirstLastKeys(txn_, narrowed_start, narrowed_end,
                                             activity, &first_key, &last_key);
    if (!probe_res.ok()) {
      return probe_res.status();
    }
    if (!probe_res.value()) {
      // Zero MVCC+RYOW-visible rows inside `[narrowed_start, narrowed_end)`.
      global->short_circuited = true;
      global->active_rfs.clear();
      return global;
    }

    mode_a_splits = BuildBalancedInteriorSplitKeys(first_key, last_key,
                                                   split_keys, target_morsels);
    if (mode_a_splits.empty() && multi_sst_mode_a) {
      mode_a_splits = std::move(split_keys);
    }
  }

  if (!mode_a_splits.empty()) {
    // Mode A: disjoint half-open key-range morsels pinned to
    // `[narrowed_start, ..., narrowed_end)` (zero dropped last row, zero
    // dropped uncommitted RYOW rows, prefix-free interior boundaries) with
    // skew-resilient dynamic work stealing.
    global->use_range_morsels = true;
    std::vector<KeyRange> initial_ranges;
    initial_ranges.reserve(mode_a_splits.size() + 1);
    std::string cur_start = narrowed_start;
    for (std::string& sk : mode_a_splits) {
      initial_ranges.push_back(KeyRange{std::move(cur_start), sk});
      cur_start = std::move(sk);
    }
    initial_ranges.push_back(KeyRange{std::move(cur_start), narrowed_end});

    global->range_queue.Init(std::move(initial_ranges), eff_workers,
                             allow_dynamic_wait, exec_ctx_);
  } else {
    // Mode B: MemTable / single-SST value-only batched morsels over the
    // narrowed range `[narrowed_start, narrowed_end)`.
    global->use_range_morsels = false;
    RocksPerfAccum init_perf;
    {
      ScopedRocksPerfGuard init_guard(telemetry_ != nullptr, &init_perf);
      global->shared_iter = txn_->ScanRangeNoSsi(
          narrowed_start, narrowed_end, ScanDirection::FORWARD,
          global->read_opts, activity);
    }
    if (telemetry_ != nullptr && plan_node_ != nullptr && init_perf.HasAny()) {
      telemetry_->AddProfileStats(
          plan_node_, init_perf.io_wait_ms, /*lock_wait_ms=*/0.0,
          init_perf.multiget_calls, init_perf.multiget_keys,
          init_perf.block_cache_hits, init_perf.block_cache_misses,
          init_perf.storage_bytes_read);
    }
    if (!global->shared_iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan::CreateGlobalState failed to open MVCC iterator");
    }
    if (!global->shared_iter->status().ok()) {
      return global->shared_iter->status();
    }
  }

  return global;
}

Result<std::shared_ptr<GlobalSourceState>>
PhysicalSeqScan::CreateGlobalSourceState(const ParallelSourceRequest& req) {
  auto gs_res = CreateGlobalState(req.max_workers, !req.for_streaming_gather);
  if (!gs_res.ok()) {
    return gs_res.status();
  }
  return std::shared_ptr<GlobalSourceState>(std::move(gs_res.value()));
}

std::unique_ptr<PhysicalSource> PhysicalSeqScan::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state, uint32_t worker_id) const {
  auto typed = std::static_pointer_cast<SeqScanGlobalState>(
      std::move(global_state));
  return CreateWorkerSource(std::move(typed), worker_id);
}

std::unique_ptr<PhysicalSource> PhysicalSeqScan::CreateWorkerSource(
    std::shared_ptr<SeqScanGlobalState> global_state,
    uint32_t worker_id) const {
  return std::make_unique<SeqScanWorkerSource>(std::move(global_state),
                                               worker_id);
}

}  // namespace rocksql
