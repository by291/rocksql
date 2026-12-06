// =============================================================================
// execution/operators/seq_scan.cpp — MVCC Vectorized Sequential Table Scan
// =============================================================================
//
// Implements sequential and morsel-driven parallel `PhysicalSeqScan`:
//   - PK-Prefix Min/Max Runtime Filter Range Narrowing
//     (`ComputeNarrowedTableRange`): tightens the table scan interval
//     `[table_prefix, PrefixUpperBound(table_prefix))` to
//     `[lo_key, PrefixUpperBound(hi_key))` whenever active Runtime Filters
//     constrain the leading Primary Key column of a non-hidden-`_rowid` table.
//     Handles disjoint multi-RF bounds (`min > max`) via instant 0-seek
//     short-circuit in BOTH sequential `GetData()` and parallel
//     `CreateGlobalState()`, and clips Mode A SST split keys strictly within
//     `(narrowed_start, narrowed_end)`.
//   - Two-Stage Late Materialization (`ComputeLateMatPlan` + Path A / Path B):
//     Decodes ONLY columns referenced by active Runtime Filters or an
//     EXPLAIN-preserving fused pure `PhysicalFilter` in Stage 1, evaluates
//     Runtime Filters + fused predicate, and decodes deferred wide payload
//     columns (`TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT`/etc.) in Stage 2 ONLY
//     for surviving rows.
//   - Clean Disjoint Telemetry: when a pure `PhysicalFilter` is fused into
//     `PhysicalSeqScan`, `Pipeline` sets `source_plan_node = nullptr` and this
//     scan separately accounts `scan_ms` vs `filter_eval_ms`, flushing BOTH
//     `(scan_plan_node, pre_filter_rows, scan_ms)` and
//     `(filter_plan_node, post_filter_rows, filter_eval_ms)` in a single
//     `AddStatsBatch()` call on `Close()` / EOF.
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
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

// Estimated row floor at or above which `PhysicalSeqScan` defaults to
// `kOlapScanReadOptions` (`fill_cache = false`, `auto_readahead = true`).
// Matches `CostModel::kDefaultTableRows` (`1000.0`) so both analyzed large
// tables and unanalyzed tables protect OLTP hot blocks, while small analyzed
// tables (`< 1000` rows) and unfiltered small `LIMIT N` probes stay cached.
constexpr double kColdScanCacheBypassRows = 1000.0;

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
void ComputeLateMatPlan(
    std::span<const uint32_t> projected_col_indices,
    std::span<const PhysicalSeqScan::ActiveRuntimeFilter> active_rfs,
    const BoundExpr* pushed_filter,
    std::vector<ProjectedColumnTarget>* early_targets,
    std::vector<ProjectedColumnTarget>* late_targets, bool* use_two_stage) {
  early_targets->clear();
  late_targets->clear();
  *use_two_stage = false;

  const size_t n_proj = projected_col_indices.size();
  if (n_proj == 0 || (active_rfs.empty() && pushed_filter == nullptr)) {
    return;
  }

  std::vector<uint8_t> is_early(n_proj, 0u);
  for (const auto& rf : active_rfs) {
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
    VisitBoundExpr(*pushed_filter, [&](const BoundExpr& e) {
      if (e.kind == BoundExprKind::COLUMN_REF) {
        const auto& col = static_cast<const BoundColumnRefExpr&>(e);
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
//     `KeyCodec::EncodeValueAsc` byte order across all 12 supported types
//     (including `INTERVAL` and canonicalized non-NaN `FLOAT8`).
//   - Uses `PrefixUpperBound(table_prefix + EncodeValueAsc(tight_max))` for
//     `out_end` so composite PK suffixes `(tight_max, pk1, ...)` are 100%
//     preserved.
//   - Sets `*out_empty = true` when multi-RF intersection proves `min > max`.
void ComputeNarrowedTableRange(
    const TableCatalogEntry& table,
    std::span<const PhysicalSeqScan::ActiveRuntimeFilter> active_rfs,
    std::string* out_start, std::string* out_end, bool* out_empty) {
  const std::string table_prefix = KeyCodec::EncodeTablePrefix(table.table_id);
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

  for (const auto& rf : active_rfs) {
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

// Runs the active Runtime Filter cascade over `chunk` (`row_count` rows).
// Returns the surviving count and sets `*out_sel` to the final selection vector
// (or `nullptr` if `active_rfs` is empty).
size_t RunRuntimeFilterCascade(
    const DataChunk& chunk, size_t row_count,
    std::span<const PhysicalSeqScan::ActiveRuntimeFilter> active_rfs,
    SelectionVector* sel_a, SelectionVector* sel_b,
    const SelectionVector** out_sel, std::string* jsonb_scratch) {
  const SelectionVector* cur_sel = nullptr;
  size_t cur_count = row_count;
  bool use_b = false;

  for (const auto& rf : active_rfs) {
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

// Evaluates Path A (two-stage late materialization) over a non-empty raw arena:
//   1. Stage 1: when `!early_already_decoded` (parallel Mode B), decode
//      `early_targets` from `raw_arena` (validating row headers even when
//      `early_targets.empty()`). Sequential Path A and parallel Mode A decode
//      `early_targets` inline directly from `iter_->Value()` BEFORE `Next()`
//      (`early_already_decoded == true`) for zero-copy filter/RF decode.
//   2. Run `active_rfs` (if any) and unconditionally compact `early_targets`
//      + record `surviving_raw_idx` BEFORE `pushed_filter` so pure-RF late
//      materialization keeps early & late columns aligned.
//   3. Run `pushed_filter` (if non-null), timing strictly into `*filter_ms`,
//      compacting `early_targets` and composing `surviving_raw_idx`.
//   4. Stage 2: decode `late_targets` from `raw_arena` ONLY for surviving rows.
// Returns `true` iff `chunk` holds >= 1 surviving row (`false` if batch was
// completely pruned and caller should pull the next batch).
[[nodiscard]] Result<bool> ExecuteTwoStageBatch(
    const PhysicalSeqScan::RawRowArena& raw_arena,
    bool early_already_decoded,
    const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema_types,
    std::span<const ProjectedColumnTarget> early_targets,
    std::span<const ProjectedColumnTarget> late_targets,
    std::span<const PhysicalSeqScan::ActiveRuntimeFilter> active_rfs,
    ExpressionExecutor* filter_exec, SelectionVector* filter_sel,
    DataChunk* chunk, std::string* rf_jsonb_scratch, uint64_t* rf_filtered_out,
    uint64_t* scan_rows_out, uint64_t* filter_rows_out, double* filter_ms_out,
    bool time_filter) {
  const size_t row_count = raw_arena.size();

  // Stage 1: decode early filter/RF columns when not already decoded inline
  // from `TxnIterator::Value()` prior to `Next()`.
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
    cur_count = RunRuntimeFilterCascade(*chunk, row_count, active_rfs, &sel_a,
                                        &sel_b, &cur_sel, rf_jsonb_scratch);

    *rf_filtered_out += static_cast<uint64_t>(row_count - cur_count);
    *scan_rows_out += static_cast<uint64_t>(cur_count);
    if (cur_count == 0) {
      return false;
    }

    // Unconditionally compact ONLY `early_targets` vectors and populate
    // `raw_idx_a` so both pure-RF and RF+filter paths share exact alignment.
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
// when non-null (covering the runtime fallback where `active_rfs` +
// `pushed_filter` cover 100% of projected columns so `late_targets.empty()`).
[[nodiscard]] Result<bool> FinishSingleStageChunk(
    size_t row_count,
    std::span<const PhysicalSeqScan::ActiveRuntimeFilter> active_rfs,
    ExpressionExecutor* filter_exec, SelectionVector* filter_sel,
    DataChunk* chunk, std::string* rf_jsonb_scratch, uint64_t* rf_filtered_out,
    uint64_t* scan_rows_out, uint64_t* filter_rows_out, double* filter_ms_out,
    bool time_filter) {
  chunk->SetCardinality(row_count);
  size_t cur_count = row_count;

  if (!active_rfs.empty()) {
    SelectionVector sel_a;
    SelectionVector sel_b;
    const SelectionVector* cur_sel = nullptr;
    cur_count = RunRuntimeFilterCascade(*chunk, row_count, active_rfs, &sel_a,
                                        &sel_b, &cur_sel, rf_jsonb_scratch);

    *rf_filtered_out += static_cast<uint64_t>(row_count - cur_count);
    *scan_rows_out += static_cast<uint64_t>(cur_count);
    if (cur_count == 0) {
      return false;
    }
    if (cur_count < row_count && cur_sel != nullptr) {
      chunk->Slice(*cur_sel, cur_count);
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

}  // namespace

PhysicalSeqScan::PhysicalSeqScan(
    std::shared_ptr<const TableCatalogEntry> table,
    std::vector<uint32_t> projected_col_indices, const Transaction* txn,
    std::vector<RuntimeFilterProbeSpec> rf_probes, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node, std::unique_ptr<BoundExpr> pushed_filter,
    const PhysicalPlanNode* filter_plan_node, bool preserve_order,
    size_t max_batch_rows)
    : table_(std::move(table)),
      projected_col_indices_(std::move(projected_col_indices)),
      txn_(txn),
      rf_probes_(std::move(rf_probes)),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node),
      pushed_filter_(std::move(pushed_filter)),
      filter_exec_(exec_ctx),
      filter_plan_node_(filter_plan_node),
      preserve_order_(preserve_order),
      max_batch_rows_(max_batch_rows),
      read_opts_((plan_node == nullptr ||
                  plan_node->estimated_rows >= kColdScanCacheBypassRows)
                     ? kOlapScanReadOptions
                     : kOltpScanReadOptions) {
  if (pushed_filter_ != nullptr) {
    filter_exec_.AddExpression(*pushed_filter_);
  }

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
}

PhysicalSeqScan::~PhysicalSeqScan() { Close(); }

void PhysicalSeqScan::FlushFusedTelemetry() noexcept {
  if (telemetry_flushed_ || pushed_filter_ == nullptr ||
      telemetry_ == nullptr) {
    return;
  }
  telemetry_flushed_ = true;

  std::array<detail::PipelineTelemetryTable::StatDelta, 2> deltas;
  size_t count = 0;
  if (plan_node_ != nullptr) {
    deltas[count++] = {plan_node_, local_scan_rows_, local_scan_ms_};
  }
  if (filter_plan_node_ != nullptr) {
    deltas[count++] = {filter_plan_node_, local_filter_rows_, local_filter_ms_};
  }
  if (count > 0) {
    telemetry_->AddStatsBatch(
        std::span<const detail::PipelineTelemetryTable::StatDelta>(
            deltas.data(), count));
  }
}

void PhysicalSeqScan::Close() noexcept {
  iter_.reset();
  raw_arena_.Release();
  FlushFusedTelemetry();

  if (telemetry_ != nullptr && plan_node_ != nullptr && perf_accum_.HasAny()) {
    telemetry_->AddProfileStats(
        plan_node_, perf_accum_.io_wait_ms, /*lock_wait_ms=*/0.0,
        perf_accum_.multiget_calls, perf_accum_.multiget_keys,
        perf_accum_.block_cache_hits, perf_accum_.block_cache_misses,
        perf_accum_.storage_bytes_read);
    perf_accum_.Reset();
  }
}

void PhysicalSeqScan::ResolveRuntimeFilters() {
  active_rfs_.clear();
  rf_short_circuited_ = false;
  if (rf_probes_.empty() || exec_ctx_ == nullptr ||
      !exec_ctx_->config.enable_runtime_filter ||
      exec_ctx_->state.runtime_filters == nullptr) {
    return;
  }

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
      rf_short_circuited_ = true;
      active_rfs_.clear();
      return;
    }
    active_rfs_.push_back(ActiveRuntimeFilter{
        std::move(state), spec.probe_col_idx, spec.table_col_idx,
        spec.probe_col_indices, spec.table_col_indices});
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

  if (!initialized_) {
    ResolveRuntimeFilters();
    initialized_ = true;
    if (rf_short_circuited_) {
      chunk->Reset();
      return SourceResult::FINISHED;
    }

    // Narrow the table scan key range when active Runtime Filters constrain
    // the leading Primary Key column (`pk_col_indices[0]`).
    std::string narrowed_start;
    std::string narrowed_end;
    bool range_empty = false;
    ComputeNarrowedTableRange(*table_, active_rfs_, &narrowed_start,
                              &narrowed_end, &range_empty);
    if (range_empty) {
      rf_short_circuited_ = true;
      chunk->Reset();
      return SourceResult::FINISHED;
    }

    // Build the two-stage late-materialization plan AFTER RF resolution so
    // early/late targets reflect all published Runtime Filters + fused filter.
    ComputeLateMatPlan(projected_col_indices_, active_rfs_,
                       pushed_filter_.get(), &early_targets_, &late_targets_,
                       &use_two_stage_);

    iter_ = txn_->ScanRange(narrowed_start, narrowed_end,
                            ScanDirection::FORWARD, read_opts_);
    if (!iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan failed to open MVCC range iterator");
    }
  }

  if (rf_short_circuited_ || iter_ == nullptr) {
    chunk->Reset();
    return SourceResult::FINISHED;
  }

  if (!iter_->status().ok()) {
    return iter_->status();
  }

  while (true) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        iter_.reset();
        return st;
      }
    }

    chunk->Reset();

    // Clamp per-batch fetch count to `max_batch_rows_` (when unfiltered) and
    // `chunk->capacity()` so small-LIMIT / adaptive-chunk pipelines never
    // exceed allocated vector capacity.
    size_t batch_cap = kStandardVectorSize;
    if (max_batch_rows_ > 0 && pushed_filter_ == nullptr &&
        rf_probes_.empty()) {
      batch_cap = std::min(batch_cap, max_batch_rows_);
    }
    if (chunk->capacity() > 0) {
      batch_cap = std::min(batch_cap, chunk->capacity());
    }

    if (use_two_stage_) {
      // Path A (Phase 6.2 H6.5c): decode `early_targets_` INLINE zero-copy
      // directly from `iter_->Value()` BEFORE `iter_->Next()` (validating row
      // headers even when `early_targets_` is empty), and append raw row bytes
      // into reusable contiguous `raw_arena_` (zero per-row `malloc`/`free`)
      // for Stage 2 late-column decode of surviving rows only.
      raw_arena_.Clear();
      raw_arena_.ReserveRows(batch_cap);
      while (raw_arena_.size() < batch_cap && iter_->Valid()) {
        const std::string_view val = iter_->Value();
        if (Status st = DecodeLiveRowColumnsToChunk(
                val, *table_, full_schema_types_, early_targets_, chunk,
                raw_arena_.size());
            !st.ok()) {
          return st;
        }
        raw_arena_.Append(val);
        iter_->Next();
        if (!iter_->status().ok()) {
          return iter_->status();
        }
      }

      if (raw_arena_.empty()) {
        iter_.reset();
        return SourceResult::FINISHED;
      }

      uint64_t batch_rf_filtered = 0;
      double batch_filter_ms = 0.0;
      auto keep_res = ExecuteTwoStageBatch(
          raw_arena_, /*early_already_decoded=*/true, *table_,
          full_schema_types_, early_targets_, late_targets_, active_rfs_,
          pushed_filter_ != nullptr ? &filter_exec_ : nullptr, &filter_sel_,
          chunk, &rf_jsonb_scratch_, &batch_rf_filtered, &local_scan_rows_,
          &local_filter_rows_, &batch_filter_ms, self_time);
      call_filter_ms += batch_filter_ms;
      local_filter_ms_ += batch_filter_ms;

      if (batch_rf_filtered > 0 && telemetry_ != nullptr &&
          plan_node_ != nullptr) {
        telemetry_->AddRfFilteredRows(plan_node_, batch_rf_filtered);
      }

      if (!keep_res.ok()) {
        return keep_res.status();
      }
      if (!keep_res.value()) {
        continue;
      }
      return SourceResult::HAVE_MORE_OUTPUT;
    }

    // Path B: single-stage direct decode (no deferred late columns, or no RFs
    // and no fused filter). STILL evaluates `pushed_filter_` if non-null!
    size_t row_count = 0;
    while (row_count < batch_cap && iter_->Valid()) {
      if (Status st = DecodeLiveRowToChunk(iter_->Value(), *table_,
                                           full_schema_types_,
                                           projected_col_indices_, chunk,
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
      return SourceResult::FINISHED;
    }

    uint64_t batch_rf_filtered = 0;
    double batch_filter_ms = 0.0;
    auto keep_res = FinishSingleStageChunk(
        row_count, active_rfs_,
        pushed_filter_ != nullptr ? &filter_exec_ : nullptr, &filter_sel_,
        chunk, &rf_jsonb_scratch_, &batch_rf_filtered, &local_scan_rows_,
        &local_filter_rows_, &batch_filter_ms, self_time);
    call_filter_ms += batch_filter_ms;
    local_filter_ms_ += batch_filter_ms;

    if (batch_rf_filtered > 0 && telemetry_ != nullptr &&
        plan_node_ != nullptr) {
      telemetry_->AddRfFilteredRows(plan_node_, batch_rf_filtered);
    }

    if (!keep_res.ok()) {
      return keep_res.status();
    }
    if (!keep_res.value()) {
      continue;
    }
    return SourceResult::HAVE_MORE_OUTPUT;
  }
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
        filter_exec_(global_ != nullptr ? global_->exec_ctx : nullptr) {
    if (global_ != nullptr && global_->pushed_filter != nullptr) {
      filter_exec_.AddExpression(*global_->pushed_filter);
    }
  }

  ~SeqScanWorkerSource() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  void Close() noexcept override {
    ReleaseBuffers();

    if (global_ != nullptr && global_->telemetry != nullptr) {
      if (local_rf_filtered_ > 0 && global_->plan_node != nullptr) {
        global_->telemetry->AddRfFilteredRows(global_->plan_node,
                                              local_rf_filtered_);
        local_rf_filtered_ = 0;
      }

      if (global_->plan_node != nullptr && perf_accum_.HasAny()) {
        global_->telemetry->AddProfileStats(
            global_->plan_node, perf_accum_.io_wait_ms, /*lock_wait_ms=*/0.0,
            perf_accum_.multiget_calls, perf_accum_.multiget_keys,
            perf_accum_.block_cache_hits, perf_accum_.block_cache_misses,
            perf_accum_.storage_bytes_read);
        perf_accum_.Reset();
      }

      // When a pure `PhysicalFilter` is fused into this parallel scan, flush
      // worker-local disjoint scan vs filter telemetry once on close.
      if (!telemetry_flushed_ && global_->pushed_filter != nullptr) {
        telemetry_flushed_ = true;
        std::array<detail::PipelineTelemetryTable::StatDelta, 2> deltas;
        size_t count = 0;
        if (global_->plan_node != nullptr) {
          deltas[count++] = {global_->plan_node, local_scan_rows_,
                             local_scan_ms_};
        }
        if (global_->filter_plan_node != nullptr) {
          deltas[count++] = {global_->filter_plan_node, local_filter_rows_,
                             local_filter_ms_};
        }
        if (count > 0) {
          global_->telemetry->AddStatsBatch(
              std::span<const detail::PipelineTelemetryTable::StatDelta>(
                  deltas.data(), count));
        }
      }
    }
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

    const bool self_time =
        (global_->pushed_filter != nullptr && global_->telemetry != nullptr);
    const auto call_t0 = self_time ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
    double call_filter_ms = 0.0;

    struct WorkerTimingGuard {
      bool enabled = false;
      std::chrono::steady_clock::time_point t0;
      double* filter_ms = nullptr;
      double* scan_ms_acc = nullptr;

      ~WorkerTimingGuard() noexcept {
        if (enabled) {
          const double total_ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
          *scan_ms_acc += std::max(0.0, total_ms - *filter_ms);
        }
      }
    } timing_guard{self_time, call_t0, &call_filter_ms, &local_scan_ms_};
    ScopedRocksPerfGuard perf_guard(global_->telemetry != nullptr,
                                    &perf_accum_);

    while (true) {
      if (global_->exec_ctx != nullptr) {
        if (Status st = global_->exec_ctx->CheckCancelled(); !st.ok()) {
          ReleaseBuffers();
          return st;
        }
      }

      chunk->Reset();

      // Pull the next batch from Mode A (lock-free range morsels) or Mode B
      // (mutex-guarded raw value arena).
      if (global_->use_two_stage) {
        // Path A: Mode A decodes `early_targets` inline zero-copy directly
        // from `range_iter_->Value()` BEFORE `Next()` while appending to
        // `raw_arena_`; Mode B copies raw rows into `raw_arena_` under
        // `iter_mu` and decodes `early_targets` lock-free outside the mutex.
        raw_arena_.Clear();
        bool early_decoded_inline = false;
        if (global_->use_range_morsels) {
          if (Status st = FillRawArenaFromModeA(chunk); !st.ok()) {
            ReleaseBuffers();
            return st;
          }
          early_decoded_inline = true;
        } else {
          if (Status st = FillRawArenaFromModeB(); !st.ok()) {
            ReleaseBuffers();
            return st;
          }
        }

        if (raw_arena_.empty()) {
          return SourceResult::FINISHED;
        }

        double batch_filter_ms = 0.0;
        auto keep_res = ExecuteTwoStageBatch(
            raw_arena_, early_decoded_inline, *global_->table,
            global_->full_schema_types, global_->early_targets,
            global_->late_targets, global_->active_rfs,
            global_->pushed_filter != nullptr ? &filter_exec_ : nullptr,
            &filter_sel_, chunk, &rf_jsonb_scratch_, &local_rf_filtered_,
            &local_scan_rows_, &local_filter_rows_, &batch_filter_ms,
            self_time);
        call_filter_ms += batch_filter_ms;
        local_filter_ms_ += batch_filter_ms;

        if (!keep_res.ok()) {
          ReleaseBuffers();
          return keep_res.status();
        }
        if (!keep_res.value()) {
          continue;
        }
        return SourceResult::HAVE_MORE_OUTPUT;
      }

      // Path B: single-stage direct decode (still evaluates `pushed_filter`
      // whenever non-null!).
      size_t row_count = 0;
      if (global_->use_range_morsels) {
        auto rows_res = DecodeModeABatchDirect(chunk);
        if (!rows_res.ok()) {
          ReleaseBuffers();
          return rows_res.status();
        }
        row_count = rows_res.value();
      } else {
        raw_arena_.Clear();
        if (Status st = FillRawArenaFromModeB(); !st.ok()) {
          ReleaseBuffers();
          return st;
        }
        for (size_t i = 0; i < raw_arena_.size(); ++i) {
          if (Status st = DecodeLiveRowToChunk(
                  raw_arena_.Row(i), *global_->table,
                  global_->full_schema_types, global_->projected_col_indices,
                  chunk, i);
              !st.ok()) {
            ReleaseBuffers();
            return st;
          }
        }
        row_count = raw_arena_.size();
      }

      if (row_count == 0) {
        return SourceResult::FINISHED;
      }

      double batch_filter_ms = 0.0;
      auto keep_res = FinishSingleStageChunk(
          row_count, global_->active_rfs,
          global_->pushed_filter != nullptr ? &filter_exec_ : nullptr,
          &filter_sel_, chunk, &rf_jsonb_scratch_, &local_rf_filtered_,
          &local_scan_rows_, &local_filter_rows_, &batch_filter_ms, self_time);
      call_filter_ms += batch_filter_ms;
      local_filter_ms_ += batch_filter_ms;

      if (!keep_res.ok()) {
        ReleaseBuffers();
        return keep_res.status();
      }
      if (!keep_res.value()) {
        continue;
      }
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }

 private:
  // Releases worker-local iterator and raw batch buffers on error/cancel
  // without marking `telemetry_flushed_ = true`, so `WorkerTimingGuard` still
  // accounts for the final call before `Close()` flushes telemetry once.
  void ReleaseBuffers() noexcept {
    range_iter_.reset();
    if (range_active_ && global_ != nullptr && global_->use_range_morsels) {
      range_active_ = false;
      global_->range_queue.MarkWorkerInactive(worker_id_);
    }
    raw_arena_.Release();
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

      range_iter_ = global_->txn->ScanRangeNoSsi(
          rng.start_key, rng.end_key, ScanDirection::FORWARD,
          global_->read_opts);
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

  [[nodiscard]] Status FillRawArenaFromModeA(DataChunk* chunk) {
    raw_arena_.ReserveRows(kStandardVectorSize);
    while (raw_arena_.size() < kStandardVectorSize) {
      if (Status st = EnsureModeARangeValid(); !st.ok()) {
        return st;
      }
      if (range_iter_ == nullptr || !range_iter_->Valid()) {
        break;
      }
      const std::string_view val = range_iter_->Value();
      if (Status st = DecodeLiveRowColumnsToChunk(
              val, *global_->table, global_->full_schema_types,
              global_->early_targets, chunk, raw_arena_.size());
          !st.ok()) {
        return st;
      }
      raw_arena_.Append(val);
      ++rows_in_range_;
      range_iter_->Next();
      if (!range_iter_->status().ok()) {
        return range_iter_->status();
      }
    }

    // Chunk-boundary dynamic split check (victim owns `local_end_` exclusively
    // and splits strictly after the unconsumed `LogicalKey()`).
    if (range_active_ && range_iter_ != nullptr && range_iter_->Valid() &&
        range_iter_->LogicalKey() < local_end_) {
      global_->range_queue.MaybeSplitActive(
          worker_id_, range_iter_->LogicalKey(), &local_end_, rows_in_range_);
    }
    return Status::Ok();
  }

  [[nodiscard]] Result<size_t> DecodeModeABatchDirect(DataChunk* chunk) {
    size_t row_count = 0;
    while (row_count < kStandardVectorSize) {
      if (Status st = EnsureModeARangeValid(); !st.ok()) {
        return st;
      }
      if (range_iter_ == nullptr || !range_iter_->Valid()) {
        break;
      }
      if (Status st = DecodeLiveRowToChunk(
              range_iter_->Value(), *global_->table, global_->full_schema_types,
              global_->projected_col_indices, chunk, row_count);
          !st.ok()) {
        return st;
      }
      ++row_count;
      ++rows_in_range_;
      range_iter_->Next();
      if (!range_iter_->status().ok()) {
        return range_iter_->status();
      }
    }

    if (range_active_ && range_iter_ != nullptr && range_iter_->Valid() &&
        range_iter_->LogicalKey() < local_end_) {
      global_->range_queue.MaybeSplitActive(
          worker_id_, range_iter_->LogicalKey(), &local_end_, rows_in_range_);
    }
    return row_count;
  }

  [[nodiscard]] Status FillRawArenaFromModeB() {
    std::lock_guard<std::mutex> lk(global_->iter_mu);
    if (global_->iter_exhausted || global_->shared_iter == nullptr) {
      return Status::Ok();
    }
    if (!global_->shared_iter->status().ok()) {
      Status err = global_->shared_iter->status();
      global_->shared_iter.reset();
      global_->iter_exhausted = true;
      return err;
    }

    raw_arena_.ReserveRows(kStandardVectorSize);
    while (raw_arena_.size() < kStandardVectorSize &&
           global_->shared_iter->Valid()) {
      const std::string_view val = global_->shared_iter->Value();
      raw_arena_.Append(val);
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
    return Status::Ok();
  }

  // Declared FIRST so `global_->pushed_filter` outlives worker-local
  // `filter_exec_` during destruction.
  std::shared_ptr<SeqScanGlobalState> global_;
  uint32_t worker_id_ = 0;
  ExpressionExecutor filter_exec_;
  SelectionVector filter_sel_;
  std::unique_ptr<TxnIterator> range_iter_;
  std::string local_end_;
  uint64_t rows_in_range_ = 0;
  bool range_active_ = false;
  PhysicalSeqScan::RawRowArena raw_arena_;
  std::string rf_jsonb_scratch_;
  uint64_t local_rf_filtered_ = 0;
  uint64_t local_scan_rows_ = 0;
  double local_scan_ms_ = 0.0;
  uint64_t local_filter_rows_ = 0;
  double local_filter_ms_ = 0.0;
  bool telemetry_flushed_ = false;
  RocksPerfAccum perf_accum_;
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
  global->read_opts = read_opts_;

  // 1. Resolve published Runtime Filters once on coordinator.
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
        global->short_circuited = true;
        global->active_rfs.clear();
        return global;
      }
      global->active_rfs.push_back(ActiveRuntimeFilter{
          std::move(state), spec.probe_col_idx, spec.table_col_idx,
          spec.probe_col_indices, spec.table_col_indices});
    }
  }

  // 2. Narrow table scan range using leading PK Min/Max Runtime Filters.
  //    On disjoint multi-RF bounds (`min > max`), short-circuit immediately
  //    BEFORE `RecordSsiReadRange` and split-key collection (0 seeks, 0 locks).
  std::string narrowed_start;
  std::string narrowed_end;
  bool range_empty = false;
  ComputeNarrowedTableRange(*table_, global->active_rfs, &narrowed_start,
                            &narrowed_end, &range_empty);
  if (range_empty) {
    global->short_circuited = true;
    global->active_rfs.clear();
    return global;
  }

  // 3. Build the two-stage late-materialization plan AFTER RF resolution so
  //    every worker shares the exact same immutable `early_targets` /
  //    `late_targets` / `use_two_stage` plan lock-free.
  ComputeLateMatPlan(global->projected_col_indices, global->active_rfs,
                     global->pushed_filter.get(), &global->early_targets,
                     &global->late_targets, &global->use_two_stage);

  // 4. Register narrowed SIRead range ONCE on coordinator; workers use
  //    lock-free `ScanRangeNoSsi`.
  if (Status st = txn_->RecordSsiReadRange(narrowed_start, narrowed_end);
      !st.ok()) {
    return st;
  }

  // 5. Collect SST split keys and clip strictly inside `(narrowed_start,
  //    narrowed_end)` so Mode A morsels never escape the narrowed RF bounds.
  std::vector<std::string> split_keys;
  if (txn_->storage_access() != nullptr && num_workers > 1) {
    std::vector<std::string> raw_splits =
        txn_->storage_access()->CollectTableSplitKeys(
            table_->table_id, static_cast<size_t>(num_workers) * 4);
    split_keys.reserve(raw_splits.size());
    for (std::string& sk : raw_splits) {
      if (sk > narrowed_start && sk < narrowed_end) {
        split_keys.push_back(std::move(sk));
      }
    }
  }

  if (!split_keys.empty() && split_keys.size() + 1 >= num_workers) {
    // Mode A: narrowed multi-SST disjoint half-open key-range morsels with
    // prefix-free 4x initial over-partitioning and skew-resilient work stealing.
    global->use_range_morsels = true;
    std::vector<KeyRange> initial_ranges;
    initial_ranges.reserve(split_keys.size() + 1);
    std::string cur_start = narrowed_start;
    for (std::string& sk : split_keys) {
      initial_ranges.push_back(KeyRange{std::move(cur_start), sk});
      cur_start = std::move(sk);
    }
    initial_ranges.push_back(
        KeyRange{std::move(cur_start), narrowed_end});

    const uint32_t eff_workers = std::max<uint32_t>(1, num_workers);
    global->range_queue.Init(std::move(initial_ranges), eff_workers,
                             allow_dynamic_wait, exec_ctx_);
    global->range_queue.OverPartitionInitial(
        static_cast<size_t>(eff_workers) * 4);
  } else {
    // Mode B: MemTable / single-SST value-only batched morsels over the
    // narrowed range `[narrowed_start, narrowed_end)`. Wrap `ScanRangeNoSsi`
    // in `ScopedRocksPerfGuard` so RocksDB initializes `DBIter` with perf
    // tracking enabled AND accounts for coordinator `Seek()` I/O bytes.
    global->use_range_morsels = false;
    RocksPerfAccum init_perf;
    {
      ScopedRocksPerfGuard init_guard(telemetry_ != nullptr, &init_perf);
      global->shared_iter = txn_->ScanRangeNoSsi(
          narrowed_start, narrowed_end, ScanDirection::FORWARD,
          global->read_opts);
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
  auto gs_res =
      CreateGlobalState(req.max_workers, !req.for_streaming_gather);
  if (!gs_res.ok()) {
    return gs_res.status();
  }
  return std::shared_ptr<GlobalSourceState>(std::move(gs_res.value()));
}

std::unique_ptr<PhysicalSource> PhysicalSeqScan::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state,
    uint32_t worker_id) const {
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
