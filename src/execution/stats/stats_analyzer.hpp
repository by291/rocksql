#pragma once

// =============================================================================
// execution/stats/stats_analyzer.hpp — Shared Table Statistics & Histogram Builder
// =============================================================================
//
// Collects persistent optimizer statistics (`TableStats` / `ColumnStats`) for a
// single relation using a decoupled two-phase pipeline:
//
//   - Phase 1 (`ScanAndSampleTable`): Scans live committed rows under a short
//     pinned `READ_ONLY` `REPEATABLE_READ` MVCC snapshot, accumulating exact
//     row counts, null fractions, exact/capped NDV sets, canonical min/max, and
//     bounded deterministic Vitter Algorithm R reservoir samples into a
//     self-contained `TableAnalyzeSample` that holds ZERO references to the
//     `Transaction` or RocksDB iterators.
//   - Phase 2 (`BuildTableStatsFromSample`): Runs pure-CPU MCV qualification,
//     equi-depth histogram boundary construction, and multi-column extended
//     statistics (`ndistinct`, `dependencies`, `mcv`) strictly AFTER the caller
//     commits and destroys the MVCC snapshot — preventing `ANALYZE` and
//     `AUTO-ANALYZE` from pinning `OldestActiveReadTs()` during CPU computation
//     or synchronous `Catalog::UpdateTableStats()` WAL persistence.
//
// Shared by both:
//   - Manual `ANALYZE [table]` (`Session::ExecuteAnalyze`), checking query
//     cancellation/timeouts via `exec_ctx`.
//   - Background `AUTO-ANALYZE` (`Database::RunAutoAnalyzeOnce`), checking
//     cooperative shutdown via `stop_flag`.
// =============================================================================

#include <ankerl/unordered_dense.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "execution/exec_context.hpp"
#include "execution/stats/spatial_stats_collector.hpp"
#include "plan/inline_index_spec.hpp"
#include "runtime/memory_pool.hpp"
#include "txn/txn.hpp"

namespace rocksql {

class Catalog;
class TxnManager;

// Per-column streaming accumulator populated during Phase 1
// (`ScanAndSampleTable`) and consumed during Phase 2
// (`BuildTableStatsFromSample`).
struct ColumnStatsAccumulator {
  uint64_t null_count = 0;
  uint64_t non_null_count = 0;
  uint64_t total_width_bytes = 0;

  // Maps 8-byte `XXH3_64bits` canonical value hash -> occurrence count capped
  // at `2` (`1` = singleton, `2` = repeated) so Phase 2 knows exact sample
  // distinct count `d` and exact singleton count `f1` for PostgreSQL's
  // Haas-Stokes NDV estimator without unbounded varlen string storage. Cleared
  // and shrunk immediately when `distinct_capped` trips at
  // `kMaxExactNdvSamples`.
  ankerl::unordered_dense::map<uint64_t, uint8_t> distinct_keys;
  bool distinct_capped = false;
  uint64_t distinct_at_cap = 0;
  uint64_t non_null_at_cap = 0;
  uint64_t tracked_distinct_bytes = 0;
  uint64_t tracked_sample_bytes = 0;
  uint64_t tracked_minmax_bytes = 0;

  bool has_min_max = false;
  std::string min_key;
  std::string max_key;
  std::optional<Value> min_val;
  std::optional<Value> max_val;

  // Deterministic Vitter Algorithm R reservoir sample over eligible non-NULL
  // values (`<= kAnalyzeSampleRows`), adaptively capped if pool headroom runs
  // tight while maintaining exact uniform sampling probabilities.
  uint64_t summary_seen = 0;
  bool sample_capped = false;
  std::vector<Value> sample;

  // Dedicated bounded Vitter Algorithm R reservoir for `TypeId::JSONB` columns
  // (`<= 4096` docs, up to 64 KiB/doc, <= 16 MiB soft cap), independent of the
  // 1 KiB scalar value-summary cap so wide JSONB documents still produce
  // structural `JsonbColumnStats` off-snapshot in Phase 2.
  uint64_t jsonb_seen = 0;
  uint64_t tracked_jsonb_bytes = 0;
  bool jsonb_sample_capped = false;
  std::vector<std::string> jsonb_docs;

  // Heap-allocated so non-`GEOMETRY` columns pay only 8 bytes instead of
  // embedding `std::mt19937_64` inline.
  std::unique_ptr<SpatialStatsAccumulator> spatial_acc;
};

// One row-aligned reservoir entry used for multi-column extended statistics
// (`ndistinct`, `dependencies`, `mcv`) when the table defines at least one
// `ExtendedStatDef`.
struct RowReservoirEntry {
  // Projected values aligned 1-to-1 with `TableAnalyzeSample::ext_col_indices`
  // (NULLs preserved).
  std::vector<Value> values;

  // `1` if the value is NULL or satisfies `IsEligibleForValueSummary`; `0` for
  // oversized varlens (> `kMaxStatStringBytes`) or composite/array values.
  std::vector<uint8_t> eligible;
};

// Per-index Phase 1 accumulator populated for expression and partial indexes
// (`CompiledAnalyzeIndexSpec`) during `ScanAndSampleTable` and finalized into
// `TableStats::index_stats` during `BuildTableStatsFromSample`.
struct IndexStatsAccumulator {
  struct ExprKeyAccum {
    uint32_t key_pos = 0;
    LogicalType type{TypeId::SQL_NULL};
    ColumnStatsAccumulator acc;
  };

  uint32_t index_id = 0;
  uint64_t matched_rows = 0;
  std::vector<ExprKeyAccum> expr_keys;
};

// Self-contained output of Phase 1 (`ScanAndSampleTable`). Holds zero
// references to `Transaction` or RocksDB iterators so callers can immediately
// commit and destroy the MVCC snapshot before invoking Phase 2.
struct TableAnalyzeSample {
  // Declared BEFORE `reservation` and sampled containers so `reservation`
  // releases tracked memory deterministically before `tracker` destructs.
  std::unique_ptr<OperatorMemoryPool> tracker;
  TrackedReservation reservation;

  uint32_t table_id = 0;
  size_t user_col_count = 0;
  uint64_t row_count = 0;

  // Sampling metadata populated when `PlanTableSampleRanges` selects bounded
  // multi-bucket range sampling (`is_sampled == true`). When `is_sampled ==
  // false`, `rows_scanned == row_count` and `scale_factor == 1.0`.
  bool is_sampled = false;
  uint64_t rows_scanned = 0;
  double scale_factor = 1.0;

  std::vector<ColumnStatsAccumulator> accs;
  std::vector<IndexStatsAccumulator> index_accs;
  std::vector<uint32_t> ext_col_indices;
  std::unordered_map<uint32_t, size_t> col_idx_to_ext_slot;
  std::vector<RowReservoirEntry> row_sample;
  uint64_t tracked_accs_bytes = 0;
  uint64_t tracked_row_sample_bytes = 0;
  bool row_sample_capped = false;

  TableAnalyzeSample() = default;
  ~TableAnalyzeSample() noexcept { ReleaseTrackedMemory(); }

  TableAnalyzeSample(const TableAnalyzeSample&) = delete;
  TableAnalyzeSample& operator=(const TableAnalyzeSample&) = delete;

  TableAnalyzeSample(TableAnalyzeSample&&) noexcept = default;
  TableAnalyzeSample& operator=(TableAnalyzeSample&& other) noexcept {
    if (this == &other) {
      return *this;
    }
    ReleaseTrackedMemory();
    tracker = std::move(other.tracker);
    reservation = std::move(other.reservation);
    table_id = other.table_id;
    user_col_count = other.user_col_count;
    row_count = other.row_count;
    is_sampled = other.is_sampled;
    rows_scanned = other.rows_scanned;
    scale_factor = other.scale_factor;
    accs = std::move(other.accs);
    index_accs = std::move(other.index_accs);
    ext_col_indices = std::move(other.ext_col_indices);
    col_idx_to_ext_slot = std::move(other.col_idx_to_ext_slot);
    row_sample = std::move(other.row_sample);
    tracked_accs_bytes = other.tracked_accs_bytes;
    tracked_row_sample_bytes = other.tracked_row_sample_bytes;
    row_sample_capped = other.row_sample_capped;
    other.table_id = 0;
    other.user_col_count = 0;
    other.row_count = 0;
    other.is_sampled = false;
    other.rows_scanned = 0;
    other.scale_factor = 1.0;
    other.tracked_accs_bytes = 0;
    other.tracked_row_sample_bytes = 0;
    other.row_sample_capped = false;
    return *this;
  }

  void ReleaseTrackedMemory() noexcept {
    for (ColumnStatsAccumulator& acc : accs) {
      if (acc.spatial_acc != nullptr) {
        acc.spatial_acc->ReleaseMemory(&reservation);
      }
    }
    row_sample.clear();
    row_sample.shrink_to_fit();
    index_accs.clear();
    index_accs.shrink_to_fit();
    accs.clear();
    accs.shrink_to_fit();
    tracked_accs_bytes = 0;
    tracked_row_sample_bytes = 0;
    row_sample_capped = false;
    reservation.Reset();
  }
};

// Phase 1: Scans live committed rows of `table` through the pinned MVCC
// snapshot `txn` and builds a self-contained `TableAnalyzeSample`. Callers
// should commit/destroy `txn` immediately upon return before invoking
// `BuildTableStatsFromSample()`.
//
// Returns `Status::Error(SqlState::QUERY_CANCELED, ...)` promptly if
// `exec_ctx->CheckCancelled()` trips or `*stop_flag` becomes `true`.
// When `workload_budget` (or `exec_ctx->state.workload_budget`) is non-null,
// invokes `OnBatchCheckpoint()` every `kAnalyzeCancelCheckStride` rows so
// background `AUTO-ANALYZE` (`L2_OLAP`) and large manual `ANALYZE` runs yield
// cooperatively to waiting `L0_OLTP` queries.
[[nodiscard]] Result<TableAnalyzeSample> ScanAndSampleTable(
    const Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx = nullptr,
    const std::atomic<bool>* stop_flag = nullptr,
    QueryExecutionBudget* workload_budget = nullptr,
    std::optional<uint64_t> sampling_threshold_bytes = std::nullopt,
    std::span<const CompiledAnalyzeIndexSpec> compiled_index_specs = {});

// Phase 2: Pure-CPU MCV, equi-depth histogram, and multi-column extended
// statistics construction from `sample` with zero `Transaction` or storage
// access.
//
// Checks `exec_ctx->CheckCancelled()` and `*stop_flag` periodically so
// long-running CPU builds abort promptly on timeout, cancel, or shutdown.
[[nodiscard]] Result<TableStats> BuildTableStatsFromSample(
    const TableCatalogEntry& table, TableAnalyzeSample sample,
    const ExecContext* exec_ctx = nullptr,
    const std::atomic<bool>* stop_flag = nullptr,
    QueryExecutionBudget* workload_budget = nullptr);

// Convenience wrapper combining `ScanAndSampleTable` +
// `BuildTableStatsFromSample` for unit tests and single-call callers.
[[nodiscard]] Result<TableStats> AnalyzeSingleTable(
    const Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx = nullptr,
    const std::atomic<bool>* stop_flag = nullptr,
    QueryExecutionBudget* workload_budget = nullptr,
    std::optional<uint64_t> sampling_threshold_bytes = std::nullopt,
    std::span<const CompiledAnalyzeIndexSpec> compiled_index_specs = {});

// Execution options for `RunTableAnalyzePass()`, unifying manual `ANALYZE`
// (`Session::ExecuteAnalyze`) and background `AUTO-ANALYZE`
// (`Database::RunAutoAnalyzeInternal`).
struct AnalyzeRunOptions {
  const ExecContext* exec_ctx = nullptr;
  const std::atomic<bool>* stop_flag = nullptr;
  QueryExecutionBudget* workload_budget = nullptr;
  uint32_t session_pid = 0;

  // Manual `ANALYZE` always bumps `stats_version` so plan caches refresh;
  // background `AUTO-ANALYZE` bumps only on material distribution drift.
  bool force_bump_version = true;

  // Optional caller transaction (non-null only during manual `ANALYZE` inside
  // an explicit `BEGIN` block) so `Catalog::UpdateTableStats` rejects
  // uncommitted transactional DDL changes cleanly with `0A000`.
  Transaction* caller_txn = nullptr;

  // Optional out-parameter receiving the short-lived Phase 1 snapshot `txn_id`
  // (used by `Session::ExecuteAnalyze` for `last_txn_id_` telemetry).
  uint64_t* out_txn_id = nullptr;

  // Optional override for table-scoped range-sampling byte threshold. When
  // unset, inherits `exec_ctx->config.analyze_sampling_threshold_bytes` (or
  // `DbConfig::kDefaultAnalyzeSamplingThresholdBytes`).
  std::optional<uint64_t> sampling_threshold_bytes;

  // Pre-compiled expression-key and partial-index predicates passed by
  // `src/server/` so `ScanAndSampleTable` populates `TableStats::index_stats`
  // without introducing any `parser/`/`binder/`/`optimizer/` dependency here.
  std::vector<CompiledAnalyzeIndexSpec> compiled_index_specs;
};

// Executes the complete two-phase short-snapshot statistics refresh for one
// table (caller MUST already hold `SHARE_UPDATE_EXCLUSIVE` MDL on `table`):
//   1. Snapshots `observed_mods` STRICTLY BEFORE `txn_mgr.Begin()`.
//   2. Opens a short `READ_ONLY` `REPEATABLE_READ` snapshot (WITHOUT adopting
//      the caller's MDL owner), runs `ScanAndSampleTable()`, and immediately
//      commits + destroys the snapshot so `OldestActiveReadTs()` advances.
//   3. Runs pure-CPU `BuildTableStatsFromSample()` + `catalog.UpdateTableStats`
//      with zero active MVCC snapshot.
[[nodiscard]] Result<TableStats> RunTableAnalyzePass(
    Catalog& catalog, TxnManager& txn_mgr, const TableCatalogEntry& table,
    const AnalyzeRunOptions& opts = {});

// Aggregates child partition `TableStats` into parent-level persistent
// `TableStats` (resolving shifted child `col_id`s by column ordinal, merging
// row counts, null fractions, avg widths, NDV, min/max, weighted MCVs, and
// equi-depth histograms) and publishes them via `Catalog::UpdateTableStats()`.
[[nodiscard]] Result<TableStats> AggregatePartitionParentStats(
    Catalog& catalog, const TableCatalogEntry& parent,
    bool force_bump_version = true, Transaction* caller_txn = nullptr);

}  // namespace rocksql
