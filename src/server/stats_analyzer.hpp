#pragma once

// =============================================================================
// server/stats_analyzer.hpp — Shared Table Statistics, MCV & Histogram Builder
// =============================================================================
//
// Collects persistent optimizer statistics (`TableStats` / `ColumnStats`) for a
// single relation under a pinned `READ_ONLY` `REPEATABLE_READ` MVCC snapshot.
//
// Shared by both:
//   - Manual `ANALYZE [table]` (`Session::ExecuteAnalyze`), checking query
//     cancellation/timeouts via `exec_ctx`.
//   - Background `AUTO-ANALYZE` (`Database::RunAutoAnalyzeOnce`), checking
//     cooperative shutdown via `stop_flag`.
//
// Collection Strategy (Single Sequential Snapshot Pass):
//   1. Exact full-table counts: `row_count`, per-column `null_frac`, exact
//      `min_val` / `max_val` (via canonical `KeyCodec::EncodeValueAsc` order),
//      and exact-up-to-65,536 / linearly-extrapolated `ndv`.
//   2. Bounded-memory Reservoir Sampling (deterministic Vitter Algorithm R,
//      capped at `kAnalyzeSampleRows = 30,000` non-NULL values per column):
//      builds Top-`kMaxMcvEntries` Most Common Values (`mcv`) and up to
//      `kMaxHistogramBuckets` equi-depth quantile boundaries (`histogram_bounds`)
//      over the remaining non-MCV sample values.
// =============================================================================

#include <atomic>

#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "txn/txn.hpp"

namespace rocksql {

// Scans live committed rows of `table` through the pinned MVCC snapshot `txn`
// and computes `TableStats` (row count, null fractions, NDV, min/max, MCVs,
// and equi-depth histogram bounds) across all user columns (excluding hidden
// `_rowid`).
//
// Returns `Status::Error(SqlState::QUERY_CANCELED, ...)` promptly if
// `exec_ctx->CheckCancelled()` trips or `*stop_flag` becomes `true`.
[[nodiscard]] Result<TableStats> AnalyzeSingleTable(
    const Transaction& txn, const TableCatalogEntry& table,
    const ExecContext* exec_ctx = nullptr,
    const std::atomic<bool>* stop_flag = nullptr);

}  // namespace rocksql
