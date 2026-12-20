#pragma once

// =============================================================================
// execution/scan/table_scan_session.hpp — Format-Agnostic Table Scan Contract
// =============================================================================
//
// Defines the unified scan-session contract bridging `PhysicalSeqScan`
// (`execution/operators/seq_scan.cpp`) symmetrically to both storage engines:
//
//   - `RowStoreScanSession` (`execution/scan/row_store_scan_session.hpp`):
//     RocksDB `TxnIterator` scans over Mode A `DynamicRangeQueue`, Mode B
//     morsels, and two-stage late materialization (zero `columnar/` includes).
//   - `ColumnarScanSession` (`execution/scan/columnar_scan_session.hpp`):
//     PAX RowGroup morsels, ZoneMap / RuntimeFilter pruning, 4K Mini-Block
//     Late Materialization, `DeltaStore` merge, and RYOW overlay.
//
// Pushed predicate & runtime-filter value contracts (`PushedColumnPredicate`,
// `PushedRuntimeFilter`) live in `storage/scan_predicate.hpp` so
// `src/columnar/` stays strictly free of `execution/` dependencies.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/vector/data_chunk.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/workload_budget.hpp"
#include "storage/scan_options.hpp"
#include "storage/scan_predicate.hpp"

namespace rocksql {

class Transaction;

// Immutable scan parameters passed to `TableScanSession::Open`.
struct TableScanRequest {
  std::shared_ptr<const TableCatalogEntry> table;

  // Logical indices into `table->columns` to emit in output `DataChunk`s.
  // May be empty for zero-column scans (e.g. `SELECT COUNT(*)`).
  std::vector<uint32_t> projected_col_indices;

  const Transaction* txn = nullptr;

  std::vector<PushedColumnPredicate> pushed_predicates;
  std::vector<PushedRuntimeFilter> pushed_rfs;
  std::vector<PushedSpatialPredicate> pushed_spatial_predicates;

  bool preserve_order = false;
  size_t max_batch_rows = kStandardVectorSize;
  std::optional<ScanReadOptions> read_opts_override;

  RootMemoryPool* memory_pool = nullptr;
  std::shared_ptr<QueryExecutionBudget> workload_budget;
  const SessionActivity* activity = nullptr;
  const std::atomic<bool>* cancel_flag = nullptr;

  // Optional override capping in-memory `S_patch + RYOW` overlay bytes on cold
  // tiered scans before engaging O(1)-RAM streaming fallback (`0` = default
  // `16 MiB`). Primarily used by unit/integration tests.
  uint64_t max_in_memory_patch_bytes = 0;

  // Bounded catch-up wait for columnar replicas before falling back cleanly
  // to the authoritative transactional RowStore.
  uint64_t catchup_timeout_ms = 100;
};

// Unified execution and pruning counters returned by
// `TableScanSession::Telemetry()` for `EXPLAIN (ANALYZE, BUFFERS)` and tests.
struct TableScanTelemetry {
  uint64_t rows_scanned = 0;
  uint64_t rows_filtered_pushed = 0;
  uint64_t rows_filtered_rf = 0;
  uint64_t segments_pruned = 0;
  uint64_t row_groups_total = 0;
  uint64_t row_groups_pruned_zonemap = 0;
  uint64_t row_groups_pruned_rf = 0;
  uint64_t mini_blocks_total = 0;
  uint64_t mini_blocks_skipped_late_mat = 0;
  uint64_t delta_rows_merged = 0;
  uint64_t patch_rows_merged = 0;
  uint64_t stage_rows_scanned = 0;
  uint64_t cold_tombstones_applied = 0;
  uint64_t pax_bytes_read = 0;
  uint64_t toast_fetches = 0;
  uint64_t toast_bytes_read = 0;
  bool fell_back_to_row_store = false;
};

// Abstract format-agnostic vectorized table scan session supporting both
// sequential single-worker and lock-free parallel multi-worker execution.
class TableScanSession {
 public:
  virtual ~TableScanSession() = default;

  // Initializes scan metadata, registers mandatory SSI read ranges, and
  // prepares morsel state. Must be called once before `OpenWorker`.
  [[nodiscard]] virtual Status Open(const TableScanRequest& req) = 0;

  // Returns true after `Open()` when a columnar scan cannot safely serve the
  // requested snapshot (e.g. replica missing, dropping, resyncing, catch-up
  // timed out, or oversized RYOW write set) and the caller must fall back to
  // `RowStoreScanSession`.
  [[nodiscard]] virtual bool NeedsRowStoreFallback() const noexcept {
    return false;
  }

  // True iff this session supports parallel `OpenWorker`/`NextChunk` calls
  // across multiple concurrent worker IDs.
  [[nodiscard]] virtual bool SupportsParallel() const noexcept = 0;

  // Recommends a worker count in `[1, max_workers]` based on available morsels.
  [[nodiscard]] virtual size_t RecommendedWorkers(
      size_t max_workers) const noexcept = 0;

  // Initializes per-worker scan state for `worker_id` in `[0, num_workers)`.
  [[nodiscard]] virtual Status OpenWorker(size_t worker_id,
                                          size_t num_workers) = 0;

  // Produces the next vectorized `DataChunk` for `worker_id`. Sets `out` to
  // cardinality `0` (empty chunk) with `Status::Ok()` when this worker's
  // morsels are exhausted.
  [[nodiscard]] virtual Status NextChunk(size_t worker_id, DataChunk* out) = 0;

  // Releases per-worker scratch state and merges worker counters into session
  // telemetry.
  virtual void CloseWorker(size_t worker_id) noexcept = 0;

  // Returns aggregated telemetry counters across all workers.
  [[nodiscard]] virtual TableScanTelemetry Telemetry() const = 0;

  // Releases all session-level pins, iterators, and memory reservations.
  virtual void Close() noexcept = 0;
};

}  // namespace rocksql
