#pragma once

// =============================================================================
// columnar/table_scan_session.hpp — Format-Agnostic Vectorized Table Scan API
// =============================================================================
//
// Defines the unified scan-session contract bridging `PhysicalSeqScan`
// (`rocksql_execution`) to both storage engines without introducing upward
// dependencies from `rocksql_columnar`:
//
//   - `ColumnarScanSession` (`rocksql_columnar`): parallel RowGroup morsels,
//     ZoneMap / RuntimeFilter pruning, 4K Mini-Block Late Materialization,
//     `DeltaStore` merge, and RYOW overlay.
//   - `RowStoreScanSession` (`rocksql_execution`): RocksDB `TxnIterator` scans
//     over Mode A `DynamicRangeQueue`, Mode B morsels, and two-stage late
//     materialization.
//
// Dependency Invariant:
//   Depends strictly on `common/`, `runtime/`, `storage/scan_options.hpp`, and
//   `catalog/catalog_types.hpp` (zero `execution/`, `planner/`, `optimizer/`,
//   `ddl/`, `server/`, or `<rocksdb/...>`).
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "runtime/resource/workload_budget.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "runtime/vector/vector.hpp"
#include "storage/scan_options.hpp"

namespace rocksql {

class Transaction;

// Supported single-column comparison and nullability predicates pushed down
// into `TableScanSession` for O(1) RowGroup ZoneMap pruning and Mini-Block
// Late Materialization.
enum class ScanPredOp : uint8_t {
  EQ = 0,
  NE = 1,
  LT = 2,
  LE = 3,
  GT = 4,
  GE = 5,
  IS_NULL = 6,
  IS_NOT_NULL = 7,
  IN_LIST = 8,
  BETWEEN = 9,
};

// Single-column pushed predicate with optional pre-encoded MemComparable
// ascending bounds (`KeyCodec::EncodeValueAsc`) for O(1) ZoneMap checks.
//
// Type & NULL Invariants:
//   - Every non-NULL literal (`literal`, `literal_hi`, `in_values[i]`) MUST
//     strictly match `table.columns[col_idx].type` (including exact `NUMERIC`
//     precision and scale).
//   - SQL `NULL` values are NEVER encoded into `encoded_lo`, `encoded_hi`, or
//     `encoded_in`.
struct PushedColumnPredicate {
  uint32_t col_idx = 0;           // Logical index in `TableCatalogEntry::columns`
  uint32_t col_id = 0;            // Immutable `ColumnDef::col_id`
  ScanPredOp op = ScanPredOp::EQ;

  Value literal;                  // Used by EQ/NE/LT/LE/GT/GE and BETWEEN lo
  Value literal_hi;               // Used by BETWEEN hi
  std::vector<Value> in_values;   // Used by IN_LIST

  // Pre-encoded MemComparable ascending keys (`KeyCodec::EncodeValueAsc`).
  std::string encoded_lo;
  std::string encoded_hi;
  std::vector<std::string> encoded_in;
};

// Validates literal types against `col_type` (requiring exact match, including
// `NUMERIC(precision, scale)`) and populates `encoded_lo`, `encoded_hi`, and
// `encoded_in` for all non-NULL comparison literals via
// `KeyCodec::EncodeValueAsc`. Never encodes SQL `NULL` into the encoded bound
// strings.
[[nodiscard]] Status PopulatePushedPredicateEncodings(
    const LogicalType& col_type, PushedColumnPredicate* pred);

// Evaluates a single-column `PushedColumnPredicate` directly against a decoded
// columnar `Vector` over `row_count` rows, narrowing `*in_out_sel` /
// `*in_out_count` in place under PostgreSQL three-valued SQL filter semantics.
//
// Selection Contract:
//   - If `in_out_sel->empty()`, evaluates logical rows `[0, *in_out_count)`.
//     If all rows survive, `in_out_sel` remains empty; otherwise `in_out_sel`
//     is populated with the surviving row indices and `*in_out_count` is
//     updated to match `in_out_sel->size()`.
//   - If `!in_out_sel->empty()`, evaluates only `in_out_sel->indices[0 ..
//     *in_out_count - 1]`, compacting survivors in place and updating both
//     `in_out_sel->indices.size()` and `*in_out_count`.
//   - Important (Compact Late-Materialized Vectors): when `vec` was decoded
//     compactly via `PaxSegmentReader::DecodeMiniBlockColumn(..., optional_sel,
//     sel_count)` into slots `[0, sel_count)`, callers MUST pass a fresh local
//     selection `[0, sel_count)` (with `row_count = sel_count`) rather than the
//     sparse Mini-Block `SelectionVector`, and then remap surviving local
//     positions back onto the Mini-Block `SelectionVector`
//     (`mb_sel[out++] = mb_sel[local_sel.get_index(k)]`).
void EvalPushedPredicateOnVector(const PushedColumnPredicate& pred,
                                 const Vector& vec, uint32_t row_count,
                                 SelectionVector* in_out_sel,
                                 uint32_t* in_out_count);

// Evaluates a single-column `PushedColumnPredicate` directly against row
// `row_idx` of a flat `Vector` under PostgreSQL three-valued SQL filter
// semantics (zero heap allocations). Used by `RowStoreScanSession` Stage-1
// inline filtering to reject rows BEFORE copying wide payloads into
// `RawRowArena`.
[[nodiscard]] bool EvalPushedPredicateOnRow(const PushedColumnPredicate& pred,
                                            const Vector& vec,
                                            uint32_t row_idx);

// Format-agnostic pushed HashJoin Runtime Filter hook decoupling
// `rocksql_columnar` from `execution/runtime_filter.hpp`.
struct PushedRuntimeFilter {
  static constexpr uint32_t kCompositeColSentinel =
      std::numeric_limits<uint32_t>::max();

  uint32_t col_idx = kCompositeColSentinel;  // Single-column target or sentinel
  uint32_t col_id = kCompositeColSentinel;

  // Optional pre-encoded MemComparable ascending bounds for O(1) ZoneMap
  // RowGroup pruning.
  std::optional<std::string> encoded_min_key;
  std::optional<std::string> encoded_max_key;

  // True when the build side was empty so every RowGroup can be skipped in O(1).
  bool always_false = false;

  // Evaluates the Runtime Filter against a materialized `DataChunk` (matching
  // the scan's projected output schema) and narrows `*in_out_sel` /
  // `*in_out_count` in place.
  std::function<void(const DataChunk&, SelectionVector*, uint32_t*)> eval_fn;
};

// Immutable scan parameters passed to `TableScanSession::Open`.
struct TableScanRequest {
  std::shared_ptr<const TableCatalogEntry> table;

  // Logical indices into `table->columns` to emit in output `DataChunk`s.
  // May be empty for zero-column scans (e.g. `SELECT COUNT(*)`).
  std::vector<uint32_t> projected_col_indices;

  const Transaction* txn = nullptr;

  std::vector<PushedColumnPredicate> pushed_predicates;
  std::vector<PushedRuntimeFilter> pushed_rfs;

  bool preserve_order = false;
  size_t max_batch_rows = kStandardVectorSize;
  std::optional<ScanReadOptions> read_opts_override;

  RootMemoryPool* memory_pool = nullptr;
  std::shared_ptr<QueryExecutionBudget> workload_budget;
  const SessionActivity* activity = nullptr;
  const std::atomic<bool>* cancel_flag = nullptr;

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
  uint64_t row_groups_total = 0;
  uint64_t row_groups_pruned_zonemap = 0;
  uint64_t row_groups_pruned_rf = 0;
  uint64_t mini_blocks_total = 0;
  uint64_t mini_blocks_skipped_late_mat = 0;
  uint64_t delta_rows_merged = 0;
  uint64_t pax_bytes_read = 0;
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
