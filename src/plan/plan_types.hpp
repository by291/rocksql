#pragma once

// =============================================================================
// plan/plan_types.hpp — Shared Binder-Free Plan Metadata & Index Scan Specs
// =============================================================================
//
// Houses plan-level value types, schema helpers, and parameterized index-scan
// range templates shared across `LogicalPlanNode` (`rocksql_planner`),
// `PhysicalPlanNode` (`rocksql_plan`), `Optimizer`, and `Execution`.
//
// Layer Isolation:
//   - Lives in `rocksql_plan` (`PUBLIC rocksql_catalog rocksql_function`).
//   - Strictly FREE of `binder/`, `parser/`, `optimizer/`, `execution/`, and
//     `planner/logical_plan.hpp`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/types/type.hpp"
#include "storage/scan_options.hpp"
#include "txn/lock_mode.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Schema & Row-Width Descriptors
// -----------------------------------------------------------------------------

// Synthetic projected column index carrying the concrete child partition's
// `table_id` (`TypeId::INT4`) through scans, filters, and joins into parent
// `UPDATE`, `DELETE`, and `SELECT ... FOR UPDATE / FOR SHARE` operators.
// Distinct from every valid physical column index and from `UINT32_MAX`
// (unset sentinel). Strictly lives in `plan/plan_types.hpp` (Rule 2v).
inline constexpr uint32_t kPartitionTableIdColIdx = UINT32_MAX - 1u;

// Resolves the `LogicalType` of a projected column index on `table`, handling
// the virtual `kPartitionTableIdColIdx` (`TypeId::INT4`) without out-of-bounds
// access into `table.columns`.
[[nodiscard]] inline LogicalType ResolveProjectedColumnType(
    const TableCatalogEntry& table, uint32_t col_idx) noexcept {
  if (col_idx == kPartitionTableIdColIdx) {
    return LogicalType{TypeId::INT4};
  }
  if (col_idx < table.columns.size()) {
    return table.columns[col_idx].type;
  }
  return LogicalType{TypeId::INVALID};
}

// Output column descriptor shared across LogicalPlan, PhysicalPlan, and
// QueryResult schemas.
struct ColumnSchema {
  std::string name;
  LogicalType type;

  bool operator==(const ColumnSchema&) const = default;
};

// Extracts the `LogicalType` vector from any `ColumnSchema` span (shared across
// planner, optimizer, and execution operators).
[[nodiscard]] inline std::vector<LogicalType> ExtractSchemaTypes(
    std::span<const ColumnSchema> schema) {
  std::vector<LogicalType> types;
  types.reserve(schema.size());
  for (const ColumnSchema& col : schema) {
    types.push_back(col.type);
  }
  return types;
}

// Computes the output schema of a join operator given `jt`, `lhs`, `rhs`, and
// optional mark column name (`__mark` for `JoinType::MARK`).
[[nodiscard]] std::vector<ColumnSchema> JoinOutputSchema(
    JoinType jt, std::span<const ColumnSchema> lhs,
    std::span<const ColumnSchema> rhs, std::string_view mark_name = "__mark");

// Per-tuple fixed header overhead (bytes) shared between `CostModel` and
// `AdaptiveInljProbeOp` row-width estimation.
inline constexpr double kTupleHeaderOverheadBytes = 24.0;

// Estimates average table row width (bytes) from catalog column definitions and
// optional live `TableStats` (falling back to `DefaultTypeWidthBytes` when
// column stats are unavailable). Shared by `CostModel` and runtime AQE-2 so
// cached generic plans reflect up-to-date `TableStats` without coupling
// `src/execution/` to `src/optimizer/`.
[[nodiscard]] double EstimateTableRowWidthBytes(
    const TableCatalogEntry& table,
    const std::shared_ptr<const TableStats>& tbl_stats) noexcept;

// Estimates average byte width of ONLY `projected_col_indices` (omitting the
// row-store 24B `kTupleHeaderOverheadBytes`), floored at 4.0B for 0-column
// `COUNT(*)` scans. Used by columnar/PAX access paths so I/O scales linearly
// with projected columns rather than full table width.
[[nodiscard]] double EstimateProjectedColumnsWidthBytes(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const std::shared_ptr<const TableStats>& tbl_stats) noexcept;

// -----------------------------------------------------------------------------
// Dual-Format Storage Access-Path Descriptor
// -----------------------------------------------------------------------------

// Classifies the physical table/index access strategy evaluated by `CostModel`
// and lowered into scan nodes, decoupling storage-engine assumptions from
// generic cost formulas.
enum class AccessPathKind : uint8_t {
  ROW_SEQ_SCAN = 0,   // Full clustered row-store table scan (`cf_data`)
  PK_POINT_GET = 1,   // Clustered PK point lookup (`Get` / `MultiGet`)
  PK_RANGE_SCAN = 2,  // Clustered PK contiguous range scan (`cf_data`)
  SECONDARY_INDEX_COVERING = 3,  // Index-only secondary scan (`cf_index`)
  SECONDARY_INDEX_LOOKUP =
      4,              // Secondary scan (`cf_index`) + PK lookup (`cf_data`)
  COLUMNAR_SCAN = 5,  // Projected-column scan over columnar/PAX row groups
};

// Format-agnostic scan access-path descriptor replacing scattered boolean flags
// (`is_pk_point_get`, `is_pk_range`, `no_extra_lookup`) and hardcoded full-row
// width assumptions across `CostModel`, `IndexSelection`, and `PhysicalOptimizer`.
struct StorageAccessPath {
  StorageFormat format = StorageFormat::ROW_ROCKSDB;
  AccessPathKind kind = AccessPathKind::ROW_SEQ_SCAN;

  double estimated_scan_rows = 1.0;
  size_t range_count = 1;

  // Full row width in bytes (used for row-store `cf_data` reads & base lookups).
  double table_row_width_bytes = 64.0;
  // Effective width read per row by this path:
  //   - `ROW_SEQ_SCAN` / `PK_*`: `table_row_width_bytes`
  //   - `SECONDARY_INDEX_*`: index key entry width
  //   - `COLUMNAR_SCAN`: projected columns width ONLY (no 24B row header)
  double access_width_bytes = 64.0;

  // Fraction of row groups pruned by columnar min/max zone maps (`[0.0, 1.0)`).
  double zone_map_skip_ratio = 0.0;

  // Fraction of table rows indexed by a partial secondary index (`(0.0, 1.0]`,
  // `1.0` for full indexes) used to reward compact partial index B-Trees.
  double index_size_frac = 1.0;

  bool preserves_order = false;
  bool supports_parallel = true;
};

// -----------------------------------------------------------------------------
// Index-Scan & Operator Discriminator Types
// -----------------------------------------------------------------------------

// Minimum point-lookup key count before parallelizing multi-key `IN (...)`
// point lookups across `PhysicalIndexScan`, CBO parallel-source checks, and
// AQE safety gates. Single PK lookups (`WHERE id = $1`) and small `IN` lists
// stay strictly on the zero-overhead sequential path.
inline constexpr size_t kMinParallelIndexPointKeys = 256;

// Combination operator for `PhysicalMultiIndexScanNode` PK-RID merge scans.
enum class MultiIndexCombineOp : uint8_t {
  BITMAP_OR = 0,
  BITMAP_AND = 1,
};

// Ranking function kind supported by `LogicalPartitionedTopN` and
// `PhysicalPartitionedTopNNode`.
enum class PartitionedTopNFunc : uint8_t {
  ROW_NUMBER = 0,
  RANK = 1,
  DENSE_RANK = 2,
};

// Target base relation descriptor carried by `PhysicalLockRowsNode`.
// `pk_col_positions` holds 0-based indices into the operator's child
// `DataChunk` corresponding to `table->pk_col_indices`.
struct RowLockPlanTarget {
  std::shared_ptr<const TableCatalogEntry> table;
  std::vector<uint32_t> pk_col_positions;
  RowLockMode mode = RowLockMode::EXCLUSIVE;
  LockWaitPolicy wait_policy = LockWaitPolicy::BLOCK;
  // Physical slot in the child `DataChunk` carrying the concrete child
  // partition's `table_id` (`INT4`) when `table->IsPartitionedParent()`, or
  // `UINT32_MAX` for non-partitioned / single-child tables.
  uint32_t partition_id_col_slot = UINT32_MAX;
};

// Pre-populated cost parameters snapshotted from `OptimizerContext::config.cost`
// onto `PhysicalIndexNestedLoopJoinNode` during physical lowering so runtime
// AQE-2 (`AdaptiveInljProbeOp`) honors session cost GUCs without depending on
// `src/optimizer/`.
struct AdaptiveJoinCostSpec {
  double default_table_rows = 1000.0;
  double seq_page_cost = 1.0;
  double random_page_cost = 4.0;
  double index_covering_row_cost = 1.2;
  double inlj_probe_setup_cost = 10.0;
  double inlj_range_probe_setup_cost = 30.0;
  double hash_build_row_cost = 1.5;
  double hash_probe_row_cost = 1.0;
  double spill_io_penalty = 3.0;
};

// -----------------------------------------------------------------------------
// Parameterized Index Scan Spec Templates (`BoundExpr` & `PhysicalExpr`)
// -----------------------------------------------------------------------------

// Single range bound on the index key column immediately following
// `IndexScanRangeT::eq_prefix_exprs`.
template <typename ExprT>
struct IndexKeyBoundT {
  std::unique_ptr<ExprT> expr;
  bool inclusive = true;

  [[nodiscard]] IndexKeyBoundT Clone() const {
    return IndexKeyBoundT{expr ? expr->Clone() : nullptr, inclusive};
  }
};

// One contiguous key-space interval on an index:
//   - `eq_prefix_exprs`: expressions matching leading key columns `[0 .. m-1]`,
//     coerced to each key column's exact `LogicalType`.
//   - `range_low` / `range_high`: optional SQL-space lower/upper bounds on key
//     column `m`.
//   - `is_point_lookup`: true iff `range_low` and `range_high` are both absent,
//     all key columns are equality-matched, and the candidate index is unique.
//   - `exclude_range_col_nulls`: when true, excludes SQL NULLs on the range
//     column at the storage boundary (used by `Index-Only MIN/MAX`).
template <typename ExprT>
struct IndexScanRangeT {
  std::vector<std::unique_ptr<ExprT>> eq_prefix_exprs;
  std::optional<IndexKeyBoundT<ExprT>> range_low;
  std::optional<IndexKeyBoundT<ExprT>> range_high;
  bool is_point_lookup = false;
  bool exclude_range_col_nulls = false;

  IndexScanRangeT() = default;
  IndexScanRangeT(const IndexScanRangeT&) = delete;
  IndexScanRangeT& operator=(const IndexScanRangeT&) = delete;
  IndexScanRangeT(IndexScanRangeT&&) noexcept = default;
  IndexScanRangeT& operator=(IndexScanRangeT&&) noexcept = default;

  [[nodiscard]] IndexScanRangeT Clone() const {
    IndexScanRangeT copy;
    copy.eq_prefix_exprs.reserve(eq_prefix_exprs.size());
    for (const auto& e : eq_prefix_exprs) {
      copy.eq_prefix_exprs.push_back(e ? e->Clone() : nullptr);
    }

    if (range_low.has_value()) {
      copy.range_low = range_low->Clone();
    }
    if (range_high.has_value()) {
      copy.range_high = range_high->Clone();
    }

    copy.is_point_lookup = is_point_lookup;
    copy.exclude_range_col_nulls = exclude_range_col_nulls;
    return copy;
  }
};

// Access-path specification selected by the Optimizer (`IndexScanSpec` over
// `BoundExpr` in logical plans; `PhysicalIndexScanSpec` over `PhysicalExpr` in
// physical plans and execution operators).
template <typename ExprT>
struct IndexScanSpecT {
  std::optional<IndexCatalogEntry> index;
  std::vector<IndexScanRangeT<ExprT>> ranges;
  bool is_covering = false;
  ScanDirection scan_direction = ScanDirection::FORWARD;
  std::optional<bool> unique_nulls_first;

  IndexScanSpecT() = default;
  IndexScanSpecT(const IndexScanSpecT&) = delete;
  IndexScanSpecT& operator=(const IndexScanSpecT&) = delete;
  IndexScanSpecT(IndexScanSpecT&&) noexcept = default;
  IndexScanSpecT& operator=(IndexScanSpecT&&) noexcept = default;

  // Returns true iff `ranges` is non-empty and every range is a full-key
  // unique point lookup eligible for the `txn_->Get` fast path.
  [[nodiscard]] bool AllPointLookups() const noexcept {
    if (ranges.empty()) {
      return false;
    }
    for (const IndexScanRangeT<ExprT>& r : ranges) {
      if (!r.is_point_lookup) {
        return false;
      }
    }
    return true;
  }

  // Returns true iff this spec represents an unbounded full-index scan
  // (single empty range with no equality prefix and no range bounds).
  [[nodiscard]] bool IsFullIndexScan() const noexcept {
    if (ranges.size() != 1) {
      return false;
    }
    const IndexScanRangeT<ExprT>& r = ranges[0];
    return !r.is_point_lookup && r.eq_prefix_exprs.empty() &&
           !r.range_low.has_value() && !r.range_high.has_value() &&
           !r.exclude_range_col_nulls;
  }

  [[nodiscard]] IndexScanSpecT Clone() const {
    IndexScanSpecT copy;
    copy.index = index;
    copy.ranges.reserve(ranges.size());
    for (const IndexScanRangeT<ExprT>& r : ranges) {
      copy.ranges.push_back(r.Clone());
    }
    copy.is_covering = is_covering;
    copy.scan_direction = scan_direction;
    copy.unique_nulls_first = unique_nulls_first;
    return copy;
  }
};

}  // namespace rocksql
