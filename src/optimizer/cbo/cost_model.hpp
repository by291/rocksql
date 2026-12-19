#pragma once

// =============================================================================
// optimizer/cbo/cost_model.hpp — Selectivity, Cardinality & Operator Cost Model
// =============================================================================
//
// Provides lightweight stats-backed cardinality and cost estimation using
// persisted `TableStats` / `ColumnStats` from `Catalog`:
//   - Predicate selectivity: `1 / max(1, ndv)` for equality, linear `[min, max]`
//     interpolation for numeric/temporal ranges (including merged same-column
//     intervals), `null_frac` for `IS [NOT] NULL`, and safe fallbacks (`0.1` /
//     `0.3`) when column statistics or min/max bounds are unavailable.
//   - Access-path costing: compares `SeqScan` (`N * 1.0`) vs `IndexScan`
//     (`est_rows * (no_extra_lookup ? 1.2 : 4.0) + 2.0`).
//   - Join cardinality & cost: equi-join `R_L * R_R / max(ndv_L, ndv_R)` and
//     HashJoin vs NestedLoopJoin cost formulas.
// =============================================================================

#include <cstdint>
#include <optional>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer_context.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql {

struct LogicalProperties;

// Estimated output cardinality, total subtree cost, and startup cost (cost paid
// before emitting the first output row — used for `LIMIT` early-stop pricing).
struct CostEstimate {
  double rows = 1.0;
  double cost = 1.0;
  double startup_cost = 0.0;
};

// Optional online post-`ANALYZE` overlay context passed to range selectivity
// estimators (`EstimateColumnParamSelectivity`, `EstimateColumnRangeSelectivity`)
// to price ranges extending past `histogram_bounds.back()` or below
// `histogram_bounds.front()`.
struct LiveColumnRangeContext {
  // Persisted `TableStats::row_count` at last `ANALYZE` (`0.0` falls back to
  // `table_rows`).
  double base_table_rows = 0.0;
  // Signed post-`ANALYZE` incremental row delta from `LiveTableStatsView`.
  int64_t live_row_delta = 0;
  // Encoded ascending primary-key suffix watermarks when the column is the
  // table's leading non-hidden primary-key column (`nullptr` otherwise).
  const std::string* live_min_pk_key = nullptr;
  const std::string* live_max_pk_key = nullptr;
};

// Describes one column slot in an operator's input schema back to its optional
// base table statistics so predicates/joins over `BoundColumnRefExpr` can look
// up `TableStats`, `ColumnStats`, and `ExtendedStatData` cleanly through
// filters and joins.
struct ColumnStatSource {
  LogicalType col_type{TypeId::INVALID};
  std::shared_ptr<const TableStats> table_stats;
  std::shared_ptr<const ColumnStats> col_stats;

  // Non-empty when an upstream equality filter or single-range index prefix
  // has pinned this column to a specific non-NULL constant `Value` (so
  // EC-propagated equi-joins on both sides do not double-count selectivity and
  // split `IndexScan + Filter` computes conditional multi-column selectivity).
  std::optional<Value> pinned_constant;

  // Scan-instance identity (`scan_instance_id`, `table_id`, `col_id`) isolating
  // self-joins (`t t1 JOIN t t2`), outer-join nullable sides (`scan_instance_id
  // == 0`), and `UNION`/`SET_OP` boundaries during multi-column estimation.
  uint64_t scan_instance_id = 0;
  uint32_t table_id = 0;
  uint32_t col_id = 0;

  // Post-`ANALYZE` online incremental overlay propagated from
  // `LiveTableStatsView`. `live_min_pk_key` and `live_max_pk_key` are
  // populated strictly when this column is the table's leading primary-key
  // column.
  int64_t live_row_delta = 0;
  std::optional<std::string> live_min_pk_key = std::nullopt;
  std::optional<std::string> live_max_pk_key = std::nullopt;
};

// Position-independent logical column statistics lookup keyed by
// `ColumnBinding` (used by logical optimizer passes before physical lowering).
using LogicalColumnStatMap =
    ankerl::unordered_dense::map<ColumnBinding, ColumnStatSource>;

// Per-join metadata passed into `EstimateJoinStep*` and
// `EstimateLogicalJoinBaseline` to support MVCC-safe FK-PK join cardinality
// estimation, width-aware build-side orientation, `work_mem` spill cliffs, and
// parallel DOP/`Combine` cost modeling across both logical and physical plans.
struct JoinCostContext {
  CatalogView catalog;
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
  uint64_t work_mem_bytes = kDefaultWorkMemBytes;
  uint32_t max_parallel_workers = 1;
  double left_width_bytes = 64.0;
  double right_width_bytes = 64.0;
  bool left_parallel_eligible = false;
  bool right_parallel_eligible = false;
  // Optional physical override used strictly by `EstimatePhysicalNode` where
  // inputs are ALREADY ordered `(build, probe)` with `forced_left_is_build =
  // true`: distinguishes `RIGHT_SEMI`/`RIGHT_ANTI` (`output_build_first ==
  // true`) from standard right-build `SEMI`/`ANTI` (`false`).
  std::optional<bool> forced_semi_anti_build_is_outer = std::nullopt;
};

// Physical CTE producer statistics summary propagated from
// `PhysicalCteAnchorNode` / `PhysicalRecursiveUnionNode` to downstream
// `PhysicalCteScanNode` / `PhysicalWorkTableScanNode` operators.
struct PhysicalCteStats {
  double estimated_rows = 100.0;
  std::vector<ColumnStatSource> col_sources;
};

// Strictly separated physical CTE and recursive working-table stats maps so
// materialized recursive CTEs sharing `cte_id` never collide.
struct PhysicalCteStatsMap {
  ankerl::unordered_dense::map<uint64_t, PhysicalCteStats> cte_producers;
  ankerl::unordered_dense::map<uint64_t, PhysicalCteStats> work_table_producers;
};

class CostModel {
 public:
  static constexpr double kDefaultTableRows = 1000.0;
  static constexpr double kDefaultEqSelectivity = 0.1;
  static constexpr double kDefaultRangeSelectivity = 0.3;
  static constexpr double kDefaultNullTestSelectivity = 0.05;
  static constexpr double kDefaultOtherSelectivity = 0.5;
  // Per-probe RocksDB seek / point-Get setup overhead for Index Nested Loop
  // Join (`INLJ`), reflecting random seek cost vs sequential table scan.
  static constexpr double kInljProbeSetupCost =
      kDefaultCostParameters.inlj_probe_setup_cost;

  // Estimates selectivity in `[0.0, 1.0]` for `predicate` evaluated against
  // input columns described by `col_sources`.
  [[nodiscard]] static double EstimateSelectivity(
      const BoundExpr* predicate,
      const std::vector<ColumnStatSource>& col_sources,
      SelectivityConfig sel_cfg = {});
  [[nodiscard]] static double EstimateSelectivity(
      const PhysicalExpr* predicate,
      const std::vector<ColumnStatSource>& col_sources,
      SelectivityConfig sel_cfg = {});

  // Estimates selectivity for a list of AND-conjuncts, tightening any
  // lower/upper bounds targeting the same column into a single `[low, high]`
  // range fraction and applying multi-column extended stats + exponential
  // backoff across distinct columns of the same scan instance.
  [[nodiscard]] static double EstimateAndConjunctsSelectivity(
      const std::vector<const BoundExpr*>& conjuncts,
      const std::vector<ColumnStatSource>& col_sources,
      SelectivityConfig sel_cfg = {});
  [[nodiscard]] static double EstimateAndConjunctsSelectivity(
      const std::vector<const PhysicalExpr*>& conjuncts,
      const std::vector<ColumnStatSource>& col_sources,
      SelectivityConfig sel_cfg = {});

  // Computes the output row count and cost of a sequential scan vs an index
  // scan over `table` using `catalog` stats (if present). `range_count`
  // charges per-range RocksDB seek overhead (`2.0 * max(1, range_count)`).
  // Trailing width/LSM/parallel parameters default to narrow sequential
  // baseline values so existing 2/4-arg callers stay bit-identical.
  [[nodiscard]] static double EstimateSeqScanRows(
      const TableCatalogEntry& table, const CatalogView& catalog);
  [[nodiscard]] static double EstimateSeqScanCost(
      double table_rows, const CostParameters& params = kDefaultCostParameters,
      double row_width_bytes = 64.0,
      uint32_t max_parallel_workers = 1) noexcept;
  [[nodiscard]] static double EstimateIndexScanCost(
      double est_rows, bool no_extra_lookup, size_t range_count = 1,
      const CostParameters& params = kDefaultCostParameters,
      bool is_pk_point_get = false, double table_width_bytes = 64.0,
      double index_width_bytes = 64.0, bool is_pk_range = false,
      uint32_t max_parallel_workers = 1) noexcept;

  // Builds a format-aware `StorageAccessPath` for a table scan (`ROW_SEQ_SCAN`
  // for `ROW_ROCKSDB`, `COLUMNAR_SCAN` with projected-column width for
  // `COLUMNAR_PAX`).
  [[nodiscard]] static StorageAccessPath BuildSeqScanAccessPath(
      const TableCatalogEntry& table,
      const std::vector<uint32_t>& projected_col_indices, double scan_rows,
      const std::shared_ptr<const TableStats>& tbl_stats,
      bool supports_parallel = true, double zone_map_skip_ratio = 0.0,
      StorageFormat scan_format = StorageFormat::ROW_ROCKSDB);

  // Builds a `StorageAccessPath` for an index scan (`PK_POINT_GET`,
  // `PK_RANGE_SCAN`, `SECONDARY_INDEX_COVERING`, or `SECONDARY_INDEX_LOOKUP`).
  // `is_covering_override` allows `IndexSelection` to supply pre-pruning
  // covering analysis before `PruneColumnsInPlan` populates `spec.is_covering`.
  [[nodiscard]] static StorageAccessPath BuildIndexScanAccessPath(
      const TableCatalogEntry& table, const IndexScanSpec& spec,
      double scan_rows, const std::shared_ptr<const TableStats>& tbl_stats,
      bool preserve_order = false,
      std::optional<bool> is_covering_override = std::nullopt);
  [[nodiscard]] static StorageAccessPath BuildIndexScanAccessPath(
      const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
      double scan_rows, const std::shared_ptr<const TableStats>& tbl_stats,
      bool preserve_order = false,
      std::optional<bool> is_covering_override = std::nullopt);

  // Unified access-path cost model for row-store (`ROW_ROCKSDB`) and
  // columnar/PAX (`COLUMNAR_PAX`) scan paths. Returns `{scan_rows, total_cost,
  // startup_cost}`.
  [[nodiscard]] static CostEstimate EstimateAccessPathCost(
      const StorageAccessPath& path,
      const CostParameters& params = kDefaultCostParameters,
      uint32_t max_parallel_workers = 1) noexcept;

  // Estimates total cost of a `MultiIndexScan` (`BITMAP_OR` or `BITMAP_AND`)
  // combining per-branch index collection, PK sort/merge, and clustered PK
  // base-table fetches (skipped when `zero_col_projection == true`).
  [[nodiscard]] static double EstimateMultiIndexScanCost(
      MultiIndexCombineOp combine_op, const std::vector<double>& branch_rows,
      const std::vector<size_t>& branch_range_counts, double combined_rows,
      bool zero_col_projection,
      const CostParameters& params = kDefaultCostParameters,
      double table_width_bytes = 64.0) noexcept;

  // Estimates combined selectivity across all `IndexScanRange`s in `spec`
  // (using inclusion-exclusion independence across ranges and prefix-length
  // scaling for TEXT prefix ranges).
  [[nodiscard]] static double EstimateIndexSpecSelectivity(
      const TableCatalogEntry& table, const IndexScanSpec& spec,
      const CatalogView& catalog, SelectivityConfig sel_cfg = {});
  [[nodiscard]] static double EstimateIndexSpecSelectivity(
      const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
      const CatalogView& catalog, SelectivityConfig sel_cfg = {});

  // Returns true iff `spec` qualifies for chunk-level BKA `MultiGet` point
  // lookup (`PhysicalIndexScan::IsSinglePointLookupSpec()`): single range,
  // `is_point_lookup == true`, no range bounds, and full key-column arity
  // on a non-hidden-rowid PK or unique secondary index.
  [[nodiscard]] static bool IsInljBkaPointLookup(
      const TableCatalogEntry& table, const IndexScanSpec& spec) noexcept;
  [[nodiscard]] static bool IsInljBkaPointLookup(
      const TableCatalogEntry& table,
      const PhysicalIndexScanSpec& spec) noexcept;

  // Estimates total INLJ cost (`outer_est.cost + outer_rows * per_probe_cost +
  // out_rows * join_output_row_cost`) across 3 RocksDB LSM probe regimes:
  //   1. Non-covering secondary index lookup (`!inner_no_extra_lookup`):
  //      random PK lookup per matched row (`random_page_cost * WF`).
  //   2. Full-key BKA point lookup (`is_bka_point_lookup == true`):
  //      batched sorted MultiGet + Bloom filter (`index_covering_row_cost * WF`
  //      and `inlj_probe_setup_cost`).
  //   3. Non-BKA prefix / range seek (`is_bka_point_lookup == false`):
  //      `inlj_range_probe_setup_cost` per seek, `random_page_cost * WF` on the
  //      first matched row per seek, and `index_covering_row_cost * WF` on
  //      subsequent contiguous rows within the seek.
  [[nodiscard]] static double EstimateInljCost(
      const CostEstimate& outer_est, double per_probe_inner_rows,
      bool inner_no_extra_lookup, size_t inner_range_count, double out_rows,
      bool has_residual_filter = false,
      const CostParameters& params = kDefaultCostParameters,
      double inner_table_width_bytes = 64.0,
      double inner_index_width_bytes = 64.0,
      bool is_bka_point_lookup = true) noexcept;

  // Estimates per-probe inner row count for an INLJ lookup spec on `table`.
  [[nodiscard]] static double EstimateInljPerProbeRows(
      const TableCatalogEntry& table, const IndexScanSpec& spec,
      const CatalogView& catalog, SelectivityConfig sel_cfg = {});
  [[nodiscard]] static double EstimateInljPerProbeRows(
      const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
      const CatalogView& catalog, SelectivityConfig sel_cfg = {});

  // Estimates `(rows, cost)` for a logical subtree (used by DP join ordering
  // and `PhysicalPlanNode` annotation).
  [[nodiscard]] static CostEstimate EstimateLogicalPlan(
      const LogicalPlanNode& node, const OptimizerContext& ctx);
  [[nodiscard]] static CostEstimate EstimateLogicalPlan(
      const LogicalPlanNode& node, const CatalogView& catalog);

  // Estimates join output cardinality and step cost given already-estimated
  // left/right inputs and column stat sources for `left || right`.
  [[nodiscard]] static CostEstimate EstimateJoinStep(
      JoinType join_type, const CostEstimate& left_est,
      const CostEstimate& right_est, const BoundExpr* condition,
      const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
      const CostParameters& params = kDefaultCostParameters,
      SelectivityConfig sel_cfg = {},
      const JoinCostContext* join_ctx = nullptr);
  [[nodiscard]] static CostEstimate EstimateJoinStep(
      JoinType join_type, const CostEstimate& left_est,
      const CostEstimate& right_est, const PhysicalExpr* condition,
      const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
      const CostParameters& params = kDefaultCostParameters,
      SelectivityConfig sel_cfg = {},
      const JoinCostContext* join_ctx = nullptr);

  // Estimates selectivity in `[0.0, 1.0]` for a logical predicate evaluated
  // against `LogicalColumnStatMap` (keyed by `ColumnBinding`).
  [[nodiscard]] static double EstimateLogicalSelectivity(
      const BoundExpr* predicate, const LogicalColumnStatMap& col_sources,
      SelectivityConfig sel_cfg = {});

  // Estimates selectivity for a list of logical AND-conjuncts keyed by
  // `ColumnBinding`, merging same-column range intervals cleanly.
  [[nodiscard]] static double EstimateLogicalAndConjunctsSelectivity(
      const std::vector<const BoundExpr*>& conjuncts,
      const LogicalColumnStatMap& col_sources, SelectivityConfig sel_cfg = {});

  // Resolves logical column statistics keyed by `ColumnBinding` for any
  // `LogicalPlanNode` subtree (reusing `ctx.logical_props` when attached and
  // propagating `ctx.cte_props` across CTE scans).
  [[nodiscard]] static LogicalColumnStatMap ResolveLogicalColumnStatMap(
      const LogicalPlanNode& node, const OptimizerContext& ctx);
  [[nodiscard]] static LogicalColumnStatMap ResolveLogicalColumnStatMap(
      const LogicalPlanNode& node, const CatalogView& catalog);

  // Resolves positional physical column statistics for `node`, propagating
  // producer statistics across `PhysicalCteAnchorNode` / `PhysicalCteScanNode`
  // via `ctx.physical_cte_stats`.
  [[nodiscard]] static std::vector<ColumnStatSource>
  ResolvePhysicalColumnSources(const PhysicalPlanNode& node,
                               const OptimizerContext& ctx);

  // Estimates logical join output cardinality and step cost using
  // `ColumnBinding`-keyed `LogicalColumnStatMap`.
  [[nodiscard]] static CostEstimate EstimateLogicalJoinStep(
      JoinType join_type, const CostEstimate& left_est,
      const CostEstimate& right_est, const BoundExpr* condition,
      const LogicalColumnStatMap& combined_sources, bool is_hash_join,
      const CostParameters& params = kDefaultCostParameters,
      SelectivityConfig sel_cfg = {},
      const JoinCostContext* join_ctx = nullptr);

  // Estimates selectivity in `[0.0, 1.0]` for a single parameterized column
  // comparison (`EQ`, `LT`, `LTE`, `GT`, `GTE`) or paired `[low, high]` range
  // using RockSQL's canonical MCV + Equi-Depth Histogram CDF math. Used by
  // `PspDispatcher::ClassifyPspBucket`.
  [[nodiscard]] static double EstimateColumnParamSelectivity(
      const ColumnStats& cs, const LogicalType& col_type, BinaryOp op,
      const Value& val, double table_rows,
      const LiveColumnRangeContext* live_ctx = nullptr);
  [[nodiscard]] static double EstimateColumnRangeSelectivity(
      const ColumnStats& cs, const LogicalType& col_type, const Value& low_val,
      bool low_inc, const Value& high_val, bool high_inc, double table_rows,
      const LiveColumnRangeContext* live_ctx = nullptr);

  // Toggle-aware logical join baseline cost for candidate comparisons in
  // `join_order` and `index_selection` (when `enable_hashjoin == false`, prices
  // against enabled `MergeJoin`/`NestedLoopJoin` alternatives rather than the
  // unpenalized disabled `HashJoin`). `has_null_safe_equi` disqualifies
  // `MergeJoin` fallback pricing because `MergeJoin` does not handle
  // `IS NOT DISTINCT FROM` keys.
  [[nodiscard]] static CostEstimate EstimateLogicalJoinBaseline(
      JoinType join_type, const CostEstimate& left_est,
      const CostEstimate& right_est, const BoundExpr* condition,
      const LogicalColumnStatMap& combined_sources, bool has_equi,
      const OptimizerConfig& cfg, bool has_null_safe_equi = false,
      const JoinCostContext* join_ctx = nullptr,
      std::optional<SelectivityConfig> sel_cfg_override = std::nullopt);

  // Estimates `(rows, total_cost, startup_cost)` for a physical plan node.
  // When `logical_props != nullptr`, consumes `logical_props->estimated_rows`
  // (which already reflects `known_empty`, `max_one_row`, strict `unique_keys`,
  // FDs, and extended statistics) directly as the operator's output cardinality
  // BEFORE computing `total_cost` and `startup_cost`, ensuring cost and row
  // counts never diverge. When `logical_props == nullptr` (e.g., synthesized
  // `PhysicalSortNode` enforcers or standalone test nodes), falls back to
  // physical-only row estimation.
  [[nodiscard]] static CostEstimate EstimatePhysicalNode(
      const PhysicalPlanNode& node, const OptimizerContext& ctx,
      const LogicalProperties* logical_props = nullptr);

  // Extracts a non-negative compile-time constant integer from a `LIMIT` or
  // `OFFSET` `BoundExpr`, returning `std::nullopt` for dynamic expressions
  // (parameters, scalar functions, or subqueries) or SQL `NULL`.
  [[nodiscard]] static std::optional<int64_t> ExtractConstLimitValue(
      const BoundExpr* expr) noexcept;
  [[nodiscard]] static std::optional<int64_t> ExtractConstLimitValue(
      const PhysicalExpr* expr) noexcept;

  // Estimates full `Sort` cost (`rows * log2(max(2, rows)) *
  // sort_comparison_cost`) above a child subtree, charging 100% of total cost
  // as `startup_cost` (pipeline breaker). Includes base-16 external sort spill
  // cliffs when `work_mem_bytes > 0` and parallel worker speedup when eligible.
  [[nodiscard]] static CostEstimate EstimateSortCost(
      const CostEstimate& child_est,
      const CostParameters& params = kDefaultCostParameters,
      double row_width_bytes = 64.0, uint64_t work_mem_bytes = 0,
      uint32_t max_parallel_workers = 1,
      bool child_parallel_eligible = false) noexcept;

  // Estimates bounded `TopN` heap cost (`rows * log2(max(2, fetch_rows)) *
  // topn_heap_comparison_cost` when `fetch_rows < child_est.rows`, falling back
  // to external `EstimateSortCost` when `min(rows, fetch_rows)` exceeds
  // `work_mem_bytes`).
  [[nodiscard]] static CostEstimate EstimateTopNHeapCost(
      const CostEstimate& child_est, double fetch_rows,
      const CostParameters& params = kDefaultCostParameters,
      double row_width_bytes = 64.0, uint64_t work_mem_bytes = 0,
      uint32_t max_parallel_workers = 1,
      bool child_parallel_eligible = false) noexcept;

  // Estimates `PartitionedTopN` (`ROW_NUMBER`/`RANK`/`DENSE_RANK` `<= k` per
  // partition) cost for either O(1)-RAM streaming pre-sorted mode
  // (`input_presorted == true`) or hash-partitioned bounded K-heap mode (with
  // external `EstimateSortCost` spill fallback when `out_rows * (row_width + 64)`
  // exceeds `work_mem_bytes`). Single source of truth for both logical and
  // physical costing.
  [[nodiscard]] static CostEstimate EstimatePartitionedTopNCost(
      const CostEstimate& child_est, double out_rows,
      int64_t limit_per_partition, double row_width_bytes = 64.0,
      uint64_t work_mem_bytes = 0,
      const CostParameters& params = kDefaultCostParameters,
      bool input_presorted = false, bool has_partition_keys = true) noexcept;

  // Estimates `RangeJoin` (sorted build + Max-Hi segment tree interval/band
  // join) cost with orientation-agnostic `build_is_outer`, `WidthFactor`-scaled
  // block-spill penalty, and Amdahl parallel probe speedup. Single source of
  // truth shared by `PhysicalJoinLowering` and `EstimatePhysicalNode`.
  [[nodiscard]] static CostEstimate EstimateRangeJoinCost(
      bool build_is_outer, RangeJoinMode mode, const CostEstimate& build_est,
      const CostEstimate& probe_est, double out_rows, double equi_sel,
      const CostParameters& params = kDefaultCostParameters,
      double build_width_bytes = 64.0, double probe_width_bytes = 64.0,
      uint64_t work_mem_bytes = 0, uint32_t max_parallel_workers = 1,
      bool probe_parallel_eligible = false,
      bool* out_spilled = nullptr) noexcept;

  // Estimates `SpatialJoin` (in-memory / block-spillable STR-Tree spatial
  // join) cost with flipped-physical `build_outer`, conservative `1.5 *
  // block_budget` spill cliff, predicate-specific refinement multipliers, and
  // Amdahl parallel probe speedup. Single source of truth shared by
  // `join_order_pricing.cpp`, `physical_join_lowering.cpp`, and
  // `EstimatePhysicalNode`.
  [[nodiscard]] static CostEstimate EstimateSpatialJoinCost(
      bool build_outer, SpatialPredKind pred_kind,
      const CostEstimate& build_est, const CostEstimate& probe_est,
      double out_rows, const CostParameters& params = kDefaultCostParameters,
      double build_row_width = 64.0, double probe_row_width = 64.0,
      uint64_t work_mem_bytes = 0, uint32_t max_parallel_workers = 1,
      bool probe_parallel_eligible = false,
      bool* out_spilled = nullptr) noexcept;

  // Estimates effective cost of pulling at most `fetch_rows` from a child
  // subtree, preserving full `startup_cost` and prorating streaming run cost
  // (`cost - startup_cost`) by `min(fetch_rows, child.rows) / child.rows`.
  [[nodiscard]] static CostEstimate EstimateBoundedLimitCost(
      const CostEstimate& child_est, double fetch_rows) noexcept;

  // Estimates streaming `MergeJoin` cost over already-ordered `left_est` and
  // `right_est` inputs (`startup = left.startup + right.startup`, linear merge
  // step `(l_rows + r_rows) * merge_join_input_row_cost + out_rows *
  // merge_join_output_row_cost`).
  [[nodiscard]] static CostEstimate EstimateMergeJoinCost(
      const CostEstimate& left_est, const CostEstimate& right_est,
      double out_rows,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates `HashJoin` step cost (width-aware build-side orientation,
  // base-16 Grace-Hash spill cliffs, and parallel build/in-memory-probe
  // speedup + `CombineWorkerSinks`). When `forced_left_is_build` is unset and
  // join type is not right-pinned, evaluates both build orientations and picks
  // the cheaper one (tie-breaking equal costs by `left_est.rows <=
  // right_est.rows`), writing the chosen orientation to `*out_left_is_build`
  // and spill status to `*out_spilled`.
  [[nodiscard]] static CostEstimate EstimateHashJoinStepCost(
      JoinType join_type, const CostEstimate& left_est,
      const CostEstimate& right_est, double out_rows,
      const CostParameters& params = kDefaultCostParameters,
      const JoinCostContext* join_ctx = nullptr,
      std::optional<bool> forced_left_is_build = std::nullopt,
      bool* out_left_is_build = nullptr, bool* out_spilled = nullptr) noexcept;

  // Estimates `HashAgg` cost with `out_rows`-gated base-16 partitioned spill
  // cliffs and parallel speedup + `CombineWorkerSinks` (disabled when
  // `has_distinct_agg == true`, matching `HashAggSink::HasDistinctAgg()`).
  [[nodiscard]] static CostEstimate EstimateHashAggCost(
      const CostEstimate& child_est, double out_rows, size_t set_count,
      bool has_distinct_agg, double out_width_bytes, double child_width_bytes,
      uint64_t work_mem_bytes, uint32_t max_parallel_workers,
      bool child_parallel_eligible,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates per-evaluation SIMD float32 distance cost for a `dim`-dimensional
  // vector (`L2`, `COSINE`, or `IP`), scaled to `CostParameters::seq_page_cost`.
  [[nodiscard]] static double SimdDistCost(
      uint16_t dim,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates total & startup cost of a `PhysicalVectorIndexScanNode` over a
  // table with `table_rows` rows, `k = limit + offset`, search beam width
  // `ef_search`, residual filter `selectivity` in `(0, 1]`, vector dimension
  // `dim`, HNSW degree `m`, and index-level `quantization`.
  [[nodiscard]] static CostEstimate EstimateVectorIndexScanCost(
      double table_rows, uint64_t k, uint32_t ef_search, double selectivity,
      uint16_t dim, uint16_t m,
      VectorQuantization quantization = VectorQuantization::NONE,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates total & startup cost of a `PhysicalBm25IndexScanNode` in either
  // Top-K Block-Max WAND mode (`ordered_by_score == true`) or unordered filter
  // streaming mode (`ordered_by_score == false`).
  [[nodiscard]] static CostEstimate EstimateBm25IndexScanCost(
      double table_rows, uint64_t k, bool ordered_by_score,
      double text_selectivity, double residual_selectivity, size_t num_fields,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates total & startup cost of a `PhysicalTrigramIndexScanNode` in
  // `PATTERN_FILTER`, `SIMILARITY_FILTER`, or `SIMILARITY_TOPK` mode.
  [[nodiscard]] static CostEstimate EstimateTrigramIndexScanCost(
      double table_rows, TrigramScanMode mode, uint64_t k,
      double trigram_selectivity, double residual_selectivity, size_t num_grams,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates total & startup cost of an inline `PhysicalGinIndexScanNode`.
  // `gin_matched_sel` is the selectivity of the GIN-matched predicates alone
  // and `indexed_frac` is the partial-index fraction (`1.0` for full GIN);
  // `est_out_rows` is supplied from `LogicalProperties` to avoid double-
  // counting partial predicates. `is_path_ops` gives `jsonb_path_ops` its
  // natural smaller posting-width advantage over `jsonb_ops` on `@>` queries.
  [[nodiscard]] static CostEstimate EstimateGinIndexScanCost(
      double table_rows, double gin_matched_sel, double indexed_frac,
      double est_out_rows, uint32_t term_count, bool is_path_ops,
      double table_width_bytes,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates total & startup cost of a native STR-Tree
  // `PhysicalSpatialIndexScanNode` in either `PREDICATE_FILTER` or `KNN_TOPK`
  // mode.
  [[nodiscard]] static CostEstimate EstimateSpatialIndexScanCost(
      double table_rows, SpatialScanMode mode, uint64_t k,
      uint16_t node_capacity, double spatial_selectivity,
      double filter_selectivity, bool exact_bbox_only,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates `Distinct` cost with `out_rows`-gated base-16 partitioned spill
  // cliffs and parallel worker speedup + `CombineWorkerSinks`.
  [[nodiscard]] static CostEstimate EstimateDistinctCost(
      const CostEstimate& child_est, double out_rows, double row_width_bytes,
      uint64_t work_mem_bytes, uint32_t max_parallel_workers,
      bool child_parallel_eligible,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates zero-breaker streaming `StreamAgg` cost over an already-ordered
  // `child_est` (`startup = child_est.startup_cost`, linear streaming CPU
  // `child_rows * stream_agg_row_cost`).
  [[nodiscard]] static CostEstimate EstimateStreamAggCost(
      const CostEstimate& child_est, double out_rows,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Estimates zero-breaker streaming `SortedDistinct` cost over an
  // already-ordered `child_est` (`startup = child_est.startup_cost`, linear
  // streaming CPU `child_rows * sorted_distinct_row_cost`).
  [[nodiscard]] static CostEstimate EstimateSortedDistinctCost(
      const CostEstimate& child_est, double out_rows,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Maximum bounded heap rows matching `TopNState::kMaxTopNHeapRows` in
  // `src/execution/operators/sort_topn_operators.hpp` (beyond which `TopNSink`
  // switches unconditionally to `Mode::FALLBACK_SORT`).
  static constexpr double kMaxTopNHeapRows = 100000.0;

  // Returns `true` iff `expr` contains a nested subquery or `VOLATILE` scalar
  // function that disqualifies parallel pipeline execution (matching
  // `Pipeline::CanParallelizePipeline()`).
  [[nodiscard]] static bool ExprHasUnsafeParallel(const BoundExpr* expr);
  [[nodiscard]] static bool ExprHasUnsafeParallel(const PhysicalExpr* expr);

  // Returns `true` iff `node` feeds a parallelizable pipeline source strictly
  // matching `Pipeline::CanParallelizePipeline()` (`GET`/`SEQ_SCAN`/`CTE_SCAN`,
  // passing through safe `FILTER`/`PROJECTION`/`SUBQUERY` and in-memory
  // non-build-outer `HASH_JOIN` probe pipelines). When `ctx != nullptr`,
  // `HASH_JOIN` also verifies the build side does not spill under `work_mem`.
  [[nodiscard]] static bool LogicalSubtreeHasParallelSource(
      const LogicalPlanNode& node, const OptimizerContext* ctx = nullptr);
  [[nodiscard]] static bool PhysicalSubtreeHasParallelSource(
      const PhysicalPlanNode& node, const OptimizerContext* ctx = nullptr);

  // ---------------------------------------------------------------------------
  // Row-Width & Index-Key-Width Estimation
  // ---------------------------------------------------------------------------

  // Returns the width-scaling multiplier `>= 1.0` for `row_width_bytes`
  // relative to `params.baseline_row_width_bytes`.
  [[nodiscard]] static double WidthFactor(
      double row_width_bytes,
      const CostParameters& params = kDefaultCostParameters) noexcept;

  // Per-row envelope overhead (MVCC key/value framing + tuple header bytes).
  static constexpr double kTupleHeaderOverheadBytes = 24.0;

  // Returns the default non-NULL byte width for `type` when `ColumnStats` is
  // absent or `ColumnStats::avg_width <= 0` (forwards to `common/types/type.hpp`).
  [[nodiscard]] static int32_t DefaultTypeWidthBytes(
      const LogicalType& type) noexcept {
    return ::rocksql::DefaultTypeWidthBytes(type);
  }

  // Estimates full base-table row width in bytes using `TableStats::column_stats`
  // `avg_width` (weighted by `1 - null_frac`, falling back to type defaults).
  [[nodiscard]] static double EstimateTableRowWidthBytes(
      const TableCatalogEntry& table,
      const std::shared_ptr<const TableStats>& tbl_stats) noexcept;

  // Estimates RocksDB index entry width in bytes for `spec` (key columns +
  // distinct primary-key columns for secondary indexes, or full table width for
  // PK scans), independent of wide non-indexed payload columns.
  [[nodiscard]] static double EstimateIndexKeyWidthBytes(
      const TableCatalogEntry& table, const IndexScanSpec& spec,
      const std::shared_ptr<const TableStats>& tbl_stats) noexcept;
  [[nodiscard]] static double EstimateIndexKeyWidthBytes(
      const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
      const std::shared_ptr<const TableStats>& tbl_stats) noexcept;

  // Estimates output tuple width in bytes for a physical operator schema +
  // resolved positional `ColumnStatSource` vector.
  [[nodiscard]] static double EstimateSchemaRowWidthBytes(
      const std::vector<ColumnSchema>& schema,
      const std::vector<ColumnStatSource>& col_sources) noexcept;

  // Estimates output tuple width in bytes for a logical operator schema +
  // `ColumnBinding` list + `LogicalColumnStatMap`.
  [[nodiscard]] static double EstimateSchemaRowWidthBytes(
      const std::vector<ColumnSchema>& schema,
      const std::vector<ColumnBinding>& bindings,
      const LogicalColumnStatMap& col_sources) noexcept;
};

}  // namespace rocksql
