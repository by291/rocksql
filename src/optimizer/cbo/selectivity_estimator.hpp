#pragma once

// =============================================================================
// optimizer/cbo/selectivity_estimator.hpp — Unified Selectivity & Column Stat Utils
// =============================================================================
//
// Private to `src/optimizer/`. Houses RockSQL's statistics-backed selectivity
// estimation (MCV, Equi-Depth Histogram CDF, cross-type safe coercion, range
// interval merging, prefix-LIKE heuristics, pinned constant tracking, and
// equi-join MCV overlap) behind a single implementation shared across both
// physical slot-indexed (`std::vector<ColumnStatSource>`) and logical
// binding-keyed (`LogicalColumnStatMap`) plans.
// =============================================================================

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "common/base/expr_enums.hpp"
#include "function/table_function.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::optimizer_detail {

using SelectivityConfig = rocksql::SelectivityConfig;

[[nodiscard]] double EstimateSelectivityPhysical(
    const BoundExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg = {});

[[nodiscard]] double EstimateSelectivityPhysical(
    const PhysicalExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg = {});

[[nodiscard]] double EstimateAndConjunctsSelectivityPhysical(
    const std::vector<const BoundExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg = {});

[[nodiscard]] double EstimateAndConjunctsSelectivityPhysical(
    const std::vector<const PhysicalExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources,
    SelectivityConfig sel_cfg = {});

[[nodiscard]] double EstimateSelectivityLogical(
    const BoundExpr* predicate, const LogicalColumnStatMap& col_sources,
    SelectivityConfig sel_cfg = {});

[[nodiscard]] double EstimateAndConjunctsSelectivityLogical(
    const std::vector<const BoundExpr*>& conjuncts,
    const LogicalColumnStatMap& col_sources, SelectivityConfig sel_cfg = {});

[[nodiscard]] double EstimateSingleRangeSelectivity(
    const TableCatalogEntry& table, const std::vector<uint32_t>& key_cols,
    const IndexScanRange& rng,
    const std::shared_ptr<const TableStats>& tbl_stats, double base_rows,
    SelectivityConfig sel_cfg = {},
    const LiveTableStatsView* live_stats = nullptr,
    const IndexCatalogEntry* index = nullptr);

[[nodiscard]] double EstimateSingleRangeSelectivity(
    const TableCatalogEntry& table, const std::vector<uint32_t>& key_cols,
    const PhysicalIndexScanRange& rng,
    const std::shared_ptr<const TableStats>& tbl_stats, double base_rows,
    SelectivityConfig sel_cfg = {},
    const LiveTableStatsView* live_stats = nullptr,
    const IndexCatalogEntry* index = nullptr);

// Describes one equi-join key pair `(left_src, right_src)` for unified
// FK-PK referential-integrity + MCV/NDV join selectivity estimation.
struct EquiJoinPairSpec {
  const ColumnStatSource* left_src = nullptr;
  const ColumnStatSource* right_src = nullptr;
  bool null_safe = false;    // `true` for `IS NOT DISTINCT FROM` (no FK-PK)
  bool fk_cast_safe = true;  // `false` if wrapped in a lossy narrowing cast
};

// Unwraps a direct `BoundColumnRefExpr` or lossless identity / integer-widening
// cast (`INT4 -> INT8`) safe for FK-PK join key matching. Returns `nullptr` for
// lossy narrowing casts (`INT8 -> INT4`, `TIMESTAMP -> DATE`, etc.).
[[nodiscard]] const BoundColumnRefExpr* UnwrapLosslessJoinColRef(
    const BoundExpr* expr) noexcept;

[[nodiscard]] const PhysicalColumnRefExpr* UnwrapLosslessJoinColRef(
    const PhysicalExpr* expr) noexcept;

[[nodiscard]] double EstimateEquiJoinPairSelectivity(
    const ColumnStatSource* l_src, const ColumnStatSource* r_src, double l_rows,
    double r_rows);

// Estimates combined selectivity for a list of equi-join key pairs, applying
// pinned-constant short-circuiting first, then MVCC-safe single/composite FK-PK
// referential-integrity matching, then per-pair MCV/NDV estimation.
[[nodiscard]] double EstimateEquiJoinPairsSelectivity(
    const std::vector<EquiJoinPairSpec>& pairs, double left_rows,
    double right_rows, const CatalogView& catalog = {},
    uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());

[[nodiscard]] CostEstimate EstimateJoinStepPhysical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
    const CostParameters& params = kDefaultCostParameters,
    SelectivityConfig sel_cfg = {}, const JoinCostContext* join_ctx = nullptr);

[[nodiscard]] CostEstimate EstimateJoinStepPhysical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const PhysicalExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
    const CostParameters& params = kDefaultCostParameters,
    SelectivityConfig sel_cfg = {}, const JoinCostContext* join_ctx = nullptr);

[[nodiscard]] CostEstimate EstimateJoinStepLogical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const LogicalColumnStatMap& combined_sources, bool is_hash_join,
    const CostParameters& params = kDefaultCostParameters,
    SelectivityConfig sel_cfg = {}, const JoinCostContext* join_ctx = nullptr);

[[nodiscard]] std::vector<ColumnStatSource> BuildScanColumnSources(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const CatalogView& catalog);

void ApplyIndexSpecPinnedConstants(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices,
    std::vector<ColumnStatSource>* sources);

void ApplyIndexSpecPinnedConstants(
    const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices,
    std::vector<ColumnStatSource>* sources);

void ApplyFilterPinnedConstantsPhysical(const BoundExpr* predicate,
                                        std::vector<ColumnStatSource>* sources);

void ApplyFilterPinnedConstantsPhysical(const PhysicalExpr* predicate,
                                        std::vector<ColumnStatSource>* sources);

void ClearPinnedConstantsPhysical(
    std::vector<ColumnStatSource>* sources) noexcept;

void ApplyFilterPinnedConstantsLogical(const BoundExpr* predicate,
                                       LogicalColumnStatMap* col_sources);

void ClearPinnedConstantsLogical(LogicalColumnStatMap* col_sources) noexcept;

[[nodiscard]] ColumnStatSource ProjectColumnStatSource(
    const BoundExpr* expr, const ColumnStatSource& child_src);

[[nodiscard]] ColumnStatSource ProjectColumnStatSource(
    const PhysicalExpr* expr, const ColumnStatSource& child_src);

// Estimates distinct output rows for one `GROUP BY` grouping set using
// per-scan-instance multi-column `ndistinct` greedy subset covering and
// Cardenas / Yao occupancy scaling when upstream filters reduce `child_rows`
// below base-table cardinality.
[[nodiscard]] double EstimateMultiColDistinctRowsLogical(
    const std::vector<const BoundExpr*>& exprs,
    const LogicalColumnStatMap& col_sources, double child_rows,
    bool enable_extended_stats = true, double unknown_col_default_ndv = 10.0);

[[nodiscard]] double EstimateMultiColDistinctRowsPhysical(
    const std::vector<const BoundExpr*>& exprs,
    const std::vector<ColumnStatSource>& col_sources, double child_rows,
    bool enable_extended_stats = true, double unknown_col_default_ndv = 10.0);

[[nodiscard]] double EstimateMultiColDistinctRowsPhysical(
    const std::vector<const PhysicalExpr*>& exprs,
    const std::vector<ColumnStatSource>& col_sources, double child_rows,
    bool enable_extended_stats = true, double unknown_col_default_ndv = 10.0);

// Estimates distinct output rows for a `DISTINCT` operator when extended
// multi-column `ndistinct` statistics cover `>= 2` output columns of at least
// one scan instance; returns `std::nullopt` when disabled, unanalyzed, or no
// multi-column `ndistinct` matches so callers fall back cleanly to `0.7x`.
[[nodiscard]] std::optional<double> EstimateDistinctNodeRowsLogical(
    const std::vector<ColumnBinding>& bindings,
    const LogicalColumnStatMap& col_sources, double child_rows,
    bool enable_extended_stats = true);

[[nodiscard]] std::optional<double> EstimateDistinctNodeRowsPhysical(
    const std::vector<ColumnStatSource>& col_sources, double child_rows,
    bool enable_extended_stats = true);

// Calibrated cardinality, empty/uniqueness/non-null properties, and synthetic
// `ColumnStatSource` metadata for `TABLE_FUNC` (`generate_series`, `unnest`),
// shared identically across logical and physical plans.
struct TableFuncEstimate {
  double estimated_rows = 10.0;
  bool known_empty = false;
  bool max_one_row = false;
  bool col0_non_null = false;
  bool col0_unique = false;
  std::vector<ColumnStatSource> col_sources;
};

[[nodiscard]] TableFuncEstimate EstimateTableFuncProperties(
    const TableFunction* func,
    const std::vector<std::unique_ptr<BoundExpr>>& args,
    const std::vector<ColumnSchema>& schema);

[[nodiscard]] TableFuncEstimate EstimateTableFuncProperties(
    const TableFunction* func,
    const std::vector<std::unique_ptr<PhysicalExpr>>& args,
    const std::vector<ColumnSchema>& schema);

// Stats-driven cardinality calibration for `SET_OP` (`INTERSECT [ALL]` and
// `EXCEPT [ALL]`), shared identically across `LogicalPropertyDeriver` and
// `CostModel::EstimatePhysicalNode`.
[[nodiscard]] double EstimateSetOpRows(
    SetOpKind op, double left_rows, double right_rows,
    const std::vector<const ColumnStatSource*>& left_srcs,
    const std::vector<const ColumnStatSource*>& right_srcs,
    bool enable_extended_stats = true);

}  // namespace rocksql::optimizer_detail
