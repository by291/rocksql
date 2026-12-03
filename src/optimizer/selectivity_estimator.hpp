#pragma once

// =============================================================================
// optimizer/selectivity_estimator.hpp — Unified Selectivity & Column Stat Utils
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
#include <optional>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/cost_model.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql::optimizer_detail {

[[nodiscard]] const ColumnStats* FindColumnStats(const TableStats& tbl_stats,
                                                 uint32_t col_id) noexcept;

[[nodiscard]] double EstimateSelectivityPhysical(
    const BoundExpr* predicate,
    const std::vector<ColumnStatSource>& col_sources);

[[nodiscard]] double EstimateAndConjunctsSelectivityPhysical(
    const std::vector<const BoundExpr*>& conjuncts,
    const std::vector<ColumnStatSource>& col_sources);

[[nodiscard]] double EstimateSelectivityLogical(
    const BoundExpr* predicate, const LogicalColumnStatMap& col_sources);

[[nodiscard]] double EstimateAndConjunctsSelectivityLogical(
    const std::vector<const BoundExpr*>& conjuncts,
    const LogicalColumnStatMap& col_sources);

[[nodiscard]] double EstimateSingleRangeSelectivity(
    const TableCatalogEntry& table, const std::vector<uint32_t>& key_cols,
    const IndexScanRange& rng, const std::optional<TableStats>& tbl_stats,
    double base_rows);

[[nodiscard]] double EstimateEquiJoinPairSelectivity(
    const ColumnStatSource* l_src, const ColumnStatSource* r_src,
    double l_rows, double r_rows);

[[nodiscard]] CostEstimate EstimateJoinStepPhysical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const std::vector<ColumnStatSource>& combined_sources, bool is_hash_join,
    const CostParameters& params = kDefaultCostParameters);

[[nodiscard]] CostEstimate EstimateJoinStepLogical(
    JoinType join_type, const CostEstimate& left_est,
    const CostEstimate& right_est, const BoundExpr* condition,
    const LogicalColumnStatMap& combined_sources, bool is_hash_join,
    const CostParameters& params = kDefaultCostParameters);

[[nodiscard]] std::vector<ColumnStatSource> BuildScanColumnSources(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const Catalog* catalog);

void ApplyIndexSpecPinnedConstants(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices,
    std::vector<ColumnStatSource>* sources);

void ApplyFilterPinnedConstantsPhysical(const BoundExpr* predicate,
                                        std::vector<ColumnStatSource>* sources);

void ClearPinnedConstantsPhysical(
    std::vector<ColumnStatSource>* sources) noexcept;

void ApplyFilterPinnedConstantsLogical(const BoundExpr* predicate,
                                       LogicalColumnStatMap* col_sources);

void ClearPinnedConstantsLogical(LogicalColumnStatMap* col_sources) noexcept;

[[nodiscard]] ColumnStatSource ProjectColumnStatSource(
    const BoundExpr* expr, const ColumnStatSource& child_src);

}  // namespace rocksql::optimizer_detail
