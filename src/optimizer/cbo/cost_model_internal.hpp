#pragma once

// =============================================================================
// optimizer/cbo/cost_model_internal.hpp — Internal Cost Model TU Declarations
// =============================================================================
//
// Private to `src/optimizer/cost_model_{logical,physical}.cpp`. Declares the
// shared parallel-safety, DOP/Amdahl, catalog-stats lookup, and LIMIT cost
// helpers used across both logical and physical cost estimation units.
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::cost_detail {

[[nodiscard]] bool HasUnsafeParallelExpr(const BoundExpr* expr);
[[nodiscard]] bool HasUnsafeParallelExpr(const PhysicalExpr* expr);

[[nodiscard]] bool HasUnsafeAggExpr(
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggregates);
[[nodiscard]] bool HasUnsafeAggExpr(
    const std::vector<std::unique_ptr<PhysicalExpr>>& group_by,
    const std::vector<PhysicalAggSpec>& aggregates);

[[nodiscard]] bool HasUnsafeOrderExpr(
    const std::vector<BoundOrderByItem>& order_by, const BoundExpr* limit_expr,
    const BoundExpr* offset_expr);
[[nodiscard]] bool HasUnsafeOrderExpr(
    const std::vector<PhysicalOrderByItem>& order_by,
    const PhysicalExpr* limit_expr, const PhysicalExpr* offset_expr);

[[nodiscard]] uint32_t EffectiveParallelDop(
    double work_rows, uint32_t max_parallel_workers,
    const CostParameters& params) noexcept;

[[nodiscard]] double AmdahlSpeedup(uint32_t dop,
                                   const CostParameters& params) noexcept;

[[nodiscard]] bool AggListHasDistinct(
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggs) noexcept;
[[nodiscard]] bool AggListHasDistinct(
    const std::vector<PhysicalAggSpec>& aggs) noexcept;

[[nodiscard]] std::shared_ptr<const TableStats> LookupTableStats(
    const TableCatalogEntry* table, const CatalogView& catalog);

[[nodiscard]] double EstimateLimitRows(double child_rows,
                                       const BoundExpr* limit_expr,
                                       const BoundExpr* offset_expr) noexcept;
[[nodiscard]] double EstimateLimitRows(
    double child_rows, const PhysicalExpr* limit_expr,
    const PhysicalExpr* offset_expr) noexcept;

[[nodiscard]] CostEstimate EstimateLimitCost(
    const CostEstimate& child_est, const BoundExpr* limit_expr,
    const BoundExpr* offset_expr) noexcept;
[[nodiscard]] CostEstimate EstimateLimitCost(
    const CostEstimate& child_est, const PhysicalExpr* limit_expr,
    const PhysicalExpr* offset_expr) noexcept;

// Estimates row count and execution cost for `PhysicalPartitionAppendNode`
// (including `$1` equality dynamic-pruning discount, `LIMIT` hint scaling, and
// parallel multi-partition DOP discount).
[[nodiscard]] CostEstimate EstimatePartitionAppendCost(
    const PhysicalPartitionAppendNode& pa,
    const LogicalProperties* logical_props,
    uint32_t max_parallel_workers) noexcept;

}  // namespace rocksql::cost_detail
