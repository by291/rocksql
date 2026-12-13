#pragma once

// =============================================================================
// optimizer/rewrites/eager_aggregation.hpp — Cost-Based Eager Aggregation Pass
// =============================================================================
//
// Stage 2.5 CBO pass pushing algebraic partial aggregation
// (`SUM`, `COUNT`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`, `AVG` on
// `INT4`/`INT8`/`FLOAT8`, and pure `GROUP BY` deduplication) below `INNER` and
// `LEFT` joins onto high-fan-in child relations before Stage 3 DPhyp join
// ordering.
// =============================================================================

#include <memory>

#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer_context.hpp"

namespace rocksql {

// Rewrites eligible `LogicalAggregate -> [Projection] -> LogicalJoin` subtrees
// into `FinalAgg -> Join(PartialAgg(F), D)` (with a thin wrapper `Projection`
// preserving original `agg.bindings` when `AVG` is decomposed) whenever all
// algebraic/semantic safety preconditions hold and the cost model predicts a
// strictly cheaper plan (`partial_rows <= 0.5 * F_rows` and
// `rewritten_cost < 0.95 * original_cost`).
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyEagerAggregationInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);

}  // namespace rocksql
