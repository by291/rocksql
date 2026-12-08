#pragma once

// =============================================================================
// optimizer/partitioned_topn.hpp — Partitioned Top-N Window Rewrite Pass
// =============================================================================
//
// Phase 4.5a Stage 2 rewrite pass detecting top-K ranking filters (`<= K`,
// `< K`, `= K`) above a single-function `LogicalWindow` (`ROW_NUMBER`, `RANK`,
// or `DENSE_RANK`) across transparent `LogicalSubquery`, volatile/fault-free
// `LogicalProjection`, and volatile/fault-free `LogicalFilter` layers,
// replacing `LogicalWindow` with `LogicalPartitionedTopN` to execute in
// O(N log K) without a global `PhysicalSort`.
// =============================================================================

#include <memory>

#include "optimizer/optimizer_context.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {

// Rewrites eligible `LogicalFilter(rank <= K) -> ... -> LogicalWindow` trees
// into `LogicalPartitionedTopN`, stripping strictly consumed rank conjuncts
// and fault-safely simplifying `effective_k <= 0` conjuncts to `FALSE`.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> RewritePartitionedTopNInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> RewritePartitionedTopNInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed);

}  // namespace rocksql
