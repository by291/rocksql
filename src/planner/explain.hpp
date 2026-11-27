#pragma once

// =============================================================================
// planner/explain.hpp — Physical Plan EXPLAIN & EXPLAIN ANALYZE Formatter
// =============================================================================
//
// Exposes physical execution plan formatting (`FormatExplainTree` and
// `Planner::FormatExplain`) so callers including either `"planner/explain.hpp"`
// or `"planner/planner.hpp"` can format `PhysicalPlanNode` trees with CBO
// `(cost=.. rows=..)` estimates and optional `OperatorTelemetry` runtime stats.
// =============================================================================

#include <string>
#include <vector>

#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"

namespace rocksql {

// Formats `plan` as an indented multi-line execution plan tree (2 spaces per
// depth level, `"-> "` prefix on child operators), including CBO cost/row
// estimates and optional `actual_stats` (`actual rows=.. time=..ms`).
[[nodiscard]] std::string FormatExplainTree(
    const PhysicalPlanNode& plan,
    const std::vector<OperatorTelemetry>* actual_stats = nullptr);

}  // namespace rocksql
