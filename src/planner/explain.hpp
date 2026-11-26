#pragma once

// =============================================================================
// planner/explain.hpp — Physical Plan EXPLAIN Tree Formatter
// =============================================================================
//
// Exposes physical execution plan formatting (`FormatExplainTree` and
// `Planner::FormatExplain`) so callers including either `"planner/explain.hpp"`
// or `"planner/planner.hpp"` can format `PhysicalPlanNode` trees into clean,
// indented multi-line `EXPLAIN` output.
// =============================================================================

#include <string>

#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"

namespace rocksql {

// Formats `plan` as an indented multi-line execution plan tree (2 spaces per
// depth level, `"-> "` prefix on child operators).
[[nodiscard]] std::string FormatExplainTree(const PhysicalPlanNode& plan);

}  // namespace rocksql
