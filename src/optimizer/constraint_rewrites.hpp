#pragma once

// =============================================================================
// optimizer/constraint_rewrites.hpp — Phase 4.2b Constraint-Driven Rewrites
// =============================================================================
//
// Declares Stage 2's constraint-driven semantic optimization pass
// (`ApplyConstraintRewritesInPlan`), powered by Phase 4.1b's MVCC-aware
// `LogicalProperties` (`unique_keys`, `non_null_bindings`,
// `functional_dependencies`, `max_one_row`) and catalog constraints
// (`PRIMARY KEY`, `UNIQUE`, `FOREIGN KEY`, `NOT NULL`, `CHECK`):
//   1. Redundant `LEFT` / `RIGHT JOIN` elimination
//   2. Redundant `INNER JOIN` elimination (`FK + NOT NULL`)
//   3. Redundant `DISTINCT` elimination
//   4. `GROUP BY` functional-dependency key pruning (via PG-16 `any_value`)
//   5. 3VL `CHECK`-constraint contradiction pruning
// =============================================================================

#include <memory>

#include "optimizer/optimizer_context.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {

[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed);

}  // namespace rocksql
