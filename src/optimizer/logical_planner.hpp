#pragma once

// =============================================================================
// optimizer/logical_planner.hpp — Optimizer-Free Logical Plan Builder
// =============================================================================
//
// Translates a validated `BoundStatement` (`SELECT`, `INSERT`, `UPDATE`, or
// `DELETE`) into an initial unoptimized `LogicalPlanNode` tree.
//
// Layer Isolation:
//   - Lives in `rocksql_planner` strictly BELOW `rocksql_optimizer`.
//   - Has ZERO dependencies on `src/optimizer/` or `src/execution/`.
//   - Consumed directly by `optimizer/subquery_decorrelate.cpp` and by the
//     top-level `Planner` facade in `optimizer/planner.hpp`.
// =============================================================================

#include <memory>

#include "binder/bound_stmt.hpp"
#include "common/base/status.hpp"
#include "optimizer/logical_plan.hpp"

namespace rocksql {

class LogicalPlanner {
 public:
  // Translates a bound DML/query statement (`SELECT`, `INSERT`, `UPDATE`, or
  // `DELETE`) into an initial unoptimized `LogicalPlanNode` tree.
  // DDL, transaction control, `EXPLAIN`, `VACUUM`, and `ANALYZE` statements do
  // not produce query plans and return `Status::Error(...)`.
  [[nodiscard]] static Result<std::unique_ptr<LogicalPlanNode>>
  CreateLogicalPlan(const BoundStatement& stmt);
};

}  // namespace rocksql
