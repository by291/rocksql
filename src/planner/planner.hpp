#pragma once

// =============================================================================
// planner/planner.hpp — Logical Plan Builder, M1 RBO & Physical Plan Lowering
// =============================================================================

#include <memory>

#include "binder/bound_stmt.hpp"
#include "common/status.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

class Planner {
 public:
  // Translates a bound DML/query statement (`INSERT` or `SELECT`) into an
  // initial unoptimized `LogicalPlanNode` tree.
  // DDL statements (`CREATE_TABLE`, `DROP_TABLE`) do not produce query plans
  // and return `Status::Error(SqlState::INTERNAL_ERROR, ...)`.
  [[nodiscard]] static Result<std::unique_ptr<LogicalPlanNode>>
  CreateLogicalPlan(const BoundStatement& stmt);

  // Applies M1 rule-based optimizations in-place and returns the optimized tree:
  //   1. Safe constant folding over constant expression subtrees (preserving
  //      overflows, division by zero, and invalid casts for runtime reporting).
  //   2. Top-down column pruning into `LogicalGet` with `BoundColumnRefExpr`
  //      index remapping across `LogicalProjection` and `LogicalFilter`.
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> OptimizeLogicalPlan(
      std::unique_ptr<LogicalPlanNode> plan);

  // Lowers an optimized `LogicalPlanNode` tree 1:1 into `PhysicalPlanNode`.
  [[nodiscard]] static Result<std::unique_ptr<PhysicalPlanNode>>
  CreatePhysicalPlan(const LogicalPlanNode& logical);
};

}  // namespace rocksql
