#pragma once

// =============================================================================
// optimizer/point_planner.hpp — Direct Point SELECT & Point DML Plan Bypass
// =============================================================================
//
// Fast-path planner compiling single-row OLTP statements directly from
// `BoundStatement` while bypassing `LogicalPlanner`, the 4-stage RBO/CBO
// `Optimizer`, and `PhysicalOptimizer`:
//
//   1. `TryBuildPointSelectPlan`: lowers single-table PK or snapshot-visible
//      unique-index equality `SELECT` into a binder-free, zero-pipeline
//      `PointPlan` executed by `ExecutePointSelect`.
//   2. `TryBuildPointDmlPhysicalPlan`: lowers single-table `INSERT ... VALUES`
//      and PK / unique-index equality `UPDATE` / `DELETE` directly into minimal
//      standard `PhysicalPlanNode` trees (`PhysicalValuesNode -> PhysicalInsert`
//      or `PhysicalIndexScanNode -> [PhysicalFilter] -> PhysicalUpdate/Delete`,
//      plus optional `RETURNING` `PhysicalProjectionNode`) that execute on the
//      single existing DML operators with zero duplicated constraint/index/EPQ
//      mutation logic.
//
// Both entry points share one unified `MatchUniquePointKey()` helper inside
// `point_planner.cpp` for PK and MVCC-visible unique secondary index matching.
// =============================================================================

#include <memory>

#include "binder/bound_stmt.hpp"
#include "common/base/status.hpp"
#include "optimizer/optimizer_context.hpp"
#include "planner/physical_plan.hpp"
#include "planner/point_plan.hpp"

namespace rocksql {

class PointPlanner {
 public:
  // Attempts to compile `bound` into a zero-pipeline `PointPlan`.
  // Returns `nullptr` (with `Status::Ok`) when `bound` is not eligible for
  // point execution, instructing callers to fall back to the full planner.
  [[nodiscard]] static Result<std::unique_ptr<PointPlan>>
  TryBuildPointSelectPlan(const BoundStatement& bound,
                          const OptimizerContext& opt_ctx);

  // Attempts to compile `bound` (`INSERT ... VALUES`, PK/unique-index `UPDATE`,
  // or PK/unique-index `DELETE`) directly into a minimal `PhysicalPlanNode`
  // tree bypassing `LogicalPlanner`, `Optimizer`, and `PhysicalOptimizer`.
  // Returns `nullptr` (with `Status::Ok`) when `bound` is not eligible.
  [[nodiscard]] static Result<std::unique_ptr<PhysicalPlanNode>>
  TryBuildPointDmlPhysicalPlan(const BoundStatement& bound,
                               const OptimizerContext& opt_ctx);
};

}  // namespace rocksql
