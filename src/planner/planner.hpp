#pragma once

// =============================================================================
// planner/planner.hpp — Logical Plan Builder, RBO Passes, Lowering & EXPLAIN
// =============================================================================

#include <memory>
#include <string>

#include "binder/bound_stmt.hpp"
#include "common/status.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

class Planner {
 public:
  // Translates a bound DML/query statement (`SELECT`, `INSERT`, `UPDATE`, or
  // `DELETE`) into an initial unoptimized `LogicalPlanNode` tree.
  // DDL, transaction control, `EXPLAIN`, and `VACUUM` statements do not produce
  // query plans and return `Status::Error(SqlState::INTERNAL_ERROR, ...)`.
  [[nodiscard]] static Result<std::unique_ptr<LogicalPlanNode>>
  CreateLogicalPlan(const BoundStatement& stmt);

  // Applies M1/M2 rule-based optimizations in order and returns the optimized
  // tree:
  //   1. Safe constant folding over constant expression subtrees (preserving
  //      overflows, division by zero, and invalid casts for runtime reporting).
  //   2. Index Selection RBO (when `enable_index_selection` is true): matches
  //      non-NULL constant equality/range predicates on leading PK/secondary
  //      index key columns, selects the best access path, replaces `LogicalGet`
  //      with `LogicalIndexScan`, and removes fully enforced `LogicalFilter`s.
  //   3. Top-down column pruning into `LogicalGet` / `LogicalIndexScan` under
  //      `LogicalProjection` (preserving full table rows under `UPDATE` and
  //      `DELETE`), followed by exact `spec.is_covering` computation.
  //
  // Note: `enable_index_selection` is temporarily provided for `Session` during
  // Task 5 until Task 6 implements `PhysicalIndexScan` in `PipelineBuilder`.
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> OptimizeLogicalPlan(
      std::unique_ptr<LogicalPlanNode> plan,
      bool enable_index_selection = true);

  // Lowers an optimized `LogicalPlanNode` tree 1:1 into `PhysicalPlanNode`.
  [[nodiscard]] static Result<std::unique_ptr<PhysicalPlanNode>>
  CreatePhysicalPlan(const LogicalPlanNode& logical);

  // Formats an optimized `PhysicalPlanNode` tree as a human-readable indented
  // multi-line execution plan for `EXPLAIN`.
  [[nodiscard]] static std::string FormatExplain(const PhysicalPlanNode& plan);
};

}  // namespace rocksql
