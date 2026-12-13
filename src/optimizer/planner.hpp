#pragma once

// =============================================================================
// optimizer/planner.hpp — Top-Level Planning, Optimization & EXPLAIN Facade
// =============================================================================
//
// Orchestrates `LogicalPlanner::CreateLogicalPlan`, `Optimizer::Optimize`,
// `PhysicalOptimizer::Optimize`, and `FormatExplainTree` behind the uniform
// `Planner` facade consumed by `ddl`, `server`, and tests.
// =============================================================================

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "optimizer/optimizer_context.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

class Planner {
 public:
  // Translates a bound DML/query statement (`SELECT`, `INSERT`, `UPDATE`, or
  // `DELETE`) into an initial unoptimized `LogicalPlanNode` tree.
  // DDL, transaction control, `EXPLAIN`, `VACUUM`, and `ANALYZE` statements do
  // not produce query plans and return `Status::Error(...)`.
  [[nodiscard]] static Result<std::unique_ptr<LogicalPlanNode>>
  CreateLogicalPlan(const BoundStatement& stmt);

  // Applies RockSQL's 4-stage context-aware logical optimizer pipeline under
  // `ctx` (constant folding & decorrelation, bounded fixed-point rewrite loop,
  // join ordering & index selection, and column pruning).
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> OptimizeLogicalPlan(
      std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> OptimizeLogicalPlan(
      std::unique_ptr<LogicalPlanNode> plan, CatalogView catalog = {},
      uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());

  // Lowers an optimized `LogicalPlanNode` tree into `PhysicalPlanNode` under
  // `ctx`, enforcing planner toggles (`enable_*`) and `CostParameters`,
  // eagerly pre-planning nested `BoundSubqueryExpr`s with the same `ctx`, and
  // annotating every node with `estimated_rows`, `estimated_cost`, and
  // `estimated_startup_cost`.
  [[nodiscard]] static Result<std::unique_ptr<PhysicalPlanNode>>
  CreatePhysicalPlan(const LogicalPlanNode& logical,
                     const OptimizerContext& ctx);
  [[nodiscard]] static Result<std::unique_ptr<PhysicalPlanNode>>
  CreatePhysicalPlan(
      const LogicalPlanNode& logical, CatalogView catalog = {},
      uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());

  // Formats an optimized `PhysicalPlanNode` tree as a human-readable indented
  // multi-line execution plan for `EXPLAIN` (and `EXPLAIN ANALYZE` when
  // `actual_stats` is non-null, optionally appending total `Execution Time`
  // when `total_elapsed_ms >= 0.0`).
  [[nodiscard]] static std::string FormatExplain(
      const PhysicalPlanNode& plan,
      const std::vector<OperatorTelemetry>* actual_stats = nullptr,
      double total_elapsed_ms = -1.0, bool show_buffers = false);
};

}  // namespace rocksql
