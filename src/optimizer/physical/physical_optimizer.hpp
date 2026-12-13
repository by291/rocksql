#pragma once

// =============================================================================
// optimizer/physical/physical_optimizer.hpp — Dedicated Physical Plan Optimization Pass
// =============================================================================
//
// Decouples physical search, access-path ordering enumeration, join algorithm
// selection (`HashJoin` vs `MergeJoin` vs `NestedLoopJoin`), sort elimination /
// `TopN` fusion, streaming ordered aggregation & distinct (`StreamAgg` /
// `SortedDistinct`), `Index-Only MIN/MAX` single-seek optimization, and
// post-lowering Runtime Filter pushdown from `src/planner/physical_planner.cpp`.
//
// Layering Invariant:
//   Depends only on `optimizer_context.hpp`, `logical_plan.hpp`, and
//   `physical_plan.hpp` (never `planner/planner.hpp`). Nested `BoundSubqueryExpr`
//   compilation is injected via `SubqueryCompileFn` from `Planner`.
// =============================================================================

#include <memory>

#include "common/base/status.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer_context.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql {

struct BoundSelect;

class PhysicalOptimizer {
 public:
  // Callback injected by `Planner::CreatePhysicalPlan` to pre-compile nested
  // `BoundSubqueryExpr::subquery` trees without introducing a circular
  // dependency from `src/optimizer/` back to `src/planner/planner.hpp`.
  using SubqueryCompileFn =
      Result<std::shared_ptr<const PhysicalPlanNode>> (*)(
          const BoundSelect& subquery, const OptimizerContext& ctx);

  // Optimizes and lowers an already-optimized `LogicalPlanNode` tree into an
  // executable `PhysicalPlanNode` tree annotated with CBO `(rows, cost,
  // startup_cost, row_width)` estimates and Runtime Filter descriptors.
  [[nodiscard]] static Result<std::unique_ptr<PhysicalPlanNode>> Optimize(
      const LogicalPlanNode& logical, const OptimizerContext& ctx,
      SubqueryCompileFn compile_subquery = nullptr);
};

}  // namespace rocksql
