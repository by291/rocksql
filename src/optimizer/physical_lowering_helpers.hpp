#pragma once

// =============================================================================
// optimizer/physical_lowering_helpers.hpp — Shared Physical Slot-Resolution Utils
// =============================================================================
//
// Declares the pure logical-to-physical lowering utilities (`SlotMap`,
// `LowerContext`, `BuildSlotMap`, `AnnotateNodeCost`,
// `CompileSubqueryPhysicalPlan`) implemented in
// `src/optimizer/physical_planner.cpp` and consumed by
// `src/optimizer/physical_optimizer.cpp`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "common/status.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/physical_optimizer.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql::planner_detail {

using SlotMap = ankerl::unordered_dense::map<ColumnBinding, uint32_t>;

// Immutable lowering environment threaded recursively through physical
// optimization and expression slot resolution so nested `BoundSubqueryExpr`
// pre-planning observes the exact same `OptimizerContext` as the enclosing
// query.
struct LowerContext {
  OptimizerContext opt_ctx;

  // Caps secondary ordered child re-explorations inside nested join / aggregate
  // trees so deep 10-way joins stay strictly linear-time while smaller trees
  // receive full ordered access-path exploration.
  int* merge_explore_budget = nullptr;

  // Stack of enclosing `LogicalDependentJoin` left-side `SlotMap`s ordered
  // from outermost (`index 0`) to immediate enclosing outer relation
  // (`back()`).
  std::vector<const SlotMap*> outer_slot_stack;

  // Injected subquery compilation callback supplied by
  // `Planner::CreatePhysicalPlan`.
  PhysicalOptimizer::SubqueryCompileFn compile_subquery = nullptr;
};

// Maps each `ColumnBinding` in `bindings` to its 0-based physical slot index.
[[nodiscard]] Result<SlotMap> BuildSlotMap(
    const std::vector<ColumnBinding>& bindings, std::string_view context_label);

// Default subquery physical compiler used when `LowerContext::compile_subquery`
// is null (e.g. direct `PhysicalOptimizer::Optimize` unit tests).
[[nodiscard]] Result<std::shared_ptr<const PhysicalPlanNode>>
CompileSubqueryPhysicalPlan(const BoundSelect& subquery,
                            const OptimizerContext& parent_ctx);

// Annotates a freshly constructed `PhysicalPlanNode` with `CostModel`
// `(rows, cost, startup_cost)` and O(1) bottom-up `estimated_row_width_bytes`.
// When `logical_props != nullptr`, consumes `logical_props->estimated_rows`
// directly before operator cost calculation so rows and cost never diverge.
void AnnotateNodeCost(PhysicalPlanNode* node, const LowerContext& lctx,
                      const LogicalProperties* logical_props = nullptr);

// Annotates an INLJ inner `PhysicalIndexScanNode` with its per-probe row count
// and single-threaded seek cost (`max_parallel_workers = 1`), keeping
// `physical_planner.cpp` the sole writer of `PhysicalPlanNode::estimated_*`.
void AnnotateInljInnerScanCost(PhysicalIndexScanNode* inner_scan,
                               double per_probe_rows,
                               const LowerContext& lctx);

// Returns the cached `LogicalProperties` for `logical` when a pre-warmed
// `LogicalPropertyDeriver` is attached to `lctx.opt_ctx`, or `nullptr`.
[[nodiscard]] inline const LogicalProperties* LookupLogicalProps(
    const LogicalPlanNode& logical, const LowerContext& lctx) {
  return (lctx.opt_ctx.logical_props != nullptr)
             ? &lctx.opt_ctx.logical_props->Derive(logical)
             : nullptr;
}

}  // namespace rocksql::planner_detail
