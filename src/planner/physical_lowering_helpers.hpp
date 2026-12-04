#pragma once

// =============================================================================
// planner/physical_lowering_helpers.hpp — Shared Physical Slot-Resolution Utils
// =============================================================================
//
// Declares the pure logical-to-physical lowering utilities (`SlotMap`,
// `LowerContext`, `BuildSlotMap`, `ResolvePhysicalExpr*`,
// `ResolveIndexScanSpecRanges`, `AnnotateNodeCost`) implemented in
// `src/planner/physical_planner.cpp` and consumed by
// `src/optimizer/physical_optimizer.cpp`.
//
// Kept separate from `planner_internal.hpp` so `logical_planner.cpp` does not
// pull in `physical_plan.hpp` or `optimizer_context.hpp`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "binder/bound_expr.hpp"
#include "common/status.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/physical_optimizer.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql::planner_detail {

using SlotMap = std::unordered_map<ColumnBinding, uint32_t>;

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

// Resolves local `BoundColumnRefExpr::binding` -> `col_idx`, resolves
// correlated `BoundOuterColRefExpr` slots against `input_slots` /
// `lctx.outer_slot_stack`, and pre-compiles nested `BoundSubqueryExpr`s.
[[nodiscard]] Status ResolvePhysicalExpr(BoundExpr* expr,
                                         const SlotMap& input_slots,
                                         const LowerContext& lctx);

[[nodiscard]] Status ResolvePhysicalExprList(
    std::vector<std::unique_ptr<BoundExpr>>& exprs, const SlotMap& input_slots,
    const LowerContext& lctx);

// Validates and resolves every bound expression inside `spec->ranges` against
// an empty local `SlotMap` (allowing params, outer refs, and uncorrelated
// subqueries while rejecting illegal local column refs).
[[nodiscard]] Status ResolveIndexScanSpecRanges(IndexScanSpec* spec,
                                                const LowerContext& lctx);

// Annotates a freshly constructed `PhysicalPlanNode` with `CostModel`
// `(rows, cost, startup_cost)` and O(1) bottom-up `estimated_row_width_bytes`.
void AnnotateNodeCost(PhysicalPlanNode* node, const LowerContext& lctx);

}  // namespace rocksql::planner_detail
