#pragma once

// =============================================================================
// optimizer/logical_planner_gapfill.hpp — LogicalGapfill Stage Builder
// =============================================================================
//
// Extracted into a sibling TU so `src/optimizer/logical_planner.cpp` stays well
// under the 2,500-LOC translation-unit advisory ceiling.
// =============================================================================

#include <memory>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "optimizer/logical_plan.hpp"

namespace rocksql::optimizer_detail {

// Wraps `*plan` (a newly constructed `LogicalAggregate`) with `LogicalGapfill`
// when `sel.gapfill_spec.has_value()`, extracting and deduplicating all
// rewritten `BoundGapfillExpr` (`locf` / `interpolate`) nodes from
// `proj_exprs`, `having_expr`, `order_items`, and `windows` and replacing each
// occurrence with a stable `BoundColumnRefExpr` pointing to the gapfill
// operator's output binding.
void BuildGapfillStage(const BoundSelect& sel,
                       std::unique_ptr<LogicalPlanNode>* plan,
                       std::vector<std::unique_ptr<BoundExpr>>* proj_exprs,
                       std::unique_ptr<BoundExpr>* having_expr,
                       std::vector<BoundOrderByItem>* order_items,
                       std::vector<std::unique_ptr<BoundWindowExpr>>* windows);

}  // namespace rocksql::optimizer_detail
