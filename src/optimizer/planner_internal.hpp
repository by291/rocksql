#pragma once

// =============================================================================
// optimizer/planner_internal.hpp — Private Planner Clone Helpers
// =============================================================================
//
// Shared cloning utilities used strictly inside `src/planner/` by both
// `logical_planner.cpp` (`BoundStatement -> LogicalPlanNode`) and
// `physical_planner.cpp` (`LogicalPlanNode -> PhysicalPlanNode`).
// =============================================================================

#include <memory>
#include <vector>

#include "binder/bound_stmt.hpp"

namespace rocksql::planner_detail {

// Deep-copies a list of `BoundExpr` nodes for `LogicalPlanNode` construction.
[[nodiscard]] inline std::vector<std::unique_ptr<BoundExpr>> CloneExprList(
    const std::vector<std::unique_ptr<BoundExpr>>& src) {
  std::vector<std::unique_ptr<BoundExpr>> out;
  out.reserve(src.size());
  for (const auto& e : src) {
    out.push_back(e ? e->Clone() : nullptr);
  }
  return out;
}

// Deep-copies a list of `UPDATE` column assignments (`col_idx = expr`).
[[nodiscard]] inline std::vector<BoundUpdateAssignment> CloneUpdateAssignments(
    const std::vector<BoundUpdateAssignment>& src) {
  std::vector<BoundUpdateAssignment> out;
  out.reserve(src.size());
  for (const BoundUpdateAssignment& a : src) {
    out.push_back(
        BoundUpdateAssignment{a.col_idx, a.value ? a.value->Clone() : nullptr});
  }
  return out;
}

// Deep-copies a list of `ORDER BY` sort specifications (`expr ASC/DESC NULLS`).
[[nodiscard]] inline std::vector<BoundOrderByItem> CloneOrderByItems(
    const std::vector<BoundOrderByItem>& src) {
  std::vector<BoundOrderByItem> out;
  out.reserve(src.size());
  for (const BoundOrderByItem& ob : src) {
    out.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }
  return out;
}

// Deep-copies a list of `BoundAggExpr` nodes for `LogicalAggregate` /
// `PhysicalHashAggNode`.
[[nodiscard]] inline std::vector<std::unique_ptr<BoundAggExpr>> CloneAggList(
    const std::vector<std::unique_ptr<BoundAggExpr>>& src) {
  std::vector<std::unique_ptr<BoundAggExpr>> out;
  out.reserve(src.size());
  for (const auto& agg : src) {
    out.push_back(agg ? agg->CloneAgg() : nullptr);
  }
  return out;
}

}  // namespace rocksql::planner_detail
