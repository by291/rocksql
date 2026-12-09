#pragma once

// =============================================================================
// execution/aqe_safety_gates.hpp — Stage-Boundary AQE Safety & Eligibility Gates
// =============================================================================
//
// Private to `src/execution/`. Centralizes the pure/fault-free, MVCC, SSI,
// and adaptive-join eligibility predicates shared by `PipelineBuilder` when
// wiring AQE-1 (empty-build short-circuit) and AQE-2 (adaptive INLJ ->
// HashJoin switch).
// =============================================================================

#include "execution/exec_context.hpp"
#include "planner/physical_expr.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {
class Transaction;
}  // namespace rocksql

namespace rocksql::aqe_detail {

// Returns true iff `expr` is strictly pure and cannot fault (no subqueries,
// casts, scalar functions, checked arithmetic, regex, or JSON path ops).
[[nodiscard]] bool PhysicalExprIsPureAndFaultFree(
    const PhysicalExpr* expr) noexcept;

// Returns true iff `spec` is visible to `txn` and all bound expressions are
// pure and fault-free so an empty build side can safely skip probing it.
[[nodiscard]] bool IndexSpecIsSafeForEmptyBuildSkip(
    const PhysicalIndexScanSpec& spec, const Transaction* txn) noexcept;

// Returns true iff skipping execution of `node` when an inner/semi/anti/left
// build side produces zero rows is semantically indistinguishable (no DML,
// locking, SSI predicate-lock omission, volatile/faulting expressions, or
// post-snapshot indexes).
[[nodiscard]] bool IsSubtreeSafeForEmptyBuildSkip(
    const PhysicalPlanNode& node, const Transaction* txn) noexcept;

// Returns true iff `inlj` + `inner_scan_node` can safely switch at the stage
// boundary from `IndexNestedLoopProbeOp` to an in-place inner-build HashJoin.
[[nodiscard]] bool IsAdaptiveInljEligible(
    const PhysicalIndexNestedLoopJoinNode& inlj,
    const PhysicalIndexScanNode& inner_scan_node,
    const ExecContext* exec_ctx) noexcept;

}  // namespace rocksql::aqe_detail
