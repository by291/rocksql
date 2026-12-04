#pragma once

// =============================================================================
// optimizer/cte_cost_optimizer.hpp — Cost-Based CTE Materialization vs Inlining
// =============================================================================
//
// Phase 4.5a Stage 2.5 CBO pass upgrading multi-ref non-recursive CTEs from
// rule-based materialization to symmetric post-index-preview cost comparison,
// honoring `AS MATERIALIZED`, `AS NOT MATERIALIZED`, recursive CTEs, and
// `VOLATILE` / subquery / DML safety barriers.
// =============================================================================

#include <memory>

#include "optimizer/optimizer_context.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {

// Deep-clones any non-DML `LogicalPlanNode` subtree while allocating fresh
// `table_index`es, preserving non-contiguous `explicit_bindings`, remapping
// `LogicalGet::check_constraints` / `LogicalIndexScan::check_constraints` and
// `JoinType::MARK` `mark_binding`s, and allocating fresh `cte_id`s strictly
// for nested `LogicalCteAnchor`s inside the cloned subtree (while preserving
// enclosing outer `cte_id`s on `LogicalCteScan`s). Returns `nullptr` if the
// subtree contains an unclonable node (DML, `LOCK_ROWS`, `RECURSIVE_UNION`,
// `WORK_TABLE_SCAN`, or `DEPENDENT_JOIN`).
[[nodiscard]] std::unique_ptr<LogicalPlanNode>
CloneLogicalPlanWithFreshBindings(const LogicalPlanNode& root);

// Evaluates every eligible non-recursive, non-`explicit_materialized`
// `LogicalCteAnchor` via symmetric post-`SelectIndexesInPlan` cost comparison
// (materialized + write penalty vs cloned consumer-inlined + Stage 2
// normalization), committing inlining iff `cost_inline < cost_mat * 0.95`.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> OptimizeCteDecisionsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);

}  // namespace rocksql
