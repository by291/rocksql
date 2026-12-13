#pragma once

// =============================================================================
// optimizer/rewrites/outer_join_simplify.hpp — 3VL Null-Rejection & Outer Join Reduction
// =============================================================================
//
// Implements PostgreSQL-style sound three-valued-logic (3VL) null-rejection
// analysis and top-down outer-join simplification (`SimplifyOuterJoinsInPlan`):
//
//   - `IsGuaranteedNullWhenNull(expr, target_bindings)`:
//     Returns `true` ONLY when setting every column in `target_bindings` to
//     SQL `NULL` is guaranteed to make `expr` evaluate strictly to SQL `NULL`
//     (never `TRUE` and never `FALSE`).
//
//   - `RejectsNulls(expr, target_bindings)`:
//     Returns `true` ONLY when setting every column in `target_bindings` to
//     SQL `NULL` guarantees `expr` evaluates to SQL `NULL` or `FALSE` (NEVER
//     `TRUE`), making it sound to eliminate NULL-padded outer-join rows.
//
//   - `SimplifyOuterJoinsInPlan(plan)`:
//     Runs right after `subquery_decorrelation` and right BEFORE
//     `predicate_pushdown`, downgrading:
//       * `LEFT JOIN`  + rejects right          -> `INNER JOIN`
//       * `RIGHT JOIN` + rejects left           -> `INNER JOIN`
//       * `FULL JOIN`  + rejects left & right   -> `INNER JOIN`
//       * `FULL JOIN`  + rejects left only      -> `LEFT JOIN`
//       * `FULL JOIN`  + rejects right only     -> `RIGHT JOIN`
//     Cascades through stacked outer joins and `LogicalProjection`/`Subquery`
//     boundaries using read-only null-rejection context predicates.
// =============================================================================

#include <memory>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "optimizer/logical_plan.hpp"

namespace rocksql {

// Returns `true` iff replacing all columns in `target_bindings` with SQL `NULL`
// is guaranteed to evaluate `expr` strictly to SQL `NULL`.
[[nodiscard]] bool IsGuaranteedNullWhenNull(
    const BoundExpr& expr, const ankerl::unordered_dense::set<ColumnBinding>&
                               target_bindings) noexcept;

// Returns `true` iff replacing all columns in `target_bindings` with SQL `NULL`
// guarantees `expr` cannot evaluate to `TRUE` (i.e. evaluates to `NULL` or
// `FALSE`).
[[nodiscard]] bool RejectsNulls(
    const BoundExpr& expr, const ankerl::unordered_dense::set<ColumnBinding>&
                               target_bindings) noexcept;

// Pass 3 of the logical optimizer pipeline: simplifies `LEFT`, `RIGHT`, and
// `FULL` outer joins whose nullable side(s) are rejected by enclosing `WHERE`
// or outer `ON` predicates.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> SimplifyOuterJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> SimplifyOuterJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);

}  // namespace rocksql
