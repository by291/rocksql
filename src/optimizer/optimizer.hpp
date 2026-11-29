#pragma once

// =============================================================================
// optimizer/optimizer.hpp — RBO Passes, Join Reordering & Shared Expr Helpers
// =============================================================================
//
// Declares the 6-pass logical optimizer pipeline (`Optimizer::Optimize`) plus
// shared `BoundExpr` inspection/rewriting utilities shared across the split
// optimizer pass modules (`constant_folding.cpp`, `subquery_decorrelate.cpp`,
// `predicate_pushdown.cpp`, `join_order.cpp`, `index_selection.cpp`,
// `column_pruning.cpp`), `cost_model.cpp`, and `planner.cpp` so zero
// expression-walking logic is duplicated across translation units.
// =============================================================================

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <unordered_set>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "planner/logical_plan.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Shared BoundExpr Inspection, Equality & Remapping Utilities
// -----------------------------------------------------------------------------

// Compares two IEEE-754 doubles using PostgreSQL total order
// (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`).
[[nodiscard]] int CompareFloat8Pg(double a, double b) noexcept;

// Total SQL value comparison over two non-NULL values of identical `LogicalType`.
[[nodiscard]] int CompareNonNullSqlValues(const Value& a, const Value& b) noexcept;

// Collects all 0-based `BoundColumnRefExpr::col_idx` values inside `expr`.
void CollectReferencedColumns(const BoundExpr* expr,
                              std::set<uint32_t>* out_cols);

// Collects all logical `ColumnBinding` values referenced inside `expr` (both
// local `BoundColumnRefExpr::binding` and `BoundSubqueryExpr::outer_col_bindings`
// for correlated subqueries).
void CollectReferencedBindings(const BoundExpr* expr,
                               std::unordered_set<ColumnBinding>* out_bindings);

// Applies `map_fn(old_col) -> new_col` to every local
// `BoundColumnRefExpr::col_idx` inside `expr` (and depth-1
// `BoundOuterColRefExpr::outer_col_idx` inside nested correlated subqueries).
void RewriteColumnIndices(BoundExpr* expr,
                          const std::function<uint32_t(uint32_t)>& map_fn);

// Remaps every `BoundColumnRefExpr::col_idx` inside `expr` via `old_to_new`.
void RemapColumnIndices(BoundExpr* expr,
                        const std::vector<uint32_t>& old_to_new);

// Shifts every `BoundColumnRefExpr::col_idx` inside `expr` by `delta`.
void ShiftColumnIndices(BoundExpr* expr, int32_t delta);

// Recomputes `BoundSubqueryExpr::outer_col_indices` (depth-1 outer refs in the
// immediate enclosing FROM schema) and `is_correlated` from `sub->subquery`.
void RefreshSubqueryOuterRefs(BoundSubqueryExpr* sub);

// Applies `map_fn(old_col)` to every `BoundOuterColRefExpr::outer_col_idx` at
// `target_depth` inside `sel` (including derived tables at `target_depth` and
// nested expression subqueries at `target_depth + 1`).
void RewriteSelectOuterColRefs(
    BoundSelect* sel, uint32_t target_depth,
    const std::function<uint32_t(uint32_t)>& map_fn);

// Flattens top-level `BoolOp::AND` trees into a flat list of conjuncts.
void FlattenAndConjuncts(std::unique_ptr<BoundExpr> expr,
                         std::vector<std::unique_ptr<BoundExpr>>* out);

// Flattens const `BoundExpr*` `BoolOp::AND` trees without cloning or moving.
void CollectAndConjunctViews(const BoundExpr* expr,
                             std::vector<const BoundExpr*>* out);

// Combines non-empty conjuncts into `conjuncts[0]` or `BoolOp::AND(...)`.
// Returns `nullptr` when `conjuncts` is empty.
[[nodiscard]] std::unique_ptr<BoundExpr> CombineAndConjuncts(
    std::vector<std::unique_ptr<BoundExpr>> conjuncts);

// Clones an expression list cleanly.
[[nodiscard]] std::vector<std::unique_ptr<BoundExpr>> CloneExprList(
    const std::vector<std::unique_ptr<BoundExpr>>& src);

// Unwraps implicit `BoundCastExpr` wrappers to inspect an underlying
// `BoundColumnRefExpr`, or returns `nullptr` if not a column ref (or cast of one).
[[nodiscard]] const BoundColumnRefExpr* UnwrapCastColumnRef(
    const BoundExpr* expr) noexcept;

// Constant folding & boolean simplification over a single `BoundExpr` subtree
// (implemented in `constant_folding.cpp`).
[[nodiscard]] std::unique_ptr<BoundExpr> FoldConstantExpr(
    std::unique_ptr<BoundExpr> expr);

// -----------------------------------------------------------------------------
// Optimizer Passes (RBO + Join Ordering + CBO Access Path Selection)
// -----------------------------------------------------------------------------

class Optimizer {
 public:
  // Executes all optimization passes in order:
  //   1. Constant folding & boolean simplification
  //   2. Subquery decorrelation (`IN` / correlated `EXISTS` / `NOT EXISTS`
  //      -> `SEMI` / `ANTI` joins)
  //   3. Predicate pushdown across Projections and Joins
  //   4. Subset DP / greedy join ordering
  //   5. Stats-aware access-path selection (`SeqScan` vs `IndexScan`, skipping
  //      secondary indexes with `created_commit_ts > snapshot_read_ts`)
  //   6. Top-down multi-table column pruning & covering recomputation
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> Optimize(
      std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
      uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());

  // Rewrites eligible top-level `LogicalFilter` subquery conjuncts into
  // `JoinType::SEMI` and `JoinType::ANTI` `LogicalJoin` nodes while preserving
  // `NOT IN` and complex correlated forms on `SubqueryExecutor`.
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> DecorrelateSubqueries(
      std::unique_ptr<LogicalPlanNode> plan);
};

// Individual pass entrypoints implemented across `constant_folding.cpp`,
// `predicate_pushdown.cpp`, `join_order.cpp`, `index_selection.cpp`, and
// `column_pruning.cpp` (with `Optimizer::DecorrelateSubqueries` in
// `subquery_decorrelate.cpp`):
[[nodiscard]] std::unique_ptr<LogicalPlanNode> FoldConstantsAndSimplifyPlan(
    std::unique_ptr<LogicalPlanNode> plan);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> PushDownPredicatesInPlan(
    std::unique_ptr<LogicalPlanNode> plan);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> ReorderJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> SelectIndexesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
    uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());

void PruneColumnsInPlan(LogicalPlanNode* root);
void FinalizeCoveringFlags(LogicalPlanNode* node);

}  // namespace rocksql
