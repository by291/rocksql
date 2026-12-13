#pragma once

// =============================================================================
// optimizer/optimizer_internal.hpp — Private Optimizer Pass Helpers
// =============================================================================
//
// Declares internal helpers shared strictly across the optimizer pass
// translation units in `src/optimizer/`:
//   - `constant_folding.cpp`   (Pass 1: constant folding & boolean simplification)
//   - `predicate_pushdown.cpp` (Pass 3: predicate pushdown across Joins/Proj)
//   - `index_selection.cpp`    (Shared stats-aware index candidate evaluation)
//   - `column_pruning.cpp`     (Top-down logical column pruning)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/optimizer/optimizer.hpp` or any
//   file outside `src/optimizer/`. External modules depend solely on the public
//   API in `optimizer/optimizer.hpp`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/optimizer.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql::optimizer_detail {

// -----------------------------------------------------------------------------
// Shared Optimizer Limits & Structural Plan Feature Gating
// -----------------------------------------------------------------------------

// Maximum raw `OR`/`IN` disjunct count eligible for multi-range `IndexScan`
// absorption (shared between `in_list_rewrite.cpp` and `index_selection.cpp`
// so pre-join-order `RewriteLargeInListsInPlan` and `PhysicalOptimizer` agree
// identically on the multi-range cutoff).
inline constexpr size_t kMaxIndexOrBranches = 1024;

// Lightweight single-pass structural summary of a logical plan tree used to
// skip inapplicable optimizer passes in O(1) without any brittle OLTP
// whitelist.
struct PlanFeatures {
  bool has_subquery_expr = false;   // Any BoundExprKind::SUBQUERY in any node.
  bool has_dependent_join = false;  // Any LogicalPlanKind::DEPENDENT_JOIN.
  bool has_join = false;            // Any JOIN / DEPENDENT_JOIN / INLJ.
  bool has_outer_join = false;      // Any LEFT / RIGHT / FULL join.
  bool has_filter = false;          // Any FILTER (or non-null DML where).
  bool has_non_get_filter = false;  // Any FILTER whose direct child != GET.
  bool has_window = false;          // Any WINDOW node.
  bool has_aggregate = false;       // Any AGGREGATE node.
  bool has_distinct = false;        // Any DISTINCT node.
  bool has_cte = false;        // Any CTE_ANCHOR / RECURSIVE_UNION / CTE_SCAN.
  bool has_in_or_neq = false;  // Any OR or NEQ inside a FILTER predicate.
};

// Scans `root` once with zero heap allocations to populate `PlanFeatures`.
[[nodiscard]] PlanFeatures CollectPlanFeatures(
    const LogicalPlanNode* root) noexcept;

// Executes one bounded Stage 2 rewrite iteration (`SimplifyOuterJoins ->
// PushDownPredicates -> ApplyEquivalenceClasses -> ApplyConstraintRewrites ->
// RewritePartitionedTopN -> FoldConstantsAndSimplifyPlan`), gating each pass
// on `CollectPlanFeatures` and setting `*changed = true` iff any pass mutated
// the tree. Shared by `Optimizer::Optimize` and `cte_cost_optimizer.cpp`.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> RunStage2RewriteIteration(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed, bool force_fold = false, PlanFeatures* io_feat = nullptr,
    bool* io_feat_dirty = nullptr);

// -----------------------------------------------------------------------------
// Shared Predicate, Comparison & Catalog Statistics Helpers
// -----------------------------------------------------------------------------

// Reverses a directional binary comparison when swapping operands (`a < b` ->
// `b > a`). Symmetric operators (`EQ`, `NEQ`, `IS_DISTINCT_FROM`, etc.) return
// unchanged.
[[nodiscard]] inline BinaryOp FlipComparisonOp(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return op;
  }
}

// O(1) lookup of `ColumnStats` for `col_id` inside `tbl_stats` via
// `TableStats::FindColumnStats` (returns `nullptr` if stats have not been
// collected for that column).
[[nodiscard]] inline const ColumnStats* FindColumnStats(
    const TableStats& tbl_stats, uint32_t col_id) noexcept {
  return tbl_stats.FindColumnStats(col_id);
}

// Returns true iff `table_col_idx` refers to a keyless table's synthetic hidden
// `_rowid` trailing column.
[[nodiscard]] inline bool IsHiddenRowIdColumn(const TableCatalogEntry& table,
                                              uint32_t table_col_idx) noexcept {
  return table.has_hidden_rowid && !table.columns.empty() &&
         table_col_idx + 1 == table.columns.size();
}

// -----------------------------------------------------------------------------
// Expression Safety & Substitution Helpers
// -----------------------------------------------------------------------------

// Returns true if evaluating `expr` could raise a runtime SQL error (e.g.,
// numeric overflow 22003, division by zero 22012, invalid cast/regex 22P02).
// Used during boolean short-circuiting so `FALSE AND expr` / `TRUE OR expr`
// does not silently drop a peer expression that may fault at runtime.
[[nodiscard]] bool MayRaiseRuntimeError(const BoundExpr* expr) noexcept;
[[nodiscard]] bool MayRaiseRuntimeError(const PhysicalExpr* expr) noexcept;

// Returns true if `expr` contains any `VOLATILE` (or unresolved) scalar
// function or nested `BoundSubqueryExpr`.
[[nodiscard]] bool ExprHasVolatileOrSubquery(const BoundExpr* expr) noexcept;

// Returns true iff every reference to a binding in `non_exact_bindings`
// (non-exact types like `FLOAT8`, `INTERVAL`, `JSONB`) appears ONLY as a direct
// operand of SQL equality-congruent operators (`=`, `<>`, `<`, `<=`, `>`, `>=`,
// `IS [NOT] DISTINCT FROM`, `IS [NOT] NULL`, and boolean `AND`/`OR`/`NOT`).
[[nodiscard]] bool IsCongruentForSqlEquality(
    const BoundExpr* expr, const ankerl::unordered_dense::set<ColumnBinding>&
                               non_exact_bindings) noexcept;

// Position-independent `ColumnBinding` substitution replacing every local
// `BoundColumnRefExpr` matching `mapping` (and depth-1 `BoundOuterColRefExpr`
// inside correlated subqueries, lifting depth appropriately) with a clone of
// the mapped expression.
[[nodiscard]] std::unique_ptr<BoundExpr> SubstituteColumnBindings(
    std::unique_ptr<BoundExpr> expr,
    const ankerl::unordered_dense::map<ColumnBinding, const BoundExpr*>&
        mapping);

// -----------------------------------------------------------------------------
// Secondary Index Covering Helpers
// -----------------------------------------------------------------------------

// Returns true iff every table column index in `table_col_indices` is stored
// directly in `(index.key_columns ∪ table.pk_col_indices)`, enabling an
// index-only scan without primary-table row lookups.
[[nodiscard]] bool AreColumnsCoveredBySecondaryIndex(
    const TableCatalogEntry& table, const IndexCatalogEntry& index,
    const std::vector<uint32_t>& table_col_indices);

// Returns true iff `spec` targets a secondary index and covers all columns in
// `projected_col_indices`. Always returns `false` for Primary Key scans (which
// already read the clustered row directly).
[[nodiscard]] bool ComputeIsCovering(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices);

// -----------------------------------------------------------------------------
// Index Nested Loop Join (INLJ) Candidate Costing Helper
// -----------------------------------------------------------------------------

// Lightweight cost-only INLJ preview shared with Pass 4 (`join_order.cpp`) so
// Subset DP and Greedy join ordering evaluate INLJ alongside HashJoin when
// ordering multi-way joins over selective anchors and indexed FK/PK tables.
[[nodiscard]] std::optional<double> EstimateBestInljJoinCost(
    JoinType join_type, const CostEstimate& outer_est,
    const ankerl::unordered_dense::set<ColumnBinding>& outer_bindings,
    const LogicalPlanNode& inner_node, const BoundExpr* join_condition,
    double estimated_out_rows, const OptimizerContext& ctx);

}  // namespace rocksql::optimizer_detail
