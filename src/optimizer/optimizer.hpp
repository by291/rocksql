#pragma once

// =============================================================================
// optimizer/optimizer.hpp — RBO Passes, Join Reordering & Shared Expr Helpers
// =============================================================================
//
// Declares the 8-pass logical optimizer pipeline (`Optimizer::Optimize`) plus
// shared `BoundExpr` inspection/rewriting utilities shared across the split
// optimizer pass modules (`constant_folding.cpp`, `subquery_decorrelate.cpp`,
// `outer_join_simplify.cpp`, `predicate_pushdown.cpp`,
// `equivalence_class.cpp`, `join_order.cpp`, `index_selection.cpp`,
// `column_pruning.cpp`), `cost_model.cpp`, and `planner.cpp` so zero
// expression-walking logic is duplicated across translation units.
// =============================================================================

#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/types/value_compare.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer_context.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Shared BoundExpr Inspection, Equality & Remapping Utilities
// -----------------------------------------------------------------------------

// Collects all logical `ColumnBinding` values referenced inside `expr` (both
// local `BoundColumnRefExpr::binding` and `BoundSubqueryExpr::outer_col_bindings`
// for correlated subqueries).
void CollectReferencedBindings(
    const BoundExpr* expr,
    ankerl::unordered_dense::set<ColumnBinding>* out_bindings);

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

// Unwraps implicit `PhysicalCastExpr` wrappers to inspect an underlying
// `PhysicalColumnRefExpr`, or returns `nullptr` if not a column ref (or cast).
struct PhysicalExpr;
struct PhysicalColumnRefExpr;
[[nodiscard]] const PhysicalColumnRefExpr* UnwrapCastColumnRef(
    const PhysicalExpr* expr) noexcept;

// Constant folding & boolean simplification over a single `BoundExpr` subtree
// (implemented in `constant_folding.cpp`).
[[nodiscard]] std::unique_ptr<BoundExpr> FoldConstantExpr(
    std::unique_ptr<BoundExpr> expr);

// -----------------------------------------------------------------------------
// Optimizer Passes (RBO + Join Ordering + CBO Access Path Selection)
// -----------------------------------------------------------------------------

class Optimizer {
 public:
  // Executes the 4-stage logical optimizer pipeline under `ctx`:
  //   Stage 1: Pre-rewrite normalization (`constant_folding` ->
  //            `subquery_decorrelation`)
  //   Stage 2: Bounded fixed-point rewrite loop (`outer_join_simplification` ->
  //            `predicate_pushdown` -> `equivalence_classes` ->
  //            `constant_folding`)
  //   Stage 3: Context-aware CBO (`join_reordering` -> `index_selection`)
  //   Stage 4: Post-optimization cleanup (`column_pruning` & covering flags)
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> Optimize(
      std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);

  // Legacy convenience overload forwarding to `Optimize(plan, OptimizerContext)`.
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> Optimize(
      std::unique_ptr<LogicalPlanNode> plan, const CatalogView& catalog,
      uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());

  // Rewrites eligible top-level `LogicalFilter` subquery conjuncts into
  // `JoinType::SEMI` and `JoinType::ANTI` `LogicalJoin` nodes while preserving
  // `NOT IN` and complex correlated forms on `SubqueryExecutor`.
  [[nodiscard]] static std::unique_ptr<LogicalPlanNode> DecorrelateSubqueries(
      std::unique_ptr<LogicalPlanNode> plan);
};

// Individual pass entrypoints implemented across `constant_folding.cpp`,
// `outer_join_simplify.cpp`, `predicate_pushdown.cpp`,
// `equivalence_class.cpp`, `join_order.cpp`, `index_selection.cpp`, and
// `column_pruning.cpp` (with `Optimizer::DecorrelateSubqueries` in
// `subquery_decorrelate.cpp`):
[[nodiscard]] std::unique_ptr<LogicalPlanNode> FoldConstantsAndSimplifyPlan(
    std::unique_ptr<LogicalPlanNode> node);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> FoldConstantsAndSimplifyPlan(
    std::unique_ptr<LogicalPlanNode> node, bool* changed);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> SimplifyOuterJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> SimplifyOuterJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> PushDownPredicatesInPlan(
    std::unique_ptr<LogicalPlanNode> plan);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> PushDownPredicatesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyEquivalenceClassesInPlan(
    std::unique_ptr<LogicalPlanNode> plan);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyEquivalenceClassesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, bool* changed);

// Stage 2 pass applying MVCC-safe constraint-driven semantic rewrites
// (redundant LEFT/RIGHT & FK+NOT NULL INNER join elimination, redundant
// DISTINCT elimination, GROUP BY FD key pruning, and 3VL CHECK contradiction
// pruning).
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyConstraintRewritesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed);

// Stage 2 rewrite pass turning top-K `ROW_NUMBER`/`RANK`/`DENSE_RANK` window
// filters into `LogicalPartitionedTopN`.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> RewritePartitionedTopNInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);
[[nodiscard]] std::unique_ptr<LogicalPlanNode> RewritePartitionedTopNInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx,
    bool* changed);

// Stage 2.5 CBO pass deciding materialization vs consumer inlining for
// multi-ref non-recursive CTEs via symmetric post-index preview costing.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> OptimizeCteDecisionsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);

// Stage 2.5 CBO pass pushing algebraic partial aggregation below `INNER` and
// `LEFT` joins onto high-fan-in children prior to Stage 3 join ordering.
[[nodiscard]] std::unique_ptr<LogicalPlanNode> ApplyEagerAggregationInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> ReorderJoinsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);

// Stage 3 pre-join-order rewrite upgrading large homogeneous constant
// `IN (...)` (`OR` of `=`) and `NOT IN (...)` (`AND` of `<>`) chains into
// `LogicalJoin(SEMI/ANTI, ..., LogicalValues)` when `enable_hashjoin` is on
// (preserving index-eligible `IN` lists `<= kMaxIndexOrBranches` for
// `PhysicalOptimizer`).
[[nodiscard]] std::unique_ptr<LogicalPlanNode> RewriteLargeInListsInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx);

// -----------------------------------------------------------------------------
// PreparedStatement Custom-Plan Parameter Substitution & Dependency Collection
// -----------------------------------------------------------------------------

// Replaces every `BoundParamExpr` (`$1`, `$2`, ...) recursively across `stmt`
// (including derived tables, CTE expansions, DML clauses, and nested
// `BoundSubqueryExpr::subquery` trees) with a typed `BoundConstantExpr` using
// `params[param_idx - 1]`. Mirrors `EvalParam` type checking and `NUMERIC`
// scale rescaling so Custom Plans optimize with exact bound parameter values.
[[nodiscard]] Status SubstituteParamsInBoundStatement(
    BoundStatement* stmt, std::span<const Value> params);

// Collects every base `TableCatalogEntry` referenced anywhere in `stmt`
// (across `FROM`, `JOIN`, derived tables, nested `BoundSubqueryExpr`s, and DML
// targets), sorted and deduplicated by `table_id`. Used by the session plan
// cache to record per-table statistics versions and snapshot index visibility
// even when constant folding eliminates a branch during optimization.
[[nodiscard]] std::vector<std::shared_ptr<const TableCatalogEntry>>
CollectBoundStatementTables(const BoundStatement& stmt);

// Collects every catalog `table_id` referenced implicitly by catalog-aware
// built-in functions (`BoundTableFuncRef::referenced_table_ids` and
// `BoundScalarFuncExpr::referenced_table_ids`) anywhere inside `stmt`, sorted
// and deduplicated. Used by `PlanCacheManager` so DDL on a table backing an
// index-backed function invalidates cached plans automatically.
[[nodiscard]] std::vector<uint32_t> CollectBoundFunctionTableIds(
    const BoundStatement& stmt);

void PruneColumnsInPlan(LogicalPlanNode* root, const CatalogView& catalog = {});

// -----------------------------------------------------------------------------
// Order-Driven Index Scan Candidate Synthesis (Physical Planner)
// -----------------------------------------------------------------------------

// Result of synthesizing an index scan targeting one specific index (or Primary
// Key when `index == std::nullopt`) over a `LogicalGet` and optional
// `LogicalFilter` predicate.
struct OrderedIndexCandidate {
  IndexScanSpec spec;
  std::unique_ptr<BoundExpr> residual_predicate;  // nullptr if 100% consumed
};

// Synthesizes an `IndexScanSpec` for `index` (or PK when `std::nullopt`) over
// `get` and optional `filter_predicate`, extracting eligible single/multi-range
// bounds via the index-selection engine (respecting `MayRaiseRuntimeError`) or
// falling back to a full-index scan (`ranges = {IndexScanRange{}}`) with
// `filter_predicate` preserved as residual. Always computes `spec.is_covering`.
[[nodiscard]] std::optional<OrderedIndexCandidate> BuildIndexCandidateForOrder(
    const LogicalGet& get, const BoundExpr* filter_predicate,
    const std::optional<IndexCatalogEntry>& index, ScanDirection scan_direction,
    std::optional<bool> unique_nulls_first, const CatalogView& catalog,
    const CostParameters& cost_params = kDefaultCostParameters,
    SelectivityConfig sel_cfg = {});

}  // namespace rocksql
