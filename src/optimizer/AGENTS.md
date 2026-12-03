# `src/optimizer/` — Logical RBO/CBO Passes & Physical Properties

Read root `AGENTS.md` first. This file covers `optimizer`-specific invariants.

## 4-Stage Pipeline & Bounded Rewrite Loop (`optimizer.cpp`)
`Optimizer::Optimize(plan, OptimizerContext)` orchestrates 4 explicit stages:
- **Stage 1 (Pre-Rewrite)**:
  1. `constant_folding` (`constant_folding.cpp`) — bottom-up folding, 3VL simplification, `WHERE FALSE` pruning.
  2. `subquery_decorrelation` (`subquery_decorrelate.cpp`) — Neumann-Kemper unnesting (`SEMI`/`ANTI`/`MARK`/`SINGLE`/`DEPENDENT_JOIN`).
- **Stage 2 (Bounded Fixed-Point Rewrite Loop, `max_rewrite_iterations` clamped `[1, 16]`, default `4`)**:
  Iterates until `ComputePlanRewriteSignature(*plan)` stabilizes across rounds (recorded in `OptimizerStats`):
  3. `outer_join_simplification` (`outer_join_simplify.cpp`) — sound 3VL null-rejection downgrades (`FULL`/`LEFT`/`RIGHT`).
  4. `predicate_pushdown` (`predicate_pushdown.cpp`) — pushes conjuncts across projections/joins respecting outer/`SEMI`/`ANTI`/CTE boundaries; deduplicates identical non-volatile, subquery-free conjuncts for loop idempotency.
  5. `equivalence_classes` (`equivalence_class.cpp`) — scope-isolated Union-Find closure deriving transitive constants & join predicates (with idempotency checks across filters, joins, projections, subqueries, and windows).
  6. `constant_folding` (`constant_folding.cpp`) — folds contradictions and constants exposed by EC/pushdown.
- **Stage 3 (Cost-Based Join & Access Path Selection)**:
  7. `join_reordering` (`join_order.cpp`) — Selinger subset DP (`n <= 8`) / greedy (`n > 8`) over connected `INNER`/`CROSS` regions, using `OptimizerContext` (`CostParameters`, `OptimizerToggles`, `EstimateLogicalJoinBaseline`, `EstimateBestInljJoinCost`).
  8. `index_selection` (`index_selection.cpp`) — MCV+histogram-costed `LogicalIndexScan` (forward/backward, multi-range, prefix-`LIKE`) and `LogicalIndexNestedLoopJoin`, enforcing `enable_indexscan`, `enable_seqscan` (`+disable_cost`), and `enable_inlj && enable_nestloop && enable_indexscan`.
- **Stage 4 (Post-Rewrite Cleanup)**:
  9. `column_pruning` (`column_pruning.cpp`) — top-down column pruning & exact secondary-index `is_covering` recomputation.

## Core Invariants
- **OptimizerContext & CostParameters (`optimizer_context.hpp`)**:
  - Thread `const OptimizerContext&` (carrying `catalog`, `snapshot_read_ts`, `OptimizerConfig { CostParameters, OptimizerToggles, work_mem_bytes, max_parallel_workers, max_rewrite_iterations }`, and optional `OptimizerStats*`) through all CBO passes and `PhysicalPlanner`.
  - Keep `CostParameters` defaults bit-identical to legacy cost constants; never inject `disable_cost` into `PhysicalPlanNode::estimated_cost` (apply `disable_cost` only to candidate comparisons and `EstimateLogicalPlan(GET)` so `EXPLAIN` and Plan Cache comparisons stay unpolluted).
- **`PlanRewriteSignature` exhaustiveness (`optimizer.cpp`)**:
  - Keep `PlanSignatureHasher` exhaustive over every `LogicalPlanKind`, `BoundExprKind`, `BoundTableRefKind`, and `LogicalType` (including recursive `BoundSubqueryExpr::subquery`). Hash only deterministic semantic payload—never raw pointers or unstable runtime counters.
- **Visibility**: `optimizer_internal.hpp` is strictly private to `src/optimizer/`. Reuse shared `BoundExpr` utilities in `optimizer.hpp` rather than duplicating walkers.
- **Logical `ColumnBinding` contract**: Every pass MUST preserve `node->bindings.size() == node->schema.size()` and remap/substitute solely by `ColumnBinding` (including `BoundOuterColRefExpr` depth lifting via `SubstituteColumnBindings` and `RefreshSubqueryOuterRefs`).
- **3VL & fault safety (`MayRaiseRuntimeError`)**: Never drop a potentially faulting conjunct (e.g., division by zero `22012`, overflow `22003`, bad cast `22P02`) under `FALSE AND expr` / `TRUE OR expr`.
- **Outer/Semi/Anti/CTE barriers**:
  - Do not push predicates across `OUTER` join boundaries in ways that change NULL-extended rows, or fuse filters into `CTE_SCAN`/`WORK_TABLE_SCAN` in `equivalence_class.cpp` without preserving semantics.
  - Respect `snapshot_read_ts`: skip any secondary index with `created_commit_ts > snapshot_read_ts`.
- **Cost model & physical properties sync**:
  - Keep all 4 switches in `cost_model.cpp` exhaustive for every `LogicalPlanKind`.
  - Keep `physical_properties.{hpp,cpp}` aligned with `physical_planner.cpp` for sort elimination (`MergeJoin`, `Window`, `ORDER BY`, `Backward Index Scan`).
  - Keep `param_substitution.cpp` exhaustive for every `BoundExprKind`/`LogicalPlanKind`.

## Targeted Tests
`ctest --test-dir build -R "OptimizerContextRewriteLoopTest|OptimizerGucTest|ReviewFindingsRegressionSuite|StatsCostTest|JoinOrder|IndexSelection|Equiv|OuterJoin|Decorrelat|Pruning|Property" -j 4 --output-on-failure`
