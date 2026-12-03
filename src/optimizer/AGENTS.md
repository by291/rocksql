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
- **LogicalProperties & CTE Propagation (`logical_properties.{hpp,cpp}`, `cost_model.{hpp,cpp}`)**:
  - `LogicalPropertyDeriver` is a non-intrusive, scoped O(N) memoizer keyed by `const LogicalPlanNode*` — **NEVER** store mutable `LogicalProperties` on `LogicalPlanNode` itself, and **ALWAYS** construct a fresh `LogicalPropertyDeriver` after mutating a subtree in place (e.g., `intra_leaf_preds` pushdown in `join_order.cpp`).
  - Keep `logical_properties.hpp` lightweight: never include `selectivity_estimator.hpp`, `outer_join_simplify.hpp`, or `optimizer_internal.hpp` from the header.
  - Enforce PG `NULLS DISTINCT` uniqueness (`UniqueKey::nulls_distinct`) vs strict `IS NOT DISTINCT FROM` uniqueness; gate all unique index constraints by `created_commit_ts <= snapshot_read_ts`.
  - Keep `IsExactFdType(LogicalType)` strict: never derive equality/computed FDs over `FLOAT8`, `INTERVAL`, `JSONB`, or composites containing them (values comparing SQL-equal can have distinct representations).
  - Never conflate statistical `TableStats::row_count == 0` with semantic `known_empty == true` (only provably empty trees like `LogicalValues{}`, `Filter(FALSE)`, `LIMIT 0`, etc. set `known_empty`).
  - Maintain strict separation between `cte_producers` (`CTE_ANCHOR -> CTE_SCAN`) and `work_table_producers` (`RECURSIVE_UNION -> WORK_TABLE_SCAN`) since materialized recursive CTEs share the same `cte_id`.
  - In `PhysicalPlanner::CompileSubqueryPhysicalPlan`, always clear `stats = nullptr` and `logical_props = nullptr` on the child `OptimizerContext` (each subquery is freshly re-optimized and must never collide with outer memo addresses) while retaining `cte_props` and `physical_cte_stats` for enclosing CTE visibility.
- **Cost model & physical properties sync**:
  - Keep all switches in `cost_model.cpp` and `logical_properties.cpp` exhaustive for every `LogicalPlanKind` / `PhysicalPlanKind`.
  - Keep `physical_properties.{hpp,cpp}` aligned with `physical_planner.cpp` for sort elimination (`MergeJoin`, `Window`, `ORDER BY`, `Backward Index Scan`).
  - Keep `param_substitution.cpp` exhaustive for every `BoundExprKind`/`LogicalPlanKind`.

## Targeted Tests
`ctest --test-dir build -R "LogicalPropertiesTest|CteStatsPropagationTest|OptimizerContextRewriteLoopTest|OptimizerGucTest|ReviewFindingsRegressionSuite|StatsCostTest|JoinOrder|IndexSelection|Equiv|OuterJoin|Decorrelat|Pruning|Property" -j 4 --output-on-failure`
