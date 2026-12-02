# `src/optimizer/` — Logical RBO/CBO Passes & Physical Properties

Read root `AGENTS.md` first. This file covers `optimizer`-specific invariants.

## 8-Pass Pipeline Order (`optimizer.cpp`)
Passes execute in strict declarative order via `kOptimizerPipeline`:
1. `constant_folding` (`constant_folding.cpp`) — bottom-up folding, 3VL simplification, `WHERE FALSE` pruning.
2. `subquery_decorrelation` (`subquery_decorrelate.cpp`) — `IN` / correlated `EXISTS`/`NOT EXISTS` -> `SEMI`/`ANTI` joins.
3. `outer_join_simplification` (`outer_join_simplify.cpp`) — sound 3VL null-rejection downgrades (`FULL`/`LEFT`/`RIGHT`).
4. `predicate_pushdown` (`predicate_pushdown.cpp`) — pushes conjuncts across projections/joins respecting outer/`SEMI`/`ANTI`/CTE boundaries.
5. `equivalence_classes` (`equivalence_class.cpp`) — scope-isolated Union-Find closure deriving transitive constants & join predicates.
6. `join_reordering` (`join_order.cpp`) — Selinger subset DP (`n <= 8`) / greedy (`n > 8`) over connected `INNER`/`CROSS` regions, previewing INLJ cost via `EstimateBestInljJoinCost`.
7. `index_selection` (`index_selection.cpp`) — MCV+histogram-costed `LogicalIndexScan` (forward/backward, multi-range, prefix-`LIKE`) and `LogicalIndexNestedLoopJoin`.
8. `column_pruning` (`column_pruning.cpp`) — top-down column pruning & exact secondary-index `is_covering` recomputation.

## Core Invariants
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
`ctest --test-dir build -R "optimizer|cost_model|join_order|index_selection|equiv|outer_join|decorrelat|pruning|property" -j 4 --output-on-failure`
