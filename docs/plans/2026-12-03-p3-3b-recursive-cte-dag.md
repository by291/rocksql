# Phase 3.3b Implementation Plan: `WITH RECURSIVE` & Spillable Shared CTE DAG

**Spec:** [2026-12-03-p3-3b-recursive-cte-dag-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-03-p3-3b-recursive-cte-dag-design.md)  
**Branch:** `main` (feature-grouped local commits, NEVER `git push`)

---

## Feature-Grouped Commit Roadmap

### Commit 0: Spec & Plan
- `docs(spec,plan): add Phase 3.3b WITH RECURSIVE and spillable CTE DAG design and plan`

### Commit 1: Shared Spillable CTE DAG (`MATERIALIZED` / `NOT MATERIALIZED` / PG 12+ Auto-Policy)
- **Parser & Server AST Walkers**:
  - Add `SqlState::INVALID_RECURSION` (`"42P19"`) in `src/common/status.hpp`.
  - Add `ast::CteMaterialize::{DEFAULT, MATERIALIZED, NOT_MATERIALIZED}`, `ast::CteDef::{materialize, is_recursive}`, and `with_recursive` on `SelectStmt`/`InsertStmt`/`UpdateStmt`/`DeleteStmt` in `src/parser/ast.hpp`.
  - Parse `with_clause.recursive` and `cte.ctematerialized` in `src/parser/parse_stmt.cpp`; clone them in `src/parser/parse_expr.cpp`.
  - Update `src/server/mdl_extractor.cpp` (all 4 CTE loops) and `src/server/session.cpp` (`IsLockFreeSelectNode`) to pre-seed `local_ctes` when `with_recursive == true`.
- **Binder & Plan Cache**:
  - Add `AllocateCteId()`, `BoundTableRefKind::{CTE_SCAN, WORK_TABLE}`, `BoundCteScanRef`, `BoundWorkTableRef`, `BoundCteDef`, and `ctes` vectors on `BoundSelect`/`BoundInsert`/`BoundUpdate`/`BoundDelete` (`src/binder/bound_stmt.hpp`).
  - Update `bound_expr_visitor.hpp`, `bound_expr_utils.cpp`, `binder.cpp` (`CollectView*Deps`, `BindInsert`/`BindUpdate`/`BindDelete`), and `param_substitution.cpp` (`SubstituteParamsInBoundStatement`, `CollectBoundStatementTables`).
  - Implement non-recursive CTE pre-binding, volatile detection, reference counting, `referenced_in_subquery` tracking, and `NOT MATERIALIZED` fresh inlining in `src/binder/bind_select.cpp`.
- **Planner, All 8 Optimizer Passes & `EXPLAIN`**:
  - Add `LogicalPlanKind::{CTE_ANCHOR, CTE_SCAN, RECURSIVE_UNION, WORK_TABLE_SCAN}` (`src/planner/logical_plan.hpp`) and `PhysicalPlanKind::{CTE_ANCHOR, CTE_SCAN, RECURSIVE_UNION, WORK_TABLE_SCAN}` (`src/planner/physical_plan.hpp`, `ForEachPhysicalNodeExpr`).
  - Lower non-recursive `BoundCteDef`s into `LogicalCteAnchor` + `LogicalCteScan` (or single-ref inline `LogicalSubquery`) across `BuildSelectPlan`/`BuildInsertPlan`/`BuildUpdatePlan`/`BuildDeletePlan` (`src/planner/logical_planner.cpp`).
  - Wire all 4 new plan kinds through all 8 optimizer passes (`constant_folding`, `subquery_decorrelate` [guard `!inner.ctes.empty()`], `outer_join_simplify`, `predicate_pushdown`, `equivalence_class`, `join_order`, `index_selection`, `column_pruning`) + all 4 switches in `cost_model.cpp` + `physical_planner.cpp` + `explain.cpp`.
- **Execution (`CteMaterializeState`, `CteMaterializeSink`, `CteScanSource`) & Root DML/Portal Unwrapping**:
  - Add `CteExecRegistry` and `WorkTableRegistry` to `ExecContext` (`src/execution/exec_context.hpp`).
  - Implement spillable `CteMaterializeState`, `CteMaterializeSink`, and lazy-reader `CteScanSource` in `src/execution/operators/cte.cpp` (register in `CMakeLists.txt`).
  - Wire `PhysicalPlanKind::CTE_ANCHOR` and `CTE_SCAN` into `pipeline.cpp` (`BuildPipelineChain`, `BuildRootComponents` for DML, `PipelineExecutor::Execute` telemetry) and unwrap `CTE_ANCHOR` in `session.cpp` (`OpenStreamingQuery`).
- **Tests**:
  - Create `tests/integration/p3_3b_cte_dag_test.cpp` (materialized fence vs not-materialized pushdown, volatile-once `nextval`, multi-ref self-join, subquery CTE ref, `WITH ... INSERT/UPDATE/DELETE`, `PreparedStatement` Generic/Custom Plan reuse, tight `work_mem` spill + self-join + 0 leftover `.spill` files).
  - Remove obsolete parser `0A000` assertions for `MATERIALIZED` / `WITH RECURSIVE` in unit tests; verify 0 warnings & 100% pass; commit locally.

### Commit 2: `WITH RECURSIVE` (Streaming Semi-Naive Fixpoint, `42P19` Validation & Spillable `UNION` Dedup)
- **Binder (`src/binder/bind_select.cpp`)**:
  - Implement AST self-ref/dependency scanner + Kahn's topological sort (supporting forward refs in `WITH RECURSIVE`, rejecting mutual recursion with `0A000`).
  - Implement recursive CTE binding: anchor-driven types (`SQL_NULL -> TEXT`), `NUMERIC` & `CommonSuperType` alignment with `PropagateParamType` + `42804` check, and full PostgreSQL `42P19` structural validation (with `forbid_work_table_cte_id` across subqueries, nested CTEs, and nullable outer-join sides).
- **Planner & Execution (`src/execution/operators/cte.cpp`, `pipeline.cpp`, `explain.cpp`)**:
  - Lower single-ref non-`MATERIALIZED` recursive CTEs inline as streaming `LogicalRecursiveUnion` (enabling immediate outer `LIMIT` termination); wrap multi-ref or `MATERIALIZED` recursive CTEs in `LogicalCteAnchor`.
  - Implement spillable `WorkingTableState`, `WorkTableScanSource`, and lazy streaming `RecursiveUnionSource` (`UNION ALL` zero-buffer streaming + `UNION` distinct with in-memory hash table and 16-way recursive-depth spilled per-iteration dedup tracking `spill_emit_start_row_` and freeing dead `working_table_` first).
  - Fix `RegisterPlanTelemetry` / `IncrementPlanLoops` (`pipeline.cpp`) and `AppendPlanLines` (`explain.cpp`) so `EXPLAIN ANALYZE` reports exact `loops=1` on anchor and `loops=K` / `(never executed)` on recursive term.
- **Tests**:
  - Create `tests/integration/p3_3b_recursive_cte_test.cpp` (counter/Fibonacci/tree/cyclic graph `UNION` with NULL/-0.0/NaN, infinite `UNION ALL` + `LIMIT 10`, `HashJoin`/`IndexScan`/chained CTE inside recursive term, `WITH RECURSIVE ... INSERT` & `CREATE VIEW`, tight `work_mem` spill on `WorkingTableState` & `UNION` dedup with 0 leftover `.spill` files, `statement_timeout` `57014`, all `42P19` & `42804` error cases).
  - Create `tests/e2e/test_p3_3b_recursive_cte.py` (live TCP `psycopg` E2E for both CTE DAG and `WITH RECURSIVE`).
  - Build (0 warnings), verify all targeted unit/integration/E2E tests pass, commit locally.

### Commit 3: Independent `pro` Whole-Branch Code Review & Full Verification Gate
- Dispatch fresh `pro` Whole-Branch Code Reviewer across all Phase 3.3b commits.
- Fix all valid findings with regression tests.
- Run full verification gate (`cmake --build build -j 4` 0 warnings -> `ctest -LE e2e -j 4` 100% pass -> `ctest -L e2e` 100% pass).
- Commit review fixes locally (NEVER `git push`).
