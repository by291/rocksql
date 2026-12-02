# Phase 3.3c Design Spec: General Subquery Decorrelation, `ANY`/`ALL`, and `LATERAL`

- **Date**: 2026-12-03
- **Status**: Hardened (Passed Independent `pro` Builder Check — all C1–C7, I1–I4, M1–M3 resolved)
- **Roadmap Alignment**: Phase 3.3c — completes Phase 3.3 (Advanced Analytical SQL) in [2026-11-29-sql-module-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-11-29-sql-module-roadmap-and-refactoring.md).

---

## 1. Goals & Scope

Eliminate RockSQL's remaining row-by-row subquery execution bottlenecks and complete PostgreSQL-compatible subquery & `LATERAL` semantics:

1. **Quantified Subqueries (`op ANY` / `op ALL`)**:
   - Parse, bind, and execute all 6 comparison operators (`=`, `<>`, `<`, `<=`, `>`, `>=`) for `expr <op> ANY (subquery)` and `expr <op> ALL (subquery)` (plus `IN` / `NOT IN`), with exact SQL 3-valued logic (`TRUE` / `FALSE` / `NULL`) in both decorrelated joins and `SubqueryExecutor` fallback (including EPQ shadow predicates).
2. **`LATERAL` Derived Tables & `LATERAL` Table Functions**:
   - Support `LATERAL (SELECT ...)` in `FROM` (`CROSS JOIN` / comma, `INNER JOIN`, `LEFT JOIN`) and implicit/explicit `LATERAL` table functions (e.g., `FROM t, generate_series(1, t.n)`, `LEFT JOIN LATERAL generate_series(1, t.n) g ON ...`).
   - Enforce PostgreSQL lateral scoping rules: non-`LATERAL` derived tables cannot reference sibling `FROM` items (`42P01`/`42703`); `RIGHT JOIN` / `FULL JOIN` with RHS explicit `LATERAL` or implicit-lateral TVF reference to LHS is rejected (`42P01`).
3. **New Relational & Physical Join Primitives**:
   - **`IS NOT DISTINCT FROM` Equi-Keys in `HashJoin`** (per-key `null_safe_keys` flag, reusing `RowLayout`'s existing PG `IS NOT DISTINCT FROM` hashing/equality, including all 5 Grace Hash Join spill paths).
   - **`JoinType::MARK`** (2VL `EXISTS` and 3VL null-aware `IN`/`NOT IN`/`ANY`/`ALL` Mark Join, in both spillable `HashJoin` and `NestedLoopJoin`).
   - **`JoinType::SINGLE`** (left-preserving cardinality-checked join raising SQLSTATE `21000` on `> 1` right match, in both spillable `HashJoin` and `NestedLoopJoin`).
   - **`LogicalDependentJoin` / `PhysicalDependentJoinNode`** (Neumann-Kemper dependent join IR + streaming fallback operator for un-unnestable `LATERAL` subqueries, `LATERAL` table functions, and exotic multi-level shapes).
4. **General Subquery Decorrelation (Neumann & Kemper BTW 2015)**:
   - Unnest uncorrelated and correlated `EXISTS`, `NOT EXISTS`, `IN`, `NOT IN`, `op ANY`, `op ALL`, `SCALAR` (non-aggregate and aggregate with exact Count-Bug & fault/volatility immunity via pre-filtered `HashAgg` `FILTER (WHERE __present IS NOT NULL)`), disjunctive (`OR` / `CASE`) and `SELECT`-list subqueries, multi-level nested correlations, and `LATERAL` derived tables (including constant `ORDER BY ... LIMIT k` top-N-per-group via `ROW_NUMBER()`).
   - Reuse Phase 3.3b spillable `LogicalCteAnchor` / `LogicalCteScan` to materialize the outer side once when constructing the deduplicated correlation domain `D = DISTINCT(corr_cols)`.

### Non-Goals
- Native `ARRAY<T>` subquery decorrelation (`ARRAY (SELECT ...)` remains on `SubqueryExecutor` until Phase 3.4).
- Row-constructor subqueries (`(a, b) IN (SELECT x, y ...)` / `ROWCOMPARE_SUBLINK`).
- `MergeJoin` / `INLJ` support for `MARK`, `SINGLE`, or `null_safe_keys` joins (these use spillable `HashJoin` or `NestedLoopJoin`; ungrouped aggregate scalar subqueries downgraded to `LEFT` remain eligible for `MergeJoin` / `INLJ`).

---

## 2. Pillar 1: Parser, Binder & Fallback Execution (`ANY`/`ALL` + `LATERAL`)

### 2.1 `ANY` / `ALL` Subqueries
- **Parser (`src/parser/ast.hpp`, `src/parser/parse_expr.cpp`)**:
  - Extend `ast::SubqueryKind` and `SubqueryKind` (`src/binder/bound_expr.hpp`):
    `{ EXISTS, IN_SUBQUERY, SCALAR, ARRAY, ANY_SUBQUERY, ALL_SUBQUERY }`.
  - Add `BinaryOp compare_op = BinaryOp::EQ;` to `ast::SubqueryExpr` and `BoundSubqueryExpr`. Copy and compare `compare_op` in `BoundSubqueryExpr::Clone()` and `BoundExprEqualsImpl()` (`src/binder/bound_expr_utils.cpp`).
  - In `ParseSubLink`:
    - `ANY_SUBLINK`: empty / `"="` -> `IN_SUBQUERY` (`EQ`); `"<>"`/`"!="`, `"<"`, `"<="`, `">"`, `">="` -> `ANY_SUBQUERY` with corresponding `BinaryOp`; others -> `0A000`.
    - `ALL_SUBLINK`: all 6 comparison ops -> `ALL_SUBQUERY` with corresponding `BinaryOp`; others -> `0A000`.
- **Binder (`src/binder/bind_expr.cpp`)**:
  - For `ANY_SUBQUERY` and `ALL_SUBQUERY`: validate 1 output column (`42601`), coerce `(test_expr, subquery->select_list[0].expr)` via `CommonSuperType` + `ParamBindState` + `BoundCastExpr` so both sides have identical `LogicalType`, and return `BOOLEAN`.
- **`SubqueryExecutor` Fallback (`src/execution/exec_context.hpp`, `src/execution/expr/subquery_executor.cpp`)**:
  - Extend `CachedSubqueryResult` with `std::vector<Value> rhs_values;`.
  - Ensure `EvalSubquery` evaluates `test_expr` for `IN_SUBQUERY`, `ANY_SUBQUERY`, and `ALL_SUBQUERY` (load-bearing for EPQ shadow predicates and non-hoisted conditional subqueries).
  - Exact SQL 3VL:
    - `x op ANY (rhs)`: empty -> `FALSE`; `x` NULL -> `NULL`; any `TRUE` -> `TRUE`; else any `NULL` -> `NULL`; else `FALSE`.
    - `x op ALL (rhs)`: empty -> `TRUE`; `x` NULL -> `NULL`; any `FALSE` -> `FALSE`; else any `NULL` -> `NULL`; else `TRUE`.

### 2.2 `LATERAL` Derived Tables & Table Functions + Depth-Aware Visitors
- **Parser (`src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`)**:
  - Add `bool is_lateral = false;` to `ast::SubqueryTableExpr` and `ast::TableFuncExpr`.
  - Enable `sub.lateral != 0` and `rf.lateral != 0` in `ParseRangeSubselect` / `ParseRangeFunction`.
- **Binder (`src/binder/bound_stmt.hpp`, `bound_expr_visitor.hpp`, `bound_expr_utils.cpp`, `bind_select.cpp`, `binder_internal.hpp`)**:
  - Add `bool is_lateral = false;` and `std::vector<ColumnBinding> lateral_outer_bindings;` to `BoundSubqueryTableRef` and `BoundTableFuncRef`. Copy/compare both in `CloneBoundTableRef` and `BoundTableRefEqualsImpl`.
  - **Depth-aware visitors (`bound_expr_visitor.hpp`)**:
    - Add `VisitBoundSelectAtDepth` / `VisitBoundSelectAtDepthMut` that increments `depth` when entering `BoundSubqueryExpr::subquery`, `BoundSubqueryTableRef` (`is_lateral == true`), or `BoundTableFuncRef::args` (`is_lateral == true`).
    - Migrate all 6 depth-sensitive callers onto it: `CollectSelectOuterBindings`, `ValidateGroupedSubquerySelect`, `RewriteAggSubquerySelect`, `ResolveSubqueryOuterSlots`, `ShiftOuterDepthsInSelect`/`SubstituteSelectOuterBindings`, and `RefreshSubqueryOuterRefs`.
  - **Lateral scoping in `BindJoinTableExpr` / `BindTableExpr` / `BindSubqueryRelation` / `BindTableFuncExpr`**:
    - Thread `const BindContext* lateral_ctx` (sibling `FROM` scope).
    - Merge BOTH `.tables` and `.columns` (preserving `USING` coalescing & unqualified ambiguity!) from `lateral_ctx` + `left_ctx` into `rhs_lateral_ctx` with `rhs_lateral_ctx.parent = parent_ctx`.
    - For `CROSS`, `INNER`, `LEFT`: pass `&rhs_lateral_ctx` into `join.right`.
    - For `RIGHT`, `FULL`: pass only outer `lateral_ctx` (NOT `left_ctx`) into `join.right`, and reject both explicit `LATERAL` subqueries and implicit-lateral `TableFuncExpr`s referencing any relation in `left_ctx` with SQLSTATE `42P01` (`"invalid reference to FROM-clause entry ... The combining JOIN type must be INNER or LEFT for a LATERAL reference."`).
    - In `BindSubqueryRelation`: only expose `lateral_ctx` when `sub_ref.is_lateral`. If `lateral_outer_bindings` is empty, decrement `outer_depth >= 2` refs by 1 and clear `is_lateral = false`.
    - In `BindTableFuncExpr`: table functions in `FROM` are implicitly `LATERAL` whenever `lateral_ctx != nullptr`. Bind args with child context `parent = lateral_ctx` (or `parent_ctx`); if no depth-1 `lateral_ctx` refs exist, decrement `outer_depth >= 2` refs by 1 and set `is_lateral = false`.
- **Arbitrary Parenthesized `LATERAL` Depth Normalization (`src/planner/logical_planner.cpp`)**:
  - Whenever `BuildFromPlan` constructs a `LogicalDependentJoin(jt, left, right, ...)` for a `BoundJoinRef` whose `right` references `left->bindings`, immediately increment by `+1` **all** `BoundOuterColRefExpr`s (`depth >= 1`, depth-aware across nested `LATERAL`/subqueries) inside `right` whose `binding` is NOT in `left->bindings`.
  - Guarantees exact stack depth for arbitrarily nested parenthesized joins (e.g., `a JOIN (b JOIN (d JOIN LATERAL c))` yields `d=1, b=2, a=3, enclosing_query=4`).

---

## 3. Pillar 2: Join Primitives (`IS NOT DISTINCT FROM`, `MARK`, `SINGLE`, `DependentJoin`)

### 3.1 `JoinType` & Logical IR (`src/common/type.hpp`, `src/planner/logical_plan.hpp`)
- Extend `JoinType`: `{ INNER, LEFT, RIGHT, FULL, CROSS, SEMI, ANTI, MARK, SINGLE }`.
- **Explicit binding preservation (`explicit_bindings`)**:
  - Add optional `std::vector<ColumnBinding> explicit_bindings = {}` to `LogicalCteScan`, `LogicalProjection`, `LogicalSubquery`, and `LogicalAggregate` (mirroring `LogicalValues`).
  - Eliminates schema/binding inflation and slot shifts across `PushDependentJoin`, `HAVING`, post-aggregate `Projection`, and single-table DML (`UPDATE`/`DELETE` `preserve_all`).
- **`LogicalJoin` additions**:
  - `ColumnBinding mark_binding;`, `std::string mark_col_name;`, `std::unique_ptr<BoundExpr> mark_test_expr;`, `bool mark_null_aware = false;`.
  - Update `JoinOutputSchema` / `JoinOutputBindings` to handle `MARK` (`left || {mark_col_name, BOOLEAN}` / `left || {mark_binding}`) and `SINGLE` (`left || right`).
- **`LogicalDependentJoin`** (`LogicalPlanKind::DEPENDENT_JOIN`):
  - `children[0]` = `left`, `children[1]` = `right`, `JoinType join_type`, `std::vector<ColumnBinding> correlated_bindings`, `condition`, `mark_test_expr`, `mark_null_aware`, `mark_binding`, `mark_col_name`.

### 3.2 Physical Lowering (`src/planner/physical_plan.hpp`, `src/planner/physical_planner.cpp`, `src/planner/explain.cpp`)
- **`LowerContext::outer_slot_stack`**:
  - Add `std::vector<const SlotMap*> outer_slot_stack` to `LowerContext`.
  - When lowering `LogicalDependentJoin::children[1]`, push `&left_slots` onto `outer_slot_stack`.
  - `ResolvePhysicalExpr` resolves `BoundOuterColRefExpr` directly from `outer_slot_stack` (handling `PhysicalTableFuncNode::args` and any expression inside `DEPENDENT_JOIN::children[1]`).
  - For nested `BoundSubqueryExpr`s, run `ResolveSubqueryOuterSlots` against BOTH `input_slots` (`target_depth=1`) and `outer_slot_stack[k]` (`target_depth=k+2`).
- **`LowerJoinNode`**:
  - Extract both `BinaryOp::EQ` (`null_safe = false`) and `BinaryOp::IS_NOT_DISTINCT_FROM` (`null_safe = true`) into `HashJoin` keys.
  - For uncorrelated `MARK` (`join.condition == nullptr && join.mark_null_aware && join.mark_test_expr != nullptr`): if `mark_test_expr` is a single `EQ` equi-predicate `(left_expr = right_expr)` with equal types and zero residual, extract it as the `HashJoin` equi-key with `mark_uncorrelated_equi = true`!
  - Pin `build_is_left = false` (`output_build_first = false`, Build = right, Probe = left) for `SEMI`, `ANTI`, `MARK`, and `SINGLE`.
  - Never select `MergeJoin` for `MARK`, `SINGLE`, or any join with `null_safe_keys[i] == true`.
  - Pass explicit `out_schema` to `PhysicalNestedLoopJoinNode` so `MARK` output schema is never truncated.
- **Exhaustive hooks**:
  - Update `ForEachPhysicalNodeExpr` for `hj.mark_test_expr`, `nlj.mark_test_expr`, and `PhysicalDependentJoinNode` (`condition`, `mark_test_expr`).
  - Update `explain.cpp`: `CombineSchemasForExplain` includes `MARK`; `AppendPlanLines` treats `DEPENDENT_JOIN` `ci == 1` as `is_subplan = true`.

### 3.3 Physical Execution (`src/execution/`)
1. **`HashJoin` (`src/execution/operators/hash_join.cpp`)**:
   - `RowHasDisqualifiedNullKey(keys, null_safe_keys)` & `CompactBuildRowHasNullKey(null_safe_keys)`: only skip NULL keys when `!null_safe_keys[i]`. (`RowLayout` already hashes/compares NULLs with PG `IS NOT DISTINCT FROM` semantics!)
   - **`JoinType::SINGLE`** (Build = right, Probe = left): 0 matches -> `left || NULLs`; 1 match -> `left || right`; >= 2 matches -> SQLSTATE `21000`.
   - **`JoinType::MARK`** (Build = right, Probe = left, output = `left || mark`):
     - `mark_uncorrelated_equi == true`: track `build_row_count` & `build_has_null_key`; NULL build rows excluded from HT & spill partitions. Probe: `build_row_count == 0 -> FALSE`; `probe_key IS NULL -> NULL`; HT hit -> `TRUE`; miss -> `build_has_null_key ? NULL : FALSE`.
     - `mark_uncorrelated_equi == false`: hash on correlation keys (`null_safe_keys`). Probe: disqualified NULL key -> `FALSE`; scan bucket matches passing `residual_condition` (2VL): if `!mark_null_aware` -> `any ? TRUE : FALSE`; if `mark_null_aware` -> evaluate `mark_test_expr` (3VL: any `TRUE -> TRUE`, else any `NULL -> NULL`, else `FALSE`).
   - **All 5 Grace Hash Spill sites updated**:
     - `PrepareSpilledPairs`, `LOAD_NEXT_PAIR`, recursive skew re-partitioning (`keep`), `STREAM_EMPTY_BUILD_PROBE`, and `PartitionSpilledProbeBatch` all preserve unmatched / build-empty / NULL-key probe rows for `MARK` (`FALSE` or `build_has_null_key ? NULL : FALSE` or `NULL`) and `SINGLE` (`left || NULLs`).
2. **`NestedLoopJoin` (`src/execution/operators/nested_loop_join.cpp`)**:
   - Support `MARK` (`mark_test_expr`, `mark_null_aware`, empty-right -> `FALSE`) and `SINGLE` (empty-right -> `left || NULLs`, >= 2 matches -> `21000`) including in `right_count == 0` fast path.
3. **`HashAggSink::Consume` (`src/execution/operators/hash_agg.cpp`)**:
   - When `agg->filter_expr != nullptr`, evaluate `agg->filter_expr` **FIRST** into a `SelectionVector`, and evaluate `agg->args` **ONLY** on the sliced passing rows (eliminating spurious faults / volatile function side effects on NULL-padded empty groups in `D LEFT JOIN`!).
4. **`DependentJoinOp` (`src/execution/operators/dependent_join.cpp`) & `PipelineBuilder` (`src/execution/pipeline.cpp`)**:
   - Streaming `PhysicalOperator` over `children[0]` supporting `HAVE_MORE_OUTPUT`, `CheckCancelled()`, `Close()` (eagerly resetting `right_exec_` on `LIMIT`/cancel/error so `.spill` files unlink cleanly), and all 6 `JoinType`s (`INNER`, `LEFT`, `SEMI`, `ANTI`, `SINGLE`, `MARK`).
   - Per outer row: build `row_ctx` pushing outer row onto `outer_rows`, shallow-copying `cte_registry` and `work_table_registry` (outer CTEs stay visible, inner CTEs isolated per row), and propagating all other `ExecContext` fields.
   - In `pipeline.cpp`: add `MARK` & `SINGLE` to `HashJoin` build/probe wiring; skip auto-looping `DEPENDENT_JOIN` `ci == 1` in `RegisterPlanTelemetry` / `IncrementPlanLoops`.

---

## 4. Pillar 3: General Subquery Decorrelation (Neumann & Kemper BTW 2015)

Implemented in `src/optimizer/subquery_decorrelate.cpp` (Pass 2 of `kOptimizerPipeline`) in two phases:

### Phase A: Expression Subquery Extraction (`ExtractSubqueryExprs`)
Walks the logical plan bottom-up across `LogicalFilter` and `LogicalProjection`:

1. **`LogicalFilter`**:
   - Flatten top-level `AND` conjuncts left-to-right.
   - Apply all pure local (non-subquery) conjuncts **FIRST** below all extracted joins (preserving guard predicates like `WHERE a.x > 0 AND (SELECT 10 / a.x) > 1`).
   - Also push `left`-only non-subquery conjuncts below a `LogicalDependentJoin` (e.g., `WHERE a.id = 42` above `a, LATERAL (...)`) BEFORE unnesting so `__decorr_outer` only materializes filtered rows (M2 fix!).
   - Process each `subquery_conjunct` **one by one left-to-right** (wrapping each non-direct conjunct's `LogicalFilter` immediately above its join(s) before processing the next conjunct — C7 fix!):
     - Direct top-level shapes:
       - `EXISTS` -> `LogicalDependentJoin(SEMI)`
       - `NOT EXISTS` -> `LogicalDependentJoin(ANTI)`
       - `x IN (sub)` / `x op ANY (sub)` (positive conjunct) -> `LogicalDependentJoin(SEMI, cond=(x op sub_col))`
       - `NOT (x IN (sub))` -> `LogicalDependentJoin(MARK, mark_null_aware=true, mark_test_expr=(x = sub_col))` + `Filter(NOT mark)`
       - `x op ALL (sub)` -> `LogicalDependentJoin(MARK, mark_null_aware=true, mark_test_expr=(x neg_op sub_col))` + `Filter(NOT mark)`
     - General expression (`a.v > (SELECT ...)`, `EXISTS(...) OR ...`, `CASE WHEN ...`):
       - Recursively hoist each `IsHoistSafe` `BoundSubqueryExpr` (`SCALAR -> SINGLE`, `EXISTS -> MARK(2VL)`, `IN/ANY -> MARK(3VL)`, `ALL -> NOT MARK(3VL)`), then wrap with `LogicalFilter` immediately.
2. **`LogicalProjection`**:
   - Hoist each `IsHoistSafe` `BoundSubqueryExpr` in `expressions` (`SCALAR -> SINGLE`, `EXISTS/IN/ANY/ALL -> MARK`), replacing with `BoundColumnRefExpr`. (`ARRAY` remains on `SubqueryExecutor`.)
3. **Fault-Safety / Short-Circuit Guard (`IsHoistSafe`)**:
   - Mark as **conditional** positions: `CASE` `whens[1..].cond`, `thens[*]`, `else_expr`; `COALESCE` args `[1..]`; `OR` args `[1..]`; `AND` args `[1..]`.
   - In any conditional position, require:
     - `!MayRaiseRuntimeError(sub.test_expr.get())`
     - `!SubqueryMayRaiseRuntimeError(*sub.subquery)` (walking all expressions via `VisitBoundSelectExprs`)
     - If `sub.sub_kind == SCALAR`: must satisfy `IsGuaranteedAtMostOneRow(*sub.subquery)` (cannot raise `21000`).
   - Also skip hoisting `AND[1..]` subqueries that `SubqueryMayRaiseRuntimeError` when they would lower to an eager Build pipeline before `AND[0]` filters out all outer rows.

### Phase B: Dependent Join Unnesting (`UnnestDependentJoin`)
Runs on every `LogicalDependentJoin(jt, T1, T2, corr, cond, mark_test_expr, mark_null_aware)`:

1. Recurse bottom-up into `T1` and `T2`.
2. **Case 0 — Zero depth-1 refs to `T1` (`corr.empty()`)**:
   - Decrement any `outer_depth >= 2` references inside `T2`, `cond`, and `mark_test_expr` by `1` (C3 fix!).
   - Convert directly to `LogicalJoin(final_jt, cond, T1, T2)` (downgrading `SINGLE -> LEFT` if `IsGuaranteedAtMostOneRow(T2)`).
3. **Case 1 — Fast Path (Zero Domain CTE)**:
   - Applies when `T2` has depth-1 correlation ONLY in `LogicalFilter` conjuncts (optionally beneath `LogicalSubquery -> LogicalProjection`, provided either `jt` is `SEMI`/`ANTI`/`MARK`/`INNER` — re-applying `LogicalProjection` after `INNER` — or all inner join columns are exposed and no non-NULL-preserving constant projection sits above `LEFT`/`SINGLE`, per I2!).
   - Pull correlated filter conjuncts out into `LogicalJoin::condition` (rewriting depth-1 outer refs -> `BoundColumnRefExpr`, decrementing `outer_depth >= 2` by `1`), emit single `LogicalJoin`.
4. **Case 2 — General Neumann-Kemper Domain Unnesting (`D = DISTINCT(corr)`)**:
   - `CanPushDependentJoin(T2)` supports: `Filter`, `Projection`, `Subquery`, `Aggregate` (without `GROUPING SETS`), `Distinct`, `Window`, `Join` (`INNER`/`CROSS`/`LEFT`/`RIGHT`/`SEMI`/`ANTI`/`SINGLE`/`MARK`, excluding correlated `FULL`), `Union`, `SetOp`, `Limit` (constant `k >= 0`, `offset == nullptr`, unwrapping optional `StripProjection -> LogicalSort`), `CteAnchor` + `CteScan` (enabling 2-level nested aggregate/limit unnesting per C3!).
   - If `!CanPushDependentJoin(T2)` (e.g., `LATERAL` `TableFunc`, dynamic `LIMIT $1`/`OFFSET`, `RecursiveUnion`, `GROUPING SETS`, correlated `Values`): keep `LogicalDependentJoin` -> lowers cleanly to `PhysicalDependentJoinNode`!
   - When `CanPushDependentJoin(T2)` is true:
     1. Wrap `T1` in `LogicalCteAnchor(cte_id, "__decorr_outer", producer = T1, consumer = ...)`:
        - `outer_scan` = `LogicalCteScan(cte_id, T1->schema, explicit_bindings = T1->bindings)`
        - `MakeDomainPlan()` builds `LogicalDistinct(LogicalProjection(corr_cols, LogicalCteScan(cte_id, fresh_tbl_idx)))`.
     2. Run `PushDependentJoin(D, T2, corr_map)` (preserving original bindings via `explicit_bindings` on `LogicalSubquery`, `LogicalProjection`, `LogicalAggregate`, and decrementing `outer_depth >= 2` by `1`!):
        - **Uncorrelated subtree**: `LogicalJoin(CROSS, nullptr, D, subtree)`.
        - **`LogicalFilter`**: recurse + rewrite depth-1 refs -> `d_bindings`.
        - **`LogicalProjection` / `LogicalSubquery`**: recurse + rewrite depth-1 refs + pass `d_bindings` through with `explicit_bindings = d_bindings || old_bindings`.
        - **`LogicalAggregate` (non-empty `group_by`)**: recurse + prepend `d_bindings` to `group_by` & schema with `explicit_bindings = d_bindings || old_agg->bindings`.
        - **`LogicalAggregate` (empty `group_by` — Count-Bug & Fault Free!)**:
          - Build `inner = PushDependentJoin(D_inner, child)` and append `__present = TRUE`.
          - Left-join `D LEFT JOIN inner ON (d_i IS NOT DISTINCT FROM d_inner_i ...)`.
          - Group by `d_bindings` with `explicit_bindings = d_bindings || old_agg->bindings`, and attach `AND(__present IS NOT NULL, old_filter)` (with `__present IS NOT NULL` FIRST!) to **every** aggregate in `agg->aggregates`.
        - **`LogicalDistinct`**: recurse (`d_bindings` naturally part of dedup key).
        - **`LogicalWindow`**: recurse, rewrite depth-1 refs in `order_by`/`args`/`filter_expr`/`frame`, prepend `d_bindings` to BOTH `LogicalWindow::partition_by` AND every `BoundWindowExpr::partition_by` (I1 fix!).
        - **`LogicalJoin`**: push `D` into correlated side(s); when both correlated, equate `d_L_i IS NOT DISTINCT FROM d_R_i`.
        - **`LogicalUnion` / `LogicalSetOp`**: push `D_L` and `D_R` into both branches.
        - **`LogicalLimit` (constant `k >= 0`, `offset == nullptr`)**:
          - If `k == 0`: emit empty `LogicalValues` with `schema = d_schema || limit->schema` and `explicit_bindings = d_bindings || limit->bindings` (C1 fix!).
          - Else unwrap `(optional StripProjection) -> (optional LogicalSort)` (I1 fix!), push `D`, wrap with `LogicalWindow(ROW_NUMBER() OVER (PARTITION BY d_bindings ORDER BY sort_keys))` -> `LogicalFilter(rn <= k)` -> re-apply `StripProjection` (+ `d_bindings` with `explicit_bindings`).
        - **`LogicalCteAnchor` / `LogicalCteScan`**: push `D` into `producer` (widening `cte_id` schema with `d_bindings`), propagate `d_bindings` onto matching `LogicalCteScan` leaves inside `consumer`, and push `D` into `consumer` equating `d_scan_i IS NOT DISTINCT FROM d_cons_i` (C3 fix!).
     3. Join-back: `LogicalJoin(final_jt, (outer_corr_i IS NOT DISTINCT FROM d_i) AND cond, outer_scan, T2')`, downgrading `SINGLE -> LEFT` when `T2` is proven `<= 1` row per `d`.
     4. **Strip `d_bindings` for `INNER`/`LEFT`/`SINGLE` (C1 fix!)**: wrap the join-back in a `LogicalProjection` projecting ONLY `T1->bindings || T2->bindings` with `explicit_bindings = T1->bindings || T2->bindings` so output width and bindings match `LogicalDependentJoin` identically!

---

## 5. Exhaustive Sync Checklist & Safety Guards

Updated across all modules per `AGENTS.md`:
- `bound_expr_visitor.hpp`, `bound_expr_utils.cpp`, `binder.cpp` (`CollectView*Deps`)
- `param_substitution.cpp`, `mdl_extractor.cpp`
- All 8 optimizer passes:
  - `outer_join_simplify.cpp`: NEVER downgrade `MARK`, `SINGLE`, or `DEPENDENT_JOIN` to `INNER`.
  - `predicate_pushdown.cpp`: explicit `MARK`, `SINGLE`, `DEPENDENT_JOIN` handlers; preserve `mark_binding` & `mark_test_expr`; do not push right-side predicates into `SINGLE`/`MARK`.
  - `equivalence_class.cpp`: scope barriers for `MARK`, `SINGLE`, `DEPENDENT_JOIN`.
  - `join_order.cpp`: opaque region boundaries for `MARK`, `SINGLE`, `DEPENDENT_JOIN`; refresh `LogicalJoin` schema/bindings preserving `MARK`.
  - `index_selection.cpp`: collect `mark_test_expr` bindings; skip INLJ for `MARK`, `SINGLE`, `DEPENDENT_JOIN`, and `IS NOT DISTINCT FROM` keys.
  - `column_pruning.cpp`: collect `mark_test_expr` and `correlated_bindings`; keep `MARK` right-side un-`preserve_all`'d and `SINGLE` left-side `preserve_all`'d under DML.
- `cost_model.cpp`: all 4 `LogicalPlanKind`/`PhysicalPlanKind` switches + both `JoinType` switches + `IS_NOT_DISTINCT_FROM` equi-key pricing.
- `physical_properties.cpp`: handle `MARK`/`SINGLE`/`DEPENDENT_JOIN`.
- `ForEachPhysicalNodeExpr`, `physical_planner.cpp`, `explain.cpp`, `pipeline.cpp`.

---

## 6. Verification Plan

1. **Integration Suite** (`tests/integration/p3_3c_decorrelation_lateral_test.cpp`):
   - `ANY` / `ALL` (all 6 ops) & `NOT IN` 3VL truth tables + `EXPLAIN` verifying `HashJoin [MARK]` elimination of `SubPlan`/`InitPlan`.
   - Disjunctive `OR` / `CASE` / `SELECT`-list subqueries + fault-safety tests (`CASE WHEN a.x > 0 THEN (SELECT 10 / a.x) ...`, `WHERE a.x > 0 AND (SELECT 10 / a.x) > 1`, `SUM(CASE WHEN b.x IS NULL THEN 1/0 ELSE b.x END)` on empty group).
   - Scalar `SINGLE` (`21000`, 0 outer rows no error, 0 matches NULL) & Count-Bug aggregate matrix (`COUNT(*)`, `COUNT(*)+1`, `SUM(COALESCE(v,1))`, `BOOL_AND(v IS NULL)`, `COUNT(DISTINCT v)`, `HAVING COUNT(*) = 0`, nullable correlation keys with `=` and `IS NOT DISTINCT FROM`, non-equi correlation `b.x > a.x`, 2-level nested aggregate correlation).
   - `LATERAL`: derived tables (`CROSS`/`INNER`/`LEFT`), top-N `ORDER BY ... LIMIT 3` (including unprojected `ORDER BY` col), `LIMIT 0`, dynamic `LIMIT $1 OFFSET $2`, `generate_series(1, a.n)` (`CROSS`/`LEFT`), parenthesized `a JOIN (b JOIN LATERAL c)`, `LATERAL` referencing outer CTE + local materialized CTE, `RIGHT`/`FULL JOIN LATERAL` & TVF `42P01`, single-table `UPDATE`/`DELETE` with decorrelated subquery (`preserve_all`).
   - **Spill & Cancellation**: `work_mem = 64KB` Grace Hash Join spill on `MARK` (uncorrelated `NOT IN` + correlated `ANY`), `SINGLE`, and `IS NOT DISTINCT FROM` domain joins — exact results + `0` leftover `.spill` files; cancellation (`57014`) inside `DependentJoinOp` + spilled joins.
2. **Live TCP `psycopg` E2E** (`tests/e2e/test_p3_3c_decorrelation_lateral.py`): TPC-H style correlated scalar aggregates, `NOT IN` / `ANY` / `ALL`, `LATERAL` top-N & `generate_series`, `EXPLAIN ANALYZE`, prepared `$1` params, `work_mem` spill.
3. **Final Gate**: Independent `pro` whole-branch code review + `ReviewFindingsRegressionSuite` + 0 warnings + 100% `-LE e2e` + 100% `-L e2e`.
