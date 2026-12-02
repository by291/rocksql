# Phase 3.3c Implementation Plan: General Subquery Decorrelation, `ANY`/`ALL`, and `LATERAL`

- **Spec**: [2026-12-03-p3-3c-subquery-decorrelation-lateral-design.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-12-03-p3-3c-subquery-decorrelation-lateral-design.md)
- **Status**: Hardened after independent `pro` Builder Check (C1–C7, I1–I4, M1–M3 incorporated)
- **Branch**: `main` (local feature-grouped Conventional Commits, NEVER `git push`)

---

## Pillar 1: Parser, Binder & Fallback Execution (`ANY`/`ALL` + `LATERAL`)

**Commit target**: `feat(parser,binder): add ANY/ALL subqueries and LATERAL FROM/TVF binding`

1. **Parser (`src/parser/ast.hpp`, `parse_expr.cpp`, `parse_stmt.cpp`)**:
   - Add `ANY_SUBQUERY`, `ALL_SUBQUERY` to `ast::SubqueryKind` and `BinaryOp compare_op = BinaryOp::EQ` to `ast::SubqueryExpr`; parse all 6 comparison ops in `ParseSubLink`.
   - Add `bool is_lateral = false` to `ast::SubqueryTableExpr` and `ast::TableFuncExpr`; enable `sub.lateral` / `rf.lateral`.
2. **Binder (`src/binder/bound_expr.hpp`, `bound_stmt.hpp`, `binder_internal.hpp`, `bound_expr_visitor.hpp`, `bound_expr_utils.cpp`, `bind_expr.cpp`, `bind_select.cpp`, `binder.cpp`)**:
   - Mirror `ANY_SUBQUERY`, `ALL_SUBQUERY`, `compare_op` on `BoundSubqueryExpr` (including `Clone()` and `BoundExprEqualsImpl()`).
   - Add `is_lateral` & `lateral_outer_bindings` on `BoundSubqueryTableRef` / `BoundTableFuncRef` (including `CloneBoundTableRef` and `BoundTableRefEqualsImpl`).
   - Add depth-aware `VisitBoundSelectAtDepth` / `VisitBoundSelectAtDepthMut` (incrementing depth on `SUBQUERY` and `is_lateral` `SUBQUERY`/`TABLE_FUNC` table refs) and migrate all 6 callers.
   - Bind `ANY_SUBQUERY` / `ALL_SUBQUERY` with comparison coercion (`CommonSuperType` + `BoundCastExpr`).
   - Thread `lateral_ctx` (copying BOTH `.tables` and `.columns`) in `BindJoinTableExpr` / `BindTableExpr` / `BindSubqueryRelation` / `BindTableFuncExpr`; reject `RIGHT`/`FULL JOIN` refs from explicit `LATERAL` AND implicit-lateral TVFs (`42P01`); decrement `outer_depth >= 2` when redundant `LATERAL` has zero sibling refs.
   - Update `param_substitution.cpp` and `mdl_extractor.cpp`.
3. **Fallback Execution (`src/execution/exec_context.hpp`, `src/execution/expr/subquery_executor.cpp`)**:
   - Add `rhs_values` to `CachedSubqueryResult`; evaluate `test_expr` for `IN_SUBQUERY`, `ANY_SUBQUERY`, and `ALL_SUBQUERY` with exact 3VL (covering EPQ predicates and non-hoisted subqueries).
4. **Targeted verification**: `cmake --build build -j 4` (0 warnings) + `ctest --test-dir build -R "parser|binder|subquery|decorrelate" -j 4 --output-on-failure`.

---

## Pillar 2: Join Primitives (`IS NOT DISTINCT FROM`, `MARK`, `SINGLE`, `DependentJoin`)

**Commit target**: `feat(planner,execution): add IS NOT DISTINCT FROM hash keys, MARK/SINGLE joins, and PhysicalDependentJoin`

1. **Common & Planner IR (`src/common/type.hpp`, `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`)**:
   - Add `JoinType::MARK`, `JoinType::SINGLE`; `LogicalPlanKind::DEPENDENT_JOIN` (`LogicalDependentJoin`); `PhysicalPlanKind::DEPENDENT_JOIN` (`PhysicalDependentJoinNode`).
   - Add `explicit_bindings` to `LogicalCteScan`, `LogicalProjection`, `LogicalSubquery`, and `LogicalAggregate`.
   - Add `mark_binding`, `mark_col_name`, `mark_test_expr`, `mark_null_aware` to `LogicalJoin` (updating `JoinOutputSchema`/`JoinOutputBindings`) and `LogicalDependentJoin`.
   - Add `null_safe_keys`, `mark_test_expr`, `mark_null_aware`, `mark_uncorrelated_equi` to `PhysicalHashJoinNode`; pass explicit `out_schema` + `mark_test_expr`/`mark_null_aware` to `PhysicalNestedLoopJoinNode`.
   - Update `ForEachPhysicalNodeExpr`, `explain.cpp` (`CombineSchemasForExplain` + `DEPENDENT_JOIN` `is_subplan`), `cost_model.cpp` (all 4+2 switches + `IS_NOT_DISTINCT_FROM`), `physical_properties.cpp`, `param_substitution.cpp`, `mdl_extractor.cpp`, and all 8 optimizer passes' switches & safety barriers (`mark_test_expr` in `IndexSelection` & `ColumnPruning`, `MARK`/`SINGLE`/`DEPENDENT_JOIN` guards).
2. **Logical & Physical Lowering (`src/planner/logical_planner.cpp`, `src/planner/physical_planner.cpp`)**:
   - Lower `LATERAL` `BoundJoinRef` to `LogicalDependentJoin` in `BuildFromPlan`, incrementing `outer_depth` by `+1` for any `BoundOuterColRefExpr` inside `right` whose binding is NOT in `left->bindings`.
   - Add `outer_slot_stack` to `LowerContext` for `PhysicalDependentJoin::children[1]`, `PhysicalTableFuncNode::args`, and nested `BoundSubqueryExpr`s.
   - Update `LowerJoinNode`: extract `EQ` (`null_safe=false`) and `IS_NOT_DISTINCT_FROM` (`null_safe=true`), extract uncorrelated `MARK` single equi-key (`mark_uncorrelated_equi=true`), pin `build_is_left=false` for `SEMI`/`ANTI`/`MARK`/`SINGLE`, exclude `MARK`/`SINGLE`/`null_safe_keys` from `MergeJoin`.
3. **Execution Operators (`src/execution/operators/hash_join.cpp`, `nested_loop_join.cpp`, `hash_agg.cpp`, `dependent_join.cpp`, `analytics_operators.hpp`, `pipeline.cpp`, `CMakeLists.txt`)**:
   - Update `HashJoin` (in-memory + all 5 Grace Hash spill paths + `RowHasDisqualifiedNullKey`/`CompactBuildRowHasNullKey`) for `null_safe_keys`, `MARK` (`mark_uncorrelated_equi` + correlated 2VL/3VL), and `SINGLE` (`21000`).
   - Update `NestedLoopJoin` (including `right_count == 0` path) for `MARK` and `SINGLE`.
   - Fix `HashAggSink::Consume` to evaluate `agg->filter_expr` BEFORE `agg->args` on a sliced `SelectionVector` (fault/volatility safety for `D LEFT JOIN` empty groups!).
   - Implement streaming `DependentJoinOp` in `src/execution/operators/dependent_join.cpp` (`HAVE_MORE_OUTPUT`, `CheckCancelled()`, `Close()`, shallow-copied `cte_registry`/`work_table_registry`, all 6 `JoinType`s).
   - Wire `HashJoin` (`MARK`/`SINGLE`) and `PhysicalDependentJoinNode` (skipping auto-looping `ci == 1` in telemetry) in `pipeline.cpp`.
4. **Targeted verification**: `cmake --build build -j 4` (0 warnings) + `ctest --test-dir build -R "join|spill|cte|subquery|table_func|agg" -j 4 --output-on-failure`.

---

## Pillar 3: General Neumann-Kemper Subquery Decorrelation

**Commit target**: `feat(optimizer): implement Neumann-Kemper general subquery and LATERAL decorrelation`

1. **Rewrite `src/optimizer/subquery_decorrelate.cpp`**:
   - Phase A (`ExtractSubqueryExprs`):
     - Push `left`-only local `WHERE` conjuncts into `LogicalDependentJoin::children[0]` before unnesting.
     - Apply local non-subquery conjuncts first, then hoist subquery conjuncts left-to-right (wrapping each non-direct conjunct's `LogicalFilter` immediately).
     - Enforce `IsHoistSafe` across `CASE whens[1..]/thens/else`, `COALESCE[1..]`, `OR[1..]`, `AND[1..]` (checking `test_expr`, `SubqueryMayRaiseRuntimeError`, and `IsGuaranteedAtMostOneRow`).
   - Phase B (`UnnestDependentJoin`):
     - Case 0 (uncorrelated wrt `T1`): decrement `outer_depth >= 2` by 1, emit `LogicalJoin` (`SINGLE -> LEFT` when `<= 1` row).
     - Case 1 (fast path): unwrap `LogicalSubquery -> LogicalProjection` safely (never pulling constants above `LEFT`/`SINGLE`), decrement `outer_depth >= 2` by 1, emit single `LogicalJoin`.
     - Case 2 (general domain unnesting): `LogicalCteAnchor` (`__decorr_outer`) + `D = DISTINCT(corr_cols)` + `PushDependentJoin` across `Filter`, `Projection`, `Subquery`, `Aggregate` (with `D LEFT JOIN` + `__present` + `AND(__present IS NOT NULL, old_filter)` for empty `group_by`), `Distinct`, `Window` (syncing BOTH `LogicalWindow::partition_by` and `BoundWindowExpr::partition_by`), `Join`, `Union`, `SetOp`, constant `Limit` (unwrapping `StripProjection -> LogicalSort` -> `ROW_NUMBER()`, or typed empty `LogicalValues` for `k == 0`), `CteAnchor`/`CteScan`.
     - Wrap `INNER`/`LEFT`/`SINGLE` join-back with a binding-preserving `LogicalProjection` stripping `d_bindings`.
     - Clean fallback to `LogicalDependentJoin` for `LATERAL` TVFs / dynamic `LIMIT`/`OFFSET` / `RecursiveUnion` / `GROUPING SETS`.
2. **Targeted verification**: `cmake --build build -j 4` (0 warnings) + `ctest --test-dir build -R "decorrelate|subquery|optimizer|slt" -j 4 --output-on-failure`.

---

## Pillar 4: Tests, Independent `pro` Review & Final Verification

**Commit target**: `test(optimizer,execution): add Phase 3.3c decorrelation and LATERAL integration/E2E suites`

1. Add `tests/integration/p3_3c_decorrelation_lateral_test.cpp` (registered in `tests/CMakeLists.txt`).
2. Add `tests/e2e/test_p3_3c_decorrelation_lateral.py`.
3. Dispatch independent `pro`-model read-only reviewer over `<base>..HEAD`; fix all valid Critical/Important/Minor findings + add `ReviewFindingsRegressionSuite`.
4. Final verification gate: `cmake --build build -j 4` (0 warnings) + `ctest --test-dir build -LE e2e -j 4 --output-on-failure` + `ctest --test-dir build -L e2e --output-on-failure`.
