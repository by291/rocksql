# Phase 4.1b Implementation Plan: `LogicalProperties` Derivation Cache & CTE Stats/Constraint Propagation

- **Spec**: [2026-12-04-p4-1b-logical-properties-and-cte-propagation-design.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-12-04-p4-1b-logical-properties-and-cte-propagation-design.md)
- **Parent Roadmap**: [2026-12-03-optimizer-v2-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md)
- **Status**: Hardened (Passed Independent `pro` Builder Check — all C1–C6, I1–I6, M1–M6 resolved)
- **Branch**: `main` (local feature-grouped Conventional Commits only; never `git push`)

---

## Pillar 1: `LogicalProperties` Core Types & Memoized `LogicalPropertyDeriver`
1. **Create `src/optimizer/logical_properties.{hpp,cpp}`** and register `src/optimizer/logical_properties.cpp` in `CMakeLists.txt`:
   - Keep `logical_properties.hpp` lightweight (keep `selectivity_estimator.hpp` and `outer_join_simplify.hpp` private to `logical_properties.cpp`, M5).
   - Define `UniqueKey` (`columns`, `nulls_distinct`), `FunctionalDependency`, `LogicalProperties` (with `IsNonNull`, `IsConstant`, `HasUniqueKeySubsetOf`, `Closure`, `Determines`), `CteProducerProperties`, `CteLogicalPropertiesMap` (separate `cte_producers` and `work_table_producers`), and `LogicalPropertyDeriver` (with `cache_hits()` / `cache_misses()`).
   - Implement `NormalizeUniqueKeys` (output-scope filter, non-null promotion, strict/non-null constant column stripping triggering `max_one_row` without storing empty `UniqueKey{{}, false}` [M3], subsumption minimization, `kMaxUniqueKeys = 16`), `NormalizeFunctionalDeps` (`kMaxFunctionalDeps = 64`), `IsExactFdType` (excluding `FLOAT8`/`INTERVAL`/`JSONB` recursively [C4]), `IsPureLocalFdExpr` (rejecting `BoundOuterColRefExpr`, `BoundSubqueryExpr`, `VOLATILE` [C4]), and `IsNonNullExpr` (M6).
   - Implement exhaustive bottom-up derivation across all 26 `LogicalPlanKind`s (explicitly visiting all children including DML and `INLJ::children[1]` for full pre-warming [M5]):
     - `LEFT`/`RIGHT` composite keys propagating `nulls_distinct = K_L.nd || K_R.nd` (C1).
     - Exact 9-`JoinType` `known_empty` / `max_one_row` / `MARK` rules (I1), `MatchesAtMostOneRow` with subquery & outer-ref guards (I3), and `LEFT` `INLJ` non-null isolation + MVCC visibility check (I2).
     - `AGGREGATE` `empty_set_count` soundness for `ROLLUP`/`CUBE`/`GROUPING SETS` containing `()` (C2).
     - `WINDOW` `NTILE` non-null strictly conditional on `IsNonNullExpr(args[0])` (C3).
     - `INDEX_SCAN` multi-range common-prefix non-nulls, NULL-bound `known_empty`, and `snapshot_read_ts` guard (M2).
     - `SET_OP`/`LIMIT`/`DISTINCT`/`UNION` `max_one_row`, `known_empty`, and conservative branch stat merge (I4, M1).
     - Separate `cte_producers` / `work_table_producers` RAII scoping with `RemapPropertiesByPosition`, and strict separation between `TableStats::row_count == 0` and semantic `known_empty`.
2. **Verify & Commit**:
   - `cmake --build build -j 4` (0 warnings).
   - Commit: `feat(optimizer): add LogicalProperties and memoized LogicalPropertyDeriver`.

---

## Pillar 2: `OptimizerContext`, `CostModel`, `JoinOrder` & `IndexSelection` Integration
1. **Extend `src/optimizer/optimizer_context.hpp`**:
   - Forward-declare `LogicalPropertyDeriver`, `CteLogicalPropertiesMap`, `PhysicalCteStatsMap`.
   - Add non-owning optional pointers `cte_props`, `logical_props`, `physical_cte_stats` on `OptimizerContext` (outside `OptimizerConfig`).
2. **Integrate into `src/optimizer/cost_model.{hpp,cpp}`**:
   - Define `PhysicalCteStats` and `PhysicalCteStatsMap` (separate `cte_producers` / `work_table_producers`).
   - Add `CostModel::ResolveLogicalColumnStatMap(const LogicalPlanNode&, const OptimizerContext&)` (retaining legacy `(node, catalog)` wrapper) and migrate all internal `ResolveLogicalColumnStatMap(..., catalog)` call sites to pass `ctx` (I6).
   - Update `CostModel::EstimateLogicalPlan(node, ctx)`: when `ctx.logical_props == nullptr`, instantiate a local `LogicalPropertyDeriver`, **eagerly pre-warm `(void)local_deriver.Derive(node)`** (C6), and scope `cons_ctx.cte_props` / `rec_ctx.cte_props` on `CTE_ANCHOR` & `RECURSIVE_UNION` (C6); reuse cached `LogicalProperties` on `FILTER`/`JOIN`/`AGGREGATE`/`INLJ`/`DISTINCT`/`SET_OP`/`CTE_SCAN`/`WORK_TABLE_SCAN` (`rows * 0.1` scan cost) while preserving `GET`'s `enable_seqscan` penalty and all `CostParameters`.
   - Update `EstimatePhysicalNode(node, ctx)` and thread `const PhysicalCteStatsMap*` into **all 12** `ResolvePhysicalColumnSources` call sites, extending `PhysicalCteStatsMap` at `PhysicalPlanKind::CTE_ANCHOR` and inheriting anchor stats (clearing `pinned_constant`) at `PhysicalPlanKind::RECURSIVE_UNION` (C5).
3. **Integrate into `src/optimizer/join_order.cpp` & `src/optimizer/index_selection.cpp`**:
   - On `CTE_ANCHOR` and `RECURSIVE_UNION`, derive producer `LogicalProperties` strictly **after** optimizing `children[0]` and inserting any positional-restoration `LogicalProjection` (I6), then pass `scoped_cte_props` into `children[1]`.
   - Use a single local `LogicalPropertyDeriver` in `CollectInnerJoinRegion` (`join_order.cpp`) and `EstimateJoinBaselineForInlj` (`index_selection.cpp`).
   - In `OptimizeInnerJoinRegion` (`join_order.cpp:588-591`), pass `fresh_ctx` (`logical_props = nullptr`, preserving `ctx.cte_props`) to `ResolveLogicalColumnStatMap` after `intra_leaf_preds` mutation (I6).
4. **Verify & Commit**:
   - `cmake --build build -j 4` (0 warnings) + targeted optimizer/cost/join/index/cte/decorrelation CTest run.
   - Commit: `feat(optimizer): integrate LogicalProperties caching and CTE stats propagation into CostModel, JoinOrder, and IndexSelection`.

---

## Pillar 3: `PhysicalPlanner` Pre-Warming, Row Parity & Physical CTE Stats Propagation
1. **Update `src/planner/physical_planner.cpp`**:
   - At `CreatePhysicalPlan(root, ctx)` entry, construct one `LogicalPropertyDeriver root_deriver(ctx.catalog, ctx.snapshot_read_ts, ctx.cte_props)`, eagerly pre-warm `(void)root_deriver.Derive(root)`, and attach `lctx.opt_ctx.logical_props = &root_deriver`.
   - Maintain scoped `CteLogicalPropertiesMap` and `PhysicalCteStatsMap` on `LowerContext` across `CTE_ANCHOR` and `RECURSIVE_UNION`.
   - Align `phys->estimated_rows` with `root_deriver.Derive(logical).estimated_rows` for 1:1 lowered `PhysicalDistinctNode` (already-unique / `known_empty`), `PhysicalHashAggNode`, `PhysicalSetOpNode`, and `PhysicalRecursiveUnionNode` (`known_empty`) to prevent logical/physical Build/Probe drift (I5).
   - In `CompileSubqueryPhysicalPlan`, reset `sub_ctx.stats = nullptr` AND `sub_ctx.logical_props = nullptr` while preserving `sub_ctx.cte_props` and `sub_ctx.physical_cte_stats`.
   - Update `LowerJoinNode` to call `CostModel::ResolveLogicalColumnStatMap(*join.children[i], lctx.opt_ctx)` (I6).
2. **Verify & Commit**:
   - `cmake --build build -j 4` (0 warnings) + targeted planner/cte/decorrelation/merge_join/stats_cost CTest run.
   - Commit: `feat(planner): propagate logical and physical CTE properties in PhysicalPlanner`.

---

## Pillar 4: Unit & Integration Tests, Independent Review, Docs & Full Gate
1. **Add Test Suites** (register in `CMakeLists.txt`):
   - `tests/unit/logical_properties_test.cpp` (all 26 `LogicalPlanKind`s, C1–C6, I1–I6, M1–M6 edge cases, O(N) cache-hit counters, statistical-0 vs `known_empty`).
   - `tests/integration/cte_stats_propagation_test.cpp` (large/small materialized CTE Build/Probe & INLJ switching, decorrelated `__decorr_outer` CTEs, `PhysicalHashJoin` above `PhysicalCteAnchor`, nested subquery CTE inheritance, recursive CTE & `UNION`/`INTERSECT` parity).
   - Commit: `test(optimizer,planner): add unit and integration suites for LogicalProperties and CTE stats propagation`.
2. **Independent `pro`-Model Whole-Branch Code Review**:
   - Review full `<base>..HEAD` diff; fix all valid Critical/Important/Minor findings and add `ReviewFindingsRegressionSuite`.
   - Commit: `fix(optimizer,planner): address Phase 4.1b review findings and add regression tests`.
3. **Sync Documentation**:
   - Mark Phase 4.1b `[x]` in `docs/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md` and document `LogicalProperties` / CTE propagation invariants in `src/optimizer/AGENTS.md`.
   - Commit: `docs(optimizer,roadmap): mark Phase 4.1b complete and document LogicalProperties invariants`.
4. **Final Verification Gate**:
   - `cmake --build build -j 4` (0 warnings under `-Wall -Wextra -Wpedantic`)
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (100% pass)
   - `ctest --test-dir build -L e2e --output-on-failure` (100% pass)
