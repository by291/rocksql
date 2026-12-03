# Phase 4.1a Implementation Plan: `OptimizerContext`, `CostParameters`, Planner GUCs & Bounded Rewrite Loop

- **Spec**: [2026-12-03-p4-1a-optimizer-context-and-rewrite-loop-design.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-12-03-p4-1a-optimizer-context-and-rewrite-loop-design.md)
- **Parent Roadmap**: [2026-12-03-optimizer-v2-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md)
- **Status**: Hardened (Passed Independent `pro` Builder Check — all C1–C2, I1–I7, M1–M4 resolved)
- **Branch**: `main` (local feature-grouped Conventional Commits only; never `git push`)

---

## Pillar 1: `OptimizerContext`, `CostParameters` & Context-Aware `CostModel`
1. **Create `src/optimizer/optimizer_context.hpp`**:
   - Define `CostParameters` (plus `kDefaultCostParameters`), `OptimizerToggles`, `OptimizerConfig`, `OptimizerStats`, and `OptimizerContext` with minimal includes (`<cstdint>`, `<limits>`, `"common/config.hpp"`, forward-declared `class Catalog;`).
   - Keep every default coefficient bit-identical to pre-4.1a literals.
2. **Thread `CostParameters` / `OptimizerContext` through `CostModel` & `selectivity_estimator`**:
   - `src/optimizer/cost_model.{hpp,cpp}`:
     - Keep `kInljProbeSetupCost = kDefaultCostParameters.inlj_probe_setup_cost` (M1).
     - Add `const CostParameters& params = kDefaultCostParameters` parameter to `EstimateSeqScanCost`, `EstimateIndexScanCost`, `EstimateInljCost`, `EstimateJoinStep`, `EstimateLogicalJoinStep`, `EstimateSortCost`, `EstimateTopNHeapCost`, `EstimateMergeJoinCost`.
     - Add `EstimateLogicalPlan(node, const OptimizerContext& ctx)` and `EstimatePhysicalNode(node, const OptimizerContext& ctx)` while retaining `(node, const Catalog*)` forwarding wrappers.
     - Parameterize `PhysicalPlanKind::HASH_JOIN` inline coefficients (`cost_model.cpp:1156-1162`) and `INDEX_SCAN` startup `index_seek_cost` (`cost_model.cpp:550-551, 971-972`) (I3).
   - `src/optimizer/selectivity_estimator.{hpp,cpp}`:
     - Thread `const CostParameters& params` into `EstimateJoinStepT`, `EstimateJoinStepPhysical`, and `EstimateJoinStepLogical`.
3. **Verify & Commit**:
   - `cmake --build build -j 4` (0 warnings) + `ctest --test-dir build -R "cost_model|optimizer|join_order|index_selection" -j 4 --output-on-failure`.
   - Commit: `feat(optimizer): introduce OptimizerContext, CostParameters, and context-aware CostModel`.

---

## Pillar 2: Bounded Fixed-Point Rewrite Group, Full Idempotency & Context-Aware CBO Passes
1. **Guarantee Rewrite Loop Idempotency (`src/optimizer/equivalence_class.cpp`, `src/optimizer/predicate_pushdown.cpp`) (C1)**:
   - Implement `SubtreeAlreadyGuaranteesColEqConst` descending transparently through `FILTER`, `JOIN` (`INNER`/`CROSS` + preserved outer/semi/anti sides), `SORT`, `DISTINCT`, `CTE_ANCHOR::children[1]`, `SUBQUERY` (positional binding map), `WINDOW`, and `PROJECTION` (inverting pass-through refs, matching constant projections, and checking folded expression equality in child subtree).
   - Deduplicate structurally equal (`BoundExprEquals`) non-volatile AND-conjuncts when merging filters in `predicate_pushdown.cpp` (`WrapWithFilterIfNonEmpty` / `FILTER` merge) and `equivalence_class.cpp` (`AttachAndPushDerivedFilters` / leaf filter merge).
2. **Upgrade `Optimizer::Optimize` (`src/optimizer/optimizer.{hpp,cpp}`, `src/optimizer/optimizer_internal.hpp`) (I2)**:
   - Add `Optimizer::Optimize(std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx)` (retaining legacy `(plan, catalog, snapshot_read_ts)` wrapper).
   - Implement exhaustive canonical `PlanRewriteSignature` reusing `ForEachLogicalNodeExpr` + full `LogicalType` hashing + exhaustive `switch (node.kind)` for non-expr node fields.
   - Structure 4 stages: Stage 1 (`constant_folding -> subquery_decorrelation`), Stage 2 (bounded fixed-point loop `outer_join_simplification -> predicate_pushdown -> equivalence_classes -> constant_folding` up to `clamp(max_rewrite_iterations, 1, 16)` updating `ctx.stats`), Stage 3 (`join_reordering(ctx) -> index_selection(ctx)`), Stage 4 (`column_pruning`).
3. **Wire `OptimizerContext` & Toggle-Aware Pricing into `join_order.cpp` and `index_selection.cpp` (I1, I4)**:
   - `src/optimizer/join_order.cpp`: accept `const OptimizerContext& ctx`, apply toggle-aware baseline join/scan pricing in `EvaluateJoinSplit`, pass `ctx.config.cost`, and gate INLJ preview on `enable_inlj && enable_nestloop && enable_indexscan`.
   - `src/optimizer/index_selection.cpp`: accept `const OptimizerContext& ctx`, enforce `enable_indexscan` (overriding CBO, RBO fallback, and single-row PK fast-path), apply `+cost.disable_cost` to `SeqScan` when `!enable_seqscan`, compute toggle-aware INLJ baseline cost when `!enable_hashjoin`, gate INLJ on `enable_inlj && enable_nestloop && enable_indexscan`, and add `const CostParameters& cost_params = kDefaultCostParameters` to `BuildIndexCandidateForOrder` (I4).
4. **Verify & Commit**:
   - `cmake --build build -j 4` (0 warnings) + `ctest --test-dir build -R "optimizer|equiv|outer_join|decorrelat|pushdown|join_order|index_selection|pruning" -j 4 --output-on-failure`.
   - Commit: `feat(optimizer): add bounded fixed-point rewrite loop and context-aware join/index selection`.

---

## Pillar 3: `Planner::CreatePhysicalPlan` Toggle Enforcement, Session GUCs & Plan Cache
1. **Wire `OptimizerContext` through `Planner` (`src/planner/planner.hpp`, `src/planner/physical_planner.cpp`) (C2, I3, I4, I5)**:
   - Add `Planner::OptimizeLogicalPlan(plan, const OptimizerContext& ctx)` and `Planner::CreatePhysicalPlan(logical, const OptimizerContext& ctx)` (retaining legacy `(catalog, snapshot_read_ts)` wrappers).
   - Store `OptimizerContext opt_ctx` on `LowerContext`; forward a copy with `stats = nullptr` into `CompileSubqueryPhysicalPlan` so nested expression subqueries inherit outer toggles & cost weights cleanly.
   - `LowerGetLeaf`: enforce `enable_indexscan`, apply `+disable_cost` to `SeqScan` when `!enable_seqscan`, gate the `ORDER BY pk` fast-path (`physical_planner.cpp:592`) on `(enable_seqscan || !enable_indexscan)` (I5), and pass `lctx.opt_ctx.config.cost` to `BuildIndexCandidateForOrder` (I4).
   - `LowerJoinNode` (C2): hoist `combined_stat_map`, `effective_join_cost`, and `hash_eff_cost` out of `if (merge_eligible)`; skip MergeJoin ordered-child probing when `!enable_mergejoin && (enable_hashjoin || enable_nestloop)`; add `PhysicalNestedLoopJoinNode` (with original full `join.condition` & `join.mark_test_expr`) as Candidate 3 when `!enable_hashjoin`; select global minimum penalized cost across eligible candidates without early return.
   - Update INLJ inner scan cost/startup (`physical_planner.cpp:1778-1782`, I3) and `WINDOW` synthetic sort annotation (`physical_planner.cpp:1949-1953`, I4) to use `lctx.opt_ctx.config.cost`.
   - Gate `AttachRuntimeFiltersRec` on `opt_ctx.config.toggles.enable_runtime_filter`.
2. **Single-Source-of-Truth `SessionGucs`, New GUCs & Plan Cache (`src/server/session*.{hpp,cpp}`) (I6, I7)**:
   - Embed `OptimizerConfig optimizer;` inside `Session::SessionGucs` (unifying `work_mem_bytes`, `max_parallel_workers`, and `enable_runtime_filter` across `session.hpp`, `session.cpp`, `session_guc.cpp`, `session_ddl.cpp`, `session_streaming.cpp`, `session_alter_table.cpp`).
   - Implement transactional `SET [SESSION|LOCAL]`, `SHOW`, `RESET [ALL]` for `enable_seqscan`, `enable_indexscan`, `enable_hashjoin`, `enable_mergejoin`, `enable_nestloop`, `enable_inlj`, `seq_page_cost`, `random_page_cost` using hardened `ParsePgDoubleGuc` (trim whitespace, single leading `+`, reject `0x`/`NaN`/`Inf`/negative/`>1e9`, normalize `-0.0` -> `0.0`, `22023`, I6).
   - Add `Session::BuildOptimizerContext(catalog, snapshot_read_ts) const` and thread `OptimizerContext` through `session_detail::BuildPhysicalPlan` and all callers in `session.cpp` / `session_ddl.cpp`.
   - Record & validate `OptimizerConfig` in `CachedGenericPlan` and `PlanCacheState` (including full reset of `tracked_optimizer_config` on invalidation, I7).
3. **Verify & Commit**:
   - `cmake --build build -j 4` (0 warnings) + `ctest --test-dir build -R "plan_cache|session|guc|parallel_runtime_filter|merge|topn|property" -j 4 --output-on-failure`.
   - Commit: `feat(planner,server): wire OptimizerContext, planner GUCs, join/scan toggles, and plan cache invalidation`.

---

## Pillar 4: Unit, Integration & E2E Tests, Independent `pro` Review & Final Gate
1. Add unit test `tests/unit/optimizer_context_rewrite_loop_test.cpp` (register in `CMakeLists.txt`) covering all Spec §5 unit scenarios including C1/C2/I1/I3/I5 regressions.
2. Add integration test `tests/integration/optimizer_guc_test.cpp` (register in `CMakeLists.txt`) covering transactional GUC lifecycle, `ParsePgDoubleGuc` edge cases (I6), nested subquery inheritance, `EXPLAIN` plan switching, and Plan Cache invalidation (I7/M3).
3. Add live TCP wire E2E test `tests/e2e/test_optimizer_gucs.py`.
4. Dispatch an independent `pro`-model whole-branch code reviewer over `<base>..HEAD`; fix all valid findings and add `ReviewFindingsRegressionSuite`.
5. Update roadmap ledger (`docs/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`) and `src/optimizer/AGENTS.md`.
6. Run final verification gate: `cmake --build build -j 4` (0 warnings) + `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (100%) + `ctest --test-dir build -L e2e --output-on-failure` (100%).
