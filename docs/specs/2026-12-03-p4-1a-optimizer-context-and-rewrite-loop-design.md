# Phase 4.1a Design Spec: `OptimizerContext`, `CostParameters`, Planner GUCs & Bounded Rewrite Loop

- **Date**: 2026-12-03
- **Parent Roadmap**: [2026-12-03-optimizer-v2-roadmap-and-refactoring.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md) (Phase 4.1a — resolves **B1** and **B4-a**)
- **Status**: Hardened (Passed Independent `pro` Builder Check — all C1–C2, I1–I7, M1–M4 resolved)

---

## 1. Motivation & Goals

RockSQL's current optimizer pipeline ([optimizer.cpp](file:///Users/by291/devel/cpp/rocksql/src/optimizer/optimizer.cpp)) has two foundational limitations that block Optimizer v2 milestones (4.1b–4.5b):

1. **No Unified Optimizer Context or Configurable Planner Knobs (B1 / B4-a)**:
   - Every optimizer and planner entrypoint passes bare `(const Catalog* catalog, uint64_t snapshot_read_ts)` with no carrier for `work_mem`, `max_parallel_workers_per_gather`, `enable_runtime_filter`, cost weights, or operator toggles.
   - Cost coefficients are hardcoded literals scattered across `cost_model.cpp`, `selectivity_estimator.cpp`, and `physical_planner.cpp`.
   - Sessions have no PostgreSQL-standard planner toggles (`enable_seqscan`, `enable_indexscan`, `enable_hashjoin`, `enable_mergejoin`, `enable_nestloop`, `enable_inlj`) or cost weights (`seq_page_cost`, `random_page_cost`) for production tuning, A/B diagnosis, or deterministic plan testing.
   - `PreparedStatement` Generic Plan Cache fingerprinting does not track optimizer configuration changes.
2. **Rigid Single-Pass Logical Pipeline (Phase Ordering Problem, B1)**:
   - `kOptimizerPipeline` executes passes strictly once (`constant_folding -> subquery_decorrelation -> outer_join_simplification -> predicate_pushdown -> equivalence_classes -> join_reordering -> index_selection -> column_pruning`).
   - Cross-pass opportunities unlocked after `predicate_pushdown` or `equivalence_classes` are missed (e.g., a null-rejecting predicate pushed down past an outer projection/join/derived table or derived via `EquivalenceClass` onto a nested `LEFT JOIN` is never seen by `outer_join_simplification`).

### Goals of Phase 4.1a
1. Introduce lightweight, acyclic `src/optimizer/optimizer_context.hpp` housing `CostParameters`, `OptimizerToggles`, `OptimizerConfig`, `OptimizerStats`, and `OptimizerContext`.
2. Wire `OptimizerContext` uniformly through `Session` -> `BuildPhysicalPlan` -> `Planner::OptimizeLogicalPlan` -> `Optimizer::Optimize` -> all CBO passes (`join_order`, `index_selection`, `cost_model`) -> `Planner::CreatePhysicalPlan` -> nested `CompileSubqueryPhysicalPlan`, while preserving 100% backward-compatible forwarding overloads for existing C++ tests.
3. Expose transactional PostgreSQL-compatible optimizer GUCs (`SET [SESSION|LOCAL]`, `SHOW`, `RESET [ALL]`, savepoint/rollback safe) and include `OptimizerConfig` in `PreparedStatement` Plan Cache invalidation fingerprints.
4. Upgrade `Optimizer::Optimize` from a flat 1-shot 8-pass array into a **4-Stage Orchestrator** with a **Bounded Fixed-Point Rewrite Group** (`outer_join_simplification -> predicate_pushdown -> equivalence_classes -> constant_folding`) guarded by an exhaustive canonical `PlanRewriteSignature` and `max_rewrite_iterations`, with full idempotency guarantees across `equivalence_class.cpp` and `predicate_pushdown.cpp`.

### Non-Goals (Deferred to Later Sub-Phases)
- `LogicalProperties` caching & CTE stat propagation (Phase 4.1b).
- Cross-`Aggregate` / `UNION` predicate pushdown, constraint-based Join/Distinct elimination (Phase 4.2a/b).
- Multi-column stats, row-width/Spill/DOP cost formulas, and calibrating secondary auxiliary operator weights (`VALUES`/`FILTER`/`PROJECTION`/`HASH_AGG`/`WINDOW`/`LOCK_ROWS`/`DML`) (Phase 4.3a/b — Phase 4.1a carries `work_mem_bytes` and `max_parallel_workers` into `OptimizerConfig` while preserving exact pre-4.1a default cost outputs).
- `DPhyp` and extracting `PhysicalOptimizer` out of `physical_planner.cpp` (Phase 4.4a/b).

---

## 2. Architecture & Data Structures

### 2.1 `src/optimizer/optimizer_context.hpp` (Header-Only, Minimal Includes)

To strictly preserve acyclic layering (`common -> ... -> planner <-> optimizer -> execution -> server`) and avoid circular includes across `session.hpp`, `planner.hpp`, `cost_model.hpp`, and `optimizer.hpp`, `optimizer_context.hpp` includes ONLY `<cstdint>`, `<limits>`, `"common/config.hpp"`, and forward-declares `class Catalog;`.

```cpp
namespace rocksql {

class Catalog;

// Valid GUC bounds for floating-point cost weights (`seq_page_cost`,
// `random_page_cost`): finite values in `[0.0, 1.0e9]`.
inline constexpr double kMaxCostParamValue = 1.0e9;

// Default and hard upper bounds on Stage 2 fixed-point rewrite loop iterations.
inline constexpr uint32_t kDefaultMaxRewriteIterations = 4;
inline constexpr uint32_t kMaxRewriteIterationsLimit = 16;

// Calibrated operator cost weights.
// INVARIANT: Default field values MUST match RockSQL's exact pre-4.1a
// `CostModel` coefficients so default plans and unit tests exhibit zero drift.
struct CostParameters {
  // User-tunable PG-compatible I/O weights:
  double seq_page_cost = 1.0;       // SeqScan per-row cost
  double random_page_cost = 4.0;    // Non-covering secondary IndexScan / INLJ row cost

  // Calibrated internal operator coefficients:
  double index_covering_row_cost = 1.2;  // PK & covering secondary IndexScan / INLJ row cost
  double index_seek_cost = 2.0;          // Per-range seek overhead & IndexScan startup cost
  double inlj_probe_setup_cost = 10.0;   // Per-probe INLJ seek setup overhead
  double inlj_residual_row_cost = 0.5;   // Per-inner-row INLJ residual filter penalty
  double hash_build_row_cost = 1.5;
  double hash_probe_row_cost = 1.0;
  double join_output_row_cost = 0.2;
  double nlj_pair_cost = 0.5;
  double merge_join_input_row_cost = 0.6;
  double merge_join_output_row_cost = 0.25;
  double sort_comparison_cost = 0.5;
  double topn_heap_comparison_cost = 0.35;

  // PostgreSQL-style soft penalty added to disabled operators so queries still
  // succeed when no alternative operator is legal (e.g. `enable_seqscan = off`
  // on an unindexed table, or all join operators disabled simultaneously).
  double disable_cost = 1.0e10;

  bool operator==(const CostParameters&) const = default;
};

inline constexpr CostParameters kDefaultCostParameters{};

// Boolean planner toggles (PostgreSQL-compatible names + RockSQL INLJ / RF).
struct OptimizerToggles {
  bool enable_seqscan = true;
  bool enable_indexscan = true;
  bool enable_hashjoin = true;
  bool enable_mergejoin = true;
  bool enable_nestloop = true;
  bool enable_inlj = true;
  bool enable_runtime_filter = true;

  bool operator==(const OptimizerToggles&) const = default;
};

// Immutable per-statement optimizer configuration snapshot (value-comparable
// for `PreparedStatement` Generic Plan Cache invalidation).
struct OptimizerConfig {
  OptimizerToggles toggles;
  CostParameters cost;
  uint64_t work_mem_bytes = kDefaultWorkMemBytes;
  uint32_t max_parallel_workers = kDefaultMaxParallelWorkersPerGather;
  uint32_t max_rewrite_iterations = kDefaultMaxRewriteIterations;

  bool operator==(const OptimizerConfig&) const = default;
};

// Optional lightweight diagnostics populated by `Optimizer::Optimize` when
// `OptimizerContext::stats != nullptr` (used by unit tests & future EXPLAIN).
struct OptimizerStats {
  uint32_t rewrite_iterations = 0;
  bool rewrite_converged = true;
};

// Authoritative context passed to all optimizer passes, CostModel, and
// physical lowering (`Planner::CreatePhysicalPlan`).
struct OptimizerContext {
  const Catalog* catalog = nullptr;
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
  OptimizerConfig config;
  OptimizerStats* stats = nullptr;  // Optional non-owning observer.
};

}  // namespace rocksql
```

### 2.2 Toggle Semantics & Soft `disable_cost` Contract

A critical PostgreSQL invariant is that **disabling planner options MUST NEVER cause a valid SQL query to fail** when no alternative physical strategy exists (e.g., `SET enable_seqscan = off` on an unindexed table, or `SET enable_hashjoin = off; SET enable_mergejoin = off; SET enable_nestloop = off` on a join).

| Toggle | Default | Behavior when `false` | Fallback / Safety Guarantee |
| :--- | :---: | :--- | :--- |
| `enable_seqscan` | `true` | Adds `+cost.disable_cost` to `SeqScan` effective cost in `index_selection.cpp`, `EstimateLogicalPlan(..., ctx)` (for `GET` baseline comparisons in `join_order`/`index_selection`), and `LowerGetLeaf` (`physical_planner.cpp`). In `LowerGetLeaf`, the `ORDER BY pk` fast-path (`physical_planner.cpp:592`) is bypassed whenever `!enable_seqscan && enable_indexscan` so PK `IndexScan` competes and beats `SeqScan + disable_cost` (**I5**). | Unindexed tables or unordered/unfiltered `SELECT * FROM t` still execute safely via `SeqScan`. |
| `enable_indexscan` | `true` | Disables `IndexScan` selection in `index_selection.cpp` (overriding CBO, RBO fallback, and single-row PK fast-path) AND disables ordered `IndexScan` synthesis in `LowerGetLeaf` (`physical_planner.cpp`). Also disables `INLJ` (since INLJ requires an inner `IndexScan`). | Always falls back to `SeqScan` (+ `Sort`/`TopN` if ordered). Even if `enable_seqscan == false` simultaneously, `SeqScan` remains the valid fallback. |
| `enable_hashjoin` | `true` | Adds `+cost.disable_cost` to `HashJoin` effective cost in `LowerJoinNode` AND in toggle-aware join pricing inside `join_order.cpp` / `index_selection.cpp` (`EstimateLogicalPlan` / `EvaluateJoinSplit`, **I1**), and enables `PhysicalNestedLoopJoinNode` as Candidate 3 in `LowerJoinNode` (**C2**). | If `merge_eligible && enable_mergejoin`, `MergeJoin` beats `HashJoin + disable_cost` (or competes cleanly with `NLJ` on tiny tables). If `MergeJoin` is ineligible (`MARK`/`SINGLE`/`IS NOT DISTINCT FROM`/volatile) or `!enable_mergejoin`, `NestedLoopJoin` (or `INLJ` when applicable) beats `HashJoin + disable_cost`. If all three join toggles are `false`, all receive `+disable_cost` and lowest base cost wins. |
| `enable_mergejoin` | `true` | Adds `+cost.disable_cost` to `MergeJoin` effective cost in `LowerJoinNode` (and skips probing ordered child plans for MergeJoin whenever `!enable_mergejoin && (enable_hashjoin || enable_nestloop)`, conserving `merge_explore_budget`). | Falls back to `HashJoin` or `NestedLoopJoin`. |
| `enable_nestloop` | `true` | Disables `INLJ` (both preview in `join_order.cpp` and rewrite in `index_selection.cpp`) and adds `+cost.disable_cost` to `NestedLoopJoin` in `LowerJoinNode` Candidate 3 competition. | Pure non-equi / `CROSS` joins (`logical_left_keys.empty()`) still execute via `PhysicalNestedLoopJoinNode` as the sole legal physical operator. |
| `enable_inlj` | `true` | Disables `INLJ` preview in `join_order.cpp` and `INLJ` rewrite in `index_selection.cpp`. (INLJ is enabled iff `enable_inlj && enable_nestloop && enable_indexscan`.) | Falls back to `HashJoin` / `MergeJoin` / `NestedLoopJoin`. |
| `enable_runtime_filter` | `true` | Single source of truth inside `SessionGucs::optimizer.toggles.enable_runtime_filter` (**I7**). `AttachRuntimeFiltersRec` in `physical_planner.cpp` skips attaching `rf_builds`/`rf_probes` when `false` (so `EXPLAIN` cleanly omits `rf_build=`/`rf=`), while execution-time checks in `seq_scan`/`index_scan`/`hash_join` remain intact as defense-in-depth. | Identical query results with zero RF overhead. |

#### Hardened `LowerJoinNode` 3-Way Candidate Selection (**C2**)
To eliminate premature return of a disabled `MergeJoin` and ensure `hash_eff_cost` is always available even when `!merge_eligible`:
1. Move `combined_stat_map`, `effective_join_cost(...)`, `hash_est`, and `hash_eff_cost` **OUT of `if (merge_eligible)`** so they are computed unconditionally for all equi-joins:
   - `const double hash_penalty = toggles.enable_hashjoin ? 0.0 : cost.disable_cost;`
   - `const double hash_eff_cost = effective_join_cost(hash_est, /*satisfies=*/false) + hash_penalty;`
2. **Candidate 1 (`MergeJoin`)**:
   - Evaluate when `merge_eligible` AND `(toggles.enable_mergejoin || (!toggles.enable_hashjoin && !toggles.enable_nestloop))` (avoiding wasted ordered child probing when MergeJoin is disabled while an enabled alternative exists).
   - `const double merge_penalty = toggles.enable_mergejoin ? 0.0 : cost.disable_cost;`
   - `merge_eff_cost = effective_join_cost(mj_est, mj_satisfies) + merge_penalty;`
   - **Do NOT return `MergeJoin` early**; record `(merge_eff_cost, merge_plan_spec)` for global comparison.
3. **Candidate 3 (`NestedLoopJoin` fallback — ONLY when `!toggles.enable_hashjoin`)**:
   - When `toggles.enable_hashjoin == true` (the default), `NestedLoopJoin` is NOT evaluated for equi-joins, preserving 100% backward compatibility on tiny-table equi-join tests.
   - When `!toggles.enable_hashjoin`, price `nlj_est = CostModel::EstimateLogicalJoinStep(join.join_type, l_base_est, r_base_est, join.condition.get(), combined_stat_map, /*is_hash_join=*/false, cost)`:
     - `const double nlj_penalty = toggles.enable_nestloop ? 0.0 : cost.disable_cost;`
     - `nlj_eff_cost = effective_join_cost(nlj_est, /*satisfies=*/false) + nlj_penalty;`
   - When Candidate 3 wins, construct `PhysicalNestedLoopJoinNode` using the **original full `join.condition`** (NOT `logical_residual`!), original `join.mark_test_expr`, and `join.mark_null_aware`, resolved against `combined_slots` (verified: `NestedLoopProbeOp` / `NestedLoopProbeSink` / `NestedLoopUnmatchedSource` support all 8 `JoinType`s including `MARK` and `SINGLE`).
4. **Global Winner Selection**:
   - Compare eligible `{MergeJoin, HashJoin, NestedLoopJoin}` strictly by penalized effective cost:
     - When `enable_hashjoin == true`: `MergeJoin` wins iff `merge_eff_cost < hash_eff_cost` (strict `<` tie-breaks toward `HashJoin`, exact pre-4.1a behavior).
     - When `enable_hashjoin == false`: pick minimum among `{MergeJoin (if evaluated), NestedLoopJoin, HashJoin}` with deterministic tie-break `MergeJoin < NestedLoopJoin < HashJoin`. Materialize only the winning candidate (`MergeJoin` wraps child sorts only if it wins).

#### Toggle-Aware Baseline Pricing in `join_order.cpp` & `index_selection.cpp` (**I1**)
- `EstimateLogicalPlan(node, ctx)` and `EvaluateJoinSplit(..., ctx)` apply toggle-aware costing:
  - For `LogicalPlanKind::GET`: add `+cost.disable_cost` to `cost` when `!toggles.enable_seqscan` (used only in plan-selection comparisons, NOT corrupting unpenalized `EXPLAIN` output unless desired — wait: keeping `AnnotateNodeCost` clean on emitted physical nodes while adding `disable_cost` strictly during candidate comparison in `index_selection.cpp`, `join_order.cpp`, `LowerGetLeaf`, and `LowerJoinNode` keeps `EXPLAIN` costs readable AND prevents `1e10` pollution in `PlanCacheState::avg_custom_cost`!).
  - Wait — verify that! In `join_order.cpp` (`EvaluateJoinSplit`) and `index_selection.cpp` (`SelectIndexesInSubtree` INLJ baseline):
    - When pricing an equi-join split or INLJ baseline under `!toggles.enable_hashjoin`:
      - Compute enabled alternative baseline join cost: if `toggles.enable_mergejoin`, estimate `MergeJoin` (with sort if unordered) vs `HashJoin + disable_cost` vs `NLJ (+ disable_cost if !enable_nestloop)`; if `!toggles.enable_mergejoin`, baseline is `min(HashJoin + disable_cost, NLJ + (enable_nestloop ? 0 : disable_cost))`.
      - Thus under `SET enable_hashjoin = off; SET enable_mergejoin = off;` on a medium PK join, `INLJ` (`~56,000`) compares against enabled `NLJ` (`~12,500,000`), NOT disabled `HashJoin` (`~22,500`), so `INLJ` is accurately selected!

#### Complete `CostParameters` Plumbing (**I3**, **I4**, **M1**)
Every cost formula in `cost_model.cpp`, `selectivity_estimator.cpp`, `index_selection.cpp`, and `physical_planner.cpp` uses `CostParameters`:
- `CostModel::kInljProbeSetupCost = kDefaultCostParameters.inlj_probe_setup_cost` (kept for backward API compatibility, **M1**).
- `EstimateSeqScanCost(table_rows, params)`: `max(0.0, table_rows) * params.seq_page_cost`
- `EstimateIndexScanCost(est_rows, no_extra_lookup, range_count, params)`: `clamped * (no_extra_lookup ? params.index_covering_row_cost : params.random_page_cost) + params.index_seek_cost * seeks`
- **All 3 `INDEX_SCAN` startup sites** (`cost_model.cpp:550-551`, `cost_model.cpp:971-972`, `physical_planner.cpp:1778-1782`): use `params.index_seek_cost * max(1, ranges.size())` and pass `params` to `EstimateIndexScanCost` (**I3**).
- `EstimateInljCost(..., params)`: uses `params.index_covering_row_cost`, `params.random_page_cost`, `params.inlj_residual_row_cost`, `params.inlj_probe_setup_cost`, `params.join_output_row_cost`.
- `EstimateJoinStepT(..., params)`: HashJoin uses `params.hash_build_row_cost`, `params.hash_probe_row_cost`, `params.join_output_row_cost`; NLJ uses `params.nlj_pair_cost`.
- **`EstimatePhysicalNode` for `PhysicalPlanKind::HASH_JOIN`** (`cost_model.cpp:1156-1162`): replace inline `1.5`, `1.0`, `0.2` with `params.hash_build_row_cost`, `params.hash_probe_row_cost`, `params.join_output_row_cost` (**I3**).
- `EstimateMergeJoinCost(..., params)`: uses `params.merge_join_input_row_cost`, `params.merge_join_output_row_cost`.
- `EstimateSortCost(..., params)` & `EstimateTopNHeapCost(..., params)`: use `params.sort_comparison_cost` & `params.topn_heap_comparison_cost`.
- `BuildIndexCandidateForOrder(..., const CostParameters& cost_params = kDefaultCostParameters)` (`optimizer.hpp`, `index_selection.cpp`, `physical_planner.cpp:619-621`): threads `lctx.opt_ctx.config.cost` into `EvaluateSingleRangeCandidate` / `EvaluateMultiRangeCandidate` (**I4**).
- `physical_planner.cpp:1949-1953` (`WINDOW`'s synthetic `PhysicalSortNode`): use `AnnotateNodeCost(sort_node.get(), lctx)` so it receives `lctx.opt_ctx` (**I4**).

---

## 3. 4-Stage Optimizer Pipeline & Bounded Fixed-Point Rewrite Group

### 3.1 Pipeline Structure (`src/optimizer/optimizer.cpp`)

`Optimizer::Optimize(std::unique_ptr<LogicalPlanNode> plan, const OptimizerContext& ctx)` orchestrates 4 explicit stages:

1. **Stage 1 — Pre-Rewrite Normalization & Decorrelation (Single Pass)**:
   - `constant_folding`: bottom-up constant folding, 3VL simplification, `WHERE FALSE` pruning (before decorrelation so dead subqueries short-circuit).
   - `subquery_decorrelation`: Neumann-Kemper general subquery & `LATERAL` unnesting.
2. **Stage 2 — Bounded Fixed-Point Rewrite Group (`max_iters = clamp(ctx.config.max_rewrite_iterations, 1, kMaxRewriteIterationsLimit)`)**:
   Each iteration executes:
   1. `outer_join_simplification`
   2. `predicate_pushdown`
   3. `equivalence_classes`
   4. `constant_folding`
   - Compute `PlanRewriteSignature` before and after each iteration:
     - If `sig_after == sig_before`: set `rewrite_converged = true` and `break`.
     - If `max_iters` is exhausted with `sig_after != sig_before`: set `rewrite_converged = false` and terminate cleanly.
   - Populate `ctx.stats` (`rewrite_iterations`, `rewrite_converged`) if `ctx.stats != nullptr`.
3. **Stage 3 — CBO Join Enumeration & Access-Path Selection (Single Pass, Context-Aware)**:
   - `join_reordering(ctx)`
   - `index_selection(ctx)`
4. **Stage 4 — Post-Optimization Cleanup (Single Pass)**:
   - `column_pruning` + `FinalizeCoveringFlags`.

### 3.2 Exhaustive Canonical `PlanRewriteSignature` (**I2**)

Implemented in `src/optimizer/optimizer.cpp`, producing `{uint64_t h1, uint64_t h2, uint32_t node_count}` (dual-seed SplitMix64 mixing, zero pointer hashing):
1. **All owned `BoundExpr` slots**: walked uniformly via the existing exhaustive `ForEachLogicalNodeExpr(node, ...)` (`src/planner/logical_plan.hpp:1273-1454`), ensuring every expression in `LogicalValues::rows`, `LogicalFilter`, `LogicalProjection`, `LogicalJoin`, `LogicalDependentJoin`, `LogicalAggregate`, `LogicalWindow`, `LogicalSort`, `LogicalLimit`, `LogicalTableFunc`, `LogicalLockRows`, and DML nodes is hashed automatically.
2. **Full `LogicalType` hashing**: recursively hashes `id`, `precision`, `scale`, and `extra_info` (`ARRAY` element type, `STRUCT` field names + types + `composite_type_id`), preventing false collisions across casts like `NUMERIC(10,2)` vs `NUMERIC(10,4)` or `INT4[]` vs `INT8[]`.
3. **Full `BoundExpr` hashing**: covers every `BoundExprKind` including `BoundOrderByItem` `{is_desc, nulls_first}`, `BoundAggExpr` `{agg_kind, func->name, is_distinct, is_star}`, `BoundGroupingExpr::group_by_indices`, `BoundWindowExpr` `{win_kind, is_star, frame.{mode, start.kind, end.kind, exclude}}`, `BoundConstantExpr` (canonical `KeyCodec::EncodeValueAsc` or null tag + full type), `BoundParamExpr::param_idx`, `BoundColumnRefExpr::binding`, `BoundOuterColRefExpr::{outer_depth, binding}`, `BoundSubqueryExpr::{sub_kind, subquery_id, is_correlated, outer_col_bindings}` (and recursively hashes `BoundSubqueryExpr::subquery` via canonical summary if present).
4. **Exhaustive `switch (node.kind)` for non-expr fields**: mixes `node.kind`, `node.children.size()`, `node.bindings`, plus every structural non-expr field (`LogicalGet::{table_id, table_index, projected_col_indices}`, `LogicalValues::rows.size()`, `LogicalJoin`/`LogicalDependentJoin::{join_type, mark_null_aware, mark_binding}`, `LogicalAggregate::grouping_sets`, `LogicalTableFunc::func->name`, `LogicalSetOp::op`, `LogicalCteAnchor`/`CteScan`/`WorkTableScan::{cte_id, is_recursive}`, `LogicalRecursiveUnion::{cte_id, union_all}`, `LogicalLockRows::{mode, wait_policy, targets}`, `LogicalInsert`/`Update`/`Delete::{table_id, column_indices, target_col_indices, has_returning, on_conflict_action}`).

### 3.3 Full Idempotency Guarantee in `equivalence_class.cpp` & `predicate_pushdown.cpp` (**C1**)

To guarantee Stage 2 converges cleanly in `<= 2` iterations without duplicating predicates even across derived-table expression projections (`k + 1 AS k1`), constant projections (`5 AS c`), casts (`CAST(k AS INT8) AS k1`), and `LogicalWindow` subtrees:

1. **Extend `SubtreeAlreadyGuaranteesColEqConst(const LogicalPlanNode* node, ColumnBinding binding, const Value& constant)`** (`src/optimizer/equivalence_class.cpp`):
   - `FILTER`: check if any conjunct in `predicate` is `binding = constant` (canonical match) OR recurse into `children[0]`.
   - `JOIN`: for `INNER`/`CROSS` recurse into the child owning `binding`; for `LEFT`/`SEMI`/`ANTI`/`MARK`/`SINGLE` recurse into `children[0]` if `binding` is in `children[0]`; for `RIGHT` recurse into `children[1]` if `binding` is in `children[1]`.
   - `SORT` / `DISTINCT`: transparent — recurse into `children[0]`.
   - `CTE_ANCHOR`: transparent — recurse into `children[1]`.
   - `SUBQUERY`: map `binding` positionally (`sub.bindings[i] -> child.bindings[i]`) and recurse into `children[0]`.
   - `WINDOW`: check filters above (already visited) AND recurse into `children[0]` (catching filters pushed below `LogicalWindow` on `partition_by`).
   - `PROJECTION`: locate `i` where `proj.bindings[i] == binding` and inspect `proj.expressions[i]`:
     - If direct `BoundColumnRefExpr` (same exact type): remap `binding` to inner binding and recurse into `children[0]`.
     - If non-NULL `BoundConstantExpr` canonically equal to `constant`: return `true` (already guaranteed constant `5 = 5` -> `TRUE`!).
     - Otherwise (general expression like `b.k + 1` or `CAST(b.k AS INT8)`): build `folded = FoldConstantExpr(proj.expressions[i]->Clone() = BoundConstantExpr(constant))` and check `SubtreeAlreadyHasExprConjunct(proj.children[0].get(), *folded)` (descending through transparent SPJ/Window/Subquery wrappers to check whether an equal conjunct `BoundExprEquals` is already present in a `LogicalFilter`!).
2. **Non-Volatile Conjunct Deduplication**:
   - In `predicate_pushdown.cpp` (`WrapWithFilterIfNonEmpty` and `FILTER` merge) and `equivalence_class.cpp` (`AttachAndPushDerivedFilters` and `ApplyEcRecursive` leaf filter merge): before adding a conjunct `c` into a filter's AND-list, if `!ExprContainsVolatileScalar(c)` and an existing conjunct `e` in that same filter satisfies `BoundExprEquals(*e, *c)` (ignoring volatile expressions such as `random() < 0.5` or `nextval(...)`), skip the duplicate!
   - Note on fault safety: if `e` is ALREADY in the same AND-list before `c`, evaluating `e` once vs `e AND e` raises the exact same runtime error on the exact same rows (idempotence of non-volatile SQL 3VL `AND`: `x AND x === x`, and `ERR AND ERR === ERR`).

---

## 4. Session GUC Integration & Plan Cache Invalidation

### 4.1 Single-Source-of-Truth `SessionGucs` & New GUCs (**I6**, **I7**)

Embed `OptimizerConfig optimizer;` directly inside `Session::SessionGucs` (`src/server/session.hpp`), removing duplicate `work_mem_bytes`, `max_parallel_workers_per_gather`, and `enable_runtime_filter` fields from `SessionGucs` so every consumer (`BuildOptimizerContext`, `BuildEffectiveExecContext`, `SHOW`, `SET`, `RESET`, `SessionGucs::operator==`, savepoint/rollback `GucFrame`) reads one single source of truth (**I7**):

| GUC Name | Type | Default | Valid Range / Values | Invalid SQLSTATE |
| :--- | :--- | :---: | :--- | :---: |
| `enable_seqscan` | `bool` | `on` | `on`/`off`/`true`/`false`/`yes`/`no`/`1`/`0` | `22023` |
| `enable_indexscan` | `bool` | `on` | same | `22023` |
| `enable_hashjoin` | `bool` | `on` | same | `22023` |
| `enable_mergejoin` | `bool` | `on` | same | `22023` |
| `enable_nestloop` | `bool` | `on` | same | `22023` |
| `enable_inlj` | `bool` | `on` | same | `22023` |
| `seq_page_cost` | `double` | `1` | Finite `[0.0, 1e9]` | `22023` |
| `random_page_cost` | `double` | `4` | Finite `[0.0, 1e9]` | `22023` |

#### Hardened `ParsePgDoubleGuc` (**I6**)
1. Trim leading/trailing ASCII whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`). Reject empty strings.
2. Allow a single leading `'+'` ONLY if followed by an ASCII digit `'0'..'9'` or `'.'` (rejecting `"+-1"`, `"++1"`, `"+"`).
3. Reject hexadecimal float prefixes (`0x`, `0X`, `-0x`, `-0X`).
4. Parse with `std::from_chars(sv.data(), sv.data() + sv.size(), val, std::chars_format::general)`.
5. Require `ptr == sv.data() + sv.size()`, `ec == std::errc{}`, `std::isfinite(val)`, `val >= 0.0`, `val <= kMaxCostParamValue` — otherwise return `SqlState::INVALID_PARAMETER_VALUE` (`22023`).
6. Normalize negative zero (`if (val == 0.0) val = 0.0;`) so `SET seq_page_cost = -0; SHOW seq_page_cost;` displays `"0"`, not `"-0"`.
7. Display formatting: `fmt::format("{:g}", val)` (e.g., `"1"`, `"4"`, `"1.5"`, `"0"`).

### 4.2 Plan Cache Invalidation (**I7**)

- Add `OptimizerConfig optimizer_config;` to `CachedGenericPlan` and `OptimizerConfig tracked_optimizer_config;` to `PlanCacheState` (`src/server/session.hpp`).
- In `Session::PrepareAndCachePlan` (`src/server/session.cpp:2130-2158`):
  - Validate `gp.optimizer_config == cur_opt_config` and `plan_cache->tracked_optimizer_config == cur_opt_config`.
  - On invalidation (`!fingerprint_valid`), also reset `plan_cache->tracked_optimizer_config = OptimizerConfig{};`.
  - Note: Including the full `OptimizerConfig` (including `work_mem_bytes`, `max_parallel_workers`, `enable_runtime_filter`, toggles, and cost params) is forward-compatible with Phase 4.3b spill/DOP costing and verified to break zero existing `plan_cache_test.cpp` assertions.

### 4.3 Uniform Propagation Across All Compilation Entrypoints

1. `Session::BuildOptimizerContext(const Catalog* catalog, uint64_t snapshot_read_ts) const`: returns `OptimizerContext{catalog, snapshot_read_ts, gucs_.effective.optimizer, nullptr}`.
2. `session_detail::BuildPhysicalPlan(const BoundStatement& bound, const OptimizerContext& opt_ctx)`: updated across all callers (`session.cpp:2097, 2206, 2242` and `session_ddl.cpp:583, 1623`).
3. `Planner::OptimizeLogicalPlan(plan, ctx)` and `Planner::CreatePhysicalPlan(logical, ctx)`:
   - New authoritative overloads taking `const OptimizerContext& ctx`; legacy `(catalog, snapshot_read_ts)` overloads remain thin forwarding wrappers.
   - `LowerContext` stores `OptimizerContext opt_ctx`; `CompileSubqueryPhysicalPlan` passes a copy with `stats = nullptr` so nested expression subqueries inherit outer toggles & cost weights without clobbering outer `OptimizerStats`.

---

## 5. Verification & Test Plan (**M3**, **M4**)

1. **Unit Tests (`tests/unit/optimizer_context_rewrite_loop_test.cpp`, registered in `CMakeLists.txt`)**:
   - `CostParameters` default equivalence: bit-identical `CostEstimate`s on SeqScan, IndexScan (including startup), INLJ, HashJoin (both logical & physical), MergeJoin, NLJ, Sort, TopN.
   - `CostParameters` tuning (**I3**): increasing `random_page_cost` on a **non-covering secondary index** flips `IndexScan -> SeqScan` and `INLJ -> HashJoin`; increasing `seq_page_cost` flips `SeqScan -> IndexScan`.
   - All `OptimizerToggles`:
     - `enable_indexscan = false` forces `SeqScan` even with PK equality (with AND without `ANALYZE`) and disables ordered index scans & `INLJ`.
     - `enable_seqscan = false` forces non-selective `IndexScan` over `SeqScan` AND forces PK `IndexScan` on `ORDER BY pk` (**I5**).
     - `enable_hashjoin = false` switches equi-join to `MergeJoin` (when `enable_mergejoin = true`), `INLJ` (when applicable & enabled, **I1**), or `NestedLoopJoin` (when `enable_mergejoin = false` or on `MARK`/`SINGLE`/`IS NOT DISTINCT FROM`, **C2**), with exact row parity across all 8 `JoinType`s.
     - `enable_mergejoin = false` disables `MergeJoin` even on pre-sorted PK joins.
     - `enable_inlj = false` / `enable_nestloop = false` disables `INLJ` in both `join_order` and `index_selection`.
     - All join toggles disabled (`hashjoin=off, mergejoin=off, nestloop=off`) still plans and executes cleanly without error (**C2**).
   - **Rewrite Fixed-Point Loop & C1 Regression Suite**:
     - Multi-iteration unlock #1: `(a LEFT JOIN b) INNER JOIN c WHERE b.val = 10` & derived-table `LEFT JOIN` -> Iteration 1 pushes `b.val = 10`, Iteration 2 downgrades `LEFT -> INNER` (`stats.rewrite_iterations >= 2`, `stats.rewrite_converged == true`).
     - Multi-iteration unlock #2: EC-derived null rejection `a LEFT JOIN b INNER JOIN c ON b.k = c.k WHERE c.k = 5` -> downgrades `LEFT -> INNER` in Iteration 2.
     - **C1 Idempotency Suite**: derived-table expression projection (`k + 1 AS k1`), constant projection (`5 AS c`), cast projection (`CAST(k AS INT8) AS k1`), `LogicalWindow` under `INNER`/`LEFT` EC closure, and outer-join-over-inner-join -> all converge (`rewrite_converged == true`, `rewrite_iterations <= 2`) with ZERO duplicate conjuncts; volatile conjuncts (`random() < 0.5`) are NOT deduplicated.
2. **Integration Tests (`tests/integration/optimizer_guc_test.cpp`, registered in `CMakeLists.txt`)**:
   - Transactional lifecycle of all 8 new GUCs (`SET`, `SET LOCAL`, `SET ... TO DEFAULT`, `RESET`, `RESET ALL`, `SHOW`, `SAVEPOINT` / `ROLLBACK TO SAVEPOINT`, `COMMIT` / `ROLLBACK`).
   - `ParsePgDoubleGuc` edge cases (**I6**): valid `+1.5`, `' 1.5 '`, `-0` -> `"0"`, `0`, `1e3`, `1e9`; invalid `""`, `"-1"`, `"+-1"`, `"0x1p4"`, `"NaN"`, `"Inf"`, `"1e10"`, `"abc"` -> SQLSTATE `22023`.
   - End-to-end SQL `EXPLAIN` + result-equivalence toggling every `enable_*` and `seq_page_cost`/`random_page_cost`, including nested scalar/correlated subqueries inheriting outer session toggles, `enable_seqscan = off` + `ORDER BY pk` (**I5**), and `enable_runtime_filter = off` omitting `rf_build=`/`rf=` (**M3**).
   - `PreparedStatement` Plan Cache invalidation test: flipping `enable_indexscan`, `enable_hashjoin`, `random_page_cost`, and `enable_runtime_filter` increments `cache_invalidations` and switches the live executed plan immediately (**I7**, **M3**).
3. **E2E Wire Test (`tests/e2e/test_optimizer_gucs.py`)**:
   - Live TCP `psycopg` test exercising `SET`/`SHOW`/`RESET`, `EXPLAIN` plan flipping (`HashJoin` -> `MergeJoin` -> `NestedLoopJoin`, `IndexScan` -> `SeqScan`), `InvalidParameterValue` (`22023`), and result parity.
4. **Full Verification Gate**:
   - `cmake --build build -j 4` (0 warnings)
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (100% pass)
   - `ctest --test-dir build -L e2e --output-on-failure` (100% pass)
