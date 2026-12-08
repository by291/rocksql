# Wave 5c Implementation Plan: Unified Property-Enforced Physical Optimizer & Pure Logical IR

> **For agentic workers:** Execute tasks sequentially with one clean grouped commit per task (zero `phase*`/`wave*` labels in commit messages). Follow RockSQL style: logical blank lines separating distinct steps and thorough English comments. Zero compiler warnings (`-Wall -Wextra -Wpedantic`) on every task.

**Goal:** Eliminate `LogicalIndexScan`, `LogicalMultiIndexScan`, `LogicalIndexNestedLoopJoin`, `prefer_pk_order`, `JoinOrderHint`, `order_hint`, and `order_hint_credit` from `LogicalPlanNode`, consolidate leaf access-path selection (`SeqScan`/`COLUMNAR_PAX`/`IndexScan`/`MultiIndexScan`/ordered `IndexScan`) and 5-way join selection (`HashJoin` + native RF / `MergeJoin` / `RangeJoin` / `INLJ` / `NLJ`) into one top-down property-enforced `PhysicalOptimizer`, migrate CTE previews to `PhysicalOptimizer::Optimize`, and enforce Rule `2z` in `scripts/check_layer_deps.py`.

**Design Spec:** [2026-12-08-p7-w5c-unified-property-enforced-physical-optimizer-design.md](../specs/2026-12-08-p7-w5c-unified-property-enforced-physical-optimizer-design.md)

---

### Task 1: Pure Access-Path Evaluator, Native Physical RF Savings & Probe Cache Infrastructure
- **Files**:
  - `src/optimizer/index_selection_internal.hpp`
  - `src/optimizer/index_selection.cpp`
  - `src/optimizer/physical_properties.hpp`
  - `src/optimizer/physical_properties.cpp`
  - `src/optimizer/physical_optimizer_internal.hpp`
  - `src/optimizer/runtime_filter_pushdown.cpp`
  - `src/optimizer/physical_lowering_helpers.hpp`
  - `src/optimizer/physical_optimizer.cpp`
- **Steps**:
  1. Add `FilterSingleIndexCandidate`, `FilterMultiIndexCandidate`, `FilterIndexEvalResult`, and pure `EvaluateFilterIndexCandidates(get, filter_predicate, zero_output_cols, ctx)` in `index_selection_internal.hpp` / `index_selection.cpp`.
  2. Add pure overloads `DeriveMultiIndexScanProperties(table, projected_col_indices, bindings)` (preserving PK ascending order + non-nulls), `PropagateInljProperties(outer_props, eff_jt)`, and `MapRequiredOrderThroughInljOuter(req, outer_bindings)` in `physical_properties.{hpp,cpp}`.
  3. Expose `EstimatePhysicalHashJoinRfSavings(...)` in `physical_optimizer_internal.hpp` / `runtime_filter_pushdown.cpp` (reusing `TraceProbeColumnToScans` and filtering via `ShouldSkipRuntimeFilterForTarget`).
  4. Add `OrderProbeKey` / `OrderProbeKeyHash` / `failed_order_probes` on `LowerContext`, add `INDEX_NESTED_LOOP_JOIN` to `MarkSubtreePreserveOrder`, and thread `bool zero_output_cols = false` through `LowerLogicalNode` (strictly `false` on `LogicalLimit` TopN fusion and computed from expressions in `LogicalProjection`).
  5. Build (`0` warnings), run `frontend_opt|engine_unit`, commit `feat(optimizer): add pure filter index evaluator, native RF savings, and order probe cache`.

### Task 2: Unify Leaf Access-Path Search, 5-Way Join Search & CTE Physical Preview
- **Files**:
  - `src/optimizer/physical_optimizer.cpp`
  - `src/optimizer/physical_join_lowering.cpp`
  - `src/optimizer/physical_ordered_agg.cpp`
  - `src/optimizer/cte_cost_optimizer.cpp`
- **Steps**:
  1. Upgrade `LowerGetLeaf` in `physical_optimizer.cpp` to compete Candidate 1 (`SeqScan`/`COLUMNAR_PAX`), Candidate 2a (filter single/multi-range `IndexScan` with multi-range direction/`unique_nulls_first` probing & `preserve_order` set before `AnnotateNodeCost`), Candidate 2b (`MultiIndexScan` with PK order & `zero_output_cols && required_order.Empty() && residual == nullptr`, gated on `!winner_is_always_prefer_pk && cand_cost < min(best_cost, seq_eff_cost)`), and Candidate 3 (order-driven `IndexScan`, gated on `!winner_is_always_prefer_pk`).
  2. Upgrade `LowerJoinNode` in `physical_join_lowering.cpp` to evaluate both legal `HashJoin` build orientations with native `EstimatePhysicalHashJoinRfSavings`, compete Candidate 5 (`INLJ`, including pure non-equi `!has_equi` path, `force_probe_outer`, `MarkSubtreePreserveOrder`, `SEMI`/`ANTI` 0-col covering, `inner_bindings` construction, and full 5-way `{HASH, MERGE, RANGE, INLJ, NLJ}` competition).
  3. Wire `failed_order_probes` into ordered probes in `physical_join_lowering.cpp` & `physical_ordered_agg.cpp`, and count final-root `PhysicalMultiIndexScanNode`s for `ctx.stats->multi_index_scans_selected` in `PhysicalOptimizer::Optimize`.
  4. Migrate `cte_cost_optimizer.cpp` symmetric previews to non-destructive `PhysicalOptimizer::Optimize`.
  5. Build (`0` warnings), run `frontend_opt|engine_unit`, commit `feat(optimizer): unify leaf access-path and five-way join search in PhysicalOptimizer`.

### Task 3: Switch `Optimizer::Optimize` & `join_order.cpp` to Pure Logical Output + Migrate Unit Tests
- **Files**:
  - `src/optimizer/join_order.cpp`
  - `src/optimizer/optimizer.cpp`
  - `tests/unit/optimizer_rewrites_test.cpp`
  - `tests/unit/optimizer_context_rewrite_loop_test.cpp`
  - `tests/unit/constraint_rewrites_test.cpp`
  - `tests/unit/eager_agg_partitioned_topn_test.cpp`
  - `tests/unit/oltp_fast_path_test.cpp`
  - `tests/unit/logical_properties_test.cpp`
- **Steps**:
  1. Switch `join_order.cpp::SeedLeaves` to zero-allocation `StorageAccessPath` / `EstimateAccessPathCost` (`preserve_order = (sat_mask != 0)`) and `BuildLogicalPlanFromDp` to pure logical output (zero `LogicalIndexScan`, zero `prefer_pk_order`, zero `order_hint`, zero `order_hint_credit`).
  2. Remove `SelectIndexesInPlan` and `FinalizeCoveringFlags` from `Optimizer::Optimize`.
  3. Migrate the 6 test files off `LogicalPlanKind::{INDEX_SCAN, INDEX_NESTED_LOOP_JOIN}` onto physical plan assertions or pure logical IR.
  4. Build (`0` warnings), run `frontend_opt|engine_unit` (100% PASS on pure logical IR), commit `refactor(optimizer): switch Optimizer and DPhyp to pure logical output`.

### Task 4: Hard-Delete Physical Kinds & Hints from `LogicalPlanNode` and All 17 Files + Add Regression Tests
- **Files**:
  - `src/planner/logical_plan.hpp`
  - `src/planner/logical_plan_visitor.hpp`
  - `src/optimizer/optimizer.hpp`
  - `src/optimizer/index_selection_internal.hpp`
  - `src/optimizer/index_selection.cpp`
  - `src/optimizer/inlj_selection.cpp`
  - `src/optimizer/column_pruning.cpp`
  - `src/optimizer/logical_properties.cpp`
  - `src/optimizer/cost_model_logical.cpp`
  - `src/optimizer/physical_properties.{hpp,cpp}`
  - `src/optimizer/physical_optimizer.cpp`
  - `src/optimizer/physical_ordered_agg.cpp`
  - `src/optimizer/{predicate_pushdown,equivalence_class,constraint_rewrites,outer_join_simplify,subquery_decorrelate,in_list_rewrite,join_hypergraph,cte_cost_optimizer}.{hpp,cpp}`
  - `tests/unit/physical_opt_stream_agg_test.cpp`
- **Steps**:
  1. Delete `LogicalIndexScan`, `LogicalMultiIndexScan`, `LogicalIndexNestedLoopJoin`, `LogicalPlanKind::{INDEX_SCAN, MULTI_INDEX_SCAN, INDEX_NESTED_LOOP_JOIN}`, `prefer_pk_order`, `JoinOrderHint`, `order_hint`, `order_hint_credit`, `SelectIndexesInPlan`, `SelectIndexesInSubtree`, `TrySelectInljForJoin`, `EstimateJoinBaselineForInlj`, `FinalizeCoveringFlags`, `LowerIndexScanLeaf`, and `TryOptimizeIndexMinMax`'s `LogicalIndexScan` predicate reconstruction.
  2. Add dedicated Wave 5c regression tests covering pure logical IR invariant, unified `LowerGetLeaf` (`COLUMNAR_PAX` post-pruning width, `COUNT(*)` 0-col `MultiIndexScan`), 5-way `LowerJoinNode` (non-equi INLJ, order-preserving INLJ `preserve_order`, direct `CreatePhysicalPlan` native RF costing without `OptimizeLogicalPlan`).
  3. Build (`0` warnings), run `frontend_opt|engine_unit`, commit `refactor(planner): remove physical scan/join kinds and hints from LogicalPlanNode`.

### Task 5: Pure-Logical-IR Firewall Rule `2z` (`scripts/check_layer_deps.py`)
- **Files**: `scripts/check_layer_deps.py`
- **Steps**:
  1. Implement Rule `2z` per Spec §3.5.
  2. Verify `python3 scripts/check_layer_deps.py` PASS (Rules `2a`–`2z`, 0 SCCs).
  3. Commit `chore(scripts): enforce pure logical IR and retired physical pass firewall in Rule 2z`.

### Task 6: Adversarial Whole-Branch Review, 4 Fresh Sequential Gates & Completion Doc Sync
- Dispatch fresh `research` subagent ("Wave 5c Whole-Branch Reviewer") over `5525d20..HEAD`; fix & commit any Critical/Important findings.
- Run all 4 fresh sequential verification gates strictly AFTER final code edit (`check_layer_deps.py`, `default` build + non-E2E + E2E, `asan-ubsan`, `tsan`).
- Sync Wave 5c design spec (`Status: Completed` + `## 5. Verification Summary`) and `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` (check off Wave 5b & 5c bullets and ledger row), commit `docs: record unified physical optimizer and pure logical IR completion`.
