# Phase 4.5a Implementation Plan: Eager Aggregation, Partitioned Top-N, Cost-Based CTE & Multi-Index Paths

**Spec**: [2026-12-04-p4-5a-eager-agg-partitioned-topn-cost-cte-multi-index-design.md](../specs/2026-12-04-p4-5a-eager-agg-partitioned-topn-cost-cte-multi-index-design.md)
**Baseline**: `cf93189` (`main`, Phase 4.4b verified green)
**Execution Mode**: Native TDD, feature-grouped Conventional Commits (never `git push`), independent `pro` whole-branch code review + single TDD hardening pass, full final gate (`0` warnings under `-Wall -Wextra -Wpedantic`, 100% `-LE e2e`, 100% `-L e2e`).

---

## Task 1: Optimizer GUCs/Telemetry + Eager Aggregation (`src/optimizer/eager_aggregation.{hpp,cpp}`)
- **Files**:
  - `src/optimizer/optimizer_context.hpp` (add `enable_eager_aggregation`, `enable_partitioned_topn`, `enable_cost_based_cte`, `enable_multi_index_scan` to `OptimizerToggles`; add 4 counters to `OptimizerStats`).
  - `src/server/session_guc.cpp` (wire `SET`/`RESET`/`SHOW` for all 4 booleans).
  - `src/optimizer/eager_aggregation.hpp` & `src/optimizer/eager_aggregation.cpp` (new).
  - `src/optimizer/optimizer.hpp` & `src/optimizer/optimizer.cpp` (declare & invoke `ApplyEagerAggregationInPlan` in Stage 2.5 right before Stage 3 `ReorderJoinsInPlan`).
  - `CMakeLists.txt` (register `eager_aggregation.cpp` & `tests/unit/phase4_5a_eager_agg_and_topn_test.cpp`).
  - `tests/unit/phase4_5a_eager_agg_and_topn_test.cpp` (new: RED -> GREEN tests for `INNER`/`LEFT` preserved-LHS & nullable-RHS, `1:M` multiplicity, `SUM`/`COUNT`/`MIN`/`MAX`/`BOOL_AND`/`BOOL_OR`/`AVG(INT4/INT8/FLOAT8)` with 128-bit `NUMERIC(38,0)` partial sum + `NULL` divisor guard, `k == 0` empty-`F` guard, `IsExactFdType` guard, `Projection` unwrapping, `VOLATILE`/`1/x`/`DISTINCT`/`GROUPING SETS` guards, 2x CBO gate, and GUC toggle).
- **Verify**: `ctest --test-dir build -R "Phase45a|OptimizerGuc|OptimizerTest|AggFilter|GroupingSets|Suites/SqllogictestSuite" -j 4 --output-on-failure`
- **Commit**: `feat(optimizer): add Phase 4.5a GUC toggles and cost-based Eager Aggregation`

## Task 2: Partitioned Top-N (`LogicalPartitionedTopN`, `PhysicalPartitionedTopNNode`, `partitioned_topn.{hpp,cpp}`)
- **Files**:
  - `src/planner/logical_plan.hpp` (`PartitionedTopNFunc`, `LogicalPlanKind::PARTITIONED_TOP_N`, `LogicalPartitionedTopN`, `ForEachLogicalNodeExprMut`).
  - `src/planner/physical_plan.hpp` (`PhysicalPlanKind::PARTITIONED_TOP_N`, `PhysicalPartitionedTopNNode`, `ForEachPhysicalNodeExpr`).
  - `src/optimizer/partitioned_topn.hpp` & `src/optimizer/partitioned_topn.cpp` (new: Stage 2 rewrite detecting `Filter(rn <= K / < K / = K)` across `Subquery` / volatile-free pass-through `Projection`, fault-safe `<= 0` per-conjunct `FALSE` replacement, filter unwrapping).
  - `src/execution/operators/sort_topn_operators.hpp` & `src/execution/operators/partitioned_topn.cpp` (new: `PartitionedTopNState`/`Sink`/`Source`, `ROW_NUMBER` max-heap, `RANK` peer-group eviction loop + tie preservation, `DENSE_RANK` distinct-group cap, empty `ORDER BY` rank-1 peer handling, `TopNSink`-style `SortRun 0` `work_mem` spill handoff).
  - Switch & pass wiring: `optimizer.cpp`, `logical_properties.cpp`, `predicate_pushdown.cpp`, `equivalence_class.cpp`, `outer_join_simplify.cpp`, `constraint_rewrites.cpp`, `correl_analysis.cpp`, `subquery_decorrelate.cpp`, `join_order.cpp`, `index_selection.cpp`, `in_list_rewrite.cpp`, `column_pruning.cpp`, `cost_model.{hpp,cpp}`, `physical_optimizer.cpp`, `pipeline_builder.cpp`, `explain.cpp`.
  - `CMakeLists.txt` & `tests/unit/phase4_5a_eager_agg_and_topn_test.cpp` (RED -> GREEN tests for `ROW_NUMBER`/`RANK`/`DENSE_RANK`, ties, empty `ORDER BY`, `<= 0` fault safety, `= 2` residual, empty `PARTITION BY` sort-elim, `NULL` partitions, `work_mem = '64kB'` spill & zero memory leak, GUC toggle).
- **Verify**: `ctest --test-dir build -R "Phase45a|WindowTest|TopNTest|SortElimTest|SortDistinctSpill|Suites/SqllogictestSuite" -j 4 --output-on-failure`
- **Commit**: `feat(optimizer,exec): add Partitioned Top-N rewrite and spillable operator`

## Task 3: Cost-Based CTE Materialization vs Inlining (`src/optimizer/cte_cost_optimizer.{hpp,cpp}`)
- **Files**:
  - `src/optimizer/cte_cost_optimizer.hpp` & `src/optimizer/cte_cost_optimizer.cpp` (new: `CloneLogicalPlanWithFreshBindings` preserving `check_constraints`, fresh `MARK` bindings, non-contiguous `explicit_bindings`, and outer vs nested `cte_id`s; top-down scoped `CteLogicalPropertiesMap` stack; symmetric post-`SelectIndexesInPlan` preview `cost_mat` vs `cost_inline` comparison; Stage 2 follow-up normalization on inlined plans).
  - `src/optimizer/optimizer.hpp` & `src/optimizer/optimizer.cpp` (wire `OptimizeCteDecisionsInPlan` at start of Stage 2.5 before `ApplyEagerAggregationInPlan`).
  - `CMakeLists.txt` & `tests/unit/phase4_5a_cost_cte_and_multi_index_test.cpp` (new: RED -> GREEN tests for multi-ref selective CTE inlining unlocking two distinct index scans, heavy shared aggregation CTE staying materialized, `AS MATERIALIZED` / `AS NOT MATERIALIZED` / `VOLATILE` / recursive / `MARK` join / `check_constraints` / nested `CTE_ANCHOR` / dead CTE / GUC toggle).
- **Verify**: `ctest --test-dir build -R "Phase45a|CteDagTest|CteStats|RecursiveCte|DecorrelationLateral|Suites/SqllogictestSuite" -j 4 --output-on-failure`
- **Commit**: `feat(optimizer): add cost-based CTE materialization vs inlining optimizer`

## Task 4: Multi-Index Access Paths (`LogicalMultiIndexScan`, `PhysicalMultiIndexScanNode`, `multi_index_scan.cpp`)
- **Files**:
  - `src/planner/logical_plan.hpp` (`MultiIndexCombineOp`, `LogicalPlanKind::MULTI_INDEX_SCAN`, `LogicalMultiIndexScan`, `ForEachLogicalNodeExprMut`).
  - `src/planner/physical_plan.hpp` (`PhysicalPlanKind::MULTI_INDEX_SCAN`, `PhysicalMultiIndexScanNode`, `ForEachPhysicalNodeExpr` respecting `include_epq_predicates` for `fallback_predicate`).
  - `src/execution/operators/scan_operators.hpp`, `src/execution/operators/index_scan.cpp` (factor shared bound-evaluation & range-coalescing helper), `src/execution/operators/multi_index_scan.cpp` (new: `PhysicalMultiIndexScan` PK collection, `BITMAP_OR` sort+dedup, `BITMAP_AND` smallest-first intersection + runtime NULL/empty SSI-safe short-circuit, `MemoryTracker` `work_mem` fallback to full-width-filtered `SeqScan`, clustered PK `txn_->Get`, zero-col `COUNT(*)` fast path, `rf_probes`).
  - `src/optimizer/index_selection.cpp` (compete `BITMAP_OR` requiring `consumed == true` on every disjunct sub-conjunct and `BITMAP_AND` leveraging Phase 4.3a extended stats against `SeqScan` and single-index candidates).
  - `src/server/session.cpp` (`CollectPlanMaxIndexCreatedCommitTs` covering `PhysicalPlanKind::MULTI_INDEX_SCAN`).
  - Switch & pass wiring: `optimizer.cpp`, `logical_properties.cpp`, `predicate_pushdown.cpp`, `equivalence_class.cpp`, `outer_join_simplify.cpp`, `constraint_rewrites.cpp`, `correl_analysis.cpp`, `subquery_decorrelate.cpp`, `join_order.cpp`, `in_list_rewrite.cpp`, `column_pruning.cpp` (never widening `projected_col_indices` for `fallback_predicate`), `physical_properties.{hpp,cpp}` (`DeriveMultiIndexScanProperties`), `cost_model.{hpp,cpp}` (`EstimateMultiIndexScanCost`), `physical_optimizer.cpp` (`full_table_slots` lowering for `fallback_predicate`, `TraceProbeColumnToScan` + `AttachRuntimeFiltersRec`), `pipeline_builder.cpp`, `explain.cpp`.
  - `CMakeLists.txt` & `tests/unit/phase4_5a_cost_cte_and_multi_index_test.cpp` (RED -> GREEN tests for `BITMAP_OR` overlap dedup, PK+secondary `OR`, `BITMAP_AND` intersection + correlated extended-stats guard, `LIKE` `exact_consumable == false` guard, `$1 = NULL` short-circuit, `COUNT(*)` pruned `fallback_predicate` + `work_mem = '64kB'` fallback & 0 leaked bytes, MVCC `REPEATABLE READ` + `PlanCache` snapshot gating, PK-order preservation, GUC toggle).
- **Verify**: `ctest --test-dir build -R "Phase45a|InljTest|PlanCache|OptimizerTest|SortElimTest|ParallelRuntimeFilter|Suites/SqllogictestSuite" -j 4 --output-on-failure`
- **Commit**: `feat(optimizer,exec): add Multi-Index BitmapOr/BitmapAnd PK-RID merge scans`

## Task 5: Integration Suite, Live Wire E2E, Roadmap Sync, Pro Code Review & Final Gate
- **Files**:
  - `tests/integration/phase4_5a_integration_test.cpp` (registered in `CMakeLists.txt`).
  - `tests/e2e/test_phase4_5a_olap_rewrites.py`.
  - `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md` (mark **4.5a** `[x] Done`).
- **Commit**: `test(optimizer): add Phase 4.5a integration/E2E suites and mark roadmap 4.5a complete`
- **Independent `pro` Whole-Branch Code Review** (`cf93189..HEAD`) + single TDD hardening commit (`fix(optimizer): harden Phase 4.5a ...`).
- **Final Full Verification Gate strictly AFTER final edit**:
  - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
  - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
  - `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
