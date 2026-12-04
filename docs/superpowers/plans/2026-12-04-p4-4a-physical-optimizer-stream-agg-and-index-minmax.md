# Phase 4.4a (`PhysicalOptimizer`, `PhysicalStreamAgg`, `PhysicalSortedDistinct` & `Index-Only MIN/MAX`) Implementation Plan

> **For agentic workers:** Native TDD execution in feature-grouped local commits (never `git push`). Every commit compiles with 0 warnings under `-Wall -Wextra -Wpedantic` and passes targeted tests before moving on.

**Goal:** Resolve Roadmap Bottleneck **B2-a** by extracting physical search into `src/optimizer/physical_optimizer.{hpp,cpp}` and implementing zero-breaker streaming ordered aggregation (`PhysicalStreamAgg`), streaming ordered distinct (`PhysicalSortedDistinct`), and RocksDB `O(log N)` `Index-Only MIN/MAX` single-seek optimization.

**Architecture:** `src/planner/physical_planner.cpp` retains pure `ColumnBinding -> slot_idx` lowering helpers (`planner_detail::*`) and `Planner::CreatePhysicalPlan`, delegating physical optimization to `src/optimizer/physical_optimizer.{hpp,cpp}` via a `SubqueryCompileFn` callback (preserving acyclic layering). Streaming `PhysicalStreamAgg` and `PhysicalSortedDistinct` implement `PhysicalOperator` (`Execute()` + `Drain()`) using `RowLayout` zero-`Value`-allocation key comparison and `Vector::ReferenceAndSlice`. `Index-Only MIN/MAX` adds storage-level NULL exclusion (`exclude_range_col_nulls`) and `max_batch_rows = 1` on `PhysicalIndexScan` to seek literally 1 key even over nullable columns.

**Tech Stack:** C++20, RocksDB, GoogleTest, pytest + psycopg.

**Spec:** [2026-12-04-p4-4a-physical-optimizer-stream-agg-and-index-minmax-design.md](../specs/2026-12-04-p4-4a-physical-optimizer-stream-agg-and-index-minmax-design.md)

## Global Constraints

- Zero new external dependencies (`vcpkg.json` untouched).
- Zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- English-only comments, docs, and commit messages; clean logical blank lines and detailed invariant comments.
- Local feature-grouped Conventional Commits only (never `git push`).

## Review Focus

1. **Streaming Portal Pagination + Early `LIMIT` over `StreamAgg` / `SortedDistinct`**: Verify `ExecutePortal(max_rows=2)` and `LIMIT K` cleanly trigger `Drain()` / `CloseStream()` without losing the final open group or leaking distinct spill files.
2. **Pass-5 Pre-Selected `LogicalIndexScan` in `TryOptimizeIndexMinMax`**: Queries like `SELECT MAX(b) FROM t WHERE a = 42 AND c = 7` where logical `IndexSelection` already picked `idx_c(c)` MUST reconstruct `c = 7` into the residual filter (never drop predicates) and reject multi-range `IN`/`OR` scans.
3. **Single-Group `agg(DISTINCT x)` Spill inside `PhysicalStreamAgg`**: When one giant group exceeds `work_mem`, post-spill unseen distinct keys MUST drain into `slot` BEFORE `spec.func->finalize()` on both group transition and `Drain()`.
4. **Unique Index `0x00` NULL Partition Skipping**: Both single-col `UNIQUE(b)` and multi-col `UNIQUE(a, b)` (where `a` is nullable and `b` is `NOT NULL` or nullable) MUST guard `0x00` emission with `!rng.exclude_range_col_nulls` and enforce trailing-column `NOT NULL` safety.
5. **Faulting / `VOLATILE` Predicate Preservation**: `SELECT MIN(id) FROM t WHERE 1 / (id - 5) > 0` MUST NOT be rewritten to `LIMIT 1` `Index-Only MIN/MAX`, preserving mandatory division-by-zero errors on later rows.

---

### Task 1: Extract Dedicated `PhysicalOptimizer` (`src/optimizer/physical_optimizer.{hpp,cpp}`)

**Files:**
- Modify: `src/planner/planner_internal.hpp`, `src/planner/physical_planner.cpp`, `CMakeLists.txt`
- Create: `src/optimizer/physical_optimizer.hpp`, `src/optimizer/physical_optimizer.cpp`

**Steps:**
- [ ] Move shared lowering helpers (`SlotMap`, `SubqueryCompileFn`, `LowerContext`, `BuildSlotMap`, `ResolvePhysicalExpr`, `ResolvePhysicalExprList`, `ResolveIndexScanSpecRanges`, `AnnotateNodeCost`) into `namespace rocksql::planner_detail` in `planner_internal.hpp` / `physical_planner.cpp` (without including `planner/planner.hpp` in `planner_internal.hpp`).
- [ ] Create `src/optimizer/physical_optimizer.{hpp,cpp}` hosting `PhysicalOptimizer::Optimize`, `OptimizeNode`, `OptimizeGetLeaf`, `OptimizeIndexScanLeaf`, `OptimizeJoinNode`, and `AttachRuntimeFiltersRec`.
- [ ] Register `src/optimizer/physical_optimizer.cpp` in `CMakeLists.txt` (`rocksql_core`) and delegate `Planner::CreatePhysicalPlan` to `PhysicalOptimizer::Optimize`.
- [ ] Build (`cmake --build build -j 4`, 0 warnings) and verify existing planner/optimizer/property/spill tests pass 100%.
- [ ] Commit: `refactor(optimizer): extract PhysicalOptimizer from physical_planner.cpp`.

---

### Task 2: `PhysicalStreamAgg` & `PhysicalSortedDistinct` Plan IR, CostModel, Explain & Execution Operators

**Files:**
- Modify: `src/optimizer/optimizer_context.hpp`, `src/planner/physical_plan.hpp`, `src/optimizer/cost_model.{hpp,cpp}`, `src/planner/explain.cpp`, `src/execution/pipeline_builder.cpp`, `src/planner/physical_planner.cpp`, `src/optimizer/physical_optimizer.cpp`, `CMakeLists.txt`
- Create: `src/execution/operators/stream_agg_distinct_operators.hpp`, `src/execution/operators/stream_agg.cpp`, `tests/unit/phase4_4a_physical_opt_test.cpp`

**Steps:**
- [ ] Write RED unit tests in `tests/unit/phase4_4a_physical_opt_test.cpp` (`StreamAggOperatorAllTypesFilterDistinctSpillAndDrain`, `SortedDistinctOperatorZeroAllocMultiBatchAndLimit`) directly constructing & executing `PhysicalStreamAggNode` and `PhysicalSortedDistinctNode` through `PipelineBuilder::BuildExecutor` and `CostModel`.
- [ ] Add `stream_agg_row_cost = 0.6` and `sorted_distinct_row_cost = 0.4` to `CostParameters`.
- [ ] Add `PhysicalPlanKind::STREAM_AGG` (`PhysicalStreamAggNode`) and `PhysicalPlanKind::SORTED_DISTINCT` (`PhysicalSortedDistinctNode`) in `physical_plan.hpp`, wiring all 7 exhaustive switch sites (`ForEachPhysicalNodeExpr`, `CostModel::{ResolvePhysicalColumnSourcesImpl, EstimatePhysicalNode, PhysicalSubtreeHasParallelSource}`, `Explain`, `PipelineBuilder::{BuildPipelineChain, BuildRootComponents}`, `AnnotateNodeCost`, `known_empty`/`HasUniqueKeySubsetOf` parity).
- [ ] Implement `PhysicalStreamAgg` (using `RowLayout` zero-`Value`-allocation comparison, standalone group-local spillable `DistinctTracker` drained BEFORE `finalize()`, `dynamic_bytes` tracking, `Drain()`, `Close()`) and `PhysicalSortedDistinct` (`RowLayout` + `has_last_key_` + `Vector::Reference`/`ReferenceAndSlice`).
- [ ] Build (0 warnings) and run `Phase44aPhysicalOptTest` + `OptimizerContextRewriteLoopTest` + `AggFilterDistinctTest` + `SortDistinctSpillTest` to verify GREEN.
- [ ] Commit: `feat(execution,planner): add PhysicalStreamAgg and PhysicalSortedDistinct streaming operators`.

---

### Task 3: Cost-Based `StreamAgg` & `SortedDistinct` Selection in `PhysicalOptimizer`

**Files:**
- Modify: `src/optimizer/physical_properties.{hpp,cpp}`, `src/optimizer/physical_optimizer.cpp`, `tests/unit/phase4_4a_physical_opt_test.cpp`, `tests/integration/agg_join_spill_test.cpp`

**Steps:**
- [ ] Add RED tests `StreamAggAndSortedDistinctCostBasedSelectionAndOrderElimination` in `phase4_4a_physical_opt_test.cpp` (ordered PK/index `GROUP BY` -> `StreamAgg` + `Sort` elimination, `ORDER BY group_key LIMIT K` early-stop, parallel unordered `GROUP BY` staying `HashAgg`, tight `work_mem` spill flipping to `StreamAgg`, `SELECT DISTINCT k ORDER BY k LIMIT K` -> `SortedDistinct`, EC-equivalent `WHERE a = b GROUP BY a, b`).
- [ ] Implement `GroupByOrderSatisfied`, `BuildGroupByRequiredOrder`, `PropagateStreamAggProperties`, `DistinctOrderSatisfied`, `BuildDistinctRequiredOrder`, and `PropagateSortedDistinctProperties` in `physical_properties.{hpp,cpp}` (with EC-equivalence + constant-binding skip).
- [ ] Implement cost-based competition in `PhysicalOptimizer::OptimizeAggregateNode` and `PhysicalOptimizer::OptimizeDistinctNode`.
- [ ] Update the 2 `HashAgg` spill tests in `tests/integration/agg_join_spill_test.cpp:690-707` to drop top-level `ORDER BY` (sorting results in C++ comparison) so `HashAgg` spill paths remain explicitly tested.
- [ ] Build (0 warnings) and verify `Phase44a|AggJoinSpillTest|AggFilterDistinctTest|SortElimTest|TopNTest|OptimizerTest|Suites/SqllogictestSuite` pass 100%.
- [ ] Commit: `feat(optimizer): add cost-based PhysicalStreamAgg and PhysicalSortedDistinct selection`.

---

### Task 4: Storage-Level NULL Exclusion & `Index-Only MIN/MAX` Single-Seek Optimization

**Files:**
- Modify: `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/execution/operators/scan_operators.hpp`, `src/execution/operators/index_scan.cpp`, `src/execution/pipeline_builder.cpp`, `src/optimizer/index_selection.cpp`, `src/optimizer/optimizer.cpp`, `src/optimizer/physical_properties.cpp`, `src/optimizer/selectivity_estimator.cpp`, `src/planner/explain.cpp`, `src/optimizer/physical_optimizer.cpp`, `tests/unit/phase4_4a_physical_opt_test.cpp`

**Steps:**
- [ ] Add RED test `IndexOnlyMinMaxSingleSeekNullExclusionCompositeAndSafety` in `phase4_4a_physical_opt_test.cpp` covering PK `MIN`/`MAX`, secondary `ASC`/`DESC` indexes, single-col & multi-col unique safety, composite prefix `WHERE a = C` (including when Pass 5 already picked `idx_a` or `idx_c`), multi-range `IN`/`OR` disqualification, nullable column with 5,000 NULLs (`actual rows=1` on `IndexScan`!), empty & all-NULL tables returning `NULL`, MVCC `created_commit_ts` gating, and `1/0` faulting / `VOLATILE` filter disqualification.
- [ ] Add `IndexScanRange::exclude_range_col_nulls` (+ `ResolvedRange`, `IsFullIndexScan`, `AreIndexScanRangesIdentical`, `SignatureHasher`, `InitRangeScans` `0x00` guard, `BuildRangeForBasePrefix` `[base, base+'\x01')` / `[base+'\xFF', PrefixUpperBound(base))`, `DeriveIndexScanProperties` before early return, `EstimateSingleRangeSelectivity` `1 - null_frac`, `EXPLAIN` label).
- [ ] Add `PhysicalIndexScanNode::max_batch_rows` & `PhysicalIndexScan::max_batch_rows_` (`GetDataRangeScan` loop cap).
- [ ] Implement `PhysicalOptimizer::TryOptimizeIndexMinMax` (including single-range `LogicalIndexScan` predicate reconstruction + residual filter floor guard).
- [ ] Build (0 warnings) and verify `Phase44a|ReverseScanTest|PhysicalPropsTest|OptimizerTest|InljTest|Suites/SqllogictestSuite` pass 100%.
- [ ] Commit: `feat(optimizer,execution): add Index-Only MIN/MAX single-seek with storage NULL exclusion`.

---

### Task 5: Integration Suite, Live TCP Wire E2E & Roadmap Sync

**Files:**
- Create: `tests/integration/phase4_4a_integration_test.cpp`, `tests/e2e/test_physical_opt_stream_agg.py`
- Modify: `CMakeLists.txt`, `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`

**Steps:**
- [ ] Create `tests/integration/phase4_4a_integration_test.cpp` (register in `CMakeLists.txt`): end-to-end `EXPLAIN ANALYZE` telemetry (`StreamAgg`, `SortedDistinct`, `Index-Only MIN/MAX` `actual rows=1` on 10,000-row table with 5,000 NULLs), streaming portal cursor pagination (`ExecutePortal(max_rows=2)`) across `StreamAgg`/`SortedDistinct`, `enable_indexscan = off`, and Prepared Generic Plan Cache compatibility.
- [ ] Create `tests/e2e/test_physical_opt_stream_agg.py` testing live `psycopg` queries & `EXPLAIN` plans over TCP wire protocol.
- [ ] Mark Phase 4.4a and its capability checklist items (`PhysicalOptimizer`, `PhysicalStreamAggNode & sorted DISTINCT`, `Index-Only MIN/MAX`) `[x] Done` in `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`.
- [ ] Build (0 warnings), verify new integration & E2E tests pass, commit: `test(optimizer): add Phase 4.4a integration/E2E suites and mark roadmap 4.4a complete`.

---

### Final Quality Gate (After Task 5)

1. Dispatch independent `pro` whole-branch code reviewer across all Phase 4.4a commits.
2. Fix all Critical/Important findings in ONE TDD commit (`fix(optimizer): harden Phase 4.4a ...`).
3. Run strict final verification gate AFTER final edit:
   - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
   - `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
