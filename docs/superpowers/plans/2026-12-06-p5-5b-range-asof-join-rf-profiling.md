# Phase 5.5b Implementation Plan: Specialized Range & As-Of Joins, Enhanced Runtime Filters & Fine-Grained EXPLAIN ANALYZE Profiling

> **For agentic workers:** Execute tasks strictly in order using Native inline TDD (RED -> GREEN -> verify -> local commit), clean logical blank lines, and detailed comments. NEVER `git push`.

**Goal:** Deliver the final Executor v2 milestone (Phase 5.5b): `PhysicalRangeJoin` (sorted/interval-tree inequality & band join with spill & parallel probe), `PhysicalAsOfJoin` (PG-standard `LATERAL ... LIMIT 1` streaming two-pointer As-Of join), Enhanced Runtime Filters (small-cardinality exact `IN`-list/Bitset, multi-column composite RFs, transitive pushdown across joins/aggregates/breakers), and fine-grained `EXPLAIN (ANALYZE, BUFFERS)` execution profiling (`cpu`/`io`/`lock`, RocksDB BlockCache/`MultiGet`, spill `ratio=`).

**Architecture:** 6 bite-sized, independently verifiable TDD tasks following the approved design spec [2026-12-06-p5-5b-range-asof-join-rf-profiling-design.md](../specs/2026-12-06-p5-5b-range-asof-join-rf-profiling-design.md) (with all 10 independent `pro` Builder Check findings resolved).

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), RocksDB (`PerfContext`), GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), pytest + `psycopg` (`e2e_pytest`).

---

### Task 1: `PhysicalRangeJoin` Plan Node, Optimizer Lowering, Interval-Tree Execution Engine & Spill/Parallel Support

**Files:**
- Modify: `CMakeLists.txt` (register `src/execution/operators/range_join.cpp` and `tests/unit/phase5_5b_test.cpp`)
- Modify: `src/planner/physical_plan.hpp` (`PhysicalPlanKind::RANGE_JOIN`, `RangeJoinMode`, `PhysicalRangeJoinNode`, `ForEachPhysicalNodeExpr`)
- Modify: `src/planner/physical_planner.cpp` (`AnnotateNodeCost` with `semi_uses_right = true`)
- Modify: `src/planner/explain.cpp` (`FormatNodeLine` for `RANGE_JOIN`)
- Modify: `src/execution/aqe_safety_gates.cpp` (`IsSubtreeSafeForEmptyBuildSkip`)
- Modify: `src/optimizer/cost_model_physical.cpp` (`EstimatePhysicalNode`, `ResolvePhysicalColumnSourcesImpl`, `PhysicalSubtreeHasParallelSource`)
- Modify: `src/optimizer/physical_join_lowering.cpp` (pure non-equi `INTERVAL`/`SINGLE_INEQ` & Candidate 4 equi+band recognition)
- Modify: `src/execution/operators/join_operators.hpp` (`RangeJoinState`, `RangeJoinBuildSink`, `RangeJoinProbeOp`)
- Create: `src/execution/operators/range_join.cpp`
- Modify: `src/execution/pipeline_builder.cpp` (`BuildPipelineChain`, `BuildRootComponents` for `RANGE_JOIN`)
- Create: `tests/unit/phase5_5b_test.cpp`

**Key Contracts:**
- Never drop `FLOAT8 NaN` (use `CompareNonNullPgValues`/`CompareSortValues` PG total order everywhere).
- Flat array-backed Max-Hi Segment Tree (`std::vector<uint32_t>` row indices, tracked in `MemoryTracker`) guaranteeing $O(\log M + K)$ even with spanning `[0, +Inf]` intervals.
- Handle empty intervals (`build_lo > build_hi`, or `build_lo == build_hi && (lo_op == GT || hi_op == LT)`) cleanly (retained for `RIGHT`/`FULL` unmatched `Drain()`).
- Out-of-core block-spill (`build_block <= eff_wm / 4`, `probe_buf <= eff_wm / 4`, persistent per-block `build_matched` bitsets) + parallel probe (`SupportsParallel() == true` when `!spilled`).

- [ ] **Step 1 (TDD RED):** Create `tests/unit/phase5_5b_test.cpp` with `Phase55bTest.RangeJoinSingleIneqIntervalEquiBandSpillAndParallelParity` (registered in `CMakeLists.txt`); verify RED compile failure.
- [ ] **Step 2:** Implement `PhysicalRangeJoinNode`, optimizer recognition/costing, `RangeJoinState`/`RangeJoinBuildSink`/`RangeJoinProbeOp` in `src/execution/operators/range_join.cpp`, and `PipelineBuilder` / `Explain` / `AQE` wiring.
- [ ] **Step 3 (GREEN + Commit):** Build `rocksql_unit_tests` (0 warnings), verify `rg -n "dynamic_cast" src/execution/pipeline.cpp` == 0, run `ctest --test-dir build -R "Phase55bTest|Join|Window" --output-on-failure`, commit Task 1 locally.

---

### Task 2: `PhysicalAsOfJoin` PG-Standard `LATERAL ... LIMIT 1` Recognition & Streaming $O(1)$-RAM Two-Pointer Engine

**Files:**
- Modify: `CMakeLists.txt` (register `src/execution/operators/asof_join.cpp`)
- Modify: `src/planner/physical_plan.hpp` (`PhysicalPlanKind::ASOF_JOIN`, `PhysicalAsOfJoinNode`, `ForEachPhysicalNodeExpr`)
- Modify: `src/planner/physical_planner.cpp` (`AnnotateNodeCost` with `semi_uses_right = false`)
- Modify: `src/planner/explain.cpp` (`FormatNodeLine` for `ASOF_JOIN`)
- Modify: `src/execution/aqe_safety_gates.cpp` (`IsSubtreeSafeForEmptyBuildSkip`)
- Modify: `src/optimizer/cost_model_physical.cpp` (`EstimatePhysicalNode`, `ResolvePhysicalColumnSourcesImpl`, `PhysicalSubtreeHasParallelSource`)
- Modify: `src/optimizer/subquery_decorrelate.cpp` (`IsCanonicalAsOfLateral` guard keeping canonical As-Of `LogicalDependentJoin` intact before Case 2 Neumann-Kemper unnesting)
- Modify: `src/optimizer/physical_optimizer.cpp` (`TryLowerAsOfJoin` inside `LogicalPlanKind::DEPENDENT_JOIN`, unwrapping `Subquery -> Limit(1) -> [StripProjection] -> Sort -> [InnerProjection] -> Filter(s)`, wrapping `PhysicalSortNode` with `nulls_first = !preceding` only when not already satisfied, and optional post-join `PhysicalProjectionNode`)
- Modify: `src/execution/operators/join_operators.hpp` (`PhysicalAsOfJoinSource`)
- Create: `src/execution/operators/asof_join.cpp`
- Modify: `src/execution/pipeline_builder.cpp` (`BuildPipelineChain`, `BuildRootComponents` for `ASOF_JOIN`, forwarding `left_guards`/`right_guards`)
- Modify: `tests/unit/phase5_5b_test.cpp`

**Key Contracts:**
- Zero custom SQL syntax: matches standard PG `INNER`/`LEFT JOIN LATERAL (SELECT ... FROM rhs WHERE [equi] AND r.ts <=|<|>=|> l.ts ORDER BY r.ts DESC|ASC [, tie_breakers...] LIMIT 1) ON true`.
- Preserves exact PG `FLOAT8 NaN` total ordering, `NULL` isolation, duplicate-`r_asof` tie-breaker winner semantics (first row in equal-`r_asof` group wins), and $O(1)$ operator RAM (100% out-of-core spill safe via `PhysicalSortNode`).

- [ ] **Step 1 (TDD RED):** Add `Phase55bTest.AsOfJoinLateralAllOpsTieBreakersSortElimAndSpillParity` to `tests/unit/phase5_5b_test.cpp`; verify RED failure (`EXPLAIN` does not show `AsOfJoin`).
- [ ] **Step 2:** Implement `IsCanonicalAsOfLateral`, `TryLowerAsOfJoin`, `PhysicalAsOfJoinNode`, `PhysicalAsOfJoinSource`, and `PipelineBuilder` / `Explain` / `CostModel` wiring.
- [ ] **Step 3 (GREEN + Commit):** Build `rocksql_unit_tests` (0 warnings), run `ctest --test-dir build -R "Phase55bTest|Decorrel|Lateral|MergeJoin" --output-on-failure`, commit Task 2 locally.

---

### Task 3: Enhanced Runtime Filters — Exact `IN`-List / Dense Bitset & Multi-Column Composite Runtime Filters

**Files:**
- Modify: `src/planner/physical_plan.hpp` (extend `RuntimeFilterBuildSpec` & `RuntimeFilterProbeSpec` with `build_key_indices` / `probe_col_indices` / `table_col_indices`)
- Modify: `src/execution/runtime_filter.hpp`
- Modify: `src/execution/runtime_filter.cpp` (exact `IN`-list `<= 128`, dense integer bitset `span <= 4096`, composite tuple filter, Bloom synthesis on parallel `MergeFrom` overflow)
- Modify: `src/execution/operators/hash_join.cpp` (build & merge single-column exact/bitset and non-contiguous multi-column composite RFs across in-memory, parallel Radix, and spilled paths)
- Modify: `src/execution/operators/seq_scan.cpp` (Stage 1 late-mat via `probe_col_indices` + composite `FilterChunkComposite`)
- Modify: `src/execution/operators/index_scan.cpp` (shared RF range/exact-`IN`-list point-lookup helper used by both `ApplyRuntimeFiltersToResolvedRanges` and `ApplyRuntimeFiltersToRangesCopy`, strictly guarded by `spec_.ranges.size() == 1 && (!index || index->is_unique) && eq_prefix.size() + 1 == key_cols.size()`, plus composite `FilterChunkComposite`)
- Modify: `src/execution/operators/multi_index_scan.cpp` (apply single-column and composite `FilterChunk` in `GetData`)
- Modify: `src/planner/explain.cpp` (display composite RF specs cleanly in `EXPLAIN`)
- Modify: `tests/unit/phase5_5b_test.cpp`

- [ ] **Step 1 (TDD RED):** Add `Phase55bTest.RuntimeFilterExactInListDenseBitsetCompositeAndIndexScanPointPush` to `tests/unit/phase5_5b_test.cpp`; verify RED compile failure.
- [ ] **Step 2:** Implement exact `IN`-list, dense bitset, composite `RuntimeFilterState`, `HashJoin` builder/merger, `SeqScan`/`IndexScan`/`MultiIndexScan` probe integration.
- [ ] **Step 3 (GREEN + Commit):** Build `rocksql_unit_tests` (0 warnings), run `ctest --test-dir build -R "Phase55bTest|RuntimeFilter|HashJoin|IndexScan|SeqScan" --output-on-failure`, commit Task 3 locally.

---

### Task 4: Transitive Runtime Filter Pushdown Across Joins, Aggregates & Breakers + AQE-3 DAG Guard

**Files:**
- Modify: `src/optimizer/runtime_filter_pushdown.cpp` (multi-target `TraceProbeColumnToScans`, pass-through across `HashAgg`/`StreamAgg`/`Sort`/`Distinct`/`SortedDistinct`/`Window`/`MergeJoin`/`HashJoin`, downward-only transitive cross-side join propagation respecting C6, and automatic multi-column composite RF emission)
- Modify: `src/execution/pipeline_builder.cpp` (add `&& hj.rf_builds.empty()` to `aqe3_eligible` at line 1305; verify `AddRfProbeDeps` wires all transitively pushed RF producer->consumer DAG edges cleanly)
- Modify: `tests/unit/phase5_5b_test.cpp`

- [ ] **Step 1 (TDD RED):** Add `Phase55bTest.TransitiveRuntimeFilterPushdownJoinsAggsWindowAndCompositeSql` to `tests/unit/phase5_5b_test.cpp`; verify RED failure (`rf_filtered=` missing on transitive upstream scan / below `HashAgg` / composite scan).
- [ ] **Step 2:** Implement multi-target transitive pushdown, composite RF attachment, and AQE-3 DAG guard.
- [ ] **Step 3 (GREEN + Commit):** Build `rocksql_unit_tests` (0 warnings), run `ctest --test-dir build -R "Phase55bTest|Phase54bTest|Phase45b|RuntimeFilter" --output-on-failure`, commit Task 4 locally.

---

### Task 5: Fine-Grained `EXPLAIN (ANALYZE, BUFFERS)` Profiling (`cpu`/`io`/`lock`, RocksDB BlockCache/`MultiGet`, Spill Compression Ratio)

**Files:**
- Create: `src/execution/perf_profiler.hpp` (`ScopedRocksPerfGuard`, strictly zero-overhead when `collect_telemetry == false`)
- Modify: `src/parser/ast.hpp` (`ast::ExplainStmt::buffers`)
- Modify: `src/parser/parse_stmt.cpp` (`ParseExplainStmt` accepting `BUFFERS`, rejecting `BUFFERS` without `ANALYZE`)
- Modify: `src/binder/bound_stmt.hpp` & `src/binder/binder.cpp` (`BoundExplainStmt::buffers`)
- Modify: `src/server/session_ddl.cpp` (`ExecuteExplain` forwarding `buffers`)
- Modify: `src/planner/physical_plan.hpp` (extend `OperatorTelemetry`)
- Modify: `src/planner/explain.hpp` & `src/planner/explain.cpp` (`show_buffers` parameter, trailing ` (ratio=X.Xx)`, `(cpu=...ms io=...ms lock=...ms)`, `(storage: cache_hit=... cache_miss=... read=... multiget=.../...)`)
- Modify: `src/execution/pipeline.hpp` & `src/execution/pipeline.cpp` (`PipelineTelemetryTable::AddProfileStats`)
- Modify: `src/execution/operators/scan_operators.hpp`, `seq_scan.cpp`, `index_scan.cpp`, `multi_index_scan.cpp` (wire `ScopedRocksPerfGuard` + `multiget_calls`/`multiget_keys`, flushing on EOF & early `Close()`)
- Modify: `src/execution/operators/join_operators.hpp`, `index_nested_loop_join.cpp` (forward `telemetry_, inner_plan_node_` + BKA `MultiGet` + `ScopedRocksPerfGuard`)
- Modify: `src/execution/operators/dml_operators.hpp`, `lock_rows.cpp`, `src/execution/pipeline_builder.cpp` (wire `telemetry_, plan_node_` onto `PhysicalLockRows` for `AcquireRowLock` `lock_wait_ms`)
- Modify: `tests/unit/phase5_5b_test.cpp`

- [ ] **Step 1 (TDD RED):** Add `Phase55bTest.ExplainAnalyzeBuffersCpuIoLockCacheMultiGetAndSpillRatio` to `tests/unit/phase5_5b_test.cpp`; verify RED failure (`EXPLAIN (ANALYZE, BUFFERS)` rejected by parser).
- [ ] **Step 2:** Implement `ScopedRocksPerfGuard`, parser/binder `BUFFERS` option, telemetry plumbing across scan/INLJ/LockRows operators, and backward-compatible `FormatExplainTree` annotations.
- [ ] **Step 3 (GREEN + Commit):** Build `rocksql_unit_tests` (0 warnings), run `ctest --test-dir build -R "Phase55bTest|Explain|Phase51a|LockRows" --output-on-failure`, commit Task 5 locally.

---

### Task 6: Phase 5.5b Integration & Live Wire E2E Suites, Roadmap Completion, Independent `pro` Review & Final Verification Gate

**Files:**
- Modify: `CMakeLists.txt` (register `tests/integration/phase5_5b_integration_test.cpp`)
- Create: `tests/integration/phase5_5b_integration_test.cpp`
- Create: `tests/e2e/test_phase5_5b_range_asof_rf_profiling.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` (check off lines 74–76 and mark Phase 5.5b `[x] Done` on line 172 — completing 100% of the Executor v2 Roadmap!)

- [ ] **Step 1:** Create `tests/integration/phase5_5b_integration_test.cpp` and `tests/e2e/test_phase5_5b_range_asof_rf_profiling.py`; update roadmap.
- [ ] **Step 2:** Build all targets (0 warnings), run new integration & E2E tests, commit Task 6 locally.
- [ ] **Step 3:** Dispatch independent `pro` whole-branch code reviewer (`research` subagent) covering Phase 5.5b commits; fix any Critical/Important findings in one TDD pass and commit locally.
- [ ] **Step 4 (Final Verification Gate — strictly AFTER final commit):**
  1. `rg -n "dynamic_cast" src/execution/pipeline.cpp` -> **0 matches**
  2. `cmake --build build -j 4` -> **0 warnings / 0 errors**
  3. `ctest --test-dir build -LE e2e -j 4 --output-on-failure` -> **100% PASS**
  4. `ctest --test-dir build -L e2e --output-on-failure` -> **100% PASS**
