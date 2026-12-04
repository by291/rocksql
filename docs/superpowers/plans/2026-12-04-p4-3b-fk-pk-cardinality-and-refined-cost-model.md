# Phase 4.3b: FK-PK Cardinality & Storage / Memory / Parallel-Aware Cost Model — Implementation Plan

> **For agentic workers:** Execute via strict TDD (RED -> GREEN -> feature-grouped commit) with clean logical blank lines and detailed English comments explaining invariants. Never run `git push`.

**Goal:** Implement Phase 4.3b of RockSQL's Optimizer v2 roadmap — FK-PK referential-integrity join cardinality estimation, `ColumnStats::avg_width` + row-width/RocksDB LSM storage costing, base-16 `work_mem` spill cliffs with width-aware build-side selection, DOP/`CombineWorkerSinks` parallel cost modeling + PG parallel cost GUCs, and `TABLE_FUNC`/`SET_OP` cardinality calibration.

**Architecture:** Share one canonical selectivity/cardinality/cost engine across `LogicalPropertyDeriver`, `CostModel::EstimateLogicalPlan`, `join_order.cpp`, `index_selection.cpp`, `physical_planner.cpp`, and `CostModel::EstimatePhysicalNode`, keeping backward-compatible narrow/in-memory/sequential scalar defaults so existing baseline tests exhibit zero drift.

**Tech Stack:** C++20, RocksDB, `nlohmann/json`, GoogleTest, Python `pytest` + `psycopg` (zero new dependencies).

---

### Task 1: `ColumnStats::avg_width` Collection, Persistence & Tuple Width Helpers

**Files:**
- Modify: `src/catalog/catalog_types.hpp`
- Modify: `src/catalog/catalog_codec.cpp`
- Modify: `src/server/stats_analyzer.cpp`
- Modify: `src/optimizer/cost_model.hpp`
- Modify: `src/optimizer/cost_model.cpp`
- Create: `tests/unit/phase4_3b_cost_and_fk_test.cpp`
- Modify: `CMakeLists.txt`

**Steps:**
1. Create `tests/unit/phase4_3b_cost_and_fk_test.cpp` (register in `CMakeLists.txt`) with RED test `AvgWidthAnalyzePersistenceAndTupleWidthHelpers`:
   - `ANALYZE` across fixed-width types (`INT4`, `INT8`, `BOOLEAN`, `UUID`, `NUMERIC`, `TIMESTAMP`), narrow `TEXT`, wide `> 1024B` `TEXT`/`JSONB`, `ARRAY`, `STRUCT`, and all-NULL column.
   - Persist & reopen `Database` verifying `avg_width` roundtrip; deserialize legacy JSON omitting `"avg_width"` -> `0`; reject corrupt negative/`> 1<<24` `avg_width`.
   - Verify `EstimateTableRowWidthBytes`, `EstimateSchemaRowWidthBytes`, and `EstimateIndexKeyWidthBytes` (wide table vs narrow secondary index).
2. Watch test fail RED.
3. Implement `ColumnStats::avg_width = 0`, `ValidateAndNormalizeTableStats` check, `SerializeTableStatsJson` / `DeserializeTableStatsJson` (passing `avg_width` at `catalog_codec.cpp:1876`), `ValueByteWidth` (using `v.GetJsonb()`) in `AnalyzeSingleTable`, and `DefaultTypeWidthBytes` / `Estimate*WidthBytes` in `cost_model.{hpp,cpp}`.
4. Build (0 warnings) & run `Phase43bCostAndFkTest|StatsAnalyzeTest|StatsCostUnitTest` -> verify GREEN.
5. Commit: `feat(stats): collect and persist ColumnStats avg_width with tuple width estimators`

---

### Task 2: Unified FK-PK Referential-Integrity Join Cardinality Estimation

**Files:**
- Modify: `src/optimizer/selectivity_estimator.hpp`
- Modify: `src/optimizer/selectivity_estimator.cpp`
- Modify: `src/optimizer/cost_model.hpp`
- Modify: `src/optimizer/cost_model.cpp`
- Modify: `src/optimizer/logical_properties.cpp`
- Modify: `src/optimizer/join_order.cpp`
- Modify: `src/planner/physical_planner.cpp`
- Modify: `tests/unit/phase4_3b_cost_and_fk_test.cpp`

**Steps:**
1. Add RED test `FkPkJoinCardinalityCompositeFilteredMvccAndParity` in `tests/unit/phase4_3b_cost_and_fk_test.cpp`:
   - Composite FK `(a, b) REFERENCES parent(a, b)` (`N_parent = 500`, `ndv(a) = 100`, `ndv(b) = 100`, `R_child = 10,000`): join estimate MUST be `~10,000` (not `500`), across `LogicalPropertyDeriver`, `EstimateLogicalPlan`, `PhysicalHashJoinNode`, `PhysicalMergeJoinNode`, and `PhysicalNestedLoopJoinNode`.
   - Filtered parent (`R_parent = 50`) -> `~1,000`; parent fanout (`R_parent = 1,500`) -> `~30,000`; nullable FK (`20%` NULL `MATCH SIMPLE`) -> `~8,000`.
   - Self-FK (`emp e JOIN emp m ON e.mgr_id = m.id`) works cleanly across distinct `scan_instance_id`s.
   - MVCC guard: FK with `created_commit_ts > snapshot_read_ts` is ignored by older snapshot.
   - Soundness guards: contradictory pinned constants return `0.0`; both-sides-pinned composite FK prefix does NOT over-divide by `1 / N_parent`; `IS NOT DISTINCT FROM` (`null_safe == true`) is excluded from FK-PK; lossy narrowing cast (`INT8::INT4 = pk.id`) is excluded from FK-PK.
2. Watch test fail RED.
3. Implement `EquiJoinPairSpec`, `UnwrapLosslessJoinColRef`, `EstimateEquiJoinPairsSelectivity` (with stack-local `table_id` memoization & zero-copy `parent_src->table_stats`), and plumb `catalog` + `snapshot_read_ts` into `EstimateJoinStepT`, `LogicalPropertyDeriver::ComputeNode(JOIN)`, `CostModel::EstimateLogicalJoinStep`, `CostModel::EstimateLogicalJoinBaseline`, `CostModel::EstimatePhysicalNode(HASH_JOIN/MERGE_JOIN)`, `join_order.cpp`, and `physical_planner.cpp`.
4. Build (0 warnings) & run `Phase43bCostAndFkTest|Phase43a|Phase42|OptimizerTest|LogicalPropertiesTest` -> verify GREEN.
5. Commit: `feat(optimizer): add MVCC-safe FK-PK referential-integrity join cardinality estimation`

---

### Task 3: Row-Width, RocksDB LSM, `work_mem` Spill Cliffs, Build Orientation & DOP/`Combine` Cost Model + Parallel GUCs

**Files:**
- Modify: `src/optimizer/optimizer_context.hpp`
- Modify: `src/server/session_guc.cpp`
- Modify: `src/optimizer/cost_model.hpp`
- Modify: `src/optimizer/cost_model.cpp`
- Modify: `src/optimizer/selectivity_estimator.hpp`
- Modify: `src/optimizer/selectivity_estimator.cpp`
- Modify: `src/optimizer/index_selection.cpp`
- Modify: `src/optimizer/join_order.cpp`
- Modify: `src/planner/physical_planner.cpp`
- Modify: `tests/unit/phase4_3b_cost_and_fk_test.cpp`

**Steps:**
1. Add RED tests in `tests/unit/phase4_3b_cost_and_fk_test.cpp`:
   - `RowWidthLsmPointGetAndCoveringIndexSelection`: wide-row (`2KB` payload) covering `IndexScan` beats `SeqScan` even at 30% selectivity; PK `Point-Get` priced lower than iterator range seek; narrow-row (`<= 64B`) baseline scalar formulas remain bit-identical.
   - `WorkMemSpillCliffsBuildOrientationAndTopNFallback`:
     - Under `SET work_mem = '64kB'`: wide `100`-row input vs narrow `150`-row input flips `HashJoin` Build side to the narrow `150`-row input (avoiding spill!).
     - Spilled `HashJoin` vs pre-sorted indexed `MergeJoin` / `INLJ` flips cleanly under tight `work_mem`.
     - Low-cardinality `HashAgg` (`10` groups on 50k rows) does NOT false-spill; high-cardinality `HashAgg`/`Distinct` (`out_rows * width > work_mem`) DOES spill.
     - External `Sort` spill under `work_mem = '64kB'` flips `ORDER BY` to index-ordered scan; `TopN` falls back to external `Sort` when `min(rows, fetch_k) * width > work_mem`.
   - `ParallelDopCombineSpeedupAndParallelCostGucs`:
     - `SET`/`SHOW`/`RESET [ALL]` + `22023` rejection + savepoint rollback for `parallel_setup_cost` and `parallel_tuple_cost`.
     - Large (`>= 4096` rows) `SeqScan` / `HashAgg` (without `DISTINCT` agg) / in-memory `HashJoin` decrease cost with `max_parallel_workers_per_gather = 4` vs `0`; `HashAgg` with `COUNT(DISTINCT ...)` and spilled `HashJoin` probe do NOT receive parallel speedup; `LIMIT 10` over large `SeqScan` has `startup_cost == 0.0`.
2. Watch tests fail RED.
3. Implement:
   - New `CostParameters` fields (`parallel_setup_cost`, `parallel_tuple_cost`, `baseline_row_width_bytes`, `row_width_cost_weight`, `point_get_cost`, `spill_io_penalty`, `parallel_efficiency`, `min_parallel_rows`) + `session_guc.cpp` wiring.
   - `JoinCostContext` + `PlanTreeShape::{row_width_bytes, parallel_eligible}` in `join_order.cpp`.
   - Width/LSM-aware `EstimateSeqScanCost`, `EstimateIndexScanCost`, `EstimateInljCost`, base-16 Grace-Hash spill + both-orientation build selection (`left_is_build` in `EstimateJoinStepT`, `LowerJoinNode`, `join_order.cpp`), `out_rows`-gated `HashAgg`/`Distinct` spill, `Sort`/`TopN` spill, `LogicalLimit(LogicalSort)` -> `TopN` parity, and `SubtreeHasParallelSource` + DOP/`CombineWorkerSinks` speedup.
   - Plumb width/spill/DOP through `index_selection.cpp` (`SelectBestIndexForGetFilter`, `BuildIndexCandidateForOrder`) and `physical_planner.cpp` (`ComputeEffectiveOrderedCost`, `LowerGetLeaf`, `LowerJoinNode`, `LowerInljNode`).
4. Build (0 warnings) & run `Phase43b|OptimizerContextRewriteLoopTest|AggJoinSpillTest|MergeJoinTest|SortElimTest|TopNTest|InljTest|OptimizerGucTest|StatsCostUnitTest` -> verify 100% GREEN (including zero regression on `AggJoinSpillTest`!).
5. Commit: `feat(optimizer): add row-width LSM, work_mem spill cliffs, build orientation, and DOP parallel cost model`

---

### Task 4: `TABLE_FUNC` & `SET_OP` Cardinality and Stat Propagation Calibration

**Files:**
- Modify: `src/optimizer/selectivity_estimator.hpp`
- Modify: `src/optimizer/selectivity_estimator.cpp`
- Modify: `src/optimizer/logical_properties.cpp`
- Modify: `src/optimizer/cost_model.cpp`
- Modify: `tests/unit/phase4_3b_cost_and_fk_test.cpp`

**Steps:**
1. Add RED test `TableFuncAndSetOpCalibrationLogicalAndPhysical` in `tests/unit/phase4_3b_cost_and_fk_test.cpp`:
   - `generate_series(1, 5000)` -> exact `5000.0` rows, `non_null`, strict `UniqueKey`, `ColumnStats{ndv=5000, min=1, max=5000}` in BOTH `LogicalPropertyDeriver` and physical `EXPLAIN` + `ResolvePhysicalColumnSources`.
   - `generate_series(10, 1, -3)` -> `4.0`; `generate_series(10, 1)` -> `0.0` (`known_empty`); `generate_series(1, NULL)` -> `0.0` (`known_empty`); `generate_series(1, 5, 0)` -> `!known_empty` (runtime `22003` preserved!).
   - `unnest(ARRAY[1, 2, 3, 4])` -> `4.0`; `unnest(NULL::INT[])` -> `0.0` (`known_empty`); `unnest(ARRAY[]::INT[])` -> `0.0` (`known_empty`); `unnest(ARRAY[1/0])` -> `!known_empty` (fault preserved!).
   - `INTERSECT` / `EXCEPT` on analyzed tables (including multi-column `ndistinct` + empty/sub-1.0 row inputs without UB) match between logical and physical plans.
2. Watch test fail RED.
3. Implement `EstimateTableFuncProperties` and `EstimateSetOpRows` in `selectivity_estimator.{hpp,cpp}` and wire into `logical_properties.cpp` and `cost_model.cpp` (`EstimateLogicalPlan`, `EstimatePhysicalNode`, `ResolvePhysicalColumnSourcesImpl`).
4. Build (0 warnings) & run `Phase43b|LogicalPropertiesTest|SetOpsTest|ArrayStructTest|Phase42b` -> verify GREEN.
5. Commit: `feat(optimizer): calibrate TABLE_FUNC and SET_OP cardinality and column stat propagation`

---

### Task 5: Integration Suite, Live TCP E2E Test, Roadmap Sync & Independent `pro` Review Gate

**Files:**
- Create: `tests/integration/phase4_3b_integration_test.cpp`
- Create: `tests/e2e/test_cost_model_fk.py`
- Modify: `CMakeLists.txt`
- Modify: `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`

**Steps:**
1. Write `tests/integration/phase4_3b_integration_test.cpp` covering end-to-end `EXPLAIN` plan shifts & result parity:
   - Composite FK join cardinality & DP join ordering.
   - Wide-table covering `IndexScan` vs `SeqScan`.
   - `SET work_mem = '64kB'` triggering width-aware `HashJoin` build flip & `HashJoin -> MergeJoin/INLJ` flip.
   - `SET max_parallel_workers_per_gather` + `parallel_setup_cost` / `parallel_tuple_cost` plan shifts & Prepared Generic Plan Cache invalidation.
   - `generate_series(1, 5000)` join build-side flip & `DISTINCT` elimination over `generate_series`.
2. Write live TCP E2E test `tests/e2e/test_cost_model_fk.py` (`psycopg`).
3. Register `phase4_3b_integration_test.cpp` in `CMakeLists.txt` and mark Phase 4.3b + remaining Section 2.3 items `[x] Done` in `docs/superpowers/specs/2026-12-03-optimizer-v2-roadmap-and-refactoring.md`.
4. Build (0 warnings), verify new integration & E2E tests pass, commit: `test(optimizer): add Phase 4.3b integration/E2E suites and mark roadmap 4.3b complete`.
5. Dispatch independent `pro` whole-branch code reviewer across all Phase 4.3b commits; fix any Critical/Important findings in one TDD commit; re-run full verification gate (`cmake --build build -j 4`, `ctest -LE e2e`, `ctest -L e2e`) strictly after the final edit.
