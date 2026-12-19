# Spatial Stage 3B — Native Parallel `SPATIAL_JOIN` & CBO Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver RockSQL's native parallel, block-spillable `SPATIAL_JOIN` physical operator (`INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI` across all 12 spatial predicates) and full CBO integration (2D Grid × 2D Grid join selectivity, `EstimateSpatialJoinCost`, typmod-safe DPhyp join reordering, and 4-way/6-way physical lowering) with zero prebuilt spatial index required.

**Architecture:** Mirror `PhysicalRangeJoinNode` / `range_join.cpp` (`children[0]`=Build, `children[1]`=Probe, flipped physical `join_type` when `output_build_first == false`, lock-free parallel in-memory probe with atomic `build_matched` + coordinator `Drain()`, and frame-aligned `BuildBlockDesc` + `SpillStream` block spill under `OperatorMemoryPool`). Reuse Stage 2A's flat `StrTree` (`src/common/types/str_tree.{hpp,cpp}`), Stage 1B's worker-local `PreparedGeometryLruCache` (`src/common/types/geometry_geos.{hpp,cpp}`), and Stage 3A's `16×16` `SpatialColumnStats` grids (`selectivity_spatial.cpp`), while consolidating `SpatialPredKind`/`SpatialPredSpec` into `src/common/base/index_enums.hpp`.

**Tech Stack:** C++20, RocksDB/PAX HTAP engine, `StrTree`, `GEOS::geos_c` (firewalled in `geometry_geos.cpp`), `OperatorMemoryPool` / `SpillStream`, GoogleTest / CTest, `scripts/check_layer_deps.py`.

**Spec:** [docs/superpowers/specs/2026-12-19-spatial-stage-3b-spatial-join-design.md](../specs/2026-12-19-spatial-stage-3b-spatial-join-design.md)

## Global Constraints

- **RockSQL C++20 Style (`docs/development/conventions.md`):** Always brace `if`/`else`/`for`/`while`; descriptive identifiers; sorted `#include` groups with canonical `src/`-relative paths; full file banners & section dividers; logical blank lines and detailed explanatory comments; `[[nodiscard]]` and `noexcept` where appropriate; `ankerl::unordered_dense` in `src/optimizer/` (zero `std::map`/`std::set`).
- **Compile-Firewall Invariants (`python3 scripts/check_layer_deps.py` must exit `0`, 0 SCCs):**
  - `<geos_c.h>` stays strictly confined to `src/common/types/geometry_geos.cpp`.
  - `src/execution/operators/spatial_join.*` includes only `common/types/*`, `execution/*`, `plan/*` — NEVER `src/spatial_index/`, `src/optimizer/`, `src/binder/`, `src/parser/`, or `<rocksdb/...>`.
  - Zero `dynamic_cast<...>`, zero new `thread_local`, zero `phase*` test filenames or commit messages.
- **TU-Size Discipline (`<= 2,500` LOC):** Keep `src/plan/explain.cpp`, `src/optimizer/cbo/cost_model_physical.cpp`, `src/optimizer/physical/physical_join_lowering.cpp`, and `src/execution/operators/spatial_join*.cpp` cleanly under 2,500 LOC.
- **Flipped Physical `join_type` Convention:** Identical to `PhysicalHashJoinNode` and `PhysicalRangeJoinNode` — when logical right is Build (`output_build_first == false`), `join_type` is flipped (`LEFT <-> RIGHT`). Everywhere downstream: `build_outer = (join_type == JoinType::LEFT || join_type == JoinType::FULL)` and `probe_outer = (join_type == JoinType::RIGHT || join_type == JoinType::FULL)`; `SEMI`/`ANTI` pin logical right as Build (`output_build_first == false`, `build_outer == false`, `probe_outer == false`).
- **Grouped Conventional Commits:** Commit each task cleanly (`feat(...)`, `fix(...)`, `test(...)`), never meaningless `phase*` commit messages.

## Review Focus

1. **Multi-tenant per-tenant SRID with `residual_condition`:** `ON a.tenant = b.tenant AND ST_Intersects(a.g, b.g)` where tenant 1 is `SRID=4326` and tenant 2 is `SRID=3857` MUST succeed without false `22023`, while pure `ON ST_Intersects(a.g, b.g)` on the same data MUST raise `22023` (tested in Tasks 2 & 5).
2. **`SEMI` / `ANTI` across spilled build blocks:** A probe row matching in Build Block 0 MUST NOT be emitted again in Block 1 (`SEMI`) and MUST stay suppressed (`ANTI`), while `LEFT`/`FULL` unmatched build rows track per-block `spilled_build_matched` accurately (tested in Tasks 2 & 5).
3. **`ST_Equals(EMPTY, EMPTY)` & `ST_DWithin` special radii (`NaN`, `< 0`, `+Inf`, `NULL`, probe-column):** `EMPTY` build rows live in `empty_row_ids` so `ST_Equals(EMPTY, EMPTY)` matches accurately across in-memory and spilled modes; `NaN` raises `22023` iff build has any non-NULL geometry; `NULL` radius never faults; `+Inf` matches all non-empty build rows (tested in Tasks 2 & 5).
4. **Antimeridian `ST_DWithinSphere` 2-box deduplication:** A build geometry spanning `±180°` returned by both halves of `ExpandBBoxSpherical` MUST be deduplicated so each `(build, probe)` pair is emitted at most once (tested in Tasks 2 & 5).
5. **Typmod-safe vs unsafe `JoinHypergraph` pinning:** Matching non-zero typmod SRIDs (`GEOMETRY(Point, 4326)` × `GEOMETRY(Polygon, 4326)`) on non-`DWITHIN_SPHERE` `INNER` joins reorder freely under DPhyp, whereas bare `GEOMETRY` (`srid = 0`), `ST_DWithinSphere`, and non-const `ST_DWithin` stay `is_pinned_atomic = true` (tested in Tasks 4 & 5).

---

### Task 1: Shared Spatial Predicate Metadata, `PhysicalSpatialJoinNode` IR, `spatial.enable_join` GUC, Telemetry & `EXPLAIN`

**Files:**
- Modify: `src/common/base/index_enums.hpp:395-408`
- Modify: `src/spatial_index/spatial_segment.hpp:45-62`
- Modify: `src/storage/scan_predicate.hpp:220-238`
- Modify: `src/optimizer/cbo/selectivity_spatial.cpp:45-85`
- Modify: `src/optimizer/physical/physical_spatial_candidates.cpp:60-100`
- Modify: `src/execution/operators/seq_scan.cpp:478-520`
- Modify: `src/plan/physical_plan.hpp:105-165, 615-640, 1025-1035, 1795-1820`
- Modify: `src/plan/explain.cpp:1255-1285, 2170-2205`
- Modify: `src/execution/pipeline.hpp:105-120`
- Modify: `src/execution/telemetry.cpp:245-265`
- Modify: `src/optimizer/optimizer_context.hpp:125-140`
- Modify: `src/server/guc_registry.cpp:995-1015`
- Modify: `src/optimizer/physical/physical_planner.cpp:125-170`
- Modify: `src/execution/aqe_safety_gates.cpp:310-345`
- Modify: `src/server/plan_cache_manager.cpp:205-240`
- Modify: `src/execution/pipeline_builder.cpp:610-625`
- Modify: `src/execution/pipeline_builder_joins.cpp:205-260`
- Modify: `src/optimizer/cbo/cost_model_physical.cpp:775-810, 1595-1675, 2220-2250`
- Test: `tests/unit/spatial_plan_explain_test.cpp`

**Interfaces:**
- Consumes: `MergeUniformSrid` (`src/common/types/geometry_types.hpp`), `detail::EqualsAsciiIgnoreCase` (`src/common/base/index_enums.hpp`).
- Produces:
  - `rocksql::SpatialPredKind`, `rocksql::SpatialPredSpec`, `rocksql::kSpatialPredTable`, `rocksql::LookupSpatialPredSpec(std::string_view, size_t)`, `rocksql::FlipSpatialPredKind(SpatialPredKind)`, `rocksql::SpatialPredSqlName(SpatialPredKind)` in `src/common/base/index_enums.hpp`.
  - `PhysicalPlanKind::SPATIAL_JOIN` & `PhysicalSpatialJoinNode` in `src/plan/physical_plan.hpp`.
  - `OperatorTelemetry::spatial_prepared_hits` & `PipelineTelemetryTable::AddSpatialJoinStats(...)`.
  - `OptimizerToggles::enable_spatial_join` & GUC `spatial.enable_join` (default `on`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/spatial_plan_explain_test.cpp`**

Add tests `SpatialPredSpecSharedLookupAndFlip` (verifying all 12 entries via `LookupSpatialPredSpec`, `FlipSpatialPredKind`, `SpatialPredSqlName`), `SpatialJoinExplainAndTelemetryFormatting` (constructing a `PhysicalSpatialJoinNode` for 2-arg `INTERSECTS`, 2-arg `BBOX_OVERLAPS`, and 3-arg `DWITHIN` with residual + `OperatorTelemetry` with `spatial_prepared_hits = 42` and asserting `ExplainPhysicalPlan` contains `SpatialJoin [INNER]`, `ST_Intersects`, `&&`, `ST_DWithin`, `residual=`, and `prepared_hits=42`), and `SpatialEnableJoinGucRoundTrip` (verifying `SET spatial.enable_join = off/on` updates `OptimizerToggles::enable_spatial_join`).

- [ ] **Step 2: Run targeted build & verify tests fail to compile**

Run: `cmake --build build --target rocksql_frontend_opt_tests -j8`
Expected: FAIL (`LookupSpatialPredSpec` / `PhysicalSpatialJoinNode` / `enable_spatial_join` undefined).

- [ ] **Step 3: Consolidate `SpatialPredKind` & `SpatialPredSpec` in `src/common/base/index_enums.hpp` and clean up Stage 3A duplicates**

1. Move `enum class SpatialPredKind : uint8_t` from `src/plan/physical_plan.hpp` into `src/common/base/index_enums.hpp` and add `SpatialPredSpec`, `kSpatialPredTable` (12 entries), `LookupSpatialPredSpec`, `FlipSpatialPredKind`, `SpatialPredSqlName`.
2. Remove duplicated local `SpatialPredSpec` / `kSpatialPredTable` / `LookupSpatialPredSpec` from `selectivity_spatial.cpp`, `physical_spatial_candidates.cpp`, and `seq_scan.cpp`, replacing calls with `rocksql::LookupSpatialPredSpec`.
3. Forward `CombineSridSummary` in `src/spatial_index/spatial_segment.hpp` to `MergeUniformSrid`, and tighten `require_block_contains_query && sp.box_count == 1u` in `src/storage/scan_predicate.hpp`.

- [ ] **Step 4: Add `PhysicalSpatialJoinNode`, telemetry, `EXPLAIN`, GUC, and exhaustive `PhysicalPlanKind::SPATIAL_JOIN` cases**

1. Add `PhysicalPlanKind::SPATIAL_JOIN` and `PhysicalSpatialJoinNode` in `src/plan/physical_plan.hpp` (flipped physical `join_type`, `pred_kind`, `build_geom_expr`, `probe_geom_expr`, `probe_radius_expr`, `residual_condition`, `output_build_first`, `children = {build, probe}`), plus `ForEachPhysicalNodeExpr` case and `OperatorTelemetry::spatial_prepared_hits`.
2. Add `PipelineTelemetryTable::AddSpatialJoinStats` in `pipeline.hpp` / `telemetry.cpp`.
3. Add `EXPLAIN` node rendering and `prepared_hits` analyze formatting in `src/plan/explain.cpp`.
4. Add `OptimizerToggles::enable_spatial_join = true` in `optimizer_context.hpp` (including `operator==` / hash) and register `spatial.enable_join` in `guc_registry.cpp`.
5. Wire `PhysicalPlanKind::SPATIAL_JOIN` in `physical_planner.cpp` (row width), `aqe_safety_gates.cpp` (purity/fault gate mirroring `RANGE_JOIN`), `plan_cache_manager.cpp` (shape hash), `pipeline_builder.cpp` (dispatch to `LowerJoinNode`), `pipeline_builder_joins.cpp` (placeholder `Status::NotImplemented("SPATIAL_JOIN lowering implemented in Task 2")` so all binaries link cleanly), and `cost_model_physical.cpp` (`ResolvePhysicalColumnSourcesImpl` pinned-constant clearing under flipped physical `join_type`, placeholder `EstimatePhysicalNode` & `PhysicalSubtreeHasParallelSource` upgraded in Task 3).

- [ ] **Step 5: Build, run unit tests & firewall check**

Run:
- `cmake --build build --target rocksql_frontend_opt_tests rocksql_execution_tests rocksql_engine_unit_tests -j8`
- `ctest --test-dir build --output-on-failure -R "SpatialPlanExplain|SpatialOptimizer|ColumnarPax|GucRegistry" -j4`
- `python3 scripts/check_layer_deps.py`
Expected: 100% PASS, 0 warnings in `src/`, `check_layer_deps.py` exit 0.

- [ ] **Step 6: Commit**

```bash
git commit -m "feat(spatial): unify SpatialPredSpec metadata and add PhysicalSpatialJoinNode IR, GUC, and EXPLAIN"
```

---

### Task 2: Native Parallel & Block-Spillable `SpatialJoin` Execution Operator (`spatial_join.{hpp,cpp}` + Pipeline Lowering)

**Files:**
- Create: `src/execution/operators/spatial_join.hpp`
- Create: `src/execution/operators/spatial_join.cpp` (or split `spatial_join_build.cpp` + `spatial_join_probe.cpp` if > 1,400 LOC)
- Modify: `CMakeLists.txt:450-460` (register `spatial_join*.cpp` next to `range_join.cpp`)
- Modify: `src/execution/pipeline_builder_joins.cpp:205-265` (replace Task 1 placeholder with real `SpatialJoinState` + `SpatialJoinBuildSink` + `SpatialJoinProbeOp` lowering)
- Create Test: `tests/unit/spatial_join_operator_test.cpp` (register in `CMakeLists.txt` under `rocksql_execution_tests`)

**Interfaces:**
- Consumes: `PhysicalSpatialJoinNode`, `SpatialPredKind`, `PipelineTelemetryTable::AddSpatialJoinStats` (Task 1); `StrTree` (`src/common/types/str_tree.hpp`); `geometry_types.hpp`, `geometry_codec.hpp`, `geometry_ops.hpp`, `PreparedGeometryLruCache` (`geometry_geos.hpp`); `TupleDataCollection`, `SpillStream`, `OperatorMemoryPool` (`src/execution/`).
- Produces: `SpatialJoinState`, `SpatialJoinBuildSink`, `SpatialJoinProbeOp` (`src/execution/operators/spatial_join.hpp`) and full pipeline execution for `PhysicalPlanKind::SPATIAL_JOIN`.

- [ ] **Step 1: Write failing execution unit tests in `tests/unit/spatial_join_operator_test.cpp`**

Add GoogleTest suite `SpatialJoinOperatorTest` constructing `PhysicalSpatialJoinNode` pipelines directly (mirroring `range_join` unit tests):
1. `AllTwelvePredicatesAndSixJoinTypesParity`: tests all 12 `SpatialPredKind`s × `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI` (including `output_build_first == true` and `false`) against expected exact results.
2. `ParallelProbeAndPreparedGeometryCacheHits`: verifies `SupportsParallel() == true`, multi-worker `CloneForWorker()` execution over point-in-polygon joins (polygons >= 16 vertices), and telemetry `spatial_prepared_hits > 0`, `spatial_rtree_nodes_visited > 0`, `spatial_bbox_candidates > 0`.
3. `OutOfCoreBlockSpillAllSixJoinTypesAndZeroLeak`: sets tiny `work_mem` (`64 KiB`) to force `spilled == true` with multiple `BuildBlockDesc`s across all 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`), verifying exact match parity (including `SEMI` emit-once and `ANTI` suppress across blocks!), `RootMemoryPool` bytes return to `0`, and `.spill` files unlinked.
4. `FaultParitySridGeoEmptySpecialRadiiAndMultiTenantResidual`: tests mixed SRID `22023`, multi-tenant `a.tenant = b.tenant` residual avoiding false `22023` (and still catching real `22023` when tenant matches!), `DWITHIN_SPHERE` invalid coords/SRID `22023`, `NaN` / `< 0` / `+Inf` / `NULL` / probe-column radii, `ST_Equals(EMPTY, EMPTY)` (in-memory & spilled), and antimeridian `ST_DWithinSphere` 2-box dedup.

- [ ] **Step 2: Run targeted build & verify tests fail**

Run: `cmake --build build --target rocksql_execution_tests -j8`
Expected: FAIL (`spatial_join.hpp` missing).

- [ ] **Step 3: Implement `SpatialJoinState`, `SpatialJoinBuildSink`, and `SpatialJoinProbeOp`**

Follow Spec §5 strictly:
1. Declare `OperatorMemoryPool tracker` FIRST and `SpillStream build_spill_file` BEFORE readers in `SpatialJoinState`.
2. Build layout `[build_geom, payload_cols...]`; track `global_summary` and `resident_summary` (`SpatialBuildSummary` via `MergeUniformSrid` + geo checks) in `Consume()`, spill frame-aligned blocks when `tracker.CurrentBytes() > block_budget_bytes`.
3. In `Finalize()`, build `StrTree` (`node_capacity = 16`), populate `non_empty_row_ids` and `empty_row_ids`, charge exact tracked bytes to `tracker`, enforce post-build budget guard (spill if `StrTree` pushes over `eff_wm`), allocate `build_matched` (atomic in-memory) or `spilled_build_matched` bitsets (spilled).
4. In `SpatialJoinProbeOp`:
   - Implement exact 6-step per-probe-row pipeline (NULL short-circuit -> `ReadHeader` -> empty-build short-circuit -> O(1) parity gate with Branch A direct `22023` when `residual_condition_ == nullptr` and Branch B residual-aware block scan when `residual_condition_ != nullptr` -> `< 0` / `EMPTY` / `+Inf` fast paths -> `StrTree::QueryBBox` + 2-box dedup + leaf BBox sub-filter + worker-local `PreparedGeometryLruCache(256)` keyed by `(block_idx << 32) | build_row_idx` -> `geometry_ops::Eval*` -> `residual_condition_` -> match tracking & emission).
   - Implement `ExecuteInMemory`, `DrainInMemory`, `ExecuteSpilled`, `DrainSpilled`, `CloneForWorker`, cooperative `CheckCancelled()` every `kCancelCheckStride = 1024`, and atomic telemetry flush on `Close()`.
5. Wire `PhysicalPlanKind::SPATIAL_JOIN` in `src/execution/pipeline_builder_joins.cpp` (`build_outer = LEFT || FULL`, `probe_outer = RIGHT || FULL`, `SEMI`/`ANTI` `build_outer = false`, `probe_outer = false`).

- [ ] **Step 4: Build, run tests & firewall check**

Run:
- `cmake --build build --target rocksql_execution_tests -j8`
- `ctest --test-dir build --output-on-failure -R "SpatialJoinOperatorTest|RangeJoin" -j4`
- `python3 scripts/check_layer_deps.py`
Expected: 100% PASS, 0 warnings in `src/`, `check_layer_deps.py` exit 0.

- [ ] **Step 5: Commit**

```bash
git commit -m "feat(execution): implement parallel and block-spillable PhysicalSpatialJoin operator"
```

---

### Task 3: 2D Grid × 2D Grid Spatial Join Selectivity & Unified `EstimateSpatialJoinCost` Cost Model

**Files:**
- Modify: `src/optimizer/cbo/selectivity_spatial.cpp:395-619`
- Modify: `src/optimizer/cbo/cost_model.hpp:420-455`
- Modify: `src/optimizer/cbo/cost_model_logical.cpp:1710-1820`
- Modify: `src/optimizer/cbo/cost_model_physical.cpp:775-815, 1595-1690, 2220-2260`
- Test: `tests/unit/spatial_optimizer_test.cpp`

**Interfaces:**
- Consumes: `SpatialColumnStats` (`catalog_types.hpp`), `SpatialPredKind` / `LookupSpatialPredSpec` (Task 1), `PhysicalSpatialJoinNode` (Task 1).
- Produces:
  - Col-vs-col 2D Grid × 2D Grid join selectivity inside `TryEstimateSpatialFuncSelectivityT` (automatically consumed by `EstimateJoinStepT` in `selectivity_join_index.cpp`).
  - `CostModel::EstimateSpatialJoinCost(bool build_outer, SpatialPredKind pred_kind, const CostEstimate& build_est, const CostEstimate& probe_est, double out_rows, const CostParameters& params, double build_row_width, double probe_row_width, uint64_t work_mem_bytes, uint32_t max_parallel_workers, bool probe_parallel_eligible, bool* out_spilled = nullptr)`.
  - Full `cost_model_physical.cpp` `SPATIAL_JOIN` costing & parallel-source eligibility.

- [ ] **Step 1: Write failing unit tests in `tests/unit/spatial_optimizer_test.cpp`**

Add tests:
1. `SpatialJoin2dGridSelectivityAccuracy`: constructs two `SpatialColumnStats` 16×16 grids and verifies:
   - Disjoint `observed_extent` -> near-zero floor (`<= 1e-5`);
   - Identical uniform point grids with `ST_DWithin(a.g, b.g, r)` scales monotonically with `r` (small `r` << large `r` < `+Inf`, negative `r` -> floor);
   - Point-vs-polygon `ST_Intersects` reflects polygon `avg_bbox_width`/`avg_bbox_height` Minkowski area;
   - Skewed/clustered grids concentrating both tables in the same quadrant yield much higher selectivity than opposite quadrants;
   - Antimeridian `ST_DWithinSphere(a.g, b.g, meters)` across `±179.9°` detects wrap-around overlap;
   - `ST_Equals` on empty-only grids reflects `empty_frac_a * empty_frac_b`, and `100% NULL` side yields `0.0`;
   - Missing `SpatialColumnStats` or non-constant column radius falls back cleanly to `SpatialPredicateHeuristic(kind) * non_null`.
2. `EstimateSpatialJoinCostScalingAndSpill`: verifies `EstimateSpatialJoinCost` beats `NLJ` on selective medium/large joins, triggers `*out_spilled = true` and spill I/O cost when `est_build_bytes > 1.5 * block_budget`, scales down probe work when `!build_outer && !spilled && max_parallel_workers > 1`, and stays consistent with `CostModel::EstimatePhysicalNode(PhysicalSpatialJoinNode)`.

- [ ] **Step 2: Run targeted build & verify tests fail**

Run: `cmake --build build --target rocksql_frontend_opt_tests -j8`
Expected: FAIL (`EstimateSpatialJoinCost` undefined; col-vs-col selectivity returns `std::nullopt`).

- [ ] **Step 3: Implement 2D Grid × 2D Grid join selectivity in `src/optimizer/cbo/selectivity_spatial.cpp`**

Follow Spec §6.1:
1. Add overflow-safe closed-form 1D proximity probability helper `IntervalProximityProb(a0, a1, b0, b1, delta)` using $\Phi(W_A, W_B, s)$ with degenerate zero-width handling and point-vs-point within-cell coincidence fallback (`kPointAxisMatchFactor = 0.01`).
2. Add `EstimateSpatialJoinGridSelectivity(...)` precomputing stack arrays `double px[16][16]` and `double py[16][16]` (with $\pm 360^\circ$ wrap shifts for `DWITHIN_SPHERE`), handling `NULL`, `EMPTY`, `< 0` / `+Inf` / `NaN` / non-constant radius, `observed_extent` disjointness, Minkowski tolerances, and `SpatialTopologicalFactor(kind)`.
3. Wire col-vs-col branch in `TryEstimateSpatialFuncSelectivityT` when both `arg0` and `arg1` resolve to distinct columns (`col_a != col_b`).

- [ ] **Step 4: Implement `CostModel::EstimateSpatialJoinCost` & wire `cost_model_physical.cpp`**

Follow Spec §6.2:
1. Declare & implement `CostModel::EstimateSpatialJoinCost` in `cost_model.hpp` and `cost_model_logical.cpp`.
2. Replace Task 1's placeholder in `cost_model_physical.cpp` (`EstimatePhysicalNode(SPATIAL_JOIN)` calling `EstimateSpatialJoinCost`, `PhysicalSubtreeHasParallelSource(SPATIAL_JOIN)` mirroring `RANGE_JOIN` under flipped `build_outer = LEFT || FULL` and `est_build_bytes <= 1.5 * block_budget`).

- [ ] **Step 5: Build, run tests & firewall check**

Run:
- `cmake --build build --target rocksql_frontend_opt_tests -j8`
- `ctest --test-dir build --output-on-failure -R "SpatialOptimizer|StatsCost|SpatialPlanExplain" -j4`
- `python3 scripts/check_layer_deps.py`
Expected: 100% PASS, 0 warnings in `src/`, `check_layer_deps.py` exit 0, `cost_model_physical.cpp <= 2,500` LOC.

- [ ] **Step 6: Commit**

```bash
git commit -m "feat(optimizer): add 2D grid spatial join selectivity and EstimateSpatialJoinCost model"
```

---

### Task 4: Optimizer Join Lowering (4-Way & 6-Way), Typmod-Safe Hypergraph Reordering & DP Join Pricing

**Files:**
- Modify: `src/optimizer/cbo/join_hypergraph.cpp:295-345`
- Modify: `src/optimizer/cbo/join_order_pricing.cpp:950-1010`
- Modify: `src/optimizer/physical/physical_join_lowering.cpp:960-1065, 1520-1695`
- Test: `tests/unit/spatial_optimizer_test.cpp`
- Test: `tests/unit/spatial_plan_explain_test.cpp`

**Interfaces:**
- Consumes: `LookupSpatialPredSpec`, `FlipSpatialPredKind` (Task 1); `PhysicalSpatialJoinNode`, `OptimizerToggles::enable_spatial_join` (Task 1); col-vs-col selectivity & `CostModel::EstimateSpatialJoinCost` (Task 3).
- Produces: Automatic optimizer emission of `PhysicalSpatialJoinNode` in 4-way non-equi & 6-way mixed equi+spatial lowering, DP spatial edge pricing, and typmod-safe DPhyp multi-table spatial inner join reordering.

- [ ] **Step 1: Write failing optimizer unit tests in `tests/unit/spatial_optimizer_test.cpp` and `tests/unit/spatial_plan_explain_test.cpp`**

Add tests:
1. `SpatialJoinLoweringAllJoinTypesAndOrientations`: verifies pure spatial `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI` lower to `PhysicalSpatialJoinNode` with smaller table as Build (and flipped physical `join_type` when right is Build; `SEMI`/`ANTI` pinned to right Build), probe-column radius `ST_DWithin(a.g, b.g, a.r)` pins `a` as Probe (while `SEMI` with right-side radius falls back to `NLJ`), and `SET spatial.enable_join = off` falls back to `NLJ`.
2. `SpatialJoinSixWayMixedEquiCompetition`: verifies `a.id = b.id AND ST_Intersects(a.g, b.g)` (high-NDV equi) picks `HASH_JOIN`, whereas `a.region = b.region AND ST_Intersects(a.g, b.g)` (very low-NDV equi with wide hash bucket chains + selective spatial grid) picks `SPATIAL_JOIN` with `a.region = b.region` in `residual_condition`.
3. `SpatialJoinHypergraphTypmodSafeReorderingVsPinning`: verifies 3-way `INNER` spatial join on matching non-zero typmod SRIDs (`GEOMETRY(Point, 4326)` × `GEOMETRY(Polygon, 4326)` × `GEOMETRY(Polygon, 4326)`) allows DPhyp to reorder `(big ⋈ med) ⋈ tiny` into joining smaller tables first, whereas bare `GEOMETRY` (`srid = 0`), `ST_DWithinSphere`, and non-const `ST_DWithin` keep `is_pinned_atomic == true` (syntactic order preserved).

- [ ] **Step 2: Run targeted build & verify tests fail**

Run: `cmake --build build --target rocksql_frontend_opt_tests -j8 && ctest --test-dir build --output-on-failure -R "SpatialJoinLowering|SpatialJoinSixWay|SpatialJoinHypergraph" -j4`
Expected: FAIL (`NLJ` / `HASH_JOIN` emitted instead of `SPATIAL_JOIN`, or no DPhyp reordering).

- [ ] **Step 3: Implement typmod-safe exemption in `src/optimizer/cbo/join_hypergraph.cpp` and pricing in `join_order_pricing.cpp`**

Follow Spec §6.3 strictly:
1. Add local helper `IsProvablyFaultFreeSpatialJoinPred(const BoundExpr* pred)` in `join_hypergraph.cpp` (only for `IsInnerOrCross(norm_jt)`, non-`DWITHIN_SPHERE`, fault-free/non-volatile `arg0`/`arg1` with `arg0->type.GeometrySrid() > 0 && arg0->type.GeometrySrid() == arg1->type.GeometrySrid()`, and for `DWITHIN` a `BoundConstantExpr` radius that is `NULL` or non-`NaN` numeric/float). Do NOT modify `expr_properties.cpp`.
2. In `join_order_pricing.cpp` non-equi pricing path, when `enable_spatial_join` is true and a spatial join conjunct is extractable, price `EstimateSpatialJoinCost` alongside `NLJ`/`INLJ` and take the minimum cost.

- [ ] **Step 4: Implement `TryExtractSpatialJoinSpec` & 4-way/6-way lowering in `src/optimizer/physical/physical_join_lowering.cpp`**

Follow Spec §6.4 strictly:
1. Extract highest-priority spatial join conjunct (`TryExtractSpatialJoinSpec`) supporting all 12 predicates, checking strict opposite-side column references, subquery/volatility freedom, and single-side/const radius orientation constraints; leave all other conjuncts in `residual_condition`.
2. Build `PhysicalSpatialJoinNode` with flipped physical `join_type` via `FlipOuterJoinType` when `output_build_first == false`, and normalized `pred_kind(build, probe)` via `FlipSpatialPredKind` when swapped.
3. Compete `SPATIAL_JOIN` in pure non-equi 4-way (`{NLJ, RANGE, SPATIAL, INLJ}`) and mixed equi 6-way (`{HASH, MERGE, RANGE, SPATIAL, INLJ, NLJ}`); charge `HashJoin` spatial-residual bucket-chain collision cost analogously to `hash_band_collision_extra` when `equi` keys coexist with a spatial residual.

- [ ] **Step 5: Build, run tests & firewall check**

Run:
- `cmake --build build --target rocksql_frontend_opt_tests -j8`
- `ctest --test-dir build --output-on-failure -R "SpatialOptimizer|SpatialPlanExplain|JoinOrder|StatsCost" -j4`
- `python3 scripts/check_layer_deps.py`
Expected: 100% PASS, 0 warnings in `src/`, `check_layer_deps.py` exit 0, `physical_join_lowering.cpp <= 2,500` LOC.

- [ ] **Step 6: Commit**

```bash
git commit -m "feat(optimizer): lower spatial joins with typmod-safe hypergraph reordering and 6-way CBO competition"
```

---

### Task 5: End-to-End `SPATIAL_JOIN` HTAP Integration Suite & Full Regression Verification

**Files:**
- Create: `tests/integration/spatial_join_integration_test.cpp`
- Modify: `CMakeLists.txt` (register `tests/integration/spatial_join_integration_test.cpp` in `rocksql_integration_tests` alongside `spatial_pax_cbo_integration_test.cpp`)

**Interfaces:**
- Consumes: Full Stage 3B stack (Tasks 1–4) + full RockSQL SQL engine (`Session`, `EXPLAIN (ANALYZE, BUFFERS)`, PAX columnar replicas, `RootMemoryPool`, `work_mem`, `max_parallel_workers`, `spatial.enable_join`, prepared statements).
- Produces: Permanent regression coverage for every Stage 3B requirement and Review Focus item.

- [ ] **Step 1: Write `tests/integration/spatial_join_integration_test.cpp`**

Implement 5 focused end-to-end SQL integration scenarios (strictly RockSQL code style, zero `phase*` naming):
1. `DifferentialParityAllPredicatesJoinTypesToastAndPax`: runs all 12 spatial predicates × all 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`) on tables containing `NULL`s, `EMPTY` geometries (`ST_Equals(EMPTY, EMPTY)`), large `TOAST` polygons (`> 4 KiB`), and `columnar_replica = on` PAX tables, asserting 100% identical sorted multiset results between `SET spatial.enable_join = on` (`SpatialJoin` verified in `EXPLAIN`) and `SET spatial.enable_join = off` (`NestedLoopJoin`).
2. `ParallelMorselProbeAndPreparedGeometryTelemetry`: point-in-polygon join (e.g., 2,000 points × 40 multi-vertex polygons >= 32 vertices) with `SET max_parallel_workers = 4`, asserting exact parity vs `spatial.enable_join = off` and verifying `EXPLAIN (ANALYZE, BUFFERS)` reports `SpatialJoin`, `rtree_nodes=`, `bbox_candidates=`, and `prepared_hits=` > 0.
3. `OutOfCoreBlockSpillAllSixJoinTypesAndMemoryReclaim`: lowers `work_mem` (`SET work_mem = '64kB'`) on multi-hundred-row polygon/point tables to trigger `Spill` across `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, verifying exact result parity vs `spatial.enable_join = off`, `Spill` present in `EXPLAIN ANALYZE`, zero `RootMemoryPool` leak, and zero leftover `.spill` files.
4. `StrictFaultParitySridGeoMultiTenantRadiiAndAntimeridian`: verifies `22023` on mixed SRID pure spatial join, NO false `22023` on multi-tenant `ON a.tenant = b.tenant AND ST_Intersects(a.g, b.g)` (plus real `22023` when conflicting tenant matches!), `22023` on invalid spherical lat/lon and non-4326 SRID, `NaN` / `< 0` / `+Inf` / `NULL` / probe-column / build-column radii, and antimeridian `ST_DWithinSphere` across `±179.9°` with zero duplicate emissions.
5. `CboSixWayCrossoverThreeWayTypmodReorderAndPlanCache`: runs `ANALYZE`, verifies high-NDV equi + spatial chooses `HashJoin` while low-NDV equi + spatial chooses `SpatialJoin`, verifies 3-way `GEOMETRY(Point, 4326)` × `GEOMETRY(Polygon, 4326)` × `GEOMETRY(Polygon, 4326)` reorders to join smaller tables first while bare `GEOMETRY` & `ST_DWithinSphere` preserve syntactic pinning, and verifies prepared-statement generic plan cache respects `spatial.enable_join` toggles cleanly.

- [ ] **Step 2: Build, run repeat stress & full non-e2e regression suite**

Run:
- `cmake --build build --target rocksql_integration_tests -j8`
- `./build/rocksql_integration_tests --gtest_filter="SpatialJoinIntegrationTest.*" --gtest_repeat=3`
- `ctest --test-dir build --output-on-failure -R "StrTree|Spatial|Geometry|RangeJoin|HashJoin|JoinOrder|Columnar|StatsAnalyze|StatsCost" -j4`
- Full non-e2e regression (`ctest --test-dir build --output-on-failure -E "E2E|Psql" -j4` + `AsioServerTest` unsandboxed if needed)
- `python3 scripts/check_layer_deps.py`
Expected: 100% PASS, 15/15 repeat PASS, 0 warnings in `src/`, `check_layer_deps.py` exit 0.

- [ ] **Step 3: Commit**

```bash
git commit -m "test(spatial): add end-to-end SPATIAL_JOIN parallel, spill, fault-parity, and CBO integration suite"
```
