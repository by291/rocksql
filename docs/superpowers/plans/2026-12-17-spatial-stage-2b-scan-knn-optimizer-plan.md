# Spatial Stage 2B: Spatial Index Scan, Exact Filtered Euclidean & Spherical KNN, and Optimizer Pushdown Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver `PhysicalSpatialIndexScan` (reusing `SidecarScanHelper`) and `physical_spatial_candidates.cpp` so RockSQL accelerates 2D range/topological predicates (`&&`, OGC DE-9IM, `ST_DWithin`, `ST_DWithinSphere`) and exact Best-First iterative filtered Euclidean (`<->` / `ST_Distance`) & WGS84 Spherical (`ST_DistanceSphere`) KNN queries with 100% `SeqScan` semantic, MVCC/RYOW/SSI, and `22023` fault parity.

**Architecture:** Promote `BBoxMinSphericalDistMeters` and BBox expansion helpers into `src/common/types/geometry_types.hpp`, extend `StrTreeKnnCursor` with pluggable Euclidean/Spherical metrics and optional clip windows, add `PhysicalSpatialIndexScanNode` + `OperatorTelemetry` + CBO costing + plan-cache/AQE/EXPLAIN wiring, build `PhysicalSpatialIndexScan` (`PREDICATE_FILTER` + `KNN_TOPK`), and integrate `physical_spatial_candidates.cpp` into `LowerGetLeaf` and `LowerLimitNode`.

**Tech Stack:** C++20, `StrTree` / `StrTreeKnnCursor`, `geometry_ops`, `geometry_geos::PreparedGeometryHandle`, `SidecarScanHelper`, `SpatialIndexManager`, `ankerl::unordered_dense`, `fmt`, GTest.

**Spec:** `docs/superpowers/specs/2026-12-17-spatial-stage-2b-scan-knn-optimizer-design.md`

---

## Global Constraints

- **Compile firewall (`python3 scripts/check_layer_deps.py` must pass with 0 errors and 0 SCCs):**
  - `src/common/types/geometry_types.hpp` and `str_tree.{hpp,cpp}` MUST stay pure C++20 stdlib + `common/base/status.hpp` (zero `<geos_c.h>`, zero `spatial_index/`).
  - `src/execution/operators/sidecar_scan_helper.hpp` remains strictly private under **Rule 3h** (add ONLY `"execution/operators/spatial_index_scan.cpp"` to `sidecar_helper_allowlist`; zero `spatial_index/` includes in `sidecar_scan_helper.{hpp,cpp}` or `spatial_index_scan.hpp`).
  - `src/spatial_index/` stays strictly isolated under **Rule 3k**.
  - Zero `dynamic_cast<...>`, zero new `thread_local`, zero `<geos_c.h>` outside `src/common/types/geometry_geos.cpp`, zero `phase*` test filenames, zero `src/` compiler warnings under `-Wall -Wextra -Wpedantic`, all touched `.cpp` TUs `<= 2,500` LOC.
- **Semantic & Fault-Ordering Contracts:**
  - `enable_indexscan && enable_spatial_indexscan` gates both `TryBuildSpatialFilterCandidate` and `TryBuildSpatialKnnCandidate`.
  - Non-faulting queries return 100% identical rows (and deterministic `(distance, logical_pk)` order for KNN, `finite < NaN < NULL`, `NULLS LAST`) between `spatial.enable_indexscan = on` and `off`.
  - Pushed spatial operations preserve exact `22023` parity (mixed SRID, invalid geographic coordinates, `NaN` radius, empty-table / all-`NULL` / `NULL`-radius no-fault behavior) via `ExecuteExactFallback` rather than eager throwing before table inspection.
  - `ST_Equals(EMPTY, EMPTY) == TRUE`: when an `EQUALS` atom evaluates to `EMPTY` and `snapshot.has_empty_rows || ryow_has_empty`, route cleanly to `ExecuteExactFallback`; `filter_excludes_empty` excludes `EQUALS` unless `query_geom_expr` is a statically non-NULL, non-EMPTY constant.
- **Code style:** RockSQL C++20 style (`docs/development/conventions.md`) with logical blank lines and detailed comments; grouped semantic commits (never `phase*`).

## Review Focus

1. **`ST_Equals` on `EMPTY` geometries & `NULLS FIRST` KNN safety**: `WHERE ST_Equals(geom, 'POINT EMPTY')`, `WHERE ST_Equals(geom, $1)` (when `$1` is `EMPTY`), and `WHERE ST_Equals(geom, $1) ORDER BY geom <-> q NULLS FIRST LIMIT k` MUST fall back / preserve `EMPTY` rows identically to `SeqScan`. (Pinned in Tasks 3, 4, 5)
2. **No-eager-fault `22023` parity on empty tables, all-`NULL` columns, and `NULL` radius**: `ST_DWithinSphere(geom, 'POINT(200 0)', NULL)` and invalid-coord / `NaN`-radius queries on empty or all-`NULL` tables MUST return `0` rows (not `22023`), while tables with non-NULL rows MUST raise `22023` identically to `SeqScan`. (Pinned in Tasks 3, 5)
3. **Antimeridian (`±180°`) and Polar (`±89.5°`) WGS84 spherical pruning & KNN admissibility**: `ExpandBBoxSpherical` 2-box split and `BBoxMinSphericalDistMeters` lower bound MUST never miss cross-dateline neighbors (e.g., `lon = 179.9°` vs `-179.9°`) or polar neighbors on either `ST_DWithinSphere` or `ORDER BY ST_DistanceSphere LIMIT k`. (Pinned in Tasks 1, 3, 5)
4. **Pure `&&` zero-column `COUNT(*)` fast path vs mixed-SRID parity**: `SELECT COUNT(*) FROM t WHERE geom && q` must skip `DecodeTableRow`/`TOAST` on homogeneous SRID tables while STILL falling back and raising `22023` when a spatially disjoint row has a mismatched non-zero SRID (including `SRID=3857 POINT EMPTY` or an uncommitted RYOW row). (Pinned in Tasks 3, 4, 5)
5. **Prepared Statement Generic Plan caching, `spatial.enable_indexscan` invalidation & MVCC `CREATE INDEX` visibility**: Reusing a prepared statement across `SET spatial.enable_indexscan = on/off`, parameter changes (`$1` = normal / `NULL` / `EMPTY` / out-of-range), and concurrent `REPEATABLE READ` snapshots predating `CREATE INDEX` must stay 100% consistent. (Pinned in Tasks 2, 4, 5)

---

## File Map

| Area | Files | Responsibility |
| :--- | :--- | :--- |
| Common BBox & STR-Tree Math | `src/common/types/{geometry_types.hpp,geometry_ops.{hpp,cpp},str_tree.{hpp,cpp}}`, `tests/unit/str_tree_test.cpp` | `kWgs84MeanRadiusMeters`, `BBoxMinSphericalDistMeters`, `BBoxIntersection`, `ExpandBBoxEuclidean`, `ExpandBBoxSpherical`, `StrTreeKnnCursor` metric & `clip_bbox` |
| Plan IR, Telemetry, Costing & Plumbing | `src/plan/{physical_plan.{hpp,cpp},explain.cpp}`, `src/execution/{pipeline.hpp,telemetry.cpp,aqe_safety_gates.cpp}`, `src/optimizer/cbo/{cost_model.hpp,cost_model_physical.cpp}`, `src/optimizer/physical/physical_optimizer.cpp`, `src/server/plan_cache_manager.cpp`, `tests/unit/spatial_plan_explain_test.cpp`, `CMakeLists.txt` | `PhysicalSpatialIndexScanNode`, `OperatorTelemetry` spatial stats, `EXPLAIN (ANALYZE, BUFFERS)`, `CostModel::EstimateSpatialIndexScanCost`, plan cache hash/MVCC timestamp, AQE safety gate |
| Execution Operator | `src/execution/operators/spatial_index_scan.{hpp,cpp}` (new), `src/execution/{pipeline_builder.cpp,pipeline_builder_scans.cpp}`, `scripts/check_layer_deps.py`, `CMakeLists.txt`, `tests/unit/spatial_index_scan_test.cpp` (new) | `PhysicalSpatialIndexScan` (`PREDICATE_FILTER` + `KNN_TOPK`, `SidecarScanHelper`, SRID/bounds parity gate, RYOW, fallback, telemetry), Rule 3h allowlist |
| Optimizer Candidate Matching | `src/optimizer/physical/physical_spatial_candidates.cpp` (new), `src/optimizer/physical/{physical_optimizer_internal.hpp,physical_scan_candidates.cpp}`, `CMakeLists.txt`, `tests/unit/spatial_optimizer_test.cpp` (new) | `TryBuildSpatialFilterCandidate` (12 predicates, `AND`/`OR` DNF, `COUNT(*)`) and `TryBuildSpatialKnnCandidate` (Euclidean & Spherical KNN, `emit_distance_col`, window clip) |
| End-to-End Integration & Fuzz | `tests/integration/spatial_index_scan_integration_test.cpp` (new), `CMakeLists.txt` | Differential fuzz vs `SeqScan`, antimeridian/polar LBS, `22023` fault parity, `TOAST`/`GENERATED STORED`, MVCC/RYOW/SSI/`TRUNCATE`/LRU eviction/Generic Plan caching |

---

### Task 1: Shared Spherical/BBox Math & `StrTreeKnnCursor` Metric/Clip Extensions

**Files:**
- Modify: `src/common/types/geometry_types.hpp`, `src/common/types/geometry_ops.hpp`, `src/common/types/geometry_ops.cpp`, `src/common/types/str_tree.hpp`, `src/common/types/str_tree.cpp`
- Test: `tests/unit/str_tree_test.cpp`

**Interfaces:**
- Consumes: `BBox2D`, `BBoxOverlaps`, `BBoxMinDistSq` (`src/common/types/geometry_types.hpp`), `StrTree` (`src/common/types/str_tree.hpp`).
- Produces (`namespace rocksql`):
  - In `src/common/types/geometry_types.hpp`:
    - `inline constexpr double kWgs84MeanRadiusMeters = 6371008.8;` (re-exported in `namespace rocksql::geometry_ops` via `using rocksql::kWgs84MeanRadiusMeters;`)
    - `[[nodiscard]] inline double BBoxMinSphericalDistMeters(const BBox2D& a, const BBox2D& b) noexcept;`
    - `[[nodiscard]] constexpr std::optional<BBox2D> BBoxIntersection(const BBox2D& a, const BBox2D& b) noexcept;`
    - `[[nodiscard]] inline std::optional<BBox2D> ExpandBBoxEuclidean(const BBox2D& b, double radius) noexcept;`
    - `[[nodiscard]] inline size_t ExpandBBoxSpherical(const BBox2D& b, double meters, std::array<BBox2D, 2>* out_boxes) noexcept;`
  - In `src/common/types/str_tree.hpp`:
    - `enum class StrTreeDistanceMetric : uint8_t { EUCLIDEAN_SQ = 0, SPHERICAL_METERS = 1 };`
    - `StrTreeKnnCursor(const StrTree* tree, BBox2D query_bbox, StrTreeDistanceMetric metric = StrTreeDistanceMetric::EUCLIDEAN_SQ, std::optional<BBox2D> clip_bbox = std::nullopt);`
    - `bool Next(uint64_t* out_payload_id, double* out_min_dist, uint64_t* nodes_visited = nullptr);`
    - `bool PeekMinDist(double* out_min_dist) const noexcept;` (plus `PeekMinDistSq` inline forwarding alias)

- [ ] **Step 1: Add failing unit tests in `tests/unit/str_tree_test.cpp`**
  - Test `BBoxIntersection` (overlapping, touching boundary, disjoint) and `ExpandBBoxEuclidean` (normal, `0`, overflow -> `std::nullopt`).
  - Test `BBoxMinSphericalDistMeters`: monotonicity across nested parent/child boxes, antimeridian wrap (`lon = 179.9°` vs `-179.9°` yielding `< 25 km` instead of half-Earth), polar boxes (`lat = 89.5°`), and `<= HaversineMeters(p, q)` across 200 random point/box pairs (Review Focus #3).
  - Test `ExpandBBoxSpherical`: normal expansion (1 box), antimeridian crossing at `lon = 179.9°` and `-179.9°` (2 boxes covering both sides), pole-adjacent `lat = 89.5°` (1 full-longitude band `[-180, 180]`), and `+Inf`/`NaN` returning `0` (Review Focus #3).
  - Test `StrTreeKnnCursor` in `SPHERICAL_METERS` mode across 1,000 global + antimeridian + polar points/rectangles verifying strictly non-decreasing `min_dist` and exact admissibility (`cursor_min_dist <= HaversineMeters(q, item)`), and test `clip_bbox` mode (normal box, disjoint box -> empty, inverted/NaN box -> empty) for both `EUCLIDEAN_SQ` and `SPHERICAL_METERS`.

- [ ] **Step 2: Run targeted test build to confirm compilation fails**
  - Run: `cmake --build build --target rocksql_storage_txn_tests -j`
  - Expected: FAIL (`BBoxMinSphericalDistMeters`, `StrTreeDistanceMetric` undeclared).

- [ ] **Step 3: Implement math helpers in `geometry_types.hpp`, deduplicate `geometry_ops.{hpp,cpp}`, and extend `StrTreeKnnCursor`**
  - Add `<array>`, `<cmath>`, `<numbers>`, `<optional>` to `src/common/types/geometry_types.hpp` and implement `kWgs84MeanRadiusMeters`, `BBoxMinSphericalDistMeters`, `BBoxIntersection`, `ExpandBBoxEuclidean`, `ExpandBBoxSpherical` per Spec §3.1.
  - Update `src/common/types/geometry_ops.hpp` to alias `kWgs84MeanRadiusMeters` and `src/common/types/geometry_ops.cpp` to call `BBoxMinSphericalDistMeters` directly (deleting the duplicate anonymous `SphericalBBoxMinDistMetersLowerBound`).
  - Extend `StrTreeKnnCursor` in `src/common/types/str_tree.{hpp,cpp}` per Spec §3.2 (`metric_`, `clip_bbox_`, rejecting NaN/inverted `query_bbox` or `clip_bbox`, filtering root/child/item via `BBoxOverlaps` when `clip_bbox_` is set).

- [ ] **Step 4: Build & verify tests + compile firewall**
  - Run: `cmake --build build --target rocksql_storage_txn_tests rocksql_frontend_opt_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "StrTreeTest|GeometryOps"`
  - Run: `python3 scripts/check_layer_deps.py`
  - Expected: All tests PASS, 0 `src/` warnings, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit Task 1**
  - Commit `src/common/types/{geometry_types.hpp,geometry_ops.hpp,geometry_ops.cpp,str_tree.hpp,str_tree.cpp}` and `tests/unit/str_tree_test.cpp` with message:
    `feat(spatial): promote spherical BBox bounds and extend StrTreeKnnCursor with spherical and clipped traversal`

---

### Task 2: `PhysicalSpatialIndexScanNode`, Telemetry, `EXPLAIN`, Cost Model, Plan Cache & AQE Wiring

**Files:**
- Modify: `src/plan/physical_plan.hpp`, `src/plan/physical_plan.cpp`, `src/plan/explain.cpp`, `src/execution/pipeline.hpp`, `src/execution/telemetry.cpp`, `src/execution/aqe_safety_gates.cpp`, `src/optimizer/cbo/cost_model.hpp`, `src/optimizer/cbo/cost_model_physical.cpp`, `src/optimizer/physical/physical_optimizer.cpp`, `src/server/plan_cache_manager.cpp`, `CMakeLists.txt`
- Create: `tests/unit/spatial_plan_explain_test.cpp` (registered in `rocksql_frontend_opt_tests`)

**Interfaces:**
- Consumes: `SpatialIndexSpec` (`src/catalog/index_am.hpp`), `PhysicalPlanNode` / `OperatorTelemetry` (`src/plan/physical_plan.hpp`).
- Produces:
  - In `src/plan/physical_plan.hpp`:
    - `PhysicalPlanKind::SPATIAL_INDEX_SCAN`
    - `enum class SpatialScanMode : uint8_t { PREDICATE_FILTER = 0, KNN_TOPK = 1 };`
    - `enum class SpatialPredKind : uint8_t { BBOX_OVERLAPS, INTERSECTS, CONTAINS, WITHIN, COVERS, COVERED_BY, TOUCHES, CROSSES, OVERLAPS, EQUALS, DWITHIN, DWITHIN_SPHERE };`
    - `enum class SpatialKnnMetric : uint8_t { EUCLIDEAN = 0, SPHERICAL = 1 };`
    - `inline constexpr size_t kMaxSpatialDnfBranches = 16;`
    - `struct SpatialPredicateAtom { SpatialPredKind kind; std::unique_ptr<PhysicalExpr> query_geom_expr; std::unique_ptr<PhysicalExpr> radius_expr; [[nodiscard]] SpatialPredicateAtom Clone() const; };`
    - `struct PhysicalSpatialIndexScanNode : PhysicalPlanNode` with all fields from Spec §4.1.
    - `OperatorTelemetry` fields: `spatial_rtree_nodes_visited`, `spatial_bbox_candidates`, `spatial_delta_scanned`, `spatial_mvcc_filtered`, `spatial_refine_rejected`, `spatial_fallback_exact`.
  - In `src/execution/pipeline.hpp` & `src/execution/telemetry.cpp`:
    - `PipelineTelemetryTable::AddSpatialIndexStats(const PhysicalPlanNode* node, uint64_t rtree_nodes_visited, uint64_t bbox_candidates, uint64_t delta_scanned, uint64_t mvcc_filtered, uint64_t refine_rejected, bool fallback_exact);`
  - In `src/optimizer/cbo/cost_model.hpp` & `cost_model_physical.cpp`:
    - `CostModel::EstimateSpatialIndexScanCost(double table_rows, SpatialScanMode mode, uint64_t k, uint16_t node_capacity, double spatial_selectivity, double filter_selectivity, bool exact_bbox_only, const CostParameters& params = kDefaultCostParameters) noexcept;`

- [ ] **Step 1: Write failing unit tests in `tests/unit/spatial_plan_explain_test.cpp`**
  - Register `tests/unit/spatial_plan_explain_test.cpp` in `rocksql_frontend_opt_tests` inside `CMakeLists.txt`.
  - Test `PhysicalSpatialIndexScanNode` construction, `SpatialPredicateAtom::Clone()`, and `ForEachPhysicalNodeExpr` traversal (verifying all `predicate_dnf`, `knn_window_atoms`, `knn_query_expr`, and `residual_filter` expressions are visited).
  - Test `FormatExplainTree` for both `PREDICATE_FILTER` and `KNN_TOPK` (`metric=euclidean` and `metric=spherical`, `limit`/`offset`, `emit_dist=true`, `filter=...`) and `EXPLAIN (ANALYZE, BUFFERS)` emitting `(spatial: rtree_nodes=... bbox_candidates=... delta_scanned=... mvcc_filtered=... refine_rejected=...)` and `fallback=exact` plus `(storage: ...)`.
  - Test `CostModel::EstimateSpatialIndexScanCost` for both modes: selective `PREDICATE_FILTER` (`sel = 0.05`) beats `SeqScan` on a 10,000-row table, `exact_bbox_only` costs less than GEOS Refine, and `KNN_TOPK` (`k = 10` on 10,000 rows) beats `SeqScan + TopN` while cost scales monotonically with `k` and inversely with `filter_selectivity`.

- [ ] **Step 2: Build target to verify test fails**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j`
  - Expected: FAIL (`PhysicalSpatialIndexScanNode` undeclared).

- [ ] **Step 3: Implement Plan IR, `EXPLAIN`, Telemetry, CostModel, Plan Cache & AQE wiring**
  - Add `SpatialScanMode`, `SpatialPredKind`, `SpatialKnnMetric`, `SpatialPredicateAtom`, `PhysicalPlanKind::SPATIAL_INDEX_SCAN`, `PhysicalSpatialIndexScanNode`, `ForEachPhysicalNodeExpr` case, and `OperatorTelemetry` spatial fields in `src/plan/physical_plan.hpp` (and `SpatialPredicateAtom::Clone()` in `src/plan/physical_plan.cpp`).
  - Add `PipelineTelemetryTable::AddSpatialIndexStats` in `src/execution/pipeline.hpp` and `src/execution/telemetry.cpp`.
  - Add `SPATIAL_INDEX_SCAN` formatting, `is_storage_op`, and `(spatial: ...)` telemetry block in `src/plan/explain.cpp`.
  - Add `CostModel::EstimateSpatialIndexScanCost` and `SPATIAL_INDEX_SCAN` switch cases (`ResolvePhysicalColumnSources`, `EstimatePhysicalNodeCost`, `PhysicalSubtreeHasParallelSource`) in `src/optimizer/cbo/cost_model.hpp` and `src/optimizer/cbo/cost_model_physical.cpp`.
  - Handle `PhysicalPlanKind::SPATIAL_INDEX_SCAN` in `src/optimizer/physical/physical_optimizer.cpp` (`MarkSubtreePreserveOrder`), `src/server/plan_cache_manager.cpp` (plan hash + `CollectPlanMaxIndexCreatedCommitTs`, Review Focus #5), and `src/execution/aqe_safety_gates.cpp` (purity/fault-free checks).
  - Note: Check `pipeline_builder.cpp` / `pipeline_builder_scans.cpp` compiler `-Wswitch` warnings — if `PhysicalPlanKind` is switched exhaustively in `pipeline_builder.cpp`, add a temporary `INTERNAL_ERROR` placeholder only if required to keep Task 2 warning-free until Task 3 wires `PhysicalSpatialIndexScan`.

- [ ] **Step 4: Build & verify tests + compile firewall**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests rocksql_execution_tests rocksql_server_wire_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "SpatialPlanExplain|PlannerExplain|StatsCost"`
  - Run: `python3 scripts/check_layer_deps.py`
  - Expected: All tests PASS, 0 `src/` warnings, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit Task 2**
  - Commit all Task 2 files with message:
    `feat(plan): add PhysicalSpatialIndexScanNode, EXPLAIN telemetry, CBO cost model, and plan cache wiring`

---

### Task 3: `PhysicalSpatialIndexScan` Execution Operator & Pipeline Builder Wiring

**Files:**
- Create: `src/execution/operators/spatial_index_scan.hpp`, `src/execution/operators/spatial_index_scan.cpp`, `tests/unit/spatial_index_scan_test.cpp`
- Modify: `src/execution/pipeline_builder.cpp`, `src/execution/pipeline_builder_scans.cpp`, `scripts/check_layer_deps.py`, `CMakeLists.txt`

**Interfaces:**
- Consumes: `PhysicalSpatialIndexScanNode` (Task 2), `StrTreeKnnCursor` / `BBoxMinSphericalDistMeters` / `ExpandBBoxSpherical` (Task 1), `SpatialIndexManager` / `SpatialIndex` (`src/spatial_index/`), `SidecarScanHelper` (`src/execution/operators/sidecar_scan_helper.hpp`), `geometry_ops` / `geometry_geos::PreparedGeometryHandle` (`src/common/types/`).
- Produces:
  - `class PhysicalSpatialIndexScan final : public PhysicalSource` in `src/execution/operators/spatial_index_scan.hpp`, wired into `LowerScanOrStreamingNode` (`src/execution/pipeline_builder_scans.cpp`, `out.must_run_serial = true`).
  - Rule 3h allowlist in `scripts/check_layer_deps.py` includes `"execution/operators/spatial_index_scan.cpp"`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/spatial_index_scan_test.cpp`**
  - Register `src/execution/operators/spatial_index_scan.cpp` in `rocksql_execution` and `tests/unit/spatial_index_scan_test.cpp` in `rocksql_execution_tests` inside `CMakeLists.txt`.
  - Test direct `PhysicalSpatialIndexScan` execution over a real `StorageAccess` + `TransactionManager` + `SpatialIndexManager`:
    1. `PREDICATE_FILTER` mode: single predicate (`&&`, `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Equals`, `ST_DWithin`, `ST_DWithinSphere`), multi-atom `AND` narrowing, `OR` DNF deduplication, leaf `BBoxContains`/`BBoxEquals` filtering, antimeridian 2-box `ST_DWithinSphere` (Review Focus #3), and pure-`&&` zero-column `COUNT(*)` fast path + disjoint mixed-SRID `22023` fallback (Review Focus #4).
    2. `ST_Equals` on `EMPTY` query: falls back cleanly when `has_empty_rows || ryow_has_empty` (returning `EMPTY` rows) and returns 0 rows cleanly when no `EMPTY` rows exist (Review Focus #1).
    3. No-eager-fault `22023` parity: `NaN` radius, out-of-range geographic query, and `ST_DWithinSphere(geom, 'POINT(200 0)', NULL)` return `0` rows on empty / all-`NULL` tables and raise `22023` when a non-NULL row exists (Review Focus #2).
    4. `KNN_TOPK` mode: Euclidean & Spherical Best-First exact KNN (including antimeridian points, `LIMIT`/`OFFSET`, `emit_distance_col`, `knn_window_atoms` clip + `max_dist_cap` early stop, non-point query `PreparedGeometryHandle`, RYOW uncommitted overlay, and `NULL`/`EMPTY` `NULLS LAST` fallback when `!col_is_not_null` or `has_empty_rows`).
    5. Fallback & telemetry: historical `TRUNCATE` generation fallback, `spatial.catchup_timeout_ms = 0` / missing manager fallback, and `PipelineTelemetryTable` verifying `spatial_rtree_nodes_visited`, `spatial_bbox_candidates`, `spatial_delta_scanned`, `spatial_mvcc_filtered`, `spatial_refine_rejected`, and `spatial_fallback_exact`.

- [ ] **Step 2: Build target to verify test fails**
  - Run: `cmake --build build --target rocksql_execution_tests -j`
  - Expected: FAIL (`spatial_index_scan.hpp` missing).

- [ ] **Step 3: Implement `PhysicalSpatialIndexScan` and wire `PipelineBuilder` + Rule 3h**
  - Implement `src/execution/operators/spatial_index_scan.hpp` (keeping zero `sidecar_scan_helper.hpp`, `spatial_index/`, or `txn/txn.hpp` includes in the `.hpp`) and `src/execution/operators/spatial_index_scan.cpp` following Spec §5.1–§5.4 exactly.
  - Wire `PhysicalPlanKind::SPATIAL_INDEX_SCAN` in `src/execution/pipeline_builder.cpp` (`BuildPipelineChain`) and `src/execution/pipeline_builder_scans.cpp` (`LowerScanOrStreamingNode`).
  - Add `"execution/operators/spatial_index_scan.cpp"` to `sidecar_helper_allowlist` in `scripts/check_layer_deps.py` (Rule 3h).

- [ ] **Step 4: Build & verify tests + compile firewall**
  - Run: `cmake --build build --target rocksql_execution_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "SpatialIndexScanTest|SpatialIndexTest|SidecarScanHelper"`
  - Run: `python3 scripts/check_layer_deps.py`
  - Expected: All tests PASS, 0 `src/` warnings, Rule 3h & Rule 3k OK, 0 SCCs.

- [ ] **Step 5: Commit Task 3**
  - Commit `src/execution/operators/spatial_index_scan.{hpp,cpp}`, `src/execution/pipeline_builder{,_scans}.cpp`, `scripts/check_layer_deps.py`, `CMakeLists.txt`, and `tests/unit/spatial_index_scan_test.cpp` with message:
    `feat(execution): implement PhysicalSpatialIndexScan for predicate DNF and Euclidean/spherical filtered KNN`

---

### Task 4: Optimizer Candidate Matching (`src/optimizer/physical/physical_spatial_candidates.cpp`)

**Files:**
- Create: `src/optimizer/physical/physical_spatial_candidates.cpp`, `tests/unit/spatial_optimizer_test.cpp`
- Modify: `src/optimizer/physical/physical_optimizer_internal.hpp`, `src/optimizer/physical/physical_scan_candidates.cpp`, `CMakeLists.txt`

**Interfaces:**
- Consumes: `PhysicalSpatialIndexScanNode`, `SpatialPredicateAtom` (Task 2), `CostModel::EstimateSpatialIndexScanCost` (Task 2), `BoundExprHasLocalColumnRef` / `BoundExprHasVolatileOrSubquery` / `ResolveSingleProjRef` (`physical_optimizer_internal.hpp`).
- Produces (`namespace rocksql::physical_opt_detail`):
  - `[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildSpatialFilterCandidate(const LogicalGet& get, const LogicalFilter& enclosing_filter, const OrderSpec& required_order, const planner_detail::LowerContext& lctx, bool zero_output_cols);`
  - `[[nodiscard]] Result<std::optional<LoweredPlan>> TryBuildSpatialKnnCandidate(const LogicalLimit& lim, const LogicalSort& fused_sort, const LogicalProjection* strip_proj, std::optional<int64_t> const_limit, std::optional<int64_t> const_offset, const planner_detail::LowerContext& lctx);`

- [ ] **Step 1: Write failing optimizer unit tests in `tests/unit/spatial_optimizer_test.cpp`**
  - Register `src/optimizer/physical/physical_spatial_candidates.cpp` in `rocksql_frontend` and `tests/unit/spatial_optimizer_test.cpp` in `rocksql_frontend_opt_tests` inside `CMakeLists.txt`.
  - Test plan selection via `Planner` + `FormatExplainTree` over a table with `USING gist` (populated stats `>= 10,000` rows):
    1. All 12 spatial predicates select `SpatialIndexScan (mode=filter)`: `&&`, `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`, `ST_Touches`, `ST_Crosses`, `ST_Overlaps`, `ST_Equals`, `ST_DWithin`, `ST_DWithinSphere`; verify argument symmetry/flip (`ST_Contains(q, col)` -> `WITHIN`, `ST_Covers(q, col)` -> `COVERED_BY`), `AND` multi-atom narrowing, `OR` DNF multi-branch, and `ST_Disjoint` staying on `SeqScan`.
    2. Pure `SELECT COUNT(*) FROM t WHERE geom && 'POINT(1 2)'::geometry` sets `index_path_exact_bbox_only = true` and `projected_col_indices.empty()` (Review Focus #4), whereas `ST_Intersects` or extra residual conjuncts keep `index_path_exact_bbox_only = false`.
    3. Euclidean KNN (`ORDER BY geom <-> q ASC LIMIT 10` and `ORDER BY ST_Distance(geom, q) ASC LIMIT 10 OFFSET 5`) and Spherical KNN (`ORDER BY ST_DistanceSphere(geom, q) ASC LIMIT 10`) select `SpatialIndexScan (mode=knn, metric=euclidean|spherical)` with `emit_dist=true` when `SELECT id, geom <-> q AS d ... ORDER BY d LIMIT 10`.
    4. Window absorption: `WHERE ST_DWithin(geom, q, 500) AND cat = 'a' ORDER BY geom <-> q LIMIT 10` populates `knn_window_atoms` (`size == 1`) and `filter_excludes_empty == true`.
    5. `NULLS FIRST` & `ST_Equals` guard (Review Focus #1): `ORDER BY geom <-> q NULLS FIRST LIMIT 10` rejects spatial KNN on nullable/unfiltered columns AND when filtered only by `ST_Equals(geom, $1)` or `ST_Equals(geom, 'POINT EMPTY')`, while accepting when `NOT NULL` + `WHERE ST_Intersects(...)` or static non-empty `ST_Equals(geom, 'POINT(1 2)')`.
    6. GUC & MVCC visibility gates (Review Focus #5): `toggles.enable_spatial_indexscan = false` or `toggles.enable_indexscan = false` or `idx.created_commit_ts > snapshot_read_ts` cleanly falls back to `SeqScan` / `TopN`; `ORDER BY geom <-> q DESC LIMIT 10` stays on `TopN`.

- [ ] **Step 2: Build target to verify test fails**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j`
  - Expected: FAIL (`TryBuildSpatialFilterCandidate` / `TryBuildSpatialKnnCandidate` unlinked or `SpatialIndexScan` never chosen).

- [ ] **Step 3: Implement `physical_spatial_candidates.cpp` and wire `LowerGetLeaf` & `LowerLimitNode`**
  - Implement `src/optimizer/physical/physical_spatial_candidates.cpp` per Spec §6.1–§6.3 (mirroring `physical_trigram_candidates.cpp` and `physical_vector_candidates.cpp`, including `filter_excludes_empty` static non-empty `EQUALS` check).
  - Declare both functions in `src/optimizer/physical/physical_optimizer_internal.hpp`.
  - Hook **Candidate 2f (`TryBuildSpatialFilterCandidate`)** in `LowerGetLeaf` and **`TryBuildSpatialKnnCandidate`** in `LowerLimitNode` inside `src/optimizer/physical/physical_scan_candidates.cpp`, both gated on `toggles.enable_indexscan && toggles.enable_spatial_indexscan`.

- [ ] **Step 4: Build & verify tests + compile firewall**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "SpatialOptimizer|VectorOptimizer|Bm25Optimizer|OptimizerGuc"`
  - Run: `python3 scripts/check_layer_deps.py`
  - Expected: All tests PASS, 0 `src/` warnings, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit Task 4**
  - Commit `src/optimizer/physical/{physical_spatial_candidates.cpp,physical_optimizer_internal.hpp,physical_scan_candidates.cpp}`, `CMakeLists.txt`, and `tests/unit/spatial_optimizer_test.cpp` with message:
    `feat(optimizer): add spatial filter DNF and Euclidean/spherical KNN physical candidate matching`

---

### Task 5: End-to-End SQL Integration, Differential Fuzzing, HTAP Concurrency & Full Verification

**Files:**
- Create: `tests/integration/spatial_index_scan_integration_test.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: End-to-end `Database` / `Session` SQL execution, `CREATE INDEX ... USING gist|rtree`, `SET spatial.enable_indexscan`, `EXPLAIN (ANALYZE, BUFFERS)`, `PREPARE` / `EXECUTE`.
- Produces: Complete Stage 2B integration & differential fuzz verification suite.

- [ ] **Step 1: Write `tests/integration/spatial_index_scan_integration_test.cpp` and register in `rocksql_integration_tests`**
  - Implement 6 comprehensive SQL integration scenarios (`SpatialIndexScanIntegrationTest`):
    1. **`DifferentialFuzzAllPredicatesAndFilteredKnn`**: Populates a realistic multi-shape dataset (Points, LineStrings, Polygons including >16 KB `TOAST`ed polygons, `EMPTY` geometries, `NULL`s, plus a `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED` indexed table); verifies `EXPLAIN` selects `SpatialIndexScan` and runs >= 150 deterministic-seed randomized queries across all 12 predicates, `AND`/`OR` combinations, Euclidean KNN (`<->` & `ST_Distance`), `WHERE ... ORDER BY ... LIMIT k OFFSET o`, `SELECT COUNT(*) WHERE geom && ...`, and `emit_dist=true` — asserting **100% identical rows** between `SET spatial.enable_indexscan = on` and `off` (Review Focus #1, #4).
    2. **`AntimeridianAndPolarSphericalLbsParity`**: Populates global WGS84 `SRID=4326` cities + polygons straddling `±180°` (Fiji/Tonga/Samoa/Chukotka/Aleutians) and near `±89.5°` poles; verifies `ST_DWithinSphere` and `ORDER BY ST_DistanceSphere(geom, q) ASC LIMIT k [OFFSET o]` (with and without `WHERE` filters) choose `SpatialIndexScan` and match `spatial.enable_indexscan = off` 100% (Review Focus #3).
    3. **`StrictFaultParityMixedSridInvalidCoordsNanAndEmptyEquals`**: Verifies identical `22023` errors vs `SeqScan` for spatially disjoint `SRID=3857` outlier rows, `SRID=3857 POINT EMPTY`, out-of-range coordinates (`lon=200`), and `NaN` radius — including on `SELECT COUNT(*) WHERE geom && ...`; verifies `0` rows (no error) on empty table, all-`NULL` column, and `ST_DWithinSphere(geom, 'POINT(200 0)', NULL)`; and verifies `WHERE ST_Equals(geom, 'POINT EMPTY')` / `ORDER BY geom <-> q NULLS FIRST LIMIT k` exact parity (Review Focus #1, #2, #4).
    4. **`PreparedStatementsGenericPlanCachingAndMvccIndexVisibility`**: Tests `PREPARE`/`EXECUTE` parameterized queries (`$1` geometry, `$2` radius) across normal / `NULL` / `EMPTY` / out-of-range parameters, Generic Plan invalidation on `SET spatial.enable_indexscan = off` -> `on`, and a `REPEATABLE READ` transaction predating `CREATE INDEX ... USING gist` continuing to execute cleanly without seeing the newer index (Review Focus #5).
    5. **`HtapConcurrencyMvccRyowSsiAndTruncateFallback`**: Tests uncommitted RYOW `INSERT`/`UPDATE`/`DELETE` (including uncommitted mixed-SRID `22023` row), `REPEATABLE READ` snapshot isolation across concurrent updates + `VACUUM` compaction, `SERIALIZABLE` write-skew `40001` detection via SSI prefix lock, and `REPEATABLE READ` historical `TRUNCATE TABLE` snapshot fallback.
    6. **`ExplainAnalyzeBuffersTelemetryAndEvictionTimeoutFallback`**: Verifies `EXPLAIN (ANALYZE, BUFFERS)` emits `(spatial: rtree_nodes=... bbox_candidates=... delta_scanned=... mvcc_filtered=... refine_rejected=...)` and `(storage: ... multiget=...)` on index paths, plus `fallback=exact` with identical results under tight `spatial_index_memory_budget_bytes` LRU eviction / `SET spatial.catchup_timeout_ms = 0` after cold eviction.

- [ ] **Step 2: Build & run full verification matrix**
  - Run: `cmake --build build -j` (verify 0 warnings in `src/` and new test TUs).
  - Run: `python3 scripts/check_layer_deps.py` (must exit `0`, 0 SCCs, Rule 3h & Rule 3k OK).
  - Run targeted suite: `ctest --test-dir build --output-on-failure -R "StrTree|Spatial|Geometry|Sidecar|OptimizerGuc|PlannerExplain|StatsCost" -j4`.
  - Run full non-e2e CTest suite (`ctest --test-dir build --output-on-failure -LE e2e -j4`, plus unsandboxed `AsioServerTest` if sandbox blocks sockets).
  - Expected: 100% PASS, 0 `src/` warnings.

- [ ] **Step 3: Commit Task 5**
  - Commit `tests/integration/spatial_index_scan_integration_test.cpp` and `CMakeLists.txt` with message:
    `test(spatial): add Stage 2B differential fuzz, spherical LBS, fault parity, and HTAP scan integration suite`
