# Spatial Stage 2B: Spatial Index Scan, Exact Filtered Euclidean & Spherical KNN, and Optimizer Pushdown — Design Specification

**Date:** 2026-12-17
**Status:** Ready for User Approval (Builder Check Completed)
**Parent Architecture:** `docs/superpowers/specs/2026-12-17-spatial-htap-architecture-design.md`
**Prerequisite Milestone:** Stage 2A (`cdb45149..5be67d48` — flat `StrTree`, `USING gist`/`rtree` catalog/GUCs/MemoryPool, `SpatialIndexManager` & `.rtree` persistence)
**Target Location:** `docs/superpowers/specs/2026-12-17-spatial-stage-2b-scan-knn-optimizer-design.md`

---

## 1. Intent, Goals, Non-Goals & Anti-Goals

### Intent & Why
Stage 2A delivered RockSQL's persistent asynchronous STR-Tree spatial sidecar (`SidecarKind::SPATIAL_INDEX`, `USING gist` / alias `rtree`) with online backfill, MVCC delta tracking, `TOAST` support, LRU residency, and Zero-WAL crash recovery. However, no query can yet read from a spatial index—all spatial predicates and nearest-neighbor queries still execute as full `SeqScan` (+ `TopN`).

**Stage 2B** completes the **OLTP & Online LBS query path** by wiring `PhysicalSpatialIndexScan` and `physical_spatial_candidates.cpp` into RockSQL's unified CBO, pipeline builder, plan cache, AQE safety gates, and `EXPLAIN (ANALYZE, BUFFERS)` telemetry. It accelerates both:
1. **2D Range & Topological Predicate Scans** (`&&`, `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`, `ST_Touches`, `ST_Crosses`, `ST_Overlaps`, `ST_Equals`, `ST_DWithin`, `ST_DWithinSphere`) — including multi-predicate `AND` (BBox intersection narrowing) and bounded `OR` (DNF multi-window union deduplication).
2. **Exact Best-First Iterative Filtered KNN** for **both** planar Euclidean (`ORDER BY geom <-> q` / `ST_Distance(geom, q)`) **and** WGS84 spherical meters (`ORDER BY ST_DistanceSphere(geom, q)`), with arbitrary residual `WHERE` filters, automatic conjunctive spatial window clipping (e.g., `WHERE ST_DWithin(geom, q, r) ORDER BY geom <-> q LIMIT k`), `LIMIT`/`OFFSET` support, optional direct distance-column emission, and exact `NULLS LAST` parity.

### Goals
1. **Unify & Extend `StrTreeKnnCursor` (`src/common/types/`)**:
   - Promote `BBoxMinSphericalDistMeters` (already proven in Stage 1B `geometry_ops.cpp`) into `geometry_types.hpp` as the single source of truth shared by `geometry_ops.cpp` and `str_tree.{hpp,cpp}`.
   - Extend `StrTreeKnnCursor` with a `StrTreeDistanceMetric` (`EUCLIDEAN_SQ` vs `SPHERICAL_METERS`) and an optional `BBox2D` clip window (`std::optional<BBox2D> clip_bbox`) so Best-First traversal supports both planar and antimeridian/pole-safe spherical KNN plus window-clipped filtered KNN without duplicating heap logic.
2. **Deliver `PhysicalSpatialIndexScan` (`src/execution/operators/spatial_index_scan.{hpp,cpp}`)**:
   - Reuse `SidecarScanHelper` (`src/execution/operators/sidecar_scan_helper.{hpp,cpp}`, added to `check_layer_deps.py` Rule 3h allowlist) for `TRUNCATE` generation resolution, `SERIALIZABLE` SSI prefix lock, `spatial.catchup_timeout_ms` catch-up, O(W) RYOW overlay, batched `MultiGet` MVCC verification, residual filter evaluation, and exact full-table fallback.
   - Guarantee **100% semantic and fault-ordering parity with `SeqScan`** (including `22023` mixed-SRID / invalid geographic coordinate errors, `EMPTY` / `NULL` `NULLS LAST` ordering, `PreparedGeometry`-accelerated Refine, and zero-column `COUNT(*)` fast path on exact `&&` queries).
3. **Deliver Optimizer Candidate Matching & Costing (`src/optimizer/physical/physical_spatial_candidates.cpp`, `cost_model_physical.cpp`)**:
   - Compete `PhysicalSpatialIndexScanNode` in `LowerGetLeaf` (Candidate 2f: Predicate Filter) and `LowerLimitNode` (KNN Top-K) gated on `toggles.enable_indexscan && toggles.enable_spatial_indexscan`.
   - Price spatial index scans using conservative Stage 2B heuristics (ready for drop-in Stage 3A 2D grid histogram selectivity replacement).
4. **Complete Engine Plumbing & Telemetry**:
   - Wire `PhysicalPlanKind::SPATIAL_INDEX_SCAN` across `physical_plan.hpp` (`OperatorTelemetry` + `ForEachPhysicalNodeExpr`), `explain.cpp`, `telemetry.cpp`, `physical_optimizer.cpp`, `plan_cache_manager.cpp`, `aqe_safety_gates.cpp`, `pipeline_builder.cpp`, and `pipeline_builder_scans.cpp`.
5. **Differential Verification**:
   - Verify exact result-set and error-code parity against `SET spatial.enable_indexscan = off` (`SeqScan`) across unit tests, SQL integration tests, Prepared Statements / Generic Plans, concurrent MVCC/RYOW/SSI transactions, and randomized differential fuzzing.

### Non-Goals (Deferred to Later Stages)
- **2D Spatial Histograms & `ANALYZE` spatial stats (`SpatialColumnStatsPb`)**: Deferred to **Stage 3A**; Stage 2B uses clean heuristic selectivity constants (`0.05` for point/envelope/topological predicates, distance-aware / `k / N` heuristics for KNN) with a clear seam in `SelectivityEstimator` / `physical_spatial_candidates.cpp`.
- **PAX Columnar Spatial ZoneMaps**: Deferred to **Stage 3A**.
- **Native Parallel `SPATIAL_JOIN` Operator**: Deferred to **Stage 3B**.
- **`ST_Disjoint` index pushdown**: `ST_Disjoint` is anti-selective (matches nearly the entire table outside `q.bbox`) and intentionally stays on `SeqScan` / PAX.
- **Multi-column or expression-key GiST indexes**: Deferred per master spec (computed geometries continue using `GENERATED ALWAYS AS (...) STORED`).
- **`ORDER BY geom <-> q DESC LIMIT k` (farthest-neighbor)**: Only `ASC [NULLS LAST]` (or `NULLS FIRST` when `col` is provably non-NULL & non-EMPTY) uses the Best-First min-heap; `DESC` stays on `SeqScan + TopN`.

### Anti-Goals (Hard Invariants)
- **Zero compile-firewall regressions** (`python3 scripts/check_layer_deps.py` exit `0`, `0` SCCs):
  - `src/spatial_index/` remains strictly isolated under Rule 3k.
  - `sidecar_scan_helper.hpp` remains strictly private under Rule 3h (allowlist expanded by exactly one file: `execution/operators/spatial_index_scan.cpp`).
  - Zero `<geos_c.h>` outside `src/common/types/geometry_geos.cpp`; zero `dynamic_cast<...>`; zero new `thread_local`; all touched `.cpp` TUs `<= 2,500` LOC; zero `src/` compiler warnings.
- **Zero silent wrong results or missed spatial `22023` errors**:
  - Following RockSQL's established single-index/sidecar contract (`B-Tree`, `HNSW`, `BM25`, `Trigram`, `GIN`), every non-faulting query executed with `spatial.enable_indexscan = on` MUST return the exact same rows (and deterministic order for KNN) as `spatial.enable_indexscan = off`, AND every pushed spatial predicate/KNN operation MUST preserve exact `SQLSTATE 22023` parity (mixed SRID, invalid geographic coordinates, `NaN` radius, empty-table / all-`NULL` / `NULL`-radius no-fault behavior) with `SeqScan`. Unpushed `WHERE` conjuncts (e.g., `1 / x > 0`) on rows pruned by the spatial index are not evaluated, matching PostgreSQL and all sibling RockSQL index scans (no `kExprPropMayFaultCore` barrier in the candidate matcher).
  - No `COUNT(*)` / zero-column optimization may bypass SRID validation or exact Refine for non-`&&` predicates.

---

## 2. Architectural Approaches Considered

### Approach 1 (Selected): Unified `PhysicalSpatialIndexScan` (`PREDICATE_FILTER` + `KNN_TOPK`) with Pluggable Euclidean/Spherical `StrTreeKnnCursor` & Multi-Predicate DNF/Clip Support
- **Design**:
  - Extend `StrTreeKnnCursor` in `rocksql_common` with `StrTreeDistanceMetric` (`EUCLIDEAN_SQ`, `SPHERICAL_METERS`) and optional `clip_bbox` using `BBoxMinSphericalDistMeters` promoted into `geometry_types.hpp`.
  - Build one leaf `PhysicalSource` operator (`PhysicalSpatialIndexScan`) supporting two modes (`SpatialScanMode::PREDICATE_FILTER` and `SpatialScanMode::KNN_TOPK`), mirroring `PhysicalTrigramIndexScan` and `PhysicalVectorIndexScan`.
  - Support multi-predicate `AND`/`OR` DNF in `PREDICATE_FILTER` mode (with leaf-level BBox pre-filtering `OVERLAPS` / `ITEM_CONTAINS_QUERY` / `QUERY_CONTAINS_ITEM` / `BBOX_EQUALS` and antimeridian 2-window splitting for `ST_DWithinSphere`), and automatic conjunctive spatial window clipping in `KNN_TOPK` mode.
  - Keep the full original predicate in `PhysicalSpatialIndexScanNode::residual_filter` (using an `index_path_exact_bbox_only` flag to skip `residual_filter` on the fast path for pure `&&` queries while always preserving exact fallback semantics).
- **Trade-offs**:
  - Slightly richer `PhysicalSpatialIndexScanNode` descriptor (~50 lines in `physical_plan.hpp`) compared to single-predicate-only pushdown, but directly covers real-world LBS workloads (viewport + category + spherical/planar nearest-K, multi-zone `OR`, antimeridian queries) with zero Stage 2B rework and clean Stage 3A histogram hook-in.

### Approach 2 (Rejected): Euclidean-Only KNN + Single-Predicate-Only Pushdown
- **Why rejected**: Leaves `ORDER BY ST_DistanceSphere(geom, q) LIMIT k` (the primary `SRID=4326` LBS query) unindexed on `SeqScan + TopN`, cannot narrow `WHERE geom && viewport AND ST_DWithin(geom, pt, 1000)` or `WHERE ST_Intersects(geom, poly1) OR ST_Intersects(geom, poly2)`, and forces a later breaking refactor of `StrTreeKnnCursor` and `PhysicalSpatialIndexScanNode`.

### Approach 3 (Rejected): Split into Separate `PhysicalSpatialFilterScan` and `PhysicalSpatialKnnScan` Operators
- **Why rejected**: Duplicates ~60% of scaffolding (`PrepareSidecarScanPrefix`, `TryCatchUpSidecar`, SRID/geographic parity gate, RYOW overlay, telemetry flush, `plan_cache_manager` / `aqe_safety_gates` / `pipeline_builder` / `explain` dispatch), contradicting RockSQL's unified operator pattern established by `PhysicalBm25IndexScan` and `PhysicalTrigramIndexScan`.

---

## 3. Shared Math & `StrTreeKnnCursor` Extensions (`src/common/types/`)

### 3.1 Promoting Spherical Lower Bound to `src/common/types/geometry_types.hpp`
Move `kWgs84MeanRadiusMeters = 6371008.8` and `BBoxMinSphericalDistMeters(const BBox2D& a, const BBox2D& b)` into `src/common/types/geometry_types.hpp` (using only `<algorithm>`, `<cmath>`, `<numbers>`):
- Re-export `kWgs84MeanRadiusMeters` in `geometry_ops.hpp` (`using rocksql::kWgs84MeanRadiusMeters;` or `inline constexpr`) so existing callers stay untouched.
- Replace the anonymous helper `SphericalBBoxMinDistMetersLowerBound` in `src/common/types/geometry_ops.cpp` with a direct call to `BBoxMinSphericalDistMeters(a, b)` — zero duplicated math.
- **Monotonicity & Admissibility Proof**:
  - For any `child.bbox ⊆ parent.bbox`, `dy_deg(q, parent) <= dy_deg(q, child)`, wrapped `dx_deg(q, parent) <= dx_deg(q, child)`, and `max_abs_lat(q, parent) >= max_abs_lat(q, child)` (so `cos(max_abs_lat)` is smaller or equal).
  - Thus `BBoxMinSphericalDistMeters(q, parent) <= BBoxMinSphericalDistMeters(q, child) <= EvalDistanceSphere(g_child, g_q)` holds unconditionally for **both** Point and non-Point geometries (including intersecting polygons where `dy = dx = 0 -> 0.0`, and across the `±180°` antimeridian and `±90°` poles), with the `1.0 - 1e-12` FPU guard preventing ULP false pruning.
- Also add pure C++20 `BBox2D` utility helpers in `geometry_types.hpp`:
  - `BBoxIntersection(const BBox2D& a, const BBox2D& b) -> std::optional<BBox2D>` (returns `std::nullopt` when disjoint).
  - `ExpandBBoxEuclidean(const BBox2D& b, double radius) -> std::optional<BBox2D>` (returns `std::nullopt` if non-finite overflow).
  - `ExpandBBoxSpherical(const BBox2D& b, double meters, std::array<BBox2D, 2>* out_boxes) -> size_t` (returns `1` for normal/pole-clamped expansion or `2` when splitting cleanly across `±180°` antimeridian; returns `0` if `meters` is `+Inf` or non-finite to signal exact fallback).
    - **Formula**:
      - `delta_lat = (meters / kWgs84MeanRadiusMeters) * (180.0 / pi) * (1.0 + 1e-6)`
      - `lat_min = std::max(-90.0, b.min_y - delta_lat)`, `lat_max = std::min(90.0, b.max_y + delta_lat)`
      - If `lat_min <= -89.9 || lat_max >= 89.9`: return `1` box `{-180.0, lat_min, 180.0, lat_max}` (full longitude band, still prunes by latitude!).
      - Else `max_abs_lat = std::max(std::abs(lat_min), std::abs(lat_max))`, `delta_lon = delta_lat / std::cos(max_abs_lat * pi / 180.0)`.
      - If `delta_lon >= 180.0` or `(b.max_x - b.min_x) + 2.0 * delta_lon >= 360.0`: return `1` box `{-180.0, lat_min, 180.0, lat_max}`.
      - If `b.min_x - delta_lon < -180.0`: return `2` boxes: `{-180.0, lat_min, std::min(180.0, b.max_x + delta_lon), lat_max}` and `{b.min_x - delta_lon + 360.0, lat_min, 180.0, lat_max}`.
      - If `b.max_x + delta_lon > 180.0`: return `2` boxes: `{std::max(-180.0, b.min_x - delta_lon), lat_min, 180.0, lat_max}` and `{-180.0, lat_min, b.max_x + delta_lon - 360.0, lat_max}`.
      - Else return `1` box `{b.min_x - delta_lon, lat_min, b.max_x + delta_lon, lat_max}`.

### 3.2 Extending `StrTreeKnnCursor` (`src/common/types/str_tree.{hpp,cpp}`)
Add backward-compatible metric + clip support to `StrTreeKnnCursor`:
```cpp
enum class StrTreeDistanceMetric : uint8_t {
  EUCLIDEAN_SQ = 0,      // BBoxMinDistSq(query_bbox, target_bbox)
  SPHERICAL_METERS = 1,  // BBoxMinSphericalDistMeters(query_bbox, target_bbox)
};
```
- Constructor signature (backward compatible with all Stage 2A callers):
  ```cpp
  StrTreeKnnCursor(const StrTree* tree, BBox2D query_bbox,
                   StrTreeDistanceMetric metric = StrTreeDistanceMetric::EUCLIDEAN_SQ,
                   std::optional<BBox2D> clip_bbox = std::nullopt);
  ```
- Behavior:
  - When `clip_bbox.has_value()`: skip pushing the root, any internal child node, or any leaf item whose `bbox` fails `BBoxOverlaps(bbox, *clip_bbox)` (if `*clip_bbox` is inverted/NaN, heap starts empty).
  - Distance key (`min_dist_key`): `BBoxMinDistSq` for `EUCLIDEAN_SQ`, `BBoxMinSphericalDistMeters` for `SPHERICAL_METERS`.
  - Keep `Next(uint64_t* out_payload_id, double* out_min_dist, uint64_t* nodes_visited = nullptr)` and `PeekMinDist(double* out_min_dist)` (retaining `PeekMinDistSq` as a forwarding inline alias so Stage 2A unit tests remain 100% source-compatible).
  - Note: `PhysicalSpatialIndexScan` converts Euclidean `min_dist_sq` to `std::sqrt(min_dist_sq)` (or compares `min_dist_sq > k_dist * k_dist` with a `1e-12` relative epsilon guard!) when checking the exact termination condition against `accepted.top().exact_distance`.

---

## 4. Physical Plan IR, Telemetry & Engine Plumbing

### 4.1 `PhysicalSpatialIndexScanNode` (`src/plan/physical_plan.hpp`)
Add `PhysicalPlanKind::SPATIAL_INDEX_SCAN` immediately after `GIN_INDEX_SCAN`, and define clean binder-free descriptors:

```cpp
enum class SpatialScanMode : uint8_t {
  PREDICATE_FILTER = 0,  // Unordered BBox/topological/DWithin DNF scan
  KNN_TOPK = 1,          // Best-First iterative exact KNN (`<->` / ST_Distance / ST_DistanceSphere)
};

enum class SpatialPredKind : uint8_t {
  BBOX_OVERLAPS = 0,       // && / st_bbox_overlaps
  INTERSECTS = 1,          // st_intersects
  CONTAINS = 2,            // st_contains(col, q)  -> leaf BBoxContains(item, q)
  WITHIN = 3,              // st_within(col, q)    -> leaf BBoxContains(q, item)
  COVERS = 4,              // st_covers(col, q)    -> leaf BBoxContains(item, q)
  COVERED_BY = 5,          // st_coveredby(col, q) -> leaf BBoxContains(q, item)
  TOUCHES = 6,             // st_touches
  CROSSES = 7,             // st_crosses
  OVERLAPS = 8,            // st_overlaps
  EQUALS = 9,              // st_equals            -> leaf BBoxEquals(item, q)
  DWITHIN = 10,            // st_dwithin(col, q, r)
  DWITHIN_SPHERE = 11,     // st_dwithinsphere(col, q, meters)
};

enum class SpatialKnnMetric : uint8_t {
  EUCLIDEAN = 0,  // geom <-> q / st_distance(geom, q)
  SPHERICAL = 1,  // st_distancesphere(geom, q)
};

// Single pushed spatial predicate atom on `indexed_col_idx`.
// Directional predicates (`st_contains(q, col)` -> `WITHIN`, `st_within(q, col)` ->
// `CONTAINS`, `st_covers(q, col)` -> `COVERED_BY`, `st_coveredby(q, col)` ->
// `COVERS`) are normalized at optimization time so `col` is always the LHS.
struct SpatialPredicateAtom {
  SpatialPredKind kind = SpatialPredKind::BBOX_OVERLAPS;
  std::unique_ptr<PhysicalExpr> query_geom_expr;  // Evaluated once -> GEOMETRY
  std::unique_ptr<PhysicalExpr> radius_expr;      // Non-null only for DWITHIN / DWITHIN_SPHERE

  [[nodiscard]] SpatialPredicateAtom Clone() const;
};
```

Fields on `PhysicalSpatialIndexScanNode : PhysicalPlanNode`:
- `std::shared_ptr<const TableCatalogEntry> table;`
- `IndexCatalogEntry index;`
- `uint32_t indexed_col_idx = 0;`
- `SpatialScanMode mode = SpatialScanMode::PREDICATE_FILTER;`
- **For `PREDICATE_FILTER` mode**:
  - `std::vector<std::vector<SpatialPredicateAtom>> predicate_dnf;` — logical `OR` of `AND`-conjunction branches (`<= kMaxSpatialDnfBranches = 16`). Every branch has `>= 1` spatial atom targeting `indexed_col_idx`.
  - `bool index_path_exact_bbox_only = false;` — `true` ONLY when every `WHERE` conjunct was a pure `BBOX_OVERLAPS` (`&&`) atom in `predicate_dnf` with zero extra residual predicates; enables skipping `residual_filter` (and enabling zero-column `COUNT(*)` existence fast path) on the index path once the SRID parity gate passes.
- **For `KNN_TOPK` mode**:
  - `SpatialKnnMetric knn_metric = SpatialKnnMetric::EUCLIDEAN;`
  - `std::unique_ptr<PhysicalExpr> knn_query_expr;` — evaluated once -> `GEOMETRY`.
  - `std::vector<SpatialPredicateAtom> knn_window_atoms;` — optional conjunctive spatial `WHERE` predicates on `indexed_col_idx` used to clip the Best-First search window (and cap distance when `DWITHIN`/`DWITHIN_SPHERE` matches `knn_query_expr` & `knn_metric`).
  - `uint64_t limit = 0;`
  - `uint64_t offset = 0;`
  - `bool emit_distance_col = false;` — appends `FLOAT8` exact distance column to output schema.
  - `bool col_is_not_null = false;` — true if schema is `NOT NULL` or `WHERE` rejects NULLs on `indexed_col_idx`.
  - `bool filter_excludes_empty = false;` — true iff `WHERE` includes at least one conjunctive pushed spatial predicate on `indexed_col_idx` that provably returns `FALSE` on `EMPTY` rows (all pushed kinds EXCEPT `EQUALS`, OR `EQUALS` whose `query_geom_expr` is a statically non-`NULL`, non-`EMPTY` constant), avoiding unnecessary `NULLS LAST` fallback when fewer than `limit + offset` rows match!
- **Shared fields**:
  - `std::vector<uint32_t> projected_col_indices;`
  - `std::unique_ptr<PhysicalExpr> residual_filter;` — ALWAYS holds the complete exact `WHERE` predicate so fallback scans and Refine are 100% lossless.
  - `double spatial_selectivity = 0.05;`
  - `double filter_selectivity = 1.0;`

Update `ForEachPhysicalNodeExpr` in `src/plan/physical_plan.hpp` to visit every `query_geom_expr`, `radius_expr` (in `predicate_dnf` and `knn_window_atoms`), `knn_query_expr`, and `residual_filter`.

### 4.2 `OperatorTelemetry`, `PipelineTelemetryTable` & `EXPLAIN (ANALYZE, BUFFERS)`
- Add dedicated fields to `OperatorTelemetry` (`src/plan/physical_plan.hpp`):
  ```cpp
  // Native STR-Tree spatial index scan telemetry (`EXPLAIN (ANALYZE, BUFFERS)`).
  uint64_t spatial_rtree_nodes_visited = 0;
  uint64_t spatial_bbox_candidates = 0;
  uint64_t spatial_delta_scanned = 0;
  uint64_t spatial_mvcc_filtered = 0;
  uint64_t spatial_refine_rejected = 0;
  bool spatial_fallback_exact = false;
  ```
- Add `PipelineTelemetryTable::AddSpatialIndexStats(...)` in `src/execution/telemetry.{hpp,cpp}`.
- Update `src/plan/explain.cpp`:
  - Plan line format:
    - Predicate mode: `SpatialIndexScan on <tbl> using <idx> (mode=filter, pred=<summary>, cols=[...], filter=...)`
    - KNN mode: `SpatialIndexScan on <tbl> using <idx> (mode=knn, metric=<euclidean|spherical>, limit=K[, offset=O], cols=[...][, emit_dist=true][, filter=...])`
  - Include `PhysicalPlanKind::SPATIAL_INDEX_SCAN` in `is_storage_op` (so `EXPLAIN (ANALYZE, BUFFERS)` prints `(storage: cache_hit=... multiget=... toast_fetches=...)`).
  - Emit spatial telemetry block when `is_spatial_scan || has_spatial_stats`:
    `(spatial: rtree_nodes=N bbox_candidates=C delta_scanned=D mvcc_filtered=M refine_rejected=R[ fallback=exact])`

### 4.3 Engine Integration Touchpoints
Every existing sidecar-scan switch must handle `PhysicalPlanKind::SPATIAL_INDEX_SCAN`:
1. **`src/optimizer/physical/physical_optimizer.cpp`**: `MarkSubtreePreserveOrder` returns on `SPATIAL_INDEX_SCAN` (same as `VECTOR`/`BM25`/`TRIGRAM`/`GIN`).
2. **`src/optimizer/cbo/cost_model.{hpp,cpp}` & `cost_model_physical.cpp`**:
   - `ResolvePhysicalColumnSources`: map `projected_col_indices` + optional trailing `emit_distance_col` slot.
   - `PhysicalSubtreeHasParallelSource`: `false` (serial source, matching other sidecar scans).
   - `EstimateSpatialIndexScanCost(...)`:
     - **Predicate mode**:
       - `est_candidates = clamp(base_rows * spatial_selectivity, 1.0, base_rows)`
       - `tree_nodes = ceil(log_{node_cap}(max(base_rows, 2))) + ceil(est_candidates / max(node_cap / 2, 1))`
       - `cost = tree_nodes * cpu_index_tuple_cost + est_candidates * (random_page_cost * 0.25 + cpu_tuple_cost + refine_cpu)` (where `refine_cpu` is lower for pure `&&` and slightly higher for GEOS Refine, while remaining far cheaper than `SeqScan` at `spatial_selectivity <= 0.15` on tables above tiny row counts).
     - **KNN mode**:
       - `need = max(limit + offset, 1)`
       - `est_visited = min(base_rows, ceil((need / clamp(filter_selectivity, 0.01, 1.0)) * 1.5))`
       - `tree_nodes = ceil(log_{node_cap}(max(base_rows, 2))) * 2 + ceil(est_visited / max(node_cap / 2, 1))`
       - `cost = tree_nodes * cpu_index_tuple_cost + est_visited * (random_page_cost * 0.25 + cpu_tuple_cost + dist_cpu)`
       - `estimated_rows = min(base_rows * filter_selectivity, (double)limit)` (and `startup_cost` reflects Best-First execution).
3. **`src/server/plan_cache_manager.cpp`**:
   - Hash `table_id`, `index_id`, `mode`, `knn_metric`, `limit`, `offset`, `emit_distance_col`, `col_is_not_null`, `filter_excludes_empty`, `index_path_exact_bbox_only`, `predicate_dnf.size()`, `knn_window_atoms.size()`, `projected_col_indices.size()`.
   - `CollectPlanMaxIndexCreatedCommitTs`: record `sscan.index.created_commit_ts` so Generic Plans respect MVCC index creation visibility!
4. **`src/execution/aqe_safety_gates.cpp`**:
   - Check `table != nullptr`, `min_compatible_read_ts`, and `PhysicalExprIsPureAndFaultFree` on every `query_geom_expr`, `radius_expr`, `knn_query_expr`, and `residual_filter`.
5. **`src/execution/pipeline_builder.cpp` & `pipeline_builder_scans.cpp`**:
   - Wire `PhysicalPlanKind::SPATIAL_INDEX_SCAN` -> `PhysicalSpatialIndexScan` (`out.must_run_serial = true`), cloning all owned `PhysicalExpr`s.
6. **`scripts/check_layer_deps.py`**:
   - Add `"execution/operators/spatial_index_scan.cpp"` to Rule 3h's `sidecar_helper_allowlist` (and verify Rule 3k stays untouched & green).

---

## 5. Execution Operator Design (`src/execution/operators/spatial_index_scan.{hpp,cpp}`)

### 5.1 Common Execution Preamble (`ExecuteSearch()`)
Executed lazily on the first `GetData(chunk)` call (materializing results into `results_` and streaming `DataChunk` batches via `sidecar_scan::EmitSidecarResultBatch`):

1. **Prefix & Isolation Setup**:
   - Call `sidecar_scan::PrepareSidecarScanPrefix(*txn_, *table_, /*record_ssi_if_serializable=*/true)`.
   - If `prefix.is_historical_generation`: immediately route to exact fallback (`ExecuteExactFallback`).
2. **One-Shot Scalar Parameter / Query Evaluation**:
   - Evaluate all pushed `query_geom_expr` / `radius_expr` (in `predicate_dnf` or `knn_query_expr` + `knn_window_atoms`) via `EvalScalarOnce(..., exec_ctx_)`.
   - Validate each non-NULL `GEOMETRY` payload via `geometry_codec::ReadHeader(raw)` (propagating any payload corruption error cleanly).
   - **No-Eager-Fault Rule (Architect Call, mirroring `PhysicalTrigramIndexScan`)**: Do **NOT** throw `22023` immediately before inspecting the table when a `DWITHIN`/`DWITHIN_SPHERE` radius is `NaN`, or when `CheckGeographicOperand(query_hdr)` fails on a non-NULL `query_geom` in `SPHERICAL` KNN or `DWITHIN_SPHERE` (when `radius` is non-NULL; note a `NULL` radius on `DWITHIN_SPHERE` makes the strict SQL function return `NULL` without checking coordinates!). Instead, route those invalid-operand cases to `ExecuteExactFallback` so `SQLSTATE 22023` is raised if and only if a matching non-NULL row actually reaches the spatial function (returning `0` rows cleanly on empty tables, all-`NULL` columns, or short-circuited `WHERE` clauses, matching `SeqScan` 100%).
3. **Sidecar Catch-Up & Lock-Free Snapshot**:
   - Read `timeout_ms = exec_ctx_->query_config.spatial_catchup_timeout_ms` (default `200`) and `knn_batch_size = exec_ctx_->query_config.spatial_knn_batch_size` (default `64`).
   - Call `sidecar_scan::TryCatchUpSidecar<SpatialIndexManager, SpatialIndex>(mgr, index_.index_id, artifact_id, txn_->read_ts(), timeout_ms, activity)`.
   - If returned `idx == nullptr` (missing manager, timeout, evicted/reload timeout, resyncing, or rotated artifact) OR `!idx->SnapshotForSearch(txn_->read_ts(), &snapshot)`: route cleanly to `ExecuteExactFallback`.
   - **Self-consistency check**: verify `snapshot.indexed_col_idx == indexed_col_idx_` (guards against unexpected concurrent metadata drift; falls back if mismatched).
4. **O(W) Read-Your-Own-Writes (RYOW) Overlay**:
   - Call `sidecar_scan::ScanUncommittedTableRows(*txn_, *table_, prefix.tbl_prefix, prefix.tbl_upper, /*decode_cols=*/{indexed_col_idx_}, &superseded_pks, ...)`:
     - Zero-cost O(1) short-circuit when `!txn_->HasWritesInPrefix(prefix.tbl_prefix)`.
     - Every local `PUT` and `DELETE` inserts its `logical_pk` into `superseded_pks` (masking stale committed entries in `snapshot.segment` and `snapshot.delta_entries`).
     - Each live `PUT` inspects `row[0]` (`indexed_col_idx_`):
       - If `NULL`: records `ryow_has_null = true`.
       - Else `ReadHeader`:
         - Fold `hdr.srid` into `ryow_uniform_srid` (using the exact same `MergeUniformSrid` lattice: `0` identity, `S` homogeneous, `-1` mixed).
         - If `hdr.is_empty()`: sets `ryow_has_empty = true`.
         - Else expands `ryow_extent_bbox` with `hdr.bbox` and appends `{logical_pk, hdr.srid, hdr.bbox}` into `ryow_live_entries`.
     - If `ryow_live_entries.size() > kMaxRyowOverlayEntries` (e.g., `65536` uncommitted rows in one txn), fall back cleanly to `ExecuteExactFallback` to bound overlay memory.
5. **Strict `SeqScan` Fault-Ordering Parity Gate**:
   - Merge table-wide SRID & extent across `(snapshot, ryow)`:
     - `combined_uniform_srid = MergeUniformSrid(snapshot.snapshot_uniform_srid, ryow_uniform_srid)`.
     - `combined_extent = Union(snapshot.snapshot_extent_bbox, ryow_extent_bbox)`.
   - **Check A (SRID Compatibility)**: For every non-NULL evaluated query geometry `q` (whether `EMPTY` or non-empty):
     - If `q.srid != 0 && (combined_uniform_srid == -1 || (combined_uniform_srid != 0 && combined_uniform_srid != q.srid))`:
       -> Fall back to `ExecuteExactFallback` so `SQLSTATE 22023` is raised on the exact first conflicting row identically to `SeqScan`!
   - **Check B (Geographic Bounds for `DWITHIN_SPHERE` / `SPHERICAL` KNN)**:
     - If any pushed spherical operation has a non-NULL query geometry (and non-NULL radius for `DWITHIN_SPHERE`):
       - Require `combined_uniform_srid == 0 || combined_uniform_srid == 4326`.
       - If `combined_extent` is non-empty, require `combined_extent.min_x >= -180.0 && combined_extent.max_x <= 180.0 && combined_extent.min_y >= -90.0 && combined_extent.max_y <= 90.0`.
       - Otherwise -> fall back to `ExecuteExactFallback` so `SQLSTATE 22023` is raised identically to `SeqScan`!

### 5.2 Mode 1 — `PREDICATE_FILTER` Execution
1. **Compile Evaluated `predicate_dnf` into Sound Per-Atom Filters & Driver Windows**:
   - For each `OR`-branch in `predicate_dnf`:
     - Initialize empty per-atom box filter list `atom_filters` (`AtomBoxFilter { std::vector<BBox2D> boxes; }`, holding 1 box or 2 boxes for antimeridian `DWITHIN_SPHERE`), empty `tightness` list (`ITEM_CONTAINS_QUERY`, `QUERY_CONTAINS_ITEM`, `BBOX_EQUALS`), and `std::optional<BBox2D> containment_box`.
     - For each `AND`-atom in the branch:
       - If `query_geom` is `NULL`, or (`DWITHIN`/`DWITHIN_SPHERE` with `radius` `NULL` or `< 0.0`): this `AND`-branch is unsatisfiable -> drop the entire branch cleanly! (Note: for `DWITHIN_SPHERE`, a `NULL` radius drops the branch cleanly without triggering `CheckGeographicOperand`!)
       - If `query_geom` is `EMPTY`:
         - For `SpatialPredKind::EQUALS` (`ST_Equals(EMPTY, EMPTY) == TRUE` in `geometry_ops.cpp`): if `snapshot.has_empty_rows || ryow_has_empty`, route cleanly to `ExecuteExactFallback` (since STR-Tree omits `EMPTY` PKs); otherwise no `EMPTY` row exists in the table, so this `AND`-branch is unsatisfiable and cleanly dropped!
         - For all other `SpatialPredKind` values (which return `FALSE` on `EMPTY`): this `AND`-branch is unsatisfiable -> drop cleanly!
       - If `DWITHIN`/`DWITHIN_SPHERE` with `NaN` radius: routed earlier to `ExecuteExactFallback`; if `+Inf` radius (or overflowing Euclidean expansion), the atom imposes no finite bounding-box bound (if ALL atoms in an active branch lack finite bounds, route cleanly to `ExecuteExactFallback`).
       - Otherwise compute the atom's 1 (or 2, for antimeridian `DWITHIN_SPHERE`) `BBox2D` window(s) and append them as an `AtomBoxFilter` to `atom_filters` (**preserving every atom losslessly without falsely intersecting disjoint overlap boxes**, because non-point geometries such as polygons/linestrings can satisfy two disjoint `&&`/`ST_Intersects`/`ST_Contains` query boxes simultaneously, and antimeridian 2-box splits `AND`-ed with another atom can overlap on either arm).
       - For `WITHIN` / `COVERED_BY` / `EQUALS` (`item.bbox ⊆ q.bbox`): intersect `q.bbox` into `containment_box`; if `containment_box` becomes empty -> branch is genuinely unsatisfiable (`unsat`). Once all atoms are processed, if `containment_box` is present and any `af` in `atom_filters` has zero boxes overlapping `*containment_box` (or any `ITEM_CONTAINS_QUERY` tightness check has `!(q.bbox ⊆ *containment_box)`) -> genuinely `unsat`.
       - Select sound `driver_boxes` to drive STR-Tree traversal without false pruning: start from `containment_box` (if present) and fold single-box filters via `BBoxIntersection` **only when non-empty** (by 2D axis-aligned Helly's theorem, `BBoxOverlaps(X, A) && BBoxOverlaps(X, B) <=> BBoxOverlaps(X, A ∩ B)` when `A ∩ B != empty`; when disjoint, never mark `unsat`, instead pick the smaller-area single box), falling back to the smallest-total-area 2-box antimeridian filter only when no single-box filter exists.
       - Record leaf-level tightness constraints:
         - `CONTAINS` / `COVERS`: `BBoxContains(item.bbox, atom_query.bbox)`
         - `WITHIN` / `COVERED_BY`: `BBoxContains(atom_query.bbox, item.bbox)`
         - `EQUALS`: `BBoxEquals(item.bbox, atom_query.bbox)`
   - If ALL `OR`-branches are unsatisfiable (empty `compiled_branches`): return 0 rows immediately! (Safe because Step 5's SRID & geographic bounds parity gate already passed!)
2. **Candidate Gathering & Deduplication**:
   - Maintain `ankerl::unordered_dense::set<std::string_view>` (or `std::string`) `seen_pks` + `std::vector<std::string> candidate_pks`.
   - For each compiled branch:
     - **Segment STR-Tree**: for each `win_box` in `driver_boxes`, traverse `snapshot.segment->tree()`, pruning root and internal child `node.bbox` whenever `!BBoxOverlaps(node.bbox, win_box)` or `!MatchesAllAtomFilters(node.bbox, atom_filters)` (monotone since descendant MBR `⊆ node.bbox`), and pruning visited leaf `StrTreeItem`s via `BBoxOverlaps(item.bbox, win_box)`, `MatchesAllAtomFilters(item.bbox, atom_filters)`, and `MatchesTightness(item.bbox, tightness)` directly on `item.bbox` before looking up `snapshot.segment->GetPk(item.payload_id)`.
     - **Delta Entries**: scan `snapshot.delta_entries` (`++delta_scanned_`), check `MatchesAnyBox(entry.bbox, driver_boxes)`, `MatchesAllAtomFilters(entry.bbox, atom_filters)`, and `MatchesTightness(entry.bbox, tightness)`, skip if in `ryow_superseded_pks` or `seen_pks`.
     - **RYOW Live Entries**: scan `ryow_live_entries`, check `MatchesAnyBox(entry.bbox, driver_boxes)`, `MatchesAllAtomFilters(entry.bbox, atom_filters)`, and `MatchesTightness(entry.bbox, tightness)`, skip if in `seen_pks`.
   - Record `bbox_candidates_ = candidate_pks.size()`.
3. **Batched MVCC Verification & Refine**:
   - Process `candidate_pks` in batches of `kVerifyBatchSize = 1024`:
     - Check cooperative cancellation (`exec_ctx_->CheckCancelled()`).
     - `ExpressionExecutor* active_filter = index_path_exact_bbox_only_ ? nullptr : filter_exec_.get();`
     - Call `sidecar_scan::VerifyAndFetchBaseRows(*txn_, *table_, prefix.tbl_prefix, batch_views, full_schema_types_, all_col_indices_, projected_col_indices_, active_filter, /*require_full_row=*/false, /*allow_zero_col_fast_path=*/index_path_exact_bbox_only_, &mvcc_filtered_, &refine_rejected_, &verified)`.
     - Append surviving rows (projected via `ExtractProjectedValues`, or empty placeholder rows when `verified.zero_col_only`) into `results_`.
   - **Note on `PreparedGeometry` Refine**: Because `filter_exec_` owns a dedicated `ExpressionState` -> `FunctionContext::prepared_geom_cache` (Stage 1B), every constant/parameter polygon predicate in `residual_filter_` automatically builds and reuses its `GEOSPreparedGeometry` handle across all verified candidates with zero extra code!

### 5.3 Mode 2 — `KNN_TOPK` Execution (Best-First Iterative Exact Filtered KNN)
1. **Null / Empty Query Handling**:
   - If `limit_ == 0`: return 0 rows immediately.
   - If `knn_query_expr` evaluates to `NULL` or `EMPTY`:
     - Every row's exact distance is `NULL` (so all rows tie with `NULL` distance under `ASC NULLS LAST`).
     - Route cleanly to `ExecuteExactFallback` (which scans in table PK order + applies `residual_filter_` + takes `limit + offset` rows, matching `SeqScan + TopN` 100%).
2. **Optional `knn_window_atoms` Clip Compilation**:
   - Compile `knn_window_atoms` (if non-empty) identically to Mode 1's single `AND`-branch into `atom_filters` and `tightness`:
     - If an `EQUALS` window atom evaluates to `EMPTY` and `snapshot.has_empty_rows || ryow_has_empty`: route cleanly to `ExecuteExactFallback`.
     - If unsatisfiable (empty `containment_box`, `NULL` window query, non-`EQUALS` `EMPTY` window query, or negative radius): return 0 rows immediately (SRID/bounds parity gate already passed, and `WHERE` rejects all rows!).
     - If unclipped or a single 1-box `AtomBoxFilter` with no tightness checks: pass optional `clip_box` directly into `StrTreeKnnCursor`.
     - Otherwise (multi-atom `AND` windows — including disjoint boxes on non-point geometries — antimeridian 2-box splits, or non-empty `tightness`): use `MultiClipStrTreeCursor`, checking `MatchesAllAtomFilters` on root & internal nodes and `MatchesAllAtomFilters && MatchesTightness` on leaf items (and apply the exact same `MatchesAllAtomFilters && MatchesTightness` checks to delta & RYOW entries).
     - Also track `std::optional<double> max_dist_cap`: if any `knn_window_atoms` entry is `DWITHIN` (with `EUCLIDEAN` KNN) or `DWITHIN_SPHERE` (with `SPHERICAL` KNN) whose `query_geom_expr` evaluated to the exact same `RSG1` bytes as `knn_query_expr`, set `max_dist_cap = min(max_dist_cap, radius)`.
3. **Prepare Query Geometry Once**:
   - If `knn_query_hdr.subtype != GeometrySubtype::POINT`, lazily build a single `geometry_geos::PreparedGeometryHandle` for `knn_query_rsg1` so `EvalDistance` / `EvalDistanceSphere` reuses it across all reranked candidates.
4. **Unified Best-First Candidate Stream (Segment + Delta + RYOW)**:
   - Let `cursor_metric = (knn_metric_ == SPHERICAL) ? StrTreeDistanceMetric::SPHERICAL_METERS : StrTreeDistanceMetric::EUCLIDEAN_SQ`.
   - Helper `ComputeMbrLowerBound(const BBox2D& item_bbox) -> double`:
     - `EUCLIDEAN`: `std::sqrt(BBoxMinDistSq(knn_query_hdr.bbox, item_bbox)) * (1.0 - 1e-12)` (exact admissible lower bound in distance units, immune to 1-ULP rounding!).
     - `SPHERICAL`: `BBoxMinSphericalDistMeters(knn_query_hdr.bbox, item_bbox)` (already includes `1.0 - 1e-12` guard).
   - Build a small secondary min-heap `overlay_heap` holding all visible non-superseded `snapshot.delta_entries` + `ryow_live_entries` (filtered by `clip_box` if present) keyed by `ComputeMbrLowerBound(entry.bbox)`.
   - Maintain `StrTreeKnnCursor seg_cursor(&snapshot.segment->tree(), knn_query_hdr.bbox, cursor_metric, clip_box)` and a single-slot peek buffer for its next non-superseded item.
   - `PopNextUnifiedCandidate(&out_pk, &out_min_dist)` merges `seg_cursor` and `overlay_heap` in strictly non-decreasing `min_dist` order, skipping `superseded_pks` / `ryow_superseded_pks` / already-verified PKs!
5. **Adaptive Iterative Verification & Exact Termination**:
   - `const uint64_t target = sidecar_scan::SaturatingAddU64(limit_, offset_);`
   - Maintain a bounded max-heap `accepted` (ordered by `ResultRowLess`, identical to `PhysicalVectorIndexScan`: `finite < NaN < NULL`, deterministic `logical_pk` tie-breaker) keeping at most `target` rows.
   - Start with `batch_size = std::max<size_t>(knn_batch_size, std::min<uint64_t>(target * 2, 4096))`.
   - Loop:
     1. Check `exec_ctx_->CheckCancelled()`.
     2. Peek `next_min_dist` of the unified candidate stream. If stream is exhausted -> break.
     3. **Distance-cap early stop**: If `max_dist_cap.has_value() && next_min_dist > *max_dist_cap` -> break!
     4. **Exact KNN termination**: If `accepted.size() >= target && !accepted.top().metric_is_null && next_min_dist > accepted.top().metric` -> break! (Strict `>`: equal distances still pull remaining ties so `logical_pk` tie-breaking matches `SeqScan + TopN`!).
     5. Pull up to `batch_size` candidate PKs (stopping the batch early as soon as `next_min_dist` exceeds `max_dist_cap` or `accepted.top().metric` when full), incrementing `bbox_candidates_`.
     6. Call `VerifyAndFetchBaseRows(..., /*require_full_row=*/true, /*allow_zero_col_fast_path=*/false, &mvcc_filtered_, &refine_rejected_, &verified)`.
     7. For each surviving row:
        - Read `row[indexed_col_idx_]`: if `NULL` (can only happen if raced with nothing—wait, MVCC snapshot guarantees `row` matches `read_ts`, so `NULL` only if an old entry somehow existed; still guard defensively) -> `metric_is_null = true`.
        - Else compute exact `EvalDistance` or `EvalDistanceSphere` (using our prepared `knn_query_handle` if non-point): returns `std::nullopt` for `EMPTY` (`metric_is_null = true`) or finite `double`.
        - Push into bounded max-heap `accepted` (evicting worst element if `accepted.size() > target`).
     8. Adaptive batch growth: if `< 25%` of the batch passed `residual_filter_`, double `batch_size` up to `4096` so heavily filtered KNN scans amortize `MultiGet` round-trips cleanly.
6. **`NULLS LAST` & `EMPTY` Parity Fallback Check**:
   - Let `bool may_have_null_dist_rows = (!col_is_not_null_) || (!filter_excludes_empty_ && (snapshot.has_empty_rows || ryow_has_empty));`
   - If `accepted.size() < target && may_have_null_dist_rows`:
     - Transparently fall back to `ExecuteExactFallback` (preserving exact `NULLS LAST` tail rows for both `NULL` and `EMPTY` geometries!).
   - Otherwise: extract `accepted` into `results_`, run `sidecar_scan::FinalizeTopKResults(&results_, limit_, offset_, ResultRowLess)`, and emit!

### 5.4 Exact Fallback (`ExecuteExactFallback`)
Reuses `sidecar_scan::RunFullTableFallbackScan(*txn_, *table_, prefix.tbl_prefix, prefix.tbl_upper, full_schema_types_, all_col_indices_, filter_exec_.get(), /*apply_filter=*/true, exec_ctx_, &refine_rejected_, ...)`:
- Sets `fallback_exact_ = true` (resetting partial `results_` cleanly).
- In `PREDICATE_FILTER` mode: collects projected surviving rows directly.
- In `KNN_TOPK` mode: for each surviving row, evaluates exact `EvalDistance` / `EvalDistanceSphere` (or `NULL` if `query` or `row` is `NULL`/`EMPTY`), maintains a bounded `target`-sized max-heap (`ResultRowLess`), and finishes with `FinalizeTopKResults`.

---

## 6. Optimizer Candidate Matching (`src/optimizer/physical/physical_spatial_candidates.cpp`)

### 6.1 Global Toggle & Index Eligibility
- Both `TryBuildSpatialFilterCandidate` and `TryBuildSpatialKnnCandidate` immediately return `std::nullopt` unless:
  `lctx.opt_ctx.config.toggles.enable_indexscan && lctx.opt_ctx.config.toggles.enable_spatial_indexscan`
- Index eligibility loop (identical to Vector/BM25/Trigram):
  - `idx.IsGist()` (`idx.SpecAs<SpatialIndexSpec>() != nullptr`)
  - `idx.key_columns.size() == 1 && !idx.key_columns[0].is_expression && idx.key_columns[0].col_idx == indexed_col_idx`
  - `idx.created_commit_ts <= lctx.opt_ctx.snapshot_read_ts` (MVCC snapshot visibility!)
  - Deterministic tie-breaker: lowest `idx.index_id`.

### 6.2 Recognized Spatial Predicate Functions & Argument Normalization
In `MatchSingleSpatialPred(expr, get_binding_to_col)`:
Matches `BoundScalarFuncExpr` whose `func->name` is one of:

| Function Name | Arity | `(col, q)` -> `SpatialPredKind` | `(q, col)` -> `SpatialPredKind` |
| :--- | :---: | :--- | :--- |
| `st_bbox_overlaps` (Binder lowering of `&&`) | 2 | `BBOX_OVERLAPS` | `BBOX_OVERLAPS` |
| `st_intersects` | 2 | `INTERSECTS` | `INTERSECTS` |
| `st_contains` | 2 | `CONTAINS` | `WITHIN` |
| `st_within` | 2 | `WITHIN` | `CONTAINS` |
| `st_covers` | 2 | `COVERS` | `COVERED_BY` |
| `st_coveredby` | 2 | `COVERED_BY` | `COVERS` |
| `st_touches` | 2 | `TOUCHES` | `TOUCHES` |
| `st_crosses` | 2 | `CROSSES` | `CROSSES` |
| `st_overlaps` | 2 | `OVERLAPS` | `OVERLAPS` |
| `st_equals` | 2 | `EQUALS` | `EQUALS` |
| `st_dwithin` | 3 | `DWITHIN` | `DWITHIN` |
| `st_dwithinsphere` | 3 | `DWITHIN_SPHERE` | `DWITHIN_SPHERE` |

- Unwraps identity `CAST`s on the column argument (`StripIdentityCast` preserving `TypeId::GEOMETRY`).
- Requires `query_expr` (and `radius_expr` for 3-arg functions) to satisfy `!BoundExprHasLocalColumnRef(*e) && !BoundExprHasVolatileOrSubquery(*e)`.
- Supports `AND` / `OR` DNF extraction (`kMaxSpatialDnfBranches = 16`):
  - Splits top-level `enclosing_filter->predicate` into `AND`-conjuncts.
  - Groups every conjunct that is a single spatial atom OR a pure `OR` of spatial atoms targeting the **same** indexed `GEOMETRY` column (every disjunctive arm must contain at least one spatial atom on that column).
  - If multiple `GEOMETRY` columns on the same table have GiST indexes, builds one candidate per indexed column and lets `CostModel` pick the lowest-cost candidate!
  - Sets `index_path_exact_bbox_only = true` iff there are ZERO non-pushed conjuncts AND every `OR`-branch contains ONLY `BBOX_OVERLAPS` atoms with no non-spatial sub-conjuncts.
  - **Zero-column `COUNT(*)` projection**: When `zero_output_cols && required_order.Empty() && index_path_exact_bbox_only`, lowers with `projected_col_indices = {}` and empty `schema`, activating `SidecarScanHelper`'s zero-column existence-only fast path!

### 6.3 KNN Top-K Candidate Matching (`TryBuildSpatialKnnCandidate`)
Hooked into `LowerLimitNode` (`src/optimizer/physical/physical_scan_candidates.cpp`) right alongside `TryBuildVectorIndexCandidate`, `TryBuildBm25TopKCandidate`, and `TryBuildTrigramTopKCandidate`:
- Matches `LogicalLimit([StripProjection(] LogicalSort([InnerProjection(] [LogicalFilter*(] LogicalGet))))`:
  - `const_limit > 0`, `const_offset >= 0`.
  - `fused_sort.order_by.size() == 1`, `!fused_sort.order_by[0].is_desc`.
  - Resolves `order_by[0].expr` through optional `inner_proj` to `BoundScalarFuncExpr`:
    - `st_distance` (covers both `geom <-> q` and `ST_Distance(geom, q)`) -> `SpatialKnnMetric::EUCLIDEAN`.
    - `st_distancesphere` -> `SpatialKnnMetric::SPHERICAL`.
  - Matches symmetric `(col, query)` or `(query, col)` where `query` has no local column refs, no volatile calls, and no subqueries.
  - Checks `col_is_not_null` (from `!col.nullable` OR `RejectsNulls` across `filters`).
  - Checks `filter_excludes_empty` (true iff any conjunctive filter atom on `indexed_col_idx` is a pushed spatial predicate whose `kind != SpatialPredKind::EQUALS`, OR `kind == SpatialPredKind::EQUALS` with a statically non-NULL, non-`EMPTY` constant `query_geom_expr`).
  - **`NULLS FIRST` Guard**: If `fused_sort.order_by[0].nulls_first`:
    - Require `col_is_not_null && filter_excludes_empty` (because an `EMPTY` geometry also produces `NULL` distance and would sort first under `NULLS FIRST`!). Otherwise return `std::nullopt` (falls back to `SeqScan + TopN`).
  - **Window Clip Absorption**: Scans all `AND`-conjuncts across `filters`; any single spatial atom targeting `indexed_col_idx` is added to `knn_window_atoms` (while all `filters` remain in `residual_filter`).
  - **Direct Distance Column Emission (`emit_distance_col`)**: Just like `TryBuildVectorIndexCandidate`, detects whether any output expression in `strip_proj` / `inner_proj` directly references the exact same `ORDER BY` distance expression; if so, sets `emit_distance_col = true` and maps that output slot to the trailing `FLOAT8` column (wrapping with a lightweight `PhysicalProjectionNode` only if final output expressions reorder/compute over scanned columns).
  - **Costing & Selection**: Competes against `standard_plan` (and any other Top-K sidecar candidate) using `CostModel` unified cost; lowest `estimated_cost` wins!

---

## 7. Verification & Testing Strategy

1. **Unit Tests**:
   - `tests/unit/str_tree_test.cpp`: Add tests for `BBoxMinSphericalDistMeters` (monotonicity across nested boxes, antimeridian wrap `179.9° <-> -179.9°`, near-pole safety), `ExpandBBoxSpherical` (normal, pole band, antimeridian 2-box split), and `StrTreeKnnCursor` in `SPHERICAL_METERS` mode + `clip_bbox` mode vs brute-force Haversine ground truth.
   - `tests/unit/spatial_index_scan_test.cpp` (or added to `rocksql_execution_tests`): Direct operator tests for `PhysicalSpatialIndexScan` (`PREDICATE_FILTER`, `KNN_TOPK` Euclidean & Spherical, `index_path_exact_bbox_only` `COUNT(*)` fast path, `PreparedGeometry` Refine, `TRUNCATE` historical fallback, timeout fallback).
   - `tests/unit/spatial_optimizer_test.cpp` (in `rocksql_frontend_opt_tests` / `rocksql_integration_tests`): `EXPLAIN` plan-shape tests verifying `SpatialIndexScan` selection for all 12 predicates, `AND`/`OR` DNF, argument commutativity (`ST_Contains(q, col)` -> `WITHIN`), Euclidean & Spherical KNN, `emit_dist=true`, `NULLS FIRST` rejection on nullable/non-filtered columns, `SET spatial.enable_indexscan = off` switching back to `SeqScan`, and Prepared Statement Generic Plan invalidation on `spatial.enable_indexscan` and `CREATE INDEX` MVCC visibility.
2. **End-to-End SQL Integration & Differential Fuzz Suite (`tests/integration/spatial_index_scan_integration_test.cpp`)**:
   - **Differential Fuzz Oracle**: Populate tables with mixed Points, LineStrings, Polygons (including >16 KB `TOAST`ed polygons), `EMPTY` geometries, `NULL`s, and `GENERATED ALWAYS AS (...) STORED` geometry columns; run hundreds of randomized queries across all 12 predicates, `AND`/`OR` combinations, Euclidean KNN (`<->` / `ST_Distance`), Spherical KNN (`ST_DistanceSphere`), `WHERE ... ORDER BY ... LIMIT k OFFSET o`, and `COUNT(*)` — asserting **100% identical result rows** between `spatial.enable_indexscan = on` and `spatial.enable_indexscan = off`!
   - **Antimeridian & Polar LBS Parity**: Cities straddling `±180°` longitude (Fiji / Tonga / Bering Strait) and near `±89.5°` latitude verifying `ST_DWithinSphere` and `ORDER BY ST_DistanceSphere(...) LIMIT k` exact parity against `SeqScan`.
   - **Strict `22023` Fault Parity**: Mixed-SRID table rows (including spatially disjoint outlier `SRID=3857` rows and `SRID=3857 POINT EMPTY`), out-of-range geographic coordinates (`lon=200`), and `NaN` radius verifying identical `22023` errors vs `SeqScan`.
   - **HTAP Concurrency, MVCC, RYOW & SSI**: Uncommitted `INSERT`/`UPDATE`/`DELETE` overlay, `REPEATABLE READ` pre-mutation snapshots during concurrent updates/compaction, `SERIALIZABLE` write-skew detection via SSI prefix lock, `TRUNCATE` historical snapshot fallback, and LRU eviction -> cold reload -> timeout fallback (`spatial.catchup_timeout_ms = 0` or evicted fallback telemetry `fallback=exact`).
   - **`EXPLAIN (ANALYZE, BUFFERS)` Telemetry**: Verify `(spatial: rtree_nodes=... bbox_candidates=... delta_scanned=... mvcc_filtered=... refine_rejected=...)` and `(storage: ... multiget=...)` formatting on both index path and fallback path.
3. **Compile-Firewall & Regression Gate**:
   - `python3 scripts/check_layer_deps.py` exit `0` (0 SCCs, Rule 3h & Rule 3k green).
   - Full build with 0 `src/` warnings and full non-e2e CTest regression green.

---

## 8. Left to the Builder
- Exact internal helper decomposition inside `physical_spatial_candidates.cpp` and `spatial_index_scan.cpp` (keeping every TU well under 2,500 LOC).
- Exact `CostModel::EstimateSpatialIndexScanCost` CPU micro-constants calibrated so selective spatial predicates and KNN beat `SeqScan` on tables of `>= ~100` rows while broad/unselective scans remain competitive with `SeqScan` / PAX.
- Exact `EXPLAIN` compact summary string for `pred=...` on `PREDICATE_FILTER` nodes (e.g., `pred=intersects`, `pred=dwithin_sphere`, `pred=dnf(2)`).
