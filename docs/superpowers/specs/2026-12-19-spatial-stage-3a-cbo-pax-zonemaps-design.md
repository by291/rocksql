# Spatial Stage 3A: Spatial CBO 2D Grid Histograms & PAX Columnar Two-Level Spatial ZoneMaps — Design Specification

**Date:** 2026-12-19
**Status:** Ready for User Approval (Builder Check Completed)
**Parent Architecture:** `docs/superpowers/specs/2026-12-17-spatial-htap-architecture-design.md`
**Prerequisite Milestones:** Stage 1A–2B (`90188b8f` — `GEOMETRY` type + `RSG1` envelope + `GEOS` compute + flat `StrTree` + `USING gist` sidecar + `PhysicalSpatialIndexScan` + `physical_spatial_candidates.cpp`)
**Target Location:** `docs/superpowers/specs/2026-12-19-spatial-stage-3a-cbo-pax-zonemaps-design.md`

---

## 1. Intent, Goals, Non-Goals & Anti-Goals

### Intent & Why
Stages 1A–2B delivered RockSQL's complete OLTP & online LBS spatial stack (`GEOMETRY`, `TOAST`, `USING gist` STR-Tree sidecar, range/topological scans, and exact Euclidean & spherical filtered KNN). However, two HTAP gaps remain before Stage 3B (`SPATIAL_JOIN`):
1. **Uninformed spatial CBO**: `ANALYZE` currently builds meaningless 1D binary MCV/quantiles for `GEOMETRY` columns, and `SelectivityEstimator` / `physical_spatial_candidates.cpp` rely on a flat `0.05` heuristic — unable to tell a disjoint box (`sel ≈ 0`), a tight city viewport (`sel = 0.002`, favor `SpatialIndexScan`), and a continent-wide query (`sel = 0.65`, favor `ColumnarScan` or `SeqScan`) apart.
2. **Zero columnar spatial pruning**: Tables with `columnar_replica = on` (even without any `USING gist` index!) currently decode every RowGroup and Mini-Block on analytical spatial queries (`WHERE ST_Intersects(geom, region)` / `WHERE ST_DWithinSphere(geom, pt, meters)`), ignoring the O(1) 32-byte `BBox2D` already sitting in the 40-byte `RSG1` header.

**Stage 3A** closes both gaps cleanly and concisely—staying strictly faithful to the master HTAP architecture without speculative Stage 3C sampling bloat or unrelated `EXPLAIN` format detours.

### Goals
1. **Compact 2D Spatial Grid Statistics (`ANALYZE` + Catalog + `AUTO-ANALYZE` Invalidation)**:
   - Persist `SpatialColumnStatsPb` on `ColumnStatsPb` (tag `10`) and plain value `SpatialColumnStats` on `ColumnStats` (mirroring `JsonbColumnStats`).
   - Collect a memory-bounded reservoir of 32-byte `BBox2D`s (never caching WKB blobs) in a dedicated `src/execution/stats/spatial_stats_collector.{hpp,cpp}` helper so `stats_analyzer.cpp` stays well under 2,500 LOC.
   - Skip meaningless 1D `mcv`/`histogram_bounds`/`min_val`/`max_val` on `TypeId::GEOMETRY` columns; compute raw `observed_extent` (exact disjointness & geographic bounds), 1st/99th-percentile outlier-clamped `grid_extent`, a `16 × 16` (`256`-float = 1 KiB) fractional-overlap density grid, `avg_bbox_width`, `avg_bbox_height`, `uniform_srid`, and `has_empty`.
   - Extend `TableStatsChangedMaterially` in `stats_manager.cpp` so material spatial extent / density / SRID / geographic-bounds shifts trigger `AUTO-ANALYZE` plan cache invalidation cleanly.
2. **Spatial Selectivity & Unified HTAP CBO (`src/optimizer/cbo/selectivity_spatial.cpp`)**:
   - Mirror `selectivity_jsonb.cpp`: evaluate spatial filter predicates (`&&`, `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`, `ST_Touches`, `ST_Crosses`, `ST_Overlaps`, `ST_Equals`, `ST_DWithin`, `ST_DWithinSphere`) with constant or sample-bound `$1` operands over `SpatialColumnStats`.
   - Wire real 2D grid selectivity into `SelectivityEstimator` (for `LogicalProperties` / `SeqScan` / `ColumnarScan` / `PhysicalFilter`), into `physical_spatial_candidates.cpp` (replacing hardcoded `0.05` when stats + constant/sample query are available), and into `PhysicalSeqScanNode::estimated_zonemap_skip_ratio` (`physical_scan_candidates.cpp`) so `SpatialIndexScan`, `ColumnarScan` (PAX), and `SeqScan` (RowStore) compete under real spatial selectivity.
3. **PAX Columnar Two-Level Spatial ZoneMaps (RowGroup 64K + Mini-Block 4K)**:
   - Persist spatial ZoneMap metadata in `columnar.proto` (`ColumnZoneMapPb` tags `6..12`, `MiniBlockMetaPb` tags `9..15`) and plain value POD `SpatialZoneMap` inside `ColumnZoneMap` & `MiniBlockMeta` (`src/columnar/pax_format.hpp` — zero per-Mini-Block heap allocations).
   - Accumulate exact union `BBox2D`, `uniform_srid` (including `EMPTY` rows' SRIDs), and `has_empty` in O(1) via `geometry_codec::ReadHeader` inside `PaxSegmentWriter` at both RowGroup and Mini-Block granularity.
   - Define lightweight `PushedSpatialPredicate` in `src/storage/scan_predicate.hpp` (pure `common/types/geometry_types.hpp`, zero `columnar/` or `execution/` leaks), extract lossless spatial ZoneMap predicates directly from `PhysicalSeqScan::pushed_filter_` (supporting both constants and `$1` Prepared Statements while honoring exact 3VL fault-ordering barriers), and prune disjoint RowGroups (`row_groups_pruned_zonemap`) and Mini-Blocks (`mini_blocks_skipped_late_mat`) inside `ColumnarScanSession` with strict `SeqScan` SRID / geographic-bounds / `ST_Equals(EMPTY)` parity gates.
4. **Stage 2A/2B Micro-Hardening (3 Surgical 5-Line Fixes)**:
   - `ExpandBBoxSpherical` (`geometry_types.hpp`): add `kAngularGuard = 8.0 * std::numeric_limits<double>::epsilon() * 360.0` so tiny radii keep `±180°` date-line equivalents mutually reachable.
   - `BBoxMinSphericalDistMeters` (`geometry_types.hpp`): clamp at `kMaxBound = (pi - 1e-6) * kWgs84MeanRadiusMeters` with `-1e-7` absolute guard for near-antipodal and tiny-gap rounding safety.
   - `SpatialIndexManager::SyncOneIndex` (`spatial_index_manager.{hpp,cpp}`): hold `sync_mutex()` continuously from `DrainStreamBatchesLocked` through `RebuildIndexFromCurrentSnapshotLocked` so a concurrent sync cannot advance `visible_ts` past a skipped event during resync.

### Non-Goals (Explicitly Deferred)
- **Stage 3B `SPATIAL_JOIN` physical operator & join selectivity**: Deferred cleanly to Stage 3B.
- **Stage 3C bit-matrix / reservoir join sampling (`SpatialJoinSample`, 8-key integer range sampling, `SpatialGridCache`)**: Out of scope; `ANALYZE` stays single-pass and deterministic using RockSQL's existing table-sampling infrastructure.
- **`EXPLAIN (FORMAT JSON)`**: Out of scope; RockSQL's existing text `EXPLAIN (ANALYZE, BUFFERS)` already prints `(columnar: row_groups=... mini_blocks_skipped=... pax_bytes=... delta_rows=...)` and `(cost=... rows=...)`.
- **PAX spatial row-level evaluation inside `ColumnarScanSession`**: `PushedSpatialPredicate` is strictly a lossless block-level (RowGroup + Mini-Block) ZoneMap pruning hint; exact topological Refine continues running in `PhysicalSeqScan`'s vectorized `residual_filter_` (`ExpressionExecutor` with Stage 1B `PreparedGeometryCache`), keeping `src/columnar/` 100% free of GEOS!

### Anti-Goals (Hard Invariants)
- **Zero compile-firewall regressions** (`python3 scripts/check_layer_deps.py` exit `0`, `0` SCCs):
  - `src/columnar/` stays isolated under **Rule 3c** (zero `execution/`, `optimizer/`, `spatial_index/`, `<rocksdb/...>`, `<geos_c.h>`).
  - `src/storage/scan_predicate.hpp` depends strictly on `common/` (zero `catalog/`, `columnar/`, `execution/`).
  - `src/execution/stats/` keeps zero transitive `server/` or `optimizer/` includes.
  - Zero `dynamic_cast<...>`, zero new `thread_local`, zero `<geos_c.h>` outside `src/common/types/geometry_geos.cpp`, zero `phase*` test filenames, zero `src/` compiler warnings under `-Wall -Wextra -Wpedantic`.
  - Keep `src/execution/stats/stats_analyzer.cpp` and `src/plan/explain.cpp` strictly `<= 2,500` LOC (and minimize additions to `catalog_codec.cpp` to `~70` clean lines).
- **Zero silent wrong results or `22023` / `22012` parity regressions**:
  - Every query executed on `COLUMNAR_PAX` with spatial ZoneMap pruning MUST return 100% identical rows and raise 100% identical SQLSTATEs (`22023` mixed SRID / invalid geographic coords / `NaN` radius, `22012` trailing/leading fault ordering, `ST_Equals(EMPTY, EMPTY) == TRUE`) as `ROW_ROCKSDB` `SeqScan`.
- **RockSQL C++20 code style**: Braced `if`/`else`/`for`/`while` everywhere, descriptive identifiers, sorted `#include`s, file header banners & section dividers, `[[nodiscard]]`/`noexcept`, logical blank lines, detailed comments, and Conventional Commits.

---

## 2. Architectural Approaches Considered

### Approach 1 (Selected): Plain Value POD `SpatialZoneMap` + Single-Pass `16×16` `SpatialColumnStats` + `PhysicalSeqScan` Fusion Extraction
- **Design**:
  - Store `SpatialZoneMap` by value (`std::optional<SpatialZoneMap>` or compact inline fields: `has_spatial_bbox`, `has_spatial_empty`, `spatial_uniform_srid`, `BBox2D spatial_bbox`) directly in `ColumnZoneMap` and `MiniBlockMeta` (40B flat, zero per-Mini-Block heap allocations).
  - Extract lossless `PushedSpatialPredicate`s directly inside `PhysicalSeqScan` from `pushed_filter_` (using the existing `Filter(SeqScan)` fusion path in `pipeline_builder_scans.cpp` that already allows `COLUMNAR_PAX` fusion even on single-column and `COUNT(*)` queries!). This gives automatic constant + `$1` Prepared Statement PAX pruning with **zero** new AST fields on `PhysicalSeqScanNode`, `plan_cache_manager.cpp`, or `aqe_safety_gates.cpp`.
  - Build `SpatialColumnStats` (`16×16` float grid + `observed_extent` + 1%–99% `grid_extent`) in a clean sibling file `src/execution/stats/spatial_stats_collector.{hpp,cpp}` using a memory-tracked `BBox2D` reservoir (`<= 8,192` boxes = `256 KiB` cap).
  - Add `src/optimizer/cbo/selectivity_spatial.cpp` mirroring `selectivity_jsonb.cpp` and feed its selectivity directly into `SelectivityEstimator`, `physical_spatial_candidates.cpp`, and `physical_scan_candidates.cpp`'s existing `estimated_zonemap_skip_ratio` formula.
- **Trade-offs**:
  - Keeps Stage 3A clean, idiomatic, ~1,200–1,500 LOC of production code (vs ~6,000+ LOC with Stage 3C), zero new public optimizer context pointers, zero TU bloat, and clean extensibility into Stage 3B `SPATIAL_JOIN`.

### Approach 2 (Rejected): Embed Spatial Pruning AST on `PhysicalSeqScanNode` + Per-Mini-Block `shared_ptr<SpatialZoneMap>` + Stage 3C Reservoir Join Sampling
- **Why rejected**: Unnecessarily bloats `PhysicalSeqScanNode`, `plan_cache_manager`, `aqe_safety_gates`, `SelectivityConfig`, and `catalog_codec`; causes per-Mini-Block `shared_ptr` heap churn on every PAX segment load; and couples Stage 3A to speculative join-sampling machinery before Stage 3B even exists.

### Approach 3 (Rejected): RowGroup-Only PAX Spatial ZoneMaps (Skip Mini-Block Level)
- **Why rejected**: A 64K-row RowGroup spanning multiple geographic regions has a wide union MBR, whereas 4K-row Mini-Blocks (16× finer granularity, only 40 bytes per Mini-Block in the segment footer) prune 90%+ of blocks on spatially clustered or time-ordered GPS/delivery streams at virtually zero metadata cost.

---

## 3. Shared Data Contracts & Formats

### 3.1 `SpatialZoneMap` & `columnar.proto` (`src/common/types/geometry_types.hpp`, `src/columnar/`)
In `src/common/types/geometry_types.hpp` (pure C++20 stdlib, zero new module dependencies):
```cpp
// Compact 40-byte POD spatial summary for one PAX RowGroup or 4K Mini-Block.
// Tracks exact union MBR of non-empty geometries, homogeneous SRID across ALL
// non-NULL geometries (including `EMPTY` rows), and `EMPTY` row presence.
struct SpatialZoneMap {
  BBox2D bbox{};
  int32_t uniform_srid = 0;  // 0 = all 0/NULL; >0 = single non-zero SRID; -1 = mixed
  bool has_bbox = false;     // true iff >= 1 non-NULL, non-EMPTY geometry exists
  bool has_empty = false;    // true iff >= 1 non-NULL `EMPTY` geometry exists

  constexpr bool operator==(const SpatialZoneMap&) const noexcept = default;
};
```
Also promote `MergeUniformSrid(int32_t current, int32_t next_srid) noexcept -> int32_t` (identical lattice to Stage 2A `SpatialSegment` / `SpatialIndex`: `0` is identity, matching `S > 0` keeps `S`, conflicting non-zero SRIDs yield `-1`) into `geometry_types.hpp` so `PaxSegmentWriter`, `SpatialStatsCollector`, `SpatialSegment`, and `SpatialIndex` share one canonical implementation!

In `src/columnar/proto/columnar.proto` (strictly fresh tags matching the Master Architecture Spec §3.3, backward-compatible proto3 defaults):
- On `ColumnZoneMapPb`:
  - `bool has_spatial_bbox = 6;`
  - `double spatial_min_x = 7;`
  - `double spatial_min_y = 8;`
  - `double spatial_max_x = 9;`
  - `double spatial_max_y = 10;`
  - `int32 spatial_uniform_srid = 11;` (`0`, `>0`, or `-1` mixed)
  - `bool has_spatial_empty = 12;`
- On `MiniBlockMetaPb`:
  - `bool has_spatial_bbox = 9;`
  - `double spatial_min_x = 10;`
  - `double spatial_min_y = 11;`
  - `double spatial_max_x = 12;`
  - `double spatial_max_y = 13;`
  - `int32 spatial_uniform_srid = 14;`
  - `bool has_spatial_empty = 15;`

On `ColumnZoneMap` and `MiniBlockMeta` in `src/columnar/pax_format.hpp`:
- Add `bool has_spatial_zone_map = false;` (true iff this column chunk/Mini-Block was written with validated Stage 3A spatial summary metadata — distinguishes legacy Stage 1A/2B `.pax` files written without spatial ZoneMaps from Stage 3A all-NULL/all-EMPTY blocks so old `.pax` files NEVER falsely prune!) and `SpatialZoneMap spatial_zone_map;` by value!
- **Critical Backward-Compatibility Invariant**: Legacy `.pax` segments written before Stage 3A have `has_spatial_bbox == false`, `has_spatial_empty == false`, `spatial_uniform_srid == 0`. For `TypeId::GEOMETRY`, how do we distinguish an old `.pax` block from a Stage 3A all-NULL block?
  - Easy! Set `bool has_spatial_zone_map` in `pax_format.hpp` cleanly using `ColumnChunkMeta::type_id == TypeId::GEOMETRY` + a dedicated proto3 flag `bool has_spatial_zone_map` (tag `13` on `ColumnZoneMapPb`, tag `16` on `MiniBlockMetaPb`)!
  - When reading a legacy `.pax` file where `has_spatial_zone_map == false`: `CanPrune*Spatial` returns `false` (never prunes legacy segments!).
  - When reading a Stage 3A `.pax` file where `has_spatial_zone_map == true`: validate finite non-inverted `bbox` whenever `has_spatial_bbox == true` (reject corrupt footers with `INTERNAL_ERROR`), and prune cleanly even when a block is 100% `NULL` (`!has_bbox && !has_empty`)!

### 3.2 `SpatialColumnStats` & `catalog.proto` (`src/catalog/`)
In `src/catalog/proto/catalog.proto` (matching Master Architecture Spec §3.3, strictly fresh tag `10` on `ColumnStatsPb`):
```protobuf
// Compact 2D spatial distribution summary collected by `ANALYZE` on
// `TypeId::GEOMETRY` columns (~1.1 KiB per column).
message SpatialColumnStatsPb {
  uint64 sampled_non_empty = 1;
  double extent_min_x = 2;       // Outlier-clamped (1%..99%) grid extent
  double extent_min_y = 3;
  double extent_max_x = 4;
  double extent_max_y = 5;
  uint32 grid_nx = 6;            // Default 16 (valid range 1..32)
  uint32 grid_ny = 7;            // Default 16 (valid range 1..32)
  repeated float cell_counts = 8;  // Length = grid_nx * grid_ny (fractional overlap sum)
  double avg_bbox_width = 9;
  double avg_bbox_height = 10;
  double observed_min_x = 11;    // Unclamped raw union MBR of all sampled non-empty rows
  double observed_min_y = 12;
  double observed_max_x = 13;
  double observed_max_y = 14;
  int32 uniform_srid = 15;       // 0 = all 0/NULL; >0 = single SRID; -1 = mixed
  uint64 sampled_empty = 16;     // Count of sampled non-NULL `EMPTY` geometries
}
```
On `ColumnStatsPb`: `SpatialColumnStatsPb spatial_stats = 10;`

In `src/catalog/catalog_types.hpp` (plain value struct right beside `JsonbColumnStats`):
```cpp
inline constexpr uint32_t kDefaultSpatialGridNx = 16;
inline constexpr uint32_t kDefaultSpatialGridNy = 16;
inline constexpr uint32_t kMaxSpatialGridDim = 32;

struct SpatialColumnStats {
  uint64_t sampled_non_empty = 0;
  uint64_t sampled_empty = 0;
  BBox2D grid_extent{};       // Outlier-clamped (1%..99%) extent spanned by grid
  BBox2D observed_extent{};   // Raw union extent of all sampled non-empty rows
  uint32_t grid_nx = 0;
  uint32_t grid_ny = 0;
  std::vector<float> cell_counts;  // Row-major `[iy * grid_nx + ix]`
  double avg_bbox_width = 0.0;
  double avg_bbox_height = 0.0;
  int32_t uniform_srid = 0;

  bool operator==(const SpatialColumnStats&) const = default;
};
```
On `ColumnStats`: `std::optional<SpatialColumnStats> spatial_stats;`

In `src/catalog/catalog_codec.cpp`:
- Serialize/deserialize `spatial_stats` cleanly (~65 lines total).
- Validate on deserialization: if `sampled_non_empty > 0`, require finite non-inverted `grid_extent` and `observed_extent`, `1 <= grid_nx <= kMaxSpatialGridDim`, `1 <= grid_ny <= kMaxSpatialGridDim`, `cell_counts.size() == grid_nx * grid_ny`, all `cell_counts[i]` finite and `>= 0.0f`, and `avg_bbox_width >= 0.0`, `avg_bbox_height >= 0.0`; drop/reject corrupt spatial stats cleanly without breaking table load.

In `src/catalog/stats_manager.cpp` (`TableStatsChangedMaterially`):
- Compare `p.spatial_stats` vs `matched->spatial_stats`:
  1. Presence toggle (`has_value()` changed) -> `true`.
  2. `uniform_srid` changed, or `(sampled_non_empty == 0)` toggled, or `(sampled_empty == 0)` toggled -> `true`.
  3. Geographic bounds validity (`[-180, 180] x [-90, 90]`) of `observed_extent` changed -> `true`.
  4. `observed_extent` or `grid_extent` shifted by `>= 20%` of span (or grid dimensions changed) -> `true`.
  5. Normalized L1 distance across `cell_counts` (`sum(|p_i / P - n_i / N|)`) `>= 0.25` -> `true`.

---

## 4. `ANALYZE` Spatial Statistics Collector (`src/execution/stats/spatial_stats_collector.{hpp,cpp}`)

### Design & Memory Safety
- Create focused private sibling files `src/execution/stats/spatial_stats_collector.hpp` and `spatial_stats_collector.cpp` (registered in `rocksql_execution`, zero `server/` or `optimizer/` includes).
- `SpatialStatsAccumulator` (embedded as `std::optional<SpatialStatsAccumulator>` on `ColumnStatsAccumulator` in `stats_analyzer.cpp` — zero overhead on non-`GEOMETRY` columns!):
  - Tracks `uint64_t sampled_non_empty`, `uint64_t sampled_empty`, `int32_t uniform_srid`, `BBox2D observed_extent`, `double sum_width`, `double sum_height`, `uint64_t total_bbox_seen`, and a bounded Vitter reservoir `std::vector<BBox2D> bbox_reservoir` capped at `kMaxSpatialStatsReservoir = 8192` (`<= 256 KiB` per geometry column, tracked via `TrackedReservation*`).
  - Deterministic PRNG seeded by `table_id ^ (static_cast<uint64_t>(col_id) << 32) ^ 0x5350415449414C31ULL` using portable modulo-free rejection sampling (`DrawUniformU64(rng, n)`) so results are 100% deterministic across libc++ and libstdc++.
  - `Observe(std::string_view rsg1_bytes, TrackedReservation* reservation)`:
    - Calls `geometry_codec::ReadHeader(rsg1_bytes)` in O(1) (if malformed, ignores cleanly without failing `ANALYZE`).
    - Updates `uniform_srid = MergeUniformSrid(uniform_srid, hdr.srid)` for **every** non-NULL geometry (including `EMPTY`!).
    - If `hdr.is_empty()`: `++sampled_empty; return;`.
    - Else: updates `observed_extent`, `sum_width`, `sum_height`, `++sampled_non_empty`, and pushes into `bbox_reservoir` via Reservoir Sampling (charging `sizeof(BBox2D)` to `reservation`; if memory reservation denies growth, stops growing reservoir capacity gracefully while continuing to update exact `observed_extent`, `uniform_srid`, and counters).
- **Skipping meaningless 1D stats in `stats_analyzer.cpp`**:
  - When `col_type.id == TypeId::GEOMETRY`:
    - Still collect `null_count`, `non_null_count`, `total_width_bytes` (`avg_width`), and approximate `ndv` via existing `distinct_keys` hash.
    - **Skip** pushing `GEOMETRY` `Value`s into 1D `acc->sample`, skip 1D `acc->min_val`/`max_val` (explicitly bypassing `col_type.IsOrderable() == true` for `GEOMETRY`), and skip `BuildMcvAndHistogram`! (Saves megabytes of WKB copies during `ANALYZE` on polygon tables!)
    - Route each non-NULL cell directly into `acc->spatial_acc->Observe(val.GetGeometryBytes(), reservation)`.
- **Finalization (`SpatialStatsAccumulator::Finalize() -> SpatialColumnStats`)**:
  - If `sampled_non_empty == 0`: return `{sampled_non_empty = 0, sampled_empty, uniform_srid}` (empty grid).
  - Compute `grid_extent`:
    - If `bbox_reservoir.size() >= 100`: compute 1st and 99th percentile of item center X (`0.5*(min_x+max_x)`) and center Y (`0.5*(min_y+max_y)`) via `std::nth_element`, then clamp `[p01_x, p99_x]` / `[p01_y, p99_y]` (widening to `observed_extent` if degenerate or if `p01 == p99`).
    - Else: `grid_extent = observed_extent`.
    - Handle degenerate zero-width or zero-height `grid_extent` cleanly (`nx = 1` if `min_x == max_x`, else `16`; `ny = 1` if `min_y == max_y`, else `16`).
  - Rasterize each `BBox2D b` in `bbox_reservoir` onto the `nx × ny` grid:
    - Intersect `b` with `grid_extent`; if disjoint (an extreme outlier outside `[p01, p99]`), clamp to the nearest boundary cell so total grid mass equals `bbox_reservoir.size()` (zero lost mass!).
    - If `b` is a point (or zero-area in grid space), add `1.0f` to its containing cell `(ix, iy)`.
    - Otherwise, compute the covered cell range `[ix0..ix1] × [iy0..iy1]` and add fractional overlap weight `overlap_area(b, cell) / area(b)` (or for zero-width vertical/horizontal segments, overlap length / segment length) to each overlapping cell so every sampled geometry contributes total weight `1.0` across the cells it touches!
    - Scale `cell_counts` by `static_cast<double>(sampled_non_empty) / static_cast<double>(bbox_reservoir.size())` so `sum(cell_counts) == sampled_non_empty`.

---

## 5. Spatial Selectivity Estimator & Unified HTAP Costing (`src/optimizer/`)

### 5.1 `src/optimizer/cbo/selectivity_spatial.cpp`
Mirror `selectivity_jsonb.cpp` (declared cleanly inside `src/optimizer/cbo/selectivity_internal.hpp` — zero public header pollution!):
- **Shared Spatial Predicate Classifier** (`TryEstimateSpatialPredSelectivityT<ExprT, LookupT>`):
  - Works on BOTH `BoundExpr` and `PhysicalExpr` via `ExprTraits<ExprT>` (identical to `selectivity_jsonb.cpp`!).
  - Recognizes all 12 pushable spatial predicates (`st_bbox_overlaps`, `st_intersects`, `st_contains`, `st_within`, `st_covers`, `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`, `st_dwithin`, `st_dwithinsphere`) in either `(col, query)` or `(query, col)` order, unwrapping identity/widening `GEOMETRY` casts.
  - Resolves `query_geom` (and `radius` for 3-arg `st_dwithin`/`st_dwithinsphere`) via `ResolveConstantOrSampleParam(expr, sample_params)` (handles both literals and sample-bound `$1` parameters!).
  - **Edge cases**:
    - `query_geom` is `NULL` or `radius` is `NULL` / `< 0.0` -> return floor selectivity (`1.0 / max(table_rows, 1.0)`).
    - `query_geom` is `EMPTY`:
      - For `EQUALS`: if `spatial_stats.has_value()`, return `sampled_empty / max(sampled_non_empty + sampled_empty, 1)` scaled by `(1 - null_frac)`; else return heuristic `0.005`.
      - For all other 11 predicates: return floor `1.0 / max(table_rows, 1.0)`.
    - `radius` is `NaN` or `+Inf` -> return fallback heuristic (`0.05` or `1.0 - null_frac` for `+Inf`).
    - Query expression is unresolvable (e.g., generic `$1` with no sample params): return clean predicate-class heuristic (`0.05` for overlaps/intersects/dwithin, `0.02` for contains/within/covers/coveredby/touches/crosses/overlaps, `0.005` for equals), scaled by `(1.0 - null_frac)`.
  - **2D Grid Histogram Estimation** (when `col_stats->spatial_stats.has_value()` and `sampled_non_empty > 0`):
    1. Build 1 or 2 query window boxes (`ExpandBBoxEuclidean` for `DWITHIN`, `ExpandBBoxSpherical` for `DWITHIN_SPHERE`, raw `query_hdr.bbox` for all others).
    2. **Exact Disjointness Fast-Path**: If NONE of the query window boxes overlap `stats.observed_extent`, return `min_sel = 1.0 / std::max(table_rows, 1.0)`!
    3. **Grid Overlap Accumulation**:
       - For `BBox2D Q` (merging across 2 boxes for antimeridian split without double-counting):
         - For `CONTAINS`/`COVERS`/`INTERSECTS`/`OVERLAPS`/`BBOX_OVERLAPS`/`DWITHIN*` when `Q` is a point (zero area) or small window, expand `Q` by `±0.5 * avg_bbox_width` / `±0.5 * avg_bbox_height` (classic Minkowski-sum selectivity correction from PostGIS `estimate_selectivity` so point-in-polygon queries on wide polygons don't underestimate!). For `WITHIN`/`COVERED_BY` (`col ⊆ Q`) or `EQUALS`, do NOT expand `Q`.
         - Sum `cell_counts[iy * nx + ix] * cell_overlap_fraction(Q_eff, cell)` over all overlapping cells, clamped to `[0.0, sampled_non_empty]`.
         - Divide by `(sampled_non_empty + sampled_empty)` and multiply by `(1.0 - null_frac)`.
         - Apply gentle topological refinement factor for stricter predicates (`EQUALS`: `0.25`, `TOUCHES`/`CROSSES`: `0.5`, `CONTAINS`/`WITHIN`/`COVERS`/`COVERED_BY`: `0.75`, `INTERSECTS`/`OVERLAPS`/`BBOX_OVERLAPS`/`DWITHIN*`: `1.0`) when `Q` is non-degenerate, floored at `1.0 / std::max(table_rows, 1.0)` and capped at `1.0 - null_frac`.

### 5.2 Wiring into `SelectivityEstimator`, `physical_spatial_candidates.cpp`, and `physical_scan_candidates.cpp`
1. **`src/optimizer/cbo/selectivity_extended.cpp`**: Dispatch `BoundScalarFuncExpr` / `PhysicalScalarFuncExpr` spatial predicates to `TryEstimateSpatialPredSelectivityT` right alongside JSONB/text selectivity hooks!
2. **`src/optimizer/physical/physical_spatial_candidates.cpp`**:
   - Replace hardcoded `spatial_selectivity = 0.05` in `TryBuildSpatialFilterCandidate` with `SelectivityEstimator::EstimateAndConjunctsSelectivityLogical(...)` over the pushed spatial conjuncts (falling back to `0.05` only when no `SpatialColumnStats` exist and query is unresolvable!).
   - In `TryBuildSpatialKnnCandidate`, pass the real `SelectivityEstimator` selectivity for `filter_selectivity` (already computed via `SelectivityEstimator` — now automatically upgraded by `selectivity_spatial.cpp` whenever `WHERE` contains a spatial window like `ST_DWithin`!).
   - Result: on selective queries (`sel = 0.005`), CBO picks `SpatialIndexScan`; on broad queries (`sel = 0.65`) over a table with `columnar_replica = on`, CBO picks `ColumnarScan` (PAX) or `SeqScan` automatically!
3. **`src/optimizer/physical/physical_scan_candidates.cpp`**:
   - Extend `has_simple_zonemap_predicate` (`lines 388-450`) to return `true` when any `AND`-conjunct is a pushable spatial predicate on a `TypeId::GEOMETRY` column (`st_bbox_overlaps`, `st_intersects`, `st_contains`, `st_within`, `st_covers`, `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`, `st_dwithin`, `st_dwithinsphere` with column + scan-invariant query/radius), so `COLUMNAR_PAX` receives accurate `estimated_zonemap_skip_ratio` from `flt_lp->estimated_rows / base_rows`!

---

## 6. PAX Two-Level Spatial ZoneMaps & Lossless Block Pruning (`src/columnar/`, `src/storage/`, `src/execution/`)

### 6.1 `PaxSegmentWriter` & `pax_encoder.cpp` (`src/columnar/`)
- In `PaxSegmentWriter::ColumnBuffer`:
  - Add `SpatialZoneMap rg_spatial_zm;` (reset per RowGroup; `has_spatial_zone_map = (type.id == TypeId::GEOMETRY)`).
  - When flushing a RowGroup into 4K Mini-Blocks (`FlushRowGroup`):
    - For `TypeId::GEOMETRY` columns, while iterating the `[mb_start, mb_end)` rows of each Mini-Block (already in memory in `varlen_bytes` / `varlen_offsets` / `valid`!):
      - Initialize `SpatialZoneMap mb_zm{}` and `mb_meta.has_spatial_zone_map = true`.
      - For each non-NULL row in the Mini-Block: call `geometry_codec::ReadHeader(raw_view)` in O(1).
        - `mb_zm.uniform_srid = MergeUniformSrid(mb_zm.uniform_srid, hdr.srid)`.
        - If `hdr.is_empty()`: `mb_zm.has_empty = true`.
        - Else: union `hdr.bbox` into `mb_zm.bbox` and set `mb_zm.has_bbox = true`.
      - Merge `mb_zm` into `rg_spatial_zm` (`uniform_srid`, `has_empty`, `bbox`, `has_bbox`)!
      - Store `mb_meta.spatial_zone_map = mb_zm;` and `chunk_meta.zone_map.has_spatial_zone_map = true; chunk_meta.zone_map.spatial_zone_map = rg_spatial_zm;`.
  - **Note on malformed/empty geometry cells**: If a `GEOMETRY` cell fails `ReadHeader` (corrupt bytes — should never happen on valid writes), conservatively clear `has_spatial_zone_map = false` on that Mini-Block and RowGroup so pruning is safely disabled for that block instead of crashing write/flush!
- In `src/columnar/pax_encoder.cpp`:
  - Serialize/deserialize `has_spatial_zone_map` + `SpatialZoneMap` on both `ColumnZoneMapPb` and `MiniBlockMetaPb`.
  - Validate on footer decode (`DecodeFooter`): if `has_spatial_zone_map && has_spatial_bbox`, check `std::isfinite` on all 4 coordinates and `min_x <= max_x && min_y <= max_y`, returning `Status::Error(SqlState::INTERNAL_ERROR, ...)` on corrupt footers.

### 6.2 `PushedSpatialPredicate` (`src/storage/scan_predicate.hpp`) & Pruning Evaluator (`src/columnar/pax_segment_reader.{hpp,cpp}`)
In `src/storage/scan_predicate.hpp` (depends only on `common/types/geometry_types.hpp`):
```cpp
// Lossless ZoneMap-only spatial pruning hint pushed to PAX columnar scans.
// Never replaces exact topological Refine in `PhysicalSeqScan::residual_filter_`.
struct PushedSpatialPredicate {
  uint32_t col_idx = 0;
  uint32_t col_id = 0;

  // 1 box for planar / normal spherical queries, 2 boxes for antimeridian
  // `ST_DWithinSphere` splits, or 0 boxes when the predicate is unsatisfiable
  // (e.g., `NULL` / `EMPTY` non-`EQUALS` query or negative radius) after passing
  // parity checks.
  std::array<BBox2D, 2> query_boxes{};
  uint8_t box_count = 0;

  // Exact query SRID (`0` = unspecified, compatible with any SRID).
  int32_t query_srid = 0;

  // True for `ST_DWithinSphere` (requires block `uniform_srid in {0, 4326}`
  // and `bbox` inside `[-180, 180] x [-90, 90]` before pruning).
  bool require_geographic_bounds = false;

  // True when `ST_Equals` is evaluated with an `EMPTY` query geometry (must
  // NOT prune any block with `has_empty == true`).
  bool allow_empty_match = false;

  // True when a later `AND` conjunct in `WHERE` may raise a runtime error
  // (`NULL AND <fault>` must evaluate `<fault>`, so only prune blocks with
  // `null_count == 0`!).
  bool require_no_nulls = false;

  // Optional leaf containment check for `CONTAINS`/`COVERS` (`item ⊇ query`,
  // so block MBR must contain `query_boxes[0]`).
  bool require_block_contains_query = false;
};
```

**Unified Pruning Predicate `SpatialZoneMapCanPrune(const SpatialZoneMap& zm, bool has_zm, uint32_t null_count, const PushedSpatialPredicate& sp) -> bool`** (shared by RowGroup and Mini-Block pruning in `PaxSegmentReader`):
1. If `!has_zm`: return `false` (legacy `.pax` segment or disabled spatial summary).
2. If `sp.require_no_nulls && null_count > 0`: return `false` (preserve `NULL AND <fault>` 3VL fault semantics!).
3. **SRID Parity Gate**: If `sp.query_srid != 0`:
   - If `zm.uniform_srid == -1` (mixed SRIDs in block) OR `(zm.uniform_srid != 0 && zm.uniform_srid != sp.query_srid)`: return `false` (do NOT prune — let exact `SeqScan` raise `22023`!).
4. **Geographic Bounds Parity Gate**: If `sp.require_geographic_bounds`:
   - If `zm.uniform_srid != 0 && zm.uniform_srid != 4326`: return `false`.
   - If `zm.has_bbox && (zm.bbox.min_x < -180.0 || zm.bbox.max_x > 180.0 || zm.bbox.min_y < -90.0 || zm.bbox.max_y > 90.0)`: return `false`.
5. **`ST_Equals(EMPTY)` Guard**: If `sp.allow_empty_match && zm.has_empty`: return `false`.
6. **Unsatisfiable / Empty-Block Pruning**:
   - If `sp.box_count == 0` OR `!zm.has_bbox`: return `true`! (All rows in block are `NULL`/`EMPTY`, parity gates passed, and `EMPTY` cannot match!)
7. **Spatial Disjointness Pruning**:
   - If `sp.require_block_contains_query`: return `!BBoxContains(zm.bbox, sp.query_boxes[0])`.
   - Else: return `!OverlapsAny(zm.bbox, sp.query_boxes, sp.box_count)`.

### 6.3 Extraction in `PhysicalSeqScan` (`src/execution/operators/seq_scan.cpp`) & Execution in `ColumnarScanSession` (`src/execution/scan/columnar_scan_session.cpp`)
- In `src/execution/operators/seq_scan.cpp`:
  - Add a clean helper `ExtractPushedSpatialPredicates(pushed_filter_.get(), *table_, projected_col_indices_, exec_ctx_, &pushed_spatial_preds)` invoked ONLY when `scan_format_ == StorageFormat::COLUMNAR_PAX` (zero overhead on RowStore scans!).
  - Walks top-level `AND` conjuncts of `pushed_filter_` with the exact same `seen_potentially_faulting` and `has_trailing_faulting` guards used by `ExtractPushedAndResidualPredicates` (`seq_scan.cpp:361-415`):
    - **Strict Left-to-Right Fault Barrier (Builder Check Resolution)**: `MayPhysicalExprFault` (`seq_scan.cpp:314`) returns `true` for all `PhysicalExprKind::SCALAR_FUNC` nodes. Therefore:
      - If a conjunct `c_i` is **successfully extracted** into `pushed_spatial_predicates`, extraction may continue to subsequent conjuncts because ALL pushed spatial predicates' SRID & geographic parity gates are verified on every block BEFORE any single spatial predicate is allowed to prune that block (so an earlier pushed spatial predicate's `22023` error can never be suppressed by a later disjoint spatial predicate!).
      - If ANY conjunct `c_i` is **not** extracted into `pushed_spatial_predicates` (whether a non-spatial faulting expression like `1 / x > 0`, OR a skipped spatial conjunct such as `ST_Disjoint`, column-vs-column `ST_Intersects(g1, g2)`, `NaN` radius, invalid geographic query, or a `NULL`-query/`NULL`-radius predicate skipped due to trailing fault) AND `MayPhysicalExprFault(*c_i)` is `true`, set `seen_potentially_faulting = true` and **stop** extracting further spatial predicates!
    - **`NULL` Query / `NULL` Radius + Trailing Fault Guard (Builder Check Resolution)**: Because all 12 spatial predicates are registered with `.is_strict = true`, a `NULL` query geometry or `NULL` radius evaluates to SQL `NULL` (not `FALSE`) even on non-NULL `geom` rows. Therefore, when `query_geom` or `radius` evaluates to `NULL`:
      - If `has_trailing_faulting[i] != 0u`: do **NOT** push this spatial predicate (mark `seen_potentially_faulting = true` and stop, preserving `NULL AND <fault>` 3VL evaluation identically to RowStore `SeqScan`!).
      - If `has_trailing_faulting[i] == 0u`: push `box_count = 0, query_srid = 0, require_geographic_bounds = false` (safely prunes blocks with zero `22012`/`22023` risk, including `ST_DWithinSphere(geom, 'POINT(200 0)', NULL)`!).
    - **No-Eager-Fault Rule**: If evaluating a constant/`$1` query geometry or radius fails (e.g., `NaN` radius, invalid geographic query geometry for `ST_DWithinSphere`, or expression eval error), skip pushing that spatial predicate (setting `seen_potentially_faulting = true` and stopping) and let exact `residual_filter_` evaluate it on live rows!
    - Note on `has_trailing_faulting[i]` for non-NULL active spatial predicates: pass `require_no_nulls = (has_trailing_faulting[i] != 0u)` on `PushedSpatialPredicate` so `ColumnarScanSession` only prunes blocks where `null_count == 0` (guaranteeing every row in the pruned block evaluates to `FALSE`, never `NULL`, so `FALSE AND <fault>` short-circuits identically to `SeqScan`!).
- In `src/execution/scan/columnar_scan_session.cpp`:
  - **RowGroup level** (`NextChunk` at line 497): call `reader.CanPruneRowGroup(rg_idx, pushed_predicates_, pushed_spatial_predicates_, pushed_rfs_, table_.get())` -> increments `row_groups_pruned_zonemap` and skips the entire 64K RowGroup with zero disk I/O!
  - **Mini-Block level** (`AdvanceRowGroupMiniBlock`, strictly BEFORE decoding `_commit_ts`, `_pk`, or any user column!): call `reader.CanPruneMiniBlockSpatial(rg_idx, mb_idx, pushed_spatial_predicates_, table_.get())` -> if pruned, increments `mini_blocks_skipped_late_mat`, advances `w->next_mb_idx`, and skips decoding the entire 4K Mini-Block with zero disk I/O!
  - **DeltaStore & RYOW morsels**: untouched (always scanned accurately and evaluated by `PhysicalSeqScan`'s exact `residual_filter_`), guaranteeing 100% MVCC, RYOW, and `SERIALIZABLE` SSI parity!

---

## 7. Verification & Testing Strategy

1. **Unit Tests**:
   - `tests/unit/str_tree_test.cpp`: Add tests for the 3 micro-hardening fixes (`ExpandBBoxSpherical` tiny-radius `±180°` date-line guard, `BBoxMinSphericalDistMeters` near-antipode clamping, `MergeUniformSrid`), plus `SpatialZoneMapCanPrune` unit tests (legacy `has_zm == false`, SRID mismatch/mixed, geographic bounds out-of-range, `ST_Equals(EMPTY)`, `require_no_nulls`, antimeridian 2-box split, disjoint non-point `AND`).
   - `tests/unit/columnar_pax_test.cpp`: Verify `PaxSegmentWriter` -> `PaxSegmentReader` round-trip of RowGroup and Mini-Block `SpatialZoneMap` (mixed Points/Polygons/`EMPTY`/`NULL`/mixed-SRID), corrupt footer rejection, legacy footer compatibility (`has_spatial_zone_map == false`), and `CanPruneRowGroup` / `CanPruneMiniBlockSpatial`.
   - `tests/unit/stats_analyze_test.cpp` & `tests/unit/catalog_test.cpp`: Verify `ANALYZE` on `GEOMETRY` tables skips 1D MCV/histogram, builds `16×16` fractional-overlap grid + 1%–99% outlier clamping + raw `observed_extent` + `uniform_srid` + `sampled_empty`, respects memory budget (`TrackedReservation`), round-trips `SpatialColumnStatsPb` through `catalog_codec.cpp`, rejects corrupt proto stats, and triggers `AUTO-ANALYZE` invalidation on material extent/density/SRID/geographic shifts while staying stable on minor steady-state shifts.
   - `tests/unit/spatial_optimizer_test.cpp`: Verify `SelectivityEstimator` 2D grid accuracy (disjoint ≈ `1/N`, dense hotspot > sparse corner, Minkowski-sum polygon adjustment, `ST_DWithinSphere` antimeridian, `ST_Equals(EMPTY)`), verify CBO selects `SpatialIndexScan` on selective viewports vs `ColumnarScan` (PAX) on broad analytical queries when `columnar_replica = on`, and verify `estimated_zonemap_skip_ratio > 0` on PAX spatial scans.
   - `tests/unit/spatial_index_test.cpp`: Verify `SyncOneIndex` holds `sync_mutex()` through `RebuildIndexFromCurrentSnapshotLocked` cleanly.
2. **End-to-End HTAP Integration Suite (`tests/integration/spatial_pax_cbo_integration_test.cpp`)**:
   - **PAX Two-Level Spatial Pruning & `EXPLAIN (ANALYZE, BUFFERS)`**: Keep `mini_block_rows` hardcoded at `kMiniBlockRows = 4096` (no new catalog/DDL knob); test a spatially clustered multi-RowGroup table (`WITH (columnar_replica = on, columnar_row_group_rows = 16384)`, i.e., 4 Mini-Blocks per RowGroup across 2–3 RowGroups = 32K–48K rows) with NO GiST index; verify `EXPLAIN (ANALYZE, BUFFERS)` reports `row_groups_pruned_zonemap > 0` on RowGroup-disjoint queries and `mini_blocks_skipped_late_mat > 0` on intra-RowGroup Mini-Block-disjoint queries, across both constant literals and `$1` Prepared Statements, for all 12 predicates + antimeridian `ST_DWithinSphere`. (Unit tests in `columnar_pax_test.cpp` directly test smaller `PaxWriterOptions{.row_group_target_rows = 1024, .mini_block_rows = 128}`.)
   - **Strict PAX vs RowStore Parity**: Mixed `TOAST`ed polygons, `EMPTY`s, `NULL`s, uncommitted RYOW mutations, PAX `DeltaStore` updates/deletes, `REPEATABLE READ` / `SERIALIZABLE` SSI, mixed-SRID `22023` outliers in otherwise-disjoint blocks, out-of-range geographic coords (`lon=200`), `ST_Equals(geom, 'POINT EMPTY')`, and trailing/leading `1 / x` `22012` fault-ordering parity!
   - **Unified HTAP CBO Crossover**: Table with BOTH `columnar_replica = on` AND `USING gist` after `ANALYZE`: verify tight selective viewport picks `SpatialIndexScan`, medium/broad viewport picks `SeqScan (columnar)` with spatial ZoneMap skip estimate, and disabling `spatial.enable_indexscan` or `enable_columnar_scan` produces 100% identical rows across all three access paths!
3. **Compile-Firewall & Regression Gate**:
   - `python3 scripts/check_layer_deps.py` exit `0` (0 SCCs, all rules green, `stats_analyzer.cpp` & `explain.cpp` `<= 2,500` LOC).
   - Full build with 0 `src/` compiler warnings and full non-e2e CTest regression 100% green.

---

## 8. Left to the Builder
- Exact quantile interpolation helper for the 1st/99th percentile `grid_extent` clamping inside `src/execution/stats/spatial_stats_collector.cpp`.
- Exact internal helper decomposition inside `src/optimizer/cbo/selectivity_spatial.cpp` and `src/execution/operators/seq_scan.cpp`.
- Exact row-group size configuration in unit tests (`PaxWriterOptions{.row_group_target_rows = 1024, .mini_block_rows = 128}`) and SQL integration tests (`columnar_row_group_rows = 16384` with `kMiniBlockRows = 4096`).
