# Spatial Stage 1B: Hybrid Geometry Compute Kernel, Operators & `ST_*` Predicates — Design Specification

**Date:** 2026-12-17
**Status:** Ready for User Approval (Builder Check Completed)
**Scope:** Stage 1B of RockSQL's 6-Stage Spatial HTAP Roadmap
**Parent Spec:** `docs/superpowers/specs/2026-12-17-spatial-htap-architecture-design.md`
**Prerequisite:** Stage 1A (`fcb8a1e2..40e002b6`, completed)

---

## 1. Intent, Goals & Architectural Position

Stage 1A delivered RockSQL's `TypeId::GEOMETRY` type system, PostGIS typmod support (`GEOMETRY(Subtype, SRID)`), the 40-byte `RSG1` O(1)-BBox binary envelope, the `<geos_c.h>` compile firewall, `TOAST`/PAX/Wire/COPY integration, and 24 constructor/formatter/accessor built-ins. However, RockSQL cannot yet evaluate spatial predicates (`&&`, `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_DWithin`), Euclidean or WGS84 spherical distances (`<->`, `ST_Distance`, `ST_DistanceSphere`, `ST_DWithinSphere`), geometric measurements (`ST_Area`, `ST_Length`, `ST_Perimeter`, `ST_Centroid`), or spatial bounding-box aggregation (`ST_Extent`).

Stage 1B establishes RockSQL's **production spatial compute kernel and complete SeqScan query surface**, designed explicitly for long-term reuse across Stages `2B`, `3A`, and `3B`:
- **Exact Differential Oracle**: Every spatial query runs cleanly and deterministically over `SeqScan` (including full `NULL`, `EMPTY`, mixed-SRID `22023`, and WGS84 coordinate-bound enforcement), serving as the ground-truth oracle for Stage 2B (`SpatialIndexScan` + KNN), Stage 3A (`PAX` spatial ZoneMaps), and Stage 3B (`SPATIAL_JOIN`).
- **Canonical Operator Lowering**: `&&` and `<->` lower in the Binder directly into canonical `BoundScalarFuncExpr` nodes (`st_bbox_overlaps` and `st_distance`), keeping `expr_enums.hpp` free of new `BinaryOp` bloat and letting Stage 2B/3A/3B optimizers match ONE uniform expression IR for both operator and function SQL syntax.
- **Reusable Zero-Lock `PreparedGeometry` Acceleration**: Introduces thread-migration-safe `PreparedGeometryHandle` and `PreparedGeometryCache` (exact mirror of `JsonPathCompileCache`), accelerating constant-operand predicates in Stage 1B `SeqScan` filters and Stage 2B `SpatialIndexScan` `residual_filter_` Refine, and directly powering Stage 3B `SPATIAL_JOIN` worker-local polygon LRU caches.

### Goals
1. Extend `src/common/types/geometry_geos.{hpp,cpp}` (keeping `<geos_c.h>` strictly confined there) with thread-migration-safe `PreparedGeometryHandle`, `PreparedGeometryCache` (2-slot expression cache + reusable `PreparedGeometryLruCache` primitive for Stage 3B), GEOS 3.15 fast XY point probes (`GEOSPreparedIntersectsXY_r`, `GEOSPreparedContainsXY_r`), topological predicates, exact/prepared distances, nearest points, measurements, and centroid computation.
2. Create `src/common/types/geometry_ops.{hpp,cpp}` implementing the unified **Fast-Path + GEOS** compute dispatcher: strict SRID guard (`22023`), `EMPTY` semantics, O(1) 32-byte BBox short-circuit, zero-allocation `Point-Point` Euclidean and WGS84 Haversine math, `Point-Envelope` checks, symmetric `PreparedGeometry` argument dispatching (`ST_Within`/`ST_CoveredBy`), and PostGIS-exact `ST_Length` vs `ST_Perimeter` distinction.
3. Wire `PreparedGeometryCache` into `ExpressionState` (`src/execution/expr/expr_internal.hpp`) and `FunctionContext` (`src/function/function_context.hpp`), identically to `JsonPathCompileCache`.
4. Add `ast::BinaryOp::OVERLAPS` (`&&`) in Parser/AST so Binder dispatches `ARRAY && ARRAY -> array_overlap` and `GEOMETRY && GEOMETRY -> st_bbox_overlaps`, and extend `<->` (`ast::BinaryOp::VEC_L2_DIST`) in Binder to dispatch `GEOMETRY <-> GEOMETRY -> st_distance` alongside `VECTOR <-> VECTOR -> l2_distance`.
5. Register all 19 Stage 1B scalar functions (11 predicates + 4 distance/proximity + 4 measurements/centroid) and 1 fixed-size spill-safe aggregate function (`st_extent`) in `FunctionRegistry`, all `IMMUTABLE` (scalars `is_strict = true`).

### Non-Goals (Explicitly Deferred)
- Spatial indexing (`USING gist`/`rtree`, `StrTree`, `SpatialIndexScan`, KNN index pushdown): Stage 2A & 2B.
- Spatial `ANALYZE` 2D grid histograms, CBO selectivity, PAX spatial ZoneMaps, `SPATIAL_JOIN`: Stage 3A & 3B.
- Constructive topology operations (`ST_Buffer`, `ST_Union`, `ST_Intersection`, `ST_Difference`, `ST_SymDifference`, `ST_Simplify`, `ST_Collect` aggregate): deferred beyond Stage 1B.
- True ellipsoidal Vincenty/Karney geodesic distance on curved polygon edges: `ST_DistanceSphere` / `ST_DWithinSphere` uses WGS84 spherical Haversine (`R = 6371008.8 m`) on `Point-Point` and `GEOSNearestPoints_r` -> Haversine on non-points (matching PostGIS 2.2+ `ST_DistanceSphere`).
- PostGIS `box2d` dedicated SQL type: `ST_Extent(geometry)` returns `TypeId::GEOMETRY` (envelope polygon/linestring/point).

### Anti-Goals (Hard Invariants)
- **Zero compile-firewall regressions** (`python3 scripts/check_layer_deps.py` passes with 0 errors, 0 SCCs):
  - `<geos_c.h>` stays confined strictly to `src/common/types/geometry_geos.cpp`; `<geos/...>` forbidden everywhere.
  - Zero new `thread_local` files (`tls_allowlist` unchanged).
  - Zero new `BinaryOp` enumerators in `src/common/base/expr_enums.hpp`.
  - Zero `dynamic_cast<...>`, zero `src/` compiler warnings under `-Wall -Wextra -Wpedantic`, all touched `.cpp` TUs `<= 2,500` LOC (split `src/function/builtins/geometry_ops.cpp` from `geometry.cpp` if needed to keep files focused and well under 1,000 LOC).
- **Zero thread-affinity bugs on `GEOSPreparedGeometry`**: `PreparedGeometryHandle` MUST NEVER cache a raw `GEOSContextHandle_t` pointer; every GEOS call and destruction MUST fetch the current thread's `ThreadGeosContext()` so `CooperativeScheduler` task migration across threads is 100% safe under TSan/ASan.
- **Zero regressions on existing `ARRAY && ARRAY` and `VECTOR <-> VECTOR` queries**, including views, `CHECK` constraints, `GENERATED` columns, `EXPLAIN`, and HNSW index selection.

---

## 2. Architectural Approaches & Key Decisions

### Decision 1: Operator IR Lowering (`&&` and `<->`) — Canonical `BoundScalarFuncExpr` vs. New `BinaryOp`
- **Option A — Binder Lowering to Canonical `BoundScalarFuncExpr` [Selected]**:
  - Parser emits `ast::BinaryOp::OVERLAPS` for `"&&"` (replacing the hardcoded `array_overlap` parser rewrite) and keeps `ast::BinaryOp::VEC_L2_DIST` for `"<->"` (or neutral alias comment).
  - `ast_format.cpp` renders `ast::BinaryOp::OVERLAPS` as `"&&"` and `VEC_L2_DIST` as `"<->"`, preserving original SQL operator syntax in views, `CHECK` constraints, and `GENERATED` columns.
  - `bind_expr_ops.cpp` resolves `"&&"` by operand type:
    - If either operand is `ARRAY` (or untyped `SQL_NULL` + `ARRAY`) -> binds `array_overlap(lhs, rhs)` (identical to pre-Stage-1B).
    - If either operand is `GEOMETRY` (or `GEOMETRY` + string literal / `$n` param / `SQL_NULL`) -> coerces literal/param to `GEOMETRY` and binds `st_bbox_overlaps(lhs, rhs)` (`explain_name = "&&"`).
    - Otherwise -> `SQLSTATE 42883` (`operator does not exist: <lhs> && <rhs>`).
  - `bind_expr_ops.cpp` resolves `"<->"` by operand type:
    - `VECTOR` operands -> binds `l2_distance(lhs, rhs)` (unchanged, preserving HNSW optimizer recognition).
    - `GEOMETRY` operands (including string literal / `$n` param / `SQL_NULL` coercion) -> binds `st_distance(lhs, rhs)`.
    - Otherwise -> `SQLSTATE 42883` (`operator does not exist: <lhs> <-> <rhs>`).
  - **Why chosen**: Zero `expr_enums.hpp` / `BinaryOp` switch churn; Stage 2B's KNN optimizer matches ONE canonical `st_distance` function for both `ORDER BY geom <-> p` and `ORDER BY ST_Distance(geom, p)`; Stage 2B/3A/3B predicate/join pushdown matches `BoundScalarFuncExpr` uniformly across all spatial predicates.
- **Option B — New `BinaryOp` Enumerators in `expr_enums.hpp` (Rejected)**:
  - Touches 15+ switches across `execution`/`optimizer`/`plan`/`explain` and duplicates `<->` vs `ST_Distance` matching in Stage 2B.

### Decision 2: `PreparedGeometry` Caching — `ExpressionState`-Owned Cache via `FunctionContext` vs. Global TLS LRU
- **Option A — `ExpressionState::prepared_geom_cache` + `FunctionContext::prepared_geom_cache` [Selected]**:
  - Mirrors `jsonpath::JsonPathCompileCache` (`src/common/types/jsonpath.hpp`, `src/execution/expr/expr_internal.hpp`, `src/function/function_context.hpp`, `src/execution/expr/expr_eval_nodes.cpp`).
  - `PreparedGeometryHandle` (pimpl in `geometry_geos.{hpp,cpp}`) owns `{GEOSGeometry* geom, const GEOSPreparedGeometry* prep, GeometrySubtype subtype, BBox2D bbox, int32_t srid}` and ALWAYS uses `ThreadGeosContext()` on every operation and in `~Impl()`.
  - `PreparedGeometryCache` holds **2 zero-lock slots** (`slots[0]` for left operand, `slots[1]` for right operand), keyed by `(uint64_t wkb_hash_xxh3, size_t wkb_len, std::string cached_wkb)` so cache lookup on a constant operand is O(1) hash + `memcmp` (zero allocation on hit).
  - `PreparedGeometryLruCache` (configurable capacity, default `256`, keyed by `uint64_t key` such as `build_row_idx`) is defined in the same header using the exact same `PreparedGeometryHandle` so Stage 3B `PhysicalSpatialJoinProbe` uses it directly with zero new GEOS plumbing.
  - **When preparation triggers**: Only when an operand is eligible (`subtype != POINT`, `!is_empty`) AND is either `VectorType::CONSTANT` (compile-time constant or `$1` query parameter) OR repeats consecutively on the same slot (`hit_streak >= 2`, capturing repeated polygons in unflattened `DICTIONARY` / sorted batches without wasting preparation cost on distinct row-by-row polygons!).
- **Option B — Global `thread_local` LRU Inside `geometry_geos.cpp` (Rejected)**:
  - Retains unbounded memory on long-lived scheduler threads and cannot leverage `VectorType::CONSTANT` batch signals.

---

## 3. Detailed Subsystem Specifications

### 3.1 `geometry_geos.{hpp,cpp}` — GEOS 3.15 Compute & Prepared Gateway

**Strict Compile Firewall**: `<geos_c.h>` remains strictly inside `src/common/types/geometry_geos.cpp`. Public header `src/common/types/geometry_geos.hpp` depends ONLY on `<cstddef>`, `<cstdint>`, `<memory>`, `<string>`, `<string_view>`, `common/base/status.hpp`, and `common/types/geometry_types.hpp`.

#### Core Enums & Opaque Handles
```cpp
enum class SpatialRelOp : uint8_t {
  INTERSECTS = 0,
  CONTAINS = 1,
  WITHIN = 2,
  COVERS = 3,
  COVERED_BY = 4,
  TOUCHES = 5,
  CROSSES = 6,
  OVERLAPS = 7,
  DISJOINT = 8,
  EQUALS = 9,
};

struct NearestPointPair {
  double x1 = 0.0, y1 = 0.0;
  double x2 = 0.0, y2 = 0.0;
};

class PreparedGeometryHandle {
 public:
  struct Impl;
  explicit PreparedGeometryHandle(std::unique_ptr<Impl> impl) noexcept;
  ~PreparedGeometryHandle() noexcept;  // Uses current thread's ThreadGeosContext()
  PreparedGeometryHandle(PreparedGeometryHandle&&) noexcept;
  PreparedGeometryHandle& operator=(PreparedGeometryHandle&&) noexcept;
  PreparedGeometryHandle(const PreparedGeometryHandle&) = delete;
  PreparedGeometryHandle& operator=(const PreparedGeometryHandle&) = delete;

  [[nodiscard]] bool valid() const noexcept;
  [[nodiscard]] const Impl& impl() const noexcept;
};
```

#### Zero-Lock Expression Cache & Stage 3B LRU Cache
```cpp
// Embedded on `ExpressionState` (2 slots: arg 0 & arg 1; zero locks).
struct PreparedGeometryCache {
  struct Slot {
    uint64_t wkb_hash = 0;
    size_t wkb_len = 0;
    std::string last_wkb;
    uint32_t consecutive_hits = 0;
    std::shared_ptr<const PreparedGeometryHandle> prepared;
  };
  Slot slots[2];

  // Returns a prepared handle for `wkb` on `slot_idx` (0 or 1).
  // When `force_prepare` is true (e.g. `VectorType::CONSTANT` batch), prepares
  // immediately on first miss; otherwise prepares once `consecutive_hits >= 2`.
  // Returns `nullptr` (non-error) when skipping preparation on non-repeating rows.
  [[nodiscard]] Result<std::shared_ptr<const PreparedGeometryHandle>>
  MaybeGetOrPrepare(size_t slot_idx, std::string_view wkb, bool force_prepare);

  void Clear() noexcept;
};

// Reusable per-worker bounded LRU cache keyed by opaque `uint64_t` ID
// (e.g. `build_row_idx` in Stage 3B `PhysicalSpatialJoinProbe`).
class PreparedGeometryLruCache {
 public:
  explicit PreparedGeometryLruCache(size_t capacity = 256);
  [[nodiscard]] Result<std::shared_ptr<const PreparedGeometryHandle>>
  GetOrPrepare(uint64_t key, std::string_view wkb);
  void Clear() noexcept;
  [[nodiscard]] size_t size() const noexcept;
};
```
*(Note: `PreparedGeometryHandle` is constructed via `PrepareWkb(std::string_view wkb)` which eagerly calls `GEOSPrepare_r`. Per GEOS 3.15 behavior, `PreparedGeometryCache` lives exclusively inside one `ExpressionState` (single-owner, never accessed concurrently by two threads) and `PreparedGeometryLruCache` lives exclusively inside one probe worker thread; `std::shared_ptr` is strictly for safe local retention during a single evaluation call, never for cross-thread sharing.)*

#### GEOS 3.15 Compute Entry Points (`namespace rocksql::geometry_geos`)
1. **Unprepared predicates & distances** (called when neither side is prepared, or for `ST_Equals` which has no `GEOSPreparedEquals_r` in GEOS):
   - `Result<bool> EvalSpatialRel(SpatialRelOp op, std::string_view wkb_a, std::string_view wkb_b);`
   - `Result<double> EvalDistance(std::string_view wkb_a, std::string_view wkb_b);`
   - `Result<bool> EvalDWithin(std::string_view wkb_a, std::string_view wkb_b, double dist);` (uses `GEOSDistanceWithin_r` — early-exits internal tree search once distance `<= dist`!)
   - `Result<NearestPointPair> EvalNearestPoints(std::string_view wkb_a, std::string_view wkb_b);` (`GEOSNearestPoints_r`)
2. **Prepared predicates & distances** (`prep` is ALWAYS the **first** argument `pg1` to `GEOSPrepared*_r`):
   - `Result<bool> EvalPreparedRel(SpatialRelOp op, const PreparedGeometryHandle& prep_a, std::string_view wkb_b);`
     - Maps `INTERSECTS -> GEOSPreparedIntersects_r`, `CONTAINS -> GEOSPreparedContains_r`, `WITHIN -> GEOSPreparedWithin_r`, `COVERS -> GEOSPreparedCovers_r`, `COVERED_BY -> GEOSPreparedCoveredBy_r`, `TOUCHES -> GEOSPreparedTouches_r`, `CROSSES -> GEOSPreparedCrosses_r`, `OVERLAPS -> GEOSPreparedOverlaps_r`, `DISJOINT -> GEOSPreparedDisjoint_r`.
     - *(For `EQUALS`, caller falls back to `EvalSpatialRel`.)*
   - **GEOS 3.15 Zero-Allocation Point Fast Probes**:
     - `Result<bool> EvalPreparedIntersectsXY(const PreparedGeometryHandle& prep_a, double x, double y);` (`GEOSPreparedIntersectsXY_r` — zero `GEOSGeometry*` allocation per point row!)
     - `Result<bool> EvalPreparedContainsXY(const PreparedGeometryHandle& prep_a, double x, double y);` (`GEOSPreparedContainsXY_r` — zero `GEOSGeometry*` allocation per point row!)
   - `Result<double> EvalPreparedDistance(const PreparedGeometryHandle& prep_a, std::string_view wkb_b);` (`GEOSPreparedDistance_r`)
   - `Result<bool> EvalPreparedDWithin(const PreparedGeometryHandle& prep_a, std::string_view wkb_b, double dist);` (`GEOSPreparedDistanceWithin_r`)
   - `Result<NearestPointPair> EvalPreparedNearestPoints(const PreparedGeometryHandle& prep_a, std::string_view wkb_b);` (`GEOSPreparedNearestPoints_r`)
3. **Measurements & Centroid**:
   - `Result<double> EvalArea(std::string_view wkb);` (`GEOSArea_r`)
   - `Result<double> EvalLength(std::string_view wkb);` (PostGIS semantics: returns `0.0` for points/polygons; computes `GEOSLength_r` for `LineString`/`MultiLineString`; recursively sums linear components only for `GeometryCollection`!)
   - `Result<double> EvalPerimeter(std::string_view wkb);` (PostGIS semantics: returns `0.0` for points/lines; computes `GEOSLength_r` for `Polygon`/`MultiPolygon` which returns exterior + interior ring length; recursively sums areal components only for `GeometryCollection`!)
   - `Result<std::string> EvalCentroidWkb(std::string_view wkb);` (`GEOSGetCentroid_r` -> canonical 2D LE WKB `POINT` or `POINT EMPTY`)

**Error Sentinel Handling**: Every GEOS predicate returning `char` checks `ret == 2` as GEOS error -> `SqlState::INVALID_PARAMETER_VALUE` (`22023`) with captured `GeosErrorScope` message; every function returning `int` (`GEOSArea_r`, `GEOSLength_r`, `GEOSDistance_r`, `GEOSPreparedDistance_r`) checks `ret == 0` as error.

---

### 3.2 `geometry_ops.{hpp,cpp}` — Unified Fast-Path + Prepared Dispatch Engine

Lives in `src/common/types/geometry_ops.{hpp,cpp}` (`rocksql_common`, zero `<geos_c.h>` includes). All SQL spatial functions in `src/function/builtins/` and future Stage 2B/3B Refine paths call this single source of truth.

#### 1. Shared Guards & Helpers
- **Mixed-SRID Guard (`CheckCompatibleSrid(int32_t srid_a, int32_t srid_b)`)**:
  - If `srid_a != 0 && srid_b != 0 && srid_a != srid_b`, return `Status::Errorf(SqlState::INVALID_PARAMETER_VALUE, "Operation on mixed SRID geometries ({} and {})", srid_a, srid_b)`.
- **Geographic Bounds Guard (`CheckGeographicOperand(const GeometryHeader& h)`)** for `ST_DistanceSphere` / `ST_DWithinSphere`:
  - Require `h.srid == 0 || h.srid == 4326`; else `SQLSTATE 22023` (*"ST_DistanceSphere requires geographic coordinates (SRID 0 or 4326)"*).
  - If `!h.is_empty()`: require `h.bbox.min_x >= -180.0 && h.bbox.max_x <= 180.0 && h.bbox.min_y >= -90.0 && h.bbox.max_y <= 90.0`; else `SQLSTATE 22023` (*"Geographic coordinate out of range: longitude must be in [-180, 180] and latitude in [-90, 90]"*).
  - *(Because `RSG1` stores exact `BBox2D` over all vertices, checking the 4 BBox extrema validates every vertex in the geometry in O(1)!)*
- **BBox Primitives (O(1) inline in `geometry_types.hpp` or `geometry_ops.hpp`)**:
  - `BBoxOverlaps(a, b)`: `a.min_x <= b.max_x && a.max_x >= b.min_x && a.min_y <= b.max_y && a.max_y >= b.min_y`
  - `BBoxContains(outer, inner)`: `outer.min_x <= inner.min_x && outer.max_x >= inner.max_x && outer.min_y <= inner.min_y && outer.max_y >= inner.max_y`
  - `BBoxMinDistSq(a, b)`: exact squared minimum Euclidean distance between two axis-aligned rectangles (`0.0` when overlapping).
- **WGS84 Haversine (`HaversineMeters(lon1, lat1, lon2, lat2)`)**:
  - Mean Earth radius `kWgs84MeanRadiusMeters = 6371008.8` (standard IUGG/PostGIS mean WGS84 spherical radius).
  - Standard numerically stable `2 * R * asin(min(1.0, sqrt(sin^2(dlat/2) + cos(lat1)*cos(lat2)*sin^2(dlon/2))))`.

#### 2. Complete Evaluation Matrix (Fast Path → Prepared Path → GEOS Fallback)

| Operation | `EMPTY` Semantics | Fast Path (Zero GEOS) | Prepared Path (Constant / Repeating Complex Arg) |
| :--- | :--- | :--- | :--- |
| `&&` (`EvalBBoxOverlaps`) | `false` if either empty | `CheckCompatibleSrid` + `BBoxOverlaps(a, b)` (100% pure C++20!) | N/A |
| `ST_Intersects` | `false` if either empty | `!BBoxOverlaps -> false`; `Point-Point -> (x1==x2 && y1==y2)` | If A prepared & B is `Point`: `GEOSPreparedIntersectsXY_r`! Symmetric if B prepared & A is `Point`! Else `GEOSPreparedIntersects_r` (commutative). |
| `ST_Disjoint` | `true` if either empty | `!EvalSpatialPredicate(INTERSECTS, ...)` (reuses full `ST_Intersects` fast + prepared paths!) | Reuses `ST_Intersects` |
| `ST_Contains` | `false` if either empty | `!BBoxContains(a, b) -> false`; `Point-Point -> (x1==x2 && y1==y2)` | If A prepared & B is `Point`: `GEOSPreparedContainsXY_r`! Else if A prepared: `GEOSPreparedContains_r(prep_a, b)`; else if B prepared: `GEOSPreparedWithin_r(prep_b, a)`. |
| `ST_Within` | `false` if either empty | `!BBoxContains(b, a) -> false`; `Point-Point -> (x1==x2 && y1==y2)` | **Symmetric flip!** If B prepared & A is `Point`: `GEOSPreparedContainsXY_r(prep_b, ax, ay)`! Else if B prepared: `GEOSPreparedContains_r(prep_b, a)`; else if A prepared: `GEOSPreparedWithin_r(prep_a, b)`. |
| `ST_Covers` | `false` if either empty | `!BBoxContains(a, b) -> false`; `Point-Point -> (x1==x2 && y1==y2)` | If A prepared: `GEOSPreparedCovers_r(prep_a, b)`; else if B prepared: `GEOSPreparedCoveredBy_r(prep_b, a)`. |
| `ST_CoveredBy` | `false` if either empty | `!BBoxContains(b, a) -> false`; `Point-Point -> (x1==x2 && y1==y2)` | **Symmetric flip!** If B prepared: `GEOSPreparedCovers_r(prep_b, a)`; else if A prepared: `GEOSPreparedCoveredBy_r(prep_a, b)`. |
| `ST_Touches` | `false` if either empty | `!BBoxOverlaps -> false`; `Point-Point -> false` (two 0D points have empty boundaries, never touch in OGC!) | Commutative: prepared A or B -> `GEOSPreparedTouches_r`. |
| `ST_Crosses` | `false` if either empty | `!BBoxOverlaps -> false`; `Point-Point -> false` | Commutative: prepared A or B -> `GEOSPreparedCrosses_r`. |
| `ST_Overlaps` | `false` if either empty | `!BBoxOverlaps -> false`; `Point-Point -> false` | Commutative: prepared A or B -> `GEOSPreparedOverlaps_r`. |
| `ST_Equals` | `true` iff BOTH empty (after SRID check!), `false` if only one empty | `a.bbox != b.bbox -> false` (for non-empty); `Point-Point -> (x1==x2 && y1==y2)` | `GEOSEquals_r` (no prepared variant in GEOS; exact BBox equality gate eliminates >99% of misses). |
| `ST_Distance` / `<->` | returns `std::nullopt` (SQL `NULL`) if either empty | `Point-Point -> std::hypot(x1-x2, y1-y2)` | Commutative: prepared A or B -> `GEOSPreparedDistance_r`; else `GEOSDistance_r`. |
| `ST_DWithin(a, b, d)` | `false` if either empty | Reject `NaN` or `d < 0` (`22023` for `NaN`; **`d < 0 -> false`** matching PostGIS!); if `BBoxMinDistSq(a, b) > d*d -> false`; `Point-Point -> hypot(dx, dy) <= d` | Commutative: prepared A or B -> `GEOSPreparedDistanceWithin_r`; else `GEOSDistanceWithin_r`. |
| `ST_DistanceSphere` | returns `std::nullopt` (SQL `NULL`) if either empty (after SRID + bounds check!) | `Point-Point -> HaversineMeters(x1, y1, x2, y2)` | If planar `EvalDistance == 0.0` (or `ST_Intersects` true) -> `0.0`; else `GEOSPreparedNearestPoints_r` (if prepared) or `GEOSNearestPoints_r` -> `HaversineMeters(p1, p2)`. |
| `ST_DWithinSphere(a, b, m)` | `false` if either empty (after SRID + bounds check!) | Reject `NaN` (`22023`); `m < 0 -> false`; conservative degree-BBox rejection (only when `max_abs_lat < 89.5` and no antimeridian wrap); `Point-Point -> HaversineMeters <= m` | Delegates to `EvalDistanceSphere <= m` (reusing prepared nearest points + intersection `0.0` shortcut). |
| `ST_Area` | `0.0` | `POINT`/`MULTIPOINT`/`LINESTRING`/`MULTILINESTRING`/`EMPTY` -> `0.0` | `GEOSArea_r` |
| `ST_Length` | `0.0` | `POINT`/`MULTIPOINT`/`POLYGON`/`MULTIPOLYGON`/`EMPTY` -> `0.0` | `EvalLength` (linear-only) |
| `ST_Perimeter` | `0.0` | `POINT`/`MULTIPOINT`/`LINESTRING`/`MULTILINESTRING`/`EMPTY` -> `0.0` | `EvalPerimeter` (areal-only) |
| `ST_Centroid` | `POINT EMPTY` with `g.srid` | Non-empty `POINT` -> return `g` verbatim in O(1)! | `EvalCentroidWkb` wrapped in `RSG1` preserving `g.srid` |

**Note on `ST_DWithin` / `ST_DWithinSphere` negative distance**: PostGIS returns `false` when `distance < 0` (and rejects `NaN` with `22023`; `+Inf` returns `true` for any two non-empty valid-SRID/bounds geometries!). Pinning this explicitly avoids any surprise vs PostGIS.
**Note on `ST_DWithinSphere` degree-BBox fast reject**: Check `BBoxOverlaps` first (if BBoxes overlap, don't reject). If `m == 0.0` and `!BBoxOverlaps`, wait — two geometries at `lon = -179.999` and `lon = +179.999` do NOT overlap in planar BBox, yet their spherical distance is ~220 meters! Therefore:
- For `ST_DWithinSphere` BBox fast reject: compute exact latitude gap `dy_deg = max(0.0, max(a.min_y - b.max_y, b.min_y - a.max_y))`; if `dy_deg * 110574.0 > m` -> **strictly guaranteed `false`** regardless of longitude or antimeridian! (Latitude-only conservative lower bound `110,574 m/deg` is 100% immune to antimeridian wrap AND poles!)
- For longitude gap: compute `dx_raw = max(0.0, max(a.min_x - b.max_x, b.min_x - a.max_x))`, wrap across antimeridian `dx_deg = min(dx_raw, max(0.0, 360.0 - max(a.max_x - b.min_x, b.max_x - a.min_x)))`, and reject only when `dx_deg * 111320.0 * cos(max_abs_lat) > m`! That handles the antimeridian (`±180°`) and poles with 100% mathematical soundness!

---

### 3.3 `ST_Extent(geometry) -> geometry` Aggregate Specification

Implemented in `src/function/builtins/geometry_agg.cpp` (registered via `RegisterGeometryBuiltins` or `RegisterAggGeometryBuiltins`):
- **State Struct (`StExtentState`, fixed-size POD, 48 bytes, `AggDynamicGrowthKind::NONE`)**:
  ```cpp
  struct StExtentState {
    double min_x;     // +inf initially
    double min_y;     // +inf initially
    double max_x;     // -inf initially
    double max_y;     // -inf initially
    int32_t srid;     // 0 until first non-zero SRID seen
    uint8_t has_val;  // 1 iff >= 1 non-NULL, non-EMPTY geometry accumulated
    uint8_t pad[3];
  };
  ```
- **Lifecycle Semantics**:
  - `Init`: `min_x = min_y = +inf`, `max_x = max_y = -inf`, `srid = 0`, `has_val = 0`.
  - `Update` / `UpdateBatch`:
    - Skip SQL `NULL`.
    - Read 40B `RSG1` header in O(1) (`geometry_codec::ReadHeader`).
    - **SRID check**: Even if a row is `EMPTY` with a non-zero SRID (e.g., `SRID=3857;POINT EMPTY`), check `CheckCompatibleSrid(state->srid, header.srid)` (`22023` on mixed non-zero SRIDs) and update `if (state->srid == 0 && header.srid != 0) state->srid = header.srid;`.
    - If `!header.is_empty()`: union `header.bbox` into `(min_x, min_y, max_x, max_y)` and set `has_val = 1`.
  - `Combine` / `CombineBatch`: check `CheckCompatibleSrid(dst->srid, src->srid)`; propagate non-zero `srid`; if `src->has_val`, union BBox and set `dst->has_val = 1`.
  - `Finalize`: if `!state->has_val`, return `Value::MakeNull(LogicalType::Geometry())`; else call `geometry_codec::EncodeEnvelope(min_x, min_y, max_x, max_y, srid)` and return `Value::MakeGeometry(...)`.
  - `Serialize` / `Deserialize`: append/read fixed 37 bytes (`4x double LE + int32 LE + uint8 has_val`) — 100% spill-safe for parallel `HashAgg` and `StreamAgg`!
  - `Destroy`: `nullptr` (trivially destructible).

---

### 3.4 Parser, Binder, ExpressionExecutor & Built-In Function Registration

1. **Parser & AST (`src/parser/ast.hpp`, `parse_expr.cpp`, `ast_format.cpp`)**:
   - Add `OVERLAPS` to `enum class ast::BinaryOp`.
   - In `parse_expr.cpp`: remove the special-case `if (op_name == "&&")` early rewrite to `array_overlap`; add `{"&&", ast::BinaryOp::OVERLAPS}` to `GetBinaryOpTable()`.
   - In `ast_format.cpp`: format `ast::BinaryOp::OVERLAPS` as `"&&"`.
2. **Binder (`src/binder/bind_expr_ops.cpp`)**:
   - Add `BinaryOpSymbol` / helper cases for `ast::BinaryOp::OVERLAPS` (`"&&"`).
   - Handle `ast::BinaryOp::OVERLAPS`:
     - If either side is `TypeId::ARRAY` (and the other is `ARRAY`, `SQL_NULL`, or string literal/param) -> bind `array_overlap(lhs, rhs)` via existing function binding path (preserving 100% backward compatibility with all existing array overlap tests!).
     - Else if either side is `TypeId::GEOMETRY` (and the other is `GEOMETRY`, `SQL_NULL`, or string literal/param) -> coerce string literal / `$n` param / `SQL_NULL` to `LogicalType::Geometry()` and bind `st_bbox_overlaps(lhs, rhs)`.
     - Else -> `SQLSTATE 42883` (`operator does not exist: <lhs> && <rhs>`).
   - Extend `ast::BinaryOp::VEC_L2_DIST` (`"<->"`):
     - If either side is `TypeId::GEOMETRY` (and neither side is `TypeId::VECTOR`) -> coerce string literal / `$n` param / `SQL_NULL` to `LogicalType::Geometry()` and bind `st_distance(lhs, rhs)`.
     - Else keep existing `VECTOR` -> `l2_distance(lhs, rhs)` path untouched (so `VECTOR <-> GEOMETRY` cleanly fails with `42883`).
3. **Expression State & FunctionContext (`src/execution/expr/expr_internal.hpp`, `expr_eval_nodes.cpp`, `src/function/function_context.hpp`)**:
   - Add `geometry_geos::PreparedGeometryCache prepared_geom_cache;` to `ExpressionState` (right next to `jsonpath_cache`).
   - Add `geometry_geos::PreparedGeometryCache* prepared_geom_cache = nullptr;` to `FunctionContext` (right next to `jsonpath_cache`).
   - In `expr_eval_nodes.cpp:1150` (`PhysicalScalarFuncExpr` evaluation): set `fctx.prepared_geom_cache = &state->prepared_geom_cache;`.
4. **Built-In Registration (`src/function/builtins/geometry_ops.cpp` & `geometry_agg.cpp`, `builtin_registration.hpp`, `function_registry.cpp`)**:
   - Keep `src/function/builtins/geometry.cpp` (Stage 1A, 738 LOC) clean and focused; place Stage 1B's 19 scalar predicates/distance/measurement functions in a new sibling TU `src/function/builtins/geometry_ops.cpp` (`RegisterGeometryOpsBuiltins`) and `ST_Extent` in `src/function/builtins/agg_geometry.cpp` (`RegisterAggGeometryBuiltins`), registered in `FunctionRegistry::Instance()`.
   - **All 19 Stage 1B scalar functions**:
     - `st_bbox_overlaps(geometry, geometry) -> boolean` (`explain_name = "&&"`, `is_strict = true`, `IMMUTABLE`)
     - `st_intersects`, `st_contains`, `st_within`, `st_covers`, `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`, `st_disjoint` (`(geometry, geometry) -> boolean`, `is_strict = true`, `IMMUTABLE`)
     - `st_distance(geometry, geometry) -> float8` (`is_strict = true`, `IMMUTABLE`)
     - `st_dwithin(geometry, geometry, float8) -> boolean` (`is_strict = true`, `IMMUTABLE`)
     - `st_distancesphere(geometry, geometry) -> float8` (`is_strict = true`, `IMMUTABLE`)
     - `st_dwithinsphere(geometry, geometry, float8) -> boolean` (`is_strict = true`, `IMMUTABLE`)
     - `st_area(geometry) -> float8`, `st_length(geometry) -> float8`, `st_perimeter(geometry) -> float8`, `st_centroid(geometry) -> geometry` (`is_strict = true`, `IMMUTABLE`)
   - **Vectorized Batch Evaluation Pattern**:
     - Binary predicates/distance functions inspect `arg_vecs[0].vector_type() == VectorType::CONSTANT` and `arg_vecs[1].vector_type() == VectorType::CONSTANT` directly in their vectorized `ScalarFuncEvalFn` (rather than stateless row-by-row `RunScalarRowLoop` without context!), obtaining `PreparedGeometryHandle` **once per chunk** from `ctx->prepared_geom_cache` before looping over `count` rows — giving zero per-row cache lookup overhead on constant operands!
     - `all_const == true` still emits a `VectorType::CONSTANT` result (matching `RunScalarRowLoop` contract).
   - **Argument Type Resolution**:
     - `geometry` parameters accept `GEOMETRY`, untyped string literals (`'POINT(1 2)'` coerced to `GEOMETRY`), `SQL_NULL`, and untyped `$n` parameters (hinted to `GEOMETRY`); reject plain `TEXT` columns with `42883` (exact same strictness as Stage 1A `geometry.cpp`).
     - Distance parameters (`d`, `meters`) accept any numeric type coerced to `FLOAT8` (matching Stage 1A `st_point`/`st_makeenvelope`).

---

## 4. Verification Strategy & What Is Left to the Builder

- **Unit Tests**:
  - `tests/unit/geometry_ops_test.cpp`: exhaustive OGC DE-9IM matrix across all 7 subtypes (holes, boundary touch vs interior contain, `ST_Covers` vs `ST_Contains` on polygon boundary point, `ST_Crosses` vs `ST_Overlaps`, `ST_Equals` vertex reordering), `EMPTY` & `NULL` propagation, mixed-SRID `22023`, `ST_Length` vs `ST_Perimeter` on polygons/lines/`GeometryCollection`, `ST_DistanceSphere` / `ST_DWithinSphere` across equator/poles/antimeridian (`±179.99°`) + non-point interior (`0.0`) + out-of-range/SRID-3857 `22023`, `PreparedGeometryCache` & `PreparedGeometryLruCache` parity against unprepared GEOS, and cross-thread migration safety (`PreparedGeometryHandle` created on Thread A, queried on Thread B, destroyed on Thread C!).
  - `tests/unit/parser_test.cpp` & `binder_planner_test.cpp`: `&&` dispatch for `ARRAY` vs `GEOMETRY` vs invalid types (`42883`), `<->` dispatch for `VECTOR` vs `GEOMETRY` vs `VECTOR <-> GEOMETRY` (`42883`), AST formatting round-trip for views/`CHECK`/`GENERATED` using `&&` and `<->`.
  - `tests/unit/function_registry_test.cpp`: updated scalar/aggregate count assertions.
- **Integration Tests**:
  - Extend `tests/integration/geometry_sql_test.cpp` (or add `tests/integration/geometry_ops_sql_test.cpp`): end-to-end SQL queries combining `WHERE` filters with constant polygons (`PreparedGeometry` hit across multi-chunk 10,000-row table), `ORDER BY geom <-> p LIMIT k` (with `NULL` and `EMPTY` `NULLS LAST`), `GROUP BY ... ST_Extent(geom)` including parallel `HashAgg` and spill, `ST_DWithinSphere` LBS queries, `GENERATED ALWAYS AS (ST_Area(poly)) STORED`, `ARRAY && ARRAY` non-regression, and `VECTOR <-> VECTOR` HNSW non-regression.
- **Left to the Builder**:
  - Internal helper decomposition inside `geometry_geos.cpp` and `geometry_ops.cpp` (keeping every TU clean and well under 1,500 LOC).
  - Exact `PreparedGeometryLruCache` internal container choice (`ankerl::unordered_dense::map` + `std::list` or intrusive ring).
  - Exact `ST_Extent` batch update loop implementation matching `agg_numeric.cpp` conventions.
