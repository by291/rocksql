# Spatial HTAP Engine (6-Stage Roadmap) — Long-Term Architecture Design Specification

**Date:** 2026-12-17
**Status:** Ready for User Approval (Builder Check Completed)
**Scope:** Full 6-Milestone (`1A`, `1B`, `2A`, `2B`, `3A`, `3B`) Long-Term Spatial Architecture for RockSQL's Dual-Engine HTAP Platform
**Target Location:** `docs/superpowers/specs/2026-12-17-spatial-htap-architecture-design.md`

---

## 1. Intent, Context & Positioning

RockSQL is a single-node, PostgreSQL-compatible, dual-engine HTAP database combining a RocksDB 5-CF ACID row store (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`, `cf_blob` TOAST) with native PAX columnar replicas (`src/columnar/`), an MVCC/SSI transaction manager, a cost-based optimizer, hierarchical memory governance (`RootMemoryPool`), and a unified asynchronous sidecar framework (`SidecarEngine`, `SidecarCoordinator`, `SidecarSyncDriver`, `SidecarResidency`, `SidecarScanHelper`). It already supports four multi-modal workloads: Documents (`JSONB` + inline `GIN` + `JSONPath` + `SQL/JSON`), Vectors (`VECTOR(d)` + `HNSW`), Full-Text (`BM25F` + `Jieba` + `Trigram`), and Graphs (`CSR/CSC`).

Adding native **Spatial HTAP** completes RockSQL's fifth multi-modal pillar. Rather than cloning the entire GIS tooling ecosystem of PostGIS (GDAL format drivers, PROJ reprojection registries, topology editors), RockSQL targets the **L2+ HTAP Sweet Spot**:
- **OLTP & Online LBS (where DuckDB is weak)**: First-class `GEOMETRY` with `TOAST` support, persistent disk-backed **Sidecar STR-Tree** spatial indexes (`USING gist`, alias `rtree`) with full MVCC/RYOW/SSI semantics, range/topological predicate pushdown, and **Best-First iterative filtered exact KNN** (`WHERE ... ORDER BY geom <-> pt LIMIT k`).
- **OLAP & Spatial Analytics (where PostGIS is slow)**: **PAX Columnar 32-byte BBox ZoneMap pruning** at RowGroup and Mini-Block granularity, **2D spatial grid histogram CBO**, and a **native parallel `SPATIAL_JOIN` physical operator** that builds an in-memory STR-Tree on the fly (zero prebuilt index required).
- **Zero Rework Across 6 Incremental Milestones**: This specification locks down all cross-stage binary formats, Protobuf schemas, compile-firewall boundaries, STR-Tree primitives, and execution contracts up front so Stages `1A` through `3B` can be planned and delivered independently without on-disk migrations or API rewrites.

### Goals
1. **Stage 1A — Geometry Type & Storage/Protocol Foundation**: Introduce `TypeId::GEOMETRY` with optional PostGIS typmod (`GEOMETRY(Point, 4326)`), O(1)-BBox binary storage envelope, `TOAST` integration, PG Wire / `COPY` / `PAX` pass-through, and WKT/WKB/GeoJSON constructors & formatters.
2. **Stage 1B — Hybrid Geometry Compute Kernel & `ST_*` Surface**: Isolate `GEOS` (`geos_c`) behind a strict `rocksql_common` compile firewall, pair it with a zero-allocation C++20 fast path (32B BBox short-circuit, Euclidean & WGS84 spherical point distances) and `GEOSPreparedGeometry` constant-operand caching, and deliver all core topological predicates, distance functions, `<->`/`&&` operators, measurements, and spatial aggregates. Stage 1B serves as the exact SeqScan oracle for all subsequent optimizations.
3. **Stage 2A — Reusable Flat STR-Tree Kernel & Sidecar Spatial Index Engine**: Implement a cache-friendly, flat-array **STR-Tree** (bulk load, BBox window query, incremental Best-First KNN cursor) and integrate `SidecarKind::SPATIAL_INDEX` / `IndexAccessMethod::GIST` (`USING gist`, alias `rtree`) across `src/spatial_index/`, Catalog, DDL online backfill, `RootMemoryPool::SPATIAL_INDEX`, `SidecarResidency`, `VACUUM` compaction, crash recovery, and `pg_catalog` observability.
4. **Stage 2B — Spatial Index Scan, Filtered Iterative KNN & Optimizer Pushdown**: Deliver `PhysicalSpatialIndexScan` (reusing `SidecarScanHelper`) for both predicate scans (`&&`, `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_DWithin`, `ST_DWithinSphere`) and exact filtered KNN (`ORDER BY geom <-> q LIMIT k [OFFSET o]` with nullable `NULLS LAST` parity), plus `physical_spatial_candidates.cpp` and `EXPLAIN (ANALYZE, BUFFERS)` telemetry.
5. **Stage 3A — Spatial CBO & PAX Columnar Spatial ZoneMaps**: Collect global extent + compact 2D grid density histograms in `ANALYZE` (`ColumnStatsPb`), wire spatial selectivity into `SelectivityEstimator`/`CostModel`, and persist 32B spatial BBox ZoneMaps in PAX RowGroups & Mini-Blocks for index-free columnar pruning.
6. **Stage 3B — Native Parallel `SPATIAL_JOIN` Physical Operator**: Recognize spatial join predicates in the optimizer and execute parallel morsel-driven Build/Probe spatial joins by reusing Stage 2A's flat STR-Tree kernel + Stage 1B's `PreparedGeometry` cache under `RootMemoryPool::OLAP_SPILLABLE` for `INNER`, `LEFT`, `SEMI`, and `ANTI` joins.

### Non-Goals (Explicitly Deferred)
- **GDAL format drivers** (Shapefile, GeoPackage, GeoTIFF): out of scope; WKT, WKB, EWKB hex, and GeoJSON (reusing `simdjson` + `COPY`) cover SQL/API interchange cleanly.
- **PROJ coordinate reprojection (`ST_Transform`, 7000+ EPSG database)**: deferred; SRID is stored in the type/value envelope and validated on cross-SRID binary predicates (`SQLSTATE 22023` when both operands have non-zero differing SRIDs), while built-in WGS84 Haversine/ellipsoidal functions (`ST_DistanceSphere`, `ST_DWithinSphere`) handle lat/lon meter queries with zero PROJ dependency.
- **Separate `GEOGRAPHY` SQL type**: deferred; `TypeId::GEOMETRY` + SRID `4326` + spherical functions (`ST_DistanceSphere`, `ST_DWithinSphere`) cover LBS needs cleanly.
- **3D/M coordinates (`Z`/`M`), curved geometries (`CIRCULARSTRING`, `CURVEPOLYGON`), and topological editors (`ST_Buffer`, `ST_Union`, `ST_Intersection`, `ST_Simplify`, `ST_Voronoi`)**: 2D OGC Simple Features (`Point`, `LineString`, `Polygon`, `MultiPoint`, `MultiLineString`, `MultiPolygon`, `GeometryCollection`) are in scope; GEOS makes adding `ST_Buffer`/`ST_Union` trivial later without format changes (binary header reserves Z/M flag bits).
- **Expression / Partial spatial indexes directly on `USING gist`**: consistent with `HNSW`/`BM25`/`TRIGRAM`/`GRAPH`, Sidecar AMs index base columns; users index computed geometries (e.g., `ST_MakePoint(lon, lat)`) via existing `GENERATED ALWAYS AS (...) STORED` columns.
- **Multi-column GiST indexes or non-geometry GiST opclasses** (`int4range`, `tsvector`, etc.): `max_key_columns = 1` on `GEOMETRY` columns; `SpatialIndexSpec` reserves an opclass enum for future extension.

### Anti-Goals (Hard Invariants)
- **Zero compile-firewall regressions** (`python3 scripts/check_layer_deps.py` must pass with 0 errors and 0 SCCs):
  - `<geos_c.h>` MUST NEVER appear in any `.hpp` file under `src/`. It is strictly `PRIVATE` to `rocksql_common` and restricted to an explicit allowlist (`src/common/types/geometry_geos.cpp` only).
  - `src/catalog/` MUST keep zero upward includes; `SpatialIndexSpec` lives strictly in `src/catalog/index_am.hpp` (Rule 3f), never in `catalog_types.hpp`.
  - `src/spatial_index/` follows the exact isolation rules of `src/vector_index/` and `src/text_index/` (linked in `rocksql_execution`; zero `parser/`, `binder/`, `function/`, `optimizer/`, or `<rocksdb/...>` includes).
  - Zero `dynamic_cast<...>`, zero `phase*` test filenames, zero `geos` C++ internal headers (`<geos/...>` — C API `geos_c.h` only for ABI stability).
- **Zero silent wrong results or MVCC/SSI violations**:
  - Every spatial index scan and `SPATIAL_JOIN` MUST produce results **100% semantically identical** to `SeqScan` (exact Refine recheck, RYOW overlay, `SERIALIZABLE` SSI prefix lock, `NULLS LAST` parity on KNN, historical `TRUNCATE` generation fallback, and timeout/eviction fallback).
  - Cross-SRID mismatch MUST fail fast rather than silently mixing incompatible coordinate systems.
- **Zero breaking on-disk or `sizeof(LogicalType)` regressions**:
  - `sizeof(LogicalType)` MUST stay **24 bytes** (typmod uses `ExtraTypeInfoKind::GEOMETRY`).
  - All new Protobuf fields in `catalog.proto` and `columnar.proto` use strictly fresh tag numbers with backward-compatible proto3 defaults.

---

## 2. Architectural Approaches & Key Decisions

### Decision 1: Persistent Spatial Index Architecture — Sidecar STR-Tree vs. Inline `cf_index` Grid
- **Option A — Dedicated Async Sidecar STR-Tree (`SidecarKind::SPATIAL_INDEX`, `src/spatial_index/`) [Selected]**:
  - Immutable disk-backed flat-array **STR-Tree** segments (`.rtree` + atomic manifest) paired with an in-memory multi-version `SpatialDeltaStore`, driven by RockSQL's existing `SidecarSyncDriver`, `SidecarResidency`, `SidecarEngine`, `SidecarCoordinator`, and `SidecarScanHelper`.
  - **Why chosen**:
    1. **Native exact KNN**: Best-First min-heap traversal over R-Tree MBRs supports unbounded and filtered `ORDER BY geom <-> pt LIMIT k` in $O(\log N + k)$ with zero expanding-ring heuristics.
    2. **Zero polygon write amplification**: Every row produces exactly 1 MBR entry regardless of polygon area (no multi-cell tiling or deduplication overhead).
    3. **Direct HTAP code reuse**: The flat-array STR-Tree core (`src/common/types/str_tree.{hpp,cpp}`) serves **both** Stage 2A's persistent OLTP index and Stage 3B's ephemeral OLAP `SPATIAL_JOIN` build side.
    4. **Unified resource & lifecycle governance**: Plugs directly into `RootMemoryPool::SPATIAL_INDEX`, LRU eviction + single-flight cold reload, online non-blocking `CREATE INDEX` backfill, and `DeferredDropQueue`.
  - **Trade-offs accepted**: Bounded async `ChangeStream` catch-up (`spatial.catchup_timeout_ms`, default `200 ms`, transparent fallback to exact scan); base-column indexing (computed geometries use existing `GENERATED STORED` columns).
- **Option B — Inline RocksDB `cf_index` Multi-Resolution Hilbert/S2 Grid (Rejected)**:
  - Synchronous ACID/SSI and native expression/partial indexes, but suffers multi-cell write amplification and deduplication on wide polygons, poor global KNN performance (expanding cell rings), and still requires building a separate STR-Tree for Stage 3B `SPATIAL_JOIN`.
- **Option C — Dual-Engine Hybrid (Inline Point Grid + Sidecar Polygon R-Tree) (Rejected)**:
  - Doubles storage/recovery/optimizer complexity with no compelling benefit over a single flat STR-Tree that already handles points at tens of millions of rows in compact memory.

### Decision 2: Geometry Compute Kernel — Hybrid C++20 Fast Path + `GEOS` (`geos_c`) [Selected]
- **Selected**: Pure C++20 fast path for O(1) BBox rejection, `Point-Point` Euclidean & WGS84 spherical math, WKB parsing/envelope extraction, and flat STR-Tree; delegate complex topological predicates (`Polygon`/`LineString`/`Multi*`), WKT parsing/formatting, and `GEOSPreparedGeometry` caching to `geos_c` (vcpkg `geos`) behind `src/common/types/geometry_geos.cpp`.
- **Why over `Boost.Geometry`**: Zero Boost transitive dependency explosion (40+ vcpkg ports), zero $O(K^2)$ `std::variant` template compile-time blowup, 100% PostGIS/DuckDB OGC DE-9IM parity, and native `GEOSPreparedGeometry` (10x–100x speedup on repeated polygon probes in `WHERE` and `SPATIAL_JOIN`).
- **License Note**: `GEOS` is LGPL-2.1. RockSQL links `GEOS::geos_c` via vcpkg (dynamic linking when distributing non-LGPL binaries satisfies LGPL-2.1 cleanly; our compile firewall also isolates `geos_c` to a single `.cpp` TU).

### Decision 3: SQL Type System & Access Method Surface [Selected]
- **Type**: `GEOMETRY` with optional PostGIS typmod `GEOMETRY(Subtype, SRID)` (e.g., `GEOMETRY(Point, 4326)`, `GEOMETRY(Polygon)`, `GEOMETRY(Geometry, 4326)`). Bare `GEOMETRY` means unconstrained subtype (`ANY = 0`) and `SRID = 0`.
- **Access Method**: Canonical SQL name `USING gist` (`IndexAccessMethod::GIST`, PostgreSQL canonical `pg_am.oid = 783`), with parser/binder accepting `USING rtree` as a case-insensitive alias that normalizes to `IndexAccessMethod::GIST` (rendered as `USING gist` in `pg_get_indexdef`, matching PostgreSQL/PostGIS).

### Decision 4: 6-Milestone Phased Delivery (`1A → 1B → 2A → 2B → 3A → 3B`)
Each milestone delivers an independently testable, production-safe vertical slice while locking down cross-stage formats in this spec so no milestone invalidates an earlier one.

---

## 3. Shared Cross-Stage Contracts (Locked Up Front)

These contracts span all 6 milestones and MUST remain stable from Stage 1A onward.

### 3.1 `GEOMETRY` Binary Envelope Format (`RSG1`)

Stored as `IsVarLenBytes()` payload in `Value` / `RowCodec` / `TOAST` (`cf_blob`) / `PAX`:

```text
Offset  Size  Field           Description
------  ----  --------------  --------------------------------------------------
0       1     version_flags   bits 0..3 = format_version (1)
                              bit  4    = is_empty (1 iff EMPTY geometry; bbox unused)
                              bit  5    = has_srid (1 iff srid != 0)
                              bit  6    = has_z (reserved, 0 in v1)
                              bit  7    = has_m (reserved, 0 in v1)
1       1     geom_subtype    1=Point, 2=LineString, 3=Polygon, 4=MultiPoint,
                              5=MultiLineString, 6=MultiPolygon, 7=GeometryCollection
2       2     reserved        0x0000 (little-endian alignment pad)
4       4     srid            int32 little-endian (0 = unspecified, e.g., 4326)
8       32    bbox            4 x IEEE-754 float64 LE: [min_x, min_y, max_x, max_y]
                              (for EMPTY geometry: +inf, +inf, -inf, -inf)
40      N     wkb_bytes       Canonical ISO/OGC 2D Little-Endian WKB (no EWKB SRID flag)
```

**Why this envelope is critical across all 6 stages:**
- **Fixed 40-byte header (`kGeomHeaderBytes = 40`)**: Reading `subtype`, `srid`, `is_empty`, or `BBox` is an **O(1) zero-allocation `memcpy`** — no WKB parsing and no GEOS call!
- **Point fast path**: A non-empty 2D `POINT(x, y)` has `bbox.min_x == bbox.max_x == x` and `bbox.min_y == bbox.max_y == y`, so `ST_X`, `ST_Y`, `ST_Distance(p1, p2)`, `ST_DistanceSphere(p1, p2)`, and `<->` read directly from bytes `8..23` without even touching `wkb_bytes`!
- **TOAST optimization (zero-detoast BBox future hook / fast decode)**: Large polygons automatically spill to `cf_blob` via existing `TOAST` (`>= 2 KB` threshold), while small geometries (e.g., 2D Point = `40 + 21 = 61 bytes`) stay inline.
- **Canonical binary equality & ordering**:
  - `IsHashable() == true`, `IsOrderable() == true` (matching `VECTOR`/`BYTEA` so `GROUP BY`, `DISTINCT`, `UNION`, `ORDER BY`, `HashJoin` work cleanly).
  - Equality (`=`) and `KeyCodec` compare `(srid, wkb_bytes)` canonically (identical to PostGIS 3.x binary `=` semantics; topological equality uses `ST_Equals(a, b)`).

### 3.2 `LogicalType` & Typmod Representation (`src/common/types/type.hpp`)

- Add `TypeId::GEOMETRY` to `enum class TypeId` (after `JSONPATH`).
- Register PG OIDs on `LogicalType`:
  - `kGeometryPgOid = 6010` (`geometry`), `kGeometryArrayPgOid = 6011` (`_geometry`) — registered in `pg_catalog.pg_type` alongside `vector` (`6000`).
- Add `ExtraTypeInfoKind::GEOMETRY = 3` and `GeometryTypeInfo`:
  ```cpp
  enum class GeometrySubtype : uint8_t {
    ANY = 0,
    POINT = 1,
    LINESTRING = 2,
    POLYGON = 3,
    MULTIPOINT = 4,
    MULTILINESTRING = 5,
    MULTIPOLYGON = 6,
    GEOMETRYCOLLECTION = 7,
  };

  struct GeometryTypeInfo final : ExtraTypeInfo {
    GeometrySubtype subtype = GeometrySubtype::ANY;
    int32_t srid = 0;  // 0 = unconstrained
  };
  ```
  - When both `subtype == ANY` and `srid == 0`, `extra_info == nullptr` (zero heap allocation for bare `GEOMETRY`).
  - `sizeof(LogicalType)` remains strictly **24 bytes**.
  - **Assignment coercion (`IsAssignmentCoercible`)**: Any `GEOMETRY` expression is assignment-coercible to any `GEOMETRY(subtype, srid)` target column, with a runtime typmod enforcement check on `INSERT`/`UPDATE`/`COPY`/`CAST` raising `SQLSTATE 22023` (`invalid_parameter_value`) if `target.subtype != ANY && actual.subtype != target.subtype` (note: `EMPTY` geometries of matching subtype are allowed) or `target.srid != 0 && actual.srid != target.srid`.
  - **`CommonSuperType(GEOMETRY(s1, r1), GEOMETRY(s2, r2))`**: Keeps matching `subtype`/`srid`, widens differing constraints to `ANY`/`0`.

### 3.3 Protobuf Schema Evolution (Zero Migration)

All additions use strictly unused tags:
1. **`src/catalog/proto/catalog.proto`**:
   - `LogicalTypePb`:
     - `uint32 geom_subtype = 9;` (`0 = ANY`, `1..7` matching `GeometrySubtype`)
     - `int32 geom_srid = 10;` (`0 = unconstrained`)
   - `IndexAccessMethodPb`:
     - `INDEX_ACCESS_METHOD_GIST = 6;`
   - `SpatialIndexSpecPb`:
     ```protobuf
     message SpatialIndexSpecPb {
       uint32 opclass = 1;       // 0 = GIST_GEOMETRY_OPS_2D
       uint32 node_capacity = 2; // STR-Tree leaf/internal fanout (default 16, range 4..64)
       uint64 artifact_id = 3;
     }
     ```
   - `IndexCatalogEntryPb`:
     - `SpatialIndexSpecPb spatial_spec = 19;`
   - `SpatialColumnStatsPb` & `ColumnStatsPb`:
     ```protobuf
     message SpatialColumnStatsPb {
       uint64 sampled_non_empty = 1;
       double extent_min_x = 2;
       double extent_min_y = 3;
       double extent_max_x = 4;
       double extent_max_y = 5;
       uint32 grid_nx = 6;              // e.g., 16
       uint32 grid_ny = 7;              // e.g., 16
       repeated float cell_counts = 8;  // length = grid_nx * grid_ny (fractional overlap counts)
       double avg_bbox_width = 9;
       double avg_bbox_height = 10;
     }
     ```
     - On `ColumnStatsPb`: `SpatialColumnStatsPb spatial_stats = 10;`
   - `DeferredDropEntryPb`:
     - `repeated uint64 spatial_artifact_ids = 8;`
2. **`src/columnar/proto/columnar.proto`**:
   - `ColumnZoneMapPb`:
     - `bool has_spatial_bbox = 6;`
     - `double spatial_min_x = 7;`
     - `double spatial_min_y = 8;`
     - `double spatial_max_x = 9;`
     - `double spatial_max_y = 10;`
     - `int32 spatial_uniform_srid = 11;` (`>= 0`: all non-NULL rows in RowGroup have SRID `0` or this single non-zero SRID; `-1`: mixed non-zero SRIDs)
   - `MiniBlockMetaPb` (4K-row spatial pruning):
     - `bool has_spatial_bbox = 9;`
     - `double spatial_min_x = 10;`
     - `double spatial_min_y = 11;`
     - `double spatial_max_x = 12;`
     - `double spatial_max_y = 13;`
     - `int32 spatial_uniform_srid = 14;` (same encoding as `ColumnZoneMapPb`)

### 3.4 Compile-Firewall & Module Placement (`scripts/check_layer_deps.py`)

```text
vcpkg: geos (GEOS::geos_c)
  └── PRIVATE link in rocksql_common
        └── ONLY src/common/types/geometry_geos.cpp may #include <geos_c.h>
              (enforced by GEOS_CPP_ALLOWLIST in scripts/check_layer_deps.py)

src/common/types/
  ├── geometry_types.hpp       (POD BBox2D, GeometrySubtype, header constants; zero GEOS)
  ├── geometry_codec.{hpp,cpp} (RSG1 envelope, O(1) BBox/Point fast path, WKB, GeoJSON via simdjson)
  ├── geometry_geos.{hpp,cpp}  (Opaque PreparedGeometryHandle, thread_local GEOSContextHandle_t,
  │                             WKT parse/format, DE-9IM predicates, exact distance/area/length)
  ├── geometry_ops.{hpp,cpp}   (Unified Fast-Path + GEOS dispatcher, SRID guard, WGS84 Sphere math)
  └── str_tree.{hpp,cpp}       (Pure C++20 flat-array STR-Tree: bulk build, BBox query,
                                incremental Best-First KNN cursor, binary serialize/deserialize)

src/spatial_index/             (NEW domain module in rocksql_execution, parallel to vector_index/)
  ├── spatial_delta_store.{hpp,cpp}   (MVCC per-PK versioned BBox delta + tombstone set)
  ├── spatial_segment.{hpp,cpp}       (Immutable .rtree file format: Header + FlatStrTree + PK table + XXH3)
  ├── spatial_index.{hpp,cpp}         (Per-index runtime state, SnapshotForSearch, WaitForVisibleTs, Compact)
  └── spatial_index_manager.{hpp,cpp} (SidecarEngine impl, SidecarSyncDriver, SidecarResidency, recovery)
```

**Why `str_tree.{hpp,cpp}` lives in `src/common/types/` (`rocksql_common`)**:
- Both `src/spatial_index/` (Stage 2A persistent R-Tree) and `src/execution/operators/spatial_join.*` (Stage 3B dynamic Build-side R-Tree) depend on `rocksql_common` without introducing any dependency from `execution` join operators into `spatial_index/` or duplicating R-Tree algorithms!

---

## 4. Detailed Milestone Design (`Stage 1A` through `Stage 3B`)

### Stage 1A — `GEOMETRY` Type & Storage/Protocol Foundation

- **Build & Firewall**:
  - Add `"geos"` to `vcpkg.json`; `find_package(geos CONFIG REQUIRED)` in `CMakeLists.txt`; link `GEOS::geos_c` as `PRIVATE` on `rocksql_common`.
  - Add `GEOS_CPP_ALLOWLIST = {"common/types/geometry_geos.cpp"}` and zero-`.hpp` `<geos_c.h>` check in `scripts/check_layer_deps.py`.
- **Type System, Storage, Wire & COPY**:
  - Implement `TypeId::GEOMETRY`, `GeometryTypeInfo`, `IsVarLenBytes()` inclusion, `DefaultTypeWidthBytes() = 64`, `CommonSuperType`, `IsAssignmentCoercible`.
  - **PG Wire Text Format**: Output canonical **PostGIS-compatible EWKB Hex** (uppercase hex string) on PG wire text format (`format = 0`), and accept **WKT**, **EWKT (`SRID=4326;POINT(1 2)`)**, and **EWKB Hex** on text input / `'POINT(1 2)'::geometry` cast! *(Matching PostGIS `geometry_in`/`geometry_out` so `psql`, `psycopg3`, and GIS clients work seamlessly.)*
  - Wire through `Value`, `Vector`, `RowCodec`, `TOAST` (add `TypeId::GEOMETRY` to `IsToastEligibleType` in `toast_codec.hpp`), `KeyCodec` (`EncodeValueAsc/Desc` on canonical `(srid, wkb)`), `CompositeCodec` (enables `GEOMETRY[]` and `STRUCT` fields), `Catalog` (`catalog.proto` + `pg_catalog.pg_type`), `Parser` (`GEOMETRY` & `GEOMETRY(Point, 4326)` in `parse_type`), `Binder` (typmod validation & implicit `TEXT -> GEOMETRY` literal coercion), `COPY` (TEXT/CSV/JSONL), and `PAX` plain column pass-through.
- **Stage 1A Built-in Functions (`src/function/builtins/spatial.cpp`)**:
  - Constructors & I/O: `st_geomfromtext(text [, int4])`, `st_geomfromewkt(text)`, `st_geomfromwkb(bytea [, int4])`, `st_geomfromgeojson(text|jsonb)`, `st_astext(geometry)`, `st_asewkt(geometry)`, `st_asbinary(geometry)`, `st_asgeojson(geometry)`, `st_point(float8, float8 [, int4])`, `st_makepoint(float8, float8)`, `st_makeenvelope(float8, float8, float8, float8 [, int4])`.
  - Metadata & Accessors: `st_srid(geometry)`, `st_setsrid(geometry, int4)`, `st_geometrytype(geometry)`, `st_isempty(geometry)`, `st_isvalid(geometry)`, `st_x(geometry)`, `st_y(geometry)`, `st_xmin/st_ymin/st_xmax/st_ymax(geometry)`, `st_envelope(geometry)`, `st_npoints(geometry)`.
- **Verification**: Unit tests for RSG1 codec/WKT/WKB/GeoJSON round-trips, typmod enforcement (`22023`), TOAST externalization of >10 KB polygons, `ARRAY<GEOMETRY>`, `COPY` round-trip, PG wire `psql` test, and `check_layer_deps.py`.

---

### Stage 1B — Hybrid Geometry Compute Kernel & `ST_*` Predicates / Operators

- **Hybrid Execution Engine (`src/common/types/geometry_geos.{hpp,cpp}` & `geometry_ops.{hpp,cpp}`)**:
  - **SRID Guard**: For any binary spatial function/operator `(g1, g2)` (including `&&` and `<->`), if `g1.srid != 0 && g2.srid != 0 && g1.srid != g2.srid`, raise `SQLSTATE 22023` (`"Operation on mixed SRID geometries"`).
  - **`EMPTY` Geometry Semantics (PostGIS-aligned, Architect Call)**:
    - `ST_Distance(g1, g2)`, `g1 <-> g2`, and `ST_DistanceSphere(g1, g2)` return SQL **`NULL`** whenever either non-NULL operand is `EMPTY` (matching PostGIS).
    - Topological intersection/containment/proximity predicates (`&&`, `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`, `ST_Touches`, `ST_Crosses`, `ST_Overlaps`, `ST_DWithin`, `ST_DWithinSphere`) return `FALSE` if either operand is `EMPTY` (`ST_Disjoint` returns `TRUE`; `ST_Equals(EMPTY, EMPTY)` returns `TRUE`).
  - **Spherical Function Semantics (`ST_DistanceSphere` / `ST_DWithinSphere`, Architect Call)**:
    - **SRID & coordinate validation**: Require both operands to have `SRID in {0, 4326}` (rejecting projected SRIDs such as `3857` with `SQLSTATE 22023`) and all coordinates within valid geographic bounds (`|lon| <= 180.0`, `|lat| <= 90.0`; rejecting out-of-range coordinates with `SQLSTATE 22023`).
    - **Non-point geometries**: Fast path for `Point-Point` via WGS84 Haversine (`R = 6371008.8 m`); for any non-point operand, check intersection (`GEOSDistance_r == 0.0` -> `0.0` meters immediately, so a point inside a polygon has distance `0`), otherwise compute `GEOSNearestPoints_r` and apply WGS84 Haversine to the closest point pair (matching PostGIS 2.2+ behavior).
  - **Zero-Allocation Fast Path**:
    - `BBoxOverlaps(a, b)` checked first for all intersection/containment predicates (`ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`, `ST_Touches`, `ST_Crosses`, `ST_Overlaps`, `ST_Equals`) -> instant `false` on disjoint BBoxes without touching GEOS.
    - `Point vs Point`: direct Euclidean `hypot(dx, dy)` and WGS84 Haversine (`R = 6371008.8 m`) in pure C++20.
    - `Point vs BBox` (envelope): pure C++20 check.
  - **Thread-Local GEOS Context**: Each thread lazily initializes `GEOSContextHandle_t` (`GEOS_init_r()`) via an RAII `thread_local` wrapper that cleans up on thread exit (`GEOS_finish_r()`), with custom error/notice handlers routing GEOS errors to `Status::InvalidArgument` (zero process aborts or stdout spam).
  - **`PreparedGeometry` Constant-Operand Cache**:
    - Introduce an opaque `PreparedGeometryHandle` (owning `GEOSGeometry*` + `GEOSPreparedGeometry*` + its creating `GEOSContextHandle_t` guard or thread-local cache keyed by `(content_hash, byte_len)` / per-`ExpressionExecutor` worker-local state so it is 100% thread-safe across morsel workers!).
    - **Thread-safety invariant**: Because a `GEOSPreparedGeometry*` is tied to its `GEOSContextHandle_t` and MUST NOT be shared unsynchronized across threads, each `ExpressionExecutor` instance (already thread-local per pipeline task) caches a `PreparedGeometryHandle` when one argument of `ST_Intersects`/`ST_Contains`/`ST_Within`/`ST_Covers`/`ST_CoveredBy`/`ST_Touches`/`ST_Crosses`/`ST_Overlaps`/`ST_Disjoint` is a constant or query-invariant parameter (`$1`).
- **SQL Operators & Functions**:
  - **Binary Operators (`src/common/base/expr_enums.hpp`, Parser, Binder)**:
    - `&&` (`BinaryOp::SPATIAL_OVERLAPS_BBOX` — disambiguated from `ARRAY && ARRAY` by operand type `GEOMETRY` in Binder): fast 2D BBox intersection test (matches PostGIS `&&`).
    - `<->` (`BinaryOp::SPATIAL_DISTANCE` — disambiguated from `VECTOR <-> VECTOR` by operand type `GEOMETRY` in Binder): 2D Euclidean distance between geometries (exact distance, matching PostGIS 2.2+ `<->` on non-index / Refine evaluation).
  - **Topological Predicates** (all `IMMUTABLE`): `st_intersects`, `st_contains`, `st_within`, `st_covers`, `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`, `st_disjoint`.
  - **Distance & Proximity**: `st_distance`, `st_dwithin(g1, g2, dist)`, `st_distancesphere(g1, g2)` (WGS84 meters per spherical semantics above), `st_dwithinsphere(g1, g2, meters)`.
  - **Measurements & Aggregates**: `st_area`, `st_length`, `st_perimeter`, `st_centroid`; aggregate `st_extent(geometry) -> geometry` (bounding box polygon of all non-empty inputs, spill-safe fixed 32B state!).
- **Verification**: Comprehensive unit + SQL integration tests covering OGC DE-9IM edge cases (holes, boundary touch vs interior contain, empty geometries, NULL propagation, mixed-SRID errors, `PreparedGeometry` parity against uncached GEOS, multi-threaded morsel safety under TSAN/ASAN).

---

### Stage 2A — Reusable Flat STR-Tree Kernel & Sidecar Spatial Index Engine

#### 2A.1 Reusable Flat-Array STR-Tree (`src/common/types/str_tree.{hpp,cpp}`)
A cache-friendly, pointer-free Sort-Tile-Recursive R-Tree designed for **both** disk-backed `.rtree` segments (Stage 2A) and ephemeral in-memory `SPATIAL_JOIN` build tables (Stage 3B):

```cpp
struct StrTreeNode {          // 40 bytes, tightly packed
  double min_x, min_y, max_x, max_y;  // 32B MBR
  uint32_t child_offset;              // Index into nodes_ (internal) or items_ (leaf)
  uint32_t child_count_and_leaf;      // bit 31 = is_leaf; bits 0..30 = count
};

struct StrTreeItem {          // 40 bytes
  double min_x, min_y, max_x, max_y;  // 32B item MBR
  uint64_t payload_id;                // Dense doc/row ID (index into PK table or Build row idx)
};
```
- **Bulk Load (`StrTree::Build(items, node_capacity = 16)`)**: Standard Leutenegger Sort-Tile-Recursive algorithm ($O(N \log N)$): sort by X-centroid into $\lceil \sqrt{\lceil N/M \rceil} \rceil$ vertical slices, sort each slice by Y-centroid, group into leaves of size $M$, recursively pack upper levels up to root. Produces contiguous `std::vector<StrTreeNode>` + `std::vector<StrTreeItem>` with zero heap pointers per node!
- **BBox Window Query (`QueryBBox(query_bbox, callback)`)**: Iterative explicit small stack (zero recursion overflow) emitting matching `payload_id`s.
- **Best-First Incremental KNN Cursor (`StrTreeKnnCursor`)**:
  - Min-heap keyed by `MinDistSq(query_bbox, node_or_item_mbr)` (exact lower bound on Euclidean distance!).
  - Supports **stateful `Next(&out_payload_id, &out_min_dist)`** so Stage 2B can pull candidates lazily in batches (for filtered KNN with residual `WHERE` predicates!) without restarting the search.
  - For spherical KNN (`<->` is Euclidean in Stage 2B; spherical `ST_DWithinSphere` uses radius-expanded lat/lon BBox), Euclidean `MinDistSq` is an exact admissible heuristic: once the heap's top `node_min_dist >= k-th exact confirmed distance`, termination is **mathematically exact**.

#### 2A.2 Sidecar Engine & Catalog Integration (`src/spatial_index/`)
- **Catalog & DDL**:
  - `SidecarKind::SPATIAL_INDEX = 4` (`kSidecarKindCount = 5`, added to `kSecondaryIndexSidecarKinds`).
  - `IndexAccessMethod::GIST = 6`, `kIndexAmOidGist = 783`, `sql_name = "gist"`, `display_name = "GiST"`.
  - `ParseIndexAccessMethod`: maps `"gist"` AND `"rtree"` to `IndexAccessMethod::GIST`.
  - `SpatialIndexSpec` in `src/catalog/index_am.hpp`: `SpatialOpClassKind opclass` (`GIST_GEOMETRY_OPS_2D = 0`), `uint16_t node_capacity = 16` (`WITH (node_capacity = 16)`, valid `4..64`).
  - `BindCreateIndex`: validates single column (`min_key_columns = 1, max_key_columns = 1`), column type `TypeId::GEOMETRY`, rejects `UNIQUE`, `ASC/DESC`, expression keys, and partial `WHERE` (matching `HNSW`/`BM25`/`TRIGRAM` sidecar rules; suggests `GENERATED STORED` column in diagnostic message).
  - `MemoryPoolKind::SPATIAL_INDEX = 11` in `RootMemoryPool` (budget + CLI/GUC `--spatial-index-memory-limit` / `spatial.memory_limit`, default e.g. 12.5% of total budget alongside `VECTOR_INDEX`/`TEXT_INDEX`).
  - GUCs in `guc_registry.cpp`: `spatial.catchup_timeout_ms` (default `200`), `spatial.enable_indexscan` (default `on`), `spatial.knn_batch_size` (default `64`).
- **On-Disk Artifact Format (`<data_dir>/spatial_index/si_<artifact_id>/`)**:
  - `tree_<gen>.rtree`: `[Header 80B: magic "RSRT" | version=1 | node_capacity | node_count | item_count | empty_count | uniform_srid (int32, -1=mixed) | extent_bbox (32B: min_x, min_y, max_x, max_y) | pk_blob_bytes] + [StrTreeNode[]] + [StrTreeItem[]] + [pk_offsets: uint32[item_count+1]] + [pk_bytes] + [Trailer 16B: XXH3-64 checksum | magic "RSRT"]`.
  - `manifest.bin`: atomic write via `atomic_file.*` (`applied_ts`, `active_gen`, `item_count`, `empty_count`, `tree_filename`).
- **Multi-Version Delta & Compaction (`SpatialDeltaStore` + `SpatialIndex`)**:
  - Mirrors `VectorIndex` / `VectorDeltaStore` (`src/vector_index/`):
    - Immutable `std::shared_ptr<const SpatialSegment>` swapped atomically on checkpoint.
    - `SpatialDeltaStore`: per-PK version chain of `{commit_ts, op (PUT | EMPTY_VAL | NULL_VAL | DELETE), int32_t srid, BBox2D}` — storing only the **32-byte BBox + 4-byte SRID** (never the full polygon!) keeps memory footprint tiny (~88 bytes/row) while giving exact `SeqScan` parity for both `EMPTY` geometry tracking and mixed-SRID fault detection (Architect Call).
    - `SnapshotForSearch(read_ts)` captures `{segment, visible_delta_entries, superseded_pks, has_empty_rows, snapshot_uniform_srid, snapshot_extent_bbox}` lock-free.
    - `CompactAndCheckpoint(safe_gc_ts)` rebuilds a fresh flat STR-Tree off-lock, recomputes exact `empty_count`, `uniform_srid`, and `extent_bbox`, writes `tree_<gen+1>.rtree` + atomic `manifest.bin`, prunes versions `<= compact_ts`, and deletes obsolete `.rtree` files.
- **Lifecycle & Observability**:
  - `SpatialIndexManager` implements `SidecarEngine`, registered in `SidecarCoordinator` (5th manager).
  - Supports online non-blocking `CREATE INDEX ... USING gist|rtree` via `PrebuiltSidecarBackfill`, `ALTER TABLE` / `TRUNCATE` / `DROP` via `SidecarDdlOp` + `DeferredDropQueue`, `SidecarResidency` LRU eviction & single-flight reload, and zero-WAL `SIGKILL` startup recovery.
  - Virtual catalog view `pg_catalog.rocksql_spatial_indexes` (mirroring `rocksql_vector_indexes`: `table_name`, `index_name`, `state`, `item_count`, `delta_count`, `tracked_bytes`, `applied_ts`, `visible_ts`, `reload_count`).

---

### Stage 2B — Spatial Index Scan, Exact Filtered KNN & Optimizer Pushdown

#### 2B.1 Execution Operator (`src/execution/operators/spatial_index_scan.{hpp,cpp}`)
Reuses `src/execution/operators/sidecar_scan_helper.{hpp,cpp}` (add `spatial_index_scan.cpp` to Rule 3h allowlist in `check_layer_deps.py`):
- **Common Lifecycle**:
  1. `PrepareSidecarScanPrefix` (resolves `TRUNCATE` storage generation + acquires `SERIALIZABLE` prefix `SIRead` lock).
  2. Evaluates query geometry expression once (`EvalScalarOnce`); if `NULL` or `EMPTY` (where semantically empty), short-circuits cleanly; validates SRID compatibility.
  3. **Strict `SeqScan` Fault-Ordering Parity Gate (Architect Call)**:
     - After `SnapshotForSearch(read_ts)`, inspect `snapshot_uniform_srid` (and RYOW SRIDs) against `query.srid`: if `query.srid != 0` and the table snapshot contains mixed SRIDs (`snapshot_uniform_srid == -1`) or a mismatched non-zero SRID (`snapshot_uniform_srid != 0 && snapshot_uniform_srid != query.srid`), transparently fall back to exact `SeqScan` so `SQLSTATE 22023` is raised identically to `SeqScan` even for spatially disjoint rows.
     - For `ST_DWithinSphere`: also verify `snapshot_uniform_srid in {0, 4326}` and `snapshot_extent_bbox` lies within `[-180, 180] x [-90, 90]`; otherwise fall back to exact `SeqScan` so out-of-range/non-4326 `22023` errors match `SeqScan` 100%.
  4. `TryCatchUpSidecar<SpatialIndexManager, SpatialIndex>` bounded by `spatial.catchup_timeout_ms`; transparently falls back to exact `SeqScan` (`RunFullTableFallbackScan` + bounded TopN for KNN) if historical generation, evicted/reloading timeout, large RYOW write set, or index unavailable.
  5. `ScanUncommittedTableRows` O(W) RYOW overlay (0 cost when transaction has no writes on the table).
- **Mode 1 — Predicate / Range Scan**:
  - Supported pushed predicates:
    - `geom && q` (query BBox = `q.bbox`)
    - `ST_Intersects(geom, q)`, `ST_Contains(geom, q)`, `ST_Within(geom, q)`, `ST_Covers(geom, q)`, `ST_CoveredBy(geom, q)`, `ST_Touches(geom, q)`, `ST_Crosses(geom, q)`, `ST_Overlaps(geom, q)`, `ST_Equals(geom, q)` (query BBox = `q.bbox`, exact predicate kept in `residual_filter_` for Refine!)
    - `ST_DWithin(geom, q, r)`: query BBox = `q.bbox` expanded by `±r` in X and Y.
    - `ST_DWithinSphere(geom, q, meters)`: query BBox = `q.bbox` expanded conservatively in degrees (`Δlat = meters / 111000`, `Δlon = meters / (111000 * cos(max_abs_lat))`; if crosses poles `|lat| + Δlat >= 89.9` or crosses antimeridian `±180°`, transparently falls back to exact scan!).
  - Collects candidate PKs from `STR-Tree::QueryBBox` + `delta_entries` (excluding `superseded_pks`) + RYOW overlay, deduplicates PKs, fetches base rows in batches of `1024` via `VerifyAndFetchBaseRows` (`txn_->MultiGet` + `PreparedGeometry`-accelerated `residual_filter_` Refine).
- **Mode 2 — Best-First Iterative Filtered Exact KNN**:
  - Matches `ORDER BY col <-> query_geom ASC [NULLS LAST] LIMIT k [OFFSET o]` (with optional residual `WHERE` predicates!).
  - Maintains:
    - `StrTreeKnnCursor` yielding candidate PKs in strictly non-decreasing `MinDist(query_bbox, item_mbr)` order (merged with visible `SpatialDeltaStore` + RYOW entries via a unified min-heap keyed by `MinDist`).
    - A bounded `accepted` max-heap of size `target = SaturatingAddU64(limit, offset)` storing confirmed rows ordered by `(exact_distance, logical_pk)` (`finite < NaN < NULL`).
  - **Iterative Loop**:
    1. Pull next batch of `spatial.knn_batch_size` (adaptive: starts at `max(64, target * 2)`, grows geometrically on high filter rejection) candidates from the unified MBR min-heap.
    2. **Exact Termination Condition**: When `accepted.size() == target` AND the next unpopped heap entry's `mbr_min_dist > accepted.top().exact_distance`, STOP immediately — no remaining unvisited item in the tree can mathematically beat the $k$-th confirmed row!
    3. Verify batch via `txn_->MultiGet` + evaluate `residual_filter_` + compute exact `ST_Distance(row_geom, query_geom)` and push survivors into `accepted`.
    4. **Nullable & `EMPTY` `NULLS LAST` Invariance (Architect Call)**: If `(!col_is_not_null || snapshot.has_empty_rows || ryow_has_empty_rows)` and after exhausting the entire tree `accepted.size() < target`, transparently fall back to exact scan + TopN so `NULL` and `EMPTY` rows (both yielding `NULL` distance) appear at the tail identically to `SeqScan + TopN`. When `col_is_not_null && !snapshot.has_empty_rows && !ryow_has_empty_rows`, no fallback is needed even if fewer than `target` rows match!
- **Telemetry (`EXPLAIN (ANALYZE, BUFFERS)`)**: `rtree_nodes_visited`, `bbox_candidates`, `delta_scanned`, `mvcc_filtered`, `refine_rejected`, `fallback_exact`.

#### 2B.2 Optimizer Integration (`src/optimizer/physical/physical_spatial_candidates.cpp`)
- Plugs into `PhysicalOptimizer` right alongside `physical_vector_candidates.cpp` and `physical_gin_candidates.cpp`:
  - **Filter leaf (`Filter(Get)`)**: Extracts spatial indexable conjuncts (`col && const_expr`, `ST_Intersects(col, const_expr)`, `ST_Contains(const_expr, col)`, `ST_DWithin(col, const_expr, const_r)`, etc., handling argument commutativity/symmetry like `ST_Contains(a, b) <=> ST_Within(b, a)`). Keeps exact predicate in `residual_filter` (for `&&`, residual filter may only be elided when the column typmod has fixed `srid > 0` or the runtime SRID parity gate confirms homogeneous matching SRID; otherwise keep `&&` in `residual_filter`).
  - **TopN leaf (`Limit(Sort(Filter?(Get)))`)**: Matches `ORDER BY col <-> query_expr ASC [NULLS LAST] LIMIT k` (also supporting `SELECT ..., col <-> query_expr AS dist ... ORDER BY dist LIMIT k`, emitting the distance column directly like `PhysicalVectorIndexScan`).
  - **Costing**: In Stage 2B uses a conservative heuristic selectivity (`0.05` for BBox/predicates, `k / N` for KNN) so CBO picks `SpatialIndexScan` over `SeqScan` on selective queries; upgraded to exact histogram selectivity in Stage 3A.

---

### Stage 3A — Spatial CBO Histograms & PAX Columnar Spatial ZoneMaps

#### 3A.1 Spatial Statistics & CBO (`src/execution/stats/stats_analyzer.cpp`, `src/optimizer/cbo/`)
- During `ANALYZE` / `AUTO-ANALYZE`, for every `TypeId::GEOMETRY` column:
  - Skip 1D scalar MCV / quantile histograms (meaningless for 2D shapes).
  - Compute global extent BBox `[extent_min_x, extent_min_y, extent_max_x, extent_max_y]` (with outlier clamping at 1st/99th percentile so one stray `(0, 0)` point doesn't ruin grid resolution!), `avg_bbox_width`, `avg_bbox_height`, and a **16 × 16 (`256`-float = 1 KB) 2D spatial density grid** (`SpatialColumnStatsPb`): each sampled geometry adds fractional overlap weight to every grid cell its BBox intersects (matching PostGIS `gserialized_analyze_nd` principles in compact form).
- **Selectivity Estimation (`SelectivityEstimator`)**:
  - Given query BBox `Q`:
    - If `Q` is disjoint from global extent -> `sel = 1 / max(row_count, 1.0)` (near-zero selectivity, strongly favoring `SpatialIndexScan` / PAX pruning).
    - Otherwise sum fractional cell densities overlapping `Q` divided by `sampled_non_empty`, clamped to `[1/N, 1.0]`.
  - Enables the unified HTAP `CostModel` to accurately choose among `SpatialIndexScan` (highly selective OLTP), `ColumnarScan` with ZoneMap pruning (medium-selectivity OLAP), and `SeqScan` (very broad queries).

#### 3A.2 PAX Columnar Spatial ZoneMaps (`src/columnar/`, `src/execution/scan/columnar_scan_session.cpp`)
- In `PaxSegmentWriter`: while encoding a `TypeId::GEOMETRY` column, inspect the 40B header (`srid` + 32B BBox) of each non-NULL/non-EMPTY value in O(1) to accumulate union MBRs and `spatial_uniform_srid` for both the **RowGroup** (65,536 rows) and each **Mini-Block** (4,096 rows), persisted in `ColumnZoneMapPb` / `MiniBlockMetaPb` (`columnar.proto`).
- In `ColumnarScanSession` & `ScanPredicate`: extend `ScanPredicate` with `SpatialBBoxPredicate{col_idx, query_bbox, query_srid, require_geographic_bounds}` pushed down from `PhysicalSeqScanNode` (when routed to the PAX columnar path).
  - **SRID & Geographic Bounds Parity Gate**: Only prune a RowGroup / Mini-Block if its `spatial_uniform_srid` is compatible with `query_srid` (neither `-1` mixed nor a mismatched non-zero SRID) and, when `require_geographic_bounds == true` (`ST_DWithinSphere`), its spatial BBox lies within `[-180, 180] x [-90, 90]`.
  - If compatible and `!BBoxOverlaps(rg_bbox, query_bbox)` -> skip entire 64K RowGroup with zero disk I/O!
  - Else for each Mini-Block, if compatible and `!BBoxOverlaps(mb_bbox, query_bbox)` -> skip 4K Mini-Block decode and mark selection vector empty!
- Note: Even without any `USING gist` index, analytical tables with `columnar_replica = on` immediately gain block-level spatial pruning.

---

### Stage 3B — Native Parallel `SPATIAL_JOIN` Physical Operator

- **Supported Join Patterns**:
  - `a JOIN b ON ST_Intersects(a.geom, b.geom)` (and `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`, `ST_Touches`, `ST_Crosses`, `ST_Overlaps`, `ST_Equals`, `&&`, `ST_DWithin(a.geom, b.geom, const_r)`, `ST_DWithinSphere(a.geom, b.geom, const_m)`), with arbitrary additional non-spatial residual join predicates.
  - Join types: `INNER`, `LEFT`, `RIGHT` (flipped to `LEFT`), `SEMI`, `ANTI`.
- **Optimizer Integration (`src/optimizer/physical/physical_join_lowering.cpp`)**:
  - Recognizes spatial join condition on `LogicalJoin` when no equality join keys exist (or when spatial selectivity beats hash keys).
  - Always chooses the smaller estimated input (using Stage 3A stats) as the **Build** side (respecting `LEFT`/`SEMI`/`ANTI` build-side rules identical to `HashJoin`!).
  - Costs `PhysicalSpatialJoinNode` against `NestedLoopJoin`: `build_cost = O(N_build * log(N_build))` + `probe_cost = O(N_probe * (log(N_build) + avg_matches * refine_cost))`.
- **Execution Architecture (`src/execution/operators/spatial_join.{hpp,cpp}`)**:
  - **Build Sink (`PhysicalSpatialJoinBuildSink`)**:
    - Materializes build tuples into `TupleDataCollection` (tracked in `RootMemoryPool::OLAP_SPILLABLE`), tracks `build_uniform_srid` (`-1` if mixed) and `build_extent_bbox` (for strict `NestedLoopJoin` `22023` fault parity), and records `(expanded_bbox, row_idx)` into a flat item vector.
    - On `Finalize()`, invokes **Stage 2A's `StrTree::Build()`** once to construct an immutable flat STR-Tree over all non-NULL/non-EMPTY build geometries.
    - Memory governance: tracks both `TupleDataCollection` and `StrTree` bytes in `OperatorMemoryPool`. If build side exceeds memory budget, cleanly spills into spatial grid partitions (or degrades gracefully to chunked build-and-probe batches so OOM never occurs!).
  - **Probe Operator (`PhysicalSpatialJoinProbe`)**:
    - Morsel-driven parallel execution across worker threads (read-only lock-free `StrTree`!).
    - For each probe row: first runs O(1) SRID/geographic-bounds parity check against `build_uniform_srid` / `build_extent_bbox` (raising `22023` if mixed/mismatched SRID or invalid spherical bounds exist in build side); then queries `StrTree::QueryBBox(probe_bbox)` -> retrieves matching build rows -> evaluates exact spatial Refine predicate + any residual join condition.
    - **Hot-Polygon `PreparedGeometry` Cache**: Each worker maintains a tiny per-thread LRU cache (e.g., 256 entries) of `PreparedGeometryHandle` keyed by `build_row_idx` for complex build polygons (`npoints >= 16`), delivering 10x–100x speedup on point-in-polygon joins (e.g., 10M points × 5K district polygons)!
- **Telemetry**: `spatial_join_build_rows`, `spatial_join_bbox_matches`, `spatial_join_refine_passed`, `spatial_join_prepared_hits`.

---

## 5. What Is Left to the Builder

Each stage's implementation plan (created via `writing-plans` one stage at a time) owns the following engineering details within the contracts above:
- Exact C++ helper decomposition and TU-size budgeting (`<= 800` lines / clean file splits matching `check_layer_deps.py`).
- Exact GeoJSON parser edge cases (RFC 7946 `Feature` / `FeatureCollection` unwrapping vs raw geometry objects — default: raw GeoJSON geometry objects matching PostGIS `ST_GeomFromGeoJSON`).
- Internal STR-Tree tie-breaking, delta compaction threshold heuristics (e.g., compact when `delta_count >= max(10000, item_count * 0.2)` mirroring `VectorIndex`), and LRU cache sizing inside `PhysicalSpatialJoinProbe`.
- Detailed unit, integration, crash-recovery, ASAN/TSAN, and microbenchmark test suites per stage.
