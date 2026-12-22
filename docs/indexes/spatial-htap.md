# Spatial HTAP Stack (`GEOMETRY`, `STR-Tree`, PAX ZoneMaps & `SPATIAL_JOIN`)

RockSQL provides a native, PostGIS-compatible 2D **Spatial HTAP** engine built directly on its transactional MVCC row store (`cf_data` + `cf_blob` TOAST), unified sidecar framework (`src/spatial_index/` inside `rocksql_sidecars`), PAX v2 spatial ZoneMaps, 2D grid-histogram CBO, and parallel block-spillable `SPATIAL_JOIN`. Every spatial predicate, KNN search, and spatial join executes inside the same ACID snapshot (`READ COMMITTED`, `REPEATABLE READ`, `SERIALIZABLE` SSI) as relational, JSONB, vector, full-text, and graph queries.

Related documentation:
- [System Architecture Overview](../architecture/overview.md)
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Compile-Time Architecture Firewalls](../architecture/compile-firewalls.md)
- [Native PAX Columnar Storage](./columnar-pax.md)
- [RocksDB Row Store & `cf_blob` TOAST Storage](../storage/row-store.md)
- [Cost-Based Query Optimizer](../query/optimizer.md)
- [Hands-On Spatial HTAP Example (`16_spatial_htap_gis_rtree_pax_join.sql`)](../../examples/16_spatial_htap_gis_rtree_pax_join.sql)

---

## 1. `TypeId::GEOMETRY`, `RSG1` Binary Envelope & `TOAST`

### 1.1 Type Representation, OIDs & PostGIS Typmod (`src/common/types/type.hpp`, `geometry_types.hpp`)

- **PostgreSQL OIDs**: `geometry` (`pg_type.oid = 6010`) and `_geometry` (`oid = 6011`), classified as `IsVarLenBytes() == true` and `UsesCompactSlot() == true`. `sizeof(LogicalType)` remains **24 bytes** via `std::shared_ptr<const GeometryTypeInfo>` (allocated only when constrained; unconstrained `GEOMETRY` keeps `extra_info == nullptr`).
- **OGC 2D Subtypes (`GeometrySubtype`)**: `0 = ANY`, `1 = POINT`, `2 = LINESTRING`, `3 = POLYGON`, `4 = MULTIPOINT`, `5 = MULTILINESTRING`, `6 = MULTIPOLYGON`, `7 = GEOMETRYCOLLECTION`. Z/M/ZM dimensions and curved types are rejected with SQLSTATE `0A000` (`FEATURE_NOT_SUPPORTED`).
- **SRID Bounds**: `0 <= srid <= 999999` (`kMaxGeometrySrid = 999999`; `0` = unspecified/unconstrained).
- **Typmod Bit-Packing (`EncodeGeometryTypmod` / `DecodeGeometryTypmod`)**:
  - Unconstrained (`ANY`, `srid = 0`): `atttypmod = -1`.
  - Constrained: `(srid << 8) | (subtype << 2)` (always non-negative for valid SRIDs).
  - Typmod mismatches on insert/update/cast raise SQLSTATE `22023` (`INVALID_PARAMETER_VALUE`).
- **Default Width Estimate**: `DefaultTypeWidthBytes()` uses `64` bytes when `ANALYZE` statistics are absent.

### 1.2 Fixed 40-Byte `RSG1` Binary Envelope (`src/common/types/geometry_codec.{hpp,cpp}`)

Every `TypeId::GEOMETRY` value stores a self-describing 40-byte little-endian header (`kGeomHeaderBytes = 40`) directly ahead of canonical 2D little-endian ISO/OGC WKB:

```text
Offset   Size   Field           Notes
───────────────────────────────────────────────────────────────────────────────
[0]       1B    version_flags   bits 0..3: format version (kGeomFormatVersion1 = 0x01)
                                bit 4 (0x10): kGeomFlagEmpty  (1 iff EMPTY)
                                bit 5 (0x20): kGeomFlagHasSrid (1 iff srid != 0)
                                bit 6 (0x40): kGeomFlagHasZ   (reserved 0 in v1)
                                bit 7 (0x80): kGeomFlagHasM   (reserved 0 in v1)
[1]       1B    geom_subtype    GeometrySubtype (0..7)
[2..3]    2B    reserved        0
[4..7]    4B    srid            int32 LE (0..999999)
[8..39]  32B    bbox            BBox2D { min_x, min_y, max_x, max_y } as 4 × f64 LE
                                (EMPTY stores {+inf, +inf, -inf, -inf} identity)
[40..N)  var    wkb             Canonical 2D LE ISO/OGC WKB (no embedded SRID)
```

- **O(1) Header Inspection**: `geometry_codec::ReadHeader()` validates and extracts subtype, SRID, `EMPTY`, and `BBox2D` with zero WKB parsing or allocation — powering `ST_SRID`, `ST_SetSRID`, `ST_IsEmpty`, `ST_XMin`/`YMin`/`XMax`/`YMax`, `ST_Envelope`, `&&`, `SpatialDeltaStore`, `SpatialStatsAccumulator`, and PAX `SpatialZoneMap`.
- **Canonical Ordering (`CompareGeometryBytes`)**: Lexicographical `(srid, wkb_bytes)` total order matching PostGIS binary equality and B-Tree ordering.
- **Direct Ingestion & Formatting**:
  - Binary WKB / PostGIS EWKB (both NDR `0x01` and XDR `0x00`, including embedded `0x20000000` SRID flag).
  - Text WKT, EWKT (`SRID=N;<WKT>`), and uppercase PostGIS EWKB Hex (auto-detected).
  - RFC 7946 GeoJSON (delegates JSON parsing via `jsonb_utils.hpp`, keeping `<simdjson.h>` confined to `common/types/`).
- **`cf_blob` TOAST Eligibility**: `IsToastEligibleType(TypeId::GEOMETRY)` returns `true` (`src/storage/toast_codec.hpp`). Multi-kilobyte polygons/linestrings are compressed (`INLINE_COMPRESSED` tag `0x01`) or externalized as 28-byte `EXTERNAL_POINTER`s (`tag = 0x02`) into non-UDT Integrated BlobDB `cf_blob` (`min_blob_size = 1024`), so narrow scans and untouched-column `UPDATE`s never fetch polygon payloads.

---

## 2. Compile-Firewalled GEOS C API & Prepared Geometry Caching

RockSQL links `GEOS::geos_c` (GEOS 3.15 C API) `PRIVATE` inside `rocksql_common` (`CMakeLists.txt`). `scripts/check_layer_deps.py` enforces two strict third-party rules:
- `<geos_c.h>` is strictly confined to **`src/common/types/geometry_geos.cpp`**.
- `<geos/...>` (the unstable GEOS C++ API) is **banned everywhere**.
- `src/spatial_index/` (compiled inside `rocksql_sidecars`) contains **zero** `<geos_c.h>` includes and zero `execution/`, `optimizer/`, or RocksDB dependencies.

### Thread-Migration-Safe Handles & Caches (`src/common/types/geometry_geos.{hpp,cpp}`)

- **`PreparedGeometryHandle`**: Move-only PIMPL owning `GEOSGeometry*` + `GEOSPreparedGeometry*`. **Never stores a raw `GEOSContextHandle_t`**; every GEOS operation and `~Impl()` fetches the executing thread's `ThreadGeosContext()` dynamically so handles created on Worker A remain valid and destructible on Workers B/C under `CooperativeScheduler` task migration.
- **`PreparedGeometryCache`**: Zero-lock **2-slot** expression cache embedded on `ExpressionState` (slot 0 = left operand, slot 1 = right operand). `VectorType::CONSTANT` non-point/non-empty operands prepare immediately on first miss (`force_prepare = true`); repeating non-constant complex operands prepare after `consecutive_hits >= 2`.
- **`PreparedGeometryLruCache`**: Per-worker bounded LRU cache (default **`capacity = 256`**, keyed by opaque `uint64_t` build row ID) used by `SpatialJoinProbeOp` for non-point build geometries `>= 128` bytes (`kPreparedWkbMinBytes = 128`). **Not** safe for simultaneous multi-thread sharing — each parallel probe worker owns its own instance.
- **GEOS 3.15 Point Fast Probes**: Uses `GEOSPreparedIntersectsXY` / `GEOSPreparedContainsXY` (`EvalPreparedIntersectsXY`, `EvalPreparedContainsXY`) for zero-allocation point-in-polygon checks.

---

## 3. Built-In Spatial Functions, Operators & WGS84 Spherical Math

### 3.1 Registered Built-In Functions (43 Scalars + 1 Aggregate)

- **Codecs, Constructors & Metadata Accessors (24 scalars, `src/function/builtins/geometry.cpp`, all `IMMUTABLE STRICT`)**:
  - Ingestion / output: `st_geomfromtext`, `st_geomfromewkt`, `st_geomfromwkb`, `st_geomfromgeojson`, `st_astext`, `st_asewkt`, `st_asbinary`, `st_asgeojson`, `st_point`, `st_makepoint`, `st_makeenvelope`.
  - Metadata / bbox / inspection: `st_srid`, `st_setsrid`, `st_geometrytype`, `st_isempty`, `st_isvalid`, `st_x`, `st_y`, `st_xmin`, `st_ymin`, `st_xmax`, `st_ymax`, `st_envelope`, `st_npoints`.
- **Topological Predicates, Distance & Measurements (19 scalars, `src/function/builtins/geometry_ops.cpp`, all `IMMUTABLE STRICT`)**:
  - Bounding-box & 10 OGC DE-9IM predicates: `st_bbox_overlaps` (`explain_name = "&&"`), `st_intersects`, `st_contains`, `st_within`, `st_covers`, `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`, `st_disjoint`.
  - Euclidean & WGS84 spherical distance/proximity: `st_distance`, `st_dwithin`, `st_distancesphere`, `st_dwithinsphere`.
  - Planar measurements & centroid: `st_area`, `st_length` (sum of linear components; `0.0` for points/polygons), `st_perimeter` (exterior + hole rings of polygons; `0.0` for points/lines), `st_centroid`.
- **Aggregate (1 aggregate, `src/function/builtins/agg_geometry.cpp`)**:
  - `st_extent(geometry) -> geometry`: Returns the bounding-box envelope geometry across all non-NULL, non-EMPTY inputs (with compact 37-byte LE spill serialization for spillable `HashAgg`).

### 3.2 Operator Lowering (`src/binder/bind_expr_ops.cpp`)

- **`&&`**: Lowers to `st_bbox_overlaps(lhs, rhs)` on `GEOMETRY` operands.
- **`<->`**: Dispatches to **`st_distance(lhs, rhs)`** when either operand is `GEOMETRY` and neither is `VECTOR` (preserving `VECTOR <-> VECTOR` for `l2_distance`). Plain `TEXT` operands remain rejected with `42883`.
- **Shared 12-Predicate Metadata Table (`kSpatialPredTable`, `src/common/base/index_enums.hpp`)**: Centralizes `st_bbox_overlaps`, `st_intersects`, `st_contains`, `st_within`, `st_covers`, `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`, `st_dwithin`, and `st_dwithinsphere` together with operand-flip mappings (`CONTAINS <-> WITHIN`, `COVERS <-> COVERED_BY`) and `EXPLAIN` names across CBO selectivity, GiST scans, PAX ZoneMaps, and `SPATIAL_JOIN`.

### 3.3 WGS84 Spherical Distance, Antimeridian & Polar Rules (`geometry_types.hpp`)

- Uses IUGG/PostGIS WGS84 mean spherical Earth radius **`kWgs84MeanRadiusMeters = 6371008.8` m**.
- **`BBoxMinSphericalDistMeters(a, b)`**: Computes a provably sound Haversine lower bound immune to antimeridian wrap (`±180°`) and polar convergence (`±90°`), applying relative (`1 - 1e-12`) and absolute (`-1e-7 m`) safety guards and an antipodal cap `(π - 1e-6) * R`.
- **`ExpandBBoxSpherical(b, meters, out_boxes[2])`**:
  - Adds angular guard `8 * eps * 360°` so even `meters == 0` splits cleanly across `±180°` (keeping `-180.0` and `+180.0` mutually reachable).
  - Near either pole (`lat_min <= -89.9°` or `lat_max >= 89.9°`) or when longitude span wraps `>= 360°`, returns **1** full-longitude band `[-180, lat_min, 180, lat_max]`.
  - When crossing `-180°` or `+180°`, splits into **2** disjoint longitude boxes (deduplicated downstream during index/join probing).
  - Returns `0` on non-finite/negative `meters` or out-of-range coordinates (`lon ∉ [-180, 180]` or `lat ∉ [-90, 90]`), triggering exact fallback for full `SeqScan` fault parity.

---

## 4. Flat `StrTree`, Persistent `.rtree` Sidecar (`USING gist`) & Recovery

### 4.1 Pointer-Free 40-Byte `StrTree` (`src/common/types/str_tree.{hpp,cpp}`)

Shared by both persistent `SpatialSegment` sidecars and ephemeral in-memory `SPATIAL_JOIN` build tables:

- **`StrTreeNode` (40 bytes, `static_assert(sizeof == 40)`)**: `BBox2D bbox` (32B) | `uint32_t child_offset` (4B) | `uint32_t child_count_and_leaf` (4B; bit 31 = `kStrTreeLeafFlag`, bits 0..30 = child count).
- **`StrTreeItem` (40 bytes, `static_assert(sizeof == 40)`)**: `BBox2D bbox` (32B) | `uint64_t payload_id` (8B dense index into PK table or join build row).
- **Fanout Bounds**: `node_capacity` in `[4, 64]` (default `16`, `kDefaultStrTreeNodeCapacity = 16`).
- **DAG & Structural Validation**: Bottom-up Leutenegger Sort-Tile-Recursive packing places children strictly below parent indices (`child_offset + child_count <= parent_idx`). `StrTree::FromRawBuffers()` validates capacity, finite/non-inverted MBRs, acyclic strictly-lower child indices, exact tree-partition in-degree (`1` parent per item and non-root node, `0` for root), and parent/root MBR containment in $O(N + M)$.
- **Query APIs**:
  - `QueryBBox(query_bbox, emit_fn, nodes_visited*)`: Iterative DFS using a 64-entry inline stack (spilling to heap only for extreme depth) with early-stop `bool` callbacks.
  - `StrTreeKnnCursor`: Best-First min-heap cursor yielding items in strictly non-decreasing `BBoxMinDistSq` (`EUCLIDEAN_SQ`) or `BBoxMinSphericalDistMeters` (`SPHERICAL_METERS`) order, with optional `clip_bbox` window pruning.

### 4.2 DDL: `USING gist` (`USING rtree` Removed in `0.2.0`)

```sql
CREATE INDEX [IF NOT EXISTS] idx_places_geom
  ON [schema.]places
  USING gist (geom [gist_geometry_ops_2d])
  WITH (node_capacity = 16);
```

- **Catalog Entry**: `SpatialIndexSpec` (`src/catalog/index_am.hpp`, `pg_am.oid = 783`, `amname = 'gist'`, `SidecarKind::SPATIAL_INDEX = 4`, single `GEOMETRY` column, opclass `gist_geometry_ops_2d`).
- **`node_capacity`**: Integer in `[4, 64]` (default `16`). Rejects `UNIQUE`, multi-column, expression keys, partial `WHERE` predicates, and explicit `BEGIN ... COMMIT` blocks (`25001` / `0A000`).
- **Breaking Change (`0.2.0`)**: The legacy `USING rtree` alias was removed in `0.2.0`; use PostgreSQL-standard `USING gist`.

### 4.3 `SidecarBinaryFrame` v2 Layout (`src/spatial_index/spatial_segment.{hpp,cpp}`)

Artifacts reside under `<data_dir>/spatial_index/si_<artifact_id>/`, framed in the canonical 32-byte `SidecarBinaryFrame` v2 envelope (`[0..8) magic8 | [8..12) version=2 | [12..16) flags=0 | [16..24) payload_bytes | payload | 8B XXH3-64 trailer`):

- **`tree_<gen>.rtree`** (magic **`"RSQSPAT2"`**, version `2`, flags `0`):
  - Payload `[0..72)` metadata (LE): `[0..2) node_capacity (u16)`, `[2..4) reserved0 (u16=0)`, `[4..8) node_count (u32)`, `[8..12) item_count (u32)`, `[12..16) uniform_srid (i32)`, `[16..24) empty_count (u64)`, `[24..56) extent_bbox (4 × f64)`, `[56..64) pk_blob_bytes (u64)`, `[64..72) reserved1 (u64=0)`.
  - Payload `[72..end)` body: `StrTreeNode[node_count]`, `StrTreeItem[item_count]`, `pk_offsets[item_count + 1]` (`u32 LE`), `pk_bytes[pk_blob_bytes]`.
- **`manifest.bin`** (magic **`"RSQSMAN2"`**, version `2`, flags `0`):
  - Payload `[0..44+L)` (LE): `[0..8) applied_ts (u64)`, `[8..16) min_visible_snapshot_ts (u64)`, `[16..24) active_gen (u64)`, `[24..32) item_count (u64)`, `[32..40) empty_count (u64)`, `[40..44) filename_len (u32)`, `[44..44+L) filename`.

### 4.4 `SpatialIndexManager`, Delta Store, Memory Pool & `SIGKILL` Recovery

`SpatialIndexManager` (`src/spatial_index/spatial_index_manager.{hpp,cpp}`) inherits `SidecarIndexManagerBase<SpatialIndexManager, SpatialIndex>` (see [Unified Sidecar Framework](../architecture/sidecar-framework.md)):

- **Compact `SpatialDeltaStore`**: Backed by shared `MvccPkDeltaMap<SpatialDeltaVersion>`, storing only the 32B `BBox2D` + 4B `srid` + flags per committed mutation (decoded in O(1) from the 40B `RSG1` header without parsing WKB; resolves `TOAST`ed blobs via `SnapshotToastResolver` and skips `ToastCodec::IsMissingBlobError` safely during monotonic schema refresh).
- **Compaction Thresholds**: Defaults `delta_merge_threshold = 4096` delta versions and `compaction_dirty_ratio_threshold = 0.20`. `kSyncBeforeCompactIndex = true`, `kForceCompactOnFlush = true`. When `segment->empty_count() > 0 || segment->uniform_srid() == -1` and delta touches `<= compact_ts`, triggers an exact RocksDB-snapshot rebuild to recover exact `empty_count` and homogeneous `uniform_srid`.
- **Memory Governance**: Tracked under **`MemoryPoolKind::SPATIAL_INDEX`** (default `25%` of `OlapCapBytes()` when global limit is configured; LRU eviction via `SidecarResidencyGate` when clean, single-flight cold reload with 1-second anti-thrash backoff).
- **Crash Recovery & `MinDurableAppliedTs()`**: `RecoverOnOpen()` sweeps orphan `si_<id>` directories and `.tmp*` files, Dekker-subscribes `ChangeStream` before sampling `recovered_ts`, validates `manifest.bin` + `.rtree` XXH3-64 checksums and `StrTree::FromRawBuffers`, and replays `(applied_ts, recovered_ts]` (or rebuilds from snapshot if corrupt or GC passed `applied_ts + 1`). `MinDurableAppliedTs()` returns the minimum `applied_ts` across all non-dropping (`!is_dropping()`), non-`FAILED` spatial indexes (`durable_applied_ts() == applied_ts()`).
- **`ArtifactIoGate`**: Guards every `.rtree` / `manifest.bin` write against concurrent `DROP INDEX` / `TRUNCATE` reclamation inside `DeferredDropQueue`.

---

## 5. `PhysicalSpatialIndexScan`, CBO Histograms & PAX v2 ZoneMaps

### 5.1 Two Execution Modes (`src/execution/operators/spatial_index_scan.{hpp,cpp}`)

1. **`PREDICATE_FILTER`**:
   - Compiles pushed BBox (`&&`), topological (`ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`, `ST_Touches`, `ST_Crosses`, `ST_Overlaps`, `ST_Equals`), `ST_DWithin`, and `ST_DWithinSphere` predicates (including `$1` runtime params) into OR-of-AND DNF branches capped at **`kMaxSpatialDnfBranches = 16`**.
   - Evaluates `StrTree::QueryBBox` (plus tight leaf `BBoxContains`/`BBoxEquals` filters and 2-box antimeridian deduplication) merged with `SpatialDeltaStore` and O(W) RYOW overlay, followed by batched `Transaction::MultiGet` MVCC verification and `PreparedGeometry` Refine (or zero-column `COUNT(*)` existence fast path for pure `&&`).
2. **`KNN_TOPK`**:
   - Accelerates `ORDER BY (<-> | ST_Distance | ST_DistanceSphere)(col, q) ASC [NULLS LAST] LIMIT k [OFFSET o]` using `StrTreeKnnCursor` merged with `SpatialDeltaStore` + RYOW, optional `knn_window_atoms` clipping + `max_dist_cap` early stop, and adaptive batch expansion (`spatial.knn_batch_size`, default `64`).
   - Enforces `ORDER BY ... NULLS LAST` parity (`finite < NaN < NULL`, deterministic ascending `logical_pk` tie-break) and falls back cleanly on `NULLS FIRST`, `EMPTY` padding, mixed-SRID/out-of-bounds fault parity, historical `TRUNCATE` generations, timeout (`spatial.catchup_timeout_ms`), eviction, or resync.
- **Session GUCs (`src/server/guc_registry.cpp`)**:
  - `spatial.catchup_timeout_ms` (`USERSET`, default `200`, range `[0, 60000]`)
  - `spatial.knn_batch_size` (`USERSET`, default `64`, range `[1, 4096]`)
  - `spatial.enable_indexscan` (`USERSET` optimizer toggle)
  - `spatial.enable_join` (`USERSET` optimizer toggle)

### 5.2 2D `16×16` Grid Histogram CBO (`spatial_stats_collector.{hpp,cpp}`, `selectivity_spatial.cpp`)

- **`ANALYZE` Collection (`SpatialStatsAccumulator`)**: GEOS-free streaming collector using a bounded Vitter Algorithm R reservoir (**`kMaxSpatialStatsReservoir = 8192`** `BBox2D`s = `256 KiB` tracked via `TrackedReservation*`) with deterministic modulo-free PRNG seeded from `(table_id, col_id)`. Tracks exact `observed_extent`, `uniform_srid`, `sampled_empty`, `sampled_non_empty`, and average bbox width/height.
- **Grid Rasterization**: Clamps grid extent to the **1%–99% center-coordinate quantiles** to resist outlier distortion, builds a **`16×16` grid** (`kDefaultSpatialGridNx = 16`, `kDefaultSpatialGridNy = 16`, hard cap `kMaxSpatialGridDim = 32`), and rasterizes each bbox by fractional area/length overlap preserving exact mass `sampled_non_empty`. Persisted in `catalog.proto` `ColumnStatsPb::spatial_stats` (`SpatialColumnStatsPb`, tag `10`).
- **Selectivity Estimation**: Supports both `BoundScalarFuncExpr` and `PhysicalScalarFuncExpr`. Includes exact `observed_extent` disjointness fast path (`1 / N`), Minkowski-sum query expansion (`+ avg_w/2, + avg_h/2` for overlap/containment predicates), topological scaling factors (`EQUALS = 0.25`, `TOUCHES/CROSSES = 0.50`, `CONTAINS/WITHIN/COVERS/COVERED_BY = 0.75`, others `1.0`), zero-double-counting antimeridian splits, and separable **2D×2D join selectivity** (`px[nx][nx]`, `py[ny][ny]`, with within-cell point coincidence `kPointAxisMatchFactor = 0.01`, i.e., `1e-4` in 2D).

### 5.3 Nested `SpatialZoneMapPb` in PAX v2 (`src/columnar/proto/columnar.proto`)

Every `GEOMETRY` column chunk in a PAX v2 segment (`kPaxFormatVersion = 2`) stores compact 40-byte `SpatialZoneMap` summaries (`static_assert(sizeof == 40)`) at **both** RowGroup (`ColumnZoneMapPb::spatial_zone_map`, tag `6`) and 4K Mini-Block (`MiniBlockMetaPb::spatial_zone_map`, tag `9`) granularity:

```protobuf
message SpatialZoneMapPb {
  bool   has_bbox     = 1;
  double min_x        = 2;
  double min_y        = 3;
  double max_x        = 4;
  double max_y        = 5;
  int32  uniform_srid = 6;  // 0 = all 0/NULL; >0 = homogeneous; -1 = mixed
  bool   has_empty    = 7;
}
```

Proto3 submessage presence replaces flat boolean flags so legacy or non-spatial chunks incur zero pruning ambiguity. `ColumnarScanSession` evaluates pushed spatial predicates against RowGroup and 4K Mini-Block `SpatialZoneMap`s before reading WKB bytes from disk.

---

## 6. Parallel Block-Spill `SPATIAL_JOIN` (`src/execution/operators/spatial_join.{hpp,cpp}`)

Native `PhysicalSpatialJoin` executes all **12 `SpatialPredKind`s** across all **6 join types** (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`) without materializing Cartesian products:

- **Build Phase (`SpatialJoinBuildSink`)**:
  - Materializes `[build_geom (col 0), payload_cols...]` into `TupleDataCollection` backed by `OperatorMemoryPool` (`tracker` declared first for deterministic reverse-order release).
  - Accumulates `SpatialBuildSummary` (`uniform_srid`, `has_non_null_geom`, `has_non_geo_srid`, `has_out_of_geo_bounds`) per block and globally for O(1) fault-parity gating.
  - Builds an in-memory flat `StrTree` (`node_capacity = 16`) plus `non_empty_row_ids` / `empty_row_ids`. If total footprint (tuples + tree) exceeds effective `work_mem`, `SpillResidentTuplesSplitByBudget()` splits resident rows into frame-aligned `SpillStream` blocks (`"spatial_join_build"`, respecting session `spill_compression` and `spill_scratch_pool`).
- **Probe Phase (`SpatialJoinProbeOp`)**:
  - **In-Memory Parallel Probe**: When `!state_->spilled`, runs morsel-driven lock-free parallel probing with relaxed atomic `build_matched[]` flags for `LEFT`/`FULL` unmatched build drain and worker-local `PreparedGeometryLruCache(256)`.
  - **Out-of-Core Block-Spill Probe**: When `state_->spilled`, buffers probe tuples in `probe_buf_`, cycles through spilled build blocks one at a time (rebuilding each block's `StrTree`), tracks `spilled_build_matched` / `probe_buf_matched_`, and drains unmatched build/probe rows cleanly.
  - **Antimeridian Deduplication & Residual Parity**: Deduplicates candidate build row IDs across 2-box `ST_DWithinSphere` splits and supports residual-first Branch B evaluation so multi-tenant mixed-SRID/out-of-bounds rows match `NestedLoopJoin` fault parity identically.

---

## 7. Telemetry (`pg_catalog.rocksql_spatial_indexes`)

`pg_catalog.rocksql_spatial_indexes` (`src/catalog/pg_catalog/rocksql_telemetry_views.cpp`, **19 columns**) exposes live per-index health:

`table_id`, `index_id`, `schema_name`, `table_name`, `index_name`, `artifact_id`, `state`, `opclass`, `node_capacity`, `applied_ts`, `visible_ts`, `lag_ts`, `live_items`, `empty_items`, `delta_versions`, `index_bytes`, `uniform_srid`, `compaction_count`, `reload_count`.
