-- =============================================================================
-- 16_spatial_htap_gis_rtree_pax_join.sql
-- Full-Stack Spatial HTAP Showcase (Stages 1A–3B)
-- =============================================================================
-- Showcases RockSQL's native Spatial HTAP engine across OLTP LBS & OLAP GIS:
--   1. Native `GEOMETRY(Subtype, SRID)` Typmod & Hybrid Compute Kernel:
--      WKT / EWKT / GeoJSON / WKB constructors & formatters, 40-byte `RSG1`
--      fast-path point distances, WGS84 spherical meters (`ST_DistanceSphere`),
--      measurements (`ST_Area`, `ST_Perimeter`, `ST_Centroid`), `ST_Extent`,
--      and `TOAST` (`cf_blob`) externalization of high-vertex polygons.
--   2. Sidecar STR-Tree Spatial Index (`USING gist`, alias `USING rtree`):
--      Online backfill, `pg_catalog.pg_am` (`oid = 783`), `pg_get_indexdef`,
--      `pg_catalog.rocksql_spatial_indexes` observability, `ST_Intersects` /
--      `ST_DWithinSphere` pushdown, Best-First Iterative Filtered Exact KNN
--      (`WHERE ... ORDER BY geom <-> pt LIMIT k`), and MVCC RYOW + `SAVEPOINT`.
--   3. 2D Spatial Grid Histograms (`ANALYZE`) & PAX Two-Level Spatial ZoneMaps:
--      Index-free RowGroup + Mini-Block spatial pruning on `columnar_mode = 'replica'`
--      tables, with side-by-side `enable_columnar_scan = on/off` comparison.
--   4. Index-Free Native Parallel `SPATIAL_JOIN` & Typmod-Safe DPhyp Reordering:
--      Point-in-Polygon aggregations (`INNER` / `LEFT`), `EXISTS` / `NOT EXISTS`
--      (`SEMI` / `ANTI`), `ST_DWithinSphere` proximity joins, 3-way typmod-safe
--      join reordering, and `EXPLAIN (ANALYZE, BUFFERS)` `prepared_hits`
--      telemetry vs. `spatial.enable_join = off` (`NestedLoopJoin`).
-- =============================================================================

DROP SCHEMA IF EXISTS spatial_demo CASCADE;
CREATE SCHEMA spatial_demo;
SET search_path TO spatial_demo, public;

-- =============================================================================
-- 1. Schema, Typmod Enforcement, Geometry I/O, Measurements & `ST_Extent`
-- =============================================================================

CREATE TABLE macro_zones (
  zone_id   INT PRIMARY KEY,
  zone_name TEXT NOT NULL,
  geom      GEOMETRY(Polygon, 4326) NOT NULL
);

CREATE TABLE districts (
  district_id   INT PRIMARY KEY,
  district_name TEXT NOT NULL,
  tier          TEXT NOT NULL,
  geom          GEOMETRY(Polygon, 4326) NOT NULL
);

CREATE TABLE pois (
  poi_id   INT PRIMARY KEY,
  name     TEXT NOT NULL,
  category TEXT NOT NULL,
  rating   INT NOT NULL,
  geom     GEOMETRY(Point, 4326) NOT NULL
);

-- Populate 4 macro zones covering [116.0, 117.0] x [39.5, 40.5]
INSERT INTO macro_zones (zone_id, zone_name, geom) VALUES
  (1, 'southwest_metro', ST_MakeEnvelope(116.00, 39.50, 116.50, 40.00, 4326)),
  (2, 'southeast_metro', ST_MakeEnvelope(116.50, 39.50, 117.00, 40.00, 4326)),
  (3, 'northwest_metro', ST_MakeEnvelope(116.00, 40.00, 116.50, 40.50, 4326)),
  (4, 'northeast_metro', ST_MakeEnvelope(116.50, 40.00, 117.00, 40.50, 4326));

-- Populate 16 urban districts (4 x 4 grid) inside the city extent
INSERT INTO districts (district_id, district_name, tier, geom)
SELECT
  (gy * 4) + gx + 1,
  'district_' || ((gy * 4) + gx + 1)::TEXT,
  CASE WHEN (gx + gy) % 2 = 0 THEN 'core' ELSE 'suburb' END,
  ST_MakeEnvelope(
    116.00 + gx * 0.25 + 0.01,
    39.50  + gy * 0.25 + 0.01,
    116.00 + (gx + 1) * 0.25 - 0.01,
    39.50  + (gy + 1) * 0.25 - 0.01,
    4326
  )
FROM generate_series(0, 3) AS gy,
     generate_series(0, 3) AS gx;

-- Populate 2,000 realistic city POIs across 5 categories
INSERT INTO pois (poi_id, name, category, rating, geom)
SELECT
  g,
  'POI #' || g::TEXT,
  CASE (g % 5)
    WHEN 0 THEN 'cafe'
    WHEN 1 THEN 'restaurant'
    WHEN 2 THEN 'hotel'
    WHEN 3 THEN 'park'
    ELSE 'shop'
  END,
  (g % 5) + 1,
  ST_SetSRID(
    ST_MakePoint(
      116.02 + ((g * 37 + (g / 5) * 19) % 960) / 1000.0,
      39.52  + ((g * 53 + (g / 7) * 23) % 960) / 1000.0
    ),
    4326
  )
FROM generate_series(1, 2000) AS g;

-- Stage 1A / 1B: Constructors, EWKT/GeoJSON round-trip, distance & measurements
SELECT
  ST_AsText(ST_GeomFromGeoJSON('{"type":"Point","coordinates":[116.3974,39.9092]}')) AS from_geojson,
  ST_SRID(ST_GeomFromEWKT('SRID=4326;POINT(116.3974 39.9092)'))                      AS ewkt_srid,
  ST_GeometryType(geom)                                                               AS geom_type,
  ST_NPoints(geom)                                                                    AS vertices,
  round(ST_Area(geom)::NUMERIC, 6)                                                    AS area_deg2,
  round(ST_Perimeter(geom)::NUMERIC, 4)                                               AS perim_deg,
  ST_AsText(ST_Centroid(geom))                                                        AS centroid
FROM districts
WHERE district_id = 6;

-- Great-circle WGS84 spherical distance in meters (Beijing <-> Shanghai)
SELECT
  round(
    ST_DistanceSphere(
      ST_SetSRID(ST_MakePoint(116.397428, 39.909230), 4326),
      ST_SetSRID(ST_MakePoint(121.473701, 31.230416), 4326)
    )::NUMERIC / 1000.0,
    2
  ) AS beijing_to_shanghai_km;

-- Spatial bounding-box aggregate (`ST_Extent`) across all 2,000 POIs
SELECT ST_AsText(ST_Extent(geom)) AS city_poi_extent
FROM pois;

-- =============================================================================
-- 2. Sidecar STR-Tree Spatial Index (`USING gist`), Filtered KNN & MVCC RYOW
-- =============================================================================

-- `USING gist` is PostgreSQL/PostGIS canonical (`oid = 783`); `USING rtree` is
-- accepted as an alias that normalizes to `gist`.
CREATE INDEX idx_pois_geom ON pois USING gist (geom) WITH (node_capacity = 16);
ANALYZE pois;
ANALYZE districts;
ANALYZE macro_zones;

-- Inspect catalog registration & live Sidecar STR-Tree telemetry
SELECT amname, oid
FROM pg_catalog.pg_am
WHERE amname = 'gist';

SELECT relname, pg_get_indexdef(oid)
FROM pg_catalog.pg_class
WHERE relname = 'idx_pois_geom';

SELECT table_name, index_name, state, live_items, delta_versions, index_bytes, uniform_srid
FROM pg_catalog.rocksql_spatial_indexes
WHERE table_name = 'pois';

-- 2a. Selective spatial intersection (`ST_Intersects`) -> `SpatialIndexScan`
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS downtown_pois
FROM pois
WHERE ST_Intersects(geom, ST_MakeEnvelope(116.35, 39.85, 116.45, 39.95, 4326));

-- 2b. WGS84 spherical radius query (`ST_DWithinSphere`, 4 km) -> `SpatialIndexScan`
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS within_4km
FROM pois
WHERE ST_DWithinSphere(
  geom,
  ST_SetSRID(ST_MakePoint(116.40, 39.90), 4326),
  4000.0
);

-- 2c. Best-First Iterative Filtered Exact KNN (`WHERE ... ORDER BY <-> LIMIT 5`)
EXPLAIN (ANALYZE, BUFFERS)
SELECT
  poi_id,
  name,
  category,
  round(
    ST_DistanceSphere(geom, ST_SetSRID(ST_MakePoint(116.40, 39.90), 4326))::NUMERIC,
    1
  ) AS dist_meters
FROM pois
WHERE category = 'cafe'
ORDER BY geom <-> ST_SetSRID(ST_MakePoint(116.40, 39.90), 4326)
LIMIT 5;

-- 2d. Strict Transactional MVCC RYOW & SAVEPOINT Rollback over Sidecar STR-Tree
BEGIN;
  INSERT INTO pois (poi_id, name, category, rating, geom)
  VALUES (99999, 'Uncommitted Flagship Cafe', 'cafe', 5,
          ST_SetSRID(ST_MakePoint(116.400001, 39.900001), 4326));

  -- Immediately visible as the #1 nearest cafe inside the same transaction (RYOW)
  SELECT poi_id, name
  FROM pois
  WHERE category = 'cafe'
  ORDER BY geom <-> ST_SetSRID(ST_MakePoint(116.40, 39.90), 4326)
  LIMIT 1;

  SAVEPOINT sp_before_delete;
  DELETE FROM pois WHERE poi_id = 99999;

  -- Vanishes after DELETE inside the transaction
  SELECT COUNT(*) AS flagship_after_delete
  FROM pois
  WHERE ST_Intersects(geom, ST_MakeEnvelope(116.399, 39.899, 116.401, 39.901, 4326))
    AND poi_id = 99999;

  ROLLBACK TO SAVEPOINT sp_before_delete;

  -- Restored cleanly by SAVEPOINT rollback
  SELECT COUNT(*) AS flagship_after_sp_rollback
  FROM pois
  WHERE ST_Intersects(geom, ST_MakeEnvelope(116.399, 39.899, 116.401, 39.901, 4326))
    AND poi_id = 99999;
ROLLBACK;

-- =============================================================================
-- 3. PAX Columnar Two-Level Spatial ZoneMaps (Zero Spatial Index Required!)
-- =============================================================================
-- 16,384 spatially-clustered vehicle telemetry rows split into 2 RowGroups
-- (8,192 rows) x 2 Mini-Blocks (4,096 rows) = 4 disjoint geographic regions.

CREATE TABLE fleet_telemetry (
  event_id INT PRIMARY KEY,
  region   INT NOT NULL,
  speed    INT NOT NULL,
  payload  TEXT NOT NULL,
  geom     GEOMETRY(Point, 4326) NOT NULL
) WITH (
  columnar_mode = 'replica',
  columnar_compression = 'zstd',
  columnar_row_group_rows = 8192
);

INSERT INTO fleet_telemetry (event_id, region, speed, payload, geom)
SELECT
  g,
  (g - 1) / 4096,
  40 + (g % 60),
  'fleet_telemetry_frame_' || lpad((g % 1000)::TEXT, 4, '0'),
  ST_SetSRID(
    ST_MakePoint(
      100.0 + ((g - 1) / 4096) * 5.0 + ((g * 29) % 1000) / 1000.0,
      20.0  + ((g * 43) % 1000) / 1000.0
    ),
    4326
  )
FROM generate_series(1, 16384) AS g;

-- Flush in-memory DeltaStore to immutable Zstd `.pax` segments & collect 2D CBO stats
VACUUM;
ANALYZE fleet_telemetry;

SELECT table_name, state, live_rows, segment_count, compression
FROM pg_catalog.rocksql_columnar_replicas
WHERE table_name = 'fleet_telemetry';

-- Query targeting Region 3 ([115.2, 115.7] x [20.2, 20.7]): skips RowGroup 0
-- completely + skips Mini-Block 0 of RowGroup 1 (3 of 4 blocks pruned, 0 index!)
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS region3_hits, avg(speed) AS avg_speed
FROM fleet_telemetry
WHERE ST_Intersects(geom, ST_MakeEnvelope(115.2, 20.2, 115.7, 20.7, 4326));

-- Compare against RowStore SeqScan with `enable_columnar_scan = off`
SET enable_columnar_scan = off;
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS region3_hits, avg(speed) AS avg_speed
FROM fleet_telemetry
WHERE ST_Intersects(geom, ST_MakeEnvelope(115.2, 20.2, 115.7, 20.7, 4326));
RESET enable_columnar_scan;

-- =============================================================================
-- 4. Native Parallel `SPATIAL_JOIN` & Typmod-Safe 3-Way DPhyp Reordering
-- =============================================================================
-- Zero prebuilt spatial index required on `districts` or `macro_zones`!

SET max_parallel_workers_per_gather = 4;

-- 4a. Point-in-Polygon Aggregation (`SpatialJoin [INNER]` + `PreparedGeometry` cache)
EXPLAIN (ANALYZE, BUFFERS)
SELECT
  d.district_name,
  COUNT(*) AS poi_count,
  round(avg(p.rating)::NUMERIC, 2) AS avg_rating
FROM pois p
JOIN districts d ON ST_Within(p.geom, d.geom)
GROUP BY d.district_name
ORDER BY poi_count DESC, d.district_name
LIMIT 6;

-- 4b. Compare against `NestedLoopJoin` by toggling `spatial.enable_join = off`
SET spatial.enable_join = off;
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS total_matched_pois
FROM pois p
JOIN districts d ON ST_Within(p.geom, d.geom);
RESET spatial.enable_join;

-- 4c. `ANTI` Join (`NOT EXISTS`): POIs falling outside every district boundary
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS border_gap_pois
FROM pois p
WHERE NOT EXISTS (
  SELECT 1
  FROM districts d
  WHERE ST_Contains(d.geom, p.geom)
);

-- 4d. WGS84 Spherical Proximity Join (`ST_DWithinSphere`) between cafes & hotels
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS nearby_cafe_hotel_pairs
FROM (SELECT poi_id, geom FROM pois WHERE category = 'cafe') c
JOIN (SELECT poi_id, geom FROM pois WHERE category = 'hotel') h
  ON ST_DWithinSphere(c.geom, h.geom, 4000.0);

-- 4e. 3-Way Typmod-Safe Spatial Inner Join (`GEOMETRY(..., 4326)` -> DPhyp reorders!)
-- All three tables carry identical non-zero typmod SRID `4326`, so DPhyp freely
-- reorders `pois (2,000) JOIN districts (16) JOIN macro_zones (4)` to join the
-- smaller polygon layers first before probing 2,000 POIs.
EXPLAIN (ANALYZE, BUFFERS)
SELECT
  z.zone_name,
  COUNT(*) AS matched_pois
FROM pois p
JOIN districts d   ON ST_Within(p.geom, d.geom)
JOIN macro_zones z ON ST_Intersects(d.geom, z.geom)
GROUP BY z.zone_name
ORDER BY z.zone_name;

-- Clean up demo schema cleanly (retires Sidecar STR-Tree & PAX artifacts)
DROP SCHEMA spatial_demo CASCADE;
