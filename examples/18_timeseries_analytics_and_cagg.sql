-- =============================================================================
-- 18_timeseries_analytics_and_cagg.sql
-- RockSQL Time-Series Stack: Analytics, PAX Codecs & Continuous Aggregates
-- =============================================================================
--
-- End-to-end runnable walkthrough covering Stages 3A, 3B, and 3C:
--   1. High-ingest `APPEND_ONLY` (`USING pax`) partitioned telemetry table
--      with Stage 3B lossless time-series codecs (`DELTA_OF_DELTA` + `ALP`).
--   2. Stage 3A analytics: `time_bucket`, `first()`/`last()`, and streaming
--      `time_bucket_gapfill` with `locf()` and `interpolate()`.
--   3. Stage 3C Incremental Continuous Aggregates (`CREATE MATERIALIZED VIEW
--      ... WITH (continuous = on, ...)`), `realtime = on` fusion, `EXPLAIN`
--      empty-branch elimination, incremental `REFRESH MATERIALIZED VIEW
--      CONCURRENTLY`, targeted `rocksql_refresh_continuous_aggregate`, and
--      `pg_catalog.rocksql_continuous_aggregates` / `rocksql_pax_encoding_stats`
--      observability.
-- =============================================================================

DROP MATERIALIZED VIEW IF EXISTS mv_sensor_hourly CASCADE;
DROP TABLE IF EXISTS sensor_readings CASCADE;

-- 1. Create a partitioned `APPEND_ONLY` (`USING pax`) raw telemetry table
--    sorted by `(device_id, ts)` for optimal ZoneMap pruning and Stage 3B
--    `DELTA_OF_DELTA` (timestamps) + `ALP` (decimal sensor floats) compression.
CREATE TABLE sensor_readings (
  ts        TIMESTAMP NOT NULL,
  device_id INT       NOT NULL,
  temp_c    DOUBLE PRECISION NOT NULL,
  humidity  DOUBLE PRECISION NOT NULL
) PARTITION BY RANGE (ts)
USING pax
WITH (
  partition_interval = '1 day',
  columnar_order_by  = 'device_id, ts',
  retention          = '3650 days'
);

-- Seed 48 hours of readings across 3 devices (skipping hour 02:00 on device 1
-- to demonstrate `time_bucket_gapfill` + `locf()` / `interpolate()`).
INSERT INTO sensor_readings
SELECT
  '2025-06-01 00:05:00'::timestamp + (g::text || ' hours')::interval,
  (g % 3) + 1,
  20.0 + ((g % 12) * 0.5),
  50.0 + ((g % 6) * 1.25)
FROM generate_series(0, 47) AS g
WHERE NOT (g = 3);

-- 2. Stage 3A Time-Series Analytics: `time_bucket`, `first()` / `last()`,
--    and `time_bucket_gapfill` with `locf()` and `interpolate()`.
SELECT
  device_id,
  first(temp_c, ts) AS open_temp,
  last(temp_c, ts)  AS close_temp,
  COUNT(*)          AS samples
FROM sensor_readings
GROUP BY device_id
ORDER BY device_id;

SELECT
  time_bucket_gapfill(
    '3 hours', ts,
    '2025-06-01 00:00:00'::timestamp,
    '2025-06-01 12:00:00'::timestamp
  ) AS bucket,
  AVG(temp_c)              AS raw_avg,
  locf(AVG(temp_c))        AS locf_temp,
  interpolate(AVG(temp_c)) AS interp_temp
FROM sensor_readings
WHERE device_id = 1
  AND ts >= '2025-06-01 00:00:00'
  AND ts <  '2025-06-01 12:00:00'
GROUP BY 1
ORDER BY 1;

-- 3. Stage 3C Incremental Continuous Aggregate backed by a hidden `TIERED`
--    range-partitioned rollup table (`pg_rocksql_internal.__cagg_*`).
CREATE MATERIALIZED VIEW mv_sensor_hourly WITH (
  continuous          = on,
  realtime            = on,
  refresh_interval    = '5 minutes',
  refresh_lag         = '0 seconds',
  partition_interval  = '1 day',
  columnar_tier_after = '7 days',
  retention           = '3650 days'
) AS
SELECT
  time_bucket('1 hour', ts) AS bucket,
  device_id,
  COUNT(*)                  AS sample_count,
  AVG(temp_c)               AS avg_temp,
  MIN(temp_c)               AS min_temp,
  MAX(temp_c)               AS max_temp
FROM sensor_readings
GROUP BY 1, 2
WITH NO DATA;

-- Materialize the first 24 hours explicitly so watermark W = 2025-06-02 00:00.
SELECT rocksql_refresh_continuous_aggregate(
  'mv_sensor_hourly',
  '2025-06-01 00:00:00'::timestamp,
  '2025-06-02 00:00:00'::timestamp
) AS refreshed_buckets;

-- 4. Inspect `EXPLAIN` dead-branch folding:
--    - Historical slice (`bucket < W`) folds away the raw source scan & Union.
--    - Live tail slice (`bucket >= W`) folds away the backing scan & Union.
EXPLAIN
SELECT bucket, device_id, avg_temp
FROM mv_sensor_hourly
WHERE bucket < '2025-06-02 00:00:00';

EXPLAIN
SELECT bucket, device_id, avg_temp
FROM mv_sensor_hourly
WHERE bucket >= '2025-06-02 00:00:00';

-- Real-time fusion seamlessly spans materialized history + live tail.
SELECT bucket, device_id, sample_count, avg_temp
FROM mv_sensor_hourly
WHERE device_id = 1
ORDER BY bucket
LIMIT 6;

-- 5. Late-arriving correction + incremental concurrent refresh.
INSERT INTO sensor_readings VALUES
  ('2025-06-01 00:35:00', 1, 25.0, 55.0),
  ('2025-06-03 00:15:00', 1, 21.5, 51.0);

REFRESH MATERIALIZED VIEW CONCURRENTLY mv_sensor_hourly;

-- 6. Observability via `pg_catalog.rocksql_continuous_aggregates` and
--    `pg_catalog.rocksql_pax_encoding_stats`.
SELECT
  view_name,
  source_table,
  bucket_width,
  realtime,
  is_populated,
  materialized_watermark,
  pending_dirty_ranges,
  backing_partitions
FROM pg_catalog.rocksql_continuous_aggregates
WHERE view_name = 'mv_sensor_hourly';

SELECT
  table_name,
  column_name,
  encoding,
  row_count,
  encoded_bytes,
  compressed_bytes,
  compression_ratio
FROM pg_catalog.rocksql_pax_encoding_stats
WHERE table_name LIKE 'sensor_readings%'
ORDER BY column_name, encoding;

-- Cleanup
DROP MATERIALIZED VIEW mv_sensor_hourly;
DROP TABLE sensor_readings;
