-- =============================================================================
-- 17_partitioning_and_three_mode_columnar.sql
-- Declarative Partitioning & Three-Mode Columnar Storage Showcase
-- =============================================================================
-- Showcases RockSQL's full Declarative Partitioning & Columnar Storage stack:
--   1. Declarative Partitioning (`RANGE` / `LIST` / `HASH`), `DEFAULT`
--      partitions, automatic `INSERT` tuple routing, cross-partition `UPDATE`
--      row movement, zero-copy `ATTACH` / `DETACH PARTITION`, and CBO static
--      partition pruning (`EXPLAIN (ANALYZE)`).
--   2. Automatic Time-Interval Partitioning & TTL Lifecycle:
--      `partition_interval`, `partition_precreate`, `retention`,
--      on-demand child partition auto-creation, and `pg_inherits` inspection.
--   3. Sort-Key Clustering (`columnar_order_by`) & PAX ZoneMap Pruning:
--      Side-by-side comparison of unclustered vs. `columnar_order_by = 'ts'`
--      PAX segments after `VACUUM` + `ANALYZE`, pruning RowGroups & Mini-Blocks
--      without any secondary index.
--   4. Tiered Hot/Cold Storage (`columnar_mode = 'tiered'`):
--      Online seal to authoritative `COLD` PAX (`SET (columnar_tier = 'cold')`),
--      live OLTP `INSERT`/`UPDATE`/`DELETE` overlay into `S_patch` + lazy
--      `PaxPkBloomFilter` point lookups, seamless Cold+Hot cross-partition
--      scans, targeted `VACUUM <table>;` patch re-compaction, and online thaw
--      back to `HOT`.
--   5. Direct-to-PAX Append-Only Engine (`USING pax`):
--      `pg_catalog.pg_am` (`pax`, `oid = 3301`), adaptive dual-path ingest
--      (small OLTP writes -> `S_stage`; bulk `>= 4,096`-row inserts -> Direct
--      PAX with zero RocksDB double-write), three-layer MVCC scan (`L_pax` +
--      `S_stage` + RYOW) with `stage_rows_scanned` telemetry, targeted
--      `VACUUM <table>;` flush & L2 compaction, and unified
--      `pg_catalog.rocksql_columnar_tables` observability across all 3 modes.
-- =============================================================================

DROP SCHEMA IF EXISTS part_col_demo CASCADE;
CREATE SCHEMA part_col_demo;
SET search_path TO part_col_demo, public;

-- =============================================================================
-- 1. Declarative Partitioning (`RANGE` / `LIST` / `HASH`), Routing & Pruning
-- =============================================================================

CREATE TABLE orders_part (
  order_id   BIGINT NOT NULL,
  region     TEXT   NOT NULL,
  order_day  DATE   NOT NULL,
  amount     DOUBLE PRECISION NOT NULL,
  PRIMARY KEY (order_id, order_day)
) PARTITION BY RANGE (order_day);

CREATE TABLE orders_2026_q1 PARTITION OF orders_part
  FOR VALUES FROM ('2026-01-01') TO ('2026-04-01');
CREATE TABLE orders_2026_q2 PARTITION OF orders_part
  FOR VALUES FROM ('2026-04-01') TO ('2026-07-01');
CREATE TABLE orders_2026_q3 PARTITION OF orders_part
  FOR VALUES FROM ('2026-07-01') TO ('2026-10-01');
CREATE TABLE orders_default PARTITION OF orders_part DEFAULT;

-- Automatic tuple routing across Q1, Q2, Q3, and DEFAULT partitions
INSERT INTO orders_part (order_id, region, order_day, amount)
SELECT
  g,
  CASE (g % 4)
    WHEN 0 THEN 'us-east'
    WHEN 1 THEN 'eu-west'
    WHEN 2 THEN 'ap-south'
    ELSE 'us-west'
  END,
  DATE '2026-01-01' + ((g * 7) % 360),
  round(((g % 250) + 12.50)::NUMERIC, 2)::DOUBLE PRECISION
FROM generate_series(1, 2000) AS g;

-- Cross-partition `UPDATE` automatically moves the row from Q1 into Q3
UPDATE orders_part
SET order_day = DATE '2026-08-15', amount = 999.99
WHERE order_id = 1 AND order_day = DATE '2026-01-08';

-- Verify per-partition distribution
SELECT
  'q1' AS part, COUNT(*) AS rows FROM orders_2026_q1
UNION ALL
SELECT 'q2', COUNT(*) FROM orders_2026_q2
UNION ALL
SELECT 'q3', COUNT(*) FROM orders_2026_q3
UNION ALL
SELECT 'default', COUNT(*) FROM orders_default
ORDER BY part;

ANALYZE orders_part;

-- Static CBO partition pruning: touches ONLY `orders_2026_q2`
EXPLAIN (ANALYZE)
SELECT region, COUNT(*) AS cnt, round(SUM(amount)::NUMERIC, 2) AS revenue
FROM orders_part
WHERE order_day >= DATE '2026-04-10' AND order_day < DATE '2026-05-01'
GROUP BY region
ORDER BY region;

-- Zero-copy `DETACH` & re-`ATTACH` of a partition
ALTER TABLE orders_part DETACH PARTITION orders_2026_q3;
SELECT COUNT(*) AS detached_q3_rows FROM orders_2026_q3;

ALTER TABLE orders_part ATTACH PARTITION orders_2026_q3
  FOR VALUES FROM ('2026-07-01') TO ('2026-10-01');

-- Quick `LIST` and `HASH` partitioning examples
CREATE TABLE region_events (
  id     INT  NOT NULL,
  region TEXT NOT NULL,
  val    INT  NOT NULL
) PARTITION BY LIST (region);

CREATE TABLE region_events_amer PARTITION OF region_events FOR VALUES IN ('us', 'ca');
CREATE TABLE region_events_emea PARTITION OF region_events FOR VALUES IN ('eu', 'uk');

INSERT INTO region_events VALUES (1, 'us', 10), (2, 'eu', 20), (3, 'uk', 30);

CREATE TABLE hash_buckets (
  user_id INT NOT NULL,
  score   INT NOT NULL
) PARTITION BY HASH (user_id);

CREATE TABLE hash_buckets_0 PARTITION OF hash_buckets FOR VALUES WITH (MODULUS 2, REMAINDER 0);
CREATE TABLE hash_buckets_1 PARTITION OF hash_buckets FOR VALUES WITH (MODULUS 2, REMAINDER 1);

INSERT INTO hash_buckets SELECT g, g * 10 FROM generate_series(1, 200) AS g;
SELECT COUNT(*) AS total_hashed_rows FROM hash_buckets;

-- =============================================================================
-- 2. Automatic Time-Interval Partitioning & TTL Metadata
-- =============================================================================

CREATE TABLE sensor_stream (
  ts        TIMESTAMPTZ NOT NULL,
  sensor_id INT         NOT NULL,
  temp_c    DOUBLE PRECISION NOT NULL
) PARTITION BY RANGE (ts)
WITH (
  partition_interval  = '1 day',
  partition_precreate = 2,
  retention           = '30 days'
);

-- Inserting rows across 3 distinct days auto-creates 3 daily partitions on demand
INSERT INTO sensor_stream (ts, sensor_id, temp_c) VALUES
  ('2026-06-01 08:15:00+00', 101, 22.4),
  ('2026-06-01 14:30:00+00', 102, 24.1),
  ('2026-06-02 09:00:00+00', 101, 23.0),
  ('2026-06-03 18:45:00+00', 103, 21.8);

-- Inspect auto-created child partitions via `pg_inherits` & `pg_class`
SELECT
  c.relname AS child_partition,
  pg_get_expr(c.relpartbound, c.oid) AS partition_bound
FROM pg_catalog.pg_inherits i
JOIN pg_catalog.pg_class p ON p.oid = i.inhparent
JOIN pg_catalog.pg_class c ON c.oid = i.inhrelid
WHERE p.relname = 'sensor_stream'
ORDER BY c.relname;

-- =============================================================================
-- 3. Sort-Key Clustering (`columnar_order_by`) & PAX ZoneMap Pruning
-- =============================================================================

CREATE TABLE events_unsorted (
  id       INT PRIMARY KEY,
  ts       BIGINT NOT NULL,
  host_id  INT    NOT NULL,
  latency  DOUBLE PRECISION NOT NULL,
  payload  TEXT   NOT NULL
) WITH (columnar_mode = 'replica');

CREATE TABLE events_clustered (
  id       INT PRIMARY KEY,
  ts       BIGINT NOT NULL,
  host_id  INT    NOT NULL,
  latency  DOUBLE PRECISION NOT NULL,
  payload  TEXT   NOT NULL
) WITH (
  columnar_mode     = 'replica',
  columnar_order_by = 'ts, host_id'
);

-- Insert 24,576 rows in scrambled timestamp order (3 RowGroups / 6 Mini-Blocks)
INSERT INTO events_unsorted
SELECT
  g,
  ((g * 7919) % 24576)::BIGINT,
  (g % 64) + 1,
  ((g % 500) / 10.0)::DOUBLE PRECISION,
  'event_payload_' || (g % 100)::TEXT
FROM generate_series(1, 24576) AS g;

INSERT INTO events_clustered
SELECT id, ts, host_id, latency, payload FROM events_unsorted;

-- `VACUUM` flushes/clusters PAX segments; `ANALYZE` updates CBO histograms
VACUUM;
ANALYZE events_unsorted;
ANALYZE events_clustered;

-- Unclustered PAX scan: scrambled `ts` spans every RowGroup -> 0 pruned
EXPLAIN (ANALYZE)
SELECT COUNT(*) AS cnt, round(AVG(latency)::NUMERIC, 2) AS avg_lat
FROM events_unsorted
WHERE ts BETWEEN 1000 AND 1250;

-- Clustered `columnar_order_by = 'ts, host_id'` PAX scan: ZoneMap prunes
-- ~90%+ of RowGroups & Mini-Blocks without any B-Tree index!
EXPLAIN (ANALYZE)
SELECT COUNT(*) AS cnt, round(AVG(latency)::NUMERIC, 2) AS avg_lat
FROM events_clustered
WHERE ts BETWEEN 1000 AND 1250;

-- =============================================================================
-- 4. Tiered Hot/Cold Storage (`columnar_mode = 'tiered'`)
-- =============================================================================

CREATE TABLE metrics_tiered (
  metric_id BIGINT      NOT NULL,
  ts        TIMESTAMPTZ NOT NULL,
  host_id   INT         NOT NULL,
  cpu_pct   DOUBLE PRECISION NOT NULL,
  PRIMARY KEY (metric_id, ts)
) PARTITION BY RANGE (ts)
WITH (
  columnar_mode       = 'tiered',
  columnar_order_by   = 'ts',
  columnar_tier_after = '7 days'
);

CREATE TABLE metrics_tiered_jan PARTITION OF metrics_tiered
  FOR VALUES FROM ('2026-01-01 00:00:00+00') TO ('2026-02-01 00:00:00+00');
CREATE TABLE metrics_tiered_feb PARTITION OF metrics_tiered
  FOR VALUES FROM ('2026-02-01 00:00:00+00') TO ('2026-03-01 00:00:00+00');

INSERT INTO metrics_tiered (metric_id, ts, host_id, cpu_pct)
SELECT
  g,
  TIMESTAMPTZ '2026-01-01 00:00:00+00' + ((g % 30) * INTERVAL '1 day'),
  (g % 32) + 1,
  15.0 + (g % 70)
FROM generate_series(1, 5000) AS g;

INSERT INTO metrics_tiered (metric_id, ts, host_id, cpu_pct)
SELECT
  5000 + g,
  TIMESTAMPTZ '2026-02-01 00:00:00+00' + ((g % 25) * INTERVAL '1 day'),
  (g % 32) + 1,
  20.0 + (g % 60)
FROM generate_series(1, 5000) AS g;

-- Online seal of January partition from HOT (RocksDB) -> COLD (authoritative PAX)
ALTER TABLE metrics_tiered_jan SET (columnar_tier = 'cold');

-- Live OLTP mutations continue working on the sealed COLD partition via `S_patch`
-- and lazy `PaxPkBloomFilter` point lookups!
UPDATE metrics_tiered
SET cpu_pct = 99.5
WHERE metric_id = 42 AND ts = TIMESTAMPTZ '2026-01-13 00:00:00+00';

DELETE FROM metrics_tiered
WHERE metric_id = 43 AND ts = TIMESTAMPTZ '2026-01-14 00:00:00+00';

INSERT INTO metrics_tiered VALUES
  (99999, '2026-01-15 12:00:00+00', 7, 88.8);

-- Cross-partition analytical query transparently fuses COLD PAX + `S_patch` + HOT
EXPLAIN (ANALYZE)
SELECT
  CASE WHEN ts < TIMESTAMPTZ '2026-02-01 00:00:00+00' THEN 'jan_cold' ELSE 'feb_hot' END AS bucket,
  COUNT(*) AS rows,
  round(AVG(cpu_pct)::NUMERIC, 2) AS avg_cpu
FROM metrics_tiered
GROUP BY 1
ORDER BY 1;

-- Targeted `VACUUM metrics_tiered_jan;` compacts `S_patch` back into pure PAX
VACUUM metrics_tiered_jan;

-- Online thaw back to HOT if heavy OLTP updates resume
ALTER TABLE metrics_tiered_jan SET (columnar_tier = 'hot');
ALTER TABLE metrics_tiered_jan SET (columnar_tier = 'cold');

-- =============================================================================
-- 5. Direct-to-PAX Append-Only Engine (`USING pax`) & Unified Telemetry
-- =============================================================================

-- Verify built-in `pax` Table Access Method in `pg_catalog.pg_am` (`oid = 3301`)
SELECT oid, amname, amtype
FROM pg_catalog.pg_am
WHERE amname IN ('heap', 'pax')
ORDER BY oid;

CREATE TABLE telemetry_ao (
  ts       TIMESTAMPTZ NOT NULL,
  host_id  INT         NOT NULL,
  status   INT         NOT NULL,
  bytes_in BIGINT      NOT NULL,
  msg      TEXT        NOT NULL
) PARTITION BY RANGE (ts)
USING pax
WITH (
  columnar_order_by  = 'ts, host_id',
  partition_interval = '1 day'
);

-- 5a. Bulk `INSERT ... SELECT` (`8,192` rows >= `pax_direct_write_min_rows = 4,096`):
--     writes directly to sorted `.pax` segments with ZERO RocksDB `cf_data` write!
INSERT INTO telemetry_ao (ts, host_id, status, bytes_in, msg)
SELECT
  TIMESTAMPTZ '2026-06-10 00:00:00+00' + ((g % 86400) * INTERVAL '1 second'),
  (g % 64) + 1,
  CASE WHEN g % 20 = 0 THEN 500 ELSE 200 END,
  (g % 4096) * 16,
  'bulk_direct_pax_' || (g % 50)::TEXT
FROM generate_series(1, 8192) AS g;

-- 5b. Small OLTP micro-batch (`5` rows < `4,096`): lands in fast RocksDB `S_stage`
INSERT INTO telemetry_ao (ts, host_id, status, bytes_in, msg) VALUES
  ('2026-06-10 23:59:55+00', 1, 200, 1024, 'realtime_stage_1'),
  ('2026-06-10 23:59:56+00', 2, 503, 2048, 'realtime_stage_2'),
  ('2026-06-10 23:59:57+00', 3, 200, 512,  'realtime_stage_3'),
  ('2026-06-10 23:59:58+00', 4, 200, 768,  'realtime_stage_4'),
  ('2026-06-10 23:59:59+00', 5, 500, 4096, 'realtime_stage_5');

ANALYZE telemetry_ao;

-- Three-layer MVCC scan (`L_pax` + `S_stage` + RYOW) with `stage_rows_scanned`
EXPLAIN (ANALYZE)
SELECT status, COUNT(*) AS reqs, SUM(bytes_in) AS total_bytes
FROM telemetry_ao
WHERE ts >= TIMESTAMPTZ '2026-06-10 00:00:00+00'
  AND ts <  TIMESTAMPTZ '2026-06-11 00:00:00+00'
GROUP BY status
ORDER BY status;

-- Targeted `VACUUM telemetry_ao;` flushes `S_stage` -> `.pax` and compacts L2
VACUUM telemetry_ao;

-- Unified `pg_catalog.rocksql_columnar_tables` across all 3 modes:
-- `replica`, `tiered` (`hot`/`cold`), and `append_only` (`USING pax`)
SELECT
  table_name,
  columnar_mode,
  storage_tier,
  ledger_segments,
  total_rows,
  patch_rows,
  pax_disk_bytes,
  order_by
FROM pg_catalog.rocksql_columnar_tables
WHERE schema_name = 'part_col_demo'
ORDER BY columnar_mode, table_name;

-- Clean up demo schema cleanly
DROP SCHEMA part_col_demo CASCADE;
RESET search_path;
