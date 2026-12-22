-- =============================================================================
-- 02_htap_row_vs_columnar.sql — Dual-Engine HTAP: RowStore OLTP vs. PAX Columnar
-- =============================================================================
-- What to watch:
--   1. One table backed by both RocksDB RowStore (authoritative MVCC primary)
--      and an asynchronous native PAX columnar replica (Zstd compressed).
--   2. OLTP primary-key point lookups stay on the sub-millisecond RowStore path.
--   3. Selective wide-table aggregations automatically route to ColumnarScan
--      with ZoneMap RowGroup pruning and Mini-Block late materialization.
--   4. Toggle `enable_columnar_scan` off/on to compare RowStore vs. Columnar
--      execution time and storage bytes read side by side.
--   5. Uncommitted transaction writes (RYOW) remain 100% strongly consistent
--      on columnar scans and vanish cleanly on ROLLBACK.
-- =============================================================================

DROP SCHEMA IF EXISTS htap CASCADE;
CREATE SCHEMA htap;
SET search_path TO htap;

-- 1. Create a 12-column wide table with an opt-in native PAX columnar replica
CREATE TABLE events (
    event_id   BIGINT PRIMARY KEY,
    tenant_id  INT NOT NULL,
    region     TEXT NOT NULL,
    category   TEXT NOT NULL,
    amount     NUMERIC(18, 2) NOT NULL,
    quantity   INT NOT NULL,
    event_day  INT NOT NULL,
    pad1       TEXT NOT NULL,
    pad2       TEXT NOT NULL,
    pad3       TEXT NOT NULL,
    pad4       TEXT NOT NULL,
    payload    JSONB
) WITH (
    columnar_mode = 'replica',
    columnar_compression = 'zstd',
    columnar_row_group_rows = 32768
);

-- 2. Populate 100,000 wide rows
INSERT INTO events
SELECT g,
       (g % 200) + 1,
       CASE (g % 4)
           WHEN 0 THEN 'us-east'
           WHEN 1 THEN 'eu-west'
           WHEN 2 THEN 'ap-south'
           ELSE 'cn-north'
       END,
       'cat_' || ((g % 20) + 1)::TEXT,
       ((g % 500) + 1) * 1.25,
       (g % 10) + 1,
       (g / 1000) + 1,
       repeat('wide_payload_col1_', 4),
       repeat('wide_payload_col2_', 4),
       repeat('wide_payload_col3_', 4),
       repeat('wide_payload_col4_', 4),
       jsonb_build_object('src', 'demo', 'seq', g % 100)
FROM generate_series(1, 100000) AS g;

ANALYZE events;

-- Flush in-memory DeltaStore into immutable Zstd-compressed .pax segments so
-- we can immediately inspect compression ratio and ZoneMap RowGroup pruning.
VACUUM;

-- 3. Inspect live PAX replica health and compression ratio
SELECT schema_name,
       table_name,
       state,
       compression,
       live_rows,
       delta_rows,
       segment_count,
       uncompressed_bytes,
       compressed_bytes,
       lag_ts
FROM pg_catalog.rocksql_columnar_replicas
WHERE schema_name = 'htap'
  AND table_name = 'events';

-- -----------------------------------------------------------------------------
-- 4. OLTP primary-key point lookup: stays on RowStore (sub-millisecond)
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT event_id, tenant_id, region, amount
FROM events
WHERE event_id = 54321;

-- -----------------------------------------------------------------------------
-- 5. OLAP selective wide-table aggregation (columnar enabled by default):
--    Watch for `ColumnarScan [columnar_replica]`, ZoneMap `row_groups=...`,
--    `mini_blocks_skipped=...`, and tiny `pax_bytes`!
-- -----------------------------------------------------------------------------
SET enable_columnar_scan = on;

EXPLAIN (ANALYZE, BUFFERS)
SELECT region,
       COUNT(*) AS cnt,
       SUM(amount) AS total_amount,
       AVG(quantity) AS avg_qty
FROM events
WHERE event_day BETWEEN 80 AND 95
  AND tenant_id <= 20
GROUP BY region
ORDER BY total_amount DESC;

-- -----------------------------------------------------------------------------
-- 6. Identical analytical query forced onto RowStore (`SeqScan`) for comparison
-- -----------------------------------------------------------------------------
SET enable_columnar_scan = off;

EXPLAIN (ANALYZE, BUFFERS)
SELECT region,
       COUNT(*) AS cnt,
       SUM(amount) AS total_amount,
       AVG(quantity) AS avg_qty
FROM events
WHERE event_day BETWEEN 80 AND 95
  AND tenant_id <= 20
GROUP BY region
ORDER BY total_amount DESC;

SET enable_columnar_scan = on;

-- -----------------------------------------------------------------------------
-- 7. Read-Your-Own-Writes (RYOW) consistency on columnar scans:
--    Uncommitted writes appear immediately and disappear cleanly on ROLLBACK.
-- -----------------------------------------------------------------------------
BEGIN;
    INSERT INTO events VALUES (
        999999, 1, 'moon-base', 'cat_1', 1000000.00, 1, 90,
        'p1', 'p2', 'p3', 'p4', '{"live": true}'::jsonb
    );
    SELECT region, COUNT(*) AS cnt, SUM(amount) AS sum_amt
    FROM events
    WHERE region = 'moon-base'
    GROUP BY region;
ROLLBACK;

SELECT COUNT(*) AS moon_base_after_rollback
FROM events
WHERE region = 'moon-base';

-- Cleanup
RESET search_path;
DROP SCHEMA htap CASCADE;
