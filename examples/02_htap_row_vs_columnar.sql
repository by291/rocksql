-- =============================================================================
-- 02_htap_row_vs_columnar.sql — 双引擎 HTAP：行存 OLTP 与 PAX 列存 OLAP 自动路由
-- =============================================================================
-- 看点：
--   1. 一张表同时拥有 RocksDB 行存（强一致事务主库）+ 原生 PAX 列存副本（Zstd 压缩）
--   2. OLTP 主键点查自动走零管线 RowStore 快路径（亚毫秒级）
--   3. 宽表分析聚合自动路由到 COLUMNAR_PAX，享受 ZoneMap 裁剪与延迟物化
--   4. 现场关闭 enable_columnar_scan 对比同一条分析 SQL 在行存 vs 列存的耗时与扫描量
--   5. 事务内未提交修改（RYOW）在列存扫描上依然 100% 强一致可见！
-- =============================================================================

DROP TABLE IF EXISTS ex_htap_events;

-- 1. 建一张 12 列的宽表并开启异步原生 PAX 列存副本
CREATE TABLE ex_htap_events (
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
    columnar_replica = on,
    columnar_compression = 'zstd',
    columnar_row_group_rows = 32768
);

-- 2. 灌入 100,000 行宽表数据（后台异步刷盘成 Zstd 压缩的 .pax 段）
INSERT INTO ex_htap_events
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

ANALYZE ex_htap_events;

-- 触发一次全局 VACUUM 将内存 DeltaStore 刷成磁盘 Zstd 压缩 .pax 段，方便直接观察压缩比与 ZoneMap 裁剪
VACUUM;

-- 3. 查看列存副本实时状态与 Zstd 压缩比（uncompressed_bytes vs compressed_bytes）
SELECT table_name,
       state,
       compression,
       live_rows,
       delta_rows,
       segment_count,
       uncompressed_bytes,
       compressed_bytes,
       lag_ts
FROM pg_catalog.rocksql_columnar_replicas
WHERE table_name = 'ex_htap_events';

-- -----------------------------------------------------------------------------
-- 4. OLTP 主键点查：自动走 RowStore 零管线快路径，不碰列存
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT event_id, tenant_id, region, amount
FROM ex_htap_events
WHERE event_id = 54321;

-- -----------------------------------------------------------------------------
-- 5. OLAP 宽表选择性聚合（默认开启列存）：
--    注意观察 EXPLAIN 中的 `storage=COLUMNAR_PAX` 与极低的执行耗时！
-- -----------------------------------------------------------------------------
SET enable_columnar_scan = on;

EXPLAIN (ANALYZE, BUFFERS)
SELECT region,
       COUNT(*) AS cnt,
       SUM(amount) AS total_amount,
       AVG(quantity) AS avg_qty
FROM ex_htap_events
WHERE event_day BETWEEN 80 AND 95
  AND tenant_id <= 20
GROUP BY region
ORDER BY total_amount DESC;

-- -----------------------------------------------------------------------------
-- 6. 同一条分析 SQL 强制切回行存对比（storage=ROW_ROCKSDB）
-- -----------------------------------------------------------------------------
SET enable_columnar_scan = off;

EXPLAIN (ANALYZE, BUFFERS)
SELECT region,
       COUNT(*) AS cnt,
       SUM(amount) AS total_amount,
       AVG(quantity) AS avg_qty
FROM ex_htap_events
WHERE event_day BETWEEN 80 AND 95
  AND tenant_id <= 20
GROUP BY region
ORDER BY total_amount DESC;

SET enable_columnar_scan = on;

-- -----------------------------------------------------------------------------
-- 7. Read-Your-Own-Writes（RYOW）强一致验证：
--    在未提交事务内写入一条新行，列存查询立刻准确看到该增量，回滚后立刻消失！
-- -----------------------------------------------------------------------------
BEGIN;
    INSERT INTO ex_htap_events VALUES (
        999999, 1, 'moon-base', 'cat_1', 1000000.00, 1, 90,
        'p1', 'p2', 'p3', 'p4', '{"live": true}'::jsonb
    );
    SELECT region, COUNT(*) AS cnt, SUM(amount) AS sum_amt
    FROM ex_htap_events
    WHERE region = 'moon-base'
    GROUP BY region;
ROLLBACK;

SELECT COUNT(*) AS moon_base_after_rollback
FROM ex_htap_events
WHERE region = 'moon-base';

-- 清理示例表
DROP TABLE ex_htap_events;
