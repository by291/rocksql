-- =============================================================================
-- 03_optimizer_cbo_magic.sql — CBO 优化器黑科技一览
-- =============================================================================
-- 看点（每条都可以直接从 EXPLAIN ANALYZE 看到对应的物理算子）：
--   1. 星型连接 DPhyp 重排 + HashJoin Runtime Filter（Bloom/MinMax 实时下推裁剪）
--   2. 关联子查询（EXISTS / NOT EXISTS）自动去相关为 SemiJoin / AntiJoin
--   3. LATERAL + ASOF Join（金融交易匹配最近一笔行情报价）
--   4. PartitionedTopN（每组取前 3 名，直接有界堆过滤而无需全量排序）
--   5. Index-Only MIN/MAX（单次 Seek O(log N) 秒出极值）
-- =============================================================================

DROP TABLE IF EXISTS ex_cbo_sales;
DROP TABLE IF EXISTS ex_cbo_products;
DROP TABLE IF EXISTS ex_cbo_stores;
DROP TABLE IF EXISTS ex_asof_trades;
DROP TABLE IF EXISTS ex_asof_quotes;

-- 构建小型星型模型（商品维表 + 门店维表 + 50,000 行销售事实表）
CREATE TABLE ex_cbo_products (
    product_id BIGINT PRIMARY KEY,
    brand      TEXT NOT NULL,
    unit_price NUMERIC(10, 2) NOT NULL
);

CREATE TABLE ex_cbo_stores (
    store_id BIGINT PRIMARY KEY,
    city     TEXT NOT NULL
);

CREATE TABLE ex_cbo_sales (
    sale_id    BIGINT PRIMARY KEY,
    product_id BIGINT NOT NULL,
    store_id   BIGINT NOT NULL,
    qty        INT NOT NULL,
    sale_ts    INT NOT NULL
);

INSERT INTO ex_cbo_products
SELECT g, 'brand_' || ((g % 25) + 1)::TEXT, ((g % 100) + 1) * 2.50
FROM generate_series(1, 500) AS g;

INSERT INTO ex_cbo_stores
SELECT g, 'city_' || ((g % 10) + 1)::TEXT
FROM generate_series(1, 50) AS g;

INSERT INTO ex_cbo_sales
SELECT g, ((g * 37) % 500) + 1, ((g / 17) % 50) + 1, (g % 5) + 1, 1000000 + g
FROM generate_series(1, 50000) AS g;

CREATE INDEX idx_ex_sales_ts ON ex_cbo_sales (sale_ts);

ANALYZE ex_cbo_products;
ANALYZE ex_cbo_stores;
ANALYZE ex_cbo_sales;

-- -----------------------------------------------------------------------------
-- 亮点 1：星型连接 DPhyp + Runtime Filter 裁剪
--   观察 EXPLAIN 中的 HashJoin build 侧自动选小表，并向大表扫描下推 Runtime Filter！
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT st.city,
       p.brand,
       COUNT(*) AS orders,
       SUM(s.qty * p.unit_price) AS revenue
FROM ex_cbo_sales s
JOIN ex_cbo_products p ON s.product_id = p.product_id
JOIN ex_cbo_stores st ON s.store_id = st.store_id
WHERE p.brand = 'brand_1'
  AND st.city = 'city_1'
GROUP BY st.city, p.brand;

-- -----------------------------------------------------------------------------
-- 亮点 2：关联子查询自动去相关（Neumann-Kemper Unnesting -> Hash SemiJoin）
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT p.product_id, p.brand
FROM ex_cbo_products p
WHERE EXISTS (
    SELECT 1
    FROM ex_cbo_sales s
    WHERE s.product_id = p.product_id
      AND s.qty = 5
      AND s.store_id = 1
)
ORDER BY p.product_id
LIMIT 10;

-- -----------------------------------------------------------------------------
-- 亮点 3：PartitionedTopN — 每家门店销量最高的 2 笔订单（免全排序！）
--   观察 EXPLAIN 中出现 `PartitionedTopN` 算子而非全表 Sort + Window！
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT store_id, sale_id, qty, rn
FROM (
    SELECT store_id,
           sale_id,
           qty,
           ROW_NUMBER() OVER (
               PARTITION BY store_id
               ORDER BY qty DESC, sale_id DESC
           ) AS rn
    FROM ex_cbo_sales
) ranked
WHERE rn <= 2
ORDER BY store_id, rn
LIMIT 10;

-- -----------------------------------------------------------------------------
-- 亮点 4：Index-Only MIN/MAX（单次索引 Seek，无需扫 50,000 行）
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT MAX(sale_ts) AS latest_sale_ts
FROM ex_cbo_sales;

-- -----------------------------------------------------------------------------
-- 亮点 5：LATERAL + ASOF Join（金融行情就近时间戳匹配）
--   为每笔成交找到「同股票、时间戳 <= 成交时间」的最近一笔报价！
-- -----------------------------------------------------------------------------
CREATE TABLE ex_asof_quotes (
    quote_id BIGINT PRIMARY KEY,
    symbol   TEXT NOT NULL,
    q_ts     INT NOT NULL,
    bid      NUMERIC(10, 2) NOT NULL
);

CREATE TABLE ex_asof_trades (
    trade_id BIGINT PRIMARY KEY,
    symbol   TEXT NOT NULL,
    t_ts     INT NOT NULL,
    shares   INT NOT NULL
);

INSERT INTO ex_asof_quotes VALUES
    (1, 'AAPL', 100, 189.50),
    (2, 'AAPL', 105, 190.10),
    (3, 'AAPL', 120, 191.00),
    (4, 'NVDA', 100, 125.00),
    (5, 'NVDA', 110, 126.80);

INSERT INTO ex_asof_trades VALUES
    (1, 'AAPL', 102, 50),
    (2, 'AAPL', 118, 20),
    (3, 'NVDA', 115, 100);

ANALYZE ex_asof_quotes;
ANALYZE ex_asof_trades;

EXPLAIN (ANALYZE, BUFFERS)
SELECT t.trade_id, t.symbol, t.t_ts, q.q_ts AS matched_quote_ts, q.bid
FROM ex_asof_trades t
LEFT JOIN LATERAL (
    SELECT q.q_ts, q.bid
    FROM ex_asof_quotes q
    WHERE q.symbol = t.symbol
      AND q.q_ts <= t.t_ts
    ORDER BY q.q_ts DESC
    LIMIT 1
) q ON true
ORDER BY t.trade_id;

-- 清理示例表
DROP TABLE ex_cbo_sales;
DROP TABLE ex_cbo_products;
DROP TABLE ex_cbo_stores;
DROP TABLE ex_asof_trades;
DROP TABLE ex_asof_quotes;
