-- =============================================================================
-- 03_optimizer_cbo_magic.sql — Cost-Based Optimizer & Physical Lowering Showcase
-- =============================================================================
-- What to watch in EXPLAIN (ANALYZE, BUFFERS):
--   1. Star-schema DPhyp join ordering + HashJoin Runtime Filter pushdown
--   2. Correlated EXISTS subquery automatic unnesting (Neumann-Kemper -> SEMI)
--   3. PartitionedTopN (bounded per-group Top-K heap without full sorting)
--   4. Index-Only MIN/MAX (single O(log N) backward seek)
--   5. LATERAL nearest-timestamp financial lookup lowered to native AsOfJoin
-- =============================================================================

DROP TABLE IF EXISTS ex_cbo_sales;
DROP TABLE IF EXISTS ex_cbo_products;
DROP TABLE IF EXISTS ex_cbo_stores;
DROP TABLE IF EXISTS ex_asof_trades;
DROP TABLE IF EXISTS ex_asof_quotes;

-- Build a compact star schema (products + stores + 50,000 sales rows)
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
-- 1. Star-schema join: DPhyp chooses small build sides and pushes Runtime
--    Filters (`rf_build=[rf#0/rf#1]`) directly into the fact-table SeqScan
--    (`rf_filtered=...`), eliminating ~99.6% of rows before probing!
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
-- 2. Correlated EXISTS subquery automatically decorrelated into a SEMI join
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
-- 3. PartitionedTopN: top 2 highest-quantity sales per store without a full
--    sort over all 50,000 rows (`PartitionedTopN [ROW_NUMBER, k=2, ...]`)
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
-- 4. Index-Only MIN/MAX: single backward covering seek (`Limit(1)`)
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT MAX(sale_ts) AS latest_sale_ts
FROM ex_cbo_sales;

-- -----------------------------------------------------------------------------
-- 5. LATERAL nearest-timestamp match automatically lowered to native AsOfJoin:
--    Match each trade to the latest quote for the same symbol at or before t_ts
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

-- Cleanup
DROP TABLE ex_cbo_sales;
DROP TABLE ex_cbo_products;
DROP TABLE ex_cbo_stores;
DROP TABLE ex_asof_trades;
DROP TABLE ex_asof_quotes;
