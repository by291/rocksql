-- =============================================================================
-- 01_joins_indexes_and_explain.sql — Joins, Composite Indexes & EXPLAIN ANALYZE
-- =============================================================================
-- What to watch:
--   1. Classic users + orders schema populated with generate_series
--   2. Before indexing: SeqScan + TopN heap sort across 20,000 rows
--   3. After indexing: IndexScan with sort elimination (Limit only) and a
--      covering index scan (covering=true, zero base-table lookups)
-- =============================================================================

DROP SCHEMA IF EXISTS shop CASCADE;
CREATE SCHEMA shop;
SET search_path TO shop;

CREATE TABLE users (
    user_id BIGINT PRIMARY KEY,
    name    TEXT NOT NULL,
    tier    TEXT NOT NULL
);

CREATE TABLE orders (
    order_id   BIGINT PRIMARY KEY,
    user_id    BIGINT NOT NULL REFERENCES users (user_id),
    status     TEXT NOT NULL,
    amount     NUMERIC(12, 2) NOT NULL,
    created_at INT NOT NULL
);

-- Load 2,000 users and 20,000 orders
INSERT INTO users (user_id, name, tier)
SELECT g, 'user_' || g::TEXT,
       CASE WHEN g % 10 = 0 THEN 'vip' ELSE 'standard' END
FROM generate_series(1, 2000) AS g;

INSERT INTO orders (order_id, user_id, status, amount, created_at)
SELECT g,
       ((g - 1) % 2000) + 1,
       CASE WHEN g % 7 = 0 THEN 'refunded' ELSE 'paid' END,
       ((g % 300) + 10) * 1.50,
       100000 + g
FROM generate_series(1, 20000) AS g;

ANALYZE users;
ANALYZE orders;

-- -----------------------------------------------------------------------------
-- 1. Before index: fetch a user's 5 most recent orders (SeqScan + TopN)
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT order_id, status, amount, created_at
FROM orders
WHERE user_id = 42
ORDER BY created_at DESC
LIMIT 5;

-- Create a composite secondary index matching the filter + DESC sort order
CREATE INDEX idx_orders_user_time
    ON orders (user_id, created_at DESC);

ANALYZE orders;

-- -----------------------------------------------------------------------------
-- 2. After index: identical SQL now uses IndexScan + Limit (Sort eliminated!)
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT order_id, status, amount, created_at
FROM orders
WHERE user_id = 42
ORDER BY created_at DESC
LIMIT 5;

-- -----------------------------------------------------------------------------
-- 3. Covering index scan: only key + PK columns requested (covering=true,
--    zero base-table MultiGet lookups)
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT order_id, created_at
FROM orders
WHERE user_id = 42
ORDER BY created_at DESC
LIMIT 5;

-- -----------------------------------------------------------------------------
-- 4. Two-table join + aggregation: Top 5 VIP spenders on paid orders
-- -----------------------------------------------------------------------------
SELECT u.user_id,
       u.name,
       COUNT(*) AS paid_orders,
       SUM(o.amount) AS total_spent
FROM users u
JOIN orders o ON o.user_id = u.user_id
WHERE u.tier = 'vip' AND o.status = 'paid'
GROUP BY u.user_id, u.name
ORDER BY total_spent DESC, u.user_id ASC
LIMIT 5;

-- Cleanup
RESET search_path;
DROP SCHEMA shop CASCADE;
