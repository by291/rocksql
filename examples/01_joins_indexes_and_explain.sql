-- =============================================================================
-- 01_joins_indexes_and_explain.sql — 关联查询、二级索引与 EXPLAIN ANALYZE 对比
-- =============================================================================
-- 演示内容：
--   1. 经典电商「用户 + 订单」两表建模与数据生成（generate_series）
--   2. 建索引前：观察 SeqScan 全表扫描 + Sort
--   3. 建组合二级索引后：观察 IndexScan、Covering Index 与免排序 ORDER BY LIMIT
-- =============================================================================

DROP TABLE IF EXISTS ex_orders_basic;
DROP TABLE IF EXISTS ex_users_basic;

CREATE TABLE ex_users_basic (
    user_id BIGINT PRIMARY KEY,
    name    TEXT NOT NULL,
    tier    TEXT NOT NULL
);

CREATE TABLE ex_orders_basic (
    order_id   BIGINT PRIMARY KEY,
    user_id    BIGINT NOT NULL REFERENCES ex_users_basic (user_id),
    status     TEXT NOT NULL,
    amount     NUMERIC(12, 2) NOT NULL,
    created_at INT NOT NULL
);

-- 灌入 2,000 个用户和 20,000 条订单
INSERT INTO ex_users_basic (user_id, name, tier)
SELECT g, 'user_' || g::TEXT,
       CASE WHEN g % 10 = 0 THEN 'vip' ELSE 'standard' END
FROM generate_series(1, 2000) AS g;

INSERT INTO ex_orders_basic (order_id, user_id, status, amount, created_at)
SELECT g,
       ((g - 1) % 2000) + 1,
       CASE WHEN g % 7 = 0 THEN 'refunded' ELSE 'paid' END,
       ((g % 300) + 10) * 1.50,
       100000 + g
FROM generate_series(1, 20000) AS g;

ANALYZE ex_users_basic;
ANALYZE ex_orders_basic;

-- -----------------------------------------------------------------------------
-- 对比 1：按 user_id 查某用户最近 5 笔订单（建索引前 -> SeqScan + TopN）
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT order_id, status, amount, created_at
FROM ex_orders_basic
WHERE user_id = 42
ORDER BY created_at DESC
LIMIT 5;

-- 建立 (user_id, created_at DESC) 组合二级索引
CREATE INDEX idx_ex_orders_user_time
    ON ex_orders_basic (user_id, created_at DESC);

ANALYZE ex_orders_basic;

-- -----------------------------------------------------------------------------
-- 对比 2：完全相同的 SQL（建索引后 -> IndexScan 直接有序产出，Sort 被消除！）
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT order_id, status, amount, created_at
FROM ex_orders_basic
WHERE user_id = 42
ORDER BY created_at DESC
LIMIT 5;

-- -----------------------------------------------------------------------------
-- 对比 3：覆盖索引（仅查索引列 + 主键列，0 次回表读取！）
-- -----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
SELECT order_id, created_at
FROM ex_orders_basic
WHERE user_id = 42
ORDER BY created_at DESC
LIMIT 5;

-- -----------------------------------------------------------------------------
-- 4. 两表关联聚合：统计 VIP 用户的已支付订单总额 Top 5
-- -----------------------------------------------------------------------------
SELECT u.user_id,
       u.name,
       COUNT(*) AS paid_orders,
       SUM(o.amount) AS total_spent
FROM ex_users_basic u
JOIN ex_orders_basic o ON o.user_id = u.user_id
WHERE u.tier = 'vip' AND o.status = 'paid'
GROUP BY u.user_id, u.name
ORDER BY total_spent DESC, u.user_id ASC
LIMIT 5;

-- 清理示例表
DROP TABLE ex_orders_basic;
DROP TABLE ex_users_basic;
