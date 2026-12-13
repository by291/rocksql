-- =============================================================================
-- 04_analytics_window_recursive.sql — 复杂分析 SQL：递归 CTE、多维汇总与滑动窗口
-- =============================================================================
-- 看点：
--   1. WITH RECURSIVE：组织架构层级遍历与汇报路径拼接
--   2. ROLLUP + FILTER (WHERE ...)：单次扫描完成多维小计/总计与条件聚合
--   3. 窗口函数与滑动帧：3 日移动平均、组内累计占比、同比/环比（LAG / LEAD）
-- =============================================================================

DROP TABLE IF EXISTS ex_org;
DROP TABLE IF EXISTS ex_daily_revenue;

-- -----------------------------------------------------------------------------
-- 1. WITH RECURSIVE：组织架构层级树展开
-- -----------------------------------------------------------------------------
CREATE TABLE ex_org (
    emp_id     INT PRIMARY KEY,
    name       TEXT NOT NULL,
    manager_id INT,
    dept       TEXT NOT NULL
);

INSERT INTO ex_org VALUES
    (1, 'Alice (CEO)',   NULL, 'Exec'),
    (2, 'Bob (VP Eng)',  1,    'Engineering'),
    (3, 'Carol (VP Ops)',1,    'Operations'),
    (4, 'Dave (Lead)',   2,    'Engineering'),
    (5, 'Eve (Eng)',     4,    'Engineering'),
    (6, 'Frank (Eng)',   4,    'Engineering'),
    (7, 'Grace (SRE)',   3,    'Operations');

WITH RECURSIVE hierarchy AS (
    SELECT emp_id,
           name,
           dept,
           0 AS depth,
           name AS path
    FROM ex_org
    WHERE manager_id IS NULL

    UNION ALL

    SELECT e.emp_id,
           e.name,
           e.dept,
           h.depth + 1,
           h.path || ' -> ' || e.name
    FROM ex_org e
    JOIN hierarchy h ON e.manager_id = h.emp_id
)
SELECT depth, emp_id, dept, path
FROM hierarchy
ORDER BY depth, emp_id;

-- -----------------------------------------------------------------------------
-- 2. ROLLUP + FILTER (WHERE ...)：一次扫描出多维汇总与高价值订单占比
-- -----------------------------------------------------------------------------
CREATE TABLE ex_daily_revenue (
    day_no  INT NOT NULL,
    region  TEXT NOT NULL,
    channel TEXT NOT NULL,
    revenue NUMERIC(12, 2) NOT NULL,
    PRIMARY KEY (day_no, region, channel)
);

INSERT INTO ex_daily_revenue VALUES
    (1, 'East', 'Web',    1200.00),
    (1, 'East', 'Mobile', 1800.00),
    (1, 'West', 'Web',     900.00),
    (1, 'West', 'Mobile', 1500.00),
    (2, 'East', 'Web',    1600.00),
    (2, 'East', 'Mobile', 2400.00),
    (2, 'West', 'Web',    1100.00),
    (2, 'West', 'Mobile', 2100.00),
    (3, 'East', 'Web',    2200.00),
    (3, 'East', 'Mobile', 2600.00),
    (3, 'West', 'Web',    1400.00),
    (3, 'West', 'Mobile', 2500.00);

SELECT COALESCE(region, 'ALL_REGIONS') AS region,
       COALESCE(channel, 'ALL_CHANNELS') AS channel,
       COUNT(*) AS rows_cnt,
       SUM(revenue) AS total_rev,
       SUM(revenue) FILTER (WHERE revenue >= 2000.00) AS high_value_rev
FROM ex_daily_revenue
GROUP BY ROLLUP (region, channel)
ORDER BY region, channel;

-- -----------------------------------------------------------------------------
-- 3. 窗口函数与滑动帧：按区域计算日营收累计、3 日移动平均与前一日差值
-- -----------------------------------------------------------------------------
WITH regional_daily AS (
    SELECT region,
           day_no,
           SUM(revenue) AS day_rev
    FROM ex_daily_revenue
    GROUP BY region, day_no
)
SELECT region,
       day_no,
       day_rev,
       SUM(day_rev) OVER (
           PARTITION BY region
           ORDER BY day_no
           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ) AS running_total,
       ROUND(
           AVG(day_rev) OVER (
               PARTITION BY region
               ORDER BY day_no
               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
           ),
           2
       ) AS moving_avg_3d,
       day_rev - COALESCE(
           LAG(day_rev, 1) OVER (PARTITION BY region ORDER BY day_no),
           day_rev
       ) AS delta_vs_prev_day
FROM regional_daily
ORDER BY region, day_no;

-- 清理示例表
DROP TABLE ex_org;
DROP TABLE ex_daily_revenue;
