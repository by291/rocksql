-- =============================================================================
-- 04_analytics_window_recursive.sql — Recursive CTEs, ROLLUP & Sliding Windows
-- =============================================================================
-- What to watch:
--   1. WITH RECURSIVE: org-chart hierarchy traversal & reporting-chain paths
--   2. ROLLUP + FILTER (WHERE ...): multi-dimensional subtotals & conditional
--      aggregation in a single pass
--   3. Sliding window frames: running totals, 3-day moving averages, and LAG
-- =============================================================================

DROP SCHEMA IF EXISTS analytics CASCADE;
CREATE SCHEMA analytics;
SET search_path TO analytics;

-- -----------------------------------------------------------------------------
-- 1. WITH RECURSIVE: traverse an organization hierarchy
-- -----------------------------------------------------------------------------
CREATE TABLE employees (
    emp_id     INT PRIMARY KEY,
    name       TEXT NOT NULL,
    manager_id INT,
    dept       TEXT NOT NULL
);

INSERT INTO employees VALUES
    (1, 'Alice (CEO)',    NULL, 'Exec'),
    (2, 'Bob (VP Eng)',   1,    'Engineering'),
    (3, 'Carol (VP Ops)', 1,    'Operations'),
    (4, 'Dave (Lead)',    2,    'Engineering'),
    (5, 'Eve (Eng)',      4,    'Engineering'),
    (6, 'Frank (Eng)',    4,    'Engineering'),
    (7, 'Grace (SRE)',    3,    'Operations');

WITH RECURSIVE hierarchy AS (
    SELECT emp_id,
           name,
           dept,
           0 AS depth,
           name AS path
    FROM employees
    WHERE manager_id IS NULL

    UNION ALL

    SELECT e.emp_id,
           e.name,
           e.dept,
           h.depth + 1,
           h.path || ' -> ' || e.name
    FROM employees e
    JOIN hierarchy h ON e.manager_id = h.emp_id
)
SELECT depth, emp_id, dept, path
FROM hierarchy
ORDER BY depth, emp_id;

-- -----------------------------------------------------------------------------
-- 2. ROLLUP + FILTER (WHERE ...): regional/channel rollups with high-value split
-- -----------------------------------------------------------------------------
CREATE TABLE daily_revenue (
    day_no  INT NOT NULL,
    region  TEXT NOT NULL,
    channel TEXT NOT NULL,
    revenue NUMERIC(12, 2) NOT NULL,
    PRIMARY KEY (day_no, region, channel)
);

INSERT INTO daily_revenue VALUES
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
FROM daily_revenue
GROUP BY ROLLUP (region, channel)
ORDER BY region, channel;

-- -----------------------------------------------------------------------------
-- 3. Sliding window frames: running total, 3-day moving average, and day-over-day delta
-- -----------------------------------------------------------------------------
WITH regional_daily AS (
    SELECT region,
           day_no,
           SUM(revenue) AS day_rev
    FROM daily_revenue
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

-- Cleanup
RESET search_path;
DROP SCHEMA analytics CASCADE;
