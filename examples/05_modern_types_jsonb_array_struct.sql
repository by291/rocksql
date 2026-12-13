-- =============================================================================
-- 05_modern_types_jsonb_array_struct.sql — 现代 PostgreSQL 数据类型实战
-- =============================================================================
-- 看点：
--   1. 二进制 JSONB：路径提取 (-> / ->>)、包含判断 (@>)、键存在 (?)、动态构造
--   2. 强类型 ARRAY：数组字面量、包含查询 (@>)、unnest 展开与 array_agg 聚合
--   3. 自定义复合类型 STRUCT（CREATE TYPE ... AS (...)）与字段访问
--   4. 高精度 NUMERIC(18, 4) 与 TIMESTAMPTZ 跨时区转换（AT TIME ZONE）
-- =============================================================================

DROP TABLE IF EXISTS ex_modern_profiles;
DROP TYPE IF EXISTS ex_address_t;

-- 1. 定义复合类型（STRUCT）
CREATE TYPE ex_address_t AS (
    city TEXT,
    zip  TEXT
);

-- 2. 建表：一表集成 JSONB、ARRAY、STRUCT、NUMERIC、TIMESTAMPTZ
CREATE TABLE ex_modern_profiles (
    user_id    BIGINT PRIMARY KEY,
    username   TEXT NOT NULL,
    balance    NUMERIC(18, 4) NOT NULL,
    tags       TEXT[] NOT NULL,
    home_addr  ex_address_t NOT NULL,
    attrs      JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

INSERT INTO ex_modern_profiles VALUES
    (
        1,
        'alice',
        12345.6789,
        ARRAY['htap', 'cpp', 'database'],
        ROW('Shanghai', '200000')::ex_address_t,
        '{"plan": "pro", "score": 98, "features": {"columnar": true, "ssi": true}}'::jsonb,
        '2026-06-01 08:00:00+00'::timestamptz
    ),
    (
        2,
        'bob',
        987.5000,
        ARRAY['sql', 'analytics'],
        ROW('Tokyo', '100-0001')::ex_address_t,
        '{"plan": "free", "score": 82, "features": {"columnar": false, "ssi": true}}'::jsonb,
        '2026-06-01 08:00:00+00'::timestamptz
    ),
    (
        3,
        'carol',
        54321.1250,
        ARRAY['htap', 'analytics', 'oltp'],
        ROW('San Francisco', '94105')::ex_address_t,
        '{"plan": "enterprise", "score": 95, "features": {"columnar": true, "ssi": true}}'::jsonb,
        '2026-06-01 08:00:00+00'::timestamptz
    );

-- 3. 二进制 JSONB 零 DOM 路径提取 + 包含查询 (@>) + STRUCT 字段提取 + 跨时区展示
SELECT username,
       balance,
       (home_addr).city AS city,
       attrs ->> 'plan' AS plan_tier,
       (attrs -> 'features' ->> 'columnar') AS columnar_enabled,
       updated_at AT TIME ZONE 'Asia/Shanghai' AS shanghai_local_time,
       updated_at AT TIME ZONE 'America/Los_Angeles' AS sf_local_time
FROM ex_modern_profiles
WHERE attrs @> '{"features": {"columnar": true}}'::jsonb
  AND attrs ? 'score'
ORDER BY user_id;

-- 4. ARRAY 包含查询 (@>) + unnest 展开统计热门标签
SELECT tag,
       COUNT(*) AS user_cnt,
       array_agg(username) AS members
FROM ex_modern_profiles,
     LATERAL unnest(tags) AS t(tag)
GROUP BY tag
ORDER BY user_cnt DESC, tag ASC;

-- 5. 动态构造 JSONB 响应对象
SELECT user_id,
       jsonb_build_object(
           'user', username,
           'city', (home_addr).city,
           'tier', attrs ->> 'plan',
           'has_htap_tag', (tags @> ARRAY['htap'])
       ) AS api_summary
FROM ex_modern_profiles
ORDER BY user_id;

-- 清理示例表与自定义类型
DROP TABLE ex_modern_profiles;
DROP TYPE ex_address_t;
