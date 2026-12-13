-- =============================================================================
-- 05_modern_types_jsonb_array_struct.sql — Modern PostgreSQL Data Types
-- =============================================================================
-- What to watch:
--   1. Binary JSONB: path extraction (-> / ->>), containment (@>), key check (?),
--      and dynamic construction (`jsonb_build_object`)
--   2. Typed ARRAYs: literals, containment (@>), LATERAL unnest, and array_agg
--   3. Composite STRUCT types (`CREATE TYPE ... AS (...)`) and field access
--   4. Exact NUMERIC(18, 4) and IANA timezone conversion (`AT TIME ZONE`)
-- =============================================================================

DROP TABLE IF EXISTS ex_modern_profiles;
DROP TYPE IF EXISTS ex_address_t;

-- 1. Define a composite STRUCT type
CREATE TYPE ex_address_t AS (
    city TEXT,
    zip  TEXT
);

-- 2. Create a table combining JSONB, ARRAY, STRUCT, NUMERIC, and TIMESTAMPTZ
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

-- 3. Zero-DOM JSONB extraction & containment + STRUCT field access + AT TIME ZONE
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

-- 4. Unnest ARRAY tags via LATERAL and aggregate matching users
SELECT tag,
       COUNT(*) AS user_cnt,
       array_agg(username) AS members
FROM ex_modern_profiles,
     LATERAL unnest(tags) AS t(tag)
GROUP BY tag
ORDER BY user_cnt DESC, tag ASC;

-- 5. Dynamically assemble JSONB API payloads
SELECT user_id,
       jsonb_build_object(
           'user', username,
           'city', (home_addr).city,
           'tier', attrs ->> 'plan',
           'has_htap_tag', (tags @> ARRAY['htap'])
       ) AS api_summary
FROM ex_modern_profiles
ORDER BY user_id;

-- Cleanup
DROP TABLE ex_modern_profiles;
DROP TYPE ex_address_t;
