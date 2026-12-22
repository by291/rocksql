-- =============================================================================
-- benchmarks/wire/init_oltp.sql — Layer 3 Live TCP OLTP Schema & Seed Loader
-- =============================================================================
-- RockSQL does not support PostgreSQL `fillfactor` storage parameters, so
-- `pgbench -i` cannot be used directly. This script initializes `wire_accounts`
-- using standard SQL `generate_series` and collects optimizer statistics via
-- `ANALYZE`.
--
-- Parameterized by `:scale_rows` (50,000 quick / 200,000 standard / 1,000,000 large).
-- =============================================================================

DROP TABLE IF EXISTS wire_accounts;

CREATE TABLE wire_accounts (
    aid BIGINT PRIMARY KEY,
    abalance BIGINT NOT NULL,
    filler TEXT NOT NULL
);

INSERT INTO wire_accounts (aid, abalance, filler)
SELECT
    CAST(g AS BIGINT),
    CAST(10000 AS BIGINT),
    'wire_' || CAST(g AS TEXT) || '_' || repeat('x', 48)
FROM generate_series(1, :scale_rows) AS g;

ANALYZE wire_accounts;
