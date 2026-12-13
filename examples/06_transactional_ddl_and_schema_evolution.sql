-- =============================================================================
-- 06_transactional_ddl_and_schema_evolution.sql — Transactional DDL & O(1) Alter
-- =============================================================================
-- What to watch:
--   1. True MVCC CatalogStore: CREATE / ALTER / DROP TABLE inside transactions
--      support full atomic COMMIT, ROLLBACK, and SAVEPOINT partial rollback.
--   2. O(1) Schema Evolution: ADD COLUMN (with constant default) and DROP COLUMN
--      update metadata only (RowCodec v2 `schema_history`) with zero data rewrite.
--   3. Online non-blocking columnar activation: `ALTER TABLE ... SET (columnar_replica = on)`
--      acquires only SHARE_UPDATE_EXCLUSIVE MDL without stalling OLTP traffic.
-- =============================================================================

DROP TABLE IF EXISTS ex_ddl_items;
DROP TABLE IF EXISTS ex_ddl_ghost;

-- -----------------------------------------------------------------------------
-- 1. Transactional CREATE TABLE + INSERT + ROLLBACK: table vanishes atomically
-- -----------------------------------------------------------------------------
BEGIN;
    CREATE TABLE ex_ddl_ghost (id INT PRIMARY KEY, label TEXT);
    INSERT INTO ex_ddl_ghost VALUES (1, 'ephemeral');
    SELECT * FROM ex_ddl_ghost;
ROLLBACK;

-- Confirm `ex_ddl_ghost` no longer exists in pg_catalog.pg_class
SELECT COUNT(*) AS ghost_table_exists
FROM pg_catalog.pg_class
WHERE relname = 'ex_ddl_ghost';

-- -----------------------------------------------------------------------------
-- 2. O(1) ADD / DROP COLUMN across 50,000 existing rows (zero table rewrite!)
-- -----------------------------------------------------------------------------
CREATE TABLE ex_ddl_items (
    item_id BIGINT PRIMARY KEY,
    name    TEXT NOT NULL,
    legacy  TEXT NOT NULL DEFAULT 'old_field'
);

-- Seed 50,000 rows encoded under schema v1
INSERT INTO ex_ddl_items (item_id, name)
SELECT g, 'item_' || g::TEXT
FROM generate_series(1, 50000) AS g;

-- Combine O(1) ADD COLUMN, O(1) DROP COLUMN, and a rolled-back SAVEPOINT DDL
BEGIN;
    ALTER TABLE ex_ddl_items ADD COLUMN discount NUMERIC(6, 2) NOT NULL DEFAULT 0.95;
    ALTER TABLE ex_ddl_items DROP COLUMN legacy;

    SAVEPOINT sp_ddl_test;
        ALTER TABLE ex_ddl_items ADD COLUMN mistake_col TEXT DEFAULT 'oops';
    ROLLBACK TO SAVEPOINT sp_ddl_test;
COMMIT;

-- Insert a new row under the evolved schema and read both old & new rows together
INSERT INTO ex_ddl_items (item_id, name, discount)
VALUES (50001, 'new_schema_item', 0.80);

SELECT item_id, name, discount
FROM ex_ddl_items
WHERE item_id IN (1, 25000, 50000, 50001)
ORDER BY item_id;

-- -----------------------------------------------------------------------------
-- 3. Online non-blocking activation of a native PAX columnar replica
-- -----------------------------------------------------------------------------
ALTER TABLE ex_ddl_items SET (columnar_replica = on, columnar_compression = 'zstd');

SELECT table_name, state, compression, live_rows, delta_rows
FROM pg_catalog.rocksql_columnar_replicas
WHERE table_name = 'ex_ddl_items';

-- Cleanup
DROP TABLE ex_ddl_items;
