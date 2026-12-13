-- =============================================================================
-- 06_transactional_ddl_and_schema_evolution.sql — 事务 DDL 与 O(1) 模式演进
-- =============================================================================
-- 看点：
--   1. 真 MVCC CatalogStore：事务内 CREATE TABLE / ALTER TABLE / DROP TABLE
--      支持原子 COMMIT / ROLLBACK 和 SAVEPOINT 局部回滚！
--   2. O(1) Schema Evolution：ADD COLUMN (带常量默认值) 和 DROP COLUMN
--      只写元数据不重写历史行，百万行表也能毫秒级完成！
--   3. 在线无阻塞开启列存副本：ALTER TABLE ... SET (columnar_replica = on)
--      仅持 SHARE_UPDATE_EXCLUSIVE 锁，不阻塞并发 OLTP 读写！
-- =============================================================================

DROP TABLE IF EXISTS ex_ddl_items;
DROP TABLE IF EXISTS ex_ddl_ghost;

-- -----------------------------------------------------------------------------
-- 1. 事务内建表 + 写数据 + 回滚：整个表在 ROLLBACK 后干净消失（MVCC Catalog）
-- -----------------------------------------------------------------------------
BEGIN;
    CREATE TABLE ex_ddl_ghost (id INT PRIMARY KEY, label TEXT);
    INSERT INTO ex_ddl_ghost VALUES (1, 'ephemeral');
    SELECT * FROM ex_ddl_ghost;
ROLLBACK;

-- 确认 pg_class 中已无 ex_ddl_ghost
SELECT COUNT(*) AS ghost_table_exists
FROM pg_catalog.pg_class
WHERE relname = 'ex_ddl_ghost';

-- -----------------------------------------------------------------------------
-- 2. O(1) 秒级加列与删列（RowCodec v2 schema_history 自动兼容旧版本行）
-- -----------------------------------------------------------------------------
CREATE TABLE ex_ddl_items (
    item_id BIGINT PRIMARY KEY,
    name    TEXT NOT NULL,
    legacy  TEXT NOT NULL DEFAULT 'old_field'
);

-- 先灌入 50,000 行 v1 版本数据
INSERT INTO ex_ddl_items (item_id, name)
SELECT g, 'item_' || g::TEXT
FROM generate_series(1, 50000) AS g;

-- 事务内组合 DDL + SAVEPOINT：
--   - O(1) ADD COLUMN 带常量默认值（零历史数据重写！）
--   - O(1) DROP COLUMN（零历史数据重写！）
--   - 用 SAVEPOINT 回滚掉一次误加的列
BEGIN;
    ALTER TABLE ex_ddl_items ADD COLUMN discount NUMERIC(6, 2) NOT NULL DEFAULT 0.95;
    ALTER TABLE ex_ddl_items DROP COLUMN legacy;

    SAVEPOINT sp_ddl_test;
        ALTER TABLE ex_ddl_items ADD COLUMN mistake_col TEXT DEFAULT 'oops';
    ROLLBACK TO SAVEPOINT sp_ddl_test;
COMMIT;

-- 再写入一条新版本行，验证「旧行自动补默认值 0.95 + 新行自定义值 0.80」混合可读
INSERT INTO ex_ddl_items (item_id, name, discount)
VALUES (50001, 'new_schema_item', 0.80);

SELECT item_id, name, discount
FROM ex_ddl_items
WHERE item_id IN (1, 25000, 50000, 50001)
ORDER BY item_id;

-- -----------------------------------------------------------------------------
-- 3. 在线无阻塞为已有行存表开启 PAX 列存副本
-- -----------------------------------------------------------------------------
ALTER TABLE ex_ddl_items SET (columnar_replica = on, columnar_compression = 'zstd');

SELECT table_name, state, compression, live_rows, delta_rows
FROM pg_catalog.rocksql_columnar_replicas
WHERE table_name = 'ex_ddl_items';

-- 清理示例表
DROP TABLE ex_ddl_items;
