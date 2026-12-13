-- =============================================================================
-- 00_quickstart_crud.sql — 5 秒上手：基础增删改查、RETURNING 与事务 SAVEPOINT
-- =============================================================================
-- 运行方式：
--   psql -h 127.0.0.1 -p 7654 -U postgres -f examples/00_quickstart_crud.sql
-- =============================================================================

DROP TABLE IF EXISTS ex_notes;

-- 1. 建表（支持标准 PostgreSQL 类型、主键、默认值和 CHECK 约束）
CREATE TABLE ex_notes (
    id         BIGINT PRIMARY KEY,
    title      TEXT NOT NULL,
    priority   INT NOT NULL DEFAULT 1 CHECK (priority BETWEEN 1 AND 5),
    done       BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2. 批量插入并用 RETURNING 直接拿回写入结果
INSERT INTO ex_notes (id, title, priority) VALUES
    (1, 'Try RockSQL quickstart', 3),
    (2, 'Explore HTAP columnar replica', 5),
    (3, 'Check EXPLAIN ANALYZE output', 4)
RETURNING id, title, priority, done;

-- 3. 基础查询与过滤排序
SELECT id, title, priority, done
FROM ex_notes
WHERE priority >= 3
ORDER BY priority DESC, id ASC;

-- 4. 更新并返回修改后的行
UPDATE ex_notes
SET done = true
WHERE id = 1
RETURNING id, title, done;

-- 5. 事务原子性与 SAVEPOINT 局部回滚
BEGIN;
    INSERT INTO ex_notes (id, title, priority) VALUES (4, 'Keep this note', 2);

    SAVEPOINT sp_before_mistake;
        -- 假设这里误删了全部数据
        DELETE FROM ex_notes;
        SELECT COUNT(*) AS rows_after_accidental_delete FROM ex_notes;
    -- 只回滚到 SAVEPOINT，保留第 4 条记录
    ROLLBACK TO SAVEPOINT sp_before_mistake;
COMMIT;

-- 6. 验证最终状态：原 3 条 + 事务内新增的第 4 条都在，误删已完全撤销
SELECT id, title, priority, done
FROM ex_notes
ORDER BY id;

-- 清理示例表
DROP TABLE ex_notes;
