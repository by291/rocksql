-- =============================================================================
-- 00_quickstart_crud.sql — 5-Second Quickstart: CRUD, RETURNING & SAVEPOINT
-- =============================================================================
-- Run:
--   psql -h 127.0.0.1 -p 7654 -U postgres -f examples/00_quickstart_crud.sql
-- =============================================================================

DROP TABLE IF EXISTS ex_notes;

-- 1. Create a table with standard PostgreSQL types, defaults, and CHECK constraints
CREATE TABLE ex_notes (
    id         BIGINT PRIMARY KEY,
    title      TEXT NOT NULL,
    priority   INT NOT NULL DEFAULT 1 CHECK (priority BETWEEN 1 AND 5),
    done       BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2. Bulk insert and inspect inserted rows directly via RETURNING
INSERT INTO ex_notes (id, title, priority) VALUES
    (1, 'Try RockSQL quickstart', 3),
    (2, 'Explore HTAP columnar replica', 5),
    (3, 'Check EXPLAIN ANALYZE output', 4)
RETURNING id, title, priority, done;

-- 3. Filtered query with multi-column ordering
SELECT id, title, priority, done
FROM ex_notes
WHERE priority >= 3
ORDER BY priority DESC, id ASC;

-- 4. Update a row and return the modified values
UPDATE ex_notes
SET done = true
WHERE id = 1
RETURNING id, title, done;

-- 5. Atomic transaction with partial SAVEPOINT rollback
BEGIN;
    INSERT INTO ex_notes (id, title, priority) VALUES (4, 'Keep this note', 2);

    SAVEPOINT sp_before_mistake;
        -- Simulate an accidental full-table delete
        DELETE FROM ex_notes;
        SELECT COUNT(*) AS rows_after_accidental_delete FROM ex_notes;
    -- Roll back only the mistake while keeping row #4 intact
    ROLLBACK TO SAVEPOINT sp_before_mistake;
COMMIT;

-- 6. Verify final state: all 4 rows survive and the accidental DELETE is undone
SELECT id, title, priority, done
FROM ex_notes
ORDER BY id;

-- Cleanup
DROP TABLE ex_notes;
