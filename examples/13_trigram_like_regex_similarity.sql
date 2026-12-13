-- =============================================================================
-- 13_trigram_like_regex_similarity.sql — Native Trigram (`USING trigram`) Index
-- =============================================================================
-- Showcases RockSQL's native Trigram/N-gram inverted index reusing the
-- `text_index` MVCC engine:
--   1. Online `CREATE INDEX ... USING trigram (col)` (default `gram_size = 3`,
--      automatic CJK 2-gram support with zero ASCII bloat).
--   2. Substring (`%...%`), suffix (`%.json`, `%.c`), case-insensitive prefix
--      (`ILIKE 'ab%'`), multi-segment (`%foo%bar%`), and Chinese 2-char
--      (`LIKE '%北京%'`) acceleration with `EXPLAIN (ANALYZE, BUFFERS)`.
--   3. POSIX ERE regex (`~`, `~*`) acceleration with exact RE2 verification.
--   4. `show_trgm()` and `similarity()` fuzzy filter + Top-K search.
--   5. Live telemetry via `pg_catalog.rocksql_text_indexes` and RYOW parity.
-- =============================================================================

DROP SCHEMA IF EXISTS trigram_demo CASCADE;
CREATE SCHEMA trigram_demo;
SET search_path TO trigram_demo, public;

CREATE TABLE service_logs (
  id      INT PRIMARY KEY,
  service TEXT NOT NULL,
  message TEXT NOT NULL
);

-- Seed 1,000 realistic background log lines plus targeted search needles.
INSERT INTO service_logs (id, service, message)
SELECT g,
       'worker-' || (g % 8)::TEXT,
       'heartbeat ok node=' || g::TEXT || ' latency_ms=' || (g % 40)::TEXT
FROM generate_series(1, 1000) AS g;

INSERT INTO service_logs (id, service, message) VALUES
  (1001, 'gateway',  'RockSQL HTAP storage engine initialized'),
  (1002, 'gateway',  'Fatal Error: upstream RPC timeout after 3000ms'),
  (1003, 'billing',  'order_shipped_2026 invoice=/exports/2026_q4.json'),
  (1004, 'billing',  'order_paid_2026 receipt=kernel_hook.c'),
  (1005, 'auth',     'AB_session_refresh token validated'),
  (1006, 'geo',      '配送中心：北京市海淀区中关村软件园'),
  (1007, 'geo',      '分拨站点：上海市浦东新区张江高科'),
  (1008, 'search',   'rocksql_engines trigram index benchmark'),
  (1009, 'search',   'rocksql_engine vector + bm25 hybrid search');

ANALYZE service_logs;

-- 1. Build an online non-blocking Trigram index (reuses `text_index` MVCC
--    segments with 0-byte position streams and automatic CJK 2-grams).
CREATE INDEX idx_logs_msg_trgm ON service_logs USING trigram (message);

-- Inspect `pg_catalog.rocksql_text_indexes` and `pg_get_indexdef()`.
SELECT index_name, access_method, tokenizer, state, live_docs, num_terms,
       segment_bytes
FROM pg_catalog.rocksql_text_indexes
WHERE index_name = 'idx_logs_msg_trgm';

SELECT pg_get_indexdef(oid)
FROM pg_catalog.pg_class
WHERE relname = 'idx_logs_msg_trgm';

-- 2. Substring `LIKE` & `ILIKE` acceleration (`EXPLAIN ANALYZE`).
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, service, message
FROM service_logs
WHERE message ILIKE '%error%timeout%';

-- 3. 2-char Chinese substring (`LIKE '%北京%'`) and 2-char suffix (`LIKE '%.c'`)
--    hit the index directly via CJK bigrams and boundary grams!
EXPLAIN ANALYZE
SELECT id, message
FROM service_logs
WHERE message LIKE '%北京%' OR message LIKE '%.c';

-- 4. POSIX ERE regex (`~`) acceleration with exact RE2 verification.
EXPLAIN ANALYZE
SELECT id, service, message
FROM service_logs
WHERE message ~ 'order_(paid|shipped)_[0-9]{4}';

-- 5. Fuzzy similarity search with `show_trgm()` and Top-K `similarity()`.
SELECT show_trgm('RockSQL');

EXPLAIN ANALYZE
SELECT id,
       round(similarity(message, 'rocksql_engine')::NUMERIC, 4) AS sim,
       message
FROM service_logs
WHERE similarity(message, 'rocksql_engine') >= 0.25
ORDER BY similarity(message, 'rocksql_engine') DESC
LIMIT 5;

-- 6. Transactional RYOW consistency (uncommitted writes visible immediately,
--    cleanly reverted on `ROLLBACK`).
BEGIN;
INSERT INTO service_logs VALUES
  (1010, 'live', 'Uncommitted RockSQL trigram RYOW check');
SELECT id, message FROM service_logs WHERE message LIKE '%RYOW check%';
ROLLBACK;

SELECT COUNT(*) AS after_rollback_hits
FROM service_logs
WHERE message LIKE '%RYOW check%';

-- Clean teardown.
RESET search_path;
DROP SCHEMA trigram_demo CASCADE;
