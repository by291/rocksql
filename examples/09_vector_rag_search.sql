-- =============================================================================
-- 09_vector_rag_search.sql — Native Vector Search, HNSW & 3-Way HTAP RAG Demo
-- =============================================================================
-- Highlights:
--   * pgvector-compatible `VECTOR(dim)` column type & distance operators
--     (`<->` L2, `<=>` Cosine, `<#>` Negative Inner Product)
--   * Online non-blocking `CREATE INDEX ... USING hnsw` (`SHARE_UPDATE_EXCLUSIVE`)
--   * 3-Way CBO Hybrid Selection on ONE table:
--       1. Broad semantic Top-K          -> `VectorIndexScan` (HNSW)
--       2. Highly selective tenant Top-K -> `IndexScan` (B-Tree) + `TopN`
--       3. Centroid analytics `AVG(emb)` -> `ColumnarScan` (PAX replica)
--   * Transactional Read-Your-Own-Writes (RYOW) semantic search + rollback
--   * Live observability via `pg_catalog.rocksql_vector_indexes` & `hnsw.*` GUCs
--
-- Usage:
--   psql -h 127.0.0.1 -p 7654 -U postgres -f examples/09_vector_rag_search.sql
-- =============================================================================

\echo '=== [09] Setting up isolated schema ex_vector_rag ==='
DROP SCHEMA IF EXISTS ex_vector_rag CASCADE;
CREATE SCHEMA ex_vector_rag;
SET search_path TO ex_vector_rag, public;

-- 1. Create a hybrid RAG document table with BOTH a PAX columnar replica
--    (for analytical vector centroid aggregations) and an HNSW index (below).
CREATE TABLE kb_chunks (
    id         INT PRIMARY KEY,
    tenant_id  INT NOT NULL,
    topic      TEXT NOT NULL,
    title      TEXT NOT NULL,
    embedding  VECTOR(8) NOT NULL
) WITH (columnar_replica = on);

-- 2. Seed 400 synthetic document embeddings across 200 tenants and 4 topics,
--    plus 4 clearly labeled anchor documents for readable nearest-neighbor hits.
INSERT INTO kb_chunks
SELECT
    g,
    (g % 200) + 1,
    CASE g % 4
        WHEN 0 THEN 'storage'
        WHEN 1 THEN 'optimizer'
        WHEN 2 THEN 'transactions'
        ELSE 'vector'
    END,
    'Doc #' || g::text,
    l2_normalize(ARRAY[
        ((g * 37) % 100 - 50) / 50.0,
        ((g * 53) % 100 - 50) / 50.0,
        ((g * 71) % 100 - 50) / 50.0,
        ((g * 19) % 100 - 50) / 50.0,
        ((g * 29) % 100 - 50) / 50.0,
        ((g * 43) % 100 - 50) / 50.0,
        ((g * 61) % 100 - 50) / 50.0,
        ((g * 83) % 100 - 50) / 50.0
    ]::vector)
FROM generate_series(1, 400) AS g;

INSERT INTO kb_chunks VALUES
    (1001, 42, 'vector',    'Multi-Version HNSW Graph Architecture', '[0.99,0.10,0.02,0.00,0.00,0.00,0.00,0.00]'),
    (1002, 42, 'vector',    'SIMD NEON & AVX2 Cosine Kernels',       '[0.96,0.25,0.05,0.00,0.00,0.00,0.00,0.00]'),
    (1003, 99, 'optimizer', '3-Way Hybrid CBO for Filtered ANN',     '[0.92,0.35,0.12,0.00,0.00,0.00,0.00,0.00]'),
    (1004, 42, 'storage',   'PAX Columnar Mini-Block Compression',   '[0.10,0.10,0.98,0.05,0.00,0.00,0.00,0.00]');

-- 3. Build a secondary B-Tree index on `tenant_id` AND an online HNSW index on
--    `embedding` (cos distance `<=>`), then flush & analyze.
CREATE INDEX idx_kb_tenant ON kb_chunks (tenant_id);
CREATE INDEX idx_kb_emb_hnsw ON kb_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

VACUUM;
ANALYZE kb_chunks;

\echo ''
\echo '=== Live HNSW index telemetry (pg_catalog.rocksql_vector_indexes) ==='
SELECT index_name, metric, dim, m, state, live_vectors, lag_ts
FROM pg_catalog.rocksql_vector_indexes
WHERE table_name = 'kb_chunks';

\echo ''
\echo '=== Path 1: Unfiltered semantic Top-5 -> HNSW VectorIndexScan ==='
SET hnsw.ef_search = 64;
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, topic, title, round((embedding <=> '[1,0,0,0,0,0,0,0]')::numeric, 4) AS cosine_dist
FROM kb_chunks
ORDER BY embedding <=> '[1,0,0,0,0,0,0,0]'
LIMIT 5;

SELECT id, topic, title, round((embedding <=> '[1,0,0,0,0,0,0,0]')::numeric, 4) AS cosine_dist
FROM kb_chunks
ORDER BY embedding <=> '[1,0,0,0,0,0,0,0]'
LIMIT 5;

\echo ''
\echo '=== Path 2: Highly selective tenant filter (0.5%) -> B-Tree IndexScan + TopN ==='
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, title, round((embedding <=> '[1,0,0,0,0,0,0,0]')::numeric, 4) AS cosine_dist
FROM kb_chunks
WHERE tenant_id = 42
ORDER BY embedding <=> '[1,0,0,0,0,0,0,0]'
LIMIT 3;

\echo ''
\echo '=== Path 3: Analytical topic centroids AVG(embedding) -> PAX ColumnarScan ==='
EXPLAIN (ANALYZE)
SELECT topic, COUNT(*) AS docs, round(vector_norm(AVG(embedding))::numeric, 4) AS centroid_norm
FROM kb_chunks
GROUP BY topic
ORDER BY topic;

SELECT topic, COUNT(*) AS docs, round(vector_norm(AVG(embedding))::numeric, 4) AS centroid_norm
FROM kb_chunks
GROUP BY topic
ORDER BY topic;

\echo ''
\echo '=== Transactional RYOW Vector Search (uncommitted insert + rollback) ==='
BEGIN;
INSERT INTO kb_chunks VALUES
    (9999, 42, 'vector', 'Uncommitted Breaking Draft (Exact Match)', '[1,0,0,0,0,0,0,0]');

SELECT id, title, round((embedding <=> '[1,0,0,0,0,0,0,0]')::numeric, 4) AS cosine_dist
FROM kb_chunks
ORDER BY embedding <=> '[1,0,0,0,0,0,0,0]'
LIMIT 3;
ROLLBACK;

\echo '=== After ROLLBACK, id=9999 is gone and id=1001 is Top-1 again ==='
SELECT id, title, round((embedding <=> '[1,0,0,0,0,0,0,0]')::numeric, 4) AS cosine_dist
FROM kb_chunks
ORDER BY embedding <=> '[1,0,0,0,0,0,0,0]'
LIMIT 2;

\echo ''
\echo '=== Cleanup ex_vector_rag ==='
DROP SCHEMA ex_vector_rag CASCADE;
RESET search_path;
