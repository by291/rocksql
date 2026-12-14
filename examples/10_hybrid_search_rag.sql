-- =============================================================================
-- 10_hybrid_search_rag.sql — Native BM25F Full-Text & Hybrid Vector RRF Demo
-- =============================================================================
-- Highlights:
--   * Online non-blocking `CREATE INDEX ... USING bm25 (title, body)` with
--     per-field BM25F weights (`2.0,1.0`), Block-Max WAND Top-K pruning, and
--     bilingual ASCII + CJK tokenization
--   * Phrase queries (`"vector database"`), boolean negation (`-deprecated`),
--     highlighted UTF-8 snippets (`bm25_snippet`), and zero-column `COUNT(*)`
--   * Tokenizer plan invariance across `Bm25IndexScan`, `B-Tree + Filter`,
--     and `SeqScan`
--   * Hybrid RAG Reciprocal Rank Fusion (`rrf_score` / `rrf_score_weighted`)
--     combining `SQ8` HNSW `VectorIndexScan` + `BM25F` `Bm25IndexScan` in ONE
--     SQL query
--   * Transactional Read-Your-Own-Writes (RYOW) full-text search + rollback
--   * Live observability via `pg_catalog.rocksql_text_indexes` & `bm25.*` GUCs
--
-- Usage:
--   psql -h 127.0.0.1 -p 7654 -U postgres -f examples/10_hybrid_search_rag.sql
-- =============================================================================

\echo '=== [10] Setting up isolated schema hybrid_rag ==='
DROP SCHEMA IF EXISTS hybrid_rag CASCADE;
CREATE SCHEMA hybrid_rag;
SET search_path TO hybrid_rag, public;

-- 1. Create a hybrid RAG knowledge-base table carrying BOTH text columns and
--    an 8D dense embedding vector.
CREATE TABLE articles (
    id         INT PRIMARY KEY,
    tenant_id  INT NOT NULL,
    title      TEXT NOT NULL,
    body       TEXT NOT NULL,
    embedding  VECTOR(8) NOT NULL
);

-- 2. Seed 300 background documents across 150 tenants + 5 anchor documents so
--    both BM25F corpus IDF and HNSW cosine similarity have realistic scale.
INSERT INTO articles
SELECT
    g,
    (g % 150) + 1,
    'Operational Note #' || g::text,
    'Routine service telemetry and checkpoint audit log entry #' || g::text,
    l2_normalize(ARRAY[
        ((g * 31) % 100 - 50) / 50.0,
        ((g * 47) % 100 - 50) / 50.0,
        ((g * 67) % 100 - 50) / 50.0,
        ((g * 23) % 100 - 50) / 50.0,
        ((g * 41) % 100 - 50) / 50.0,
        ((g * 59) % 100 - 50) / 50.0,
        ((g * 73) % 100 - 50) / 50.0,
        ((g * 89) % 100 - 50) / 50.0
    ]::vector)
FROM generate_series(1, 300) AS g;

INSERT INTO articles VALUES
    (1001, 42,
     'Hybrid Vector Database Retrieval with BM25F',
     'RockSQL fuses SQ8 HNSW semantic search with native Block-Max WAND BM25F full-text ranking via Reciprocal Rank Fusion.',
     '[0.98,0.19,0.02,0.00,0.00,0.00,0.00,0.00]'),
    (1002, 42,
     'Pure Dense Semantic Representation',
     'Neural embeddings encode latent meaning without sharing exact lexical tokens.',
     '[1.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00]'),
    (1003, 99,
     'BM25F Inverted Index & Phrase Search Guide',
     'A vector database benefits from exact BM25F keyword ranking, phrase matching, and snippet highlighting.',
     '[0.00,0.00,0.00,0.00,0.00,0.00,0.00,1.00]'),
    (1004, 42,
     'Legacy Deprecated Vector Database Archive',
     'Old deprecated notes about vector database prototypes from prior releases.',
     '[0.10,0.10,0.98,0.05,0.00,0.00,0.00,0.00]'),
    (1005, 42,
     'RockSQL 中文原生全文检索与向量混合搜索',
     '支持多列 BM25F 权重、短语检索、中文二元分词和基于 RRF 的混合 RAG 召回。',
     '[0.50,0.50,0.50,0.50,0.00,0.00,0.00,0.00]');

-- 3. Build B-Tree (`tenant_id`), quantized SQ8 HNSW (`embedding`), and weighted
--    BM25F (`title` 2.0, `body` 1.0) indexes online, then analyze.
CREATE INDEX idx_art_tenant ON articles (tenant_id);
CREATE INDEX idx_art_vec_sq8 ON articles USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64, quantization = 'sq8');
CREATE INDEX idx_art_bm25f ON articles USING bm25 (title, body)
    WITH (tokenizer = 'standard', k1 = 1.2, b = 0.75, weights = '2.0,1.0');

VACUUM;
ANALYZE articles;

\echo ''
\echo '=== Live BM25 index telemetry (pg_catalog.rocksql_text_indexes) ==='
SELECT index_name, tokenizer, state, live_docs, segment_bytes, lag_ts
FROM pg_catalog.rocksql_text_indexes
WHERE table_name = 'articles';

\echo ''
\echo '=== Path 1: Multi-column BM25F phrase + negation + snippet -> Bm25IndexScan ==='
EXPLAIN (ANALYZE, BUFFERS)
SELECT id,
       title,
       ROUND(bm25_score(title, body, '"vector database" -deprecated')::numeric, 4) AS score,
       bm25_snippet(body, 'vector database', 90, '<b>', '</b>') AS snippet
FROM articles
WHERE bm25_match(title, body, '"vector database" -deprecated')
ORDER BY bm25_score(title, body, '"vector database" -deprecated') DESC
LIMIT 5;

SELECT id,
       title,
       ROUND(bm25_score(title, body, '"vector database" -deprecated')::numeric, 4) AS score,
       bm25_snippet(body, 'vector database', 90, '<b>', '</b>') AS snippet
FROM articles
WHERE bm25_match(title, body, '"vector database" -deprecated')
ORDER BY bm25_score(title, body, '"vector database" -deprecated') DESC
LIMIT 5;

\echo ''
\echo '=== Path 2: Bilingual CJK search + UTF-8 snippet ==='
SELECT id,
       title,
       bm25_snippet(body, '全文检索', 64, '<b>', '</b>') AS snippet
FROM articles
WHERE bm25_match(title, body, '全文检索');

\echo ''
\echo '=== Path 3: Hybrid RAG Reciprocal Rank Fusion (SQ8 HNSW + BM25F in ONE query) ==='
EXPLAIN (ANALYZE, BUFFERS)
WITH vec_hits AS (
    SELECT id, ROW_NUMBER() OVER () AS rk
    FROM (
        SELECT id
        FROM articles
        ORDER BY embedding <=> '[1,0,0,0,0,0,0,0]'
        LIMIT 20
    ) v
),
txt_hits AS (
    SELECT id, ROW_NUMBER() OVER () AS rk
    FROM (
        SELECT id
        FROM articles
        WHERE bm25_match(title, body, 'hybrid vector bm25')
        ORDER BY bm25_score(title, body, 'hybrid vector bm25') DESC
        LIMIT 20
    ) t
)
SELECT a.id,
       a.title,
       v.rk AS vec_rank,
       t.rk AS txt_rank,
       ROUND(rrf_score(v.rk, t.rk, 60)::numeric, 6) AS rrf,
       ROUND(rrf_score_weighted(v.rk, 0.6, t.rk, 0.4, 60)::numeric, 6) AS weighted_rrf
FROM articles a
LEFT JOIN vec_hits v ON a.id = v.id
LEFT JOIN txt_hits t ON a.id = t.id
WHERE v.rk IS NOT NULL OR t.rk IS NOT NULL
ORDER BY rrf DESC
LIMIT 5;

WITH vec_hits AS (
    SELECT id, ROW_NUMBER() OVER () AS rk
    FROM (
        SELECT id
        FROM articles
        ORDER BY embedding <=> '[1,0,0,0,0,0,0,0]'
        LIMIT 20
    ) v
),
txt_hits AS (
    SELECT id, ROW_NUMBER() OVER () AS rk
    FROM (
        SELECT id
        FROM articles
        WHERE bm25_match(title, body, 'hybrid vector bm25')
        ORDER BY bm25_score(title, body, 'hybrid vector bm25') DESC
        LIMIT 20
    ) t
)
SELECT a.id,
       a.title,
       v.rk AS vec_rank,
       t.rk AS txt_rank,
       ROUND(rrf_score(v.rk, t.rk, 60)::numeric, 6) AS rrf,
       ROUND(rrf_score_weighted(v.rk, 0.6, t.rk, 0.4, 60)::numeric, 6) AS weighted_rrf
FROM articles a
LEFT JOIN vec_hits v ON a.id = v.id
LEFT JOIN txt_hits t ON a.id = t.id
WHERE v.rk IS NOT NULL OR t.rk IS NOT NULL
ORDER BY rrf DESC
LIMIT 5;

\echo ''
\echo '=== Path 4: Transactional RYOW full-text search (uncommitted insert + rollback) ==='
BEGIN;
INSERT INTO articles VALUES
    (9999, 42,
     'Breaking Draft: Hybrid Vector BM25 BM25 Launch',
     'Uncommitted transactional full-text draft immediately visible to RYOW.',
     '[0.99,0.10,0.00,0.00,0.00,0.00,0.00,0.00]');

SELECT id, title
FROM articles
WHERE bm25_match(title, body, 'hybrid vector bm25')
ORDER BY bm25_score(title, body, 'hybrid vector bm25') DESC
LIMIT 3;
ROLLBACK;

\echo '=== After ROLLBACK, draft id=9999 is gone ==='
SELECT id, title
FROM articles
WHERE bm25_match(title, body, 'hybrid vector bm25')
ORDER BY bm25_score(title, body, 'hybrid vector bm25') DESC
LIMIT 3;

\echo ''
\echo '=== Path 5: Native Jieba Chinese word-segmentation BM25 index (tokenizer = ''jieba'') ==='
CREATE TABLE zh_articles (
    id    INT PRIMARY KEY,
    title TEXT NOT NULL,
    body  TEXT NOT NULL
);

INSERT INTO zh_articles VALUES
    (1, '南京市长江大桥', '南京市长江大桥是中国自主设计的双层铁路公路两用桥'),
    (2, '市长专题会议',   '市长主持召开城市交通与民生保障工作会议'),
    (3, '中华人民共和国', '中华人民共和国成立以来科技与基础设施建设成就');

CREATE INDEX idx_zh_art_jieba ON zh_articles
    USING bm25 (title, body) WITH (tokenizer = 'jieba', weights = '2.0,1.0');

-- Word-boundary disambiguation: querying '市长' matches ONLY id=2 (zero false
-- positive on id=1 '南京市长江大桥'!), with native Jieba snippet highlighting.
SELECT id,
       title,
       bm25_snippet(body, '市长', 64, '<b>', '</b>', 'jieba') AS snippet
FROM zh_articles
WHERE bm25_match(title, body, '市长');

\echo ''
\echo '=== Cleanup hybrid_rag ==='
DROP SCHEMA hybrid_rag CASCADE;
RESET search_path;
