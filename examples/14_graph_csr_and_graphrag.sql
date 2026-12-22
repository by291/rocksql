-- =============================================================================
-- 14_graph_csr_and_graphrag.sql — Native CSR/CSC Graph Index & ACID GraphRAG
-- =============================================================================
-- Showcases RockSQL's native `USING graph` CSR/CSC sidecar index engine:
--   1. Online non-blocking `CREATE INDEX ... USING graph (src, dst)` with
--      optional `weight_col` and `label_col` over relational edge tables.
--   2. Live catalog & telemetry inspection (`pg_am`, `pg_get_indexdef`,
--      `pg_catalog.rocksql_graph_indexes`, `pg_catalog.rocksql_memory_pools`).
--   3. All 6 core traversal SQL built-ins:
--        - `graph_neighbors`, `graph_bfs`, `graph_shortest_path`,
--          `graph_dijkstra`, `graph_degree`, `graph_reachable`
--   4. All 4 whole-graph & similarity analytics SQL built-ins:
--        - `graph_pagerank` (unweighted & weighted), `graph_wcc`,
--          `graph_common_neighbors`, `graph_jaccard`
--   5. Transactional RYOW + `SAVEPOINT` consistency inside `BEGIN ... ROLLBACK`.
--   6. Single-snapshot ACID GraphRAG combining HNSW vector KNN,
--      `LATERAL graph_bfs` multi-hop expansion (with `path` column pruning),
--      BM25 lexical scoring, and PageRank/Jaccard re-ranking in ONE query.
-- =============================================================================

DROP SCHEMA IF EXISTS graph_demo CASCADE;
CREATE SCHEMA graph_demo;
SET search_path TO graph_demo, public;

-- 1. Relational Knowledge Graph Schema (Entities + Weighted/Labeled Edges)
CREATE TABLE entities (
  id    BIGINT PRIMARY KEY,
  title TEXT NOT NULL,
  body  TEXT NOT NULL,
  emb   VECTOR(4) NOT NULL
);

CREATE TABLE entity_edges (
  id     INT PRIMARY KEY,
  src_id BIGINT NOT NULL,
  dst_id BIGINT NOT NULL,
  weight FLOAT8 NOT NULL,
  rel    TEXT NOT NULL
);

INSERT INTO entities (id, title, body, emb) VALUES
  (1, 'RockSQL Core',      'ACID MVCC storage engine and SQL planner',         '[1.00, 0.00, 0.00, 0.00]'),
  (2, 'Vector HNSW',       'approximate nearest neighbor vector search',       '[0.95, 0.15, 0.00, 0.00]'),
  (3, 'BM25 Full-Text',    'okapi bm25 lexical ranking and jieba tokenizer',   '[0.90, 0.25, 0.00, 0.00]'),
  (4, 'CSR Graph Engine',  'graph rag csr traversal bfs dijkstra pagerank',    '[0.05, 0.98, 0.00, 0.00]'),
  (5, 'GraphRAG Pipeline', 'graph rag hybrid retrieval knowledge graph rag',   '[0.00, 0.10, 0.99, 0.00]'),
  (6, 'PAX Columnar',      'zstd columnar analytics zonemaps late material',   '[0.00, 0.00, 0.10, 0.99]'),
  (7, 'Isolated Archive',  'disconnected legacy archival cluster node',        '[0.00, 0.00, 0.00, 1.00]');

INSERT INTO entity_edges (id, src_id, dst_id, weight, rel) VALUES
  (1, 1, 2, 1.0, 'integrates'),
  (2, 1, 3, 1.2, 'integrates'),
  (3, 1, 4, 0.8, 'powers'),
  (4, 2, 4, 1.5, 'feeds'),
  (5, 3, 4, 1.5, 'feeds'),
  (6, 4, 5, 0.5, 'enables'),
  (7, 2, 5, 4.0, 'direct'),
  (8, 5, 1, 2.0, 'backlink'),
  (9, 6, 7, 1.0, 'archives');

ANALYZE entities;
ANALYZE entity_edges;

-- 2. Build HNSW, BM25, and Native CSR/CSC Graph Indexes Online
CREATE INDEX idx_ent_hnsw ON entities
  USING hnsw (emb vector_cosine_ops) WITH (m = 12, ef_construction = 48);

CREATE INDEX idx_ent_bm25 ON entities
  USING bm25 (title, body);

CREATE INDEX idx_ent_graph ON entity_edges
  USING graph (src_id, dst_id)
  WITH (weight_col = 'weight', label_col = 'rel');

-- Inspect catalog registration & live graph telemetry
SELECT amname, oid FROM pg_catalog.pg_am WHERE amname = 'graph';

SELECT pg_get_indexdef(oid)
FROM pg_catalog.pg_class
WHERE relname = 'idx_ent_graph';

SELECT index_name, state, key_type, directed, has_weights, has_labels,
       node_count, live_edge_count, resident_bytes
FROM pg_catalog.rocksql_graph_indexes
WHERE index_name = 'idx_ent_graph';

-- 3. Core Graph Traversal Functions (Neighbors, BFS, Shortest Path, Dijkstra)
SELECT node_id, label, weight
FROM graph_neighbors('idx_ent_graph', 1, 'out')
ORDER BY node_id, weight;

SELECT node_id, hop, parent_id, path, path_weight
FROM graph_bfs('idx_ent_graph', 1, 2, 'out')
ORDER BY hop, node_id;

SELECT step, node_id, label, weight
FROM graph_shortest_path('idx_ent_graph', 2, 5, 4, 'out')
ORDER BY step;

-- Weighted Dijkstra picks `2 -> 4 -> 5` (cost 2.0) over direct `2 -> 5` (4.0)
SELECT step, node_id, label, edge_weight, cum_weight
FROM graph_dijkstra('idx_ent_graph', 2, 5, NULL, 'out')
ORDER BY step;

-- Scalar traversal helpers (`graph_degree` and `graph_reachable`)
SELECT e.id, e.title,
       graph_degree('idx_ent_graph', e.id, 'out') AS out_deg,
       graph_degree('idx_ent_graph', e.id, 'in')  AS in_deg,
       graph_reachable('idx_ent_graph', 1, e.id, 3, 'out') AS from_core
FROM entities e
ORDER BY e.id;

-- 4. Whole-Graph & Similarity Analytics (PageRank, WCC, Common Neighbors, Jaccard)
SELECT pr.node_id, e.title, ROUND(pr.score::numeric, 4) AS pr_score
FROM graph_pagerank('idx_ent_graph', 0.85, 30, 1e-6, false) AS pr
JOIN entities e ON e.id = pr.node_id
ORDER BY pr.score DESC, pr.node_id ASC;

SELECT w.component_id, COUNT(*) AS members
FROM graph_wcc('idx_ent_graph') AS w
GROUP BY w.component_id
ORDER BY w.component_id;

SELECT node_id
FROM graph_common_neighbors('idx_ent_graph', 2, 3, 'out')
ORDER BY node_id;

SELECT graph_jaccard('idx_ent_graph', 2, 3, 'out') AS jaccard_2_3;

-- 5. Transactional RYOW + SAVEPOINT Isolation on Graph Queries
BEGIN;
  INSERT INTO entity_edges VALUES (10, 5, 6, 0.7, 'links');
  SELECT graph_reachable('idx_ent_graph', 1, 7, 5, 'out') AS bridged_in_txn;
  SAVEPOINT sp_edge;
    DELETE FROM entity_edges WHERE id = 10;
    SELECT graph_reachable('idx_ent_graph', 1, 7, 5, 'out') AS after_delete;
  ROLLBACK TO SAVEPOINT sp_edge;
  SELECT graph_reachable('idx_ent_graph', 1, 7, 5, 'out') AS restored_by_sp;
ROLLBACK;

-- 6. Single-Snapshot ACID GraphRAG: HNSW + LATERAL graph_bfs + BM25 + PageRank
WITH seeds AS (
  SELECT id, title
  FROM entities
  ORDER BY emb <=> '[1,0,0,0]'::vector
  LIMIT 3
),
pr AS (
  SELECT node_id, score FROM graph_pagerank('idx_ent_graph', 0.85, 20, 1e-6, true)
)
SELECT s.id AS seed_id,
       g.node_id,
       g.hop,
       e.title,
       ROUND(bm25_score(e.title, e.body, 'graph rag')::numeric, 4) AS lex_score,
       ROUND(pr.score::numeric, 4) AS authority,
       ROUND(graph_jaccard('idx_ent_graph', s.id, g.node_id, 'both')::numeric, 4) AS struct_sim
FROM seeds s,
     LATERAL graph_bfs('idx_ent_graph', s.id, 2, 'out') AS g
JOIN entities e ON e.id = g.node_id
JOIN pr ON pr.node_id = g.node_id
WHERE g.hop > 0
ORDER BY g.hop ASC, lex_score DESC, authority DESC, s.id ASC, g.node_id ASC;

-- Inspect `EXPLAIN (ANALYZE, BUFFERS)` telemetry on CSR BFS traversal
EXPLAIN (ANALYZE, BUFFERS)
SELECT node_id, hop
FROM graph_bfs('idx_ent_graph', 1, 2, 'out');

-- Clean up demo schema (keeps script 100% idempotent)
DROP SCHEMA graph_demo CASCADE;
RESET search_path;
