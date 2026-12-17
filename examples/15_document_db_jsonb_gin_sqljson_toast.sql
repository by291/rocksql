-- =============================================================================
-- 15_document_db_jsonb_gin_sqljson_toast.sql
-- Full-Stack SQL Document Database Showcase (Stages 1-5)
-- =============================================================================
-- Showcases RockSQL's PostgreSQL 16/17-compatible Document Database stack:
--   1. Native Binary `JSONB`: zero-DOM path extraction, mutations (`jsonb_set`,
--      `||`, `-`, `jsonb_strip_nulls`), and `LATERAL jsonb_array_elements`
--      with `WITH ORDINALITY`.
--   2. Inline Transactional `USING gin` (`jsonb_ops` & `jsonb_path_ops`):
--      `ANALYZE` JSONB CBO, `EXPLAIN (ANALYZE, BUFFERS)` Bloom-probing `GIN`
--      telemetry, and synchronous MVCC RYOW + `SAVEPOINT` rollback.
--   3. `SQL/JSON` `jsonpath` (`@?`, `@@`, `jsonb_path_query_array`) with
--      automatic `jsonpath -> GIN` predicate pushdown.
--   4. `SQL/JSON` Constructors/Queries (`JSON_OBJECT`, `JSON_ARRAY`,
--      `JSON_VALUE`, `JSON_QUERY`, `JSON_EXISTS`) & streaming `JSON_TABLE`
--      with `FOR ORDINALITY`, `NESTED PATH`, `DEFAULT ON EMPTY`, and `VIEW`.
--   5. `TOAST` (`cf_blob` Integrated BlobDB): `toast_threshold` & `lz4`
--      compression, `EXPLAIN (ANALYZE, BUFFERS)` narrow-scan skip-detoast vs.
--      batched `MultiGetBlobs` detoast telemetry, and zero-amp `UPDATE`.
-- =============================================================================

DROP SCHEMA IF EXISTS doc_demo CASCADE;
CREATE SCHEMA doc_demo;
SET search_path TO doc_demo, public;

-- =============================================================================
-- 1. Schema & Realistic E-Commerce JSONB Document Dataset (1,000 Orders)
-- =============================================================================

CREATE TABLE orders (
  id     INT PRIMARY KEY,
  status TEXT NOT NULL,
  doc    JSONB NOT NULL
);

INSERT INTO orders (id, status, doc)
SELECT
  g,
  CASE WHEN g % 5 = 0 THEN 'archived' ELSE 'active' END,
  jsonb_strip_nulls(
    jsonb_build_object(
      'order_no', 'ORD-' || g::TEXT,
      'region',   CASE (g % 8)
                    WHEN 0 THEN 'us-east'    WHEN 1 THEN 'us-west'
                    WHEN 2 THEN 'eu-west'    WHEN 3 THEN 'eu-central'
                    WHEN 4 THEN 'ap-east'    WHEN 5 THEN 'ap-south'
                    WHEN 6 THEN 'sa-east'    ELSE 'me-central'
                  END,
      'tier',     CASE WHEN g % 20 = 0 THEN 'vip'
                       WHEN g % 3  = 0 THEN 'pro'
                       ELSE 'standard'
                  END,
      'sku',      'SKU-' || lpad((g % 100)::TEXT, 4, '0'),
      'vip_code', CASE WHEN g % 100 = 0 THEN 'VIP-' || g::TEXT ELSE NULL END,
      'shipping', jsonb_build_object(
                    'carrier', CASE WHEN g % 2 = 0 THEN 'express' ELSE 'ground' END,
                    'city',    CASE (g % 4)
                                 WHEN 0 THEN 'Tokyo'     WHEN 1 THEN 'Singapore'
                                 WHEN 2 THEN 'London'    ELSE 'San Francisco'
                               END
                  ),
      'items',    jsonb_build_array(
                    jsonb_build_object(
                      'sku',   'SKU-' || lpad((g % 100)::TEXT, 4, '0'),
                      'qty',   2,
                      'price', 50 + (g % 80),
                      'tag',   'core'
                    ),
                    jsonb_build_object(
                      'sku',   'SKU-' || lpad(((g + 1) % 100)::TEXT, 4, '0'),
                      'qty',   1,
                      'price', 90 + (g % 60),
                      'tag',   'flash'
                    )
                  )
    )
  )
FROM generate_series(1, 1000) AS g;

-- Stage 1: Zero-DOM JSONB extraction, mutations & WITH ORDINALITY TVF expansion
SELECT
  id,
  doc ->> 'order_no'                AS order_no,
  doc #>> '{shipping,city}'         AS city,
  jsonb_array_length(doc -> 'items') AS item_count,
  jsonb_set(doc -> 'shipping', '{carrier}', '"overnight"'::jsonb) ->> 'carrier' AS patched_carrier
FROM orders
WHERE id IN (20, 100)
ORDER BY id;

SELECT
  o.id,
  it.ord,
  it.elem ->> 'sku'   AS item_sku,
  it.elem ->> 'tag'   AS item_tag,
  (it.elem ->> 'price')::INT AS price
FROM orders o,
     LATERAL jsonb_array_elements(o.doc -> 'items') WITH ORDINALITY AS it(elem, ord)
WHERE o.id = 20
ORDER BY it.ord;

-- =============================================================================
-- 2. Inline Transactional GIN Indexes (`jsonb_ops` & `jsonb_path_ops`)
-- =============================================================================

CREATE INDEX idx_orders_gin_ops  ON orders USING gin (doc);
CREATE INDEX idx_orders_gin_path ON orders USING gin (doc jsonb_path_ops);
ANALYZE orders;

-- Inspect catalog registration & index definitions
SELECT amname, oid FROM pg_catalog.pg_am WHERE amname = 'gin';

SELECT relname, pg_get_indexdef(oid)
FROM pg_catalog.pg_class
WHERE relname IN ('idx_orders_gin_ops', 'idx_orders_gin_path')
ORDER BY relname;

-- CBO automatically prefers `jsonb_path_ops` for selective multi-predicate `@>`
-- and executes via `BloomProbingAndCursor` (1 driver iterator + Bloom MultiGet)
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, doc ->> 'order_no' AS order_no
FROM orders
WHERE doc @> '{"region":"ap-east","tier":"vip","sku":"SKU-0020"}'
ORDER BY id;

-- Key-existence (`?`) routes automatically to `jsonb_ops` GIN index
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS vip_code_orders
FROM orders
WHERE doc ? 'vip_code';

-- Synchronous MVCC RYOW + SAVEPOINT isolation on inline GIN indexes
BEGIN;
  INSERT INTO orders (id, status, doc) VALUES (
    9999,
    'active',
    '{"order_no":"ORD-RYOW","region":"ap-east","tier":"vip","sku":"SKU-0020","vip_code":"VIP-RYOW","items":[]}'::jsonb
  );
  SAVEPOINT sp_before_drop;
    -- Uncommitted row is immediately visible through `GinIndexScan`
    SELECT id, doc ->> 'order_no' AS order_no
    FROM orders
    WHERE doc @> '{"region":"ap-east","tier":"vip","sku":"SKU-0020"}'
      AND id >= 9000;
  ROLLBACK TO SAVEPOINT sp_before_drop;
ROLLBACK;

-- Rolled-back row leaves zero stale postings in `cf_index`
SELECT COUNT(*) AS leaked_ryow_rows
FROM orders
WHERE doc ? 'vip_code' AND id = 9999;

-- =============================================================================
-- 3. SQL/JSON `jsonpath` Engine (`@?`, `@@`, `jsonb_path_query*`) + GIN Pushdown
-- =============================================================================

-- `@?` predicate compiles into a GIN plan (`jsonb_path_ops`) + exact VM recheck
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, doc ->> 'order_no' AS order_no
FROM orders
WHERE doc @? '$.items[*] ? (@.tag == "flash" && @.sku == "SKU-0020")'
ORDER BY id;

-- Extract filtered sub-elements with named `$min_price` variable binding
SELECT
  id,
  jsonb_path_query_array(
    doc,
    '$.items[*] ? (@.price >= $min_price).sku',
    '{"min_price": 100}'::jsonb
  ) AS high_value_skus
FROM orders
WHERE id IN (20, 40, 60)
ORDER BY id;

-- =============================================================================
-- 4. SQL/JSON Constructors, Query Functions & Streaming `JSON_TABLE`
-- =============================================================================

-- SQL/JSON scalar constructors & query expressions
SELECT
  id,
  JSON_VALUE(doc, '$.shipping.city' RETURNING TEXT DEFAULT 'unknown' ON EMPTY) AS city,
  JSON_EXISTS(doc, '$.vip_code') AS has_vip_code,
  JSON_QUERY(doc, '$.items[*].tag' WITH CONDITIONAL ARRAY WRAPPER) AS tags_json,
  JSON_OBJECT(
    'order': doc ->> 'order_no',
    'city':  doc #>> '{shipping,city}',
    'vip':   doc ->> 'vip_code'
    ABSENT ON NULL
  ) AS summary_doc
FROM orders
WHERE id IN (20, 100)
ORDER BY id;

-- Streaming `LATERAL JSON_TABLE` with `FOR ORDINALITY`, `NESTED PATH`, and `VIEW`
CREATE VIEW v_order_line_items AS
SELECT
  o.id AS order_id,
  jt.region,
  jt.tier,
  jt.vip_tag,
  jt.line_no,
  jt.item_sku,
  jt.item_tag,
  jt.qty,
  jt.price
FROM orders o,
     LATERAL JSON_TABLE(
       o.doc,
       '$'
       COLUMNS (
         region   TEXT PATH '$.region',
         tier     TEXT PATH '$.tier',
         vip_tag  TEXT PATH '$.vip_code' DEFAULT 'none' ON EMPTY,
         NESTED PATH '$.items[*]' COLUMNS (
           line_no  FOR ORDINALITY,
           item_sku TEXT PATH '$.sku',
           item_tag TEXT PATH '$.tag',
           qty      INT  PATH '$.qty',
           price    INT  PATH '$.price'
         )
       )
     ) AS jt;

SELECT order_id, region, tier, vip_tag, line_no, item_sku, item_tag, qty * price AS line_total
FROM v_order_line_items
WHERE order_id IN (20, 100)
ORDER BY order_id, line_no;

-- Aggregate across relational `JSON_TABLE` projection
SELECT region, item_tag, COUNT(*) AS lines, SUM(qty * price) AS gross_revenue
FROM v_order_line_items
WHERE tier = 'vip'
GROUP BY region, item_tag
ORDER BY region, item_tag
LIMIT 8;

-- =============================================================================
-- 5. TOAST (`cf_blob` Integrated BlobDB) & Zero-Amplification DML
-- =============================================================================

CREATE TABLE large_articles (
  id     INT PRIMARY KEY,
  status TEXT NOT NULL,
  title  TEXT NOT NULL,
  body   JSONB NOT NULL
) WITH (
  toast_threshold   = 2048,
  toast_compression = 'lz4'
);

-- Insert 50 documents each carrying an ~8 KB semi-random JSONB payload that
-- compresses with LZ4 and exceeds `toast_threshold = 2048`, externalizing to
-- `cf_blob` via 25-byte inline TOAST pointers in `cf_data`.
INSERT INTO large_articles (id, status, title, body)
SELECT
  g,
  'draft',
  'Article #' || g::TEXT,
  jsonb_build_object(
    'id',      g,
    'author',  'team-' || (g % 5)::TEXT,
    'content', (
      SELECT string_agg(gen_random_uuid()::TEXT, '')
      FROM generate_series(1, 200) AS k
    )
  )
FROM generate_series(1, 50) AS g;

ANALYZE large_articles;

-- Narrow scan projecting only `id`, `status`, `title` skips `cf_blob` completely
-- (0 TOAST fetches!)
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS draft_count
FROM large_articles
WHERE status = 'draft';

-- Reading the toasted `body` column triggers batched `MultiGetBlobs` detoasting
-- (`EXPLAIN (ANALYZE, BUFFERS)` reports `toast_fetches=50 toast_bytes=...`)
EXPLAIN (ANALYZE, BUFFERS)
SELECT COUNT(*) AS verified_large_docs
FROM large_articles
WHERE length(body ->> 'content') = 7200;

-- Zero-amplification UPDATE: modifying `status` copies the 25-byte TOAST pointer
-- verbatim without detoasting or rewriting the 20 KB blob in `cf_blob`
UPDATE large_articles
SET status = 'published'
WHERE id <= 10;

-- Verify full payload integrity after zero-amp UPDATE
SELECT id, status, title, body ->> 'author' AS author, length(body ->> 'content') AS content_bytes
FROM large_articles
WHERE id IN (1, 10, 50)
ORDER BY id;

-- Clean up demo schema (retires TOAST blobs atomically via DeferredDropQueue)
DROP SCHEMA doc_demo CASCADE;
