# RockSQL Hands-On Examples

A progressive, self-contained, idempotent showcase of RockSQL — from a 5-second CRUD quickstart to dual-engine HTAP, CBO query optimization, analytical SQL, modern PostgreSQL types, transactional DDL, live engine observability, and dual-connection concurrency (`SERIALIZABLE` SSI + `FOR UPDATE SKIP LOCKED`).

---

## 1. Quick Start (30 Seconds)

Build and start `rocksql-server` (if not built yet):

```bash
cmake --preset default
cmake --build build --target rocksql-server -j

./build/rocksql-server --host 127.0.0.1 --port 7654 --data-dir /tmp/rocksql_examples_data
```

In a second terminal, run any SQL example with `psql` (each example isolates its objects in a dedicated schema via `CREATE SCHEMA` + `SET search_path` and cleans up with `DROP SCHEMA ... CASCADE`, so scripts can be re-run safely):

```bash
# Option A: connect over TCP
psql -h 127.0.0.1 -p 7654 -U postgres -f examples/00_quickstart_crud.sql

# Option B: connect over local Unix Domain Socket (/tmp/.s.PGSQL.7654, default)
psql -p 7654 -U postgres -f examples/00_quickstart_crud.sql
```

Run the dual-connection concurrency demo (pure Python 3 standard library — **zero third-party dependencies**, no `psycopg` install needed):

```bash
python3 examples/08_concurrency_ssi_and_skip_locked.py --host 127.0.0.1 --port 7654
```

---

## 2. Example Roadmap (Beginner to Advanced)

| # | File | Level | Highlights |
|---|---|---|---|
| `00` | [`00_quickstart_crud.sql`](00_quickstart_crud.sql) | Beginner | Basic table creation, `INSERT`/`UPDATE ... RETURNING`, `DELETE`, transactions, and `SAVEPOINT` rollback |
| `01` | [`01_joins_indexes_and_explain.sql`](01_joins_indexes_and_explain.sql) | Beginner | Users + orders join; `EXPLAIN (ANALYZE, BUFFERS)` before vs. after a composite index (`SeqScan + TopN` -> `IndexScan` / covering index + sort elimination) |
| `02` | [`02_htap_row_vs_columnar.sql`](02_htap_row_vs_columnar.sql) | Core | **Dual-Engine HTAP**: 100K-row wide table serving both OLTP PK point lookups and Zstd PAX columnar aggregations; side-by-side `enable_columnar_scan = on/off` comparison + RYOW consistency |
| `03` | [`03_optimizer_cbo_magic.sql`](03_optimizer_cbo_magic.sql) | Core | **CBO Optimizer**: star-join DPhyp + HashJoin Runtime Filter pruning, correlated `EXISTS` unnesting (`MergeJoin [SEMI]`), `PartitionedTopN`, `Index-Only MAX`, and `LATERAL` `AsOfJoin` |
| `04` | [`04_analytics_window_recursive.sql`](04_analytics_window_recursive.sql) | Core | **Analytical SQL**: `WITH RECURSIVE` hierarchy traversal, `ROLLUP` + `FILTER (WHERE ...)`, sliding window moving averages, running totals, and `LAG` |
| `05` | [`05_modern_types_jsonb_array_struct.sql`](05_modern_types_jsonb_array_struct.sql) | Intermediate | **Modern PG Types**: binary `JSONB` path/containment ops, `ARRAY` + `LATERAL unnest` + `array_agg`, `CREATE TYPE` composite `STRUCT`, `NUMERIC`, and `TIMESTAMPTZ AT TIME ZONE` |
| `06` | [`06_transactional_ddl_and_schema_evolution.sql`](06_transactional_ddl_and_schema_evolution.sql) | Intermediate | **Transactional DDL & O(1) Evolution**: MVCC `CREATE`/`ALTER TABLE` rollback + `SAVEPOINT`, O(1) zero-rewrite `ADD`/`DROP COLUMN`, and online `ALTER TABLE ... SET (columnar_mode = 'replica')` |
| `07` | [`07_observability_pg_catalog.sql`](07_observability_pg_catalog.sql) | Intermediate | **Live Engine Introspection**: query `pg_catalog.rocksql_*` virtual views for memory pools, RocksDB cache, `SpillEngine`, MLFQ scheduler, columnar replicas, logs, and `FlightRecorder` |
| `08` | [`08_concurrency_ssi_and_skip_locked.py`](08_concurrency_ssi_and_skip_locked.py) | Concurrency | **Dual-Connection Live Concurrency**: true `SERIALIZABLE` SSI write-skew detection (`SQLSTATE 40001`) + non-blocking `FOR UPDATE SKIP LOCKED` job queue |
| `09` | [`09_vector_rag_search.sql`](09_vector_rag_search.sql) | Vector / AI | **Native Vector Search & 3-Way HTAP RAG**: `VECTOR(8)`, online `CREATE INDEX ... USING hnsw`, CBO switching across HNSW / B-Tree+TopN / PAX `ColumnarScan` `AVG(embedding)`, `rocksql_vector_indexes`, and RYOW transactional search |
| `10` | [`10_hybrid_search_rag.sql`](10_hybrid_search_rag.sql) | Hybrid RAG | **Native BM25F Full-Text & Hybrid Vector RRF**: multi-column weighted `USING bm25`, phrase & negation queries, CJK tokenization + UTF-8 `bm25_snippet`, single-query SQ8 HNSW + BM25F Reciprocal Rank Fusion (`rrf_score` / `rrf_score_weighted`), `rocksql_text_indexes`, and RYOW search |
| `11` | [`11_listen_notify_pubsub.py`](11_listen_notify_pubsub.py) | Pub/Sub | **Native Transactional `LISTEN / NOTIFY`**: real-time idle async `'A'` push (zero polling), transactional rollback & `SAVEPOINT` isolation, `pg_notify(...)`, reactive `FOR UPDATE SKIP LOCKED` job worker, and `rocksql_notify_stats` telemetry |
| `12` | [`12_copy_csv_jsonl_excel.py`](12_copy_csv_jsonl_excel.py) | ETL / Wire | **Extended `COPY` Protocol (CSV / JSONL / Excel `.xlsx`)**: streaming `COPY IN/OUT` over PostgreSQL v3 wire (`psql \copy` / `psycopg3`), `HEADER 'match'`, `ON_ERROR 'ignore'`, `WHERE` filtering, `JSONB`/`VECTOR`/`ARRAY` JSONL, native binary `.xlsx` workbook export/re-import, and `rocksql_copy_stats` telemetry |
| `13` | [`13_trigram_like_regex_similarity.sql`](13_trigram_like_regex_similarity.sql) | Full-Text / Pattern | **Native Trigram (`USING trigram`) Inverted Index**: online `USING trigram`, Leapfrog/Galloping acceleration for `LIKE '%...%'` / `ILIKE` / `%.c` / 2-char Chinese (`%北京%`) / POSIX regex (`~`, `~*`), `show_trgm()` & WAND Top-K `similarity()`, `rocksql_text_indexes` telemetry, and RYOW parity |
| `14` | [`14_graph_csr_and_graphrag.sql`](14_graph_csr_and_graphrag.sql) | Graph / GraphRAG | **Native CSR/CSC Graph Index (`USING graph`) & ACID GraphRAG**: online `USING graph` with weights/labels, all 10 SQL traversal & analytics functions (`graph_neighbors`, `graph_bfs`, `graph_shortest_path`, `graph_dijkstra`, `graph_degree`, `graph_reachable`, `graph_pagerank`, `graph_wcc`, `graph_common_neighbors`, `graph_jaccard`), RYOW + `SAVEPOINT`, `rocksql_graph_indexes` telemetry, and single-query HNSW + `LATERAL graph_bfs` + BM25 + PageRank GraphRAG |
| `15` | [`15_document_db_jsonb_gin_sqljson_toast.sql`](15_document_db_jsonb_gin_sqljson_toast.sql) | Document DB | **Full-Stack SQL Document DB (`JSONB` + Inline `GIN` + `JSONPath` + `SQL/JSON` + `TOAST`)**: zero-DOM binary `JSONB` mutations & `WITH ORDINALITY` TVFs, inline transactional `USING gin` (`jsonb_ops` & `jsonb_path_ops`) with Bloom-probing `EXPLAIN` telemetry & RYOW/SAVEPOINT, `jsonpath` (`@@` GIN pushdown + `$vars`), `SQL/JSON` (`JSON_OBJECT`/`VALUE`/`QUERY`/`EXISTS`) & streaming `JSON_TABLE` (`NESTED PATH` + `VIEW`), and `cf_blob` `TOAST` skip-detoast / batched `MultiGetBlobs` / zero-amp `UPDATE` |
| `16` | [`16_spatial_htap_gis_rtree_pax_join.sql`](16_spatial_htap_gis_rtree_pax_join.sql) | Spatial HTAP | **Full-Stack Spatial HTAP (`GEOMETRY` + Sidecar `USING gist` STR-Tree + PAX Spatial ZoneMaps + Parallel `SPATIAL_JOIN`)**: `GEOMETRY(Subtype, 4326)` typmod, WKT/EWKT/GeoJSON/WGS84 Haversine & `ST_Extent`, online `USING gist` (`rtree` alias) with Best-First filtered exact KNN (`<->`) & MVCC RYOW/`SAVEPOINT`, index-free PAX RowGroup + Mini-Block spatial ZoneMap pruning (`VACUUM` + `ANALYZE`), and native parallel `SPATIAL_JOIN` (`INNER`/`ANTI`/`ST_DWithinSphere` + typmod-safe 3-way DPhyp reordering) |
| `17` | [`17_partitioning_and_three_mode_columnar.sql`](17_partitioning_and_three_mode_columnar.sql) | Partitioning / HTAP | **Declarative Partitioning & Three-Mode Columnar Storage (`REPLICA` / `TIERED` / `APPEND_ONLY USING pax`)**: `RANGE`/`LIST`/`HASH` partitioning with routing, cross-partition `UPDATE`, zero-copy `ATTACH`/`DETACH` & CBO pruning, auto time-interval partitioning + TTL (`partition_interval`/`retention`), `columnar_order_by` ZoneMap pruning, `TIERED` online `HOT <-> COLD` seal/thaw + `S_patch` overlay & PK Bloom, `USING pax` dual-path Direct-to-PAX vs. `S_stage` + three-layer scan, targeted `VACUUM <table>;`, and unified `pg_catalog.rocksql_columnar_tables` telemetry |
| `18` | [`18_timeseries_analytics_and_cagg.sql`](18_timeseries_analytics_and_cagg.sql) | Time-Series | **Time-Series Analytics & Continuous Aggregates**: `time_bucket`, `time_bucket_gapfill` + `locf()`/`interpolate()`, `first()`/`last()`, Stage 3B PAX `DELTA_OF_DELTA` + `ALP` time-series codecs (`rocksql_pax_encoding_stats`), and `TIERED` real-time Continuous Aggregates (`CREATE MATERIALIZED VIEW ... WITH (continuous = on, realtime = on)` + incremental `REFRESH ... CONCURRENTLY`) |
| `19` | [`19_low_latency_kv_store.sql`](19_low_latency_kv_store.sql) | Low-Latency KV | **Low-Latency Embedded & Unified-PG KV Engine (`cf_kv`)**: non-MVCC point `get`/`put`/`del`/`exists`/`ttl`/`expire` with NX/XX & TTL, atomic `incr` rate limiter & `cas` distributed locks, binary-safe `*_bytes`, batched `mget`/`mput`, `del_prefix`, streaming `rocksql_kv_scan` `LEFT JOIN` with SQL tables, `rocksql.kv_sync_wal` GUC, `rocksql_kv_compact()`, and `pg_catalog.rocksql_kv_stats` telemetry |
