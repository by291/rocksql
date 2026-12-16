# Native CSR/CSC Graph Indexes (`USING graph`)

RockSQL provides a first-class **`USING graph`** Compressed Sparse Row / Compressed Sparse Column (CSR/CSC) sidecar index access method over standard relational edge tables. Any existing table with `(src_col, dst_col)` columns (plus optional `weight_col` and `label_col`) can attach a transactional, MVCC-consistent, memory-governed CSR/CSC graph index with zero graph-only table lock-in and full compatibility with relational joins, HNSW vector search, and BM25 full-text ranking in a single ACID snapshot (**GraphRAG**).

Related documentation:
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Compile Firewalls & Dependency Rules](../architecture/compile-firewalls.md)
- [Vector Search & HNSW Indexes](./vector-hnsw.md)
- [Full-Text BM25 & Jieba Tokenization](./fulltext-bm25.md)
- [Memory Governance & Spill Engine](../runtime/memory-governance.md)
- [SQL Reference](../query/sql-reference.md)

---

## 1. DDL, Catalog & Lifecycle

### 1.1 `CREATE INDEX ... USING graph`

```sql
CREATE INDEX [IF NOT EXISTS] idx_entity_graph
  ON [schema.]entity_edges
  USING graph (src_id, dst_id)
  WITH (
    directed   = true,      -- true (default, CSR + CSC) | false (symmetric CSR)
    weight_col = 'weight',  -- optional numeric column (INT4/INT8/FLOAT8/NUMERIC)
    label_col  = 'rel'      -- optional TEXT/VARCHAR column
  );
```

- **Validation Rules** (`src/binder/bind_ddl_index.cpp`):
  - Exactly **2 key columns** `(src_col, dst_col)` with identical type kind:
    - Integer (`INT4` / `INT8` -> canonical `GraphNodeKeyKind::INT64`)
    - `UUID` (`GraphNodeKeyKind::UUID`)
    - String (`TEXT` / `VARCHAR` -> `GraphNodeKeyKind::TEXT`)
  - Rejects `UNIQUE`, `DESC`, and column operator classes (`0A000`).
  - `directed`: boolean (default `true`).
  - `weight_col`: optional existing numeric column (`INT4`, `INT8`, `FLOAT8`, or `NUMERIC`; `NULL` or `NaN` weights at runtime coerce to `1.0`).
  - `label_col`: optional existing `TEXT` / `VARCHAR` column.
  - Rows where `src_col IS NULL` or `dst_col IS NULL` are silently skipped (no edge emitted).
  - Online non-blocking autocommit DDL (`SHARE_UPDATE_EXCLUSIVE` MDL; rejects explicit transaction blocks with `25001`).

### 1.2 Catalog, Schema Evolution, `TRUNCATE` & `DROP`

- **Open-Closed Index AM**: Stored via `GraphIndexSpec` (`src/catalog/index_am.hpp`, `pg_am.oid = 603`, `amname = 'graph'`). Columns are referenced by immutable `col_id`, so O(1) `ALTER TABLE RENAME COLUMN` and unrelated `ADD`/`DROP COLUMN` require zero graph rebuild.
- **`ALTER TABLE DROP COLUMN`**: Rejects dropping `src`, `dst`, `weight_col`, or `label_col` with `2BP01` (`DEPENDENT_OBJECTS_STILL_EXIST`) unless `CASCADE` drops the graph index.
- **`ALTER TABLE ALTER COLUMN TYPE`**: Rejects incompatible type changes; compatible changes on edge columns trigger clean index rebuild.
- **O(1) `TRUNCATE TABLE`**: Rotates `sidecar_artifact_id` alongside `storage_id` while retiring pre-truncate artifact directories through `DeferredDropQueue`. Older `REPEATABLE READ` snapshots automatically fall back to ephemeral MVCC reconstruction against their historical `storage_id`.
- **Transactional `DROP INDEX`**: Honors full `BEGIN ... ROLLBACK` vs. `COMMIT`, marking the live sidecar `is_dropping = true` on commit and reclaiming files via `DeferredDropQueue`.

---

## 2. Storage Architecture & Compile Firewall (`src/graph_index/`)

`src/graph_index/` sits inside `rocksql_execution` and is enforced by **Rule 3j** in `scripts/check_layer_deps.py`: zero transitive includes from `columnar/`, `vector_index/`, `text_index/`, `rocksdb`, `asio`, `protobuf`, or upper query/server layers.

### 2.1 Two-Layer Zero-Hash Node & Label Dictionaries (`GraphNodeDict`, `GraphLabelDict`)

- Maps external SQL node keys (`INT64`, `UUID`, `TEXT`) to dense contiguous `uint32_t` vertex IDs (`GraphVid`) sorted in canonical ascending key order (`vid = 0 .. N - 1`), and edge labels to 1-based `GraphLabelId`s (`0 = NULL`).
- **Zero-Hash Immutable Mode**: Base segments store only contiguous sorted flat arrays (`int64_t[]` at `8 B/node`, `PgUuid[]` at `16 B/node`, or UTF-8 `offsets[] + char[]` arena) with **zero forward hash tables** (~62%–71% dictionary RAM reduction and zero hash rebuild on cold reload). `Find()` uses branchless binary search for `INT64`/`UUID` (`~20 ns` / `~54 ns` on 50K nodes) and sorted arena binary search for `TEXT` and labels; `Resolve()` is O(1).
- **Mutable Overlay Mode**: Delta and RYOW layers extend the base dictionary with dense overlay `vid`s (`>= base_node_count`) backed by O(1) `ankerl::unordered_dense::map` and pointer-stable `std::deque<std::string>` so newly inserted vertices require zero base-segment mutation.

### 2.2 Immutable CSR + CSC Segment Format v2 (`seg_<gen>.graph`)

Each generation is persisted atomically via `src/common/base/atomic_file.{hpp,cpp}` (`manifest.bin` + `seg_<gen>.graph`) with a fixed 104-byte header (`version = 2`), little-endian bulk-loadable arrays, and an **XXH3-64** trailer checksum:
- **Directed (`directed = true`)**: Stores both outgoing **CSR** (`out_offsets`, `out_dst_vids`, `out_edge_ids`, optional `out_weights`, optional `out_label_ids`) and incoming **CSC** (`in_offsets`, `in_src_vids`, `in_edge_ids`, optional `in_weights`, optional `in_label_ids`), with each adjacency list sorted by `(neighbor_vid, edge_id)` for O(deg_a + deg_b) two-pointer intersection.
- **Undirected (`directed = false`)**: Stores a single symmetric CSR (each undirected edge `{u, v}` indexed once in both adjacency lists; self-loops `{u, u}` indexed strictly once).
- **Section 5 Compact MVCC & Zero-Hash Sorted PK Table**:
  - Logical edges (`eid = 0 .. E - 1`) are stored in canonical ascending `(logical_pk, create_ts, delete_ts)` order (verified in O(E) on load), so `FindLiveEdgeByPk()` and `ForEachEdgeByPk()` binary-search `(pk_offsets, pk_arena)` directly with **zero PK hash tables** in RAM (`~28 B/edge` saved).
  - **`kFlagOmitDeleteTs`** (header bit 4): Losslessly omits `edge_delete_ts` in RAM and on disk (`8 B/edge` saved) whenever `deleted_edge_count == 0`.
  - **`kFlagOmitCreateTs`** (header bit 3): Stores a single 8-byte `uniform_create_ts` instead of `edge_create_ts[E]` (`8 B/edge` saved) whenever all edges share one creation timestamp or satisfy `max_create_ts <= min_visible_snapshot_ts` (automatic on snapshot builds and GC-clean compactions; automatically retains per-edge timestamps whenever an older active `REPEATABLE READ` snapshot requires historical visibility).
  - **Memory & Disk Density**: A compacted 50K-node / 500K-edge weighted directed `INT64` segment uses **~21.1 MiB RAM (~44.2 B/edge)** and **~21.1 MiB on disk**, reloading from disk in **~4.5 ms (~111M edges/s)**.
- **Zero-WAL Crash Recovery & Format Upgrade**: On `Database::Open()`, `GraphIndexManager` loads `manifest.bin` + `seg_<gen>.graph`, validates checksums, format version (`v2`), and `durable_applied_ts` against the recovered RocksDB global timestamp, and replays only the missing `ChangeStream` tail (automatically rebuilding cleanly from the live RowStore snapshot into v2 on any corrupt, older-version, or ahead-of-timeline artifact).

### 2.3 Incremental Sync, MVCC Compaction & Eviction

- **Incremental Catch-Up**: `GraphIndexManager` integrates directly with RockSQL's shared `SidecarEngine`, lock-free `SidecarSyncDriver`, and `SidecarCoordinator`. Committed row changes append into the multi-version `GraphDeltaStore` keyed by logical PK, while deleted base-segment edges are recorded in `GraphTombstoneMap` with `delete_ts`.
- **GC-Gated Compaction**: Compaction merges `(base, tombstones, delta)` into a fresh immutable `seg_<gen+1>.graph` under `safe_gc_ts` (advancing `min_visible_snapshot_ts`) so active snapshots remain intact while expired tombstones and orphaned vertices are purged.
- **Memory Sub-Cap & Single-Flight Cold Reload**: Resident bytes are accounted under `RootMemoryPool::GRAPH_INDEX` (`--graph-index-memory-limit` / `ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT`). Under pressure, `src/runtime/sidecar_residency.{hpp,cpp}` selects LRU victims (`READY -> EVICTED`) with anti-thrash protection; subsequent queries trigger single-flight disk reload (`EVICTED -> RELOADING -> READY`).

---

## 3. MVCC Visibility, RYOW Overlay & Runtime Fallback Contract

Every graph query reads through an immutable, lock-free `GraphReadView` pinning `(base, tombstones, delta, ryow, read_ts)`:

1. **Fast Path**: Clean `READY` index caught up to `read_ts` (`>= min_visible_snapshot_ts`) serves directly from pinned CSR/CSC + delta views.
2. **O(W) RYOW Overlay**: Reuses `SidecarScanHelper::ScanUncommittedTableRows` (`src/execution/operators/sidecar_scan_helper.cpp`, short-circuiting in O(1) when the transaction has no uncommitted writes on the table). Uncommitted `INSERT`, `UPDATE`, `DELETE`, `UPDATE SET src/dst = NULL`, and `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` are reflected bit-for-bit identically to RowStore.
3. **Exact Runtime Fallback Contract**:
   - **`read_ts < min_visible_snapshot_ts` or Historical / Same-Txn `TRUNCATE` Generation**: Transparently builds an ephemeral CSR/CSC snapshot via `BuildEphemeralSegmentAtSnapshot` (bounded by `OperatorMemoryPool` / `work_mem`, still layering RYOW), reported in `EXPLAIN (ANALYZE, BUFFERS)` as `fallback=ephemeral_mvcc`.
   - **Un-Reloadable `EVICTED` Index** (exceeds `GRAPH_INDEX` budget): Fails fast with **`53200 OUT_OF_MEMORY`** (never amplifies RAM via ephemeral fallback).
   - **Catch-Up Timeout / `RESYNCING` / `FAILED` State / `statement_timeout` / `pg_cancel_backend()`**: Fails cleanly with **`57014 QUERY_CANCELED`**.
   - **Dropped / Missing Index**: Fails cleanly with **`42704 UNDEFINED_OBJECT`**.

---

## 4. Complete SQL Function Matrix (10 Functions)

All 10 built-ins live in `src/function/builtins/graph.cpp` (`rocksql_core`), isolated from `src/graph_index/` (`rocksql_execution`) via the pure-virtual `GraphQueryProvider` interface (`src/function/graph_query_provider.hpp`).

### 4.1 Table-Valued Functions (7)

| Function | Defaults | Output Schema (`<NodeT>` = `BIGINT` / `UUID` / `TEXT`) |
| :--- | :--- | :--- |
| `graph_neighbors(idx, node_id [, dir [, label]])` | `'out'`, `NULL` | `(node_id <NodeT>, label TEXT, weight FLOAT8)` |
| `graph_bfs(idx, start_id, max_hops [, dir [, label]])` | `'out'`, `NULL` | `(node_id <NodeT>, hop INT4, parent_id <NodeT>, path <NodeT>[], path_weight FLOAT8)` |
| `graph_shortest_path(idx, src_id, dst_id [, max_hops [, dir [, label]]])` | `16`, `'out'`, `NULL` | `(step INT4, node_id <NodeT>, label TEXT, weight FLOAT8)` |
| `graph_dijkstra(idx, src_id, dst_id [, max_weight [, dir [, label]]])` | `NULL` (`+inf`), `'out'`, `NULL` | `(step INT4, node_id <NodeT>, label TEXT, edge_weight FLOAT8, cum_weight FLOAT8)` |
| `graph_pagerank(idx [, damping [, max_iters [, tolerance [, weighted]]]])` | `0.85`, `20`, `1e-6`, `false` | `(node_id <NodeT>, score FLOAT8)` |
| `graph_wcc(idx)` | — | `(node_id <NodeT>, component_id <NodeT>)` |
| `graph_common_neighbors(idx, node_a, node_b [, dir [, label]])` | `'out'`, `NULL` | `(node_id <NodeT>)` |

### 4.2 Scalar Functions (3)

All 3 scalar functions are registered with `FunctionVolatility::STABLE` and `is_strict = false` (so `label = NULL` matches all edges without forcing SQL `NULL` in `LEFT JOIN` predicates):

| Function | Defaults | Return Type |
| :--- | :--- | :--- |
| `graph_degree(idx, node_id [, dir [, label]])` | `'out'`, `NULL` | `BIGINT` |
| `graph_reachable(idx, src_id, dst_id [, max_hops [, dir [, label]]])` | `16`, `'out'`, `NULL` | `BOOLEAN` |
| `graph_jaccard(idx, node_a, node_b [, dir [, label]])` | `'out'`, `NULL` | `FLOAT8` |

### 4.3 Key Semantic Guarantees

- **Static `idx` Argument & MDL Safety**: `idx` must be a non-NULL static string literal (`'[schema.]index_name'`; non-constant -> `0A000`, `NULL` -> `22023`, missing -> `42704`, non-graph -> `22023`). `MdlExtractor` acquires canonical `(SCHEMA, TABLE, INDEX)` `ACCESS_SHARE` MDL before bind/execution (including standalone autocommit queries), and `PlanCacheManager` invalidates plans on owning-table DDL as well as unqualified `search_path` shadowing.
- **Views & `search_path` Stability**: TVFs bind `(table_id, index_id)` directly into `GraphTableFuncBindData`, and scalar calls canonicalize arg 0 to `"schema"."index"` at bind time so views always resolve their `created_search_path` target regardless of caller `search_path`.
- **NULL & Missing Nodes**: Any `NULL` endpoint emits `0` rows (TVF) or SQL `NULL` (scalar). Missing non-NULL nodes yield `0` rows (`neighbors`/`shortest_path`/`dijkstra`/`common_neighbors`), 1 hop-0 row (`bfs`, or `src == dst` in `shortest_path`/`dijkstra`), `0` (`degree`), `false` (`reachable`, or `true` when `src == dst`), and `0.0` (`jaccard`).
- **Determinism & Multi-Edges**: `graph_neighbors` preserves parallel edges; `graph_bfs`/`graph_shortest_path`/`graph_dijkstra` select the minimum-weight parallel edge; `graph_common_neighbors` and `graph_jaccard` deduplicate multi-edges (`Jaccard` in `[0.0, 1.0]`); `graph_wcc` sets `component_id` to the minimum external `<NodeT>` key in each component; `graph_dijkstra` rejects negative weights (`w < 0.0`) with `22023` (`+Infinity` `max_weight` is treated as unbounded); `graph_pagerank(..., weighted = true)` rejects non-positive weights (`w <= 0.0`) with `22023`.

---

## 5. Execution Engine, `LATERAL` Caching & Single-Snapshot GraphRAG

- **Lazy Statement-Scoped Provider**: `PipelineBuilder` allocates `ExecGraphQueryAdapter` (`src/execution/graph_query_adapter.cpp`) on `ExecContext::QueryState::graph_provider` **only** when the physical plan references one of the 10 graph built-ins (`IsGraphQueryBuiltinName`), imposing zero overhead on non-graph OLTP queries. `PointPlanner` routes single-row PK queries containing graph scalars through `PipelineBuilder`.
- **Single-Flight `LATERAL` & Parallel View Cache**: `ExecGraphQueryAdapter` caches pinned `GraphReadView` + RYOW overlays per `index_id` with single-flight coordination (`cache_mu_` + `cache_cv_`), so a `LATERAL` GraphRAG query expanding 100 vector seeds pins the CSR index strictly **once** per statement.
- **Vectorized Scalar Chunk Evaluators & Zero-Boxing TVF Cursors**: `graph_degree`, `graph_reachable`, and `graph_jaccard` execute batch-vectorized chunk evaluators (`EvalDegreeChunk`, `EvalReachableChunk`, `EvalJaccardChunk`) directly over `Vector` buffers (`~17.5M rows/s` on `graph_degree`), while all 7 TVFs write directly into flat output `Vector` buffers without per-cell `Value` boxing.
- **Column Pruning (`projected_columns`)**: When outer queries omit `g.path` from `graph_bfs`, `PhysicalTableFuncSource` passes `projected_columns` into `OpenBfs`, skipping per-row `path <NodeT>[]` array construction.
- **High-Throughput Single-Core & Multi-Core Kernels**:
  - **Bidirectional CSR+CSC `GraphDijkstra`**: Alternates forward (`out_*`) and reverse (`in_*`) min-heap expansions with an exact `d_f + d_b >= mu` stopping condition (nearly 9x faster than unidirectional search).
  - **Multi-Core `CooperativeScheduler` Analytics**: On clean segments with `>= 100,000` edges, `GraphPageRank` executes a fused single-barrier CSC Pull parallel power iteration with edge-balanced vertex ranges (`BuildEdgeBalancedRanges`) and subnormal/overflow-safe scaling; `GraphWcc` executes lock-free atomic CAS min-root union-find. Both remain strictly deterministic and bounded by `olap_max_cores`.
- **Unified Cooperative Guard (`GraphOpGuard`)**: All 10 traversal and analytics algorithms share `src/graph_index/graph_op_guard_internal.hpp`, polling `SessionActivity::CheckCancelled()` (`statement_timeout` & `pg_cancel_backend()`) and `QueryExecutionBudget::OnBatchCheckpoint()` every 4,096 steps while amortizing scratch allocations via `BufferedGraphReservation` against `OperatorMemoryPool`.

### Single-Snapshot ACID GraphRAG Pattern

```sql
WITH seeds AS (
  SELECT id, title
  FROM entities
  ORDER BY emb <=> '[1,0,0,0]'::vector
  LIMIT 5
),
pr AS (
  SELECT node_id, score FROM graph_pagerank('idx_entity_graph', 0.85, 20, 1e-6, true)
)
SELECT s.id AS seed_id, g.node_id, g.hop, e.title,
       bm25_score(e.title, e.body, 'graph rag') AS lex_score,
       pr.score AS authority
FROM seeds s,
     LATERAL graph_bfs('idx_entity_graph', s.id, 2, 'both') AS g
JOIN entities e ON e.id = g.node_id
JOIN pr ON pr.node_id = g.node_id
WHERE g.hop > 0
ORDER BY g.hop ASC, lex_score DESC, authority DESC
LIMIT 20;
```

See the runnable idempotent demo in [`examples/14_graph_csr_and_graphrag.sql`](../../examples/14_graph_csr_and_graphrag.sql).

---

## 6. Configuration, Observability & Benchmarking

### 6.1 CLI Flag & Session GUCs

| Setting | Scope | Default | Range / Notes |
| :--- | :--- | :--- | :--- |
| `--graph-index-memory-limit` / `ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT` | `POSTMASTER_RO` | `0` (`25%` of OLAP cap when global budget set) | Hard byte ceiling for `RootMemoryPool::GRAPH_INDEX` |
| `graph.sync_wait_timeout_ms` | `USERSET` | `5000` | `0..300000` ms bounded catch-up wait |
| `graph.max_hops` | `USERSET` | `32` | `1..1024` hop ceiling (`22023` if exceeded) |
| `graph.max_visited_nodes` | `USERSET` | `1000000` | `1000..100000000` safety cap (`53200` if exceeded) |

### 6.2 Telemetry Views & `EXPLAIN (ANALYZE, BUFFERS)`

- **`pg_catalog.rocksql_graph_indexes`** (21 columns): `index_id`, `schema_name`, `table_name`, `index_name`, `state`, `key_type`, `directed`, `has_weights`, `has_labels`, `node_count`, `live_edge_count`, `deleted_edge_count`, `delta_edge_count`, `segment_gen`, `resident_bytes`, `applied_ts`, `durable_applied_ts`, `lag_ts`, `evict_count`, `reload_count`, `last_error`.
- **`pg_catalog.rocksql_memory_pools`**: Reports the dedicated `graph_index` tier row alongside `vector_index` and `text_index`.
- **`EXPLAIN (ANALYZE, BUFFERS)`**: Emits structured `TableFuncState::FormatTelemetry()` counters on `FunctionScan` nodes: `(index=..., visited_nodes=..., expanded_edges=..., csr_hits=..., delta_hits=..., ryow_edges=...)` plus `fallback=ephemeral_mvcc` and `ephemeral_bytes=...` when active.

### 6.3 Microbenchmark Suite (`rocksql_bench_graph_csr`)

```bash
cmake --build build --target rocksql_bench_graph_csr -j
./build/rocksql_bench_graph_csr
```

Measures CSR+CSC segment build and Format v2 cold-reload throughput (`BM_GraphSegmentLoad500K`: **~4.5 ms / 111M edges/s**, **~44.2 B/edge** RAM & disk), zero-hash `GraphNodeDict::Find` latency (`INT64` ~20 ns, `UUID` ~54 ns, `TEXT` ~138 ns on 50K nodes), path-pruned vs. materialized `GraphBfs`, end-to-end SQL `graph_bfs` vs. B-Tree `WITH RECURSIVE` CTEs, bidirectional `graph_shortest_path` and `graph_dijkstra`, vectorized SQL `graph_degree`/`graph_reachable`/`graph_jaccard` batches, 50K-node / 500K-edge multi-core `GraphPageRank` (`1T -> 7T`, **~1.9 ms / 265M edges/s**) and `GraphWcc` (`1T -> 7T`, **~1.0 ms / 494M edges/s**), and single-snapshot HNSW + `LATERAL graph_bfs` + BM25 GraphRAG latency.
