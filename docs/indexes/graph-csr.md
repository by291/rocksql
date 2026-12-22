# Native CSR/CSC Graph Indexes (`USING graph`)

RockSQL provides a first-class **`USING graph`** Compressed Sparse Row / Compressed Sparse Column (CSR/CSC) sidecar index access method over standard relational edge tables. Any existing table with `(src_col, dst_col)` columns (plus optional `weight_col` and `label_col`) can attach a transactional, MVCC-consistent, memory-governed CSR/CSC graph index with zero graph-only table lock-in and full compatibility with relational joins, HNSW vector search, and BM25 full-text ranking in a single ACID snapshot (**GraphRAG**).

Related documentation:
- [System Architecture Overview](../architecture/overview.md)
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Compile Firewalls & Dependency Rules](../architecture/compile-firewalls.md)
- [Vector Search & HNSW Indexes](./vector-hnsw.md)
- [Full-Text BM25 & Jieba Tokenization](./fulltext-bm25.md)
- [Memory Governance & Spill Engine](../runtime/memory-governance.md)
- [Cooperative MLFQ Scheduler](../runtime/scheduler.md)
- [SQL Reference](../query/sql-reference.md)

---

## 1. DDL, Catalog & Schema Evolution Lifecycle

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

- **Bind & Validation Rules** (`src/binder/bind_ddl_index.cpp`):
  - Exactly **2 key columns** `(src_col, dst_col)` with identical type kind:
    - Integer (`INT4` / `INT8` -> canonical `GraphNodeKeyKind::INT64`)
    - `UUID` (`GraphNodeKeyKind::UUID`, canonical unsigned RFC 4122 big-endian byte order)
    - String (`TEXT` / `VARCHAR` -> `GraphNodeKeyKind::TEXT`, canonical bytewise UTF-8 order)
  - Rejects `UNIQUE`, `DESC`, column operator classes, and unsupported `WITH` options (`0A000` / `22023`).
  - `directed`: boolean (default `true`).
  - `weight_col`: optional existing column of type `INT4`, `INT8`, `FLOAT8`, or `NUMERIC` (stored internally as `double`; SQL `NULL` or `NaN` weights coerce to `1.0`).
  - `label_col`: optional existing `TEXT` / `VARCHAR` column (`NULL` maps to `kNullGraphLabelId = 0`).
  - Rows where `src_col IS NULL` or `dst_col IS NULL` are silently skipped (no edge emitted).
  - **Online Non-Blocking Autocommit DDL**: Routes through `ExecuteOnlineSidecarCreateIndex` (`src/ddl/ddl_executor.cpp`) under `SHARE_UPDATE_EXCLUSIVE` MDL, prebuilding the initial `.graph` v2 artifact outside the commit leader lock and activating immediately post-commit via `SidecarCoordinator::ActivatePrebuiltBackfill`. Explicit `BEGIN ...` transaction blocks reject `CREATE INDEX ... USING graph` with `25001 ACTIVE_SQL_TRANSACTION` (consistent with `HNSW`, `BM25`, and `TRIGRAM`).

### 1.2 Open-Closed Catalog, Schema Evolution, `TRUNCATE` & `DROP`

- **Open-Closed Index AM**: Stored via immutable `GraphIndexSpec` (`src/catalog/index_am.{hpp,cpp}`, `pg_am.oid = 603`, `amname = 'graph'`, `SidecarKind::GRAPH_INDEX = 3`). `src`, `dst`, `weight_col`, and `label_col` are referenced by immutable `col_id`, so O(1) `ALTER TABLE RENAME COLUMN` and unrelated `ADD`/`DROP COLUMN` require zero graph rebuild.
- **`ALTER TABLE DROP COLUMN`**: Rejects dropping `src`, `dst`, `weight_col`, or `label_col` with `2BP01 DEPENDENT_OBJECTS_STILL_EXIST` unless `CASCADE` drops the graph index.
- **`ALTER TABLE ALTER COLUMN TYPE`**: Rejects incompatible type changes; compatible changes on edge columns (e.g., `INT4 -> INT8`, `NUMERIC -> FLOAT8`, `VARCHAR -> TEXT`) trigger a clean snapshot rebuild under `GraphIndexManager`.
- **O(1) `TRUNCATE TABLE`**: Rotates `sidecar_artifact_id` alongside `storage_id` while retiring pre-truncate artifact directories through `DeferredDropQueue`. Older `REPEATABLE READ` / `SERIALIZABLE` snapshots automatically fall back to ephemeral MVCC reconstruction against their historical `storage_id`.
- **Transactional `DROP INDEX`**: Honors full `BEGIN ... ROLLBACK` vs. `COMMIT` via `TxnDdlJournal`, setting `is_dropping = true` on commit and reclaiming `<data_dir>/graph_index/g_<artifact_id>/` through `DeferredDropQueue` once `full_history_ts_low` passes all active snapshots.

---

## 2. Storage Architecture & Compile Firewall (`src/graph_index/`)

`src/graph_index/` is compiled inside **`rocksql_sidecars`** in RockSQL's **7-library, 24-module acyclic CMake DAG** enforced by `scripts/check_layer_deps.py`:
- **Allowed dependencies**: `storage_stack` (`common/`, `runtime/`, `storage/`, `txn/`, `catalog/`) and `sidecar/`.
- **Strictly forbidden**: `columnar/`, `vector_index/`, `text_index/`, `spatial_index/`, `text/`, `notify/`, `execution/`, `optimizer/`, `parser/`, `binder/`, `ddl/`, `server/`, Protobuf, Asio, `<geos_c.h>`, and RocksDB internals.
- **Private internal headers**: `src/graph_index/graph_op_guard_internal.hpp` is restricted to `src/graph_index/` by `scripts/check_layer_deps.py`'s convention-based `*_internal.hpp` privacy rule.

### 2.1 Zero-Hash Two-Layer Node & Label Dictionaries (`GraphNodeDict`, `GraphLabelDict`)

Every immutable base segment (`GraphSegment`) is a **100% flat-array, zero-hash-table** resident structure:

| Mode | Backing Storage | Forward Lookup (`Find`) | Reverse Lookup (`Resolve` / `LabelOf`) | Memory Footprint |
| :--- | :--- | :--- | :--- | :--- |
| **Immutable `INT64`** | Sorted contiguous `std::vector<int64_t>` | Branchless binary search (`cmp + csel/cmov`, `~20 ns` on 50K nodes) | O(1) array index | **`8 B/node`** (-71% vs. hash) |
| **Immutable `UUID`** | Sorted contiguous `std::vector<PgUuid>` | Branchless binary search (`ComparePgUuid`, `~54 ns` on 50K nodes) | O(1) array index | **`16 B/node`** (-64% vs. hash) |
| **Immutable `TEXT`** | Sorted `imm_text_offsets_` (`4 B`) + `imm_text_arena_` | Binary search on contiguous UTF-8 arena (`~138 ns` on 50K nodes) | O(1) offset slice | **`4 B + len`** (~-62% vs. hash) |
| **Immutable `GraphLabelDict`** | Sorted `imm_offsets_` (`4 B`) + `imm_arena_` | Binary search returning 1-based `GraphLabelId` (`0 = NULL`) | O(1) offset slice | **`4 B + len`** |
| **Mutable Overlay (`Delta` / `RYOW`)** | `vid >= base_node_count`; `std::deque<std::string>` (pointer-stable) + `ankerl::unordered_dense::map` | O(1) hash lookup | O(1) index | Proportional only to uncommitted / uncompacted nodes |

On load (`FromImmutable{Int64,Uuid,Text}`), strict ascending key order and uniqueness are validated in a single $O(N)$ linear pass with zero temporary hash allocations.

### 2.2 Pure `.graph` Format v2 (`seg_<gen>.graph`) & `manifest.bin`

Artifacts reside under `<data_dir>/graph_index/g_<artifact_id>/` and are wrapped in the canonical 32-byte-overhead `SidecarBinaryFrame` v2 envelope (`[0..8) magic8 | [8..12) version=2 | [12..16) flags | [16..24) payload_bytes | payload | 8B XXH3-64 trailer`), written atomically via `sidecar_frame::FinalizeAndWriteFramedFile` (`tmp -> fsync -> rename -> dir fsync`, zero raw POSIX I/O or Protobuf).

#### `seg_<gen>.graph` Binary Layout (Little-Endian, Version 2)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ SidecarBinaryFrame Header (24B) + Segment Metadata (88B) = 112 Bytes    │
│  [0..7]   magic = "RSQGRPH2" (8B)                                       │
│  [8..11]  version = 2 (uint32 LE)                                       │
│  [12..15] flags (uint32 LE):                                            │
│             bit 0: kFlagDirected        bit 1: kFlagHasWeights          │
│             bit 2: kFlagHasLabels       bit 3: kFlagOmitCreateTs        │
│             bit 4: kFlagOmitDeleteTs    bits 5..31: reserved (must be 0)│
│  [16..23] payload_bytes (uint64 LE)                                     │
│  Payload [0..88) metadata (file bytes [24..112)):                       │
│  [0]      key_kind (0=INT64, 1=UUID, 2=TEXT)                            │
│  [1..7]   reserved (7B, must be 0)                                      │
│  [8..15]  artifact_id (uint64)     [16..23] applied_ts (uint64)         │
│  [24..27] num_nodes (uint32)       [28..31] num_labels (uint32)         │
│  [32..39] num_edges (uint64)       [40..47] num_fwd_entries (uint64)    │
│  [48..87] section_offsets[0..4] (5 × uint64 LE, payload-relative;       │
│           section_offsets[0] == 88)                                     │
├─────────────────────────────────────────────────────────────────────────┤
│ Section 1: Strictly Ascending Node Dictionary (`INT64` / `UUID` / `TEXT`)│
│ Section 2: Strictly Ascending Label Dictionary (`offsets[L+1]` + arena) │
│ Section 3: Forward CSR (`out_offsets[N+1]`, `out_dst_vids`,             │
│            `out_edge_ids`, optional `out_weights`, optional `out_labels`)│
│ Section 4: Reverse CSC (`in_*`, present ONLY when `directed == true`)   │
│ Section 5: Compact MVCC & Sorted Primary Key Table                      │
│   • Create TS: 8B `uniform_create_ts` if `kFlagOmitCreateTs`,           │
│                else `edge_create_ts[E]` (8B × E)                        │
│   • Delete TS: 0B if `kFlagOmitDeleteTs`,                               │
│                else `edge_delete_ts[E]` (8B × E)                        │
│   • Logical PKs: `pk_offsets[E+1]` + `pk_arena` in ascending PK order   │
├─────────────────────────────────────────────────────────────────────────┤
│ Fixed 8-Byte Trailer: XXH3-64 checksum over `[0 .. file_size - 8)`      │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Directed vs. Undirected**: Directed graphs store both CSR (`out_*`) and CSC (`in_*`) with each vertex's adjacency slice sorted ascending by `(neighbor_vid, edge_id)` for $O(\deg(a) + \deg(b))$ two-pointer set intersection. Undirected graphs store one symmetric CSR (`{u, v}` emitted once in each list; self-loops `{u, u}` emitted strictly once) and an empty Section 4.
- **Zero-Hash Sorted PK Index**: `GraphSegmentBuilder::Build()` assigns `eid = 0 .. E - 1` in canonical ascending `(logical_pk, create_ts, delete_ts)` order (skipping sorting in $O(E)$ when RocksDB `cf_data` scan rows arrive already PK-sorted, or sorting 4-byte `uint32_t` indices otherwise). `FindLiveEdgeByPk()` and `ForEachEdgeByPk()` binary-search `(pk_offsets_, pk_arena_)` directly with **0 bytes** of PK hash tables (`~28 B/edge` saved).
- **Exact MVCC Column Elision**:
  - `kFlagOmitDeleteTs`: Automatically set whenever `deleted_edge_count == 0` (lossless: every edge has `delete_ts == UINT64_MAX`, saving `8 B/edge` in RAM and on disk).
  - `kFlagOmitCreateTs`: Automatically set when all edges share one creation timestamp or satisfy `max_create_ts <= freeze_create_ts_at` (saving another `8 B/edge` in RAM and on disk). Both `BuildSegmentFromSnapshot(..., snapshot_ts)` and `GraphIndex::CompactAndCheckpoint` (passing `new_min_visible = max(cur_min_visible, effective_gc_ts)`) satisfy the invariant that no reader with `read_ts < freeze_create_ts_at` may read the segment; if an older active `REPEATABLE READ` snapshot pins `new_min_visible < max_create_ts`, full per-edge `edge_create_ts_` is automatically retained.
- **Bulk Little-Endian Reload**: `LoadSegmentFromFile` verifies the `XXH3-64` trailer first, validates all bounds before allocating vectors, uses bulk `std::memcpy` on little-endian hosts (`std::endian::native == std::endian::little`), and verifies dictionary/PK sortedness and live-PK uniqueness in $O(V + E)$ with zero hash-table rebuilds.
- **`manifest.bin` (Fixed 104 Bytes = 32B `SidecarBinaryFrame` + 72B payload)**: magic **`"RSQGMAN2"`**, `version = 2`, frame `flags` = schema bits only (`0..2`; bits `3..4` forbidden), payload: `[0] key_kind (u8)`, `[1..8) reserved`, `[8..16) artifact_id`, `[16..24) active_gen`, `[24..32) applied_ts`, `[32..40) durable_applied_ts`, `[40..48) min_visible_snapshot_ts`, `[48..56) node_count`, `[56..64) live_edge_count`, `[64..72) deleted_edge_count`, plus trailing 8-byte `XXH3-64` checksum.

### 2.3 Incremental Sync, GC-Gated Compaction, Eviction & Crash Recovery

- **Incremental Catch-Up (`SidecarIndexManagerBase` & `GraphDeltaStore`)**: `GraphIndexManager` inherits `SidecarIndexManagerBase<GraphIndexManager, GraphIndex>` (`src/sidecar/`) and embeds `SidecarSyncDriver` (`L1_INTERACTIVE` Dekker lost-wakeup-free sync; `L2_OLAP` coalesced compaction; defaults `delta_merge_threshold = 4096`, `compaction_delete_ratio_threshold = 0.20`, `kSyncBeforeCompactIndex = false`, `kForceCompactOnFlush = false`). Committed edge-table mutations append into multi-version `GraphDeltaStore` (keyed by logical PK) and mark deleted base-segment edges in `GraphTombstoneMap` with `delete_ts`. Explicit flush runs via `Database::FlushSidecar(SidecarKind::GRAPH_INDEX)`.
- **GC-Gated Compaction & Shared `ArtifactIoGate`**: `CompactAndCheckpoint(safe_gc_ts)` snapshots `(base, tombstones, delta)` under shared lock, folds surviving edges off-lock (`CompactGraphSegment`), persists `seg_<gen+1>.graph` + atomic `manifest.bin` under shared `ArtifactIoGate` (`src/sidecar/artifact_io_gate.hpp`, preventing concurrent `DROP` + `VACUUM` reclamation from racing with disk writes), advances `min_visible_snapshot_ts`, and atomically swaps in memory while pruning `delta_` at `compact_ts`.
- **Residency State Machine & Cold Reload (`src/runtime/sidecar_residency.{hpp,cpp}`)**: Resident bytes are governed under `MemoryPoolKind::GRAPH_INDEX` (`--graph-index-memory-limit` / `ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT`; default `25%` of `OlapCapBytes()` when global memory budget is set). Under memory pressure, LRU eviction transitions cold indexes `READY -> EVICTED` (releasing resident RAM while keeping disk artifacts intact and honoring anti-thrash protection); subsequent queries trigger single-flight disk reload `EVICTED -> RELOADING -> READY` with `ChangeStream` catch-up. Dropping is tracked separately via `is_dropping()` / `MarkDroppingAndClose()`.
- **Zero-WAL Crash Recovery**: On `Database::Open()`, `GraphIndexManager::RecoverOnOpen()` sweeps orphan `g_<id>` directories and `*.tmp*` files, validates `manifest.bin` + `seg_<gen>.graph` (`version == 2`, `XXH3-64`, `durable_applied_ts <= recovered_ts`, full history for tail replay), and replays only the missing `ChangeStream` tail — automatically rebuilding cleanly from the live RowStore snapshot into Format v2 on any corrupt, wrong-version, or ahead-of-timeline artifact. `MinDurableAppliedTs()` pins every non-dropping (`!is_dropping()`), non-`FAILED` graph index.

---

## 3. MVCC Visibility, RYOW Overlay & Runtime Fallback Contract

Every graph query reads through an immutable, lock-free `GraphReadView` pinning `(base, tombstones, delta, ryow, read_ts)`:

1. **Clean-Dense Fast Path (`IsCleanDenseSegment()`)**: When `tombstones`, `delta`, and `ryow` are empty, `base->all_edges_always_live()` holds, and `base->max_create_ts() <= read_ts`, traversal and analytics read contiguous CSR/CSC spans directly with zero per-edge MVCC checks and zero hash lookups.
2. **O(W) RYOW Overlay**: Reuses `SidecarScanHelper::ScanUncommittedTableRows` (`src/execution/operators/sidecar_scan_helper.cpp`, short-circuiting in O(1) when the transaction has no uncommitted writes on the edge table). Uncommitted `INSERT`, `UPDATE`, `DELETE`, `UPDATE SET src/dst = NULL`, and `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` are reflected bit-for-bit identically to RowStore.
3. **`SERIALIZABLE` SSI Integration**: Graph queries acquire table-prefix `SIRead` locks on the owning edge table under `SERIALIZABLE`, detecting rw-antidependency cycles (`40001 SERIALIZATION_FAILURE`) identically to relational scans.
4. **Exact Runtime Error & Fallback Matrix**:

| Runtime Condition | Behavior / SQLSTATE |
| :--- | :--- |
| `read_ts < min_visible_snapshot_ts` or pre-`TRUNCATE` historical `storage_id` or same-txn `TRUNCATE` | Transparently builds an ephemeral CSR/CSC snapshot via `BuildEphemeralSegmentAtSnapshot` (bounded by `OperatorMemoryPool` / `work_mem`, layering RYOW); reported in `EXPLAIN (ANALYZE, BUFFERS)` as `fallback=ephemeral_mvcc ephemeral_bytes=...`. |
| Un-reloadable `EVICTED` index (exceeds `GRAPH_INDEX` budget) | Fails fast with **`53200 OUT_OF_MEMORY`** (never amplifies RAM via ephemeral fallback). |
| Traversal exceeds `graph.max_visited_nodes` or `OperatorMemoryPool` budget | Fails cleanly with **`53200 OUT_OF_MEMORY`**, releasing 100% of reserved bytes. |
| Catch-up timeout (`graph.sync_wait_timeout_ms`), `RESYNCING`/`FAILED` state, `statement_timeout`, or `pg_cancel_backend()` | Fails cleanly with **`57014 QUERY_CANCELED`**. |
| Dropped or missing graph index | Fails cleanly with **`42704 UNDEFINED_OBJECT`**. |
| Non-constant `idx` arg | Fails at bind time with **`0A000 FEATURE_NOT_SUPPORTED`**. |
| `NULL`/non-graph `idx`, invalid `dir`, `max_hops > graph.max_hops`, out-of-range `INT8` arg, negative Dijkstra weight, or non-positive weighted PageRank weight | Fails cleanly with **`22023 INVALID_PARAMETER_VALUE`**. |

---

## 4. Complete SQL Function Matrix (10 Functions)

All 10 built-ins live in `src/function/builtins/graph.cpp` (`rocksql_core`), decoupled from `src/graph_index/` (`rocksql_sidecars`) via the pure-virtual `GraphQueryProvider` interface (`src/function/graph_query_provider.hpp`).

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

### 4.3 Semantic & Determinism Guarantees

- **Static `idx` Argument, MDL & Plan Cache Safety**: `idx` must be a non-NULL static string literal (`'[schema.]index_name'`). `MdlExtractor` acquires canonical `(SCHEMA, TABLE, INDEX)` `ACCESS_SHARE` MDL before bind/execution (including standalone autocommit queries), and `PlanCacheManager` invalidates cached plans on owning-table DDL as well as unqualified `search_path` shadowing.
- **Views & `search_path` Stability**: TVFs bind `(table_id, index_id)` directly into `GraphTableFuncBindData`, and scalar calls canonicalize arg 0 to `"schema"."index"` at bind time so views always resolve their `created_search_path` target regardless of caller `search_path`.
- **NULL & Missing Nodes**: Any `NULL` endpoint emits `0` rows (TVF) or SQL `NULL` (scalar). Missing non-NULL nodes yield `0` rows (`neighbors`/`shortest_path`/`dijkstra`/`common_neighbors`), 1 hop-0 row (`bfs`, or `src == dst` in `shortest_path`/`dijkstra`), `0` (`degree`), `false` (`reachable`, or `true` when `src == dst`), and `0.0` (`jaccard`).
- **Determinism, Self-Loops & Multi-Edges**: `graph_neighbors` preserves parallel edges; `graph_bfs`/`graph_shortest_path`/`graph_dijkstra` deterministically break ties by minimum weight then canonical external key order; `graph_common_neighbors` and `graph_jaccard` deduplicate multi-edges (`Jaccard` in `[0.0, 1.0]`); `dir = 'both'` on directed graphs deduplicates self-loops; `graph_wcc` sets `component_id` to the minimum external `<NodeT>` key in each component; `graph_dijkstra` rejects negative weights (`w < 0.0`) with `22023` (`+Infinity` `max_weight` is unbounded); `graph_pagerank(..., weighted = true)` rejects non-positive/non-finite weights (`w <= 0.0 || !isfinite(w)`) with `22023` while preserving exact finite probability mass under both subnormal (`1e-315`) and overflow-sum (`1e308 + 1e308`) weights.

---

## 5. Execution Engine, Optimization Kernels & Single-Snapshot GraphRAG

### 5.1 Query-Layer Execution & Vectorization

- **Lazy Statement-Scoped Provider**: `PipelineBuilder` allocates `ExecGraphQueryAdapter` (`src/execution/graph_query_adapter.cpp`) on `ExecContext::QueryState::graph_provider` **only** when the physical plan references one of the 10 graph built-ins (`IsGraphQueryBuiltinName`), imposing zero overhead on non-graph OLTP queries. `PointPlanner` routes single-row PK queries containing graph scalars through `PipelineBuilder`.
- **Single-Flight `LATERAL` & Parallel View Cache**: `ExecGraphQueryAdapter` caches pinned `GraphReadView` + RYOW overlays per `index_id` (plus transparent `name_to_index_id_` resolution) with single-flight coordination (`cache_mu_` + `cache_cv_`), so a `LATERAL` GraphRAG query expanding 100 vector seeds pins the CSR index strictly **once** per statement.
- **Vectorized Scalar Chunk Evaluators & Zero-Boxing TVFs**: `graph_degree`, `graph_reachable`, and `graph_jaccard` execute batch-vectorized chunk evaluators (`EvalDegreeChunk`, `EvalReachableChunk`, `EvalJaccardChunk`) directly over `Vector` buffers (`~17.5M rows/s` on `graph_degree`), while all 7 TVFs stream directly into flat output `Vector` buffers without per-cell `Value` boxing.
- **Column Pruning (`projected_columns`)**: When outer queries omit `g.path` from `graph_bfs`, `PhysicalTableFuncSource` passes `projected_columns` into `OpenBfs`, skipping per-row `path <NodeT>[]` array construction.

### 5.2 Single-Core & Multi-Core Algorithmic Kernels

- **Adaptive Batched Memory Governance (`BufferedGraphReservation`)**: All 10 traversal and analytics kernels share `src/graph_index/graph_op_guard_internal.hpp`, polling `SessionActivity::CheckCancelled()` and `QueryExecutionBudget::OnBatchCheckpoint()` every 4,096 steps while batching `OperatorMemoryPool` reservations with a `work_mem`-aware flush threshold.
- **Clean-Dense BFS `GraphVid` Sort**: On clean segments, `vid` order equals canonical external key order, so `GraphBfs` sorts frontiers directly by 32-bit `GraphVid` integers rather than resolving external keys.
- **Bidirectional CSR+CSC `GraphDijkstra`**: Alternates forward (`out_*`) and reverse (`in_*`) min-heap expansions on directed/undirected graphs with exact `d_f + d_b >= mu` optimality stopping (nearly **9×** faster than unidirectional search).
- **Zero-Copy & Multi-Core `CooperativeScheduler` Analytics**:
  - **Clean Serial `GraphPageRank`**: Eliminates `pr_edges` materialization completely and hoists `contrib[u] = damping * rank[u] / denom[u]` outside the inner edge loop (**4×** single-core speedup).
  - **Parallel CSC Pull `GraphPageRank`**: On clean segments with `>= 100,000` edges (`GraphExecContext::parallel_min_edges = 100,000`), executes a **fused single-barrier CSC Pull** power iteration partitioned into edge-balanced vertex slices (`BuildEdgeBalancedRanges`), bounded by `olap_max_cores`, with exact deterministic reduction and IEEE 754 power-of-two overflow scaling (`0x1p-512`) + subnormal fallback.
  - **Lock-Free Parallel `GraphWcc`**: On clean segments with `>= 100,000` edges, runs lock-free atomic CAS min-root union-find (`std::atomic<uint32_t>`) over edge-balanced ranges, delivering deterministic minimum-key component IDs at nearly **500M edges/s**.

### 5.3 Single-Snapshot ACID GraphRAG Pattern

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

## 6. Configuration, Observability & Measured Benchmarks

### 6.1 CLI Flag & Session GUCs

| Setting | Scope | Default | Range / Notes |
| :--- | :--- | :--- | :--- |
| `--graph-index-memory-limit` / `ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT` | `POSTMASTER_RO` | `0` (`25%` of `OlapCapBytes()` when global budget set) | Hard byte ceiling for `MemoryPoolKind::GRAPH_INDEX` |
| `graph.sync_wait_timeout_ms` | `USERSET` | `5000` | `0..300000` ms bounded catch-up wait |
| `graph.max_hops` | `USERSET` | `32` | `1..1024` hop ceiling (`22023` if exceeded) |
| `graph.max_visited_nodes` | `USERSET` | `1000000` | `1000..100000000` safety cap (`53200` if exceeded) |

### 6.2 Telemetry Views & `EXPLAIN (ANALYZE, BUFFERS)`

- **`pg_catalog.rocksql_graph_indexes`** (21 columns): `index_id`, `schema_name`, `table_name`, `index_name`, `state`, `key_type`, `directed`, `has_weights`, `has_labels`, `node_count`, `live_edge_count`, `deleted_edge_count`, `delta_edge_count`, `segment_gen`, `resident_bytes`, `applied_ts`, `durable_applied_ts`, `lag_ts`, `evict_count`, `reload_count`, `last_error`.
- **`pg_catalog.rocksql_memory_pools`**: Reports the dedicated `graph_index` tier row alongside `vector_index`, `text_index`, and `spatial_index` (**10 rows total**: `root` + 9 tiers).
- **`EXPLAIN (ANALYZE, BUFFERS)`**: Emits structured `TableFuncState::FormatTelemetry()` counters on `FunctionScan` nodes: `(index=..., visited_nodes=..., expanded_edges=..., csr_hits=..., delta_hits=..., ryow_edges=...)` plus `workers=...`, `fallback=ephemeral_mvcc`, and `ephemeral_bytes=...` when active.

### 6.3 Microbenchmark Suite (`rocksql_bench_graph_csr`)

```bash
cmake --build build --target rocksql_bench_graph_csr -j
./build/rocksql_bench_graph_csr
```

Representative measurements on Apple Silicon (14 cores, `olap_max_cores = 7`):

| Benchmark | Workload | Measured Result | Notes |
| :--- | :--- | :--- | :--- |
| `BM_GraphSegmentLoad500K` | 50K nodes / 500K weighted directed edges (Format v2) | **`4.50 ms`** (`111.2M edges/s`) | **`21.07 MiB` RAM & disk (`44.18 B/edge`)**, -55% RAM vs. v1 |
| `BM_GraphNodeDictFind50K_Int64` | 50K sorted `INT64` keys (branchless binary search) | **`19.8 ns`** (`50.5M/s`) | `8.01 B/node` (`391 KiB`, zero hash map) |
| `BM_GraphNodeDictFind50K_Uuid` | 50K sorted `UUID` keys (branchless binary search) | **`53.9 ns`** (`18.6M/s`) | `16.01 B/node` (`782 KiB`, zero hash map) |
| `BM_GraphNodeDictFind50K_Text` | 50K sorted 15B `TEXT` keys | **`138 ns`** (`7.2M/s`) | `19.01 B/node` (`928 KiB`, zero hash map) |
| `BM_GraphBfs2HopDirectPruned` | 5K nodes / 25K edges, 2-hop BFS (`path` pruned) | **`1.31 µs`** (`763k/s`) | Clean `GraphVid` sort fast path |
| `BM_SqlGraphDijkstraCsr` | End-to-end SQL `graph_dijkstra` (5K / 25K) | **`66.1 µs`** | Bidirectional CSR+CSC (**~8.9×** vs. unidirectional) |
| `BM_SqlGraphDegreeBatch25K` | End-to-end SQL `graph_degree` over 25K rows | **`1.43 ms`** (`17.5M rows/s`) | Vectorized `EvalDegreeChunk` (~3× vs. row-at-a-time) |
| `BM_SqlGraphDegreePointPrepared` | Prepared Extended Query point `graph_degree` | **`4.12 µs`** (`243k QPS`) | Plan-cached generic execution |
| `BM_GraphPageRank500K_1T -> 7T` | 50K nodes / 500K edges, 20 iters | **`5.64 ms -> 1.88 ms`** (`265M edges/s`) | Fused single-barrier CSC Pull (**3.0×** scaling on 7T) |
| `BM_GraphWcc500K_1T -> 7T` | 50K nodes / 500K edges | **`1.26 ms -> 1.01 ms`** (`494M edges/s`) | Lock-free CAS min-root union-find |
