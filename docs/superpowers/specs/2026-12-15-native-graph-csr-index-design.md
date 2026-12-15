# Native Graph CSR Sidecar Index & SQL Graph Query Engine — Design Specification

**Date**: 2026-12-15
**Status**: Approved
**Target Module**: `src/graph_index/` (19th logical module, inside `rocksql_execution`) + Principled Core Infrastructure Extensions (`src/runtime/`, `src/function/`, `src/binder/`, `src/execution/`, `src/server/`)

---

## 1. Intent & Motivation

RockSQL already unifies OLTP row storage (RocksDB 4-CF UDT), PAX columnar analytics (`src/columnar/`), HNSW vector search (`src/vector_index/`), and BM25F / Trigram full-text search (`src/text_index/`) under one MVCC/SSI transaction manager, one open-closed `IndexAmSpec` / `SidecarEngine` framework, one `RootMemoryPool`, and one cooperative MLFQ scheduler.

This design adds **native graph indexing and graph query execution** directly on top of relational edge tables so users can run low-latency multi-hop traversals, shortest-path search, graph analytics, and **single-query ACID GraphRAG** (combining HNSW vector recall, CSR multi-hop neighborhood expansion via `LATERAL`, BM25F lexical scoring, and relational joins under one MVCC snapshot) without running an external graph database or introducing non-standard SQL parser hacks.

### Why Now & Why This Architecture

- RockSQL's bundled `libpg-query` is `18.0.0` (PostgreSQL 18 grammar), and upstream PostgreSQL reverted ISO SQL/PGQ (`CREATE PROPERTY GRAPH` / `GRAPH_TABLE`) from PG 19 before release (earliest target: PG 20). Building a bespoke non-standard Cypher/PGQ parser now would create unnecessary grammar maintenance debt.
- By building the **CSR adjacency sidecar (`USING graph`) + SQL graph scan/scalar operators** first, we deliver immediate, production-grade graph & GraphRAG capabilities with **zero parser modifications**, while laying down the exact storage and physical execution substrate that a future PG 20 `libpg-query` SQL/PGQ compiler can target cleanly with zero rework.

---

## 2. Approaches Considered

| Approach | Summary | Trade-Offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. Native CSR Sidecar (`USING graph`) + Extended `TableFunction` / `GraphQueryProvider`** | Keep vertices and edges in standard relational tables. Add `IndexAccessMethod::GRAPH` (`SidecarKind::GRAPH_INDEX`) backed by segmented CSR/CSC + `ChangeStream` delta + RYOW. Properly extend `TableFunction` (`CatalogView*`, `referenced_table_ids`, `OperatorMemoryPool`, column pruning, telemetry), unify `RootMemoryPool`'s sidecar index tiers, and extract `SidecarFileIo`/`SidecarResidencyState` in `src/runtime/`, exposing 7 table functions and 3 scalar functions via one clean `GraphQueryProvider` adapter reusing `SidecarScanHelper`. | Zero `libpg-query` changes; zero parallel `LogicalGraphScan`/`PhysicalGraphScanNode` boilerplate; 100% `psql`/`psycopg3`/`LATERAL`/HNSW/BM25 interop; strengthens shared infrastructure for future TVFs and sidecars. Lacks declarative `MATCH (a)-[r]->(b)` syntax for cyclic multi-label subgraph matching. | **Selected** |
| **B. Property Graph Query Layer (`cypher(...)` or SQL/PGQ `MATCH`) + CSR Sidecar** | Layer a property-graph schema catalog and custom `MATCH` pattern parser/compiler on top of Approach A's CSR sidecar. | Strong cyclic pattern-matching ergonomics, but 2–2.5x larger surface area, awkward SQL-to-Cypher parameter bridging for GraphRAG, and non-standard syntax ahead of PG 20 SQL/PGQ. | **Deferred as Phase 2** (builds cleanly on A without rework) |
| **C. Standalone Native Vertex/Edge Storage Engine** | Introduce first-class vertex/edge catalog objects and bespoke RocksDB storage separate from SQL tables. | Avoids row-store + sidecar dual-write on pure graph benchmarks, but fragments DML, MVCC/SSI, FK, PAX, HNSW, BM25, and `COPY` integration. | **Rejected** |

---

## 3. Goals, Non-Goals & Anti-Goals

### Goals
1. **Standard Relational Storage, Native Graph Speed**: Ordinary SQL tables hold vertices and edges with full ACID MVCC/SSI, `SAVEPOINT`, FK, `COPY`, PAX, HNSW, and BM25 interoperability; `CREATE INDEX ... USING graph (src_id, dst_id)` accelerates graph queries via compact CSR/CSC adjacency arrays.
2. **Industry-Standard Two-Layer Node ID Architecture**: Support the three most common relational key families for `(src_id, dst_id)` — integer (`INT2`/`INT4`/`INT8` -> canonical `BIGINT`), `UUID` (16B fixed), and `TEXT`/`VARCHAR` — mapped via a bidirectional dictionary to dense internal `uint32_t vid` (`0 .. N-1`) so every CSR array and graph algorithm runs on 4-byte dense IDs with zero string comparison in hot loops.
3. **Full MVCC Visibility, RYOW & Crash Recovery**: Queries observe exact `read_ts` MVCC snapshots (including uncommitted same-transaction `INSERT`/`UPDATE`/`DELETE` via RYOW overlay, plus transparent ephemeral MVCC fallback for historical `REPEATABLE READ`/`SERIALIZABLE` snapshots preceding a compaction or O(1) `TRUNCATE`), `SERIALIZABLE` SSI protection, online non-blocking autocommit `CREATE INDEX` prebuild (matching `HNSW`/`BM25`/`TRIGRAM`), transactional `DROP INDEX` with `DeferredDropQueue` snapshot-safe reclamation, and Zero-WAL `SIGKILL` crash recovery.
4. **Memory Governance & HTAP Isolation**: Dedicated `GRAPH_INDEX` tier in `RootMemoryPool` with clean cold-index LRU eviction and single-flight reload (`EVICTED -> RELOADING -> READY`), `OperatorMemoryPool` tracking for traversal/algorithm scratch buffers, cooperative `CooperativeScheduler` yielding, cancellation checks, and `pg_catalog.rocksql_graph_indexes` telemetry.
5. **First-Class GraphRAG Ergonomics**: Native `LATERAL` support on graph table functions (`FROM vector_seeds s, LATERAL graph_bfs('idx_kg', s.id, 2, 'both') AS g`) reusing a single pinned graph snapshot + RYOW overlay across all outer rows in the statement.

### Non-Goals (v1)
- Declarative `MATCH (...)` / Cypher / ISO SQL/PGQ grammar (deferred until PG 20 `libpg-query` or a dedicated follow-up layer).
- Dynamic (runtime-evaluated) `index_name` arguments in `graph_*` calls (static literal required for pre-bind `ACCESS_SHARE` MDL extraction and polymorphic bind-time schema resolution).
- Negative-weight shortest paths (Bellman-Ford / SPFA); `graph_dijkstra` requires non-negative edge weights (`>= 0.0`).
- Distributed / multi-node graph partitioning (RockSQL is single-node).
- Graphs with more than `UINT32_MAX - 1` (~4.29B) distinct vertices in a single index artifact.

### Anti-Goals
- **Zero compile-firewall regressions**: `src/graph_index/` must remain strictly isolated from `columnar/`, `vector_index/`, `text_index/`, `execution/`, `optimizer/`, `parser/`, `binder/`, `ddl/`, `server/`, `storage/rocks_engine.hpp`, and `<rocksdb/...>`.
- **Zero unbounded heap allocations**: Graph traversals and algorithms must track working memory in `OperatorMemoryPool` and respect `graph.max_visited_nodes` / `graph.max_hops` / `work_mem` limits rather than OOM-killing the server.
- **Zero lock-hierarchy inversions**: Never hold `GraphIndex` locks across `LockManager`, `SsiManager`, `CatalogStore`, `CooperativeScheduler::mu_`, or RocksDB I/O.

---

## 4. DDL, Catalog & Index AM Design

### 4.1 SQL DDL Syntax

```sql
CREATE INDEX [IF NOT EXISTS] <index_name>
  ON <edge_table> USING graph (<src_col>, <dst_col>)
  [WITH (
      directed   = true | false,     -- default: true
      weight_col = '<col_name>',     -- optional numeric column on <edge_table>
      label_col  = '<col_name>'      -- optional TEXT/VARCHAR column on <edge_table>
  )];
```

### 4.2 Validation Rules (`BindCreateIndex` in `src/binder/bind_ddl_index.cpp`)

- **Key Columns**: Exactly 2 columns `(src_col, dst_col)` (`min_key_columns = 2`, `max_key_columns = 2`).
- **Disallowed Modifiers**: `UNIQUE`, per-column sort ordering (`DESC` / `NULLS FIRST` / `NULLS LAST`), and operator classes (`supports_unique = false`, `supports_ordering = false`, `supports_opclass = false`, `supports_with_options = true`).
- **Node Key Type Compatibility (`GraphNodeKeyKind`)**:
  - `INT64`: Both `src_col` and `dst_col` are any of `INT2`, `INT4`, `INT8` (mixed integer widths such as `INT4` + `INT8` are permitted and both widen to `int64_t`; canonical SQL output type is `BIGINT`, path array is `BIGINT[]`).
  - `UUID`: Both `src_col` and `dst_col` are `UUID` (canonical SQL output type is `UUID`, path array is `UUID[]`).
  - `TEXT`: Both `src_col` and `dst_col` are `TEXT` / `VARCHAR` (canonical SQL output type is `TEXT`, path array is `TEXT[]`).
  - Any other type or cross-family mismatch (e.g., `BIGINT` + `TEXT`) fails with `SQLSTATE 0A000` (`FEATURE_NOT_SUPPORTED`).
- **`WITH (...)` Option Validation**:
  - Unknown option keys fail with `22023` (`INVALID_PARAMETER_VALUE`).
  - `directed`: boolean literal (`true`/`false`/`on`/`off`/`1`/`0`), default `true`.
  - `weight_col`: resolves case-insensitively (respecting standard PG identifier rules) against `<edge_table>` columns; must be `INT2`, `INT4`, `INT8`, `FLOAT4`, `FLOAT8`, or `NUMERIC`; stored as immutable `uint32_t weight_col_id` (`0` = unset sentinel, since RockSQL `ColumnDef::col_id` is 1-based — verify and use `std::optional<uint32_t>` in C++ and `bool has_weight_col` + `uint32_t weight_col_id` in Protobuf so `col_id = 0` cannot collide).
  - `label_col`: resolves against `<edge_table>` columns; must be `TEXT` or `VARCHAR`; stored as `std::optional<uint32_t> label_col_id`.
  - `weight_col` and `label_col` may not be the same column (type rules already guarantee disjointness).

### 4.3 Catalog, Protobuf & `ALTER TABLE` Integration

- **`src/common/base/index_enums.hpp`**:
  - Add `SidecarKind::GRAPH_INDEX = 3` (`SidecarKindName` -> `"graph_index"`).
  - Add `IndexAccessMethod::GRAPH = 4`.
  - Add `GraphNodeKeyKind : uint8_t { INT64 = 0, UUID = 1, TEXT = 2 }` and `GraphDirection : uint8_t { OUT = 0, IN = 1, BOTH = 2 }` with constexpr name/parse helpers.
- **`src/catalog/index_am.{hpp,cpp}`**:
  - Add `kIndexAmOidGraph = 603`.
  - Add `struct GraphIndexSpec final : public IndexAmSpec`:
    ```cpp
    struct GraphIndexSpec final : public IndexAmSpec {
      static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::GRAPH;
      GraphNodeKeyKind key_kind = GraphNodeKeyKind::INT64;
      bool directed = true;
      std::optional<uint32_t> weight_col_id;
      std::optional<uint32_t> label_col_id;
      // Cached column names for `pg_get_indexdef` / `reloptions` formatting,
      // refreshed if `ALTER TABLE RENAME COLUMN` renames a referenced column.
      std::string weight_col_name;
      std::string label_col_name;
    };
    ```
  - Register `kIndexAmDescriptors[4]` with `.sql_name = "graph"`, `.display_name = "graph"`, `.pg_am_oid = 603`, `.sidecar_kind = SidecarKind::GRAPH_INDEX`, `.min_key_columns = 2`, `.max_key_columns = 2`, and `format_with_clause` / `format_reloptions` callbacks.
- **`src/catalog/catalog_types.hpp`**: Add `IsGraph()` helper on `IndexCatalogEntry` (zero concrete `GraphIndexSpec` fields in `catalog_types.hpp`, preserving Rule 3f).
- **`src/catalog/proto/catalog.proto` & `src/catalog/catalog_codec.cpp`**:
  - Add `INDEX_ACCESS_METHOD_GRAPH = 4` to `IndexAccessMethodPb`.
  - Add `GraphIndexSpecPb` (`key_kind`, `directed`, `has_weight_col`, `weight_col_id`, `weight_col_name`, `has_label_col`, `label_col_id`, `label_col_name`, `artifact_id`) as field `14` on `IndexCatalogEntryPb`.
  - Add `repeated uint64 graph_artifact_ids = 7;` to `DeferredDropEntryPb`.
- **DDL Lifecycle (`src/catalog/catalog_ddl_table.cpp`, `src/ddl/ddl_executor.cpp`, `src/txn/txn_commit_barrier.cpp`)**:
  - **`ALTER TABLE DROP COLUMN`**: Reject dropping any column referenced by `key_columns`, `weight_col_id`, or `label_col_id` with `2BP01` (`DEPENDENT_OBJECTS_STILL_EXIST`) unless `CASCADE` drops the dependent graph index.
  - **`ALTER TABLE RENAME COLUMN`**: O(1) metadata-only update refreshes `GraphIndexSpec::weight_col_name` / `label_col_name` with zero sidecar rebuild.
  - **`ALTER TABLE ALTER COLUMN TYPE`**: If any of `(src_col, dst_col, weight_col, label_col)` changes type, re-validate compatibility and rotate `sidecar_artifact_id` to trigger a clean rebuild.
  - **`TRUNCATE TABLE` / `DROP INDEX` / `DROP TABLE`**: Rotate/detach `SidecarKind::GRAPH_INDEX` and enqueue retired `artifact_id`s in `DeferredDropQueue` exactly like `VECTOR_INDEX` and `TEXT_INDEX`.
  - **Online Autocommit `CREATE INDEX` (Our Call — Aligns with `HNSW`/`BM25`/`TRIGRAM`)**: Routes through `ExecuteOnlineSidecarCreateIndex` (`src/ddl/ddl_executor.cpp`) under `SHARE_UPDATE_EXCLUSIVE` MDL, prebuilding the initial `.graph` artifact into `<data_dir>/graph_index/g_<artifact_id>/` via `PrebuildSidecarBackfill` outside the commit leader lock and activating post-commit via `SidecarCoordinator::ActivatePrebuiltBackfill`. Explicit `BEGIN ...` transaction blocks reject `CREATE INDEX ... USING graph` with `SQLSTATE 25001 ACTIVE_SQL_TRANSACTION` (identical to `HNSW`, `BM25`, and `TRIGRAM`). `DROP INDEX` remains fully transactional via `TxnDdlJournal` + `DeferredDropQueue`.
  - **Views Referencing `graph_*('idx', ...)`**: `BindCreateView` records the owning edge table's `table_id` in `ViewCatalogEntry::dep_table_ids` so querying the view automatically acquires `ACCESS_SHARE` MDL on the edge table through existing `MetadataLockPlanner::ExpandViewReadClosure`. The string-literal index name is late-bound at query time (matching PostgreSQL `nextval('seq')`), so `DROP INDEX` does not require `ViewCatalogEntryPb` schema changes or `DROP INDEX CASCADE`; querying a view whose graph index was dropped fails cleanly with `SQLSTATE 42704 UNDEFINED_OBJECT`.

---

## 5. `src/graph_index/` Architecture & On-Disk Format

### 5.1 Compile-Firewall Isolation (Rule 3j)

`src/graph_index/` is added as the **19th logical module** inside CMake static library `rocksql_execution` (preserving the 6 coarse CMake libraries and 0 SCCs):
- **Allowed dependencies**: `common/`, `runtime/`, `storage/storage_access.hpp`, `storage/key_codec.hpp`, `txn/change_stream.hpp`, `txn/txn_manager.hpp`, `catalog/`.
- **Forbidden dependencies**: `columnar/`, `vector_index/`, `text_index/`, `execution/`, `optimizer/`, `parser/`, `binder/`, `ddl/`, `server/`, `storage/rocks_engine.hpp`, `<rocksdb/...>`, `<asio/...>`, `<google/protobuf/...>`.
- `columnar/`, `vector_index/`, and `text_index/` are equally forbidden from including `graph_index/`.

### 5.2 Two-Layer Node Dictionary (`GraphNodeDict`)

All external keys map bidirectionally to compact dense `uint32_t vid` (`0 .. num_nodes - 1`):

- **`INT64` mode**:
  - Forward: `ankerl::unordered_dense::map<int64_t, uint32_t>`
  - Reverse: `std::vector<int64_t> vid_to_i64` (8 bytes/node)
- **`UUID` mode**:
  - Forward: `ankerl::unordered_dense::map<UuidBytes16, uint32_t, UuidHash>`
  - Reverse: `std::vector<UuidBytes16> vid_to_uuid` (16 bytes/node)
- **`TEXT` mode**:
  - Reverse arena: contiguous `std::vector<char> str_arena` + `std::vector<uint32_t> str_offsets` (`num_nodes + 1` entries)
  - Forward: `ankerl::unordered_dense::map<std::string_view, uint32_t, TransparentStrHash, TransparentStrEq>` pointing into immutable segment arena (or dedicated `std::deque<std::string>` / chunked arena for mutable delta additions so `string_view` pointers never invalidate on growth!)

### 5.3 Immutable CSR/CSC Segment File (`seg_<gen>.graph`)

Stored under `<data_dir>/graph_index/g_<artifact_id>/`:
- `manifest.bin`: Fixed binary header (`magic = "RSQLGMNF"`, `version = 1`, `artifact_id`, `segment_gen`, `applied_ts`, `durable_applied_ts`, `min_visible_snapshot_ts`, `node_count`, `live_edge_count`, `deleted_edge_count`, `XXH3-64` checksum). Always persisted via `manifest.bin.tmp` -> `fsync` -> atomic `rename` -> directory `fsync`. `min_visible_snapshot_ts` records the oldest MVCC `read_ts` that the segment can serve accurately after compaction or `RESYNC_REQUIRED` full rebuild.
- `seg_<gen>.graph`: Pure binary little-endian layout (zero Protobuf dependency, `XXH3-64` trailer checksum verified on load):

```text
+-----------------------------------------------------------------------+
| Header (64B): magic="RSQLGRPH", version=1, flags(directed, weights,   |
|               labels), key_kind, num_nodes, num_edges, num_labels,    |
|               applied_ts, section_offsets[]                           |
+-----------------------------------------------------------------------+
| Section 1: Node Dictionary                                            |
|   INT64: int64_t[num_nodes]                                           |
|   UUID:  uint8_t[16 * num_nodes]                                      |
|   TEXT:  uint32_t[num_nodes + 1] offsets + char[] UTF-8 arena         |
+-----------------------------------------------------------------------+
| Section 2: Label Dictionary (num_labels entries; 0 = NULL)            |
|   uint32_t[num_labels + 1] offsets + char[] UTF-8 arena               |
+-----------------------------------------------------------------------+
| Section 3: Forward CSR (`out_edges`; symmetric when directed = false) |
|   uint64_t out_offsets[num_nodes + 1]                                 |
|   uint32_t out_dst_vids[num_edges_fwd]   (sorted asc by dst_vid)      |
|   uint32_t out_edge_ids[num_edges_fwd]   (maps to logical edge meta)  |
|   [double   out_weights[num_edges_fwd]]  (if has_weights)             |
|   [uint32_t out_label_ids[num_edges_fwd]](if has_labels)              |
+-----------------------------------------------------------------------+
| Section 4: Reverse CSC (`in_edges`, present ONLY when directed=true)  |
|   uint64_t in_offsets[num_nodes + 1]                                  |
|   uint32_t in_src_vids[num_edges]        (sorted asc by src_vid)      |
|   uint32_t in_edge_ids[num_edges]                                     |
|   [double   in_weights[num_edges]]       (if has_weights)             |
|   [uint32_t in_label_ids[num_edges]]     (if has_labels)              |
+-----------------------------------------------------------------------+
| Section 5: Logical Edge MVCC & Primary Key Table                      |
|   uint64_t edge_create_ts[num_edges]                                  |
|   uint64_t edge_delete_ts[num_edges]     (UINT64_MAX = live)          |
|   uint32_t pk_offsets[num_edges + 1] + uint8_t[] logical_pk arena     |
+-----------------------------------------------------------------------+
| Footer (8B): XXH3-64 checksum over Header..Section 5                  |
+-----------------------------------------------------------------------+
```

**Design notes on CSR layout**:
- **Inline `weights` and `label_ids` in both CSR and CSC**: Avoids random indirection into a separate edge table during reverse BFS, bidirectional shortest path, and incoming Dijkstra, keeping every traversal loop strictly sequential in L1/L2 cache.
- **Sorted neighbor slices**: Each vertex's CSR/CSC slice is sorted ascending by `(neighbor_vid, edge_id)`, enabling O(deg(u) + deg(v)) linear two-pointer intersection for `graph_common_neighbors` and `graph_jaccard` and deterministic traversal tie-breaking.
- **Undirected graphs (`directed = false`)**: Each edge `(u, v)` with `u != v` produces two symmetric entries in Section 3 (`u -> v` and `v -> u`, both referencing the same `edge_id`); a self-loop `(u, u)` produces **one** entry (`u -> u`) so self-loops are never double-counted in degree or neighbors. Section 4 is omitted (`0` bytes).
- **Row NULL & edge semantics**:
  - Rows where `src_col IS NULL` or `dst_col IS NULL` are skipped.
  - Parallel edges (multiple rows with the same `(src_id, dst_id)` and distinct `logical_pk`) are all retained as distinct `edge_id`s.
  - Missing/unconfigured `weight_col` -> effective weight `1.0`. Configured `weight_col` with SQL `NULL` or `NaN` -> effective weight `1.0` (non-null `double` in CSR). Negative weights are stored faithfully; `graph_dijkstra` rejects negative weights at traversal time with `22023`.

### 5.4 Incremental `GraphDeltaStore`, Sync, Compaction & Eviction

Mirrors `TextIndex` / `TextIndexManager` (`src/text_index/`):

1. **Incremental Ingestion (`GraphDeltaStore`)**:
   - Consumes committed `ChangeStream` records for the owning edge table via `SidecarSyncDriver` scheduled on `CooperativeScheduler` (`WorkloadTier::L1_INTERACTIVE`).
   - **On `INSERT`**: decodes `(src, dst [, weight] [, label])` via `TableRowCodec`, assigns or looks up `vid`s in `delta_node_dict`, appends to per-vertex `delta_out[u]` (and `delta_in[v]` when directed, or `delta_out[v]` when undirected and `u != v`), and indexes `logical_pk -> delta_edge_id`.
   - **On `DELETE`**: marks the matching `logical_pk`'s segment `edge_delete_ts[edge_id] = commit_ts` (in an atomic/cow tombstone map `seg_tombstones`) or delta `delete_ts = commit_ts`.
   - **On `UPDATE`**: deletes old `logical_pk` version at `commit_ts` and inserts new version at `commit_ts` (preserving exact MVCC snapshot visibility for concurrent older readers whose `read_ts < commit_ts`!).
2. **Checkpoint Flush & Cooperative Compaction**:
   - Flushes `base_segment + GraphDeltaStore` into a new compacted `seg_<gen+1>.graph` when `delta_edge_count >= 4096` (default `GraphIndexManagerConfig::delta_merge_threshold`) or on explicit `VACUUM` / `FlushAll()` / clean shutdown.
   - Schedules cooperative `L2_OLAP` compaction via `SidecarSyncDriver::ScheduleCompactionIfIdle` when `deleted_edge_count / total_edges >= 0.20`, purging edges with `delete_ts <= safe_gc_ts` and re-packing remaining live nodes into a fresh dense `0 .. N'-1` `GraphNodeDict` (eliminating orphaned deleted vertices).
   - Unlinks superseded `seg_<old>.graph` once no `GraphReadView` holds a `shared_ptr` to the old `GraphSegment`.
3. **Zero-WAL Crash Recovery (`RecoverOnOpen`)**:
   - Scans `<data_dir>/graph_index/`, deletes orphaned `g_<id>/` directories not referenced by any live catalog `GraphIndexSpec` or pending `DeferredDropQueue` entry, and sweeps stale `*.tmp` files.
   - For each live graph index: loads `manifest.bin` + `seg_<gen>.graph` (verifying `XXH3-64`), then replays raw RocksDB deltas strictly after `durable_applied_ts` via `StorageAccess::ForEachRawDataDeltaInRange`, or falls back to a clean full-snapshot rebuild if `manifest.bin` is absent/corrupted.
4. **Memory Governance (`MemoryPoolKind::GRAPH_INDEX`) & Shared Sidecar Infrastructure**:
   - **Unified Sidecar Index Tiers in `RootMemoryPool`**: Consolidate the existing duplicated `vector_index_*` / `text_index_*` fields and `TryReserve*`/`Release*` methods in `src/runtime/memory_pool.{hpp,cpp}` into an array-indexed `SidecarIndexTier` table (`VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`), clamped strictly to `min(configured, OlapCapBytes())` without altering `Database::Open()`'s 100% `--total-memory-budget` partitioning (`10% headroom + 15% WBM + 75% elastic shared pool`).
   - Configured via `--graph-index-memory-limit` (`ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT`, default `0`): when `global_limit_ > 0`, auto-defaults to **`25%` of `OlapCapBytes()`** (matching `VECTOR_INDEX` and `TEXT_INDEX`); when `global_limit_ == 0` (embedded `DbConfig{}` tests), defaults to **unlimited (`0`)**.
   - **Shared Sidecar File & Residency Primitives**: Avoid duplicating a third copy of manager plumbing across `vector_index` / `text_index` / `graph_index`:
     - Extend existing `src/common/base/atomic_file.{hpp,cpp}` (`WriteFileAtomically`, `ReadEntireFile`, `FsyncDirectory`) with `SweepTempFiles` and `SweepOrphanPrefixDirs` (zero parallel file-I/O module!).
     - Add `src/runtime/sidecar_residency.{hpp,cpp}`: Generic `READY / EVICTED / RELOADING / RESYNCING` state machine with single-flight reload coordination, anti-thrash backoff, and LRU eviction victim selection helpers.
   - *(Scope note: `vector_index` and `text_index` remain untouched during this project to contain regression risk; migrating them onto `sidecar_residency` and `SweepOrphanPrefixDirs` can follow independently.)*

### 5.5 MVCC Read View, Fallback Contract & RYOW Overlay (`GraphReadView`)

Every graph scan (`PhysicalGraphScanSource`) and scalar call (`ExecGraphScalarAdapter`) acquires a pinned `GraphReadView` for `(index_id, read_ts, txn)`:

1. **Normal Resident Path**:
   - Calls `WaitForVisibleTs(index_id, read_ts, timeout_ms, activity)` (bounded by `graph.sync_wait_timeout_ms`, default `5000 ms`, using `ScopedBlockingWait` and cancellation checks). If the index is `EVICTED`, triggers single-flight on-demand reload.
   - Pins an immutable `std::shared_ptr<const GraphSnapshot>` (`base_segment` + `delta_snapshot` + `seg_tombstones` snapshot). Zero mutexes are held after pinning.
   - **O(1) Clean-Table Short-Circuit**: Calls `txn->HasUncommittedWritesForTable(table_id)`. When `false`, `ryow_overlay` is null (zero overhead).
   - **Dirty-Table RYOW Overlay**: When `true`, scans `TxnWriteBuffer` for `table_id` (via `ScanUncommittedTableRows`), recording suppressed `logical_pk`s (for uncommitted deletes/updates) and uncommitted inserted/updated edges + temporary `vid >= base_plus_delta_node_count`.
2. **Runtime Contract When Resident CSR Cannot Serve `txn->read_ts()` (Our Call)**:
   - **Historical MVCC snapshot (`txn->read_ts() < min_visible_snapshot_ts`) or historical `TRUNCATE` generation (`prefix.is_historical_generation == true`)**: Transparently falls back to building a query-scoped ephemeral `GraphSegment` by scanning the edge table at `txn->read_ts()` (shared helper used by both `PhysicalGraphScanSource` and `ExecGraphScalarAdapter`), with all memory tracked in `OperatorMemoryPool` (enforcing `work_mem` / `53200 OUT_OF_MEMORY`) and surfaced in `EXPLAIN (ANALYZE, BUFFERS)` as `fallback=ephemeral_mvcc`. This preserves 100% `REPEATABLE READ` and `SERIALIZABLE` snapshot correctness across compactions, resyncs, and O(1) `TRUNCATE`.
   - **Catch-up timeout or unrecoverable `RESYNCING` state**: Fails fast with `SQLSTATE 57014 QUERY_CANCELED` (`graph index catch-up timed out after <N> ms`) so callers observe deterministic latency bounds.
   - **Un-reloadable `EVICTED` index (reload exceeds `GRAPH_INDEX` cap after evicting cold siblings, or anti-thrash backoff)**: Fails fast with `SQLSTATE 53200 OUT_OF_MEMORY` rather than amplifying memory pressure by building a duplicate ephemeral graph in `OperatorMemoryPool`.
3. **Unified Neighbor Iteration API (`GraphReadView::ForEachNeighbor`)**:
   - Given `(vid, GraphDirection, optional label_id, callback)`:
     - Iterates base CSR/CSC slice checking `create_ts <= read_ts && delete_ts > read_ts` and `!ryow.IsSuppressed(edge_id)`
     - Iterates matching `delta` edges with the same MVCC + RYOW check
     - Iterates matching `ryow` inserted edges
   - Exposes a fast-path `IsCleanDenseSegment()` flag: when there are no tombstones, no delta edges, and no RYOW overlay, `graph_degree` (without label filter) is an exact O(1) `offsets[vid + 1] - offsets[vid]`, and `graph_common_neighbors` / `graph_jaccard` run direct two-pointer linear scans on the sorted CSR slices with zero temporary sorting!

---

## 6. SQL Surface, Semantics & Execution Engine

### 6.1 Complete Function Matrix (10 Functions)

#### Table-Valued Functions (7) — Registered in `FunctionRegistry` (`src/function/builtins/graph.cpp`), Executed via Extended `TableFunction` + `GraphQueryProvider`

| # | SQL Signature | Defaults | Output Columns (`<NodeT>` = `BIGINT` / `UUID` / `TEXT`) |
| :-: | :--- | :--- | :--- |
| 1 | `graph_neighbors(idx, node_id [, dir [, label]])` | `dir='out'`, `label=NULL` | `(node_id <NodeT>, label TEXT, weight DOUBLE PRECISION)` |
| 2 | `graph_bfs(idx, start_id, max_hops [, dir [, label]])` | `dir='out'`, `label=NULL` | `(node_id <NodeT>, hop INT4, parent_id <NodeT>, path <NodeT>[], path_weight DOUBLE PRECISION)` |
| 3 | `graph_shortest_path(idx, src_id, dst_id [, max_hops [, dir [, label]]])` | `max_hops=16`, `dir='out'`, `label=NULL` | `(step INT4, node_id <NodeT>, label TEXT, weight DOUBLE PRECISION)` |
| 4 | `graph_dijkstra(idx, src_id, dst_id [, max_weight [, dir [, label]]])` | `max_weight=NULL (+inf)`, `dir='out'`, `label=NULL` | `(step INT4, node_id <NodeT>, label TEXT, edge_weight DOUBLE PRECISION, cum_weight DOUBLE PRECISION)` |
| 5 | `graph_pagerank(idx [, damping [, max_iters [, tolerance [, weighted]]]])` | `damping=0.85`, `max_iters=20`, `tolerance=1e-6`, `weighted=false` | `(node_id <NodeT>, score DOUBLE PRECISION)` |
| 6 | `graph_wcc(idx)` | — | `(node_id <NodeT>, component_id <NodeT>)` |
| 7 | `graph_common_neighbors(idx, node_a, node_b [, dir [, label]])` | `dir='out'`, `label=NULL` | `(node_id <NodeT>)` |

#### Scalar Functions (3) — Registered in `FunctionRegistry` (`src/function/builtins/graph.cpp`), Executed via `GraphQueryProvider`

| # | SQL Signature | Defaults | Return Type |
| :-: | :--- | :--- | :--- |
| 8 | `graph_degree(idx, node_id [, dir [, label]])` | `dir='out'`, `label=NULL` | `BIGINT` |
| 9 | `graph_reachable(idx, src_id, dst_id [, max_hops [, dir [, label]]])` | `max_hops=16`, `dir='out'`, `label=NULL` | `BOOLEAN` |
| 10 | `graph_jaccard(idx, node_a, node_b [, dir [, label]])` | `dir='out'`, `label=NULL` | `DOUBLE PRECISION` |

### 6.2 Exact Semantics & Edge Cases

1. **Static `idx` Argument & MDL Safety**:
   - `idx` must be a static string literal `'[schema.]index_name'`. Non-constant expressions fail bind with `0A000`.
   - `MdlExtractor` (`src/server/mdl_extractor.cpp`) extracts static index names from all 10 `graph_*` function calls (in both `FROM` table-function positions and scalar expression positions, mirroring `ParseStaticSequenceName`), resolves the owning edge table via `Catalog`, and acquires **`ACCESS_SHARE` MDL** on the owning edge table before binding/execution.
   - `Binder` resolves the index via `CatalogView` (honoring `search_path`), verifies `idx.IsGraph()`, validates argument count and types (inserting implicit casts where compatible, e.g., `INT4` literal -> `BIGINT` for an `INT64` graph), and records `(table_id, table_epoch, index_id)` so `PlanCacheManager` automatically invalidates cached plans if the index or table changes.
2. **Label Filter on Unlabeled Index**:
   - Passing a non-NULL `label` filter to an index created without `label_col` raises `SQLSTATE 22023` (`INVALID_PARAMETER_VALUE`).
   - Passing `label = NULL` (or omitting `label`) matches all edges regardless of whether `label_col` is configured.
3. **NULL & Missing Node Behavior**:
   - Any `NULL` endpoint (`node_id`, `start_id`, `src_id`, `dst_id`, `node_a`, `node_b`): table functions emit `0` rows; scalar functions return `NULL`.
   - Unknown (non-NULL) node not present in any live edge:
     - `graph_neighbors` / `graph_common_neighbors` / `graph_shortest_path` / `graph_dijkstra`: `0` rows (except `src_id == dst_id` in `graph_shortest_path` and `graph_dijkstra`: returns 1 row `step = 0, node_id = src_id, label = NULL, weight = 0.0`).
     - `graph_bfs`: returns 1 row `(start_id, 0, NULL, ARRAY[start_id], 0.0)` (closed K-hop ball $B_k(v)$; callers wanting strictly reached neighbors filter `WHERE hop > 0`).
     - `graph_degree`: `0`; `graph_reachable`: `true` if `src_id == dst_id`, else `false`; `graph_jaccard`: `0.0`.
4. **Determinism & Multi-Edge Handling**:
   - **`graph_neighbors`**: Emits all live matching edges (preserving parallel edges) sorted by `(node_id, label, weight)`.
   - **`graph_bfs`**: Visits each vertex at most once (shortest hop distance); if parallel edges connect `(u, v)`, takes the minimum-weight edge when computing `path_weight`; emits rows ordered by `(hop, node_id)` with deterministic smallest-`parent_id` tie-breaking. Validates `0 <= max_hops <= graph.max_hops` (otherwise `22023`).
   - **`graph_shortest_path`**: Bidirectional BFS alternating from the smaller active frontier (`max_hops` bounded by `graph.max_hops`). If parallel edges exist along the chosen hop, selects the edge with minimum weight (then lexicographically smallest label).
   - **`graph_dijkstra`**: Binary min-heap Dijkstra with optional `max_weight` cutoff (`>= 0.0` if non-NULL). Raises `22023` immediately if a traversed edge has weight `< 0.0`.
   - **`graph_pagerank`**: Standard damped power iteration ($d \in (0, 1)$, default `0.85`; `1 <= max_iters <= 1000`; `tolerance >= 0.0`; `weighted` boolean default `false`) over live nodes (`deg_total > 0`), redistributing dangling-node (`out_deg == 0`) probability mass uniformly every iteration; stops early when $L_1$ norm delta `<= tolerance`.
     - When `weighted = false` (default): unweighted PageRank splitting rank uniformly (`1 / out_deg`) across outgoing edges regardless of `weight_col`.
     - When `weighted = true`: weighted PageRank splitting rank proportionally (`w / sum_out_w`); uses `1.0` per edge if the index has no `weight_col`, and raises `SQLSTATE 22023` (`INVALID_PARAMETER_VALUE`) if any traversed edge has `w <= 0.0`.
   - **`graph_wcc`**: Undirected Union-Find over all live edges regardless of `directed` flag; canonical `component_id` equals the minimum external `<NodeT>` value in each component (100% independent of internal `vid` compaction order).
   - **`graph_common_neighbors` & `graph_jaccard`**: Deduplicate multi-edges into distinct neighbor sets before intersection/union so `Jaccard` is strictly in `[0.0, 1.0]` and `common_neighbors` emits each shared neighbor once in ascending `node_id` order.

### 6.3 Principled `TableFunction` Extension, `GraphQueryProvider` & Compile-Firewall Wiring

Instead of inventing a parallel `BoundGraphScanRef` / `LogicalGraphScan` / `PhysicalGraphScanNode` / `PhysicalGraphScanSource` pipeline alongside RockSQL's existing `TableFunction` infrastructure, we make **four clean, general-purpose extensions** to existing facilities (zero graph-specific hacks in `Binder`, `Optimizer`, `Plan`, or `PipelineBuilder`):

1. **Catalog-Aware Function Binding (`src/function/function_bind.hpp`, `src/function/table_function.hpp`, `src/binder/`)**:
   - Add `const CatalogView* catalog = nullptr;` to `FunctionBindInput` (zero new header dependencies — `src/function/` already depends on `catalog/`).
   - Add `std::vector<uint32_t> referenced_table_ids;` to both `TableFuncResolveResult` and `FunctionBindResult`.
   - `Binder` threads these `referenced_table_ids` generically into `BoundTableFuncRef` / `BoundScalarFuncExpr` so `PlanCacheManager` (table-epoch invalidation) and `BindCreateView` (`ViewCatalogEntry::dep_table_ids`) automatically track tables referenced by ANY catalog-aware built-in function (including all 10 `graph_*` functions).
2. **Memory-Tracked, Column-Pruned & Observable `PhysicalTableFuncSource` (`src/function/table_function.hpp`, `src/execution/operators/union_table_func.cpp`, `src/plan/physical_plan.hpp`)**:
   - Add an `OperatorMemoryPool` member (declared **first** in `PhysicalTableFuncSource`) and expose `OperatorMemoryPool* operator_pool = nullptr;` on `FunctionContext` so heavy table functions govern scratch buffers under `work_mem` / `53200 OUT_OF_MEMORY`.
   - Add optional `std::vector<bool> projected_columns;` on `TableFuncInitContext` (populated from `PhysicalTableFuncNode` column pruning) so `graph_bfs` skips allocating `path <NodeT>[]` arrays when the outer query does not select `path` (e.g., GraphRAG queries selecting only `node_id, hop`).
   - Add optional virtual `std::string TableFuncState::FormatTelemetry() const` invoked on EOF/Close by `PhysicalTableFuncSource` to record structured operator stats into `PipelineTelemetryTable` (`EXPLAIN (ANALYZE, BUFFERS)` prints e.g. `TableFunc [graph_bfs] (index=idx_rel_graph, visited_nodes=1284, expanded_edges=9420, csr_hits=9420, ryow_edges=0)` or `fallback=ephemeral_mvcc`).
3. **Single Unified `GraphQueryProvider` Bridge (`src/function/function_context.hpp`, `src/execution/graph_query_adapter.{hpp,cpp}`)**:
   - `FunctionContext` carries one pure-virtual `GraphQueryProvider* graph_provider = nullptr;` (symmetric with `SessionSequenceState*` and `SessionNotifyState*`, keeping `src/function/` in `rocksql_core` 100% isolated from `src/graph_index/` in `rocksql_execution`), covering both table-valued cursor creation (`OpenGraphTableScan(...) -> Result<std::unique_ptr<TableFuncState>>`) and the 3 scalar queries (`Degree`, `Reachable`, `Jaccard`).
   - `ExecGraphQueryAdapter` in `src/execution/` implements `GraphQueryProvider` by directly reusing **`SidecarScanHelper`** (`PrepareSidecarScanPrefix`, `TryCatchUpSidecar`, `ScanUncommittedTableRows` — Rule 3h allowlist expanded to include `graph_query_adapter.cpp`) and a statement-scoped `graph_view_cache` in `ExecContext::QueryState` so `LATERAL` `DependentJoin` queries (10–1,000 seed rows in GraphRAG) pin `GraphReadView` + RYOW overlay **once per statement**, never once per outer row!
4. **Generalized Static Qualified Name Extraction (`src/server/mdl_extractor.cpp`)**:
   - Generalize `ParseStaticSequenceName` into `ParseStaticQualifiedName` shared by both sequence functions (`nextval`/`currval`/`setval`) and all 10 `graph_*` functions (both `FROM` table-function positions and scalar expressions), resolving the owning edge table via `Catalog::GetIndex` and acquiring `ACCESS_SHARE` MDL before bind/execution.

---

## 7. Governance, Configuration & Observability

### 7.1 CLI Flags, Environment Variables & GUCs

| Name | Scope | Default | Bounds / Notes |
| :--- | :--- | :--- | :--- |
| `--graph-index-memory-limit` / `ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT` | `POSTMASTER_RO` (`DbConfig`) | `0` (auto: `25%` of `OlapCapBytes()` when `global_limit_ > 0`; `0` unlimited in embedded `DbConfig{}`) | Hard cap for `RootMemoryPool::GRAPH_INDEX` tier (clamped to `OlapCapBytes()`) |
| `graph.sync_wait_timeout_ms` | `USERSET` (`SessionGucs`) | `5000` | `0..300000` ms bounded catch-up wait |
| `graph.max_hops` | `USERSET` (`SessionGucs`) | `32` | `1..1024` hard ceiling for BFS / shortest path / reachable |
| `graph.max_visited_nodes` | `USERSET` (`SessionGucs`) | `1000000` | `1000..100000000` safety ceiling per traversal (`53200` if exceeded) |

### 7.2 Virtual Telemetry View (`pg_catalog.rocksql_graph_indexes`)

Registered in `src/catalog/pg_catalog/rocksql_telemetry_views.cpp` via `EngineTelemetryProvider::GetGraphIndexTelemetry()` (21 columns, aligned with `rocksql_vector_indexes` and `rocksql_text_indexes`):

`index_id`, `schema_name`, `table_name`, `index_name`, `state`, `key_type`, `directed`, `has_weights`, `has_labels`, `node_count`, `live_edge_count`, `deleted_edge_count`, `delta_edge_count`, `segment_gen`, `resident_bytes`, `applied_ts`, `durable_applied_ts`, `lag_ts`, `evict_count`, `reload_count`, `last_error`.

`pg_catalog.rocksql_memory_pools` additionally surfaces the `graph_index` pool row (9 rows total: `root` + 8 tiers).

---

## 8. Concurrency & Lock Hierarchy Invariants

- `GraphIndexManager::registry_mu_` (`std::shared_mutex`) and per-index `GraphIndex::state_mu_` (`std::mutex`) are strictly disjoint from `LockManager`, `SsiManager`, `CatalogStore`, and `TxnManager` commit locks — mirroring `VectorIndexManager` and `TextIndexManager`.
- `GraphIndex::state_mu_` is NEVER held across:
  - file I/O (`seg_<gen>.graph` / `manifest.bin` reads or writes)
  - `StorageAccess::ForEachRawDataDeltaInRange`
  - `CooperativeScheduler::Schedule` or `ScopedBlockingWait`
  - graph traversal or algorithm loops
- Memory pool updates (`TryReserveGraphIndex` / `ReleaseGraphIndex`) execute as leaf operations matching `RootMemoryPool`'s existing lock partial order.

---

## 9. Testing, Verification & Delivery Milestones

### Phased Build Milestones (5 Independently Deliverable Stages)
0. **Stage 0 — Shared Infrastructure Extensions (Zero Graph Business Logic)**:
   - Unify `RootMemoryPool` sidecar index sub-pools (`VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`) + `--graph-index-memory-limit` config/CLI/GUC plumbing.
   - Extend `src/common/base/atomic_file.{hpp,cpp}` (`SweepTempFiles`, `SweepOrphanPrefixDirs`) and add `src/runtime/sidecar_residency.{hpp,cpp}` (`READY/EVICTED/RELOADING/RESYNCING` + anti-thrash + LRU victim selection).
   - Extend `TableFunction` / `FunctionBindInput` (`CatalogView*`, `referenced_table_ids` wired into `PlanCacheManager` & `BindCreateView`), `PhysicalTableFuncSource` (`OperatorMemoryPool`, `projected_columns`, `TableFuncState::FormatTelemetry` -> `OperatorTelemetry::custom_note`), and generalize `MdlExtractor::ParseStaticQualifiedName`.
1. **Stage 1 — Core CSR & Algorithm Engine (`src/graph_index/`)**: `GraphNodeDict` (`INT64`/`UUID`/`TEXT`), `GraphSegment` binary serializer/loader (via `atomic_file`), `GraphDeltaStore`, `GraphReadView` (MVCC + RYOW), and all core graph algorithms (`graph_algorithms.{hpp,cpp}`) with dedicated `rocksql_execution_tests` unit tests and `scripts/check_layer_deps.py` Rule 3j.
2. **Stage 2 — Catalog, DDL, `GraphIndexManager` & Crash Recovery**: `GraphIndexSpec` (`kIndexAmOidGraph = 603`), `catalog.proto`, `SidecarKind::GRAPH_INDEX`, `GraphIndexManager` (`SidecarEngine` + `SidecarSyncDriver` + `sidecar_residency` + Zero-WAL recovery), `SidecarCoordinator`, online `CREATE INDEX ... USING graph`, `ALTER`/`TRUNCATE`/`DROP` handling, `pg_catalog.rocksql_graph_indexes`, and real `SIGKILL` crash-recovery scenario (#8 in `sigkill_crash_recovery_test.cpp`).
3. **Stage 3 — SQL Query Integration & GraphRAG (6 Core Functions)**: `GraphQueryProvider` + `ExecGraphQueryAdapter` (reusing `SidecarScanHelper` + statement-scoped `LATERAL` view cache), `MdlExtractor` static graph-index locking, `src/function/builtins/graph.cpp` registering `graph_degree`, `graph_neighbors`, `graph_bfs`, `graph_shortest_path`, `graph_dijkstra`, `graph_reachable`, plus HNSW + `LATERAL graph_bfs` + BM25 GraphRAG integration tests.
4. **Stage 4 — Graph Analytics, E2E, Microbenchmarks & Docs**: Register `graph_pagerank` (with `weighted` toggle), `graph_wcc`, `graph_common_neighbors`, `graph_jaccard`, E2E pytest module, runnable example (`examples/14_graph_csr_and_graphrag.sql`), Layer 1 microbenchmark (`rocksql_bench_graph_csr`), and `docs/indexes/graph-csr.md`.

### Builder Discretion
The following implementation details are explicitly left to the planner/builder within the constraints above:
- Exact internal file split inside `src/graph_index/` (subject to `< 2500` lines per `.cpp` TU and zero compile-firewall violations).
- Internal bitset vs. visited-epoch array representation for BFS/Dijkstra/WCC scratch buffers (both must account memory through `OperatorMemoryPool`).
- Exact `pg_catalog.rocksql_graph_indexes` OID allocation within RockSQL's existing `VirtualCatalogRegistry` `rocksql_*` OID range.
- Exact microbenchmark dataset sizes in `benchmarks/micro/bench_graph_csr.cpp`.
