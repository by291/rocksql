# Spatial Stage 2A: Reusable Flat STR-Tree Kernel & Sidecar Spatial Index Engine — Design Specification

**Date:** 2026-12-17
**Status:** Ready for User Approval (Builder Check Completed)
**Scope:** Stage 2A of RockSQL's 6-Stage Spatial HTAP Roadmap
**Parent Spec:** `docs/superpowers/specs/2026-12-17-spatial-htap-architecture-design.md`
**Prerequisites:** Stage 1A (`fcb8a1e2..40e002b6`) & Stage 1B (`536800a5..d31c37c0`), completed

---

## 1. Intent, Scope & Long-Term Architecture Position

Stage 1 delivered RockSQL's `TypeId::GEOMETRY` type system, `RSG1` 40-byte O(1)-BBox binary envelope, `TOAST`/PAX/Wire/COPY integration, hybrid GEOS 3.15 compute kernel, `PreparedGeometry` caching, `&&`/`<->` operators, and all 43 Stage 1 built-in functions + `ST_Extent`. However, spatial queries still execute via full-table `SeqScan`.

Stage 2A delivers the **storage, data-structure, DDL, and lifecycle foundation** for RockSQL's persistent spatial indexing (decoupled cleanly from Stage 2B's query execution operator and optimizer pushdown):
1. **Reusable Flat-Array STR-Tree Kernel (`src/common/types/str_tree.{hpp,cpp}`)**: Cache-friendly, pointer-free Sort-Tile-Recursive R-Tree supporting bulk packing, iterative BBox window queries, and stateful Best-First incremental KNN (`StrTreeKnnCursor`). Placed in `rocksql_common` so BOTH Stage 2A's persistent sidecar index (`src/spatial_index/`) and Stage 3B's ephemeral in-memory `SPATIAL_JOIN` build table share one single R-Tree implementation.
2. **Catalog, DDL, MemoryPool & GUC Registration**: Registers `SidecarKind::SPATIAL_INDEX`, `IndexAccessMethod::GIST` (canonical SQL `USING gist`, PostgreSQL `pg_am.oid = 783`, case-insensitive alias `USING rtree`), `SpatialIndexSpec` (`gist_geometry_ops_2d`, `WITH (node_capacity = N)`), `catalog.proto` & `DeferredDropQueue` persistence, `MemoryPoolKind::SPATIAL_INDEX`, Stage 2 GUCs (`spatial.catchup_timeout_ms`, `spatial.enable_indexscan`, `spatial.knn_batch_size`), and `pg_catalog.rocksql_spatial_indexes`.
3. **Persistent Multi-Version Sidecar Engine (`src/spatial_index/`)**: Single immutable `.rtree` STR-Tree segment + multi-version `SpatialDeltaStore` (storing ONLY 32B BBox + 4B SRID, never full polygons), `TOAST`-aware online non-blocking `CREATE INDEX` backfill, `ChangeStream` catch-up via `SidecarSyncDriver`, `SidecarResidency` LRU eviction & single-flight cold reload under `RootMemoryPool::SPATIAL_INDEX`, `VACUUM`/background compaction, and Zero-WAL `SIGKILL` crash recovery.

### Non-Goals (Explicitly Deferred to Stage 2B / 3A / 3B)
- `PhysicalSpatialIndexScan` execution operator, range/KNN query pushdown (`physical_spatial_candidates.cpp`), and `EXPLAIN (ANALYZE, BUFFERS)` spatial scan telemetry: **Stage 2B**.
- Spatial `ANALYZE` 2D grid histograms, CBO selectivity, PAX spatial ZoneMaps, and `SPATIAL_JOIN`: **Stage 3A & 3B**.
- Expression/partial indexes on `USING gist`: Sidecar AMs index base columns (matching `HNSW`/`BM25`/`TRIGRAM`/`GRAPH`); users index computed geometries via existing `GENERATED ALWAYS AS (...) STORED` columns.
- Explicit-transaction `CREATE INDEX ... USING gist`: rejected with `SQLSTATE 25001` (matching all RockSQL online sidecar AMs).
- `mmap`-backed `.rtree` files or multi-segment LSM R-Trees (rejected in favor of contiguous flat arrays under `RootMemoryPool::SPATIAL_INDEX` + single compacted STR-Tree segment).

### Anti-Goals (Hard Invariants)
- **Zero compile-firewall regressions** (`python3 scripts/check_layer_deps.py` passes with 0 errors and 0 SCCs):
  - `src/spatial_index/` is registered in `DOMAIN_MODULES` (Rule 3k) and strictly isolated from `columnar/`, `vector_index/`, `text_index/`, `graph_index/`, `parser/`, `binder/`, `function/`, `optimizer/`, `execution/`, `ddl/`, `server/`, `<rocksdb/...>`, `<google/protobuf/...>`, and `<geos_c.h>`.
  - `SpatialIndexSpec` lives strictly in `src/catalog/index_am.hpp` (Rule 3f), never in `catalog_types.hpp`.
  - Zero `dynamic_cast<...>`, zero new `thread_local`, zero `phase*` test filenames, zero `src/` warnings under `-Wall -Wextra -Wpedantic`, all touched `.cpp` TUs `<= 2,500` LOC.
- **Zero polygon bloat in sidecar RAM/disk**: `.rtree` and `SpatialDeltaStore` NEVER store WKB polygon bodies—only 32B `BBox2D`, 4B `srid`, `EMPTY` counts, and encoded `logical_pk` bytes (~55–65 bytes/row on disk/RAM).
- **Exact parity metadata preserved from Day 1**: `.rtree` header and `SpatialSearchSnapshot` carry exact `empty_count` / `has_empty_rows`, `uniform_srid` (`-1` = mixed), and `extent_bbox` so Stage 2B's `PhysicalSpatialIndexScan` preserves 100% strict `SeqScan` parity on `NULLS LAST` KNN, mixed-SRID `22023`, and spherical bounds without changing any on-disk format later.

---

## 2. Architectural Approaches & Decisions (Confirmed)

1. **Full-Load Flat Arrays + `SidecarResidency` under `RootMemoryPool::SPATIAL_INDEX` (Selected over `mmap`)**: Deterministic RAM ceiling enforcement, clean LRU eviction to `EVICTED` and single-flight reload on demand, `XXH3-64` checksum validation on every load, and 100% shared `StrTree` representation with Stage 3B `SPATIAL_JOIN`.
2. **Single Compacted STR-Tree Segment + Multi-Version `SpatialDeltaStore` (Selected over Multi-Segment LSM R-Tree)**: Optimal global MBR packing for Stage 2B Best-First KNN pruning, fast $O(N \log N)$ off-lock STR-Tree rebuild (~120 ms for 1M rows), and lock-free `SnapshotForSearch(read_ts)` mirroring `VectorIndex` / `GraphIndex`.

---

## 3. Detailed Subsystem Specifications

### 3.1 Reusable Flat-Array STR-Tree Kernel (`src/common/types/str_tree.{hpp,cpp}`)

Lives in `rocksql_common` (`src/common/types/`), depending ONLY on `<cstddef>`, `<cstdint>`, `<functional>`, `<vector>`, `common/base/status.hpp`, and `common/types/geometry_types.hpp`.

#### POD Node & Item Layout
```cpp
namespace rocksql {

inline constexpr uint16_t kDefaultStrTreeNodeCapacity = 16;
inline constexpr uint16_t kMinStrTreeNodeCapacity = 4;
inline constexpr uint16_t kMaxStrTreeNodeCapacity = 64;
inline constexpr uint32_t kStrTreeEmptyRoot = UINT32_MAX;
inline constexpr uint32_t kStrTreeLeafFlag = 1u << 31;
inline constexpr uint32_t kStrTreeCountMask = ~kStrTreeLeafFlag;

// 40-byte tightly packed internal or leaf R-Tree node.
struct StrTreeNode {
  BBox2D bbox{};                 // 32B union MBR of all descendants
  uint32_t child_offset = 0;     // Start index in `items_` (if leaf) or `nodes_` (if internal)
  uint32_t child_count_and_leaf = 0;  // bit 31 = is_leaf; bits 0..30 = child count

  [[nodiscard]] constexpr bool is_leaf() const noexcept {
    return (child_count_and_leaf & kStrTreeLeafFlag) != 0;
  }
  [[nodiscard]] constexpr uint32_t child_count() const noexcept {
    return child_count_and_leaf & kStrTreeCountMask;
  }
};
static_assert(sizeof(StrTreeNode) == 40);

// 40-byte leaf entry pairing an item's 2D MBR with an opaque dense ID
// (e.g., index into SpatialSegment's PK table or Stage 3B Build row index).
struct StrTreeItem {
  BBox2D bbox{};
  uint64_t payload_id = 0;
};
static_assert(sizeof(StrTreeItem) == 40);
```

#### `StrTree` Operations
- `static Result<StrTree> Build(std::vector<StrTreeItem> items, uint16_t node_capacity = kDefaultStrTreeNodeCapacity)`:
  - Validates `kMinStrTreeNodeCapacity <= node_capacity <= kMaxStrTreeNodeCapacity` (`22023` otherwise) and finite `BBox2D` bounds (`min_x <= max_x && min_y <= max_y`).
  - `items.empty()` -> returns empty tree (`root_index_ = kStrTreeEmptyRoot`, `extent_bbox_` = empty inverted `+inf/+inf/-inf/-inf`).
  - **Leutenegger Sort-Tile-Recursive packing**:
    1. Leaf level (`M = node_capacity`): compute leaf count `L = ceil(N / M)`, vertical slice count `S = ceil(sqrt(L))`, slice size `S * M`. Sort `items` by X-center `(min_x + max_x) * 0.5` (deterministic tie-breaker: Y-center, then `payload_id`), then sort each slice of up to `S * M` items by Y-center (tie-breaker: X-center, `payload_id`). Group consecutive chunks of up to `M` items into leaf `StrTreeNode`s appended to `nodes_`.
    2. Upper levels: while the current level has `> 1` node, apply the same STR 2D center sort (reordering an index array of the current level's nodes? **Note**: because `child_offset` references a contiguous slice of `nodes_`, either reorder the level's nodes contiguously in `nodes_` before creating their parent level—updating zero grandchildren because grandchildren already live below `level_start`!—which keeps EVERY level's children strictly contiguous in `nodes_`!).
    3. Final root is `nodes_.back()` (`root_index_ = nodes_.size() - 1`).
    4. **Invariant**: `nodes_.size()` and `items_.size()` fit in `uint32_t` (guard `items.size() <= (1u << 30)`).
- `static Result<StrTree> FromRawBuffers(uint16_t node_capacity, std::vector<StrTreeNode> nodes, std::vector<StrTreeItem> items)` (used by `SpatialSegment` deserialization: validates structural bounds of every `child_offset + child_count` so a corrupted/crafted `.rtree` file can NEVER cause OOB access!).
- `template <typename EmitFn> void QueryBBox(const BBox2D& query_bbox, EmitFn&& emit_payload_id, uint64_t* nodes_visited = nullptr) const`:
  - Iterative DFS using a small stack (`uint32_t stack_buf[64]` + `std::vector<uint32_t>` overflow if depth > 64).
  - Returns immediately if `empty()` or `!BBoxOverlaps(root.bbox, query_bbox)`.
  - For internal nodes: pushes children whose `BBoxOverlaps(child.bbox, query_bbox)` is true.
  - For leaf nodes: invokes `emit_payload_id(item.payload_id)` for each item with `BBoxOverlaps(item.bbox, query_bbox)`.
  - Also supports early-stop when `EmitFn` returns `bool` (`false` terminates traversal cleanly).
- **`StrTreeKnnCursor`** (Best-First incremental Euclidean KNN iterator over a non-owning `const StrTree*`):
  ```cpp
  class StrTreeKnnCursor {
   public:
    StrTreeKnnCursor(const StrTree* tree, BBox2D query_bbox);

    // Advances to the next closest item in strictly non-decreasing
    // `BBoxMinDistSq(query_bbox, item.bbox)` order. Returns `false` when
    // exhausted.
    [[nodiscard]] bool Next(uint64_t* out_payload_id,
                            double* out_min_dist_sq,
                            uint64_t* nodes_visited = nullptr);

    // Peeks the lower-bound squared distance of the next unvisited node or
    // item without popping (returns `false` iff the heap is empty).
    [[nodiscard]] bool PeekMinDistSq(double* out_min_dist_sq) const noexcept;

    [[nodiscard]] bool Empty() const noexcept;
  };
  ```
  - Internal min-heap entry: `{double min_dist_sq; uint32_t idx; bool is_item;}` ordered by ascending `min_dist_sq` (tie-breaker: items before internal nodes so ready items yield immediately, then ascending `idx` for determinism).
  - Exact admissibility: for any item `i` inside node `n`, `BBoxMinDistSq(Q, n.bbox) <= BBoxMinDistSq(Q, i.bbox) <= exact_dist(Q, geom_i)^2`.
- `EstimatedMemoryBytes() const noexcept`: `nodes_.capacity() * sizeof(StrTreeNode) + items_.capacity() * sizeof(StrTreeItem)`.

---

### 3.2 Catalog, DDL, Memory Governance, GUCs & `pg_catalog`

1. **Shared Enums (`src/common/base/index_enums.hpp`)**:
   - `SidecarKind::SPATIAL_INDEX = 4`, `kSidecarKindCount = 5`, `kSecondaryIndexSidecarKinds[4]` adds `SidecarKind::SPATIAL_INDEX`, `SidecarKindName(SPATIAL_INDEX) = "spatial_index"`.
   - `IndexAccessMethod::GIST = 6`.
   - `enum class SpatialOpClassKind : uint8_t { GIST_GEOMETRY_OPS_2D = 0 };` + `SpatialOpClassName(...) -> "gist_geometry_ops_2d"`.
2. **Access Method Registry (`src/catalog/index_am.{hpp,cpp}`)**:
   - `struct SpatialIndexSpec final : public IndexAmSpec`:
     - `static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::GIST;`
     - `SpatialOpClassKind opclass = SpatialOpClassKind::GIST_GEOMETRY_OPS_2D;`
     - `uint16_t node_capacity = kDefaultStrTreeNodeCapacity;` (`16`, valid `4..64`).
   - `inline constexpr int64_t kIndexAmOidGist = 783;`
   - `IndexAmDescriptor` entry for `GIST`:
     - `sql_name = "gist"`, `display_name = "GiST"`, `pg_am_oid = 783`, `sidecar_kind = SidecarKind::SPATIAL_INDEX`
     - `supports_unique = false`, `supports_ordering = false`, `supports_with_options = true`, `supports_opclass = true`, `min_key_columns = 1`, `max_key_columns = 1`
     - `format_key_column_suffix`: empty for default `gist_geometry_ops_2d` (matching PostgreSQL `pg_get_indexdef`).
     - `format_with_clause`: empty when `node_capacity == 16`, else `"node_capacity=<N>"`.
     - `format_reloptions`: `{"node_capacity=<N>"}` when non-default (or always? Mirror `HnswIndexSpec` / `TrigramIndexSpec`: always emit `{"node_capacity=<N>"}` in `pg_class.reloptions` and `"node_capacity=<N>"` in `WITH (...)` when non-default, or always — let's match `TrigramIndexSpec` cleanly: emit `node_capacity=<N>` in `reloptions` and in `format_with_clause` when `node_capacity != 16`, keeping `pg_get_indexdef` concise!).
   - `ParseIndexAccessMethod`: maps `"gist"` AND `"rtree"` (case-insensitive) to `IndexAccessMethod::GIST`.
3. **Catalog Protobuf (`src/catalog/proto/catalog.proto` & `src/catalog/catalog_codec.cpp`)**:
   - `INDEX_ACCESS_METHOD_GIST = 6;`
   - `message SpatialIndexSpecPb { uint32 opclass = 1; uint32 node_capacity = 2; uint64 artifact_id = 3; }`
   - `IndexCatalogEntryPb`: `SpatialIndexSpecPb spatial_spec = 19;`
   - `DeferredDropEntryPb`: `repeated uint64 spatial_artifact_ids = 8;`
   - Wire `DeferredDropQueue` (`src/catalog/deferred_drop_queue.{hpp,cpp}`) and `Catalog` (`catalog_ddl_table.cpp` / `catalog_ddl_index_seq.cpp`) cleanly via `SidecarKind::SPATIAL_INDEX`.
4. **DDL Binding & Execution (`src/binder/bind_ddl_index.cpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/ddl_context.hpp`)**:
   - `BindCreateIndex` for `IndexAccessMethod::GIST`:
     - Rejects expression keys & partial `WHERE` (`0A000`, suggesting `GENERATED ALWAYS AS (...) STORED`).
     - Requires single base column of `TypeId::GEOMETRY` (else `42804`).
     - Optional opclass: `""` or `"gist_geometry_ops_2d"` (case-insensitive; unknown opclass -> `42704`).
     - Optional `WITH (node_capacity = N)`: integer in `[4, 64]` (unknown option or out-of-range -> `22023`).
   - `DdlExecutor`: dispatches `IndexAccessMethod::GIST` through `ExecuteOnlineSidecarCreateIndex(SidecarKind::SPATIAL_INDEX, "gist", ...)` (automatically rejecting explicit-txn `CREATE INDEX` with `25001` and wiring `PrebuiltSidecarBackfill` RAII staging!).
5. **Memory Pool, Config, CLI & GUCs**:
   - `MemoryPoolKind::SPATIAL_INDEX = 11` (slot `3` in `RootMemoryPool::sidecar_tiers_[4]`, `pool_name = "spatial_index"`), plus `SetSpatialIndexMemoryBudget` / `SpatialIndexLimitBytes` / `ReserveSpatialIndex` / `ReleaseSpatialIndex` / `SpatialIndexBytes`.
   - `DbConfig`: `spatial_index_memory_budget_bytes = 0` (auto 25% of `OlapCapBytes()` when global cap enabled), `kDefaultSpatialCatchupTimeoutMs = 200`, `kMaxSpatialCatchupTimeoutMs = 60000`, `kDefaultSpatialKnnBatchSize = 64`, `kMinSpatialKnnBatchSize = 1`, `kMaxSpatialKnnBatchSize = 4096`.
   - CLI / Env (`src/server/cli_config.cpp`): `--spatial-index-memory-budget` / `ROCKSQL_SPATIAL_INDEX_MEMORY_BUDGET`.
   - Session & Optimizer GUCs (`src/optimizer/optimizer_context.hpp`, `src/server/plan_cache_manager.cpp`, `src/server/session_config.hpp`, `src/server/guc_registry.cpp`, `src/execution/exec_context.hpp`, `src/server/session.cpp`):
     - `spatial.enable_indexscan` (`bool`, default `on`): lives inside **`OptimizerToggles`** (`OptimizerConfig::toggles.enable_spatial_indexscan`, wired via `MakeOptToggleBoolGuc` and `OptimizerToggles::operator==`) so Stage 2B's optimizer (`physical_spatial_candidates.cpp`) directly reads it and `SET [LOCAL] spatial.enable_indexscan` properly invalidates Generic Plans in `PlanCacheManager` (Architect Call).
     - `spatial.catchup_timeout_ms` (`uint64_t`, default `200`, `[0, 60000]`) and `spatial.knn_batch_size` (`uint32_t`, default `64`, `[1, 4096]`): live in `SessionGucs` + `ExecContext::QueryConfig` (outside `OptimizerConfig`, matching `hnsw.*`/`bm25.*`/`trigram.*` so tuning runtime catch-up/batch size never invalidates compiled Generic Plans).
6. **Observability (`pg_catalog.rocksql_spatial_indexes`)**:
   - Add `SpatialIndexTelemetryRow` in `src/common/obs/engine_telemetry.hpp`:
     `table_id, index_id, schema_name, table_name, index_name, artifact_id, state, opclass, node_capacity, applied_ts, visible_ts, lag_ts, live_items, empty_items, delta_versions, index_bytes, uniform_srid, compaction_count, reload_count`.
   - Register virtual view `pg_catalog.rocksql_spatial_indexes` in `src/catalog/pg_catalog/rocksql_telemetry_views.cpp` and wire `Database::GetSpatialIndexTelemetry()` in `src/server/database.cpp`.

---

### 3.3 `src/spatial_index/` — Segment Format, Delta Store, Index Runtime & Manager

Linked inside `rocksql_execution` (`CMakeLists.txt`), isolated by Rule 3k in `scripts/check_layer_deps.py`.

#### 1. `.rtree` On-Disk Format & `SpatialSegment` (`src/spatial_index/spatial_segment.{hpp,cpp}`)
- Directory layout: `<data_dir>/spatial_index/si_<artifact_id>/` containing `tree_<gen>.rtree` and atomic `manifest.bin`.
- **`.rtree` File Layout (all integers/doubles Little-Endian)**:
  ```text
  [Header: 80 bytes]
    0..3    magic            "RSRT"
    4..5    format_version   uint16 = 1
    6..7    node_capacity    uint16 (4..64)
    8..11   node_count       uint32
    12..15  item_count       uint32
    16..23  empty_count      uint64 (count of non-NULL EMPTY rows at checkpoint)
    24..27  uniform_srid     int32  (0=none/0-only, >0=single non-zero SRID, -1=mixed)
    28..31  flags            uint32 = 0 (reserved)
    32..63  extent_bbox      4 x float64 LE: [min_x, min_y, max_x, max_y]
                             (+inf, +inf, -inf, -inf when item_count == 0)
    64..71  pk_blob_bytes    uint64
    72..79  reserved         uint64 = 0
  [Body]
    StrTreeNode[node_count]             (40 * node_count bytes)
    StrTreeItem[item_count]             (40 * item_count bytes)
    pk_offsets[item_count + 1]          (4 * (item_count + 1) bytes, uint32 LE)
    pk_bytes[pk_blob_bytes]             (contiguous logical_pk bytes)
  [Trailer: 16 bytes]
    xxh3_64                  uint64 LE (XXH3_64bits over Header + Body)
    magic                    "RSRT" (4B)
    pad                      uint32 = 0
  ```
  - **PK size guard**: Because `pk_offsets` uses `uint32_t`, validate `pk_blob_bytes <= UINT32_MAX` (note: if ever needed, `uint64_t` offsets or 4 GiB PK table is >300M rows of 12B PKs; checking `pk_blob_bytes <= UINT32_MAX` guarantees zero silent truncation).
  - **SRID summary helper (`CombineSridSummary(int32_t current, int32_t incoming)`)**:
    - If `incoming == 0` -> return `current`.
    - If `current == 0` -> return `incoming`.
    - If `current == incoming` -> return `current`.
    - Otherwise -> return `-1` (mixed non-zero SRIDs).
- **`manifest.bin` Layout**:
  - `[magic "RSMF"(4B) | version=1(u32) | applied_ts(u64) | min_visible_snapshot_ts(u64) | active_gen(u64) | item_count(u64) | empty_count(u64) | filename_len(u32) | filename | xxh3_64(u64)]`, written via `WriteFileAtomically` (`src/common/base/atomic_file.*`).
- **`SpatialSegment` class**:
  - Owns `StrTree tree_`, `std::vector<uint32_t> pk_offsets_`, `std::string pk_bytes_`, `uint64_t empty_count_`, `int32_t uniform_srid_`, `BBox2D extent_bbox_`.
  - `std::string_view GetPk(uint64_t payload_id) const noexcept`: O(1) zero-copy slice into `pk_bytes_`.
  - `SaveToFile(path)` / `LoadFromFile(path)`: validates magic, version, file length, `XXH3-64`, `StrTree::FromRawBuffers` bounds, and monotonic `pk_offsets`.
  - `EstimatedMemoryBytes() const noexcept`: exact tracked bytes for `RootMemoryPool::SPATIAL_INDEX`.

#### 2. Multi-Version `SpatialDeltaStore` (`src/spatial_index/spatial_delta_store.{hpp,cpp}`)
- Mirrors `VectorDeltaStore` (`src/vector_index/vector_delta_store.hpp`):
  - Per-PK descending `commit_ts` version chain of:
    ```cpp
    enum class SpatialDeltaOp : uint8_t {
      PUT = 0,         // Non-NULL, non-EMPTY geometry (valid bbox + srid)
      EMPTY_VAL = 1,   // Non-NULL EMPTY geometry (srid tracked; not searchable in tree)
      NULL_VAL = 2,    // SQL NULL geometry (supersedes prior base item)
      DELETE_ROW = 3,  // Row deleted (supersedes prior base item)
    };
    struct SpatialDeltaVersion {
      uint64_t commit_ts = 0;
      SpatialDeltaOp op = SpatialDeltaOp::PUT;
      int32_t srid = 0;
      BBox2D bbox{};
    };
    ```
  - `ApplyPut(pk, commit_ts, int32_t srid, BBox2D bbox)`, `ApplyEmpty(pk, commit_ts, int32_t srid)`, `ApplyNull(pk, commit_ts)`, `ApplyDelete(pk, commit_ts)`.
  - `CollectVisibleSnapshot(uint64_t read_ts, ...)`: produces:
    - `std::vector<SpatialDeltaLiveEntry> delta_entries` (all PKs whose newest visible version `<= read_ts` is `PUT`)
    - `SpatialDeltaPkSet superseded_pks` (all PKs with ANY visible version `<= read_ts`)
    - `bool delta_has_empty` (true iff any visible version `<= read_ts` is `EMPTY_VAL`)
    - `int32_t delta_uniform_srid` (combined across all visible `PUT` and `EMPTY_VAL` versions)
    - `BBox2D delta_extent_bbox` (union of all visible `PUT` BBoxes)
  - `SnapshotLatestUpTo(uint64_t max_ts)` & `PruneAtOrBelow(uint64_t cutoff_ts)` for lock-free compaction without losing concurrent newer deltas.

#### 3. `SpatialIndex` & `SpatialIndexManager` (`src/spatial_index/spatial_index.{hpp,cpp}`, `spatial_index_manager.{hpp,cpp}`)
- **`SpatialIndex`**:
  - States: `READY`, `RESYNCING`, `EVICTED`, `DROPPING`, `RELOADING` (driven by `SidecarResidency`).
  - `SnapshotForSearch(uint64_t read_ts, SpatialSearchSnapshot* out) const`: lock-free read returning `{segment, delta_entries, superseded_pks, has_empty_rows, snapshot_uniform_srid, snapshot_extent_bbox, indexed_col_idx}`.
    - `has_empty_rows = (segment->empty_count() > 0) || delta_has_empty` (sound conservative upper bound until next compaction).
    - `snapshot_uniform_srid = CombineSridSummary(segment->uniform_srid(), delta_uniform_srid)`.
    - `snapshot_extent_bbox = UnionBBox(segment->extent_bbox(), delta_extent_bbox)`.
  - `WaitForVisibleTs(target_ts, timeout_ms, activity, cancel_flag)`: bounded wait under `ScopedBlockingWait` + cancellation check (identical to `VectorIndex`).
  - `ApplySingleEvent(const ChangeEvent& ev, const StorageAccess* storage)`: decodes indexed `GEOMETRY` column via `RowCodec` + `SnapshotToastResolver(storage, ev.commit_ts)` (if TOASTed -> handles GC history gap cleanly via `RESYNC_REQUIRED`), reads 40B `RSG1` header (`geometry_codec::ReadHeader`), applies `PUT` / `EMPTY_VAL` / `NULL_VAL` / `DELETE_ROW` into `delta_`.
  - `CompactAndCheckpoint(uint64_t compact_ts, const StorageAccess* storage = nullptr)` (**MVCC & Exact-Metadata Compaction Invariants, Architect Call**):
    - **Timestamp selection (two crisp modes)**:
      1. **Background compaction (`CompactEligible` / `SyncOneIndex` auto-compact)**: queries `oldest_active = txn_mgr_->OldestActiveReadTs()` (returns `UINT64_MAX` when no active readers exist) and computes `compact_ts = std::min(visible_ts(), oldest_active)`. If `compact_ts <= applied_ts()`, skips background compaction cleanly until the older snapshot finishes. Because every active and future reader satisfies `read_ts >= compact_ts`, folding all delta versions with `commit_ts <= compact_ts` into `segment_` and keeping all versions `> compact_ts` in `delta_` preserves **100% exact MVCC visibility with zero active readers kicked to `SeqScan`**, and works even when `FullHistoryTsLow() == 0` (pre-first-GC)!
      2. **Forced flush (`FlushAll()` on graceful shutdown or explicit `VACUUM`)**: checkpoints up to `compact_ts = visible_ts()`, guaranteeing bounded `delta_`, durable `manifest.bin` (`applied_ts = compact_ts`), and advancing `MinDurableAppliedTs()` for RocksDB GC. Updates `min_visible_snapshot_ts_ = compact_ts`; any pre-existing long-lived snapshot with `read_ts < min_visible_snapshot_ts_` observes `SnapshotForSearch(read_ts) == false` and transparently falls back to exact `SeqScan` (identical to `VectorIndex::min_visible_snapshot_ts_`).
    - **Exact `empty_count` & `uniform_srid` recomputation without `.rtree` bloat**:
      - **Fast in-memory merge path (99.99% of tables)**: when `segment_->empty_count() == 0 && segment_->uniform_srid() != -1`, merges surviving `segment_` items (excluding `superseded_pks <= compact_ts`) + visible delta `PUT` items off-lock in RAM into `tree_<gen+1>.rtree` (if resulting `item_count == 0 && empty_count == 0`, resets `uniform_srid = 0`; else combines surviving `segment_->uniform_srid()` with visible delta SRIDs).
      - **Exact RocksDB snapshot rebuild path**: whenever `(segment_->empty_count() > 0 || segment_->uniform_srid() == -1)` AND `delta_` contains any `DELETE_ROW`/`NULL_VAL`/update mutations `<= compact_ts` (meaning a base `EMPTY` or outlier-SRID row may have been retired), `SpatialIndexManager` delegates compaction to the shared `BuildSegmentFromRocksSnapshot(table, index_entry, compact_ts)` helper (already used by `PrebuildIndexSnapshotToDir` and `RecoverOnOpen`) when `compact_ts >= storage->FullHistoryTsLow()` — recovering 100% exact `empty_count` and homogeneous `uniform_srid` without adding per-item SRID arrays to `.rtree`! (If `compact_ts < FullHistoryTsLow()`, stays conservatively sticky until the next forced flush / snapshot rebuild.)
    - Writes `tree_<gen+1>.rtree` + atomic `manifest.bin` (`applied_ts = compact_ts`), swaps `segment_` under `mu_` (updating `RootMemoryPool::SPATIAL_INDEX`), prunes ONLY delta versions with `commit_ts <= compact_ts` (never losing concurrent newer deltas arriving off-lock!), and unlinks obsolete `.rtree` files.
- **`SpatialIndexManager`** (`final : public SidecarEngine`):
  - Registered as 5th engine in `SidecarCoordinator` (`[COLUMNAR_REPLICA, VECTOR_INDEX, TEXT_INDEX, GRAPH_INDEX, SPATIAL_INDEX]`), with typed hot-path accessor `spatial_index_manager()`.
  - `SpatialIndexManagerConfig`: `delta_merge_threshold = 4096`, `compaction_dirty_ratio_threshold = 0.20`.
  - Online prebuild (`PrebuildIndexSnapshotToDir`): streams committed table snapshot at `snapshot_ts` via `StorageAccess::ScanRange` + `SnapshotToastResolver(storage, snapshot_ts)`, extracts 40B `RSG1` headers (handling `TOAST`ed polygons cleanly), builds `SpatialSegment`, enforces `RootMemoryPool::SPATIAL_INDEX` sub-cap (LRU-evicting clean cold spatial indexes before returning `53200 OUT_OF_MEMORY`), writes `tree_1.rtree` + atomic `manifest.bin`.
  - Activation (`ActivatePrebuiltIndex`), `OnDdlOpsCommitted` (handling `CREATE`, `DROP INDEX`, `DROP TABLE`, `TRUNCATE`, `ALTER TABLE` rewrite/column-drop), `SidecarResidency` cold reload, `FlushAll`, `CompactEligible`, `MinDurableAppliedTs`, `RecoverOnOpen` (Zero-WAL recovery with Dekker fence `ChangeStream` subscription BEFORE sampling `recovered_ts`), and `GetTelemetryRows`.

---

## 4. Verification Strategy & What Is Left to the Builder

- **Unit Tests**:
  - `tests/unit/str_tree_test.cpp` (`rocksql_storage_txn_tests`): `StrTree::Build` (0, 1, 16, 10,000 items, identical-center tie-breaking), `QueryBBox` exact parity vs brute force across random rectangles/points, `StrTreeKnnCursor` exact non-decreasing distance order + `PeekMinDistSq` vs brute force, and `FromRawBuffers` corruption rejection (OOB `child_offset`, non-monotonic counts, non-finite BBox).
  - `tests/unit/spatial_index_test.cpp` (`rocksql_execution_tests`): `SpatialSegment` binary save/load + `XXH3-64` bit-flip corruption detection, `SpatialDeltaStore` MVCC version chains (`PUT` / `EMPTY_VAL` / `NULL_VAL` / `DELETE_ROW`), `uniform_srid` & `has_empty_rows` transitions, `SpatialIndex` off-lock compaction preserving newer concurrent deltas and older MVCC snapshots.
  - `tests/unit/catalog_index_test.cpp` / `virtual_catalog_test.cpp` / `logging_cli_test.cpp`: `USING gist` & `USING rtree` alias DDL binding, `pg_am` OID `783`, `pg_get_indexdef`, `catalog.proto` round-trip, `MemoryPoolKind::SPATIAL_INDEX`, new GUCs & CLI flag, `pg_catalog.rocksql_spatial_indexes`.
- **Integration Tests**:
  - `tests/integration/spatial_index_lifecycle_test.cpp` (`rocksql_integration_tests`): online non-blocking `CREATE INDEX ... USING gist` and `USING rtree` (including over `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED` and over >16 KB `TOAST`ed polygons), concurrent OLTP `INSERT`/`UPDATE`/`DELETE` + `ChangeStream` sync catch-up, `SpatialIndex::SnapshotForSearch` parity against RocksDB rows, `RootMemoryPool::SPATIAL_INDEX` LRU eviction + single-flight cold reload, `VACUUM` compaction, `TRUNCATE` / `ALTER TABLE` / `DROP INDEX` / `DROP TABLE` + `DeferredDropQueue` physical directory cleanup, and Zero-WAL restart / simulated crash recovery (deleting/truncating `.rtree` or leaving `.tmp` orphans).
- **Left to the Builder**:
  - Internal helper splits inside `spatial_index_manager.cpp` (keep every TU comfortably `< 2,000` LOC).
  - Exact `SpatialIndexManager` delta-replay batching and cooperative yield cadence (`kYieldEveryRows = 1024`).
