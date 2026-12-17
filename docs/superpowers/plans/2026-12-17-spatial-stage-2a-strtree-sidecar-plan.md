# Spatial Stage 2A: Reusable Flat STR-Tree Kernel & Sidecar Spatial Index Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver RockSQL's reusable flat-array STR-Tree kernel (`src/common/types/str_tree.{hpp,cpp}`), `USING gist` (alias `rtree`, OID `783`) catalog/DDL/MemoryPool/GUC/`pg_catalog` registration, and the complete asynchronous persistent `SidecarKind::SPATIAL_INDEX` engine (`src/spatial_index/`) with online non-blocking backfill, `TOAST` support, MVCC compaction, LRU eviction/reload, and Zero-WAL crash recovery.

**Architecture:** Place the pointer-free flat-array `StrTree` + Best-First `StrTreeKnnCursor` in `rocksql_common` so Stage 2A's persistent `.rtree` sidecar and Stage 3B's ephemeral `SPATIAL_JOIN` build side share one R-Tree kernel. Build `src/spatial_index/` in `rocksql_execution` (strictly isolated by `check_layer_deps.py` Rule 3k) mirroring `VectorIndex` / `GraphIndex`: single immutable `.rtree` segment (80B header with `empty_count`, `uniform_srid`, `extent_bbox` + `XXH3-64` trailer) + multi-version `SpatialDeltaStore` + `SidecarSyncDriver` + `SidecarResidency` + `SidecarCoordinator`.

**Tech Stack:** C++20, `xxHash` (`XXH3_64bits`), `ankerl::unordered_dense`, Protobuf (`catalog.proto`), `atomic_file`, `RootMemoryPool`, `SidecarEngine`, `SnapshotToastResolver`, GTest.

**Spec:** `docs/superpowers/specs/2026-12-17-spatial-stage-2a-strtree-sidecar-design.md`

---

## Global Constraints

- **Compile firewall (`python3 scripts/check_layer_deps.py` must pass with 0 errors and 0 SCCs):**
  - `src/spatial_index/` is added to `DOMAIN_MODULES`, `PARSER_FORBIDDEN_MODULES`, `BINDER_FORBIDDEN_MODULES`, `UNIT_TARGET_RULES`, `COLUMNAR_FORBIDDEN_MODS` / Rule 3c, Rule 3d/3e/3j mutual sidecar isolation, Rule 3h (`sidecar_helper_forbidden_mods`), and new **Rule 3k** isolating `src/spatial_index/` from `columnar/`, `vector_index/`, `text_index/`, `graph_index/`, `parser/`, `binder/`, `function/`, `optimizer/`, `execution/`, `ddl/`, `server/`, `storage/rocks_engine.hpp`, `*.pb.h`, `<rocksdb/...>`, `<google/protobuf/...>`, `<asio/...>`, and `<geos_c.h>`.
  - `SpatialIndexSpec` lives strictly in `src/catalog/index_am.hpp` (Rule 3f), never in `catalog_types.hpp`.
  - Zero `dynamic_cast<...>`, zero new `thread_local`, zero `phase*` test filenames, zero `src/` warnings under `-Wall -Wextra -Wpedantic`, all touched `.cpp` TUs `<= 2,500` LOC (do not expand `catalog_codec.cpp` unnecessarily).
- **Locked binary & catalog contracts:**
  - `sizeof(StrTreeNode) == 40`, `sizeof(StrTreeItem) == 40`, `node_capacity` default `16`, valid range `[4, 64]`.
  - `SidecarKind::SPATIAL_INDEX = 4`, `kSidecarKindCount = 5`, `IndexAccessMethod::GIST = 6`, `kIndexAmOidGist = 783`, `sql_name = "gist"`, alias `"rtree"`.
  - `catalog.proto`: `INDEX_ACCESS_METHOD_GIST = 6`, `SpatialIndexSpecPb` (`opclass=1, node_capacity=2, artifact_id=3`), `IndexCatalogEntryPb::spatial_spec = 19`, `DeferredDropEntryPb::spatial_artifact_ids = 8`.
  - `MemoryPoolKind::SPATIAL_INDEX = 11` (slot 3 in `RootMemoryPool`, `pool_name = "spatial_index"`), CLI `--spatial-index-memory-limit` / `ROCKSQL_SPATIAL_INDEX_MEMORY_LIMIT`.
  - `spatial.enable_indexscan` lives inside `OptimizerToggles` (invalidating Generic Plans); `spatial.catchup_timeout_ms` (`200`, `[0, 60000]`) and `spatial.knn_batch_size` (`64`, `[1, 4096]`) live in `SessionGucs` + `ExecContext::QueryConfig`.
  - `.rtree` header = 80 bytes (`"RSRT"`, `version=1`, `empty_count`, `uniform_srid`, `extent_bbox`, `pk_blob_bytes`), trailer = 16 bytes (`XXH3-64` + `"RSRT"`).
- **Code style:** RockSQL C++20 style (`docs/development/conventions.md`) with logical blank lines and detailed comments; grouped semantic commits (never `phase*`).

## Review Focus

1. **Corrupted/crafted `.rtree` or `manifest.bin` files & `StrTree::FromRawBuffers` bounds**: Bit-flipped checksums, truncated files, OOB `child_offset + child_count`, cyclic/self-referential internal nodes, or non-monotonic `pk_offsets` must return clean errors (triggering rebuild on `RecoverOnOpen`) and NEVER cause OOB reads or infinite loops. (Pinned in Tasks 1, 3, 5)
2. **MVCC compaction vs. active `REPEATABLE READ` snapshots & pre-first-GC (`FullHistoryTsLow() == 0`)**: Background compaction clamps to `min(visible_ts(), txn_mgr_->OldestActiveReadTs())` so active snapshots NEVER get kicked to `SeqScan` (even when `FullHistoryTsLow() == 0`), whereas explicit `FlushAll()` (`VACUUM` / shutdown) advances to `visible_ts()` and bumps `min_visible_snapshot_ts_` so older snapshots observe `SnapshotForSearch() == false`. (Pinned in Tasks 3, 5)
3. **Exact `empty_count` & `uniform_srid` recovery after deleting dirty `EMPTY` / mixed-SRID rows + `VACUUM`**: Deleting the lone `POINT EMPTY` or `SRID=3857` outlier row and running `VACUUM` must trigger the RocksDB snapshot rebuild path and restore `empty_count == 0` / homogeneous `uniform_srid == 4326` (never permanently stuck!). (Pinned in Tasks 3, 5)
4. **Large `TOAST`ed (>16 KB) polygons during online backfill and `ChangeStream` sync**: Online `CREATE INDEX ... USING gist` and subsequent `INSERT`/`UPDATE` of >16 KB TOASTed polygons must resolve via `SnapshotToastResolver`, store ONLY 32B BBox + 4B SRID (~60 B/row, never the 16 KB WKB) in the sidecar, and handle GC history gaps via `RESYNC_REQUIRED` fallback. (Pinned in Tasks 3, 5)
5. **`spatial.enable_indexscan` Generic Plan invalidation & LRU eviction under tight `SPATIAL_INDEX` memory cap**: Toggling `SET spatial.enable_indexscan = off` must affect `OptimizerConfig` equality (plan cache key), and hitting `spatial_index_memory_budget_bytes` must evict clean cold indexes to `EVICTED` and transparently reload them via `SidecarResidency` on next access. (Pinned in Tasks 2, 4, 5)

---

## File Map

| Area | Files | Responsibility |
| :--- | :--- | :--- |
| STR-Tree Kernel | `src/common/types/str_tree.{hpp,cpp}` (new), `CMakeLists.txt` | Reusable flat-array STR-Tree (`Build`, `FromRawBuffers`, `QueryBBox`, `StrTreeKnnCursor`), `tests/unit/str_tree_test.cpp` |
| Catalog / DDL / Config / GUCs | `src/common/base/{index_enums.hpp,config.hpp}`, `src/catalog/{catalog_types.hpp,index_am.*,pg_catalog_virtual.hpp,pg_catalog/{static_tables,rocksql_telemetry_views}.cpp,proto/catalog.proto,catalog_codec.cpp}`, `src/binder/bind_ddl_index.cpp`, `src/runtime/memory_pool.*`, `src/optimizer/optimizer_context.hpp`, `src/execution/exec_context.hpp`, `src/server/{session_config.hpp,guc_registry.cpp,cli_config.cpp,session.cpp}`, `src/common/obs/engine_telemetry.hpp`, `scripts/check_layer_deps.py` | `SidecarKind::SPATIAL_INDEX`, `IndexAccessMethod::GIST` (`gist`/`rtree`, OID `783`), `SpatialIndexSpec`, Protobuf/DeferredDrop, `MemoryPoolKind::SPATIAL_INDEX`, GUCs, CLI flag, `rocksql_spatial_indexes` view, Rule 3k firewall |
| Spatial Sidecar Core | `src/spatial_index/{spatial_segment,spatial_delta_store,spatial_index}.{hpp,cpp}` (new), `CMakeLists.txt` | 80B `.rtree` codec + atomic `manifest.bin`, MVCC `SpatialDeltaStore`, `SpatialIndex` (`SnapshotForSearch`, `WaitForVisibleTs`, `ApplySingleEvent`, `CompactAndCheckpoint`), `tests/unit/spatial_index_test.cpp` |
| Manager & Lifecycle Wiring | `src/spatial_index/spatial_index_manager.{hpp,cpp}` (new), `src/ddl/{ddl_context.hpp,ddl_executor.cpp}`, `src/server/{sidecar_coordinator.*,database.*,session_utility.cpp,session.cpp}` | `SpatialIndexManager` (`SidecarEngine`, online prebuild, `SidecarResidency`, Zero-WAL recovery, telemetry), `SidecarCoordinator` 5th engine, `ExecuteOnlineSidecarCreateIndex`, `Database` wiring |
| Integration Tests | `tests/integration/spatial_index_lifecycle_test.cpp` (new), `CMakeLists.txt` | Online backfill (`GENERATED STORED` + `TOAST`), concurrent OLTP sync, MVCC compaction vs `VACUUM`, LRU eviction/reload, DDL/DeferredDrop cleanup, Zero-WAL crash recovery |

---

### Task 1: Reusable Flat-Array STR-Tree Kernel (`src/common/types/str_tree.{hpp,cpp}`)

**Files:**
- Create: `src/common/types/str_tree.hpp`, `src/common/types/str_tree.cpp`, `tests/unit/str_tree_test.cpp`
- Modify: `CMakeLists.txt:137-160,642-685`

**Interfaces:**
- Consumes: `BBox2D`, `BBoxOverlaps`, `BBoxMinDistSq` (`src/common/types/geometry_types.hpp`), `Status`/`Result<T>` (`src/common/base/status.hpp`).
- Produces (`namespace rocksql`):
  - `kDefaultStrTreeNodeCapacity = 16`, `kMinStrTreeNodeCapacity = 4`, `kMaxStrTreeNodeCapacity = 64`, `kStrTreeEmptyRoot = UINT32_MAX`, `kStrTreeLeafFlag = 1u << 31`, `kStrTreeCountMask = ~kStrTreeLeafFlag`.
  - `struct StrTreeNode` (40B: `BBox2D bbox`, `uint32_t child_offset`, `uint32_t child_count_and_leaf`, `is_leaf()`, `child_count()`; `static_assert(sizeof == 40)`).
  - `struct StrTreeItem` (40B: `BBox2D bbox`, `uint64_t payload_id`; `static_assert(sizeof == 40)`).
  - `class StrTree`:
    - `static Result<StrTree> Build(std::vector<StrTreeItem> items, uint16_t node_capacity = kDefaultStrTreeNodeCapacity);`
    - `static Result<StrTree> FromRawBuffers(uint16_t node_capacity, std::vector<StrTreeNode> nodes, std::vector<StrTreeItem> items);`
    - `empty()`, `item_count()`, `node_count()`, `node_capacity()`, `root_index()`, `extent_bbox()`, `nodes()`, `items()`, `EstimatedMemoryBytes()`.
    - `template <typename EmitFn> void QueryBBox(const BBox2D& query_bbox, EmitFn&& emit_payload_id, uint64_t* nodes_visited = nullptr) const;` (supports both `void(uint64_t)` and early-stopping `bool(uint64_t)` callbacks).
  - `class StrTreeKnnCursor`:
    - `StrTreeKnnCursor(const StrTree* tree, BBox2D query_bbox);`
    - `bool Next(uint64_t* out_payload_id, double* out_min_dist_sq, uint64_t* nodes_visited = nullptr);`
    - `bool PeekMinDistSq(double* out_min_dist_sq) const noexcept;`
    - `bool Empty() const noexcept;`

- [ ] **Step 1: Write failing unit tests in `tests/unit/str_tree_test.cpp`**
  - Register `src/common/types/str_tree.cpp` in `rocksql_common` and `tests/unit/str_tree_test.cpp` in `rocksql_storage_txn_tests`.
  - Assert:
    - `static_assert(sizeof(StrTreeNode) == 40)` and `static_assert(sizeof(StrTreeItem) == 40)`.
    - `Build` on `0`, `1`, `16`, `17`, `1,000`, and `10,000` items (points + overlapping rectangles + identical-center duplicates); verify determinism across repeated builds and rejection of invalid `node_capacity` (`3`, `65`) or NaN/inverted `BBox2D` (`22023`).
    - `QueryBBox` exact parity vs brute force across 100 random query rectangles, point queries, disjoint queries, and early-stop `bool` callback.
    - `StrTreeKnnCursor`: verify `Next()` yields all items in strictly non-decreasing `BBoxMinDistSq(Q, item.bbox)` order matching brute-force sort for both point queries and polygon BBox queries; verify `PeekMinDistSq()` never exceeds the next yielded `out_min_dist_sq`; verify empty tree cursor returns `false`.
    - **Review Focus #1**: `FromRawBuffers` rejects OOB `child_offset + child_count`, self-referencing/forward internal child index (prevents cycles since children always have strictly smaller index than parent!), zero-count non-empty node, and non-finite/inverted MBRs.

- [ ] **Step 2: Run build to verify failure**
  - Run: `cmake --build build --target rocksql_storage_txn_tests -j`
  - Expected: FAIL (`str_tree.hpp` missing).

- [ ] **Step 3: Implement `src/common/types/str_tree.{hpp,cpp}`**
  - Bottom-up Leutenegger STR packing: sort each level's items/nodes contiguously in `items_`/`nodes_` so every internal node's children occupy `[child_offset, child_offset + child_count)` strictly below the parent's index (guaranteeing an acyclic DAG validated in O(N) by `FromRawBuffers`: for internal node at index `i`, require `child_offset + child_count <= i`!).
  - Iterative DFS in `QueryBBox` (64-slot stack buffer + overflow vector) and `std::priority_queue` min-heap in `StrTreeKnnCursor`.

- [ ] **Step 4: Run tests and firewall check**
  - Run: `cmake --build build --target rocksql_storage_txn_tests -j && ctest --test-dir build --output-on-failure -R StrTreeTest && python3 scripts/check_layer_deps.py`
  - Expected: All `StrTreeTest.*` PASS, 0 warnings in `src/`, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/common/types/str_tree.* tests/unit/str_tree_test.cpp`
  - `git commit -m "feat(spatial): add reusable flat-array STR-Tree kernel with BBox and incremental KNN cursor"`

---

### Task 2: Catalog AM (`USING gist` / `rtree`), Protobuf, `MemoryPool`, GUCs, Telemetry View & Firewall Rules

**Files:**
- Modify:
  - `src/common/base/index_enums.hpp:36-71,114-155`
  - `src/common/base/config.hpp:50-65,425-440`
  - `src/catalog/catalog_types.hpp:400-440`, `src/catalog/index_am.hpp:220-325`, `src/catalog/index_am.cpp:1-419`
  - `src/catalog/pg_catalog_virtual.hpp:60-72`, `src/catalog/pg_catalog/static_tables.cpp:30-45`
  - `src/catalog/proto/catalog.proto:185-295,555-566`, `src/catalog/catalog_codec.cpp:518-642,1022-1242,2239-2344`
  - `src/binder/bind_ddl_index.cpp:42-686`
  - `src/runtime/memory_pool.hpp:68-82,168-238,305-318,406-450`, `src/runtime/memory_pool.cpp:35-65,208-248,405-510,877-898`
  - `src/optimizer/optimizer_context.hpp:118-138`
  - `src/server/session_config.hpp:74-118`, `src/server/guc_registry.cpp:670-680,1510-1525`, `src/server/cli_config.cpp:375-395,555-570`, `src/server/session.cpp:275-295`
  - `src/execution/exec_context.hpp:40-52,110-128,168-185`
  - `src/common/obs/engine_telemetry.hpp:170-260`, `src/catalog/pg_catalog/rocksql_telemetry_views.cpp:595-605,1120-1135,1365-1390`
  - `scripts/check_layer_deps.py` (`DOMAIN_MODULES`, `PARSER_FORBIDDEN_MODULES`, `BINDER_FORBIDDEN_MODULES`, `UNIT_TARGET_RULES`, `COLUMNAR_FORBIDDEN_MODS` / Rule 3c, Rule 3d/3e/3j, Rule 3h, new Rule 3k)
- Test: extend `tests/unit/index_am_test.cpp`, `tests/unit/catalog_index_test.cpp`, `tests/unit/virtual_catalog_test.cpp`, `tests/unit/memory_pool_test.cpp`, `tests/unit/logging_cli_test.cpp` (and `tests/unit/dml_index_parser_binder_test.cpp` if appropriate)

**Interfaces:**
- Consumes: Task 1's `kDefaultStrTreeNodeCapacity` / `kMinStrTreeNodeCapacity` / `kMaxStrTreeNodeCapacity` (or mirror constants in `common/base/index_enums.hpp` to preserve Tier 1 zero-internal-include invariant!). **NOTE:** `src/common/base/index_enums.hpp` is Tier 1 (C++ stdlib ONLY, zero internal includes!) — put `kDefaultSpatialNodeCapacity = 16`, `kMinSpatialNodeCapacity = 4`, `kMaxSpatialNodeCapacity = 64` in `index_enums.hpp` (or keep `str_tree.hpp` referencing them)!
- Produces:
  - `SidecarKind::SPATIAL_INDEX = 4`, `kSidecarKindCount = 5`, `kSecondaryIndexSidecarKinds[4]`, `IndexAccessMethod::GIST = 6`, `SpatialOpClassKind::GIST_GEOMETRY_OPS_2D = 0`, `SpatialOpClassName`.
  - `SpatialIndexSpec` in `src/catalog/index_am.hpp`, `kIndexAmOidGist = 783`, `ParseIndexAccessMethod("gist" | "rtree") -> GIST`, `IndexCatalogEntry::IsGist()`.
  - `catalog.proto` `INDEX_ACCESS_METHOD_GIST = 6`, `SpatialIndexSpecPb`, `IndexCatalogEntryPb::spatial_spec = 19`, `DeferredDropEntryPb::spatial_artifact_ids = 8`.
  - `MemoryPoolKind::SPATIAL_INDEX = 11` (`pool_name = "spatial_index"`), `RootMemoryPool::{SetSpatialIndexMemoryBudget, SpatialIndexLimitBytes, ReserveSpatialIndex, ReleaseSpatialIndex, SpatialIndexBytes}`, `DbConfig::spatial_index_memory_budget_bytes`, CLI `--spatial-index-memory-limit` / `ROCKSQL_SPATIAL_INDEX_MEMORY_LIMIT`.
  - `OptimizerToggles::enable_spatial_indexscan = true` (`spatial.enable_indexscan`), `SessionGucs` + `ExecContext::QueryConfig` fields `spatial_catchup_timeout_ms` (`200`) and `spatial_knn_batch_size` (`64`), `EngineServices::spatial_index_manager` (forward-declared `SpatialIndexManager*`).
  - `SpatialIndexTelemetryRow`, `EngineTelemetryProvider::GetSpatialIndexStats()` (default empty vector), and `pg_catalog.rocksql_spatial_indexes` virtual view.

- [ ] **Step 1: Add failing unit tests for `GIST` AM, Catalog proto, `MemoryPoolKind::SPATIAL_INDEX`, GUCs & CLI, and `pg_catalog.rocksql_spatial_indexes`**
  - Verify `ParseIndexAccessMethod("gist") == GIST`, `ParseIndexAccessMethod("RTREE") == GIST`, `GetIndexAmDescriptor(GIST).pg_am_oid == 783`, `pg_get_indexdef` formatting (default vs non-default `node_capacity = 32`).
  - Verify `BindCreateIndex` accepts `USING gist (geom)`, `USING rtree (geom gist_geometry_ops_2d) WITH (node_capacity = 32)` on `GEOMETRY` and rejects non-`GEOMETRY` (`42804`), `UNIQUE`, `DESC`, expression keys, partial `WHERE` (`0A000`), bad opclass (`42704`), and `node_capacity = 3 / 65` (`22023`).
  - Verify `catalog.proto` serialization round-trip for `SpatialIndexSpec` & `DeferredDropEntry` (`spatial_artifact_ids`).
  - **Review Focus #5 (config/plan-cache part)**: Verify `RootMemoryPool` `SPATIAL_INDEX` tier reserve/release/cap (`SnapshotTiers()` has 10 rows including `"spatial_index"`), `OptimizerToggles::enable_spatial_indexscan` participates in `OptimizerConfig::operator==`, `spatial.*` GUCs parse/clamp/reset cleanly, `--spatial-index-memory-limit` parses cleanly, and `pg_catalog.rocksql_spatial_indexes` schema matches `SpatialIndexTelemetryRow`.

- [ ] **Step 2: Implement all Task 2 catalog, binder, memory pool, config, GUC, telemetry view, and `check_layer_deps.py` Rule 3k changes**
  - Update `SidecarCoordinator` `engines_` array size / initializer cleanly (passing `nullptr` placeholder in slot 4 until Task 4 wires `SpatialIndexManager` — `SidecarCoordinator` already skips `nullptr` entries safely!).
  - Update `EstimateRocksqlMemoryPoolsRows` (`9.0 -> 10.0`) and `GucRegistry` `d.reserve(54 -> 57)`.
  - Ensure `catalog_codec.cpp` changes stay compact and clean.

- [ ] **Step 3: Build full workspace and run unit tests + firewall check**
  - Run: `cmake --build build -j && ctest --test-dir build --output-on-failure -R "IndexAmTest|CatalogIndexTest|VirtualCatalogTest|MemoryPoolTest|LoggingCliTest|DmlIndexParserBinderTest|OptimizerGucTest" && python3 scripts/check_layer_deps.py`
  - Expected: 0 warnings in `src/`, all tests PASS, `check_layer_deps.py` exits `0`.

- [ ] **Step 4: Commit**
  - `git add src/ scripts/check_layer_deps.py tests/unit/`
  - `git commit -m "feat(catalog): register USING gist spatial AM, MemoryPool tier, GUCs, and telemetry view"`

---

### Task 3: `.rtree` Segment Format, Multi-Version `SpatialDeltaStore`, & `SpatialIndex` Runtime (`src/spatial_index/`)

**Files:**
- Create:
  - `src/spatial_index/spatial_segment.hpp`, `src/spatial_index/spatial_segment.cpp`
  - `src/spatial_index/spatial_delta_store.hpp`, `src/spatial_index/spatial_delta_store.cpp`
  - `src/spatial_index/spatial_index.hpp`, `src/spatial_index/spatial_index.cpp`
  - `tests/unit/spatial_index_test.cpp`
- Modify: `CMakeLists.txt:360-385,700-730`

**Interfaces:**
- Consumes: Task 1's `StrTree` (`src/common/types/str_tree.hpp`), Stage 1A `geometry_codec::ReadHeader`, `atomic_file.*`, `xxhash.h`, `SnapshotToastResolver` (`src/storage/toast_codec.hpp`), `RowCodec` / `TableRowCodec`, `RootMemoryPool::SPATIAL_INDEX`, `ChangeStream`.
- Produces (`src/spatial_index/`):
  - `CombineSridSummary(int32_t current, int32_t incoming) noexcept` (`0`, `>0`, or `-1` mixed).
  - `struct SpatialManifest { uint64_t applied_ts; uint64_t active_gen; uint64_t item_count; uint64_t empty_count; std::string tree_filename; };` + `WriteSpatialManifestAtomic(dir, manifest)` + `LoadSpatialManifest(dir)`.
  - `class SpatialSegment`:
    - `static Result<std::shared_ptr<SpatialSegment>> BuildFromEntries(uint16_t node_capacity, std::vector<SpatialSegmentEntry> entries, uint64_t empty_count, int32_t uniform_srid);`
    - `Status SaveToFile(const std::filesystem::path& path) const;` (80B header + flat `StrTree` + `pk_offsets` + `pk_bytes` + 16B `XXH3-64` trailer via `WriteFileAtomic`).
    - `static Result<std::shared_ptr<SpatialSegment>> LoadFromFile(const std::filesystem::path& path);`
    - Accessors: `tree()`, `GetPk(uint64_t payload_id)`, `item_count()`, `empty_count()`, `uniform_srid()`, `extent_bbox()`, `node_capacity()`, `EstimatedMemoryBytes()`.
  - `class SpatialDeltaStore`:
    - `enum class SpatialDeltaOp : uint8_t { PUT = 0, EMPTY_VAL = 1, NULL_VAL = 2, DELETE_ROW = 3 };`
    - `ApplyPut`, `ApplyEmpty`, `ApplyNull`, `ApplyDelete`, `CollectVisibleSnapshot(read_ts, ...)`, `SnapshotLatestUpTo(max_ts)`, `HasNonPutMutationUpTo(max_ts)`, `PruneAtOrBelow(cutoff_ts)`, `Clear()`, `KeyCount()`, `VersionCount()`, `EstimatedMemoryBytes()`.
  - `class SpatialIndex`:
    - `struct SpatialSearchSnapshot { std::shared_ptr<const SpatialSegment> segment; std::vector<SpatialDeltaLiveEntry> delta_entries; SpatialDeltaPkSet superseded_pks; bool has_empty_rows; int32_t snapshot_uniform_srid; BBox2D snapshot_extent_bbox; uint32_t indexed_col_idx; };`
    - `SnapshotForSearch(uint64_t read_ts, SpatialSearchSnapshot* out) const;` (returns `false` if not `READY` or `read_ts < min_visible_snapshot_ts_`).
    - `WaitForVisibleTs(target_ts, timeout_ms, activity, cancel_flag)`.
    - `ApplySingleEvent(const ChangeEvent& ev, const StorageAccess* storage)` + `AdvanceVisibleTs(uint64_t ts)`.
    - `NeedsExactRocksRebuildForCompaction(uint64_t compact_ts) const` (true iff `(segment_->empty_count() > 0 || segment_->uniform_srid() == -1)` and delta has mutations `<= compact_ts`).
    - `CompactAndCheckpoint(uint64_t compact_ts, bool advance_min_visible_snapshot, std::shared_ptr<SpatialSegment> prebuilt_exact_segment = nullptr)` (supports BOTH fast off-lock in-memory merge AND passing an exact RocksDB-rebuilt segment when `NeedsExactRocksRebuildForCompaction` was true!).
    - Residency hooks (`EvictIfClean`, `BeginReload`, `FinishReload`, `MarkResyncing`, `MarkDropping`, `TouchAccess`, `BuildTelemetryRow`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/spatial_index_test.cpp`**
  - Register `src/spatial_index/{spatial_segment,spatial_delta_store,spatial_index}.cpp` in `rocksql_execution` and `tests/unit/spatial_index_test.cpp` in `rocksql_execution_tests`.
  - Assert:
    - **Review Focus #1**: `SpatialSegment` save/load round-trip (empty, 1 item, 5,000 items, non-zero SRID, mixed SRID `-1`, `empty_count > 0`); single-bit flip in header/body/trailer -> checksum error; truncated file -> error; `manifest.bin` atomic write/load + corruption rejection.
    - `SpatialDeltaStore`: multi-version chains per PK across `PUT`/`EMPTY_VAL`/`NULL_VAL`/`DELETE_ROW`; older `read_ts` sees pre-update BBox & SRID; newer `read_ts` sees deletion/suppression; `PruneAtOrBelow(cutoff_ts)` keeps versions `> cutoff_ts`.
    - **Review Focus #2**: `SpatialIndex::CompactAndCheckpoint(compact_ts, /*advance_min_visible_snapshot=*/false)` with older active snapshot `read_ts == compact_ts` preserves exact pre-mutation visibility for `read_ts == compact_ts` AND newer concurrent delta versions `> compact_ts`; forced flush with `advance_min_visible_snapshot = true` bumps `min_visible_snapshot_ts_` so `read_ts < min_visible_snapshot_ts_` returns `false` from `SnapshotForSearch`.
    - **Review Focus #3**: `NeedsExactRocksRebuildForCompaction` returns `true` when base segment has `empty_count > 0` or `uniform_srid == -1` with delete/update mutations, and passing an exact rebuilt segment restores `empty_count == 0` and homogeneous `uniform_srid == 4326`; returns `false` on clean homogeneous tables (running pure in-memory compaction).
    - **Review Focus #4 (unit)**: `ApplySingleEvent` extracts 40B `RSG1` header from inline rows and from `TOAST`-externalized (>16 KB) polygons via mock/storage `ToastResolver` while storing only 32B BBox + 4B SRID in `delta_`.

- [ ] **Step 2: Run build to verify failure**
  - Run: `cmake --build build --target rocksql_execution_tests -j`
  - Expected: FAIL (missing `spatial_segment.hpp` / `spatial_index.hpp`).

- [ ] **Step 3: Implement `spatial_segment.{hpp,cpp}`, `spatial_delta_store.{hpp,cpp}`, and `spatial_index.{hpp,cpp}`**
  - Mirror `src/vector_index/{hnsw_format,vector_delta_store,vector_index}.{hpp,cpp}` locking and `RootMemoryPool::SPATIAL_INDEX` tracking invariants strictly (always update `RootMemoryPool` accounting cleanly on segment swap, eviction, reload, and `~SpatialIndex()`).

- [ ] **Step 4: Run tests and firewall check**
  - Run: `cmake --build build --target rocksql_execution_tests -j && ctest --test-dir build --output-on-failure -R "SpatialIndexTest|StrTreeTest" && python3 scripts/check_layer_deps.py`
  - Expected: All PASS, 0 warnings in `src/`, `check_layer_deps.py` exits `0` (Rule 3k enforced!).

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/spatial_index/spatial_{segment,delta_store,index}.* tests/unit/spatial_index_test.cpp`
  - `git commit -m "feat(spatial): add .rtree segment format, MVCC SpatialDeltaStore, and SpatialIndex runtime"`

---

### Task 4: `SpatialIndexManager`, `SidecarCoordinator`, Online DDL Backfill, & `Database` Wiring

**Files:**
- Create: `src/spatial_index/spatial_index_manager.hpp`, `src/spatial_index/spatial_index_manager.cpp`
- Modify:
  - `CMakeLists.txt:360-385` (add `spatial_index_manager.cpp` to `rocksql_execution`)
  - `src/ddl/ddl_context.hpp:135-155`, `src/ddl/ddl_executor.cpp:525-545`
  - `src/server/sidecar_coordinator.hpp:40-140`, `src/server/sidecar_coordinator.cpp:10-300`
  - `src/server/database.hpp:165-178`, `src/server/database.cpp:70-90,485-540,775-805,910-935`
  - `src/server/session_utility.cpp:145-165`, `src/server/session.cpp:225-245`

**Interfaces:**
- Consumes: Task 3's `SpatialSegment`/`SpatialDeltaStore`/`SpatialIndex`, `SidecarEngine`, `SidecarSyncDriver`, `SidecarResidency`, `ExecuteOnlineSidecarCreateIndex`, `TxnManager::OldestActiveReadTs()`, `SnapshotToastResolver`, `DeferredDropQueue`.
- Produces:
  - `class SpatialIndexManager final : public SidecarEngine`:
    - `kind() == SidecarKind::SPATIAL_INDEX`, `SpatialRootDir()` (`<data_dir>/spatial_index`), `ArtifactDirPath(artifact_id)` (`si_<artifact_id>`).
    - `RecoverOnOpen()` (cleans orphan `si_*` & `.tmp*`, subscribes `ChangeStream` BEFORE sampling `recovered_ts`, loads/verifies `manifest.bin` + `.rtree`, replays `(applied_ts, recovered_ts]` via `ForEachRawDataDeltaInRange` + `SnapshotToastResolver` or rebuilds from live RocksDB snapshot on missing/corrupt/GC-gap).
    - `PrebuildIndexSnapshotToDir(table, index_entry, snapshot_ts, cancel_check)` (streams committed snapshot with `SnapshotToastResolver`, enforces `RootMemoryPool::SPATIAL_INDEX` sub-cap with LRU eviction of clean cold indexes before `53200 OUT_OF_MEMORY`, writes `tree_1.rtree` + atomic `manifest.bin`).
    - `ActivatePrebuiltIndex(table, index_entry, pre_backfill_sub, backfill_read_ts, commit_ts)`.
    - `GetIndex(uint32_t index_id)`, `EnsureResident(index_id, ...)` (single-flight cold reload via `SidecarResidency`), `OnDdlOpsCommitted`, `FlushAll`, `CompactEligible` (clamping `compact_ts = std::min(visible_ts, txn_mgr_->OldestActiveReadTs())`, invoking `BuildSegmentFromRocksSnapshot` when `NeedsExactRocksRebuildForCompaction` is true!), `MinDurableAppliedTs`, `ReclaimRetiredArtifact`, `GetTelemetryRows`.
  - Wired into `SidecarCoordinator` (5th engine + `spatial_index_manager()`), `Database` (`spatial_index_manager()`, `FlushSpatialIndexes()`, `GetSpatialIndexStats()`, `SetSpatialIndexMemoryBudget`), `DdlExecutor` (`IndexAccessMethod::GIST` -> `ExecuteOnlineSidecarCreateIndex`), and `Session`.

- [ ] **Step 1: Implement `src/spatial_index/spatial_index_manager.{hpp,cpp}`**
  - Mirror `src/vector_index/vector_index_manager.{hpp,cpp}` structure cleanly (keep TU well under 2,000 LOC, reusing `SidecarSyncDriver` and `SidecarResidency`).
  - Share one `BuildSegmentFromRocksSnapshot(table, index_entry, snapshot_ts, cancel_check)` helper across `PrebuildIndexSnapshotToDir`, `RecoverOnOpen`, `RESYNC_REQUIRED` rebuild, and exact `CompactAndCheckpoint` rebuild!
  - Cooperative yield (`kYieldEveryRows = 1024`) + `cancel_check()` in snapshot scan loops.

- [ ] **Step 2: Wire `SidecarCoordinator`, `DdlExecutor`, `Database`, `Session`, and `CMakeLists.txt`**
  - Register `spatial_index_manager_` as the 5th engine in `SidecarCoordinator` and handle `SidecarKind::SPATIAL_INDEX` in `ActivatePrebuiltBackfill`.
  - Wire `IndexAccessMethod::GIST` in `ddl_executor.cpp` via `ExecuteOnlineSidecarCreateIndex(SidecarKind::SPATIAL_INDEX, "gist", ...)`.
  - Wire `SetSpatialIndexMemoryBudget`, `GetSpatialIndexStats()`, `FlushSpatialIndexes()`, and `spatial_index_manager()` in `database.{hpp,cpp}` and `session*.cpp`.

- [ ] **Step 3: Build full workspace and run existing + sidecar tests + firewall check**
  - Run: `cmake --build build -j && ctest --test-dir build --output-on-failure -R "SpatialIndexTest|Sidecar|VectorSql|GraphIndex|VirtualCatalog|MemoryPool" && python3 scripts/check_layer_deps.py`
  - Expected: 0 warnings in `src/`, all PASS, `check_layer_deps.py` exits `0`.

- [ ] **Step 4: Commit**
  - `git add CMakeLists.txt src/spatial_index/spatial_index_manager.* src/ddl/ src/server/`
  - `git commit -m "feat(spatial): add SpatialIndexManager sidecar engine and wire online DDL backfill"`

---

### Task 5: End-to-End Spatial Sidecar Lifecycle, `TOAST`, Residency, Compaction & Zero-WAL Recovery Integration Suite

**Files:**
- Create: `tests/integration/spatial_index_lifecycle_test.cpp`
- Modify: `CMakeLists.txt:881-978` (register in `rocksql_integration_tests`)

**Interfaces:**
- Consumes: All Stage 2A components from Tasks 1–4.
- Produces: Complete end-to-end integration verification of Stage 2A's sidecar engine, DDL, memory governance, and crash recovery.

- [ ] **Step 1: Write `tests/integration/spatial_index_lifecycle_test.cpp`**
  - Cover all 6 integration scenarios:
    1. **DDL, `USING gist` & `USING rtree`, `GENERATED STORED`, & `pg_catalog`**: `CREATE INDEX ... USING gist (geom)`, `USING rtree (geom gist_geometry_ops_2d) WITH (node_capacity = 8)`, `USING gist` over `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED`, explicit-txn `BEGIN; CREATE INDEX ... USING gist; -> 25001` rejection, `pg_am` (OID `783`), `pg_get_indexdef`, `pg_class.reloptions`, `pg_catalog.rocksql_spatial_indexes`, and `pg_catalog.rocksql_memory_pools` (`"spatial_index"` row).
    2. **Online Backfill & Concurrent `TOAST`ed Polygons (Review Focus #4)**: Pre-populate mixed points, `EMPTY`, `NULL`, and >16 KB `TOAST`ed 1,050-vertex polygons -> `CREATE INDEX ... USING gist` -> execute further `INSERT`/`UPDATE`/`DELETE` of >16 KB TOASTed polygons -> wait for catch-up -> inspect `SpatialIndex::SnapshotForSearch(read_ts)` directly verifying exact `item_count`, `empty_count`, `uniform_srid`, `extent_bbox`, `QueryBBox`, and `StrTreeKnnCursor` hits match RocksDB ground truth while `index_bytes` stays ~60–150 B/row (nowhere near 16 KB/row!).
    3. **MVCC Background Compaction vs. `VACUUM` (`FlushAll()`) & Exact Recovery (Review Focus #2 & #3)**:
       - Hold an open `REPEATABLE READ` snapshot while mutating rows and triggering background compaction: verify `SnapshotForSearch(rr_read_ts)` STILL returns `true` with exact pre-mutation entries (never kicked to `SeqScan`!).
       - Insert an outlier `SRID=3857` row and a `POINT EMPTY` row -> confirm `snapshot_uniform_srid == -1` and `has_empty_rows == true` -> `DELETE` both outlier rows and run `VACUUM` -> confirm `VACUUM` triggers exact RocksDB rebuild restoring `uniform_srid == 4326` and `has_empty_rows == false`, and any older pre-`VACUUM` snapshot cleanly gets `SnapshotForSearch == false`.
    4. **Memory Governance, LRU Eviction & Single-Flight Cold Reload (Review Focus #5)**: Configure tight `spatial_index_memory_budget_bytes`, create 2 spatial indexes so the older clean cold index evicts to `EVICTED` (`rocksql_spatial_indexes.state = 'EVICTED'`), then invoke `EnsureResident` / reload and verify `state = 'READY'`, `reload_count >= 1`, and intact `StrTree` contents; also verify `SET spatial.enable_indexscan = off` / `spatial.catchup_timeout_ms` / `spatial.knn_batch_size` round-trip.
    5. **DDL Rotations & `DeferredDropQueue` Physical Reclamation**: `TRUNCATE TABLE`, `ALTER TABLE ADD/DROP COLUMN`, `DROP INDEX`, `DROP TABLE`, followed by GC / `VACUUM` -> confirm retired `si_<old_artifact_id>` directories are physically removed from `<data_dir>/spatial_index/`.
    6. **Zero-WAL Restart & Simulated Crash Recovery (Review Focus #1)**: Clean close + reopen (`applied_ts` preserved, tail deltas replayed); plant a stray `.tmp` file + orphan `si_99999` directory + bit-flip/truncate `tree_<gen>.rtree` -> reopen -> confirm `RecoverOnOpen()` cleans orphans, detects checksum corruption, transparently rebuilds from RocksDB snapshot, and passes `SnapshotForSearch` parity!

- [ ] **Step 2: Run full verification matrix**
  - Build full workspace: `cmake --build build -j` (0 compiler warnings in `src/`).
  - Run spatial & sidecar suites: `ctest --test-dir build --output-on-failure -R "StrTree|SpatialIndex|Geometry|Sidecar|MemoryPool|VirtualCatalog|CatalogIndex|IndexAm|LoggingCli"`
  - Run full non-e2e CTest suite: `ctest --test-dir build --output-on-failure -LE e2e -j4` (plus 4 socket `AsioServerTest` cases).
  - Run compile firewall: `python3 scripts/check_layer_deps.py` (must exit 0).

- [ ] **Step 3: Commit**
  - `git add CMakeLists.txt tests/integration/spatial_index_lifecycle_test.cpp`
  - `git commit -m "test(spatial): add Stage 2A spatial sidecar lifecycle, TOAST, residency, and recovery integration suite"`
