# Native Graph Catalog, DDL, `GraphIndexManager` & Zero-WAL Crash Recovery Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire `src/graph_index/` end-to-end into RockSQL's Catalog, Protobuf persistence, online DDL (`CREATE INDEX ... USING graph`, `ALTER TABLE`, `TRUNCATE`, transactional `DROP INDEX`), `SidecarCoordinator` (`GraphIndexManager`), `RootMemoryPool::GRAPH_INDEX` LRU eviction & single-flight reload, `pg_catalog.rocksql_graph_indexes` telemetry, CLI/GUC governance, and real `SIGKILL` Zero-WAL crash recovery.

**Architecture:** Extends RockSQL's existing open-closed sidecar infrastructure with zero parallel mechanisms and actively reduces N-way boilerplate:
1. **Open-Closed Catalog & Zero N-Way Sidecar Loops**: `GraphIndexSpec` (`kIndexAmOidGraph = 603`) plugs into `IndexAmSpec` with two general-purpose virtual hooks (`ReferencesExtraColumnId`, `WithRenamedColumn`) so `ALTER TABLE DROP/RENAME COLUMN` automatically handle non-key payload columns (`weight_col_id`, `label_col_id`, future `INCLUDE` columns) with zero AM-specific casts; `catalog_ddl_table.cpp` and `txn_commit_barrier.cpp` replace hardcoded `VECTOR`/`TEXT` booleans with array-indexed loops over `SidecarKind`.
2. **Full Reuse of Stage 0 Shared Primitives**: `GraphIndex` embeds `SidecarResidencyGate` directly for epoch-guarded eviction, single-flight reload, anti-thrash backoff, and cooperative reload waits; `GraphIndexManager` implements `SidecarEngine`, reuses `SidecarSyncDriver`, `SelectLruEvictionVictims`, and `atomic_file::{SweepOrphanPrefixDirs, SweepTempFiles}`, and provides `BuildEphemeralSegmentAtSnapshot` for Stage 3's historical MVCC fallback.
3. **Zero-Lock Hot Path & Strict Lock Hierarchy**: `GraphIndex::PinReadView` clones immutable `std::shared_ptr` handles under a brief shared lock and executes all graph reads lock-free; no `GraphIndex` / `GraphIndexManager` mutex is ever held across disk I/O, `ForEachRawDataDeltaInRange`, `ScopedBlockingWait`, or `CooperativeScheduler::Schedule`.

**Tech Stack:** C++20, Protobuf (`catalog.proto`), RocksDB UDT via `StorageAccess`, `SidecarEngine` / `SidecarCoordinator` / `SidecarSyncDriver`, `SidecarResidencyGate` / `SelectLruEvictionVictims`, `atomic_file`, `RootMemoryPool::GRAPH_INDEX`, GoogleTest (`rocksql_frontend_opt_tests`, `rocksql_execution_tests`, `rocksql_engine_unit_tests`, `rocksql_integration_tests`).

**Spec:** [docs/superpowers/specs/2026-12-15-native-graph-csr-index-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-15-native-graph-csr-index-design.md)

## Global Constraints

- **Compile-firewall Rules 3f, 3g, 3j (`scripts/check_layer_deps.py`)**:
  - `src/catalog/catalog_types.hpp` MUST remain free of concrete `GraphIndexSpec` definitions or `std::optional<GraphIndexSpec>` fields (Rule 3f).
  - Zero retired triplicated sidecar symbols (Rule 3g).
  - `src/graph_index/` MUST maintain zero transitive includes from `columnar/`, `vector_index/`, `text_index/`, `execution/`, `optimizer/`, `parser/`, `binder/`, `ddl/`, `server/`, `storage/rocks_engine.hpp`, `<rocksdb/...>`, `<asio/...>`, or Protobuf headers (Rule 3j). Allowed deps: `common/`, `runtime/`, `storage/{storage_access,key_codec,row_codec}.hpp`, `txn/{change_stream,txn_manager}.hpp`, `catalog/`.
  - `0` module-level SCC cycles; `< 2,500` LOC per `.cpp` TU.
- **Online Autocommit `CREATE INDEX` & Transactional `DROP INDEX`**: `CREATE INDEX ... USING graph` runs through `ExecuteOnlineSidecarCreateIndex` under `SHARE_UPDATE_EXCLUSIVE` MDL and rejects explicit `BEGIN ...` transaction blocks with `SQLSTATE 25001` (matching `HNSW`/`BM25`/`TRIGRAM`). `DROP INDEX` remains fully transactional via `TxnDdlJournal` + `DeferredDropQueue`.
- **Lock hierarchy**: Never hold `GraphIndexManager::registry_mu_` or `GraphIndex::mu_` / `sync_mu_` across disk I/O, `StorageAccess::ForEachRawDataDeltaInRange`, `ScopedBlockingWait`, or `CooperativeScheduler::Schedule`.
- **Code style & hygiene**: Google C++20 (`format-check` clean), logical blank lines, detailed comments on concurrency/recovery invariants, descriptive conventional commits (no phase/stage numbers in commit messages or test names).

## Review Focus

1. **Multi-event `ChangeBatch` atomicity & `visible_ts` advancement**: `GraphIndex::ApplySingleEvent` MUST NOT advance `visible_ts_` mid-batch; `GraphIndexManager::SyncOneIndex` must call `AdvanceVisibleTs(batch_max_ts)` strictly AFTER every event in a committed transaction batch is applied, so `WaitForVisibleTs` readers never observe a half-applied multi-row commit (pinned in Task 3 & Task 6).
2. **O(1) `ALTER TABLE DROP COLUMN` slot-index shift & `RENAME COLUMN` metadata refresh**: Dropping an unrelated preceding column shifts `src_col_idx` / `dst_col_idx` / `weight_col_idx` / `label_col_idx` without rebuilding the sidecar; `GraphEdgeRowDecoder` resolves payload columns via immutable `col_id`s and `GraphIndex::RefreshTable` atomically updates cached slot indices + advances `visible_ts` past DDL `commit_ts` so subsequent queries never stall (pinned in Task 2, Task 3, & Task 6).
3. **Concurrent `DROP INDEX` during cold `EVICTED -> RELOADING` or `RESYNCING`**: Dropping a graph index while a background reload/resync is reading disk or replaying RocksDB deltas must never resurrect the index, leak `RootMemoryPool::GRAPH_INDEX` bytes, or leave behind an un-reclaimed `g_<artifact_id>/` directory (pinned in Task 4 & Task 6).
4. **Epoch-guarded LRU eviction race vs concurrent reload**: `TryReserveWithLruEviction` captures each victim's `SidecarResidencyGate::current_epoch()` before releasing `registry_mu_`, and `GraphIndex::TryEvictFromMemory(expected_epoch)` only evicts if the epoch still matches — preventing a stale eviction from clobbering a freshly reloaded sibling index (pinned in Task 3, Task 4, & Task 6).
5. **Real `SIGKILL` mid-write / mid-flush Zero-WAL recovery & corrupt-file fallback**: Killing the process mid-`VACUUM` flush and concurrent OLTP DML must leave zero `.tmp` or orphaned `g_*` directories after `Database::Open()`, replay strictly `commit_ts > durable_applied_ts` deltas via `ForEachRawDataDeltaInRange`, and cleanly rebuild from live snapshot if `manifest.bin` or `seg_<gen>.graph` is missing or corrupted (pinned in Task 4 & Task 6).

---

## File Map

| File | Responsibility |
| :--- | :--- |
| `src/common/base/index_enums.hpp` (Modify) | `SidecarKind::GRAPH_INDEX = 3`, `IndexAccessMethod::GRAPH = 4`, `kSidecarKindCount` / secondary-index kind table |
| `src/common/base/config.hpp` (Modify) | Default/bound constants for `graph.sync_wait_timeout_ms`, `graph.max_hops`, `graph.max_visited_nodes` |
| `src/common/obs/engine_telemetry.hpp` (Modify) | `GraphIndexTelemetryRow` (21 columns) & `EngineTelemetryProvider::GetGraphIndexStats()` |
| `src/catalog/catalog_types.hpp` (Modify) | `IndexAmSpec::{ReferencesExtraColumnId, WithRenamedColumn}` defaults, `IndexCatalogEntry::IsGraph()` |
| `src/catalog/index_am.{hpp,cpp}` (Modify) | `kIndexAmOidGraph = 603`, `GraphIndexSpec`, `kIndexAmDescriptors[4]` + `pg_get_indexdef` / `reloptions` formatters |
| `src/catalog/proto/catalog.proto` & `src/catalog/catalog_codec.cpp` (Modify) | `INDEX_ACCESS_METHOD_GRAPH = 4`, `GraphIndexSpecPb` (field `14`), `DeferredDropEntryPb::graph_artifact_ids = 7` |
| `src/catalog/catalog_ddl_table.cpp` & `src/txn/txn_commit_barrier.cpp` (Modify) | Array-indexed `SidecarKind` loops eliminating per-kind `VECTOR`/`TEXT`/`GRAPH` boolean duplication |
| `src/catalog/pg_catalog/rocksql_telemetry_views.cpp` (Modify) | Register `pg_catalog.rocksql_graph_indexes` (21 cols); update `EstimateRocksqlMemoryPoolsRows` to `9.0` |
| `src/binder/bind_ddl_index.cpp` (Modify) | Bind `USING graph (src_col, dst_col) WITH (directed, weight_col, label_col)` with full validation |
| `src/ddl/alter_table_columns.cpp` & `src/ddl/alter_table_executor.cpp` (Modify) | `DROP COLUMN` (`ReferencesExtraColumnId`), O(1) `RENAME COLUMN` (`WithRenamedColumn`), `ALTER COLUMN TYPE` graph validation |
| `src/execution/exec_context.hpp` & `src/ddl/ddl_context.hpp` (Modify) | Add `GraphIndexManager* graph_index_manager = nullptr;` to `ExecContext::Services` |
| `src/ddl/ddl_executor.cpp` (Modify) | Route `IndexAccessMethod::GRAPH` through `ExecuteOnlineSidecarCreateIndex` |
| `src/graph_index/graph_index.{hpp,cpp}` (Create) | `GraphEdgeRowDecoder` + per-index runtime `GraphIndex` (embedding `SidecarResidencyGate`, `GraphSegment`, `GraphDeltaStore`, `RootMemoryPool::GRAPH_INDEX`) |
| `src/graph_index/graph_index_manager.{hpp,cpp}` (Create) | `GraphIndexManager` (`SidecarEngine`, `SidecarSyncDriver`, LRU eviction, prebuild/activate, Zero-WAL recovery, ephemeral snapshot builder) |
| `src/server/sidecar_coordinator.{hpp,cpp}` (Modify) | Own `GraphIndexManager`, expand `engines_` to 4, handle `SidecarKind::GRAPH_INDEX` prebuilt activation |
| `src/server/database.{hpp,cpp}`, `src/server/session.cpp`, `src/server/session_utility.cpp` (Modify) | Expose `graph_index_manager()`, implement `GetGraphIndexStats()`, thread service pointer |
| `src/server/cli_config.cpp` (Modify) | `--graph-index-memory-limit` / `ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT` |
| `src/server/session_config.hpp` & `src/server/guc_registry.cpp` (Modify) | `graph.sync_wait_timeout_ms`, `graph.max_hops`, `graph.max_visited_nodes` GUCs |
| `CMakeLists.txt` (Modify) | Add `graph_index.cpp`, `graph_index_manager.cpp`, and `graph_index_lifecycle_integration_test.cpp` |
| `tests/unit/catalog_test.cpp`, `tests/unit/dml_index_parser_binder_test.cpp`, `tests/unit/graph_csr_test.cpp` (Modify) | Unit tests for catalog/protobuf, binder/DDL, and `GraphIndex` runtime |
| `tests/integration/graph_index_lifecycle_integration_test.cpp` (Create) & `tests/integration/sigkill_crash_recovery_test.cpp` (Modify) | End-to-end DDL, MVCC compaction, LRU eviction/reload, and real `SIGKILL` crash-recovery Scenario #8 |

---

### Task 1: Catalog AM (`GraphIndexSpec`), Protobuf Codec & Unified Sidecar DDL Loops

**Files:**
- Modify: `src/common/base/index_enums.hpp`
- Modify: `src/catalog/catalog_types.hpp`
- Modify: `src/catalog/index_am.hpp` & `src/catalog/index_am.cpp`
- Modify: `src/catalog/proto/catalog.proto` & `src/catalog/catalog_codec.cpp`
- Modify: `src/catalog/catalog_ddl_table.cpp`
- Modify: `src/txn/txn_commit_barrier.cpp`
- Test: `tests/unit/catalog_test.cpp`

**Interfaces:**
- Consumes: `GraphNodeKeyKind` (`common/base/index_enums.hpp`), `IndexAmSpec` (`catalog/catalog_types.hpp`).
- Produces:
  - `SidecarKind::GRAPH_INDEX = 3` (`SidecarKindName` -> `"graph_index"`), `IndexAccessMethod::GRAPH = 4`, `inline constexpr size_t kSidecarKindCount = 4;`, `inline constexpr SidecarKind kSecondaryIndexSidecarKinds[3] = {SidecarKind::VECTOR_INDEX, SidecarKind::TEXT_INDEX, SidecarKind::GRAPH_INDEX};`.
  - `IndexAmSpec::ReferencesExtraColumnId(uint32_t col_id) const noexcept -> bool` (default `false`) and `IndexAmSpec::WithRenamedColumn(uint32_t col_id, std::string_view new_name) const -> std::shared_ptr<const IndexAmSpec>` (default `nullptr`).
  - `IndexCatalogEntry::IsGraph() const noexcept -> bool`.
  - `inline constexpr int64_t kIndexAmOidGraph = 603;`.
  - `struct GraphIndexSpec final : public IndexAmSpec`:
    - `GraphNodeKeyKind key_kind = GraphNodeKeyKind::INT64;`
    - `bool directed = true;`
    - `std::optional<uint32_t> weight_col_id;`
    - `std::optional<uint32_t> label_col_id;`
    - `std::string weight_col_name;`
    - `std::string label_col_name;`
    - Overrides `method()`, `Equals(...)`, `ReferencesExtraColumnId(...)`, and `WithRenamedColumn(...)`.
  - `kIndexAmDescriptors[4]` (`sql_name = "graph"`, `display_name = "graph"`, `pg_am_oid = 603`, `sidecar_kind = SidecarKind::GRAPH_INDEX`, `min_key_columns = 2`, `max_key_columns = 2`, `supports_with_options = true`, `format_with_clause`, `format_reloptions`).
  - `catalog.proto`: `INDEX_ACCESS_METHOD_GRAPH = 4`, `GraphIndexSpecPb` on `IndexCatalogEntryPb` field `14`, `repeated uint64 graph_artifact_ids = 7;` on `DeferredDropEntryPb`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/catalog_test.cpp`**

Add `CatalogTest.GraphIndexSpecDescriptorCodecAndExtraColHooks`:
- Verifies `ParseIndexAccessMethod("graph")` -> `IndexAccessMethod::GRAPH`, `GetIndexAmDescriptor(IndexAccessMethod::GRAPH)` (`pg_am_oid == 603`, `min_key_columns == 2`, `max_key_columns == 2`, `sidecar_kind == SidecarKind::GRAPH_INDEX`).
- Verifies `GraphIndexSpec::ReferencesExtraColumnId` matches `weight_col_id` / `label_col_id` (and not unrelated IDs), and `WithRenamedColumn` returns a cloned spec with updated `weight_col_name` / `label_col_name` (and `nullptr` for unrelated IDs).
- Verifies `format_with_clause` and `format_reloptions` formatting (`directed=true, weight_col='w', label_col='lbl'`, omitting absent optional clauses).
- Verifies `SerializeTableProto` / `DeserializeTableProto` round-trip of an `IndexCatalogEntry` with `GraphIndexSpec` (both with and without `weight_col_id`/`label_col_id`), plus `DeferredDropEntry` round-trip carrying `RetiredSidecarArtifact{SidecarKind::GRAPH_INDEX, 999}`.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build build --target rocksql_frontend_opt_tests -j`
Expected: FAIL (missing `GraphIndexSpec` / `IndexAccessMethod::GRAPH` / `SidecarKind::GRAPH_INDEX`).

- [ ] **Step 3: Implement Task 1 changes across `index_enums.hpp`, `catalog_types.hpp`, `index_am.{hpp,cpp}`, `catalog.proto`, `catalog_codec.cpp`, `catalog_ddl_table.cpp`, and `txn_commit_barrier.cpp`**

Implementation notes:
- In `catalog_ddl_table.cpp` (`DropTableInTxn`, `TruncateTableInTxn`, `StageTableMutationInTxn`) and `txn_commit_barrier.cpp`, replace duplicated `VECTOR`/`TEXT` boolean blocks with an array indexed by `static_cast<size_t>(SidecarKind)` (iterating `kSecondaryIndexSidecarKinds`) so `VECTOR_INDEX`, `TEXT_INDEX`, and `GRAPH_INDEX` follow one identical code path.
- Keep `src/catalog/catalog_types.hpp` strictly free of `GraphIndexSpec` (Rule 3f).

- [ ] **Step 4: Build, run tests, and check firewall**

Run:
- `cmake --build build --target rocksql_frontend_opt_tests rocksql_storage_txn_tests -j`
- `./build/rocksql_frontend_opt_tests --gtest_filter="CatalogTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: PASS (`0` SCCs, Rule 3f & 3g & 3j all OK).

- [ ] **Step 5: Commit**

```bash
git add src/common/base/index_enums.hpp src/catalog/catalog_types.hpp \
        src/catalog/index_am.hpp src/catalog/index_am.cpp \
        src/catalog/proto/catalog.proto src/catalog/catalog_codec.cpp \
        src/catalog/catalog_ddl_table.cpp src/txn/txn_commit_barrier.cpp \
        tests/unit/catalog_test.cpp
git commit -m "feat(catalog): add GraphIndexSpec AM, protobuf codec, and unified sidecar DDL loops"
```

---

### Task 2: `CREATE INDEX ... USING graph` Binding & `ALTER TABLE` Evolution

**Files:**
- Modify: `src/binder/bind_ddl_index.cpp`
- Modify: `src/ddl/alter_table_columns.cpp`
- Modify: `src/ddl/alter_table_executor.cpp`
- Test: `tests/unit/dml_index_parser_binder_test.cpp`

**Interfaces:**
- Consumes: `GraphIndexSpec`, `GetIndexAmDescriptor`, `IndexAmSpec::{ReferencesExtraColumnId, WithRenamedColumn}`.
- Produces:
  - `BindCreateIndex` handling `IndexAccessMethod::GRAPH`:
    - Validates `(src_col, dst_col)` family: `{INT4, INT8} x {INT4, INT8}` -> `GraphNodeKeyKind::INT64`; `{UUID, UUID}` -> `UUID`; `{TEXT, TEXT}` -> `TEXT`; any other pair -> `SqlState::FEATURE_NOT_SUPPORTED` (`0A000`).
    - Parses `WITH (...)`: `directed` (boolean literal, default `true`), `weight_col` (existing user column of type `INT4`/`INT8`/`FLOAT8`/`NUMERIC`, not hidden `_rowid`, not duplicate with `label_col`), `label_col` (existing user column of type `TEXT`). Unknown option -> `22023`; missing column -> `42703`; wrong column type -> `0A000` / `42804`.
  - `HandleDropColumn`: checks `idx.am_spec != nullptr && idx.am_spec->ReferencesExtraColumnId(drop_col_id)` in both `!act.cascade` (`2BP01`) and `CASCADE` retirement.
  - `HandleRenameColumn`: updates `idx.am_spec` via `WithRenamedColumn(col_id, act.new_name)` (O(1) metadata-only).
  - `HandleAlterColumnType`: validates `GraphIndexSpec` `(src_col, dst_col, weight_col_id, label_col_id)` against `new_type` (rejecting incompatible transitions with `0A000`, permitting compatible transitions such as `INT4 -> INT8` which rewrite & rotate artifacts).

- [ ] **Step 1: Write failing unit tests in `tests/unit/dml_index_parser_binder_test.cpp`**

Add `DmlIndexParserBinderTest.CreateGraphIndexBindingAndValidation`:
- Tests valid `INT4+INT8` widening (`GraphNodeKeyKind::INT64`), `UUID+UUID`, `TEXT+TEXT`, `WITH (directed=false, weight_col='w', label_col='lbl')`, default `directed=true` without `WITH`.
- Tests rejections: 1 or 3 key columns (`0A000`), `UNIQUE` (`0A000`), `DESC` ordering (`0A000`), mismatched key types (`INT8+TEXT` -> `0A000`), unknown `WITH` key (`22023`), invalid `directed='maybe'` (`22023`), nonexistent `weight_col` (`42703`), non-numeric `weight_col` (`42804`/`0A000`), non-TEXT `label_col` (`42804`/`0A000`).

- [ ] **Step 2: Run build/test to verify RED**

Run:
- `cmake --build build --target rocksql_engine_unit_tests -j`
- `./build/rocksql_engine_unit_tests --gtest_filter="DmlIndexParserBinderTest.CreateGraphIndexBindingAndValidation"`
Expected: FAIL (`IndexAccessMethod::GRAPH` unhandled in `BindCreateIndex`).

- [ ] **Step 3: Implement Task 2 in `bind_ddl_index.cpp`, `alter_table_columns.cpp`, and `alter_table_executor.cpp`**

- [ ] **Step 4: Build & run tests**

Run:
- `cmake --build build --target rocksql_engine_unit_tests -j`
- `./build/rocksql_engine_unit_tests --gtest_filter="DmlIndexParserBinderTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/binder/bind_ddl_index.cpp src/ddl/alter_table_columns.cpp \
        src/ddl/alter_table_executor.cpp tests/unit/dml_index_parser_binder_test.cpp
git commit -m "feat(ddl): bind CREATE INDEX USING graph and wire ALTER TABLE column hooks"
```

---

### Task 3: Per-Index Runtime `GraphIndex`, `GraphEdgeRowDecoder` & Telemetry Struct

**Files:**
- Modify: `src/common/obs/engine_telemetry.hpp`
- Create: `src/graph_index/graph_index.hpp`
- Create: `src/graph_index/graph_index.cpp`
- Modify: `CMakeLists.txt` (add `src/graph_index/graph_index.cpp`)
- Test: `tests/unit/graph_csr_test.cpp`

**Interfaces:**
- Consumes: `GraphSegment`, `GraphDeltaStore`, `GraphReadView`, `graph_format`, `SidecarResidencyGate` (`runtime/sidecar_residency.hpp`), `RootMemoryPool` (`runtime/memory_pool.hpp`), `ChangeStream` (`txn/change_stream.hpp`), `TableRowCodec` (`catalog/table_row_codec.hpp`), `GraphIndexSpec` (`catalog/index_am.hpp`).
- Produces:
  - In `src/common/obs/engine_telemetry.hpp`:
    - `struct GraphIndexTelemetryRow` (21 columns matching Spec §7.2: `index_id`, `schema_name`, `table_name`, `index_name`, `state`, `key_type`, `directed`, `has_weights`, `has_labels`, `node_count`, `live_edge_count`, `deleted_edge_count`, `delta_edge_count`, `segment_gen`, `resident_bytes`, `applied_ts`, `durable_applied_ts`, `lag_ts`, `evict_count`, `reload_count`, `last_error`).
    - `EngineTelemetryProvider::GetGraphIndexStats() const -> std::vector<GraphIndexTelemetryRow>` (default returns `{}`).
  - In `src/graph_index/graph_index.hpp`:
    - `struct DecodedGraphEdge { GraphNodeKey src; GraphNodeKey dst; double weight = 1.0; std::optional<std::string> label; };`
    - `class GraphEdgeRowDecoder`:
      - `static Result<GraphEdgeRowDecoder> Create(const TableCatalogEntry& table, const IndexCatalogEntry& index_entry, const GraphIndexSpec& spec)` (resolves `src_col_idx`, `dst_col_idx`, optional `weight_col_idx` via `weight_col_id`, optional `label_col_idx` via `label_col_id`)
      - `Result<std::optional<DecodedGraphEdge>> DecodeRow(const TableCatalogEntry& table, std::string_view raw_row_val) const` (`std::nullopt` when `src` or `dst` is SQL `NULL`; `NULL`/`NaN` weight -> `1.0`; converts `INT4`/`INT8`/`FLOAT8`/`NUMERIC` to `double`)
    - `class GraphIndex`:
      - Embeds `SidecarResidencyGate residency_gate_;` (no duplicate state-machine fields!)
      - `PinReadView(uint64_t read_ts, std::shared_ptr<const GraphRyowOverlay> ryow = nullptr) const -> std::optional<GraphReadView>` (touches LRU timestamp; returns `std::nullopt` if `state() != READY` or `read_ts < min_visible_snapshot_ts()`)
      - `WaitForVisibleTs(uint64_t target_ts, uint64_t timeout_ms, const SessionActivity* activity = nullptr, const std::atomic<bool>* cancel_flag = nullptr) -> Result<bool>`
      - `ApplySingleEvent(const ChangeEvent& ev) -> Status` (does NOT advance `visible_ts_`) + `AdvanceVisibleTs(uint64_t ts) noexcept`
      - `NeedsCompaction(size_t delta_merge_threshold, double delete_ratio_threshold) const -> bool`
      - `CompactAndCheckpoint(uint64_t safe_gc_ts, bool force = false) -> Status` (off-lock compaction + `graph_format::SaveSegmentToFile` + `SaveManifest`, atomic swap + `delta_.PruneAtOrBelow`, old segment unlink)
      - `TryEvictFromMemory(uint64_t expected_epoch) noexcept -> bool` (epoch-guarded via `residency_gate_.TryMarkEvicted`, releases `GRAPH_INDEX` bytes cleanly)
      - `MarkDroppingAndClose() noexcept` (sets `dropping_`, closes `ChangeStream::Subscription`, wakes waiters, releases all `GRAPH_INDEX` bytes)
      - `InstallReloadedSegment(...) -> bool`, `InstallResyncedSegment(...) -> bool`, `RefreshTable(table, new_decoder)`
      - `GetTelemetryRow(uint64_t current_ts) const -> GraphIndexTelemetryRow`

- [ ] **Step 1: Write failing unit tests in `tests/unit/graph_csr_test.cpp`**

Add `GraphCsrTest.GraphIndexLifecycleEvictionCompactionAndRowDecoder`:
- Tests `GraphEdgeRowDecoder` on rows with `INT4`/`INT8`/`NUMERIC` weights, `NULL` weight -> `1.0`, `NULL` src/dst -> skipped (`std::nullopt`), and `TEXT` labels.
- Tests `GraphIndex`: applies `ChangeEvent` `PUT`/`DELETE`, verifies `visible_ts` does not advance until `AdvanceVisibleTs`, pins `GraphReadView` at older and newer timestamps, runs `CompactAndCheckpoint` verifying `seg_2.graph` + `manifest.bin` written and `seg_1.graph` unlinked, verifies `RootMemoryPool::GraphIndexBytes()` matches `tracked_bytes()`, tests stale-epoch `TryEvictFromMemory(wrong_epoch)` returns `false`, valid-epoch `TryEvictFromMemory(cur_epoch)` transitions to `EVICTED` and returns `GraphIndexBytes() == 0`, and `MarkDroppingAndClose()` releases all resources cleanly.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build build --target rocksql_execution_tests -j`
Expected: FAIL (missing `graph_index/graph_index.hpp`).

- [ ] **Step 3: Implement `engine_telemetry.hpp` additions and `src/graph_index/graph_index.{hpp,cpp}`**

- [ ] **Step 4: Build, run tests, and check firewall**

Run:
- `cmake --build build --target rocksql_execution_tests -j`
- `./build/rocksql_execution_tests --gtest_filter="GraphCsrTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: PASS (`0` SCCs, Rule 3j OK).

- [ ] **Step 5: Commit**

```bash
git add src/common/obs/engine_telemetry.hpp src/graph_index/graph_index.hpp \
        src/graph_index/graph_index.cpp CMakeLists.txt tests/unit/graph_csr_test.cpp
git commit -m "feat(graph_index): add GraphIndex runtime, row decoder, and telemetry struct"
```

---

### Task 4: `GraphIndexManager` (`SidecarEngine`), LRU Eviction & Zero-WAL Recovery

**Files:**
- Create: `src/graph_index/graph_index_manager.hpp`
- Create: `src/graph_index/graph_index_manager.cpp`
- Modify: `CMakeLists.txt` (add `src/graph_index/graph_index_manager.cpp`)
- Test: `tests/unit/graph_csr_test.cpp` (or unit coverage verified via Task 6 integration tests; add direct `GraphIndexManager` config/path/firewall test)

**Interfaces:**
- Consumes: `SidecarEngine`, `SidecarSyncDriver`, `SelectLruEvictionVictims`, `atomic_file::{SweepOrphanPrefixDirs, SweepTempFiles}`, `StorageAccess`, `TxnManager`, `Catalog`, `RootMemoryPool`, `CooperativeScheduler`, `GraphIndex`.
- Produces `class GraphIndexManager final : public SidecarEngine`:
  - `GraphRootDir()` (`<data_dir>/graph_index`) and `ArtifactDirPath(artifact_id)` (`<data_dir>/graph_index/g_<artifact_id>`).
  - `RecoverOnOpen() -> Status`: sweeps orphan `g_*` dirs via `atomic_file::SweepOrphanPrefixDirs` (retaining live catalog `GraphIndexSpec` artifacts AND pending `DeferredDropQueue` `SidecarKind::GRAPH_INDEX` artifacts!) + `SweepTempFiles`; loads `manifest.bin` + `seg_<gen>.graph` + replays raw deltas via `StorageAccess::ForEachRawDataDeltaInRange`, or falls back to clean live-snapshot rebuild on missing/corrupt files; evicts gracefully if `GRAPH_INDEX` memory budget is exceeded at startup.
  - `Stop() noexcept`: drains `SidecarSyncDriver`, unsubscribes all live `GraphIndex`es, releases all tracked `GRAPH_INDEX` bytes cleanly.
  - `PrebuildIndexSnapshotToDir(table, index_entry, snapshot_ts, cancel_check) -> Status`
  - `ActivatePrebuiltIndex(table, index_entry, pre_backfill_sub, backfill_read_ts, commit_ts) -> Status`
  - `OnDdlOpsCommitted(ops, commit_ts)`, `OnTableCommitted(table, commit_ts)`, `OnIndexDropped(index_id)`, `OnTableDropped(table_id)`, `ReclaimRetiredArtifact(artifact_id)`
  - `WakeSync()`, `SyncAllNow()`, `SyncIndexNow(index_id)`, `WaitForVisibleTs(index_id, expected_artifact_id, target_ts, timeout_ms, activity, cancel_flag)`
  - `BuildEphemeralSegmentAtSnapshot(table, index_entry, read_ts, memory_pool, cancel_check) -> Result<std::shared_ptr<const GraphSegment>>` (query-scoped MVCC fallback helper for Stage 3!)
  - `CompactEligible(safe_gc_ts, schedule_async)`, `CompactIndex(index_id, safe_gc_ts, force)`, `FlushAll()`, `MinDurableAppliedTs()`, `GetTelemetryRows()`.

- [ ] **Step 1: Add `GraphIndexManager` instantiation/path/firewall test to `tests/unit/graph_csr_test.cpp` and verify RED**

Run: `cmake --build build --target rocksql_execution_tests -j`
Expected: FAIL (missing `graph_index/graph_index_manager.hpp`).

- [ ] **Step 2: Implement `src/graph_index/graph_index_manager.{hpp,cpp}`**

Implementation notes:
- Follow `TextIndexManager`'s Dekker-fenced subscription protocol during `RecoverOnOpen`, `ActivatePrebuiltIndex`, `ReloadOneIndex`, and `RebuildIndexFromCurrentSnapshot` so zero committed `ChangeEvent`s can be lost between raw delta tail replay and `ChangeStream::Subscribe`.
- Use `SelectLruEvictionVictims` in `TryReserveWithLruEviction(bytes, exclude_index_id)`, calling `victim->TryEvictFromMemory(victim_epoch)` strictly outside `registry_mu_`.
- Never hold `registry_mu_` across disk I/O, `ForEachRawDataDeltaInRange`, or `ScopedBlockingWait`.

- [ ] **Step 3: Build, run tests, and check firewall**

Run:
- `cmake --build build --target rocksql_execution_tests -j`
- `./build/rocksql_execution_tests --gtest_filter="GraphCsrTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: PASS (`0` SCCs, Rule 3j OK).

- [ ] **Step 4: Commit**

```bash
git add src/graph_index/graph_index_manager.hpp src/graph_index/graph_index_manager.cpp \
        CMakeLists.txt tests/unit/graph_csr_test.cpp
git commit -m "feat(graph_index): add GraphIndexManager with LRU eviction and Zero-WAL recovery"
```

---

### Task 5: `SidecarCoordinator`, Online DDL, `Database`, Telemetry View, CLI & GUCs

**Files:**
- Modify: `src/common/base/config.hpp`
- Modify: `src/execution/exec_context.hpp`
- Modify: `src/ddl/ddl_context.hpp`
- Modify: `src/ddl/ddl_executor.cpp`
- Modify: `src/server/sidecar_coordinator.hpp` & `src/server/sidecar_coordinator.cpp`
- Modify: `src/server/database.hpp` & `src/server/database.cpp`
- Modify: `src/server/session.cpp` & `src/server/session_utility.cpp`
- Modify: `src/server/cli_config.cpp`
- Modify: `src/server/session_config.hpp` & `src/server/guc_registry.cpp`
- Modify: `src/catalog/pg_catalog/rocksql_telemetry_views.cpp`
- Test: `tests/unit/virtual_catalog_test.cpp` & `tests/unit/logging_cli_test.cpp`

**Interfaces:**
- Consumes: `GraphIndexManager`, `GraphIndexTelemetryRow`, `ExecuteOnlineSidecarCreateIndex`.
- Produces:
  - `pg_catalog.rocksql_graph_indexes` virtual view (21 columns per Spec §7.2).
  - `--graph-index-memory-limit` / `ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT` CLI/env option.
  - Session GUCs: `graph.sync_wait_timeout_ms` (default `5000`, `[0, 300000]`), `graph.max_hops` (default `32`, `[1, 1024]`), `graph.max_visited_nodes` (default `1000000`, `[1000, 100000000]`).
  - Full online `CREATE INDEX ... USING graph` execution path via `ExecuteOnlineSidecarCreateIndex` + `SidecarCoordinator::ActivatePrebuiltBackfill`.

- [ ] **Step 1: Add unit assertions for `rocksql_graph_indexes` schema in `tests/unit/virtual_catalog_test.cpp` and CLI/GUC parsing in `tests/unit/logging_cli_test.cpp`, then verify RED**

Run: `cmake --build build --target rocksql_server_wire_tests -j && ./build/rocksql_server_wire_tests --gtest_filter="VirtualCatalogTest.*:LoggingCliTest.*"`
Expected: FAIL (`rocksql_graph_indexes` / `--graph-index-memory-limit` missing).

- [ ] **Step 2: Implement all wiring across `config.hpp`, `exec_context.hpp`, `ddl_context.hpp`, `ddl_executor.cpp`, `sidecar_coordinator.{hpp,cpp}`, `database.{hpp,cpp}`, `session*.cpp`, `cli_config.cpp`, `session_config.hpp`, `guc_registry.cpp`, and `rocksql_telemetry_views.cpp`**

- [ ] **Step 3: Build, run tests, and check firewall**

Run:
- `cmake --build build --target rocksql_server_wire_tests rocksql-server -j`
- `./build/rocksql_server_wire_tests --gtest_filter="VirtualCatalogTest.*:LoggingCliTest.*"`
- `python3 scripts/check_layer_deps.py`
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add src/common/base/config.hpp src/execution/exec_context.hpp \
        src/ddl/ddl_context.hpp src/ddl/ddl_executor.cpp \
        src/server/sidecar_coordinator.hpp src/server/sidecar_coordinator.cpp \
        src/server/database.hpp src/server/database.cpp \
        src/server/session.cpp src/server/session_utility.cpp \
        src/server/cli_config.cpp src/server/session_config.hpp \
        src/server/guc_registry.cpp src/catalog/pg_catalog/rocksql_telemetry_views.cpp \
        tests/unit/virtual_catalog_test.cpp tests/unit/logging_cli_test.cpp
git commit -m "feat(server): wire GraphIndexManager, online DDL, telemetry view, CLI, and GUCs"
```

---

### Task 6: Integration Lifecycle Suite & Real `SIGKILL` Crash Recovery Scenario #8

**Files:**
- Create: `tests/integration/graph_index_lifecycle_integration_test.cpp`
- Modify: `tests/integration/sigkill_crash_recovery_test.cpp` (add Scenario #8 `SigkillMidGraphWritesAndFlushZeroWalRecovery`)
- Modify: `CMakeLists.txt` (add `tests/integration/graph_index_lifecycle_integration_test.cpp` to `rocksql_integration_tests`)

**Interfaces:**
- Consumes: `Database::Open`, `Session::Execute`, `GraphIndexManager`, `GraphReadView`, `GraphAlgorithms`, `pg_catalog.rocksql_graph_indexes`, `pg_get_indexdef`, `pg_am`.
- Produces: Comprehensive end-to-end integration and real-subprocess `SIGKILL` crash-recovery verification for Stage 2.

- [ ] **Step 1: Write `tests/integration/graph_index_lifecycle_integration_test.cpp`**

Tests:
1. `OnlineCreateIndexConcurrentDmlTxnGuardAndCatalogViews`: verifies online `CREATE INDEX ... USING graph` with concurrent `INSERT`/`UPDATE`/`DELETE`, rejection of explicit `BEGIN; CREATE INDEX ... USING graph` (`25001`), `pg_am` (`oid = 603`), `pg_get_indexdef`, `pg_class.reloptions`, `rocksql_graph_indexes`, and `SET LOCAL graph.*` GUCs.
2. `AlterTableEvolutionTruncateAndTransactionalDrop`: tests O(1) `RENAME COLUMN` on `weight_col`/`label_col` (zero rebuild, refreshes `pg_get_indexdef`), `DROP COLUMN` (`RESTRICT` -> `2BP01` on `src`/`dst`/`weight`/`label`, `CASCADE` -> drops index + reclaims artifact dir on `VACUUM`), `ADD/DROP` unrelated preceding column (O(1) slot shift preserving live graph index!), `ALTER COLUMN TYPE` (`INT4 -> INT8` succeeds + rebuilds, `INT4 -> TEXT` rejects `0A000`), O(1) `TRUNCATE TABLE`, and transactional `DROP INDEX` (`ROLLBACK` keeps live index, `COMMIT` + `VACUUM` reclaims `g_<artifact_id>/`).
3. `MvccCompactionEphemeralFallbackAndZeroLeaks`: holds an open `REPEATABLE READ` snapshot while running `UPDATE`/`DELETE` + `VACUUM` compaction, verifying `PinReadView` and `BuildEphemeralSegmentAtSnapshot` return bit-exact historical vs current edges.
4. `MemorySubCapLruEvictionSingleFlightReloadAndConcurrentDrop`: sets tight `DbConfig::graph_index_memory_budget_bytes`, creates multiple graph indexes to trigger cold-index LRU eviction (`EVICTED`), triggers single-flight concurrent reload (`RELOADING -> READY`, `evict_count >= 1`, `reload_count >= 1`), and drops an index during cold reload verifying `RootMemoryPool::GraphIndexBytes() == 0`.
5. `CorruptManifestAndSegmentRecoverCleanlyOnReopen`: corrupts `manifest.bin` and `seg_1.graph` on disk, reopens `Database::Open()`, verifies clean live-snapshot rebuild and exact `GraphReadView` parity.

- [ ] **Step 2: Add Scenario #8 (`SigkillMidGraphWritesAndFlushZeroWalRecovery`) to `tests/integration/sigkill_crash_recovery_test.cpp`**

Spawns real OS subprocess (`fork()` + `execve()`), creates an edge table + weighted labeled `USING graph` index (`sync_wal = true`), flushes batch 1 via `VACUUM`, streams concurrent OLTP `INSERT`/`UPDATE`/`DELETE` + `VACUUM` flushes, sends `SIGKILL` mid-flight, reopens `Database::Open()`, and asserts zero `.tmp`/orphan dirs, `READY` / `lag_ts = 0`, and bit-for-bit `GraphReadView` vs RowStore parity across all vertices and edges!

- [ ] **Step 3: Format, build full project, and run full verification suite**

Run:
- `cmake --build build --target format && cmake --build build -j && cmake --build build --target format-check`
- `./build/rocksql_integration_tests --gtest_filter="GraphIndexLifecycleIntegrationTest.*:SigkillCrashRecoveryTest.SigkillMidGraphWritesAndFlushZeroWalRecovery"`
- `python3 scripts/check_layer_deps.py`
- `ctest --test-dir build --output-on-failure -LE e2e -j`
- `ROCKSQL_SERVER_BIN=./build/rocksql-server .venv/bin/pytest -q tests/e2e/`
Expected: 100% PASS across all CTest unit/integration suites, Python E2E suite, `format-check`, and `check_layer_deps.py`.

- [ ] **Step 4: Commit**

```bash
git add tests/integration/graph_index_lifecycle_integration_test.cpp \
        tests/integration/sigkill_crash_recovery_test.cpp CMakeLists.txt
git commit -m "test(graph_index): add DDL lifecycle, LRU eviction, and SIGKILL crash recovery tests"
```
