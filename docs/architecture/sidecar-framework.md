# Unified Sidecar Framework

RockSQL runs four asynchronous, disk-backed sidecar engines alongside its authoritative RocksDB row store:

1. **PAX Columnar Replicas** (`SidecarKind::COLUMNAR_REPLICA`, `src/columnar/`) — analytical column-oriented table replicas.
2. **HNSW Vector Indexes** (`SidecarKind::VECTOR_INDEX`, `src/vector_index/`) — approximate nearest-neighbor vector graphs with optional FP16/SQ8/BQ quantization.
3. **BM25 / Trigram Text Indexes** (`SidecarKind::TEXT_INDEX`, `src/text_index/`) — inverted full-text and n-gram search segments.
4. **CSR / CSC Graph Indexes** (`SidecarKind::GRAPH_INDEX`, `src/graph_index/`) — memory-dense Format v2 CSR/CSC graph segments over relational edge tables with 10 built-in traversal & analytics SQL functions.

Rather than duplicating background synchronization, atomic file persistence, residency eviction/reload, DDL journaling, deferred reclamation, or MVCC scan verification across all four engines, RockSQL shares clean abstractions spanning `common/base/`, `runtime/`, `catalog/`, `txn/`, `execution/`, and `server/`.

Related documentation:
- [System Architecture Overview](./overview.md)
- [Compile-Time Architecture Firewalls](./compile-firewalls.md)
- [Native PAX Columnar Replicas](../indexes/columnar-pax.md)
- [Native HNSW Vector Index](../indexes/vector-hnsw.md)
- [Native BM25 Full-Text Index](../indexes/fulltext-bm25.md)
- [Native Trigram Inverted Index](../indexes/trigram-index.md)
- [Native CSR/CSC Graph Indexes](../indexes/graph-csr.md)

---

## 1. Shared Primitives & Layer Placement

```text
src/common/base/index_enums.hpp     SidecarKind, SidecarDdlAction, SidecarDdlOp,
                                    RetiredSidecarArtifact, IndexAccessMethod,
                                    TextTokenizerKind, VectorDistanceMetric,
                                    VectorQuantization, GraphNodeKeyKind, GraphDirection
src/common/base/atomic_file.*       Shared atomic tmp->fsync->rename->dir-fsync & ReadEntireFile
         │
         ├──▶ src/runtime/sidecar_sync_driver.{hpp,cpp}
         │       • Dekker lost-wakeup-free WakeSync() (L1_INTERACTIVE)
         │       • Coalesced ScheduleCompactionIfIdle() (L2_OLAP)
         │       • Tracked TrySubmitBackgroundTask() & StopAndDrain()
         │
         ├──▶ src/runtime/sidecar_residency.{hpp,cpp}
         │       • Shared LRU eviction & single-flight reload state machine
         │         (READY <-> EVICTED -> RELOADING -> READY) with anti-thrash guard
         │
         ├──▶ src/runtime/sidecar_engine.hpp
         │       • Cold control-plane abstract contract implemented by
         │         ColumnarManager, VectorIndexManager, TextIndexManager, GraphIndexManager
         │
         ├──▶ src/catalog/index_am.{hpp,cpp}
         │       • Open immutable IndexAmSpec + static IndexAmDescriptor registry (5 AMs)
         │       • Lifted IndexCatalogEntry::sidecar_artifact_id
         │
         ├──▶ src/txn/txn_ddl_journal.hpp & src/catalog/deferred_drop_queue.hpp
         │       • Unified SidecarDdlOp journal & RetiredSidecarArtifact reclamation
         │
         ├──▶ src/execution/operators/sidecar_scan_helper.{hpp,cpp}
         │       • Shared MVCC catch-up, MultiGet verification, RYOW overlay & fallback
         │         (ScanUncommittedTableRows also reused by ExecGraphQueryAdapter)
         │
         └──▶ src/server/sidecar_coordinator.{hpp,cpp}
                 • Owns all 4 managers; drives uniform control plane from Database
                 • Exposes typed hot-path accessors (zero virtual dispatch per query)
```

---

## 2. Open-Closed Index Access Method Metadata (`src/catalog/index_am.{hpp,cpp}`)

`IndexCatalogEntry` (`src/catalog/catalog_types.hpp`) supports five index access methods (`BTREE`, `HNSW`, `BM25`, `TRIGRAM`, `GRAPH`) without embedding per-AM struct definitions or parallel `std::optional<*IndexSpec>` fields in `catalog_types.hpp` (enforced by Rule 3f):

- **Lifted Artifact ID**: `uint64_t sidecar_artifact_id = 0` lives directly on `IndexCatalogEntry` and `CreateIndexRequest`. Catalog DDL, `ALTER TABLE`, `TRUNCATE`, and `DeferredDropQueue` rotate and retire artifact IDs uniformly with zero per-AM branching.
- **Immutable `IndexAmSpec` Handle**: `std::shared_ptr<const IndexAmSpec> am_spec` (`nullptr` for B-Tree) points to a concrete `final` subclass (`HnswIndexSpec`, `Bm25IndexSpec`, `TrigramIndexSpec`, `GraphIndexSpec`) defined in `src/catalog/index_am.hpp`. Copy-on-Write `TableCatalogEntry` clones are O(1) refcount bumps rather than copying weight vectors, and type-safe `SpecAs<T>()` validates `access_method == T::kAccessMethod` with zero `dynamic_cast`.
- **Static `IndexAmDescriptor` Registry**: `GetIndexAmDescriptor(IndexAccessMethod)` and `AllIndexAmDescriptors()` centralize `sql_name`, `display_name`, `pg_am` OID (`403` B-Tree, `600` HNSW, `601` BM25, `602` Trigram, `603` Graph), `std::optional<SidecarKind>`, capability flags (`supports_unique`, `supports_ordering`, `supports_with_options`, `supports_opclass`, `min_key_columns`, `max_key_columns`), extra-referenced-column hooks (protecting `weight_col` / `label_col` on `ALTER TABLE DROP COLUMN`), and formatting hooks (`format_key_column_suffix`, `format_with_clause`, `format_reloptions`). `pg_am`, `pg_class`, `pg_get_indexdef`, `bind_ddl_index.cpp`, and `ddl_executor.cpp` all query this single source of truth.

---

## 3. Transactional DDL Journaling & Deferred Reclamation

All sidecar metadata changes commit atomically with RocksDB `cf_meta` writes and propagate to sidecar managers strictly **after** commit publication:

1. **Unified `SidecarDdlOp` (`src/common/base/index_enums.hpp`, `src/txn/txn_ddl_journal.hpp`)**:
   Each sidecar-affecting DDL statement appends a `SidecarDdlOp{kind, action, table_id, index_id, new_artifact_id, old_artifact_id, prebuilt_already_activated}` to the transaction's `TxnDdlJournal`, where `SidecarDdlAction` is one of `ACTIVATE_OR_REFRESH`, `DISABLE_OR_DROP_REPLICA`, `DROP_INDEX`, or `DROP_TABLE`.
2. **Post-Commit Delivery**: After `TxnManager` completes Stage 2 WAL sync, Stage 3 watermark publication, and `ReleaseOrHandoffLeader()`, it invokes a single `PostCommitSidecarDdlCallback(std::span<const SidecarDdlOp>, uint64_t commit_ts)` wired to `SidecarCoordinator::OnDdlOpsCommitted()`. Passing the full per-transaction op span allows engines such as `ColumnarManager` to coalesce multi-DDL transactions (e.g., `CREATE TABLE; TRUNCATE TABLE; COMMIT`) atomically and ensures surviving indexes advance `visible_ts` past DDL `commit_ts` cleanly.
3. **Online Prebuilt Backfills**: Non-blocking sidecar creation (`ALTER TABLE ... SET (columnar_replica = on)`, `CREATE INDEX ... USING hnsw|bm25|trigram|graph`) builds the artifact in a staging directory at a consistent snapshot while concurrent OLTP runs, returns an RAII `ddl::PrebuiltSidecarBackfill` on `DdlContext` (auto-cleaning the staging directory on transaction abort), and activates it immediately post-commit via `SidecarCoordinator::ActivatePrebuiltBackfill()`.
4. **Snapshot-Safe Physical Reclamation (`DeferredDropQueue`)**: Dropped tables, dropped indexes, truncated generations, and rewritten tables enqueue `RetiredSidecarArtifact{kind, artifact_id}` entries into `DeferredDropQueue` (serialized backward-compatibly in `catalog.proto`). Once `full_history_ts_low` advances past every active MVCC reader snapshot, `DeferredDropQueue::Reclaim()` invokes the unified `SidecarDropCallback(SidecarKind, uint64_t)` to remove retired directories from disk.

---

## 4. Cooperative Sync & Drain (`SidecarSyncDriver`)

`SidecarSyncDriver` (`src/runtime/sidecar_sync_driver.{hpp,cpp}`) is embedded in `ColumnarManager`, `VectorIndexManager`, `TextIndexManager`, and `GraphIndexManager` to eliminate lost-wakeup races and shutdown hangs:

- **Total-Order Dekker `WakeSync(bool has_active_work)`**: Uses `sync_requested_` and `sync_scheduled_` with `std::memory_order_seq_cst` double-checking. If an OLTP commit calls `WakeSync(true)` concurrently with `RunSyncLoop()` clearing `sync_scheduled_`, either the exiting worker observes `sync_requested_ == true` and loops again, or the waker observes `sync_scheduled_ == false` and schedules a fresh `L1_INTERACTIVE` task. Zero heap allocations occur when a sync pass is already queued because `sync_fn_` is bound once at construction.
- **Coalesced `L2_OLAP` Compaction**: `ScheduleCompactionIfIdle(safe_gc_ts)` guarantees at most one compaction task per sidecar manager is queued or running at a time via `compaction_scheduled_`.
- **Tracked Ad-Hoc Tasks**: `TrySubmitBackgroundTask(tier, task, fair_key, bypass_queue_cap)` submits subsystem-specific tasks (such as single-flight cold-index reload in `VectorIndexManager`, `TextIndexManager`, and `GraphIndexManager`) under the exact same `in_flight_tasks_` shutdown barrier.
- **Deterministic `StopAndDrain()`**: Sets `stopped_ = true` under `task_mu_` so no new background task can enter, exposes `stopped_flag()` for cooperative inner-loop cancellation, and blocks on `task_cv_` until `in_flight_tasks_ == 0`.

---

## 5. Control-Plane Orchestration (`SidecarEngine` & `SidecarCoordinator`)

`SidecarEngine` (`src/runtime/sidecar_engine.hpp`) defines the cold control-plane interface (never called per-row or on query hot paths; depends strictly on `common/base/` so `runtime/` never touches `catalog/` or `storage/`):

| Method | Control-Plane Responsibility |
|---|---|
| `RecoverOnOpen()` | Zero-WAL startup recovery: cleans stray staging directories, validates manifests/checksums, replays tail deltas or rebuilds from live row-store snapshot. |
| `Stop()` | Halts new scheduling, drains in-flight tasks via `SidecarSyncDriver::StopAndDrain()`, unsubscribes `ChangeStream` handles, releases tracked memory. |
| `WakeSync()` | Schedules coalesced `L1_INTERACTIVE` catch-up after committed row-store mutations. |
| `FlushAll()` | Synchronously flushes buffered in-memory deltas and checkpoints durable manifests (`VACUUM`, graceful shutdown, tests). |
| `CompactEligible(safe_gc_ts, schedule_async)` | Purges versions strictly where `delete_ts <= safe_gc_ts` (synchronously on `VACUUM`, asynchronously on `L2_OLAP` during background GC). |
| `MinDurableAppliedTs()` | Reports minimum durable `applied_ts` across active artifacts (or `UINT64_MAX` when idle) for MVCC GC watermark coordination. |
| `OnDdlOpsCommitted(ops, commit_ts)` | Applies post-commit DDL transitions belonging to this engine's `SidecarKind`. |
| `ReclaimRetiredArtifact(artifact_id)` | Physically deletes a retired artifact directory after `DeferredDropQueue` releases it. |

`SidecarCoordinator` (`src/server/sidecar_coordinator.{hpp,cpp}`) owns all four concrete managers in fixed registration order `[COLUMNAR_REPLICA, VECTOR_INDEX, TEXT_INDEX, GRAPH_INDEX]`, executes `RecoverAllOnOpen()` (with clean rollback-stop on partial failure), `FlushAndStopAll()` (strictly before `ChangeStream::Close()` in `~Database()`), `RunMaintenancePass()` (for `VACUUM` and GC), and `WakeAllSync()`, while exposing direct typed accessors (`columnar_manager()`, `vector_index_manager()`, `text_index_manager()`, `graph_index_manager()`) for query execution and online DDL backfills.

---

## 6. Shared MVCC Scan Execution (`SidecarScanHelper`)

`src/execution/operators/sidecar_scan_helper.{hpp,cpp}` (private to `vector_index_scan.cpp`, `bm25_index_scan.cpp`, `trigram_index_scan.cpp`, `execution/graph_query_adapter.cpp`, and its unit test per Rule 3h) unifies the MVCC correctness guarantees across all secondary index scan operators and graph RYOW overlays:

1. **Snapshot & Prefix Preparation (`PrepareSidecarScanPrefix`)**: Resolves the table's effective physical `storage_id` for `txn.read_ts()` (detecting historical pre-`TRUNCATE` generations that must fall back to exact row-store scan), registers `storage_id -> table_id` mapping, encodes `[tbl_prefix, tbl_upper)`, and acquires prefix `SIRead` locks under `SERIALIZABLE`.
2. **Catch-Up Gating (`TryCatchUpSidecar<ManagerT, IndexT>`)**:
   - Checks index residency/readiness and `HasTableWritesAfter(table_id, visible_ts)` O(1) fast-path skip when no newer committed writes touch the table.
   - Waits up to the AM's catch-up timeout GUC (`hnsw.catchup_timeout_ms`, `bm25.catchup_timeout_ms`, `trigram.catchup_timeout_ms`; default `200 ms`) via `ScopedBlockingWait` with cooperative query cancellation.
   - Detects large uncommitted RYOW write sets (`> 65,536` rows) or unready/evicted/timed-out indexes and signals transparent fallback.
3. **Batched MVCC Verification (`VerifyAndFetchBaseRows`)**: Verifies candidate primary keys returned by the sidecar against the authoritative row store via batched `Transaction::MultiGet`, suppresses duplicate PKs, supports zero-column `COUNT(*)` projection, and runs vectorized `residual_filter_` evaluation (`EvaluateResidualFilterBatch`).
4. **O(W) RYOW Overlay (`ScanUncommittedTableRows`)**: Short-circuits in O(1) when the transaction has no uncommitted writes to the table; otherwise iterates only uncommitted writes for the table to merge newly inserted/updated rows and tombstone uncommitted deletes.
5. **Exact Fallback (`RunFullTableFallbackScan`)**: Streams the authoritative row-store prefix with cooperative cancellation every batch and optional deferred filtering (used by BM25 fallback to compute exact corpus IDF statistics before scoring).
6. **Top-K Finalization & Batch Emission (`FinalizeTopKResults`, `EmitSidecarResultBatch`)**: Applies saturating `limit + offset` arithmetic (`SaturatingAddU64`), `std::nth_element` / `std::sort` truncation, and standard `1,024`-row `DataChunk` emission.
