# Unified Sidecar Framework

RockSQL runs **five** asynchronous, disk-backed sidecar engines alongside its authoritative RocksDB row store (`kSidecarKindCount = 5`):

1. **PAX Columnar Storage & Replicas** (`SidecarKind::COLUMNAR_REPLICA = 0`, `src/columnar/`) — table-level HTAP replicas plus authoritative `TIERED` cold and `APPEND_ONLY` (`USING pax`) PAX segment ledgers.
2. **HNSW Vector Indexes** (`SidecarKind::VECTOR_INDEX = 1`, `src/vector_index/`) — approximate nearest-neighbor vector graphs with optional FP16/SQ8/BQ quantization.
3. **BM25 / Trigram Text Indexes** (`SidecarKind::TEXT_INDEX = 2`, `src/text_index/`) — inverted full-text and n-gram search segments.
4. **CSR / CSC Graph Indexes** (`SidecarKind::GRAPH_INDEX = 3`, `src/graph_index/`) — memory-dense CSR/CSC graph segments over relational edge tables with 10 built-in traversal & analytics SQL functions.
5. **STR-Tree Spatial Indexes** (`SidecarKind::SPATIAL_INDEX = 4`, `src/spatial_index/`) — flat-array 2D R-Tree (`USING gist`) indexes accelerating bbox, topological, `ST_DWithin*`, and Best-First KNN queries.

In `0.2.0`, all shared sidecar control-plane, framing, delta-map, and IO-gate infrastructure lives in **`src/sidecar/` inside the `rocksql_sidecars` static library** (7-library, 24-module acyclic CMake DAG enforced by `scripts/check_layer_deps.py`), delivering uniform `ArtifactIoGate`, `MinDurableAppliedTs()`, `SIGKILL` recovery, drop-tombstone fencing, and `Database::FlushSidecar(SidecarKind)` parity across **5/5 sidecar engines**.

Related documentation:
- [System Architecture Overview](./overview.md)
- [Compile-Time Architecture Firewalls](./compile-firewalls.md)
- [Native PAX Columnar Storage](../indexes/columnar-pax.md)
- [Native HNSW Vector Index](../indexes/vector-hnsw.md)
- [Native BM25 Full-Text Index](../indexes/fulltext-bm25.md)
- [Native Trigram Inverted Index](../indexes/trigram-index.md)
- [Native CSR/CSC Graph Indexes](../indexes/graph-csr.md)
- [Spatial HTAP Stack](../indexes/spatial-htap.md)

---

## 1. 7-Library, 24-Module DAG & Shared Sidecar Layer (`src/sidecar/`)

Extracting `rocksql_sidecars` out of `rocksql_execution` places `src/sidecar/` directly above `rocksql_storage` (so `SidecarEngine` sees `Catalog*`, `TxnManager*`, `TableCatalogEntry`, and `IndexCatalogEntry` directly with zero artificial glue) while keeping `rocksql_execution` free of `protobuf::libprotobuf` and keeping `rocksql_frontend` independent of sidecars:

```text
rocksql_common        (common/{base,types,obs,vector}/, notify/, text/, runtime/)
  └── rocksql_storage (storage/, txn/, catalog/)
        ├── rocksql_sidecars  (sidecar/, columnar/, vector_index/, text_index/,
        │                      graph_index/, spatial_index/; PRIVATE: protobuf, lz4, zstd)
        └── rocksql_core      (function/, plan/)
              ├── rocksql_execution (execution/; PUBLIC: rocksql_core, rocksql_sidecars)
              └── rocksql_frontend  (parser/, binder/, optimizer/; PRIVATE: libpg-query)
                    └── rocksql_server (ddl/, server/; PRIVATE: CLI11, asio, libzip, expat, zlib)
```

*(Each module within `rocksql_sidecars` may depend strictly on `storage_stack` + `sidecar`, plus `text` for `text_index`. Zero cross-sidecar, `execution/`, `frontend/`, `server/`, or `<rocksdb/...>` includes.)*

### Module Layout Inside `src/sidecar/`

```text
src/sidecar/sidecar_engine.{hpp,cpp}
  • SidecarEngine cold control-plane contract (all 5 managers)
  • SidecarEngineRegistry: fixed std::array<SidecarEngine*, 5> O(1) lookup table
  • PrebuiltSidecarBackfill: RAII staging handoff for online DDL / ATTACH PARTITION

src/sidecar/artifact_io_gate.hpp
  • Leaf-mutex per-artifact writer vs. DeferredDropQueue reclaim gate
  • ScopedWriteGuard (TryBeginWrite) vs. MarkRetired / MarkRetiredAndWait

src/sidecar/mvcc_pk_delta_map.hpp
  • Generic MvccPkDeltaMap<VersionT, ExtraBytesFn> descending commit_ts chain map
  • TransparentStringHash zero-alloc lookup + exact incremental byte accounting

src/sidecar/sidecar_binary_frame.{hpp,cpp}
  • Canonical 32-byte overhead binary framing envelope (24B header + 8B XXH3-64 trailer)
  • BeginFramedBuffer / FinalizeAndWriteFramedFile / WriteFramedFile / ReadFramedFile

src/sidecar/sidecar_index_manager_base.{hpp,cpp}
  • CRTP SidecarIndexManagerBase<Derived, IndexT> for all 4 secondary-index managers
  • sidecar_index_manager_base.cpp: non-template compile-firewall bridge isolating
    txn_manager.hpp, deferred_drop_queue.hpp, toast_codec.hpp, and atomic_file.hpp
```

Runtime building blocks remaining in `src/runtime/`:
- `SidecarSyncDriver` (`src/runtime/sidecar_sync_driver.{hpp,cpp}`): Dekker lost-wakeup-free `WakeSync()` (`L1_INTERACTIVE`), coalesced `ScheduleCompactionIfIdle()` (`L2_OLAP`), tracked ad-hoc tasks, and `StopAndDrain()`.
- `SidecarResidencyGate` (`src/runtime/sidecar_residency.{hpp,cpp}`): epoch-guarded LRU eviction & single-flight reload state machine (`SidecarResidencyState = {READY = 0, EVICTED = 1, RELOADING = 2, RESYNCING = 3, FAILED = 4}`; dropping is tracked separately via `is_dropping()` / `MarkDroppingAndClose()`) with 1-second anti-thrash backoff.

Execution hot-path helper in `src/execution/operators/`:
- `SidecarScanHelper` (`src/execution/operators/sidecar_scan_helper.{hpp,cpp}`): shared MVCC catch-up, batched `MultiGet` verification, O(W) RYOW overlay, and exact fallback (invoked by `vector_index_scan.cpp`, `bm25_index_scan.cpp`, `trigram_index_scan.cpp`, `spatial_index_scan.cpp`, and `graph_query_adapter.cpp`).

---

## 2. Canonical `SidecarBinaryFrame` v2 Envelope

All four secondary-index sidecars wrap both their segment files and `manifest.bin` files in the canonical **32-byte-overhead** little-endian `SidecarBinaryFrame` v2 envelope (`src/sidecar/sidecar_binary_frame.{hpp,cpp}`), persisted atomically via `atomic_file::WriteFileAtomically` (`tmp -> fsync -> rename -> dir fsync`):

```text
[0..8)                  8-byte ASCII format magic
[8..12)                 uint32_t version = 2
[12..16)                uint32_t flags (engine-specific; 0 where unused)
[16..24)                uint64_t payload_bytes
[24..24+payload_bytes)  payload bytes (engine-specific binary layout)
[24+payload_bytes..end) uint64_t XXH3-64 checksum over [0..24+payload_bytes)
```

| Sidecar | Directory Layout | Segment File & Magic (v2) | Manifest File & Magic (v2) |
| :--- | :--- | :--- | :--- |
| **`VECTOR_INDEX`** | `<data_dir>/vector_index/v_<artifact_id>/` | `graph_<gen>.hnsw` (`"RSQHNSW2"`) | `manifest.bin` (`"RSQVMAN2"`, 76B) |
| **`TEXT_INDEX`** (`BM25` / `TRIGRAM`) | `<data_dir>/text_index/t_<artifact_id>/` | `seg_<gen>.bm25` (`"RSQBM252"`) | `manifest.bin` (`"RSQTMAN2"`, 80B) |
| **`GRAPH_INDEX`** | `<data_dir>/graph_index/g_<artifact_id>/` | `seg_<gen>.graph` (`"RSQGRPH2"`) | `manifest.bin` (`"RSQGMAN2"`, 104B) |
| **`SPATIAL_INDEX`** (`GIST`) | `<data_dir>/spatial_index/si_<artifact_id>/` | `tree_<gen>.rtree` (`"RSQSPAT2"`) | `manifest.bin` (`"RSQSMAN2"`, `76+L` B) |

*(PAX columnar segments live under `<data_dir>/columnar/r_<artifact_id>/` with `"RSPX"` v2 framing + Protobuf footers and `manifest.pb` v2; see [Native PAX Columnar Storage](../indexes/columnar-pax.md).)*

---

## 3. Unified Catalog Metadata, Artifact IDs & Deferred Reclamation

### 3.1 Open-Closed `IndexAmSpec` & `IndexAmDescriptor` (`src/catalog/index_am.{hpp,cpp}`)

`IndexCatalogEntry` supports **7 index access methods** (`BTREE`, `HNSW`, `BM25`, `TRIGRAM`, `GRAPH`, `GIN`, `GIST`) with zero per-AM fields or parallel `std::optional<*Spec>` bloat inside `catalog_types.hpp`:

- **Unified Artifact ID**: `uint64_t sidecar_artifact_id = 0` sits directly on `IndexCatalogEntry` and `IndexCatalogEntryPb` (tag `11`), allocated from the single monotonic `cf_sys` counter **`seq:next_sidecar_artifact_id`** (shared across all 5 sidecars including columnar replicas and PAX ledgers). Inline RocksDB indexes (`BTREE`, `GIN`) strictly store `sidecar_artifact_id == 0`.
- **Protobuf `oneof am_spec`**: `IndexCatalogEntryPb` uses a single `oneof am_spec` covering `HnswIndexSpecPb`, `Bm25IndexSpecPb`, `TrigramIndexSpecPb`, `GraphIndexSpecPb`, `GinIndexSpecPb`, and `SpatialIndexSpecPb`.
- **Static `IndexAmDescriptor` Registry**: Single source of truth for `pg_am.oid` (`403` `btree`, `600` `hnsw`, `601` `bm25`, `602` `trigram`, `603` `graph`, `2742` `gin`, `783` `gist`), `std::optional<SidecarKind>`, DDL capabilities, extra-column dependencies (`weight_col` / `label_col`), and `pg_class.reloptions` / `pg_get_indexdef` formatters.

### 3.2 Transactional DDL Journaling, Online Prebuild & `ArtifactIoGate`

1. **Unified `SidecarDdlOp` (`src/common/base/index_enums.hpp`, `src/txn/txn_ddl_journal.hpp`)**: Records `{kind, action, table_id, index_id, new_artifact_id, old_artifact_id, prebuilt_already_activated, preserves_existing, rotates_all}` where `action` is `ACTIVATE_OR_REFRESH`, `DISABLE_OR_DROP_REPLICA`, `DROP_INDEX`, or `DROP_TABLE`. Delivered strictly post-commit after `ReleaseOrHandoffLeader()` to `SidecarCoordinator::OnDdlOpsCommitted(ops, commit_ts)`.
2. **Online Prebuilt Backfills (`PrebuiltSidecarBackfill`)**: Non-blocking `ALTER TABLE ... SET (columnar_mode = 'replica')` and `CREATE INDEX ... USING hnsw|bm25|trigram|graph|gist` (and `ATTACH PARTITION`) prebuild snapshots into staging directories via `SidecarEngine::PrebuildIndexSnapshotToDir()` while concurrent OLTP runs. An RAII `PrebuiltSidecarBackfill` cleans up on abort and activates post-commit via `SidecarEngine::ActivatePrebuiltBackfill()`.
3. **Snapshot-Safe Reclamation (`DeferredDropQueue`)**: `DeferredDropEntryPb` stores a single `repeated RetiredSidecarArtifactPb retired_sidecars` (`SidecarKindPb kind`, `uint64 artifact_id`). Once `full_history_ts_low` advances past every active MVCC reader, `SidecarCoordinator::ReclaimRetiredArtifact(kind, artifact_id)` delegates to the owning engine, which calls `artifact_io_gate_->MarkRetiredAndWait(artifact_id)` strictly before `std::filesystem::remove_all()`.
4. **`ArtifactIoGate` (`src/sidecar/artifact_io_gate.hpp`)**: Every compaction, checkpoint, manifest flush, and reload/rebuild acquires a `ScopedWriteGuard` via `TryBeginWrite(artifact_id)`. If retired, the guard evaluates falsy and all disk I/O is skipped so a dropped directory can never be resurrected. `mu_` is a strict leaf mutex; `MarkRetiredAndWait` enters `ScopedBlockingWait` only when genuinely blocked on active writers.

---

## 4. `SidecarIndexManagerBase<Derived, IndexT>` & 5/5 Engine Parity

All **four secondary-index sidecar managers** (`VectorIndexManager`, `TextIndexManager`, `GraphIndexManager`, `SpatialIndexManager`) inherit the shared CRTP base `SidecarIndexManagerBase<Derived, IndexT>` (`src/sidecar/sidecar_index_manager_base.{hpp,cpp}`), eliminating ~7.4K LOC of duplicated control-plane logic and closing every Gen-1 vs. Gen-2 reliability gap:

| Consolidated Capability | `VectorIndex` | `TextIndex` | `GraphIndex` | `SpatialIndex` | `ColumnarManager` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Control-plane base | CRTP Base | CRTP Base | CRTP Base | CRTP Base | Direct `SidecarEngine` |
| `ArtifactIoGate` write/reclaim guard | Yes | Yes | Yes | Yes | Yes |
| Drop-tombstone registration fencing | Yes | Yes | Yes | Yes | Yes |
| Orphan dir & `.tmp*` startup sweep | Yes | Yes | Yes | Yes | Yes |
| `SidecarResidencyGate` LRU & single-flight reload | Yes | Yes | Yes | Yes | N/A (BlockCache-backed) |
| `MvccPkDeltaMap<VersionT>` | Yes | Yes | Custom edge delta | Yes | `DeltaStore` |
| `SidecarBinaryFrame` v2 + XXH3-64 | `RSQHNSW2` | `RSQBM252` | `RSQGRPH2` | `RSQSPAT2` | `RSPX` v2 + Protobuf |
| `MinDurableAppliedTs()` pins non-dropping/non-failed | Yes | Yes | Yes | Yes | Yes (pins `BACKFILLING`/`READY`/`RESYNCING`) |
| `Database::FlushSidecar(SidecarKind)` | Yes | Yes | Yes | Yes | Yes |

- **Why `ColumnarManager` Implements `SidecarEngine` Directly**: It is table-keyed (not index-keyed), manages authoritative `TIERED` / `APPEND_ONLY` PAX segment ledgers, and reads immutable `.pax` files on demand through RocksDB's shared BlockCache rather than holding evictable in-memory graphs. It receives identical durability parity (`ArtifactIoGate`, drop-tombstone fencing, orphan sweeps, `SidecarEngine` prebuild/activate hooks, and `MinDurableAppliedTs()`).
- **Per-Index Lock Hierarchy (TSan-Critical)**:
  `registry_mu_` is never held across catalog lookups, disk I/O, `sync_mutex()`, `MarkDroppingAndClose()`, `MarkRetired*()`, `ScopedBlockingWait`, or `StopAndDrain()`. Per-index lock order is strictly:
  `sync_mu_ -> mu_ -> { residency_gate_.mu_ (leaf), wait_mu_ (leaf) }`.
- **Single Unified Flush API**: `Database::FlushSidecar(SidecarKind)` delegates to `SidecarCoordinator::FlushKind(kind)` (replacing the removed per-engine `Flush*()` wrapper methods in `0.2.0`).

---

## 5. `SidecarEngine`, `SidecarCoordinator` & Maintenance Scheduling

`SidecarEngine` (`src/sidecar/sidecar_engine.hpp`) defines the cold control-plane contract: `kind()`, `ArtifactDirPath(artifact_id)`, `RecoverOnOpen()`, `Stop()`, `ActiveCount()`, `WakeSync()`, `FlushAll()`, `CompactEligible(safe_gc_ts, schedule_async)`, `MinDurableAppliedTs()`, `OnDdlOpsCommitted(ops, commit_ts)`, `ReclaimRetiredArtifact(artifact_id)`, `PrebuildIndexSnapshotToDir(...)`, and `ActivatePrebuiltBackfill(...)`.

`SidecarCoordinator` (`src/server/sidecar_coordinator.{hpp,cpp}`) owns all 5 engines in fixed registration order `[COLUMNAR_REPLICA, VECTOR_INDEX, TEXT_INDEX, GRAPH_INDEX, SPATIAL_INDEX]`, populates the lock-free `SidecarEngineRegistry`, runs `RecoverAllOnOpen()` (with rollback-stop on partial failure) and `FlushAndStopAll()` (strictly before `ChangeStream::Close()` in `~Database()`), coordinates `RunMaintenancePass()`, and exposes direct typed accessors (`columnar_manager()`, `vector_index_manager()`, `text_index_manager()`, `graph_index_manager()`, `spatial_index_manager()`) for zero-virtual-dispatch execution hot paths.

### Memory Pools (`src/runtime/memory_pool.hpp`, `pg_catalog.rocksql_memory_pools`)

`MemoryPoolKind` declares **12 enum values**: `ROOT`, `OLTP_SHIELDED`, `OLAP_SPILLABLE`, `NON_SPILLABLE`, `TXN_WRITE`, `COLUMNAR_CACHE`, `QUERY`, `OPERATOR`, `VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`, and `SPATIAL_INDEX`. `pg_catalog.rocksql_memory_pools` reports **10 rows** (`root` + 9 tracked tiers, excluding per-query/per-operator internal nodes). The 4 secondary-index sidecar sub-pools (`vector_index`, `text_index`, `graph_index`, `spatial_index`) each own a cache-line-aligned `SidecarIndexTier` slot and default to **`25%` of `OlapCapBytes()`** when `max_query_memory_bytes > 0` (unless overridden explicitly), while enforcing the unified instance-wide `EffectiveStandardTotalCapBytes()` ceiling.

### Background Maintenance Threads (`src/server/resource_scheduler.{hpp,cpp}`)

In `0.2.0`, `ResourceScheduler` uses at most **2 OS maintenance threads** (down from 6):
1. **`maint_coord_thread_`**: Single timer-wheel coordinator multiplexing the 5 `MaintenanceTaskId` slots — `HEALTH_SUMMARY` (runs inline), plus `AUTO_ANALYZE`, `PARTITION_MAINT`, `APPEND_ONLY_MAINT`, and `CAGG_REFRESH` (dispatched asynchronously onto `CooperativeScheduler` at `WorkloadTier::L2_OLAP` with atomic `in_flight` coalescing so slow tasks never head-of-line block other timers).
2. **`gc_thread_`**: Dedicated MVCC GC / RocksDB compaction thread so embedded defaults (`gc_interval_ms = 30000`) never eagerly spin up the `CooperativeScheduler` worker pool when idle and RocksDB compaction never competes with user OLAP for `olap_max_cores`.

*(Note: `pg_catalog.rocksql_scheduler_stats` retains `gc_thread_running` and `auto_analyze_thread_running` columns with "task enabled and coordinator active" semantics.)*

---

## 6. Shared MVCC Scan Execution (`SidecarScanHelper`)

`src/execution/operators/sidecar_scan_helper.{hpp,cpp}` unifies MVCC correctness across `vector_index_scan.cpp`, `bm25_index_scan.cpp`, `trigram_index_scan.cpp`, `spatial_index_scan.cpp`, and `graph_query_adapter.cpp`:

1. **`PrepareSidecarScanPrefix`**: Resolves effective physical `storage_id` for `txn.read_ts()` (detecting historical pre-`TRUNCATE` generations requiring fallback), records `storage_id -> table_id`, encodes `[tbl_prefix, tbl_upper)`, and acquires prefix `SIRead` locks under `SERIALIZABLE`.
2. **`TryCatchUpSidecar<ManagerT, IndexT>`**: O(1) `HasTableWritesAfter` fast-path skip; otherwise triggers single-flight cold reload if `EVICTED` and waits up to the AM's catch-up timeout GUC (`hnsw.catchup_timeout_ms`, `bm25.catchup_timeout_ms`, `trigram.catchup_timeout_ms`, `spatial.catchup_timeout_ms`, default `200 ms`) via `ScopedBlockingWait` with cooperative cancellation. Falls back cleanly on huge RYOW write sets (`> 65,536` rows), eviction/OOM, resync, or timeout.
3. **`VerifyAndFetchBaseRows`**: Batched `Transaction::MultiGet` MVCC verification, duplicate PK suppression, zero-column `COUNT(*)` projection, and vectorized residual filtering (`EvaluateResidualFilterBatch`).
4. **`ScanUncommittedTableRows`**: O(1) short-circuit when the txn has no uncommitted writes on the table; otherwise merges uncommitted inserts/updates and delete tombstones in O(W).
5. **`RunFullTableFallbackScan`**: Streams the authoritative row store with cooperative cancellation every batch and optional deferred filtering.
6. **`FinalizeTopKResults` / `EmitSidecarResultBatch`**: Saturating `limit + offset` arithmetic (`SaturatingAddU64`), `std::nth_element` / `std::sort` truncation, and standard `1,024`-row `DataChunk` emission.
