# Transactional Catalog

RockSQL stores all schema metadata natively inside RocksDB's UDT-enabled `cf_meta` (`0x03`) column family as compact binary Protobuf payloads, while segregating non-transactional runtime state (object IDs, `_rowid`, `SEQUENCE` counters, optimizer statistics, and deferred physical drop records) into non-UDT `cf_sys`. `Catalog` (`src/catalog/catalog.{hpp,cpp}`) is a slim facade coordinating four focused subsystems: `CatalogStore`, `SequenceManager`, `StatsManager`, and `DeferredDropQueue`, complemented by the open-closed `IndexAmDescriptor` registry and `VirtualCatalogRegistry`.

Related documentation:
- [Transactional DDL Engine](./ddl.md)
- [RocksDB Row Store](./row-store.md)
- [MVCC Transaction Engine](./transactions.md)
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Cost-Based Query Optimizer](../query/optimizer.md)

---

## 1. Persistent Catalog Storage Layout (`cf_meta` vs. `cf_sys`)

The binary Protobuf schema lives in `src/catalog/proto/catalog.proto` and is compiled strictly private inside `src/catalog/catalog_codec.cpp`—no `.pb.h` or Protobuf header is ever exposed to the rest of the engine (Rule 2g).

### 1.1 `cf_meta` (`0x03`): Transactional UDT Catalog Definitions

Keys in `cf_meta` have fixed 6-byte logical length (`KeyCodec::kMetaKeyBytes = 6`):
`[0x03][kind: 1B][object_id: 4B BE]` + RocksDB 8-byte UDT `commit_ts`.

| Tag (`KeyCodec`) | Object Kind | Protobuf Message (`catalog.proto`) | Contents |
|---|---|---|---|
| `'T'` (`kMetaTableKind`) | Table | `TableCatalogEntryPb` | Columns (`missing_default_value`, `default_seq_refs`), PK, indexes (`B-Tree`, `HNSW`, `BM25`, `Trigram`, `Graph`), `CHECK`, `FOREIGN KEY`, extended stats, `schema_history[]`, `storage_id` / `storage_history[]`, `columnar_replica` |
| `'S'` (`kMetaSchemaKind`) | Schema | `SchemaCatalogEntryPb` | `schema_id` (`public` = `1`), `schema_name` |
| `'V'` (`kMetaViewKind`) | View | `ViewCatalogEntryPb` | `query_sql`, output columns, `created_search_path`, dependency graph (`dep_table_ids`, `dep_view_ids`, `dep_table_cols`, `dep_type_ids`) |
| `'Y'` (`kMetaTypeKind`) | Composite Type | `CompositeTypeEntryPb` | `type_id` (`>= 20000`), `schema_name`, `type_name`, recursive `StructFieldPb[]` |
| `'Q'` (`kMetaSequenceKind`) | Sequence Definition | `SequenceCatalogEntryPb` | Type (`INT4`/`INT8`), `increment`, `min`/`max`/`start`, `cache_size`, `cycle`, `owned_by_table_id`/`owned_by_col_id` |

Because `0x03` mutations stage directly into `TxnWriteBuffer` (`ApplyMetaPut` / `ApplyMetaDelete`), catalog updates inherit savepoint undo logging, spill safety, and atomic WAL durability alongside `0x01`/`0x02` user rows.

### 1.2 `cf_sys` (Non-UDT): Non-Transactional Runtime State

| Key Pattern | Encoding | Owner Subsystem | Purpose |
|---|---|---|---|
| `seq:next_{table,index,seq,schema,view,type,stat}_id` | ASCII / 64-chunk HWM | `SequenceManager` | Monotonic object ID allocators (`kIdChunkSize = 64`) |
| `seq:rowid:<table_id>` | 1024-lease HWM | `SequenceManager` | Hidden `_rowid` allocator for keyless tables |
| `seq_val:<seq_id>` | `SequenceValueStatePb` | `SequenceManager` | User `SEQUENCE` high-water marks (never rewound on `ROLLBACK`) |
| `stats:<table_id>` | `TableStatsPb` | `StatsManager` | Single-column & extended optimizer statistics (`ANALYZE`) |
| `stats_mut:<table_id>` | 24B LE counter record | `StatsManager` | Persisted `AUTO-ANALYZE` committed modification counters |
| `gc_drop:<20-digit drop_id>` | `DeferredDropEntryPb` | `DeferredDropQueue` | Deferred `cf_data`/`cf_index` key ranges and retired sidecar artifact IDs (columnar, vector, text) |
| `next_columnar_replica_id` | 8B monotonic watermark | `CatalogStore` | Globally unique sidecar artifact / replica directory IDs |
| `meta:schemas_initialized` | `"1"` sentinel | `CatalogStore` | Startup bootstrap marker for built-in `"public"` schema |

---

## 2. `CatalogStore`: True MVCC Snapshots, Epochs & RYOW Cache

### 2.1 Immutable `CatalogSnapshot` & `committed_history_` MVCC Ring

Every committed catalog state is represented by an immutable `CatalogSnapshot` (`src/catalog/catalog_store.hpp`) holding:
- **Primary maps** (`ankerl::unordered_dense::map`): `tables_by_id`, `schemas_by_id`, `views_by_id`, `types_by_id`, `sequences_by_id`.
- **Derived `O(1)` lookup maps**: `table_id_by_name`, `index_loc_by_name`, `ext_stat_loc_by_name`, `pk_table_id_by_name`, `schema_id_by_name`, `view_id_by_name`, `type_id_by_name`, `seq_id_by_name`, and reverse FK index `referencing_fks_by_target_id`.
- **Monotonic epoch trackers**: global `ddl_epoch`, `schema_ddl_epoch`, per-view `view_schema_epochs`, and per-table `TableEpochPair { schema_epoch, replica_epoch }`.

`CatalogStore` maintains a strictly `commit_ts`-sorted ring `std::deque<VersionedCatalogSnapshot> committed_history_` guarded by a **64-stripe `alignas(128)` `std::shared_mutex` reader lock** (`snapshot_stripes_[0..63]`): readers acquire a single thread-hashed stripe in shared mode (eliminating multi-core cache-line ping-pong on OLTP point lookups), while rare DDL writers acquire all 64 stripes exclusively in ascending `0..63` order:

```text
  committed_history_ (ascending commit_ts; back() = latest committed)
  ┌─────────────────────────┐   ┌─────────────────────────┐   ┌─────────────────────────┐
  │ commit_ts = 0           │   │ commit_ts = 42          │   │ commit_ts = 89          │
  │ CatalogSnapshot (v0)    │──▶│ CatalogSnapshot (v1)    │──▶│ CatalogSnapshot (v2)    │
  └─────────────────────────┘   └─────────────────────────┘   └─────────────────────────┘
         ▲                                                           ▲
         │ Pruned when next.commit_ts <= OldestActiveReadTs()        │ latest_ddl_commit_ts_ = 89
```

- **Fast-path non-DDL reads**: `IsHistoricalSnapshot(viewer_txn)` performs a single lock-free `acquire` load comparing `viewer_txn->read_ts() < latest_ddl_commit_ts_`. When `false` and `!viewer_txn->HasMetaWrites()`, `VisibleSnapshot()` returns `committed_history_.back().snapshot` in `O(1)`.
- **Historical MVCC reads**: Long-running `REPEATABLE READ` / `SERIALIZABLE` snapshots with `read_ts < latest_ddl_commit_ts_` binary-search `committed_history_` for the newest snapshot with `commit_ts <= read_ts`, observing the exact table/view/type/schema definitions that existed at their snapshot timestamp.
- **Snapshot history pruning**: On DDL commit (via `SetOldestActiveReadTsCallback`, calling `TxnManager::OldestActiveReadTsExcluding(txn_id)` strictly outside `snapshot_stripes_`) and on background GC / `VACUUM` (`Catalog::PruneSnapshotHistory(safe_gc_ts)`), front snapshots whose immediate successor satisfies `next.commit_ts <= safe_gc_ts` are popped—so idle databases retain strictly 1 snapshot.
- **Incremental derived-index maintenance**: Startup bootstrap (`LoadFromDisk()`) calls `RebuildDerivedIndexes()` once. All runtime RYOW overlays and DDL commits shallow-copy `*committed` (zero `TableCatalogEntry` deep copies) and invoke `ApplyObjectDelta()` / two-pass `ApplyIncrementalMetaDelta(deltas)` (Pass 1 removes old derived-index entries and updates primary maps; Pass 2 validates cross-namespace uniqueness and inserts new derived-index entries, cleanly handling atomic swap renames in `O(delta size)`).

### 2.2 Per-Table `TableEpochPair` Separation

`TableEpochPair { uint64_t schema_epoch; uint64_t replica_epoch; }` decouples breaking schema DDL from online columnar replica changes:
- **`schema_epoch`**: Bumped on any schema, column, index, constraint, rename, or `TRUNCATE` mutation (and also bumped on any live parent table when a child table adds/alters/drops an outgoing FK so cached parent DML plans refresh pre-bound FK cascade metadata). Governs `CheckTableWriteCompatible()`, `IsTableStatsVisibleForTxn()`, and plan invalidation.
- **`replica_epoch`**: Bumped alone (with `schema_epoch` unchanged) when `ALTER TABLE SET/RESET (columnar_replica ...)` modifies strictly `columnar_replica` metadata (verified defensively by `TableDiffersOnlyInColumnarReplica()`). Invalidates compiled query plans so `PlanCacheManager` picks up or drops columnar scans without aborting concurrent `REPEATABLE READ` / `SERIALIZABLE` OLTP writers (`40001`) or hiding table statistics.

### 2.3 TSan-Safe Per-Transaction RYOW Cache & Abort Eviction

When an active transaction has uncommitted `0x03` metadata writes (`txn->HasMetaWrites()`), `CatalogStore::GetOrBuildRyowSnapshot()` overlays `txn->ForEachMetaWriteIncludingStatement()` onto the base snapshot and caches the resulting `std::shared_ptr<const CatalogSnapshot>` in `ryow_cache_` (guarded by leaf `ryow_cache_mu_`), keyed by `txn_id` and validated in `O(1)` by `(meta_mutation_epoch, base_ddl_epoch)`. Guarding `ryow_cache_` with `ryow_cache_mu_` ensures parallel `CooperativeScheduler` workers sharing one uncommitted DDL `Transaction*` are 100% TSan-safe.

On commit, `ValidateStageAndCommitDdl()` erases `txn_id` from `ryow_cache_`. On explicit `Abort()` or RAII `~Transaction()` auto-abort, `TxnManager` invokes its registered `PostAbortCallback` (`CatalogStore::OnTxnAborted(txn_id)`) strictly when `HasMetaWrites()` was true—zero overhead for non-DDL transactions and zero cache leaks on aborted DDL.

---

## 3. Open-Closed 5-AM Index Metadata (`src/catalog/index_am.{hpp,cpp}`)

RockSQL supports five index access methods — `B-Tree` (`403`), `HNSW` (`600`), `BM25` (`601`), `Trigram` (`602`), and `Graph` (`603`) — while keeping `src/catalog/catalog_types.hpp` closed for modification (Rule 3f):

- **`IndexCatalogEntry` & `CreateIndexRequest`**: Lift `uint64_t sidecar_artifact_id = 0` directly onto the catalog entry and hold AM-specific parameters behind an immutable `std::shared_ptr<const IndexAmSpec> am_spec` (`nullptr` for B-Tree), accessed via zero-`dynamic_cast` `SpecAs<T>()` (`HnswIndexSpec`, `Bm25IndexSpec`, `TrigramIndexSpec`, `GraphIndexSpec` live in `src/catalog/index_am.hpp`). Protobuf `catalog.proto` fields stay 100% wire/disk-compatible via `CatalogCodec`.
- **`IndexAmDescriptor` Registry**: Static lookup table (`GetIndexAmDescriptor`, `ParseIndexAccessMethod`, `AllIndexAmDescriptors`) centralizing SQL/display names, `pg_am.oid`, optional `SidecarKind`, capability flags (`supports_unique`, `supports_ordering`, `supports_with_options`, `supports_opclass`, key arity), extra-referenced-column dependency hooks (for `weight_col`/`label_col`), and `pg_get_indexdef` / `reloptions` formatters across `pg_catalog`, `bind_ddl_index.cpp`, `catalog_ddl_*`, `ddl_executor.cpp`, and `alter_table_*`.

---

## 4. `CatalogView`, Statistics Visibility & Commit-Time Validation

### 4.1 `CatalogView` & Explicit `search_path`

`CatalogView` (`src/catalog/catalog.hpp`) is a zero-allocation value handle pairing `(const Catalog*, Transaction*, std::span<const std::string> search_path, bool use_latest_committed)`. Its constructor from `const Catalog*` is deliberately `explicit` so `Binder`, `Planner`, `Optimizer`, MDL, DDL, and virtual `pg_catalog` scans never drop an active transaction or session `search_path`. An explicitly empty `search_path` (`SET search_path = ''`) is preserved verbatim without falling back to `{"$user", "public"}` (`current_schema() -> NULL`, unqualified `CREATE TABLE -> 3F000`).

`WithLatestCommitted()` delegates to `CatalogStore::LatestSnapshotWithRyow(txn)`, used strictly by pre-`BeginStatement()` `READ COMMITTED` MDL target collection before `txn->read_ts_` is refreshed.

### 4.2 `IsTableStatsVisibleForTxn` & `CheckTableWriteCompatible`

- **`Catalog::IsTableStatsVisibleForTxn(table_id, viewer_txn)`**: Guards `GetTableStats()` and `GetLiveTableStats()` against stale or cross-schema statistics. Returns `false` if `viewer_txn->ddl_journal().HasClearedStatsForTable(table_id)`, or (for historical snapshots) if `effective_storage_id()` or `TableEpochPair::schema_epoch` diverged between `visible` and `latest` (ignoring pure `replica_epoch` bumps).
- **`CatalogStore::CheckTableWriteCompatible()`**: Always `Status::Ok()` under `READ COMMITTED`. Under `REPEATABLE READ` / `SERIALIZABLE`, fast-paths in `O(1)` when `!IsHistoricalSnapshot(&txn)`; otherwise compares `base->table_epochs[tid].schema_epoch` against `latest->table_epochs[tid].schema_epoch` and raises SQLSTATE `40001` if the table was dropped or altered after `txn.read_ts()` (ignoring `replica_epoch`-only updates).

### 4.3 Commit-Time Validation (`ValidateStageAndCommitDdl`)

Executed under `TxnManager`'s solo DDL barrier before writing RocksDB:

```text
  ValidateStageAndCommitDdl() Execution Sequence (under TxnManager Solo DDL Barrier)
  ┌────────────────────────────────────────────────────────────────────────────────┐
  │ 1. Sample (committed, base_snap) under shared_lock(snapshot_stripes_[stripe])  │
  │ 2. Non-RC optimistic conflict check on mutated/deleted 0x03 objects (40001)    │
  │ 3. Shallow-copy *committed -> next_snap; ghost-delete suppression; stamp       │
  │    pending_*_commit_ts_stamp -> effective_commit_ts; update TableEpochPair     │
  │ 4. ApplyIncrementalMetaDelta() + cross-object referential guards (schema,      │
  │    custom types, outgoing/reverse FKs, views, OWNED BY sequences)              │
  │ 5. Acquire sorted SequenceManager::CommitLockGuard (rowid -> seq ascending)    │
  │ 6. Stage cf_meta UDT puts/deletes + cf_sys stats deletes + gc_drop:<id>        │
  │ 7. Invoke write_and_publish_fn(): SSI Validate -> WriteBatch -> VisibleTs      │
  │ 8. seq_guard.ApplyCommitted()  [BEFORE snapshot swap so nextval sees new slot] │
  │ 9. QuerySafeGcTsForCommit() outside stripes -> exclusive lock stripes[0..63]:  │
  │    push next_snap -> store latest_ddl_commit_ts_ -> store ddl_epoch_ -> prune  │
  │ 10. drop_queue_->OnCommitted() -> StatsManager updates -> erase ryow_cache_    │
  └────────────────────────────────────────────────────────────────────────────────┘
```

If `is_snapshot_isolated` and `base_snap != committed`, referential violations caused by concurrent DDL convert cleanly to `40001` (`SERIALIZATION_FAILURE`); otherwise they return the exact PostgreSQL SQLSTATE (`2BP01`, `3F000`, `42P01`, `42704`, `42830`).

### 4.4 Catalog Subsystem Lock Hierarchy

```text
  LockManager MDL
    -> [TxnManager Active Leader Role]
      -> SequenceManager::CommitLockGuard (RowIdSlot::refill_mu asc -> SeqSlot::refill_mu asc)
      -> CatalogStore::snapshot_stripes_[0..63] (64x alignas(128) leaf shared_mutex; writers lock asc)
      -> CatalogStore::ryow_cache_mu_           (leaf mutex; never nested with snapshot_stripes_)
      -> CatalogStore::replica_id_mu_           (leaf mutex; guards next_columnar_replica_id_)
      -> DeferredDropQueue::mu_                 (leaf std::shared_mutex; released BEFORE WriteBatch I/O)
      -> StatsManager::persist_mu_
           -> StatsManager::mu_                 (leaf std::shared_mutex)
           -> StatsManager::mutation_shards_[tid & 63].mu  (released BEFORE slot->overlay_mu)
           -> AtomicTableMutationSlot::overlay_mu          (leaf mutex)
```

---

## 5. `StatsManager`, `DeferredDropQueue` & Lock-Free `SequenceManager`

### 5.1 `StatsManager` (`src/catalog/stats_manager.{hpp,cpp}`)

Persists binary Protobuf `TableStatsPb` (`cf_sys["stats:<tid>"]`) alongside 64 cache-line-aligned `MutationShard`s tracking post-commit `AUTO-ANALYZE` triggers and online cardinality deltas (`live_row_delta`, leading-PK `live_min_pk_suffix` / `live_max_pk_suffix`):
- **Non-sync counter persistence**: `FlushDirtyMutationCounters()` periodically flushes dirty slots as compact 24-byte LE records (`kStatsMutRecordBytes = 24`: `total_modifications`, `analyzed_at_modifications`, `live_row_delta`) to `cf_sys["stats_mut:<tid>"]` with `sync_wal = false`.
- **Linearizable `ANALYZE` handoff (`AnalyzeStatsScope`)**: `BeginAnalyze(table_id)` runs strictly **before** `TxnManager::Begin()` opens the `ANALYZE` `REPEATABLE READ` snapshot so concurrent commits with `commit_ts > analyzed_read_ts` buffer into `pending_analyze_deltas` (up to `kMaxPendingAnalyzeDeltas = 4096`). When `UpdateTableStats()` completes, it overlays only deltas with `commit_ts > analyzed_read_ts` onto the fresh `TableStats` and bumps `stats_versions_[table_id]`.
- **`AUTO-ANALYZE` due rule**: Triggered when `pending_modifications >= auto_analyze_threshold + floor(auto_analyze_scale_factor * baseline_rows)` (defaults `50` and `0.1`). Tables larger than `analyze_sampling_threshold_bytes` (`4 MiB`) automatically use bounded multi-bucket range sampling.

### 5.2 `DeferredDropQueue` (`src/catalog/deferred_drop_queue.{hpp,cpp}`)

Prevents `DROP TABLE`, `DROP INDEX`, `TRUNCATE`, and `ALTER TABLE` rewrites from destroying data needed by active MVCC snapshots:
- At DDL commit, `StageDeferredDrop()` serializes a `DeferredDropEntryPb` (`drop_id`, `drop_ts = effective_commit_ts`, `ranges[]`, and retired sidecar artifact IDs across Columnar, HNSW Vector, BM25/Trigram Text, and CSR/CSC Graph engines) into `cf_sys["gc_drop:<20-digit drop_id>"]` in the **same atomic WAL batch** as the `cf_meta` mutation.
- During background GC / `VACUUM`, `Reclaim(safe_gc_ts)` executes in 4 lock-safe phases (`mu_` is never held across RocksDB I/O):
  1. Snapshot entries with `drop_ts <= safe_gc_ts` under shared `mu_`.
  2. Release `mu_` and execute one atomic `WriteBatch` containing `DeleteRangeUdt(start, end, max(safe_gc_ts, FullHistoryTsLow()))` plus `DeleteSys("gc_drop:<id>")`.
  3. Erase reclaimed IDs from `pending_drops_` under unique `mu_`.
  4. Invoke `sidecar_drop_cb_(kind, artifact_id)` strictly **after** `DeleteSys` commits and with zero locks held so retired sidecar directories unlink crash-safely via `SidecarCoordinator`.

### 5.3 Lock-Free `SequenceManager` (`src/catalog/sequence_manager.{hpp,cpp}`)

Manages all non-transactional monotonic IDs and sequence runtimes in `cf_sys`:
- **7 Chunked Object-ID Allocators** (`id_mu_`, `kIdChunkSize = 64`): `table`, `index`, `seq`, `schema`, `view`, `type` (starting at `kFirstUserTypeId = 20000`), and `stat`. Chunk rollovers persist immediately so IDs never collide after aborted DDL or crashes.
- **64-Shard Lock-Free Packed-CAS Leases**: Both `_rowid` slots (`rowid_shards_[tid & 63]`, default lease `1024`) and user `SEQUENCE` slots (`seq_shards_[sid & 63]`, default lease `256`, capped at `1 << 30`, overflow-safe `__int128` stepping) pack their active lease into a single 64-bit atomic word:

```text
  63                          32 31                         1   0
 ┌──────────────────────────────┬─────────────────────────────┬───┐
 │         version (32b)        │       remaining (31b)       │ A │  A = active (1b)
 └──────────────────────────────┴─────────────────────────────┴───┘
```

- **Hot path (`NextValFastById` / `AllocateRowIdFastById`)**: Acquires only a `shared_lock` on 1 of 64 shards to fetch the `shared_ptr` slot (bypassing `CatalogStore::snapshot_stripes_`), then claims the next value via a single lock-free CAS decrementing `remaining`—zero per-slot mutexes and zero RocksDB writes for the entire durable lease.
- **Cold path & DDL coordination (`CommitLockGuard`)**: Lease refills, `SetVal`, and `ALTER/DROP SEQUENCE` acquire `slot->refill_mu` (sorted ascending during `AcquireCommitLocks()`), atomically invalidate `lease_state` (`active = 0, version + 1`), reconcile consumed values, and persist `cf_sys`.

---

## 6. `VirtualCatalogRegistry` (`pg_catalog.*` Introspection)

`VirtualCatalogRegistry` (`src/catalog/pg_catalog_virtual.hpp`, `src/catalog/pg_catalog/`) exposes **37** PostgreSQL-compatible system catalogs and live RockSQL telemetry views without consuming RocksDB keyspace or table IDs. Each `VirtualTable` pairs a canonical name, `std::span<const VirtualColumnDef>`, a cardinality estimator, and an optional row materializer supporting 0-column pruning (`SELECT COUNT(*)`).

| Module (`src/catalog/pg_catalog/`) | Registered Relations / Helpers |
|---|---|
| `pg_live_catalog_tables.cpp` (10 live schema tables) | `pg_namespace`, `pg_type`, `pg_class`, `pg_attribute`, `pg_index`, `pg_attrdef`, `pg_constraint`, `pg_views`, `pg_sequence`, `pg_depend` |
| `rocksql_telemetry_views.cpp` (15 live runtime & telemetry views) | `pg_stat_activity`, `pg_locks`, `pg_statistic_ext`, `pg_stats_ext`, plus 11 `rocksql_*` views: `rocksql_memory_pools`, `rocksql_storage_stats`, `rocksql_spill_stats`, `rocksql_scheduler_stats`, `rocksql_columnar_replicas`, `rocksql_vector_indexes`, `rocksql_text_indexes`, `rocksql_notify_stats`, `rocksql_copy_stats`, `rocksql_log_stats`, `rocksql_flight_recorder` |
| `static_tables.cpp` (3 static tables) | `pg_am` (`heap`=2, `btree`=403, `hnsw`=600, `bm25`=601, `trigram`=602, `graph`=603 via `AllIndexAmDescriptors()`), `pg_collation` (`default`=100), `pg_roles` (`rocksql`=10) |
| `empty_views.cpp` (9 schema-only views) | `pg_inherits`, `pg_tablespace`, `pg_publication`, `pg_publication_namespace`, `pg_publication_rel`, `pg_policy`, `pg_rewrite`, `pg_trigger`, `pg_rules` |
| `pg_formatters.cpp` | `FormatPgTypeName`, `LookupPgTypeOidByName`, `FormatPgIndexDef`, `FormatPgConstraintDef`, `FormatPgViewDef`, `IsPgRelationVisible`, `IsPgRelationPublishable`, `EncodeNumericTypmod` |

### Deterministic Virtual OID Ranges

| Object Kind | Helper Function | OID Formula / Range |
|---|---|---|
| Static system schemas / AM / owner | Constants | `pg_catalog = 11`, `public = 2200`, `owner = 10`, `heap = 2`, `btree = 403`, `hnsw = 600`, `bm25 = 601`, `trigram = 602`, `graph = 603`, `default collation = 100` |
| User Table | `PgTableOid(table_id)` | `16,384 + table_id` |
| Explicit Primary Key Index | `PgPkIndexOid(table_id)` | `100,000,000 + table_id` |
| View | `PgViewOid(view_id)` | `200,000,000 + view_id` (reversible via `DecodePgViewOid`) |
| User Schema (`schema_id > 1`) | `PgSchemaOid(schema_id)` | `300,000,000 + schema_id` (`schema_id == 1` maps to `2200`) |
| Sequence | `PgSequenceOid(seq_id)` | `500,000,000 + seq_id` (reversible via `DecodePgSequenceOid`) |
| Secondary / Unique Index | `PgIndexOid(index_id)` | `1,000,000,000 + index_id` |
| Extended Statistic | `PgStatisticExtOid(stat_id)` | `1,500,000,000 + stat_id` |
| `pg_attrdef` / `pg_constraint` (`p`/`u`/`c`/`f`) | `PgAttrdefOid` / `Pg*ConstraintOid` | 64-bit disjoint prefixes `(1..5 << 40) + (table_id << 16) + sub_id` |
