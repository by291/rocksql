# Catalog & Transactional DDL

RockSQL stores all schema metadata natively inside RocksDB's UDT-enabled `cf_meta` (`0x03`) column family as compact binary Protobuf payloads, while segregating non-transactional runtime state (object IDs, `_rowid`, `SEQUENCE` counters, optimizer statistics, and deferred physical drop records) into non-UDT `cf_sys`. Every DDL statement executes transactionally through `TxnWriteBuffer` and `TxnDdlJournal`, supporting `BEGIN; ... SAVEPOINT; ROLLBACK; COMMIT;` with true MVCC catalog snapshots, `O(1)` metadata-only schema evolution, `O(1)` `TRUNCATE TABLE`, online non-blocking columnar replica backfills, and full PostgreSQL `pg_catalog` introspection.

> **Related Documents:** [Architecture](architecture.md) · [Storage Engine](storage-engine.md) · [Columnar Engine](columnar-engine.md) · [Transactions & Concurrency](transactions-and-concurrency.md) · [Query Optimizer](query-optimizer.md) · [Server & Wire Protocol](server-and-wire-protocol.md)

---

## 1. Persistent Catalog Storage Layout (`cf_meta` vs. `cf_sys`)

The binary Protobuf schema lives in `src/catalog/proto/catalog.proto` and is compiled strictly private inside `src/catalog/catalog_codec.cpp`—no `.pb.h` or Protobuf header is ever exposed to the rest of the engine.

### 1.1 `cf_meta` (`0x03`): Transactional UDT Catalog Definitions

Keys in `cf_meta` have fixed 6-byte logical length (`KeyCodec::kMetaKeyBytes = 6`):
`[0x03][kind: 1B][object_id: 4B BE]` + RocksDB 8-byte UDT `commit_ts`.

| Tag (`KeyCodec`) | Object Kind | Protobuf Message (`catalog.proto`) | Contents |
|---|---|---|---|
| `'T'` (`kMetaTableKind`) | Table | `TableCatalogEntryPb` | Columns (`missing_default_value`, `default_seq_refs`), PK, indexes, `CHECK`, `FOREIGN KEY`, extended stats, `schema_history[]`, `storage_id` / `storage_history[]`, `columnar_replica` |
| `'S'` (`kMetaSchemaKind`) | Schema | `SchemaCatalogEntryPb` | `schema_id` (`public` = `1`), `schema_name` |
| `'V'` (`kMetaViewKind`) | View | `ViewCatalogEntryPb` | `query_sql`, output columns, `created_search_path`, dependency graph (`dep_table_ids`, `dep_view_ids`, `dep_table_cols`, `dep_type_ids`) |
| `'Y'` (`kMetaTypeKind`) | Composite Type | `CompositeTypeEntryPb` | `type_id` (`>= 20000`), `schema_name`, `type_name`, recursive `StructFieldPb[]` |
| `'Q'` (`kMetaSequenceKind`) | Sequence Definition | `SequenceCatalogEntryPb` | Type (`INT4`/`INT8`), `increment`, `min`/`max`/`start`, `cache_size`, `cycle`, `owned_by_table_id`/`owned_by_col_id` |

Because `0x03` mutations stage directly into `TxnWriteBuffer` (`ApplyMetaPut` / `ApplyMetaDelete`), DDL inherits savepoint undo logging, spill safety, and atomic WAL durability alongside `0x01`/`0x02` user rows.

### 1.2 `cf_sys` (Non-UDT): Non-Transactional Runtime State

| Key Pattern | Encoding | Owner Subsystem | Purpose |
|---|---|---|---|
| `seq:next_{table,index,seq,schema,view,type,stat}_id` | ASCII / 64-chunk HWM | `SequenceManager` | Monotonic object ID allocators (`kIdChunkSize = 64`) |
| `seq:rowid:<table_id>` | 1024-lease HWM | `SequenceManager` | Hidden `_rowid` allocator for keyless tables |
| `seq_val:<seq_id>` | `SequenceValueStatePb` | `SequenceManager` | User `SEQUENCE` high-water marks (never rewound on `ROLLBACK`) |
| `stats:<table_id>` | `TableStatsPb` | `StatsManager` | Single-column & extended optimizer statistics (`ANALYZE`) |
| `stats_mut:<table_id>` | Mutation counter | `StatsManager` | Persisted `AUTO-ANALYZE` committed modification counters |
| `gc_drop:<20-digit drop_id>` | `DeferredDropEntryPb` | `DeferredDropQueue` | Deferred `cf_data`/`cf_index` key ranges and retired columnar replica IDs |
| `next_columnar_replica_id` | 8B monotonic watermark | `CatalogStore` | Globally unique columnar replica directory IDs (`r_<id>`) |
| `meta:schemas_initialized` | `"1"` sentinel | `CatalogStore` | Startup bootstrap marker for built-in `"public"` schema |

---

## 2. `CatalogStore`: True MVCC Snapshots, Epochs & RYOW Cache

`Catalog` (`src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`) is a slim facade over four subsystems: `CatalogStore`, `SequenceManager`, `StatsManager`, and `DeferredDropQueue`.

### 2.1 Immutable `CatalogSnapshot` & `committed_history_` MVCC Ring

Every committed catalog state is represented by an immutable `CatalogSnapshot` (`src/catalog/catalog_store.hpp`) holding:
- **Primary maps** (`ankerl::unordered_dense::map`): `tables_by_id`, `schemas_by_id`, `views_by_id`, `types_by_id`, `sequences_by_id`.
- **Derived `O(1)` lookup maps**: `table_id_by_name`, `index_loc_by_name`, `ext_stat_loc_by_name`, `pk_table_id_by_name`, `schema_id_by_name`, `view_id_by_name`, `type_id_by_name`, `seq_id_by_name`, and reverse FK index `referencing_fks_by_target_id`.
- **Monotonic epoch trackers**: global `ddl_epoch`, `schema_ddl_epoch`, per-view `view_schema_epochs`, and per-table `TableEpochPair { schema_epoch, replica_epoch }`.

`CatalogStore` maintains a strictly `commit_ts`-sorted ring `std::deque<VersionedCatalogSnapshot> committed_history_` guarded by a **64-stripe `alignas(128)` `std::shared_mutex` reader lock** (`snapshot_stripes_[0..63]`): readers acquire a single thread-hashed stripe in shared mode (eliminating multi-core cache-line ping-pong on OLTP point lookups), while rare DDL writers acquire all 64 stripes exclusively in ascending `0..63` order:

```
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
- **Incremental derived-index maintenance**: Startup bootstrap (`LoadFromDisk()`) calls `RebuildDerivedIndexes()` once. All runtime RYOW overlays and DDL commits shallow-copy `*committed` (zero `TableCatalogEntry` deep copies) and invoke `ApplyObjectDelta()` / two-pass `ApplyIncrementalMetaDelta(deltas)`:
  - *Pass 1*: Remove old derived-index entries for every modified/deleted object and update primary maps.
  - *Pass 2*: Validate cross-namespace `(schema, name)` uniqueness and insert new derived-index entries for every surviving upserted object.
  Two-pass delta application handles multi-object swaps in a single transaction (e.g., `ALTER TABLE a RENAME TO tmp; ALTER TABLE b RENAME TO a; ALTER TABLE tmp RENAME TO b;`) in `O(delta size)`.

### 2.2 Per-Table `TableEpochPair` Separation

`TableEpochPair { uint64_t schema_epoch; uint64_t replica_epoch; }` decouples breaking schema DDL from online columnar replica changes:
- **`schema_epoch`**: Bumped on any schema, column, index, constraint, rename, or `TRUNCATE` mutation (and also bumped on any live parent table when a child table adds/alters/drops an outgoing FK so cached parent DML plans refresh pre-bound FK cascade metadata). Governs `CheckTableWriteCompatible()`, `IsTableStatsVisibleForTxn()`, and plan invalidation.
- **`replica_epoch`**: Bumped alone (with `schema_epoch` unchanged) when `ALTER TABLE SET/RESET (columnar_replica ...)` modifies strictly `columnar_replica` metadata (verified defensively by `TableDiffersOnlyInColumnarReplica()`). Invalidates compiled query plans so `PlanCacheManager` picks up or drops columnar scans without aborting concurrent `REPEATABLE READ` / `SERIALIZABLE` OLTP writers (`40001`) or hiding table statistics.

### 2.3 TSan-Safe Per-Transaction RYOW Cache & Abort Eviction

When an active transaction has uncommitted `0x03` metadata writes (`txn->HasMetaWrites()`), `CatalogStore::GetOrBuildRyowSnapshot()` overlays `txn->ForEachMetaWriteIncludingStatement()` onto the base snapshot and caches the resulting `std::shared_ptr<const CatalogSnapshot>` in `ryow_cache_` (guarded by leaf `ryow_cache_mu_`), keyed by `txn_id` and validated in `O(1)` by `(meta_mutation_epoch, base_ddl_epoch)`. Guarding `ryow_cache_` with `ryow_cache_mu_` ensures parallel `CooperativeScheduler` workers sharing one uncommitted DDL `Transaction*` are 100% TSan-safe.

On commit, `ValidateStageAndCommitDdl()` erases `txn_id` from `ryow_cache_`. On explicit `Abort()` or RAII `~Transaction()` auto-abort, `TxnManager` invokes its registered `PostAbortCallback` (`CatalogStore::OnTxnAborted(txn_id)`) strictly when `HasMetaWrites()` was true—zero overhead for non-DDL transactions and zero cache leaks on aborted DDL.

---

## 3. `CatalogView`, Statistics Visibility & Concurrency Guards

### 3.1 `CatalogView` & Explicit `search_path`

`CatalogView` (`src/catalog/catalog.hpp`) is a zero-allocation value handle pairing `(const Catalog*, Transaction*, std::span<const std::string> search_path, bool use_latest_committed)`. Its constructor from `const Catalog*` is deliberately `explicit` so `Binder`, `Planner`, `Optimizer`, MDL, DDL, and virtual `pg_catalog` scans never drop an active transaction or session `search_path`. An explicitly empty `search_path` (`SET search_path = ''`) is preserved verbatim without falling back to `{"$user", "public"}` (`current_schema() -> NULL`, unqualified `CREATE TABLE -> 3F000`).

`WithLatestCommitted()` delegates to `CatalogStore::LatestSnapshotWithRyow(txn)`, used strictly by pre-`BeginStatement()` `READ COMMITTED` MDL target collection before `txn->read_ts_` is refreshed.

### 3.2 `IsTableStatsVisibleForTxn`

`Catalog::IsTableStatsVisibleForTxn(table_id, viewer_txn)` (`src/catalog/catalog.cpp`) guards `GetTableStats()` and `GetLiveTableStats()` against stale or cross-schema statistics:
- Returns `false` if `viewer_txn->ddl_journal().HasClearedStatsForTable(table_id)` (e.g., same-transaction `TRUNCATE` or rewrite).
- If `viewer_txn` is a historical snapshot (`IsHistoricalSnapshot`) or has `0x03` writes, atomically samples `{visible, latest}` via `VisibleAndCommittedSnapshots()`: returns `false` if the table is absent from either snapshot, or (for historical snapshots) if `effective_storage_id()` or `TableEpochPair::schema_epoch` diverged between `visible` and `latest` (ignoring pure `replica_epoch` bumps).

### 3.3 `CheckTableWriteCompatible` & Commit-Time DDL Referential Guards

- **Write-compatibility check (`CatalogStore::CheckTableWriteCompatible`)**: Always `Status::Ok()` under `READ COMMITTED`. Under `REPEATABLE READ` / `SERIALIZABLE`, fast-paths in `O(1)` when `!IsHistoricalSnapshot(&txn)`; otherwise compares `base->table_epochs[tid].schema_epoch` against `latest->table_epochs[tid].schema_epoch` and raises SQLSTATE `40001` (`SERIALIZATION_FAILURE`) if the table was dropped or altered after `txn.read_ts()` (strictly ignoring `replica_epoch`-only updates).
- **Optimistic DDL validation & cross-object referential guards (`CatalogStore::ValidateStageAndCommitDdl`)**: Executed under `TxnManager`'s solo DDL barrier before writing RocksDB:
  1. **Snapshot-isolated object conflict check**: For non-`READ_COMMITTED` transactions where `base_snap != committed`, rejects with `40001` if any `0x03` object mutated or deleted by the transaction changed or was dropped between `base_read_ts` and `committed`.
  2. **Ghost-delete suppression**: Drops tombstones for never-committed objects (`CREATE X; DROP X; COMMIT;`) so no phantom `cf_meta` tombstones enter RocksDB.
  3. **Commit-timestamp stamping**: Stamps transient `pending_min_compatible_read_ts_stamp`, `pending_not_null_commit_ts_stamp`, `IndexCatalogEntry::pending_commit_ts_stamp`, `CheckConstraintDef::pending_commit_ts_stamp`, `ForeignKeyConstraintDef::pending_commit_ts_stamp`, and `StorageGenerationEntry::pending_commit_ts_stamp` to `effective_commit_ts` before encoding `cf_meta` bytes.
  4. **Cross-namespace uniqueness & referential integrity on `next_snap`**:
     - Every surviving table, index, extended stat, view, composite type, and sequence must belong to a live schema in `next_snap`.
     - Every column/composite-type field custom type OID must still exist.
     - Every outgoing FK on a created/altered table must reference a live parent table with a covering PK/UNIQUE key (`HasCoveringUniqueKey`), and every surviving reverse FK targeting an altered table must remain covered.
     - Every view dependency (`dep_table_ids`, `dep_view_ids`, `dep_type_ids`) and sequence `owned_by_table_id` must exist.
     - Any dropped or renamed schema must have zero surviving dependent objects (and renamed schemas must have zero views depending on objects inside them).
     - Any dropped table, view, or composite type must have zero surviving referencing FKs, owned sequences, dependent views, or dependent columns/fields.
     - If `is_snapshot_isolated` and `base_snap != committed`, referential violations caused by concurrent DDL convert cleanly to `40001` (`SERIALIZATION_FAILURE`); otherwise they return the exact PostgreSQL SQLSTATE (`2BP01`, `3F000`, `42P01`, `42704`, `42830`).
  5. **Atomic publication order**: Acquires sorted `SequenceManager::CommitLockGuard`, stages `cf_meta` UDT writes + `cf_sys` stats deletes + `cf_sys["gc_drop:<id>"]` entries, executes `write_and_publish_fn` (`ValidateCommit` -> `WriteBatch` -> `watermark_->Complete` -> `FinalizeCommit`), applies `SequenceManager` slots (`ApplyCommitted()`) **strictly before** pushing `next_snap` onto `committed_history_` and updating `latest_ddl_commit_ts_` / `ddl_epoch_` / `schema_ddl_epoch_`, then publishes `DeferredDropQueue::OnCommitted()`, updates `StatsManager`, and evicts `ryow_cache_[txn_id]`.

```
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

### 3.4 Catalog Subsystem Lock Hierarchy

Every lock inside `src/catalog/` forms a strict acyclic DAG below `TxnManager`'s active commit leader role and `LockManager` MDL:

```
  LockManager MDL
    -> [TxnManager Active Leader Role]
      -> SequenceManager::CommitLockGuard (RowIdSlot::refill_mu asc -> SeqSlot::refill_mu asc)
      -> CatalogStore::snapshot_stripes_[0..63] (64x alignas(128) leaf shared_mutex; writers lock asc; never nests I/O or GC)
      -> CatalogStore::ryow_cache_mu_           (leaf mutex; never nested with snapshot_stripes_)
      -> CatalogStore::replica_id_mu_     (leaf mutex; guards next_columnar_replica_id_)
      -> DeferredDropQueue::mu_           (leaf std::shared_mutex; released BEFORE WriteBatch I/O)
      -> StatsManager::persist_mu_
           -> StatsManager::mu_           (leaf std::shared_mutex)
           -> StatsManager::mutation_shards_[tid & 63].mu  (released BEFORE slot->overlay_mu)
           -> AtomicTableMutationSlot::overlay_mu          (leaf mutex)
```

### 3.5 `StatsManager`: Sharded Online Deltas & `ANALYZE` Linearization

`StatsManager` (`src/catalog/stats_manager.hpp`, `src/catalog/stats_manager.cpp`) persists binary Protobuf `TableStatsPb` (`cf_sys["stats:<tid>"]`) alongside 64 cache-line-aligned `MutationShard`s tracking post-commit `AUTO-ANALYZE` triggers and online cardinality deltas (`live_row_delta`, leading-PK `live_min_pk_suffix` / `live_max_pk_suffix`):
- **Non-sync counter persistence**: `FlushDirtyMutationCounters()` periodically flushes dirty slots as compact 24-byte LE records (`kStatsMutRecordBytes = 24`: `total_modifications`, `analyzed_at_modifications`, `live_row_delta`) to `cf_sys["stats_mut:<tid>"]` with `sync_wal = false`.
- **Linearizable `ANALYZE` handoff (`AnalyzeStatsScope`)**: `BeginAnalyze(table_id)` runs strictly **before** `TxnManager::Begin()` opens the `ANALYZE` `REPEATABLE READ` snapshot so concurrent commits with `commit_ts > analyzed_read_ts` buffer into `pending_analyze_deltas` (up to `kMaxPendingAnalyzeDeltas = 4096`, aggregating overflow cleanly). When `UpdateTableStats()` completes, it applies only deltas with `commit_ts > analyzed_read_ts` on top of the fresh `TableStats`, advancing `stats_versions_[table_id]` to invalidate stale cached plans.
- **`AUTO-ANALYZE` due rule**: A table becomes due when `pending_modifications >= auto_analyze_threshold + floor(auto_analyze_scale_factor * baseline_rows)` (defaults: `50` and `0.1`). Tables larger than `analyze_sampling_threshold_bytes` (`4 MiB`) switch automatically from full scans to bounded multi-bucket range sampling.

---

## 4. Transactional DDL Execution & `AlterTableExecutor`

The DDL subsystem (`src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_executor.cpp`) has zero dependencies on `src/server/` or PostgreSQL wire-protocol types. All streaming DDL loops check `ExecContext::CheckCancelled()` every `ddl::kDdlCancelCheckStride = 256` rows.

### 4.1 `DdlExecutor`

`ddl::ExecuteDdlStatement()` executes `CREATE/DROP TABLE`, `CREATE TABLE AS` (CTAS), `CREATE/DROP INDEX`, `CREATE/ALTER/DROP SEQUENCE`, `CREATE/ALTER/DROP SCHEMA`, `CREATE/DROP/ALTER VIEW`, `CREATE/DROP TYPE`, `CREATE/DROP STATISTICS`, `TRUNCATE TABLE`, and `ANALYZE` through the same unified transactional pipeline—both autocommit statements (wrapped in an implicit `READ_COMMITTED` transaction by `TxnStatementScope`) and explicit `BEGIN ... COMMIT` blocks share identical staging, savepoint rollback, and barrier-commit code paths.

### 4.2 `AlterTableExecutor`: O(1) Metadata-Only Evolution vs. Full-Table Rewrites

`ddl::ExecuteAlterTableStatement()` re-fetches the latest RYOW `TableCatalogEntry` before each action in a multi-action `ALTER TABLE` chain so subsequent actions observe earlier steps.

#### O(1) Metadata-Only Schema Evolution (`schema_history` & `RefreshEvolutionLayouts`)

Each row encoded in `cf_data` carries a 2-byte `schema_version`. `TableCatalogEntry` retains up to `kMaxSchemaHistoryVersions = 256` historical layouts in `schema_history[]` (`{schema_version, physical_col_ids[]}`). `RefreshEvolutionLayouts()` builds a sorted, zero-allocation `evolution_layouts[]` table mapping each historical `schema_version` to `{physical_slot | kAbsentSlot, type, default_value}` in `O(V * C)`, enabling `O(log V)` binary-search decoding (`FindEvolutionLayout()`) with zero per-row heap allocations.

- **O(1) `ADD COLUMN`**: Applies when `!is_primary_key && !is_serial && identity == NONE && schema_version < UINT16_MAX && schema_history.size() < 256` and the `DEFAULT` expression is `NULL`, immutable, or `STABLE` (not volatile). Evaluates the default **once**, freezes it into `ColumnDef::missing_default_value` (kept separate from `default_expr_sql` so later `SET/DROP DEFAULT` never alters historical rows), appends the prior layout to `schema_history`, and performs zero `cf_data` writes (`NOT NULL` uses an `O(1)` `HasAnyLiveRow` seek; single-column `CHECK` evaluates once; inline `UNIQUE` runs a streaming index-only backfill).
- **O(1) `DROP COLUMN`**: Applies when the column is not in an explicit PK and `schema_version < UINT16_MAX && schema_history.size() < 256`. Appends the prior layout to `schema_history`, enqueues **only** dropped-column indexes into `DeferredDropQueue`, and decrements `col_idx` on surviving indexes without rebuilding them.
- **Other metadata-only actions**: `RENAME TO` (freezes `pk_constraint_name`), `RENAME COLUMN` (rewrites `CHECK` SQL expressions), `SET/DROP DEFAULT`, `SET/DROP NOT NULL` (`SET NOT NULL` streams read-only -> `23502`), `ADD CHECK` (`23514`), `ADD UNIQUE` (index-only backfill -> `23505`), `ADD FOREIGN KEY` (`23503`), and `DROP CONSTRAINT` (for `CHECK`/`FK`/`UNIQUE`).

#### The 5 Full-Table Streaming Rewrite Paths

When a row's physical encoding or primary-key bytes must change—or when the 256-version `schema_history` cap (or `UINT16_MAX` version limit) is reached—`AlterTableExecutor` runs one of two bounded-RAM, cooperatively cancellable streaming rewrites (clearing `schema_history` and `missing_default_value`, bumping `min_compatible_read_ts`, and allocating fresh `index_id`s):

| # | `ALTER TABLE` Action | Streaming Rewrite Engine | Mechanism |
|---|---|---|---|
| 1 | `ADD PRIMARY KEY` | `StreamRewritePkChangingTable` (2-stage) | Stage 1 spools `(new_pk, new_row)` to `SpillableRowStream` (tracked by `RootMemoryPool`) and tombstones all old PKs (`CommitStatement`); Stage 2 writes new PK rows (`23505` duplicate check via `HasPendingStatementWrite`) and rebuilds all indexes |
| 2 | `DROP PRIMARY KEY` | `StreamRewritePkChangingTable` (2-stage) | Rewrites rows to synthesized hidden `_rowid` PK keys and rebuilds secondary indexes |
| 3 | `ADD COLUMN` fallback (`PRIMARY KEY`, `SERIAL`, `IDENTITY`, volatile default, `>= 256` history versions, or `UINT16_MAX`) | `StreamRewritePkChangingTable` (if `PRIMARY KEY`) or `StreamRewriteNonPkTable` (1-pass) | 1-pass `ScanPrefix` -> transform -> `BufferPut(UPDATE_OR_DELETE)` + fresh index entries |
| 4 | `DROP COLUMN` fallback (`CASCADE` on PK column, `>= 256` history versions, or `UINT16_MAX`) | `StreamRewritePkChangingTable` (if PK column) or `StreamRewriteNonPkTable` (1-pass) | Re-encodes rows and compacts `schema_history` (wrapping `schema_version` back to `1` on `UINT16_MAX`) |
| 5 | `ALTER COLUMN ... TYPE [USING ...]` | `StreamRewritePkChangingTable` (if PK column) or `StreamRewriteNonPkTable` (1-pass) | Evaluates cast / `USING` expression per row, re-checks `CHECK` / `NOT NULL` / FKs, and rebuilds indexes |

### 4.3 `O(1)` `TRUNCATE TABLE` via Physical `storage_id` Swap

`CatalogStore::TruncateTableInTxn()` (`src/catalog/catalog_store.cpp`) executes `TRUNCATE TABLE` in `O(1)` without scanning or tombstoning individual rows:
1. Allocates a fresh monotonic `new_storage_id` (via `SequenceManager::AllocateTableId()`) while keeping logical `table_id` immutable.
2. Clears `schema_history` and `missing_default_value` on the new empty generation and calls `RefreshEvolutionLayouts()`.
3. If `old_storage_id` was committed on disk: prunes obsolete `storage_history` entries `<= FullHistoryTsLow()`, appends `{old_storage_id, replaced_commit_ts = 0, pending_commit_ts_stamp = true}` (stamped to `effective_commit_ts` at commit), and enqueues `[old_storage_id data + index ranges]` (plus any committed `columnar_replica->replica_id`) into `DeferredDropQueue`.
4. Rotates `columnar_replica->replica_id` if a columnar replica is attached, records `DroppedTableDataPrefix`, `TableWriteEffect{clear_stats=true}`, and `RecordTruncatedTable(table_id)` (which causes `TxnManager` to emit a whole-table SSI write and a `ChangeOp::TRUNCATE` event).
5. Concurrent older `REPEATABLE READ` / `SERIALIZABLE` snapshots continue reading `old_storage_id` seamlessly via `effective_storage_id_for_read_ts(read_ts)` until they finish and GC reclaims `old_storage_id`.

### 4.4 Online Non-Blocking `ALTER TABLE SET/RESET (columnar_replica ...)`

`HandleSetOrResetRelOptions()` (`src/ddl/alter_table_executor.cpp`) manages per-table native PAX columnar replicas without stalling concurrent OLTP traffic (forbidden inside explicit transaction blocks -> SQLSTATE `25001`):
- **Disable (`columnar_replica = off` / `RESET (columnar_replica)`)**: Clears `columnar_replica` with `flags.replica_only = true` (bumping only `replica_epoch`, zero `schema_epoch` bump) and enqueues `old_replica_id` in `DeferredDropQueue`.
- **Online Enable / Reconfigure** (pure reloptions autocommit statement):
  1. Allocates a fresh durable `new_replica_id`.
  2. Calls `change_stream->Subscribe({table_id})` **strictly before** opening a fresh `REPEATABLE_READ READ_ONLY` snapshot transaction `backfill_txn` so `backfill_read_ts >= attached_visible_ts` and `OldestActiveReadTs` pins RocksDB GC during backfill.
  3. Streams committed rows at `backfill_read_ts` into immutable `.pax` segments + atomic `manifest.pb` under `<data_dir>/columnar/r_<new_replica_id>/` via `ColumnarManager::PrebuildReplicaSnapshotToDir()` (cooperatively cancellable), then closes `backfill_txn`.
  4. Stages `columnar_replica` with `flags.replica_only = true` and `flags.prebuilt_columnar_replica_activated = true` (zero `40001` aborts on concurrent `REPEATABLE READ` / `SERIALIZABLE` writers) and returns RAII `ddl::PrebuiltSidecarBackfill` on `DdlContext::prebuilt_sidecar_backfill` (auto-deleting `staging_dir` on abort; handed to `SidecarCoordinator::ActivatePrebuiltBackfill()` by `Session::ExecuteDdl` immediately after commit). `DdlContext` (`src/ddl/ddl_context.hpp`) embeds `EngineServices` directly rather than duplicating service pointers.

### 4.5 Open-Closed 4-AM Index Metadata (`IndexAmSpec` & `IndexAmDescriptor`) & Unified Sidecar DDL

RockSQL supports four index access methods — `B-Tree` (`403`), `HNSW` (`600`), `BM25` (`601`), and `Trigram` (`602`) — without polluting `src/catalog/catalog_types.hpp` with per-AM concrete structs:
- **`IndexCatalogEntry` & `CreateIndexRequest`**: Lift `uint64_t sidecar_artifact_id = 0` directly onto the catalog entry and store AM-specific parameters behind an open-ended immutable `std::shared_ptr<const IndexAmSpec> am_spec` (`nullptr` for B-Tree), accessed via zero-`dynamic_cast` `SpecAs<T>()` (`HnswIndexSpec`, `Bm25IndexSpec`, `TrigramIndexSpec` live in `src/catalog/index_am.hpp`). Protobuf `catalog.proto` fields 11–13 stay 100% wire/disk-compatible via `CatalogCodec`.
- **`IndexAmDescriptor` (`src/catalog/index_am.{hpp,cpp}`)**: Single static registry table governing SQL/display names, `pg_am.oid`, optional `SidecarKind`, capability flags (`supports_unique`, `supports_ordering`, `supports_with_options`, `supports_opclass`, key arity), and `pg_get_indexdef` / `reloptions` formatters across `pg_catalog`, `bind_ddl_index.cpp`, `catalog_ddl_*`, `ddl_executor.cpp`, and `alter_table_*`.
- **Unified `SidecarDdlOp` & `RetiredSidecarArtifact`**: `TxnDdlJournal` records a single `SidecarDdlOp` vector (covering `COLUMNAR_REPLICA`, `VECTOR_INDEX`, and `TEXT_INDEX`) and `DeferredDropEntry` carries a unified `retired_sidecars` vector (`CatalogCodec` maps transparently to legacy `catalog.proto` fields). `TxnManager` fires one post-commit `SidecarDdlOp` callback into `SidecarCoordinator`, and `DeferredDropQueue` fires one `SetSidecarDropCallback(SidecarKind, uint64_t)` callback.

---

## 5. `FkEnforcer`: Runtime Foreign-Key Enforcement & Cascades

`FkEnforcer` (`src/execution/fk_enforcer.hpp`, `src/execution/fk_enforcer.cpp`) enforces PostgreSQL `MATCH SIMPLE` referential integrity across `PhysicalInsert` (including `ON CONFLICT DO UPDATE`), `PhysicalUpdate`, and `PhysicalDelete`. All internal tracking buffers (`child_checks_`, `parent_events_`, `deferred_no_action_`, `deleted_row_tokens_`) are billed to an `OperatorMemoryPool` via `TrackedReservation`.

### 5.1 Child -> Parent Verification
- Rows with any `NULL` FK column skip verification (`MATCH SIMPLE`).
- Cross-type foreign keys use lossless conversion `TryConvertForFkLookup()` (verifying `src_val == converted` in `CommonSuperType` so `FLOAT8(1.5) -> INT4(2)` or non-midnight `TIMESTAMP -> DATE` fails `23503` instead of rounding).
- Probes parent tables via PK / `UNIQUE` index fast paths using `Transaction::GetIncludingStatement()` (supporting multi-row self-FK inserts and PK shifts).
- Acquires `RowLockMode::SHARE` on the matched parent PK and runs post-lock `GetLatestCommittedRow()` verification to eliminate Snapshot Isolation write-skew (raising `40001` under `REPEATABLE READ`/`SERIALIZABLE`, `23503` under `READ COMMITTED`).

### 5.2 Parent -> Child Referential Actions (BFS Waves)

`FinalizeAndVerify()` executes all five PostgreSQL referential actions (`RESTRICT`, `NO ACTION`, `CASCADE`, `SET NULL`, `SET DEFAULT`):
- **`RESTRICT`**: Immediate SQLSTATE `23503` (`FOREIGN_KEY_VIOLATION`) if any live child references the old parent key.
- **`NO ACTION`**: Deferred into `deferred_no_action_` and verified after all cascade waves and parent PK shifts complete (`23503` if the old key no longer exists and a child still references it).
- **`CASCADE` / `SET NULL` / `SET DEFAULT`**: Runs breadth-first waves (`ApplyChildWaveDelete` / `ApplyChildWaveUpdate`):
  - **Snapshot-before-mutate per wave**: Matches all affected child rows in the wave via `Transaction::ForEachPrefixIncludingLatest()` before mutating, preventing double-cascades on `id = id + 1` updates and detecting post-snapshot committed child rows (`40001` under `REPEATABLE READ`/`SERIALIZABLE`).
  - **Full child constraint & index maintenance**: Every cascaded child update enforces `NOT NULL` (`23502`), `CHECK` (`23514`), PK/`UNIQUE` (`23505`), numeric cast overflow (`22003`), secondary index maintenance, and outgoing/grandchild FK propagation.
  - **Cycle termination & depth guard**: Tracks already-deleted `(table_id, pk_key)` tokens in `deleted_row_tokens_` to terminate cyclic `ON DELETE CASCADE` graphs cleanly, and caps cascade wave depth at `kMaxFkCascadeDepth = 64` (raising SQLSTATE `54001`, `STATEMENT_TOO_COMPLEX`).
  - **Cooperative cancellation**: Checks `exec_ctx_->CheckCancelled()` throughout parent lookup, child matching, wave application, and deferred `NO ACTION` loops.

---

## 6. `DeferredDropQueue` & Lock-Free `SequenceManager`

### 6.1 `DeferredDropQueue` (`src/catalog/deferred_drop_queue.{hpp,cpp}`)

Deleting `cf_data`/`cf_index` prefixes synchronously during `DROP TABLE`, `DROP INDEX`, `TRUNCATE`, or `ALTER TABLE` rewrites would destroy rows needed by active older MVCC snapshots. Instead:
- At DDL commit, `StageDeferredDrop()` serializes a `DeferredDropEntryPb` (`drop_id`, `drop_ts = effective_commit_ts`, `ranges[]` covering physical `storage_id` data/index prefixes, and retired `columnar_replica_ids[]`) into `cf_sys["gc_drop:<20-digit drop_id>"]` in the **same atomic WAL batch** as the `cf_meta` mutation.
- On startup, `LoadFromDisk()` recovers all `gc_drop:*` records, advances `next_drop_id_`, and calls `engine_->NotifyDataRangeDeleted()` if any KV ranges are queued.
- During background GC / `VACUUM`, `Reclaim(safe_gc_ts)` executes in 4 lock-safe phases (`mu_` is a pure leaf `std::shared_mutex` never held across RocksDB I/O):
  1. Snapshot entries with `drop_ts <= safe_gc_ts` under shared `mu_`.
  2. Release `mu_` and execute one atomic `WriteBatch` containing `DeleteRangeUdt(start, end, max(safe_gc_ts, FullHistoryTsLow()))` plus `DeleteSys("gc_drop:<id>")`, signaling `NotifyDataRangeDeleted()` only when KV ranges were deleted.
  3. Erase reclaimed IDs from `pending_drops_` under unique `mu_`.
  4. Invoke `sidecar_drop_cb_(kind, artifact_id)` strictly **after** `DeleteSys` commits and with zero locks held so retired Columnar, HNSW, and BM25/Trigram directories are unlinked crash-safely via `SidecarCoordinator`.

### 6.2 Lock-Free `SequenceManager` (`src/catalog/sequence_manager.{hpp,cpp}`)

`SequenceManager` manages all non-transactional monotonic IDs and sequence runtimes in `cf_sys`:
- **7 Chunked Object-ID Allocators** (`id_mu_`, `kIdChunkSize = 64`): `table`, `index`, `seq`, `schema`, `view`, `type` (starting at `kFirstUserTypeId = 20000`), and `stat`. Chunk rollovers persist immediately to `cf_sys` so IDs never collide after aborted DDL or crashes.
- **64-Shard Lock-Free Packed-CAS Leases**: Both `_rowid` slots (`rowid_shards_[tid & 63]`, default lease `kRowIdLeaseBatch = 1024`) and user `SEQUENCE` slots (`seq_shards_[sid & 63]`, default lease `kDefaultSeqLeaseBatch = 256`, capped at `kMaxLeaseBatch = 1 << 30`, overflow-safe `__int128` stepping) pack their active lease into a single 64-bit atomic word:

```
  63                          32 31                         1   0
 ┌──────────────────────────────┬─────────────────────────────┬───┐
 │         version (32b)        │       remaining (31b)       │ A │  A = active (1b)
 └──────────────────────────────┴─────────────────────────────┴───┘
```

- **Hot path (`NextValFastById` / `AllocateRowIdFastById`)**: Acquires only a `shared_lock` on 1 of 64 shards to fetch the `shared_ptr` slot (bypassing `CatalogStore::snapshot_stripes_`), then claims the next value via a single lock-free CAS decrementing `remaining`—zero per-slot mutexes and zero RocksDB writes for the entire durable lease.
- **Cold path & DDL commit coordination (`CommitLockGuard`)**: Lease refills, `SetVal`, and `ALTER/DROP SEQUENCE` acquire `slot->refill_mu` (sorted in ascending ID order during `AcquireCommitLocks()`), atomically invalidate `lease_state` (`active = 0, version + 1`), reconcile consumed values, and persist `cf_sys`. Uncommitted sequences and uncommitted keyless tables stage runtime state in `Transaction::ddl_journal()` until commit.

---

## 7. `VirtualCatalogRegistry` (`pg_catalog.*` & `rocksql_*` Introspection)

`VirtualCatalogRegistry` (`src/catalog/pg_catalog_virtual.hpp`, `src/catalog/pg_catalog/`) exposes PostgreSQL-compatible system catalogs and RockSQL operational views without consuming RocksDB keyspace or table IDs. Each `VirtualTable` pairs a canonical name, `std::span<const VirtualColumnDef>`, a cardinality estimator (`estimate_rows`), and an optional row materializer (`materialize`) supporting 0-column pruning (`SELECT COUNT(*)`). Deterministic disjoint OID spaces (`PgTableOid`, `PgPkIndexOid`, `PgViewOid`, `PgSchemaOid`, `PgSequenceOid`, `PgIndexOid`, `PgStatisticExtOid`, and 64-bit bit-prefixed `PgAttrdefOid` / `Pg*ConstraintOid`) avoid collisions across millions of objects.

| Module (`src/catalog/pg_catalog/`) | Registered Relations / Helpers |
|---|---|
| `pg_live_catalog_tables.cpp` (10 live schema tables) | `pg_namespace`, `pg_type`, `pg_class`, `pg_attribute`, `pg_index`, `pg_attrdef`, `pg_constraint`, `pg_views`, `pg_sequence`, `pg_depend` (zero lock/SSI/observability header dependencies) |
| `rocksql_telemetry_views.cpp` (15 live runtime & telemetry views) | `pg_stat_activity`, `pg_locks`, `pg_statistic_ext`, `pg_stats_ext`, plus 11 `rocksql_*` views: `rocksql_memory_pools`, `rocksql_storage_stats`, `rocksql_spill_stats`, `rocksql_scheduler_stats`, `rocksql_columnar_replicas`, `rocksql_vector_indexes`, `rocksql_text_indexes`, `rocksql_notify_stats`, `rocksql_copy_stats`, `rocksql_log_stats`, `rocksql_flight_recorder` |
| `static_tables.cpp` (3 static tables) | `pg_am` (`heap`=2, `btree`=403, `hnsw`=600, `bm25`=601, `trigram`=602 via `AllIndexAmDescriptors()`), `pg_collation` (`default`=100), `pg_roles` (`rocksql`=10) |
| `empty_views.cpp` (9 schema-only views) | `pg_inherits`, `pg_tablespace`, `pg_publication`, `pg_publication_namespace`, `pg_publication_rel`, `pg_policy`, `pg_rewrite`, `pg_trigger`, `pg_rules` |
| `pg_formatters.cpp` | `FormatPgTypeName` (`format_type`), `LookupPgTypeOidByName` (`::regtype`), `FormatPgIndexDef` (`pg_get_indexdef`), `FormatPgConstraintDef` (`pg_get_constraintdef`), `FormatPgViewDef` (`pg_get_viewdef`), `IsPgRelationVisible` (`pg_table_is_visible`), `IsPgRelationPublishable`, `EncodeNumericTypmod` |

### 7.1 Deterministic Virtual OID Ranges

To avoid collisions across millions of user objects without persisting PostgreSQL OIDs on disk, `pg_catalog_virtual.hpp` maps internal IDs into disjoint deterministic ranges:

| Object Kind | Helper Function | OID Formula / Range |
|---|---|---|
| Static system schemas / AM / owner | Constants | `pg_catalog = 11`, `public = 2200`, `owner = 10`, `heap = 2`, `btree = 403`, `hnsw = 600`, `bm25 = 601`, `trigram = 602`, `default collation = 100` |
| User Table | `PgTableOid(table_id)` | `16,384 + table_id` |
| Explicit Primary Key Index | `PgPkIndexOid(table_id)` | `100,000,000 + table_id` |
| View | `PgViewOid(view_id)` | `200,000,000 + view_id` (reversible via `DecodePgViewOid`) |
| User Schema (`schema_id > 1`) | `PgSchemaOid(schema_id)` | `300,000,000 + schema_id` (`schema_id == 1` maps to `2200`) |
| Sequence | `PgSequenceOid(seq_id)` | `500,000,000 + seq_id` (reversible via `DecodePgSequenceOid`) |
| Secondary / Unique Index | `PgIndexOid(index_id)` | `1,000,000,000 + index_id` |
| Extended Statistic | `PgStatisticExtOid(stat_id)` | `1,500,000,000 + stat_id` |
| `pg_attrdef` / `pg_constraint` (`p`/`u`/`c`/`f`) | `PgAttrdefOid` / `Pg*ConstraintOid` | 64-bit disjoint prefixes `(1..5 << 40) + (table_id << 16) + sub_id` |

### 7.2 DDL & Foreign-Key SQLSTATE Reference

| SQLSTATE | Constant (`SqlState`) | Trigger Condition |
|---|---|---|
| `22003` | `NUMERIC_VALUE_OUT_OF_RANGE` | Lossy/overflowing type cast during `ALTER COLUMN TYPE` or FK cascade update |
| `22023` | `INVALID_PARAMETER_VALUE` | Invalid `WITH (columnar_replica ...)` option or conflicting `SET (columnar_replica = off, ...)` |
| `23502` | `NOT_NULL_VIOLATION` | `SET NOT NULL`, `ADD COLUMN ... NOT NULL` with NULL default on non-empty table, or `ON DELETE/UPDATE SET NULL` on NOT NULL child column |
| `23503` | `FOREIGN_KEY_VIOLATION` | Missing parent key on `INSERT`/`UPDATE`, `RESTRICT`/`NO ACTION` violation on parent `DELETE`/`UPDATE`, or `ADD FOREIGN KEY` validation failure |
| `23505` | `UNIQUE_VIOLATION` | Duplicate key during `CREATE UNIQUE INDEX`, `ADD PRIMARY KEY`, `ADD UNIQUE`, `ALTER COLUMN TYPE`, or cascaded child update |
| `23514` | `CHECK_VIOLATION` | Existing row fails `ADD CHECK` / `ADD COLUMN ... CHECK`, or cascaded child row violates child `CHECK` |
| `25001` | `ACTIVE_SQL_TRANSACTION` | `ALTER TABLE SET/RESET (columnar_replica ...)` invoked inside an explicit `BEGIN` transaction block |
| `25006` | `READ_ONLY_SQL_TRANSACTION` | Any DDL mutation or `TRUNCATE` attempted inside a `READ ONLY` transaction |
| `2BP01` | `DEPENDENT_OBJECTS_STILL_EXIST` | `DROP` / `ALTER` blocked by dependent views, FKs, owned sequences, composite-type columns, or `DROP INDEX` on a constraint-backed unique index |
| `3F000` | `INVALID_SCHEMA_NAME` | Target schema absent or unqualified `CREATE` with empty `search_path = ''` |
| `40001` | `SERIALIZATION_FAILURE` | Concurrent schema change detected by `CheckTableWriteCompatible()`, `CheckTableSnapshotCompatible()`, `ValidateStageAndCommitDdl()`, or FK post-lock freshness verification |
| `42P01` | `UNDEFINED_TABLE` | Missing relation or dropped sequence/table observed by `AllocateRowIdFastById` / `NextValFastById` |
| `54001` | `STATEMENT_TOO_COMPLEX` | Recursive FK cascade depth exceeds `FkEnforcer::kMaxFkCascadeDepth` (`64`) |
