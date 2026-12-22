# Transactional DDL Engine

Every DDL statement in RockSQL executes transactionally through `TxnWriteBuffer` and `TxnDdlJournal`, supporting `BEGIN; ... SAVEPOINT; ROLLBACK; COMMIT;` with true MVCC catalog snapshots, `O(1)` metadata-only schema evolution, `O(1)` `TRUNCATE TABLE`, bounded-RAM spill-backed table rewrites, online non-blocking sidecar backfills, and full PostgreSQL referential integrity enforcement. The DDL subsystem (`src/ddl/`) has zero dependencies on `src/server/` or PostgreSQL wire-protocol types (enforced by `scripts/check_layer_deps.py` `MODULE_ALLOWED_DEPS`).

Related documentation:
- [Transactional Catalog](./catalog.md)
- [RocksDB Row Store](./row-store.md)
- [Declarative Partitioning & Automated Lifecycle](./partitioning.md)
- [MVCC Transaction Engine](./transactions.md)
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Spatial HTAP Architecture](../indexes/spatial-htap.md)
- [Time-Series & Continuous Aggregates](../query/timeseries-cagg.md)
- [SQL Reference](../query/sql-reference.md)

---

## 1. `DdlContext` & `DdlExecutor` (`src/ddl/ddl_context.hpp`, `src/ddl/ddl_executor.cpp`)

`DdlContext` embeds `EngineServices` directly (rather than duplicating raw service pointers) alongside the active `Transaction*`, `ExecContext*`, and optional RAII `std::optional<PrebuiltSidecarBackfill> prebuilt_sidecar_backfill`. All streaming DDL loops check `ExecContext::CheckCancelled()` every `ddl::kDdlCancelCheckStride = 256` rows.

`ddl::ExecuteDdlStatement()` and `ddl::ExecuteCreatePartitionChildInTxn()` (`src/ddl/ddl_partition_executor.{hpp,cpp}`) execute:
- `CREATE/DROP TABLE`, `CREATE TABLE ... USING pax` (`APPEND_ONLY`), `CREATE TABLE ... PARTITION BY RANGE|LIST|HASH`, and `CREATE TABLE AS` (CTAS)
- `CREATE TABLE child PARTITION OF parent`, `ALTER TABLE parent ATTACH PARTITION`, `ALTER TABLE parent DETACH PARTITION`, and parent reloption propagation (`ExecuteAlterParentRelOptionsInTxn`)
- `CREATE/DROP INDEX` across all **7** access methods (`btree`, `hnsw`, `bm25`, `trigram`, `graph`, `gin`, `gist`) via `IndexAmDescriptor`, including cascading parent-to-child partition indexes
- `CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...)`, `ALTER MATERIALIZED VIEW ... SET (...)`, and `DROP MATERIALIZED VIEW` (hidden `pg_rocksql_internal.__cagg_<id>` `TIERED` backing table, `relkind = 'm'`)
- `CREATE/ALTER/DROP SEQUENCE`, `CREATE/ALTER/DROP SCHEMA`, `CREATE/DROP/ALTER VIEW`, `CREATE/DROP TYPE`, `CREATE/DROP STATISTICS`
- `TRUNCATE TABLE` and `ANALYZE`

Both autocommit DDL statements (wrapped in an implicit `READ_COMMITTED` transaction by `TxnStatementScope`) and explicit `BEGIN ... COMMIT` DDL blocks share identical staging, savepoint rollback, and solo-barrier commit paths.

---

## 2. `AlterTableExecutor`: O(1) Schema Evolution vs. Streaming Rewrites

`ddl::ExecuteAlterTableStatement()` (`src/ddl/alter_table_executor.cpp`) re-fetches the latest RYOW `TableCatalogEntry` before each action in a multi-action `ALTER TABLE` chain so subsequent actions observe earlier steps.

### 2.1 O(1) Metadata-Only Schema Evolution (`schema_history` & `RefreshEvolutionLayouts`)

Each row encoded in `cf_data` carries a 2-byte `schema_version`. `TableCatalogEntry` retains up to `kMaxSchemaHistoryVersions = 256` historical layouts in `schema_history[]` (`{schema_version, physical_col_ids[]}`). `RefreshEvolutionLayouts()` builds a sorted, zero-allocation `evolution_layouts[]` table mapping each historical `schema_version` to `{physical_slot | kAbsentSlot, type, default_value}` in `O(V * C)`, enabling `O(log V)` binary-search decoding (`FindEvolutionLayout()`) with zero per-row heap allocations.

- **O(1) `ADD COLUMN`**: Applies when `!is_primary_key && !is_serial && identity == NONE && schema_version < UINT16_MAX && schema_history.size() < 256` and the `DEFAULT` expression is `NULL`, immutable, or `STABLE` (not volatile). Evaluates the default **once**, freezes it into `ColumnDef::missing_default_value` (kept separate from `default_expr_sql` so later `SET/DROP DEFAULT` never alters historical rows), appends the prior layout to `schema_history`, and performs zero `cf_data` writes (`NOT NULL` uses an `O(1)` `HasAnyLiveRow` seek; single-column `CHECK` evaluates once; inline `UNIQUE` runs a streaming index-only backfill).
- **O(1) `DROP COLUMN`**: Applies when the column is not in an explicit PK and `schema_version < UINT16_MAX && schema_history.size() < 256`. Rejects dropping columns referenced by `columnar_order_by` (requiring `RESET (columnar_order_by)` first) or `USING graph` (`src`/`dst`/`weight_col`/`label_col` without `CASCADE`, `2BP01`). Appends the prior layout to `schema_history`, enqueues dropped-column indexes (including sidecar indexes) and `[0x04][storage_id][col_id]` TOAST ranges (`TableOverlayMutationFlags::dropped_blob_col_ids`) into `DeferredDropQueue`, and decrements `col_idx` on surviving indexes without rebuilding them.
- **Other metadata-only actions**: `RENAME TO` (freezes `pk_constraint_name`), `RENAME COLUMN` (rewrites `CHECK` SQL expressions and invokes `IndexAmSpec::WithRenamedColumn`), `SET/DROP DEFAULT`, `SET/DROP NOT NULL` (`SET NOT NULL` streams read-only -> `23502`), `ADD CHECK` (`23514`), `ADD UNIQUE` (index-only backfill -> `23505`), `ADD FOREIGN KEY` (`23503`), `DROP CONSTRAINT` (rejects dropping `is_inherited = true` child constraints directly), and `SET/RESET (columnar_mode, columnar_compression, columnar_row_group_rows, columnar_order_by, columnar_hot_replica, toast_threshold, toast_compression, ...)`. Cross-family transitions to/from `'append_only'` (`USING pax`) are rejected; `ALTER COLUMN TYPE` is rejected when `columnar_order_by` depends on the column.

### 2.2 The 5 Full-Table Streaming Rewrite Paths

When a row's physical encoding or primary-key bytes must change—or when the 256-version `schema_history` cap (or `UINT16_MAX` version limit) is reached—`AlterTableExecutor` runs one of two bounded-RAM, cooperatively cancellable streaming rewrites (clearing `schema_history` and `missing_default_value`, bumping `min_compatible_read_ts`, and allocating fresh `index_id`s and sidecar artifact IDs):

| # | `ALTER TABLE` Action | Streaming Rewrite Engine | Mechanism |
|---|---|---|---|
| 1 | `ADD PRIMARY KEY` | `StreamRewritePkChangingTable` (2-stage) | Stage 1 spools `(new_pk, new_row)` to `SpillableRowStream` (tracked by `RootMemoryPool`) and tombstones all old PKs (`CommitStatement`); Stage 2 writes new PK rows (`23505` duplicate check via `HasPendingStatementWrite`) and rebuilds all indexes |
| 2 | `DROP PRIMARY KEY` | `StreamRewritePkChangingTable` (2-stage) | Rewrites rows to synthesized hidden `_rowid` PK keys and rebuilds secondary indexes |
| 3 | `ADD COLUMN` fallback (`PRIMARY KEY`, `SERIAL`, `IDENTITY`, volatile default, `>= 256` history versions, or `UINT16_MAX`) | `StreamRewritePkChangingTable` (if `PRIMARY KEY`) or `StreamRewriteNonPkTable` (1-pass) | 1-pass `ScanPrefix` -> transform -> `BufferPut(UPDATE_OR_DELETE)` + fresh index entries |
| 4 | `DROP COLUMN` fallback (`CASCADE` on PK column, `>= 256` history versions, or `UINT16_MAX`) | `StreamRewritePkChangingTable` (if PK column) or `StreamRewriteNonPkTable` (1-pass) | Re-encodes rows and compacts `schema_history` (wrapping `schema_version` back to `1` on `UINT16_MAX`) |
| 5 | `ALTER COLUMN ... TYPE [USING ...]` | `StreamRewritePkChangingTable` (if PK column) or `StreamRewriteNonPkTable` (1-pass) | Evaluates cast / `USING` expression per row, re-checks `CHECK` / `NOT NULL` / FKs, and rebuilds indexes |

---

## 3. `O(1)` `TRUNCATE TABLE` via Physical `storage_id` Swap

`CatalogStore::TruncateTableInTxn()` (`src/catalog/catalog_store.cpp`) executes `TRUNCATE TABLE` in `O(1)` without scanning or tombstoning individual rows:
1. Allocates a fresh monotonic `new_storage_id` (via `SequenceManager::AllocateTableId()`) while keeping logical `table_id` immutable.
2. Clears `schema_history` and `missing_default_value` on the new empty generation and calls `RefreshEvolutionLayouts()`.
3. If `old_storage_id` was committed on disk: prunes obsolete `storage_history` entries `<= FullHistoryTsLow()`, appends `{old_storage_id, replaced_commit_ts = 0, pending_commit_ts_stamp = true}` (stamped to `effective_commit_ts` at commit), and enqueues `[old_storage_id data + index + 0x04 blob ranges]` plus all committed sidecar artifact IDs (`COLUMNAR_REPLICA`, `VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`, `SPATIAL_INDEX`) into `DeferredDropQueue`.
4. Rotates `columnar_replica->replica_id`, `pax_ledger_artifact_id` (retiring all active `.pax` segments via `PaxSegmentLedger::BuildRetireAllOpsForArtifact()`), and every sidecar index's `sidecar_artifact_id` via `AllocateSidecarArtifactId()`, records `SidecarDdlOp` transitions in `TxnDdlJournal`, clears stats, records `RecordTruncatedTable(table_id)` (emitting a whole-table SSI write and `ChangeOp::TRUNCATE`), and enqueues `CaggDirtyEntry::full_resync` for any attached Continuous Aggregates.
5. Concurrent older `REPEATABLE READ` / `SERIALIZABLE` snapshots continue reading `old_storage_id` seamlessly via `effective_storage_id_for_read_ts(read_ts)` until they finish and GC reclaims `old_storage_id`.

---

## 4. Online Non-Blocking Sidecar Backfills & `online_storage_ops`

Sidecar creation and storage-tier transitions that run outside explicit transaction blocks (`ALTER TABLE ... SET (columnar_mode = 'replica' | 'tiered')`, `ALTER TABLE <child> SET (columnar_tier = 'cold' | 'hot')`, and online `CREATE INDEX ... USING hnsw | bm25 | trigram | graph | gist`) avoid holding `ACCESS_EXCLUSIVE` across potentially long full-table scans:

1. **Pre-Validation & Artifact Allocation**: Validates options via `IndexAmDescriptor` or reloptions parser (rejecting `ALTER TABLE SET/RESET (columnar_mode ...)` / `(columnar_tier ...)` inside explicit `BEGIN` with `25001`) and allocates a fresh monotonic `artifact_id` via `AllocateSidecarArtifactId()`.
2. **Dekker-Ordered ChangeStream Subscription & Snapshot Pin**: Subscribes `{table_id}` on `ChangeStream` **strictly before** opening a fresh `REPEATABLE_READ READ_ONLY` backfill transaction `backfill_txn`, guaranteeing `backfill_read_ts >= attached_visible_ts` while pinning `OldestActiveReadTs` against MVCC GC.
3. **Cooperative Out-of-Lock Staging**: Streams committed rows at `backfill_read_ts` into a staging directory (`<data_dir>/{columnar/r_<id>, vector_index/v_<id>, text_index/t_<id>, graph_index/g_<id>, spatial_index/s_<id>}`) using `kOlapScanReadOptions` (`fill_cache = false`) with cooperative cancellation checks every 256 rows, then closes `backfill_txn`. For `TIERED`/`APPEND_ONLY` transitions, `online_storage_ops` (`src/server/online_storage_ops.{hpp,cpp}`) coordinates `BuildPhase1MdlTargets` (`SUE`) → `BuildPhase2MdlTargets` (`AE`) with `ReencodeTailRowForTargetStorage()`, `BuildOldStorageDropRanges()` (`0x01` + `0x04`), and `UnlinkBuiltSegments()` on abort.
4. **Atomic Metadata Flip & RAII Handoff**:
   - Stages catalog metadata (with `flags.replica_only = true` and `flags.prebuilt_columnar_replica_activated = true` for async replicas so `schema_epoch` does not bump and concurrent `REPEATABLE READ` / `SERIALIZABLE` OLTP writers never abort with `40001`).
   - Attaches RAII `ddl::PrebuiltSidecarBackfill` onto `DdlContext::prebuilt_sidecar_backfill` (automatically deleting the staging directory if the transaction aborts).
   - Immediately after commit, `Session::ExecuteDdl` hands the prebuilt artifact to `SidecarCoordinator::ActivatePrebuiltBackfill()`, which mounts the artifact live and catches up any tail commits that arrived during backfill.

---

## 5. `FkEnforcer`: Runtime Foreign-Key Enforcement & Cascades

`FkEnforcer` (`src/execution/fk_enforcer.{hpp,cpp}`) enforces PostgreSQL `MATCH SIMPLE` referential integrity across `PhysicalInsert` (including `ON CONFLICT DO UPDATE`), `PhysicalUpdate`, and `PhysicalDelete`. All internal tracking buffers (`child_checks_`, `parent_events_`, `deferred_no_action_`, `deleted_row_tokens_`) are billed to an `OperatorMemoryPool` via `TrackedReservation`.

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

## 6. DDL & Foreign-Key SQLSTATE Reference

| SQLSTATE | Constant (`SqlState`) | Trigger Condition |
|---|---|---|
| `22003` | `NUMERIC_VALUE_OUT_OF_RANGE` | Lossy/overflowing type cast during `ALTER COLUMN TYPE` or FK cascade update |
| `22023` | `INVALID_PARAMETER_VALUE` | Invalid `WITH (...)` option on `CREATE TABLE`, `ALTER TABLE`, or `CREATE INDEX` |
| `23502` | `NOT_NULL_VIOLATION` | `SET NOT NULL`, `ADD COLUMN ... NOT NULL` with NULL default on non-empty table, or `ON DELETE/UPDATE SET NULL` on NOT NULL child column |
| `23503` | `FOREIGN_KEY_VIOLATION` | Missing parent key on `INSERT`/`UPDATE`, `RESTRICT`/`NO ACTION` violation on parent `DELETE`/`UPDATE`, or `ADD FOREIGN KEY` validation failure |
| `23505` | `UNIQUE_VIOLATION` | Duplicate key during `CREATE UNIQUE INDEX`, `ADD PRIMARY KEY`, `ADD UNIQUE`, `ALTER COLUMN TYPE`, or cascaded child update |
| `23514` | `CHECK_VIOLATION` | Existing row fails `ADD CHECK` / `ADD COLUMN ... CHECK`, or cascaded child row violates child `CHECK` |
| `25001` | `ACTIVE_SQL_TRANSACTION` | `ALTER TABLE SET/RESET (columnar_mode ...)` or `(columnar_tier ...)` invoked inside an explicit `BEGIN` transaction block |
| `25006` | `READ_ONLY_SQL_TRANSACTION` | Any DDL mutation or `TRUNCATE` attempted inside a `READ ONLY` transaction |
| `2BP01` | `DEPENDENT_OBJECTS_STILL_EXIST` | `DROP` / `ALTER` blocked by dependent views, Continuous Aggregates, FKs, owned sequences, composite-type columns, `columnar_order_by`, inherited partition indexes (`parent_index_id != 0`), or constraint-backed unique indexes |
| `3F000` | `INVALID_SCHEMA_NAME` | Target schema absent or unqualified `CREATE` with empty `search_path = ''` |
| `40001` | `SERIALIZATION_FAILURE` | Concurrent schema change detected by `CheckTableWriteCompatible()`, `CheckTableSnapshotCompatible()`, `ValidateStageAndCommitDdl()`, or FK post-lock freshness verification |
| `40P01` | `DEADLOCK_DETECTED` | Cross-owner cycle detected via `delegating_owner_id` during autonomous partition creation |
| `42P01` | `UNDEFINED_TABLE` | Missing relation or dropped sequence/table observed during execution |
| `42P17` | `INVALID_OBJECT_DEFINITION` | Invalid partition definition (e.g., `DEFAULT` on `HASH`, overlapping bounds, empty `RANGE`) |
| `54001` | `STATEMENT_TOO_COMPLEX` | Recursive FK cascade depth exceeds `FkEnforcer::kMaxFkCascadeDepth` (`64`) |
| `55000` | `OBJECT_NOT_IN_PREREQUISITE_STATE` | Self-conflict during autonomous partition creation |
