# Columnar Storage Stage 2C: `APPEND_ONLY` (`USING pax`) Direct-to-PAX Storage Engine — Long-Term Architecture Design

**Date:** 2026-12-20
**Status:** Approved (Builder-Checked & User-Approved)
**Parent Architecture:** [2026-12-19-partitioning-and-columnar-modes-design.md](2026-12-19-partitioning-and-columnar-modes-design.md)
**Predecessors:** Stage 1A (`59de4aa3`), Stage 1B (`13fb8ff8`), Stage 1C (`272d0b44`), Stage 2A (`3c75e318`), Stage 2B (`ffb8a457`)
**Scope:** Milestone 6 of 6 — Pure Authoritative PAX Storage (`CREATE TABLE ... USING pax` / `columnar_mode = 'append_only'`) for Standalone and Partitioned Tables, Dual-Path Write Engine (Direct-to-PAX + Micro-Batch `S_stage`), Mixed `PAX + S_stage` MVCC/RYOW/SSI Reads, Online Background `S_stage` Flushing & `L2_OLAP` Multi-Segment Compaction, `VACUUM` Integration, Telemetry, and `SIGKILL` Crash Recovery.

---

## 1. Intent, Goals, Non-Goals & Anti-Goals

### 1.1 Intent & Why Now
Stages 1A–2B delivered full declarative partitioning (`RANGE`/`LIST`/`HASH`), auto-interval creation & TTL retention, `columnar_order_by` clustering, the `cf_sys` **PAX Segment Ledger** with non-barrier `TxnPaxWriteBuffer` Group Commit, and `TIERED` hot/cold partitioned storage.

**Stage 2C** completes the three-mode columnar architecture (`replica`, `tiered`, `append_only`) by unlocking **`APPEND_ONLY` (`USING pax`)**: a strictly immutable, pure-columnar table access method designed for high-volume event logs, observability telemetry, audit trails, and analytical fact tables where:
- Bulk ingestion (`COPY FROM`, `INSERT ... SELECT`, multi-row `INSERT`) streams directly into `fsync`'d `.pax` segments with **zero RocksDB `cf_data` double-write**, **zero per-row locks**, **zero `ChangeStream` traffic**, and **zero global DDL barrier stalls** (coalescing inside `ExecuteDmlGroupBatch` alongside concurrent OLTP commits).
- Small single-row or micro-batch `INSERT`s avoid `.pax` small-file explosion by staging into a lightweight `cf_data` prefix (`S_stage`) whose periodic background flush to `.pax` bumps **only `storage_gen_epoch`** (never `schema_epoch`), keeping concurrent `REPEATABLE READ` and `SERIALIZABLE` writers 100% immune to spurious `40001` aborts.
- Both standalone tables and partitioned tables (including Stage 1C auto-interval creation and TTL `retention` drops) share one unified, crash-safe PAX ledger engine.

### 1.2 Goals
1. **PostgreSQL Table Access Method & Mode Parity**: Lift the Stage 2C `0A000` gate for both `CREATE TABLE ... USING pax` and `WITH (columnar_mode = 'append_only')` on standalone tables, partitioned parents, and partition children. Expose `pax` (`oid = 3301`, `amtype = 't'`) in `pg_catalog.pg_am` and `relam = 3301` in `pg_catalog.pg_class`.
2. **Adaptive Dual-Path Write Engine**: Unify `INSERT VALUES`, `INSERT ... SELECT`, `PhysicalPartitionInsert`, and `COPY FROM` through an adaptive `AppendOnlyWriteBuffer` inside `PhysicalInsert`:
   - Rows `>= rocksql.pax_direct_write_min_rows` (default `4,096`) automatically promote to streaming Direct-to-PAX encoding (`PaxSegmentWriter` -> `fsync` -> `TxnPaxWriteBuffer` non-barrier Group Commit, **zero `cf_data` writes**).
   - Rows `< rocksql.pax_direct_write_min_rows` (for both small `INSERT`s and tiny `COPY FROM` streams) stage into the latest active `S_stage` prefix (`Catalog::CurrentActiveStorageId`) under `ROW_EXCLUSIVE` MDL, preventing `.pax` small-file storms.
3. **Exact MVCC, RYOW, Savepoint, Halloween & SSI Semantics**:
   - `ColumnarScanSession::OpenAppendOnly()` merges visible `PaxSegmentLedger` segments + same-txn RYOW `.pax` segments + snapshot `S_stage_snap` + cross-swap same-txn RYOW `S_stage` generations with zero duplicate rows, zero future leakage, and full Halloween immunity (`INSERT INTO t SELECT * FROM t`).
   - Full `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `ROLLBACK` unwinds both `TxnWriteBuffer` and `TxnPaxWriteBuffer` (immediately unlinking rolled-back `.pax` files).
   - `SERIALIZABLE` SSI detects phantom inserts accurately across both Direct-to-PAX and `S_stage` writes.
4. **Dedicated Online Background Storage Manager (`AppendOnlyStorageManager`)**:
   - Two-phase online `FlushStagingToPax` (`S_stage -> .pax`) driven by `pax_staging_flush_rows` (`16,384`), `pax_staging_flush_bytes` (`8 MiB`), `pax_staging_flush_interval_ms` (`5,000 ms`), or explicit `VACUUM [table];`.
   - Two-phase online `L2_OLAP` `CompactAppendOnlySegments` merging fragmented or stale-order `.pax` segments (`>= pax_compaction_min_segments`, default `8`) without blocking writers during Phase 1 and without bumping `schema_epoch`.
5. **Strict Fail-Fast Immutability & Crash Safety**:
   - Reject `UPDATE`, `DELETE`, `SELECT ... FOR UPDATE/SHARE`, `INSERT ... ON CONFLICT`, `PRIMARY KEY`, `UNIQUE`, `FOREIGN KEY`, secondary/sidecar indexes, row-rewriting `ALTER TABLE`, and cross-family mode conversion (`NONE`/`REPLICA`/`TIERED` <-> `APPEND_ONLY`) cleanly at bind time.
   - Real `fork() + execve()` `SIGKILL` crash recovery across Direct-to-PAX pre/post-WAL sync, `FlushStagingToPax`, and `CompactAppendOnlySegments`.

### 1.3 Non-Goals
- **Mutable operations on `APPEND_ONLY` tables**: `UPDATE`, `DELETE`, `MERGE`, row locking (`FOR UPDATE`/`FOR SHARE`), `ON CONFLICT`, `PK`/`UNIQUE`/`FK`, and B-Tree/GIN/HNSW/BM25/Trigram/Graph/Spatial indexes are permanently unsupported on `APPEND_ONLY` tables (use `REPLICA` or `TIERED` instead).
- **In-place mode conversion between `HEAP`-backed modes (`NONE`/`REPLICA`/`TIERED`) and `APPEND_ONLY`**: Rejected with `0A000`; migrate explicitly via `CREATE TABLE ... USING pax` + `INSERT INTO ... SELECT`.
- **Row-rewriting `ALTER TABLE` on `APPEND_ONLY` tables** (`ALTER COLUMN TYPE`, `ADD COLUMN` with volatile/`SERIAL`/`IDENTITY`/`GENERATED STORED` default, `ADD PRIMARY KEY`): Rejected with `0A000`. O(1) metadata `ADD/DROP COLUMN` (NULL or constant default) and read-only validation (`ADD CHECK`, `SET NOT NULL`) ARE supported.
- **Tier transitions (`columnar_tier`, `columnar_tier_after`, `columnar_hot_replica`) on `APPEND_ONLY`**: Rejected with `22023` (those are `TIERED`-only controls).
- **`CREATE TABLE ... USING pax AS SELECT ...` (`CTAS USING pax`)**: Remains `0A000` (`src/parser/parse_ddl.cpp:2001`); users create the `APPEND_ONLY` table and run `INSERT INTO ... SELECT`.

### 1.4 Anti-Goals
- **No `.pax` small-file storms**: Single-row `INSERT` loops MUST NEVER create one `.pax` file per statement.
- **No spurious `40001` on background `S_stage` flushes**: The 5-second background flusher MUST NOT bump `schema_epoch` or abort concurrent `REPEATABLE READ`/`SERIALIZABLE` writers.
- **No `cf_data` double-write on bulk loads**: Bulk `COPY FROM` and `INSERT ... SELECT` (`>= 4,096` rows) MUST write zero row payloads to RocksDB `cf_data` (only ~100 bytes of `cf_sys` ledger metadata per `.pax` segment).
- **No compile-firewall or TU-size regressions**: Zero cycles in `scripts/check_layer_deps.py`, zero new >2,500-LOC TUs, zero upward includes across `src/txn/`, `src/catalog/`, `src/columnar/`, `src/execution/`, `src/server/`.

---

## 2. Architectural Approaches Considered

### Decision 1 — Write Dual-Path Ownership
- **Approach A (Selected — Approved):** Embed an adaptive `AppendOnlyWriteBuffer` directly inside `PhysicalInsert` (reused automatically by `INSERT VALUES`, `INSERT ... SELECT`, `PhysicalPartitionInsert`, and `CopyExecutor`). Buffers up to `pax_direct_write_min_rows` (default `4,096`) rows under `OperatorMemoryPool`; crossing the threshold (or `COPY FROM` bulk mode) promotes seamlessly into streaming `ColdSegmentStreamBuilder` -> `PaxSegmentWriter` -> `TxnPaxWriteBuffer`. Statements finalizing below the threshold flush into `Catalog::CurrentActiveStorageId` (`S_stage`).
  - *Why chosen:* One write kernel serves every SQL ingestion path (`INSERT`, `INSERT SELECT`, partitioned routing, `COPY FROM`) with zero `cf_data` double-write on ETL loads and zero small-file fragmentation on OLTP trickle inserts.
- **Approach B (Rejected):** Direct-to-PAX only in `CopyExecutor`; route all `INSERT`s through `S_stage`.
  - *Why rejected:* Forces RocksDB double-write + background flush amplification on `INSERT INTO append_only_t SELECT ...`, violating the core zero-double-write goal for analytical ETL.

### Decision 2 — Background Maintenance Module & Scheduling
- **Approach A (Selected — Approved):** Create a dedicated, cohesive `AppendOnlyStorageManager` (`src/server/append_only_storage_manager.{hpp,cpp}`) symmetrical with `TieredStorageManager`, driven by its own cooperative periodic thread inside `ResourceScheduler` (`append_only_maint_thread_`), plus synchronous invocation from `VACUUM [table];` and `Database::RunAppendOnlyMaintenanceNow()`.
  - *Why chosen:* Serves both standalone and partitioned `APPEND_ONLY` tables on an independent `5,000 ms` staging flush cadence (decoupled from the `10,000 ms` partition-only `PartitionLifecycleManager`), keeps every TU well under 1,500 lines, and isolates TSan lifecycle cleanly.
- **Approach B (Rejected):** Fold `APPEND_ONLY` flushing and compaction into `TieredStorageManager` and `PartitionLifecycleManager`.
  - *Why rejected:* Blurs standalone vs partitioned responsibilities, pushes `tiered_storage_manager.cpp` past the 2,500-LOC guideline, and couples `S_stage` latency to partition maintenance intervals.

### Decision 3 — `APPEND_ONLY` Constraint & Lifecycle Boundary
- **Approach A (Selected — Approved):** Strict pure-append-only access method (`USING pax`, `kPgPaxTableAmOid = 3301`): fail-fast `0A000` on mutating/locking/indexed DDL & DML and cross-family mode transitions; full support for standalone + partitioned + auto-interval + TTL `retention` + zero-copy `ATTACH`/`DETACH` among `APPEND_ONLY` tables + O(1) metadata evolution + `ANALYZE` + `VACUUM` + `COPY`.
- **Approach B (Rejected):** Allow `UPDATE`/`DELETE` via hidden cold-patch overlay on `APPEND_ONLY`.
  - *Why rejected:* Duplicates `TIERED` semantics, requires PK/Bloom lookups on keyless tables, and breaks the zero-overhead pure-columnar contract.

---

## 3. DDL, Catalog, Binder & Constraint Matrix

### 3.1 Catalog & `TableCatalogEntry` Helpers
Existing Stage 1A–2B primitives already cover almost all persistent metadata (`ColumnarStorageMode::APPEND_ONLY = 3`, `pax_ledger_artifact_id`, `storage_id`, `storage_history`, `storage_gen_epoch`, `kPgPaxTableAmOid = 3301`). Stage 2C adds two surgical catalog helpers:

1. **`TableCatalogEntry::IsAppendOnly()`** (`src/catalog/catalog_types.hpp`):
   ```cpp
   [[nodiscard]] bool IsAppendOnly() const noexcept {
     return !is_partitioned &&
            EffectiveColumnarMode() == ColumnarStorageMode::APPEND_ONLY;
   }
   ```
   *(Note: `TableCatalogEntry::IsAuthoritativePax()` already evaluates `IsTieredCold() || (!is_partitioned && EffectiveColumnarMode() == ColumnarStorageMode::APPEND_ONLY)`, so the CBO and `PhysicalOptimizer` already route `APPEND_ONLY` scans strictly to `StorageFormat::COLUMNAR_PAX`!)*

2. **`Catalog::CurrentActiveStorageId(uint32_t table_id)`** (`src/catalog/catalog.{hpp,cpp}`):
   - Reads the latest committed `CatalogSnapshot` (never the transaction's stale pre-flush snapshot!) and returns `table->effective_storage_id()` (or `0` if table is dropped/uncommitted — in which case caller falls back to `table->effective_storage_id()` from the transaction's `CatalogView`, e.g., when inserting into a table created earlier in the same uncommitted transaction!).
   - Used exclusively by `PhysicalInsert` when writing small micro-batches into `S_stage` under `ROW_EXCLUSIVE` MDL so concurrent `REPEATABLE READ` / `SERIALIZABLE` writers whose snapshot predates a background `S_stage` flush ALWAYS land their rows in the live `S_stage_new` generation.

3. **`Catalog::AllocateRowIdRange(uint32_t table_id, uint64_t count, Transaction* txn)`** (`src/catalog/catalog.{hpp,cpp}` + `src/catalog/sequence_manager.{hpp,cpp}`):
   - Allocates a contiguous range `[base, base + count)` of monotonic hidden `_rowid`s in **one** batched `SequenceManager` operation (updating the durable high-water block once instead of `count` individual calls), accelerating bulk `COPY` / `INSERT ... SELECT` onto keyless `APPEND_ONLY` tables.

4. **`CatalogStore::CreateTableInTxn`** (`src/catalog/catalog_ddl_table.cpp:301-351`):
   - Whenever `req.columnar_mode == ColumnarStorageMode::APPEND_ONLY` and `!req.is_partitioned` (both standalone `APPEND_ONLY` tables and `APPEND_ONLY` child partitions):
     - Allocates a dedicated `pax_ledger_artifact_id = AllocateColumnarReplicaId()` (persisted in `TableCatalogEntry`), taking its own branch BEFORE the legacy `else if (req.columnar_replica.has_value())` async-replica branch so `replica_id` stays strictly `0` (no async `ChangeStream` HTAP replica!), while preserving `columnar_replica->compression`, `row_group_target_rows`, `order_by_col_ids`, and `order_by_desc` as the authoritative PAX encoding & clustering specification.
     - Initializes `storage_id = entry.table_id` (first active `S_stage` prefix in `cf_data`).
     - Sets `has_hidden_rowid = true` (since `APPEND_ONLY` forbids `PRIMARY KEY`) and allocates the hidden `_rowid` sequence slot (`seq:rowid:<tid>`).
   - For a partitioned parent (`req.is_partitioned && req.columnar_mode == APPEND_ONLY`):
     - Stores `columnar_mode = APPEND_ONLY`, `pax_ledger_artifact_id = 0`, and template `columnar_replica` encoding/order-by options inherited by all manually created and Stage 1C auto-interval child partitions.

5. **`TableOverlayMutationFlags::storage_gen_only`** (`src/catalog/catalog_types.hpp`, `src/catalog/catalog_ddl_table.cpp:1263-1267`):
   - Add `bool storage_gen_only = false;` to `TableOverlayMutationFlags`.
   - In `CatalogStore::StageTableMutationInTxn`, when `flags.storage_gen_only` is true, pass `RecordTableEpochMutation(tid, /*schema_mutated=*/false, /*replica_mutated=*/false, /*topology_mutated=*/false, /*storage_gen_mutated=*/true)` so `CatalogStore::ValidateStageAndCommitDdl` (`catalog_ddl_commit.cpp:84, 374-389`) takes the `TableDiffersOnlyInStorageGeneration` fast path and bumps **strictly `storage_gen_epoch`** (NEVER `schema_epoch`).

6. **`TRUNCATE` & `DROP` PAX Ledger & Same-Txn RYOW Fixes** (`src/catalog/catalog_ddl_table.cpp:883-892`, `src/txn/txn_commit_barrier.cpp:1116-1143`, `src/columnar/columnar_manager.cpp:1303-1317`):
   - `CatalogStore::TruncateTableInTxn`: extend `pax_ledger_->BuildRetireAllOpsForArtifact(...)` from `TIERED`-only to `TIERED || APPEND_ONLY` (covering both standalone and partitioned `APPEND_ONLY` tables) and reset `StatsManager` staging counters.
   - `TxnManager::ExecuteBarrierDdlCommit`: `journal.dropped_data_prefixes()` stores `old_storage_id` (not `table_id`). Filter unwound `TxnPaxWriteBuffer` `REGISTER_SEGMENT` ops by `dropped_table_prefix_ids.contains(op.storage_id)` for `TRUNCATE` (plus `dropped_committed_table_ids.contains(op.table_id) || deleted_meta_table_ids.contains(op.table_id)` for `DROP TABLE`) so:
     - `BEGIN; INSERT (Direct-to-PAX); TRUNCATE ao_t; COMMIT;` strips and unlinks pre-truncate `.pax` files cleanly, AND
     - `BEGIN; TRUNCATE ao_t; INSERT (Direct-to-PAX); COMMIT;` preserves post-truncate `.pax` files (which carry `op.storage_id == new_storage_id != old_storage_id`)!
   - `ColumnarManager::PinLedgerSegments`: filter out any RYOW `pax_write_buffer()` `REGISTER_SEGMENT` whose `op.storage_id` is present in `txn->ddl_journal().dropped_data_prefixes()` (or whose `op.table_id` is dropped in `txn->ddl_journal()`) so `BEGIN; INSERT (Direct-to-PAX); TRUNCATE ao_t; SELECT COUNT(*)` returns `0`.

### 3.2 Complete DDL & DML Validation Matrix (`src/binder/` & `src/ddl/`)

| Statement / Clause | `APPEND_ONLY` Behavior | SQLSTATE |
|---|---|---|
| `CREATE TABLE t (...) USING pax [WITH (...)]` or `WITH (columnar_mode = 'append_only', ...)` | **Allowed** for standalone and partitioned parent (`PARTITION BY RANGE/LIST/HASH`). `USING pax` + `columnar_mode = 'append_only'` is idempotent; `USING pax` + `columnar_mode != 'append_only'` or `columnar_replica` rejects (`22023`). `USING heap` + `columnar_mode = 'append_only'` rejects (`22023`). | — / `22023` |
| `PRIMARY KEY`, `UNIQUE`, `FOREIGN KEY` (table or column level), or `REFERENCES` targeting an `APPEND_ONLY` table | **Rejected** on `CREATE TABLE`, `ALTER TABLE ADD CONSTRAINT`, `ALTER TABLE ADD COLUMN ... PRIMARY KEY / UNIQUE / REFERENCES`. | `0A000` |
| `CREATE [UNIQUE] INDEX ... ON ao_table` (any AM: B-Tree, GIN, HNSW, BM25, Trigram, Graph, GiST/R-Tree) | **Rejected** on standalone `APPEND_ONLY` and `APPEND_ONLY` parents/children. | `0A000` |
| `columnar_tier`, `columnar_tier_after`, `columnar_hot_replica`, `columnar_replica` on `APPEND_ONLY` | **Rejected** (`columnar_tier` / `columnar_tier_after` / `columnar_hot_replica` / `columnar_replica` are invalid on `append_only`). | `22023` |
| `columnar_order_by`, `columnar_compression`, `columnar_row_group_rows` | **Allowed** on `CREATE TABLE` and `ALTER TABLE ... SET/RESET (...)` as an **O(1) metadata-only update** (allowed inside explicit transactions, matching `TIERED COLD` — NEVER falling through to `alter_table_executor.cpp:1288` `columnar_replica.reset()`!). Takes effect on subsequent Direct-to-PAX writes, `S_stage` flushes, and `L2_OLAP` compactions / `VACUUM`. | — |
| `partition_interval`, `partition_precreate`, `retention` on partitioned `APPEND_ONLY` parent | **Allowed**! Reuses Stage 1C auto-interval creation & TTL `retention` drops seamlessly (`EnsureAutoPartitionForRow` inherits `APPEND_ONLY` and allocates child `pax_ledger_artifact_id`). | — |
| `CREATE TABLE child PARTITION OF ao_parent ...` | Inherits `APPEND_ONLY` (rejects conflicting `USING heap`, `columnar_mode != 'append_only'`, PK/UNIQUE/FK). Child created with fresh `pax_ledger_artifact_id`. | — / `22023` / `0A000` |
| `ALTER TABLE ao_parent ATTACH PARTITION child ...` | Child MUST already be standalone `APPEND_ONLY` with zero indexes/PK/UNIQUE/FK (rejects `NONE`/`REPLICA`/`TIERED` with `0A000`). Runs read-only bound + `CHECK` validation scan via `ColumnarScanSession` (`OpenAppendOnly`) and attaches with zero data copy, preserving `child.pax_ledger_artifact_id` and active ledger segments! Preserves child's explicit `columnar_replica` (`compression`, `row_group_rows`, `order_by_col_ids`) if already set, or inherits parent defaults (remapping `order_by_col_ids` by column name to handle shifted child `col_id`s). | — / `0A000` / `23514` |
| `ALTER TABLE non_ao_parent ATTACH PARTITION ao_child` | **Rejected** (`0A000`: homogeneous mode-family violation). | `0A000` |
| `ALTER TABLE ao_parent DETACH PARTITION ao_child` | **Allowed**! Zero data copy: unlinks `parent_table_id = 0`, clears `partition_bound`, keeps `ao_child` as an independent standalone `APPEND_ONLY` table with its existing `pax_ledger_artifact_id`, ledger segments, and `S_stage`. | — |
| `ALTER TABLE t SET/RESET (columnar_mode = ...)` crossing `APPEND_ONLY` boundary | **Rejected** (`0A000`) both `NONE/REPLICA/TIERED -> APPEND_ONLY` and `APPEND_ONLY -> NONE/REPLICA/TIERED`. Direct `ALTER TABLE <child> SET/RESET (columnar_mode = ...)` already rejected by Stage 2B guard. | `0A000` |
| `ALTER TABLE ao_t ADD COLUMN` (NULL/const default), `DROP COLUMN`, `RENAME COLUMN`, `RENAME TABLE`, `SET/DROP DEFAULT` | **Allowed** (O(1) metadata-only schema evolution; `.pax` reader fills missing columns from `ColumnDef::default_value` / `NULL` using `col_id`). | — |
| `ALTER TABLE ao_t ADD CHECK (...)`, `ALTER COLUMN ... SET NOT NULL` | **Allowed** (read-only validation scan over `ColumnarScanSession::OpenAppendOnly`). | — / `23514` / `23502` |
| `ALTER TABLE ao_t ALTER COLUMN TYPE`, `ADD COLUMN` with volatile/`SERIAL`/`IDENTITY`/`GENERATED STORED` default, `ADD PRIMARY KEY` | **Rejected** (`0A000`: row-rewriting DDL unsupported on `APPEND_ONLY`). Enforced in `CheckNoColdPartitionsForRowRewrite` (renamed/extended to `CheckNoAuthoritativePaxForRowRewrite` in `src/ddl/alter_table_helpers.cpp`). | `0A000` |
| `UPDATE ao_t ...`, `DELETE FROM ao_t ...` | **Rejected** at bind time (`src/binder/bind_dml.cpp`) for standalone, partitioned parent, and child partitions. | `0A000` |
| `SELECT ... FROM ao_t ... FOR UPDATE / FOR NO KEY UPDATE / FOR SHARE / FOR KEY SHARE` | **Rejected** at bind time (`src/binder/bind_select.cpp`) whenever any locked target relation (or parent/child) has `EffectiveColumnarMode() == APPEND_ONLY`. | `0A000` |
| `INSERT INTO ao_t ... ON CONFLICT ...` | **Rejected** at bind time (`src/binder/bind_dml.cpp`: `"ON CONFLICT is not supported on append_only (USING pax) tables"`). | `0A000` |
| `INSERT INTO ao_t ... [RETURNING ...]`, `COPY ao_t FROM ...`, `COPY ao_t TO ...` | **Allowed**! | — |
| `TRUNCATE TABLE ao_t`, `DROP TABLE ao_t`, `ANALYZE ao_t`, `VACUUM [ao_t]` | **Allowed**! | — |

---

## 4. Dual-Path Write Engine (`PhysicalInsert`, `PhysicalPartitionInsert`, `CopyExecutor`)

### 4.1 `AppendOnlyWriteBuffer` Architecture (`src/execution/operators/append_only_write_buffer.{hpp,cpp}`)
To keep `src/execution/operators/insert.cpp` (currently 2,466 LOC) strictly below the 2,500-LOC TU ceiling (`scripts/check_layer_deps.py`) and avoid duplicating logic between `PhysicalInsert` and `CopyExecutor`, all `APPEND_ONLY` ingestion state lives in a dedicated helper `AppendOnlyWriteBuffer` owned via `std::unique_ptr<AppendOnlyWriteBuffer>` inside `PhysicalInsert` (allocated lazily ONLY when `table_->IsAppendOnly()` — zero overhead for heap/replica/tiered tables, requiring `<= 25` lines of delegation inside `insert.cpp`!).

**Critical `S_stage` Snapshot-Rotation Safety Rule (Bypassing `insert.cpp:1794`)**:
- For `table_->IsAppendOnly()`, `PhysicalInsert::Consume()` STILL runs `Catalog::CheckTableWriteCompatible(table_->table_id, *txn_)` (which validates `schema_epoch`, catching concurrent `TRUNCATE` / `DROP` / schema DDL with `40001`), but **SKIPS** the heap-only `table_->effective_storage_id_for_read_ts(read_ts) != table_->effective_storage_id()` abort check at `insert.cpp:1794`!
- Instead, `AppendOnlyWriteBuffer` handles both write paths safely even when a background `FlushStagingToPax` rotated `storage_id` (`S_old -> S_new`, bumping only `storage_gen_epoch`) after `txn_->read_ts()`:
  - **Direct-to-PAX path**: Stamps `StagedPaxSegmentOp::storage_id = ResolveAppendOnlyStageStorageId(catalog, *table_, txn_)` (`S_new`) and `artifact_id = table_->pax_ledger_artifact_id`; segment visibility depends strictly on `created_commit_ts`, independent of `storage_id` rotation!
  - **`S_stage` small-write path**: Resolves `write_sid = ResolveAppendOnlyStageStorageId(catalog, *table_, txn_)` (`Catalog::CurrentActiveStorageId(table_id)` under held `ROW_EXCLUSIVE` MDL -> `S_new`), writes rows + TOAST blobs into `0x01[S_new]` / `0x04[S_new]` (NEVER into retired `S_old`!), and registers `txn_->RecordStorageTableMapping(S_new, table_->table_id)` so `ColumnarScanSession::OpenAppendOnly()` Layer 3 exposes same-txn RYOW on `S_new` while Layer 2 serves committed rows from `S_old` at `read_ts`!

#### Lifecycle & Adaptive Mode Switching
```
Consume(chunk)
  │
  ├─ 1. Validate NOT NULL (23502), evaluate GENERATED STORED, validate CHECK (23514)
  │     & child partition_bound (23514) — identical to heap PhysicalInsert.
  ├─ 2. Append validated user rows to `DmlReturningState` (if RETURNING present).
  ├─ 3. Append validated rows into `AppendOnlyWriteBuffer`:
  │
  │     [State: BUFFERING]
  │       - Appends rows into compact chunk buffer tracked under `OperatorMemoryPool`.
  │       - Stays in BUFFERING while `buffered_rows < direct_write_min_rows`.
  │       - Transition trigger:
  │           `buffered_rows >= direct_write_min_rows`
  │           (default `rocksql.pax_direct_write_min_rows = 4096`; `0` forces immediate
  │           Direct-to-PAX even on 1-row inserts).
  │           Applies uniformly to BOTH `INSERT` and `COPY FROM` (zero `CopyExecutor`
  │           branching; tiny `COPY` < 4096 rows stages cleanly without `.pax` fragmentation,
  │           bulk `COPY` >= 4096 rows streams Direct-to-PAX with zero `cf_data` writes!).
  │         -> Promotes to `[State: DIRECT_PAX]`!
  │
  │     [State: DIRECT_PAX]
  │       - Allocates monotonic `_rowid` range via `catalog->AllocateRowIdRange(table_id, n, txn)`.
  │       - If `columnar_order_by` is configured: feeds rows into `PaxClusteringSorter`
  │         (bounded by `OperatorMemoryPool` + `SpillEngine` external sort fallback)
  │         and flushes sorted segments in batches of `row_group_target_rows` (default 65,536)
  │         or up to `kTargetDirectPaxSegmentRows` (e.g., 4 * `row_group_target_rows` = 262,144 rows / 64 MiB).
  │       - If unsorted: streams directly into `ColdSegmentStreamBuilder` (`PaxSegmentWriter`
  │         with `uses_ledger_commit_ts = true`, `fsync_on_finish = true`, atomic `.tmp -> .pax` rename).
  │       - Each finished `.pax` file is immediately staged via
  │         `txn->StagePaxSegmentOp(StagedPaxSegmentOp{REGISTER_SEGMENT, ...})` into `TxnPaxWriteBuffer`!
  │         (Lives in `stmt_ops_` until `CommitStatement()` -> invisible to current statement's
  │         own upstream scan -> 100% Halloween-immune for `INSERT INTO ao_t SELECT * FROM ao_t`!)
  │
Finalize()
  ├─ If `[State: BUFFERING]` (total statement rows < `direct_write_min_rows`):
  │    - Resolves `write_sid = ResolveAppendOnlyStageStorageId(catalog, *table_, txn)`
  │      (calls `catalog->CurrentActiveStorageId(table_->table_id)` when table is committed,
  │      falling back to `table_->effective_storage_id()` if table was created uncommitted in `txn`).
  │    - Calls `txn->RecordStorageTableMapping(write_sid, table_->table_id)`.
  │    - Allocates `_rowid` range via `catalog->AllocateRowIdRange(table_id, buffered_rows, txn)`.
  │    - Encodes each row (with `ToastCodec::EncodeRowWithToast` under `write_sid` for large
  │      varlen values!) and buffers `txn->BufferPut(0x01[write_sid]\0[_rowid], encoded_row, WriteIntent::INSERT)`.
  │    - Zero row locks acquired (`LockManager` untouched; `ROW_EXCLUSIVE` MDL suffices because
  │      `_rowid` is globally unique and `APPEND_ONLY` has zero PK/UNIQUE/UPDATE/DELETE).
  └─ If `[State: DIRECT_PAX]`:
       - Flushes remaining `PaxClusteringSorter` / `ColdSegmentStreamBuilder` rows, `fsync`s
         the artifact directory `<data_dir>/columnar/r_<artifact_id>/` once (`FsyncDirectoryBestEffort`),
         and stages the final `StagedPaxSegmentOp`s into `txn->pax_write_buffer()`.
```

#### Error, Cancellation & Savepoint Cleanup Safety
- If `Consume()` or `Finalize()` fails (e.g., `CHECK` violation on row #10,000 after segment #1 was already written and staged into `stmt_ops_`):
  - `AppendOnlyWriteBuffer` aborts any in-flight `PaxSegmentWriter` (unlinking `.tmp`).
  - `TxnStatementScope` calls `txn->RollbackStatement()`, which calls `TxnPaxWriteBuffer::RollbackStatement(&orphan_paths)` and immediately `unlink()`s every `.pax` file staged during the failed statement!
- If `ROLLBACK TO SAVEPOINT` or `ROLLBACK` runs after a statement committed into `committed_ops_`:
  - `Transaction::RollbackToSavepoint` / `TxnManager::Abort` collects all unwound `staging_file_path`s from `TxnPaxWriteBuffer` and unlinks them immediately!

#### Partitioned `APPEND_ONLY` Ingestion (`PhysicalPartitionInsert` & `CopyExecutor`)
- `PhysicalPartitionInsert` already routes contiguous runs of rows to lazily created per-child `PhysicalInsert` instances (`child_inserts_[child_tid]`), finalizing each child in `PhysicalPartitionInsert::Finalize()`.
- Each child `PhysicalInsert` owns its own `AppendOnlyWriteBuffer` scoped to that child's `pax_ledger_artifact_id` and `S_stage`.
- **Memory Bound Across Many Target Partitions**: If a single bulk `INSERT` / `COPY` fans out across $P$ child partitions simultaneously (e.g., $P = 100$), buffering $4,096$ rows per child could use significant RAM. Therefore `AppendOnlyWriteBuffer` tracks all buffered rows under the shared query `OperatorMemoryPool`; if `tracker_.TryReserve(...)` detects pressure above a per-statement cap (`work_mem` / `kMaxAppendOnlyBufferBytes`, default `8 MiB`), `PhysicalPartitionInsert` flushes the largest child buffer (to `S_stage` if below threshold or promoting to `DIRECT_PAX` if above threshold) — guaranteeing strict bounded memory even on high-fanout partitioned `COPY`!
- `CopyExecutor` (`src/server/copy/copy_executor.cpp`) already delegates to `PhysicalInsert` / `PhysicalPartitionInsert`, so `COPY ao_table FROM ...` inherits the full Direct-to-PAX + `S_stage` + partitioning + auto-interval + `CHECK` + `GENERATED` + `WHERE` pipeline automatically with zero duplicated encoding code!

### 4.2 Non-Barrier Group Commit, SSI & `StatsManager` Accounting
1. **Zero-Stall Group Commit (`src/txn/txn_commit_pipeline.cpp`)**:
   - Already implemented in Stage 2A! Pure Direct-to-PAX transactions set `has_ddl = false` and coalesce in `ExecuteDmlGroupBatch()` alongside concurrent OLTP transactions.
   - `StagePaxLedgerOpsCallback` writes each `cf_sys["pax_seg:<artifact_id>:<segment_id>"]` with `created_commit_ts = candidate_ts` into the shared `StorageWriteBatch` under one WAL sync.
   - `PublishPaxLedgerOpsCallback` publishes into `PaxSegmentLedger` strictly before `watermark_->Complete()`.
   - `SsiManager` already receives `staged.escalated_write_tables.insert(op.table_id)` so concurrent `SERIALIZABLE` range/full scans on `ao_table` detect phantom inserts (`40001`).
2. **Accurate `StatsManager` Separation (`src/common/base/table_stats_delta.hpp`, `src/txn/txn_commit_pipeline.cpp`, `src/txn/txn_commit_barrier.cpp`, `src/catalog/stats_manager.{hpp,cpp}`)**:
   - Extend `TableCommitStatsDelta` with `uint64_t pax_direct_rows = 0;` (merged in `MergeFrom` and checked in `Empty()`).
   - Populate `delta.pax_direct_rows += op.row_count` across ALL THREE `TxnManager` commit paths (`ExecuteDmlGroupBatch`, `ExecuteLargeTxnChunkedCommit`, and `ExecuteBarrierDdlCommit`) **strictly from `txn->pax_write_buffer_.CommittedOps()`** (user Direct-to-PAX `REGISTER_SEGMENT` writes — **NEVER** from `journal.pax_segment_ops()` maintenance flushes/compactions/seals, preventing double-counting!).
   - In `StatsManager::RecordCommittedTableMutations()`:
     - `delta.total_modifications + delta.pax_direct_rows` increments `slot->total_modifications` (driving `AUTO-ANALYZE`) and `delta.net_row_delta + static_cast<int64_t>(delta.pax_direct_rows)` increments `slot->live_row_delta` (driving online CBO cardinality).
     - **ONLY** row-store (`cf_data`) writes (`delta.total_modifications`, `delta.written_bytes`) increment `slot->writes_since_storage_swap` and `slot->bytes_since_storage_swap` — Direct-to-PAX `pax_direct_rows` NEVER touches `writes_since_storage_swap` or `first_stage_write_steady_ns`!
     - On `writes_since_storage_swap` transitioning from `0 -> >0`, atomically stamp `slot->first_stage_write_steady_ns` (`compare_exchange` from `0` to `now_ns`) so `AppendOnlyStorageManager` checks the `rocksql.pax_staging_flush_interval_ms` age threshold in **O(1) with zero RocksDB I/O**!
     - On `ResetColdPatchCounters(..., 0, 0)` or when `SubtractColdPatchCounters()` brings `writes_since_storage_swap` back to `0`, clear `slot->first_stage_write_steady_ns` to `0` (and if `writes_since_storage_swap > 0` after subtraction because tail deltas remain, stamp `now_ns` so remaining tail deltas still flush within `pax_staging_flush_interval_ms`).
   - **Startup Recovery Seed for `S_stage`**: Because `writes_since_storage_swap` and `first_stage_write_steady_ns` are volatile in-memory atomics (not persisted in `StatsManager::LoadFromDisk()`), `AppendOnlyStorageManager` runs a one-time O(1) prefix-seek seed pass on startup (`Database::Open()` / first maintenance pass): for every committed `APPEND_ONLY` table whose `writes_since_storage_swap == 0`, if `0x01[storage_id]` contains at least one row at `CurrentTimestamp()`, it seeds `writes_since_storage_swap = 1` and `first_stage_write_steady_ns = now_ns` so rows committed to `S_stage` before a clean restart or `SIGKILL` flush automatically within `pax_staging_flush_interval_ms`!

---

## 5. Unified Authoritative Read Path (`ColumnarScanSession::OpenAppendOnly`)

### 5.1 Three-Layer Merge Contract
When `ColumnarScanSession::Open(req)` sees `table_->IsAppendOnly()`, it dispatches to `OpenAppendOnly(req)` (never falling back to RowStore, failing closed on missing/corrupt committed `.pax` files).

```
OpenAppendOnly(req) at `read_ts = txn->read_ts()`:

Layer 1 — Authoritative `.pax` Segments (Parallel `ROW_GROUP` Morsels):
  - `manager_->PinLedgerSegments(table_->pax_ledger_artifact_id, read_ts, txn, pushed_predicates, pushed_rfs, &pruned)`
  - Includes:
      (a) Committed `PaxLedgerEntry` where `created_commit_ts <= read_ts && (retired_commit_ts == 0 || retired_commit_ts > read_ts)`.
      (b) Same-txn RYOW segments from `txn->pax_write_buffer().CommittedOps()` (strictly `committed_ops_`, NEVER `stmt_ops_` -> Halloween-safe!).
  - Full ZoneMap pruning (segment + row-group + mini-block), pushed Runtime Filters, Late Materialization, and multi-worker parallel `ROW_GROUP` morsels.
  - Because `uses_ledger_commit_ts == true` for all `APPEND_ONLY` segments, per-row `_commit_ts` decoding is skipped in O(1)!

Layer 2 — Snapshot `S_stage` Generation (`snap_sid = table_->effective_storage_id_for_read_ts(read_ts)`):
  - Scans `0x01[snap_sid]` via `TxnIterator` (`read_ts`, `committed_` RYOW, `include_statement = false`):
      * Returns committed rows at `<= read_ts` plus any same-txn committed-statement RYOW rows written to `snap_sid`.
      * Resolves external TOAST blobs via `TxnToastResolver(txn, /*include_statement=*/false)`.
      * Evaluates `pushed_predicates` & `pushed_rfs` vectorized on each decoded `DataChunk`.
  - **SSI Read Registration**: Whenever `txn->isolation_level() == SERIALIZABLE`, registers a table-level `SIRead` predicate lock on `table_->table_id` (already done via `RecordStorageTableMapping(snap_sid, table_->table_id)` + table scan SSI touch; explicitly ensure even an empty `APPEND_ONLY` table records a table-level `SIRead` lock so a concurrent Direct-to-PAX insert triggers `40001`!).

Layer 3 — Cross-Swap Same-Txn RYOW `S_stage` Generations:
  - Queries `txn->GetWrittenStorageIdsForTable(table_->table_id)`.
  - For every `extra_sid != snap_sid`:
      * Scans **strictly `TxnWriteBuffer` (`committed_` only, ZERO RocksDB reads!)** over prefix `0x01[extra_sid]` via a lightweight `Transaction::ForEachCommittedLocalWriteInPrefix(prefix, cb)` API.
      * Decodes rows with `TxnToastResolver(txn, /*include_statement=*/false)`, filters with `pushed_predicates` & `pushed_rfs`, and emits via `S_stage` morsel(s).
  - *Invariant Proof*:
      * Any rows in `extra_sid` written by OTHER transactions committed strictly AFTER `switch_ts > read_ts` and MUST NOT be visible -> zero RocksDB reads guarantees zero future leakage!
      * Any rows written by THIS transaction into `extra_sid` in prior committed statements of this transaction MUST be visible (RYOW) -> scanning `committed_` local writes guarantees 100% RYOW even across multiple 5-second background `S_stage` swaps inside one long `REPEATABLE READ` transaction!
      * Rows written in the CURRENT statement live in `stmt_write_set_` and are NOT scanned -> 100% Halloween immunity!
```

### 5.2 Parallelism & Zero-Overhead Fast Path
- **Morsel Scheduling**:
  - `Layer 1` emits `N` `MorselKind::ROW_GROUP` morsels (dispatched concurrently across all parallel workers!).
  - `Layer 2` + `Layer 3` are only scheduled when `S_stage` is non-empty (checked in O(1) via fast prefix seek / `HasCommittedWritesInPrefix` check — when `S_stage` is empty, `OpenAppendOnly()` emits **zero** `S_stage` morsels and runs at 100% pure parallel PAX speed!).
  - When `S_stage` has rows, a single `MorselKind::STAGE_SCAN` morsel streams `Layer 2` + `Layer 3` with O(1) RAM (no in-memory PK hash map needed because `APPEND_ONLY` has **zero updates and zero tombstones** — pure disjoint union of `.pax` + `S_stage`!).
- **Comparison with `OpenTieredCold`**:
  - Unlike `TIERED COLD` (which must build a PK override/tombstone overlay map to suppress patched/deleted `.pax` rows), `APPEND_ONLY` has **zero overwrites and zero deletions**! Therefore `OpenAppendOnly()` needs **ZERO override hash map, ZERO streaming-patch fallback, and ZERO PK deduplication** — it simply streams `.pax` row groups in parallel + streams `S_stage` rows sequentially in O(1) RAM!

### 5.3 Optimizer, `ANALYZE`, DDL Validation Scans & `EXPLAIN ANALYZE`
- **Optimizer**: `TableCatalogEntry::IsAuthoritativePax()` is already `true` for `IsAppendOnly()`, so:
  - `PhysicalScanCandidates` forces `StorageFormat::COLUMNAR_PAX` (zero RowStore fallback).
  - `PointPlanner` already skips keyless tables (`has_hidden_rowid == true`), so no `PointPlan` conflict exists.
  - `CostModelLogical` and `JoinOrderPricing` already price authoritative PAX scans accurately using `StatsManager` row counts + ZoneMap selectivity.
- **`ANALYZE`** (`src/execution/stats/stats_analyzer.cpp`): Extend `if (table.IsTieredCold())` -> `if (table.IsAuthoritativePax())` so `ANALYZE ao_table` (and `AUTO-ANALYZE`) samples directly from `ColumnarScanSession` (`OpenAppendOnly`)!
- **DDL Validation Scans** (`src/ddl/alter_table_rewrite.cpp`, `src/ddl/ddl_partition_executor.cpp`): Extend `if (tbl.IsTieredCold())` -> `if (tbl.IsAuthoritativePax())` so `ADD CHECK`, `SET NOT NULL`, and `ATTACH PARTITION` scan `APPEND_ONLY` tables cleanly through `ColumnarScanSession`.
- **`EXPLAIN ANALYZE`** (`src/plan/explain.cpp` & `ColumnarScanTelemetry`): Report `stage_rows=<N>` when `stage_rows_scanned > 0` on `APPEND_ONLY` scans (alongside existing `segments_pruned=<M>` and `patch_rows=<N> cold_tombstones=<K>` on `TIERED COLD`).

---

## 6. Online Background Maintenance (`AppendOnlyStorageManager`)

### 6.1 Component Placement & Lock Hierarchy
New cohesive module:
- `src/server/append_only_storage_manager.hpp` (forward-declares `Database` and `SessionActivity` only — zero `txn.hpp` / `lock_manager.hpp` fan-in!)
- `src/server/append_only_storage_manager.cpp`

Follows RockSQL's canonical lock order strictly:
- **Phase 1 (Long-running I/O & sorting)**:
  - Acquires `SHARE_UPDATE_EXCLUSIVE` MDL on target table (for standalone: `[target]`; for partition child: canonical sorted `[parent (SUE), child (SUE)]`).
  - Opens `pin_txn` (`REPEATABLE_READ READ_ONLY`) at `t0` to pin `FullHistoryTsLow() <= t0` and `OldestActiveReadTs() <= t0`.
  - Runs heavy disk/CPU work under `WorkloadTier::L2_OLAP` (`CooperativeScheduler::ShouldYieldFast` + `YieldIfHigherPriorityWaiting`) and `RootMemoryPool` accounting.
  - Releases Phase-1 `SUE` MDL while keeping `pin_txn` alive across the gap into Phase 2.
- **Phase 2 (Brief atomic switchover)**:
  - Begins `switch_txn` (`READ_COMMITTED READ_WRITE`).
  - Acquires canonical sorted `ACCESS_EXCLUSIVE` MDL (`[target]` for standalone; `[parent (SUE), child (ACCESS_EXCLUSIVE)]` for partition child — matching `TieredStorageManager` and `PartitionLifecycleManager` so zero AB-BA deadlocks are possible!).
  - Background maintenance always passes `non_blocking_mdl = true` (immediately skipping locked tables with `LOCK_NOT_AVAILABLE` rather than queuing behind OLTP queries). Explicit `VACUUM [table];` passes `non_blocking_mdl = false` (or `lock_timeout_ms`).

### 6.2 Pipeline 1 — `FlushStagingToPax(uint32_t table_id, bool force, ...)`
Converts accumulated `S_stage` rows into immutable `.pax` segment(s) online without disrupting concurrent `REPEATABLE READ` / `SERIALIZABLE` writers:

1. **O(1) Eligibility Pre-Check** (when `!force`):
   - Inspects `Catalog::GetColdPatchCounters(table_id)` -> `(writes, bytes)` and `GetFirstStageWriteSteadyNs(table_id)` against:
     - `writes >= db_->pax_staging_flush_rows()` (default `16,384`), OR
     - `bytes >= db_->pax_staging_flush_bytes()` (default `8 MiB`), OR
     - `writes > 0 && (now_ns - first_write_ns) >= db_->pax_staging_flush_interval_ms() * 1'000'000ULL` (default `5,000 ms`).
   - If none met, returns `transitioned = false` in O(1) with zero MDL acquisition and zero RocksDB reads!
2. **Phase 1 (`SUE` MDL + `pin_txn` at `t0`)**:
   - Samples `pre_t0_counters = catalog->GetColdPatchCounters(table_id)` BEFORE opening `pin_txn`.
   - Verifies `tbl_v1->IsAppendOnly() && tbl_v1->pax_ledger_artifact_id != 0`.
   - Checks if `0x01[s_stage_old]` has any row at `t0`. If empty -> `SubtractColdPatchCounters(table_id, pre_t0_counters)` and return `transitioned = false`.
   - Streams all rows in `0x01[s_stage_old]` at `t0` through `ColumnarManager::BuildColdSegmentsFromRowStore(...)` (reusing Stage 2B's exact streaming/clustering builder: sorted by `columnar_order_by` if configured, `uses_ledger_commit_ts = true`, `fsync` per file + `FsyncDirectoryBestEffort`!).
   - Releases Phase-1 `SUE` MDL while keeping `pin_txn` alive.
3. **Phase 2 (`ACCESS_EXCLUSIVE` MDL)**:
   - Re-reads `tbl_v2` and verifies schema/name/`storage_id`/`columnar_order_by` unchanged (else unlinks staged segments and retries up to `kMaxRetries`).
   - Allocates `s_stage_new = catalog->AllocateStorageId()`.
   - Replays any tail deltas on `0x01[s_stage_old]` in `(t0, switch_ts]` via `engine->ForEachRawDataDeltaInRange(...)` into `0x01[s_stage_new]` (re-externalizing any TOAST blobs under `0x04[s_stage_new]` via `ReencodeTailRowForTargetStorage`, using `WriteIntent::UPDATE_OR_DELETE` so `live_row_delta` is not double-counted!), and calls `switch_txn->CommitStatement()` whenever `tail_deltas > 0`!
   - Aborts `pin_txn` strictly BEFORE committing `switch_txn`.
   - Stages in `switch_txn->ddl_journal()`:
     - `REGISTER_SEGMENT` for each built `.pax` segment (stamped with `commit_ts` at commit).
     - `TableCatalogEntry` update: `updated.storage_id = s_stage_new`, `AppendReplacedStorageGeneration(&updated, s_stage_old, engine->FullHistoryTsLow())`.
     - **Critical Epoch Rule**: Pass `TableOverlayMutationFlags{.storage_gen_only = true}` to `CatalogStore::StageTableMutationInTxn`, which records `storage_gen_mutated = true, schema_mutated = false` so `CatalogStore::ValidateStageAndCommitDdl` (`catalog_ddl_commit.cpp:84, 374-389`) takes the `TableDiffersOnlyInStorageGeneration` path and bumps **ONLY `storage_gen_epoch`**, NOT `schema_epoch`! Thus concurrent `REPEATABLE READ` / `SERIALIZABLE` writers are **never** aborted with `40001`!
     - `RecordDeferredDrop({0x01[s_stage_old], 0x04[s_stage_old]})` (reclaimed by MVCC GC strictly once `OldestActiveReadTs() > switch_ts`).
   - Samples `pre_counters = catalog->GetColdPatchCounters(table_id)` under `ACCESS_EXCLUSIVE` MDL, commits `switch_txn` atomically, and calls `catalog->SubtractColdPatchCounters(table_id, pre_counters.first, pre_counters.second)`.

### 6.3 Pipeline 2 — `CompactAppendOnlySegments(uint32_t table_id, bool force, ...)`
Merges fragmented or stale-order `.pax` segments into fewer, larger `columnar_order_by`-sorted `.pax` segments in `L2_OLAP`:

1. **Eligibility & Selection**:
   - Inspects `active_segs = ledger->GetActiveSegments(artifact_id, now_ts)`.
   - Eligible when:
     - `active_segs.size() >= db_->pax_compaction_min_segments()` (default `8`), OR
     - `force && active_segs.size() >= 2` (explicit `VACUUM [table];`), OR
     - Any active segment has stale `columnar_order_by` (`ColdSegmentsHaveStaleOrderBy(*tbl, active_segs)` — e.g., after `ALTER TABLE ao_t SET (columnar_order_by = 'ts')`!).
   - **Bounded Compaction Window**: To avoid rewriting a 100 GiB table on every small flush, automatic background compaction (`!force` and not stale-order) selects **small/uncompacted segments** (`file_size_bytes < kTargetCompactedSegmentBytes` [default `64 MiB`], or overlapping `order_by` bounds) up to a per-pass input cap (`kMaxCompactionInputBytes` = `512 MiB` / `kMaxCompactionInputSegments` = `64`), requiring at least `pax_compaction_min_segments` eligible inputs (or `>= 2` when `force == true`). Stale-order compaction or explicit `VACUUM ao_t;` compacts all eligible segments cleanly.
2. **Phase 1 (`SUE` MDL + `pin_txn` at `t0`)**:
   - Captures exact `source_segment_ids` from `active_segs` at `t0`.
   - Streams all rows from ONLY those `source_segment_ids` (using `ColumnarManager::BuildCompactedSegmentsFromSegmentIds(...)` — reusing `PaxClusteringSorter` + `ColdSegmentStreamBuilder` with `uses_ledger_commit_ts = true`, `fsync`, and `FsyncDirectoryBestEffort`)!
   - **Why `uses_ledger_commit_ts = true` is 100% MVCC-Exact**:
     - Every source segment in `source_segment_ids` has `created_commit_ts <= t0 < compact_ts`.
     - Phase 2 atomically sets `source.retired_commit_ts = compact_ts` AND `new_seg.created_commit_ts = compact_ts`.
     - Any reader at `read_ts < compact_ts` skips `new_seg` and reads the un-retired source segments (preserving exact per-segment historical visibility!).
     - Any reader at `read_ts >= compact_ts` skips the retired source segments and reads `new_seg`, where 100% of rows committed at `<= t0 < compact_ts <= read_ts`!
     - Zero `_commit_ts` column bloat on disk!
   - Releases Phase-1 `SUE` MDL while keeping `pin_txn` alive.
3. **Phase 2 (`ACCESS_EXCLUSIVE` MDL)**:
   - Re-verifies `tbl_v2->IsAppendOnly()` and that every `seg_id` in `source_segment_ids` is still active (`retired_commit_ts == 0`) at `switch_ts` (if another compaction or `TRUNCATE` already retired any source segment, unlinks built files and exits/retries cleanly!).
   - **Notice**: Any new Direct-to-PAX segments committed concurrently during Phase 1 have brand-new `segment_id`s NOT in `source_segment_ids` — they remain completely untouched and active!
   - Aborts `pin_txn` before commit.
   - Stages ONLY `RETIRE_SEGMENT(source_segment_ids)` + `REGISTER_SEGMENT(built_segments)` in `switch_txn->ddl_journal()` — **NO `TableCatalogEntry` mutation, NO `schema_epoch` bump, NO `storage_id` swap!**
   - Commits atomically! Retired `.pax` files are unlinked automatically by MVCC GC (`PaxSegmentLedger::ReclaimRetiredSegments`) once `OldestActiveReadTs() > compact_ts` (and immediately on restart after `SIGKILL`).

### 6.4 `ResourceScheduler` Periodic Loop & `VACUUM` Integration
1. **`ResourceScheduler`** (`src/server/resource_scheduler.{hpp,cpp}`):
   - Add `append_only_maint_thread_` + `append_only_maint_stop_` + `append_only_maint_run_mu_` (mirroring `partition_maint_thread_` identically: spawned in `StartMaintenance(...)` when `append_only_maintenance_interval_ms > 0`, joined cleanly in `Stop()` strictly BEFORE `scheduler_->Stop()` for TSan cleanliness!).
   - Default poll interval: `1,000 ms` (or `min(pax_staging_flush_interval_ms, 1000)` when enabled; `0` disables background thread in unit tests that drive `Database::RunAppendOnlyMaintenanceNow()` deterministically).
   - Dispatches each pass onto `CooperativeScheduler` at `WorkloadTier::L2_OLAP`.
2. **`Database::RunAppendOnlyMaintenanceNow()`** & **`AppendOnlyStorageManager::SetClockForTest(...)`**:
   - Injectable monotonic steady clock (`std::function<int64_t()>` returning steady nanoseconds) enables 100% deterministic, zero-sleep testing of the `5,000 ms` `pax_staging_flush_interval_ms` idle flush trigger!
3. **`VACUUM` Integration (`VACUUM;` and Targeted `VACUUM [schema.]table;`)** (`src/parser/ast.hpp`, `src/parser/parse_utility.cpp`, `src/server/mdl_extractor.cpp`, `src/server/session.cpp`, `src/server/database.cpp`):
   - **Parser / AST (`ast::VacuumStmt`)**: Lift the `0A000` gate for single-target `VACUUM [schema.]table;` (multi-table `VACUUM t1, t2;` or unsupported PG options like `VACUUM FULL` / `VACUUM ANALYZE` remain `0A000`; update existing unit test `tests/unit/dml_index_parser_binder_test.cpp:234`).
   - **Transaction Block Guard (`25001`)**: Per PostgreSQL, `VACUUM` (targeted `VACUUM [schema.]table;`) inside an explicit `BEGIN ... COMMIT` block fails immediately with `SqlState::ACTIVE_SQL_TRANSACTION` (`"VACUUM cannot run inside a transaction block"`). (Bare `VACUUM;` preserves backward compatibility with existing tests, or rejects inside explicit txns only if no existing test calls bare `VACUUM` inside `BEGIN` — builder verifies before gating bare `VACUUM;`.)
   - **Target Semantics for `VACUUM [schema.]table;`**:
     - Resolve target in `Catalog` (missing table -> `42P01 UNDEFINED_TABLE`; view/sequence/non-table -> `42809 WRONG_OBJECT_TYPE`).
     - **`APPEND_ONLY` standalone table**: Runs `AppendOnlyStorageManager::FlushStagingToPax(tid, /*force=*/true)` + `CompactAppendOnlySegments(tid, /*force=*/true)` (blocking MDL with `lock_timeout_ms`), then runs `db_->RunVacuum()` (MVCC GC + retired PAX reclamation).
     - **`APPEND_ONLY` partitioned parent**: Cascades across all child partitions, flushing `S_stage` and compacting `.pax` on each child, then runs `db_->RunVacuum()`.
     - **`TIERED` cold child / partitioned parent**: Runs `TieredStorageManager::CompactColdPartitionPatches(child_tid, /*force_if_any_patch_or_stale_order=*/true)` on each `COLD` child, then runs `db_->RunVacuum()`.
     - **`NONE` / `REPLICA` heap table**: Runs `db_->RunVacuum()` (MVCC GC + deferred drops) cleanly.
   - **Bare `VACUUM;`**: Runs `TieredStorageManager::CompactAllEligibleColdPartitions(/*force=*/true, /*non_blocking_mdl=*/true)` + `AppendOnlyStorageManager::MaintainAllAppendOnlyTables(/*force_flush=*/true, /*force_compact=*/true, /*non_blocking_mdl=*/true)` (non-blocking so bare `VACUUM;` never deadlocks or stalls behind concurrent OLTP queries!), followed by MVCC GC + retired PAX segment reclamation.

---

## 7. Crash Recovery (`SIGKILL`) & Fault-Injection Matrix

| Crash Point (`ROCKSQL_TEST_APPEND_ONLY_CRASH_POINT`) | On-Disk State at `SIGKILL` | Recovery on `Database::Open()` | Guaranteed Post-Recovery Invariant |
|---|---|---|---|
| `direct_pax_before_commit` | `.pax` file `fsync`'d under `r_<artifact_id>/`, NOT in `cf_sys` `PaxSegmentLedger` | `ColumnarManager::RecoverOnOpen()` sweeps unregistered `.pax` & `.tmp*` files | 0 visible uncommitted rows; 0 orphan `.pax` files on disk |
| `direct_pax_after_commit` | `.pax` file `fsync`'d + `cf_sys["pax_seg:..."]` durable in RocksDB WAL | `Catalog::Load()` loads `PaxSegmentLedger`; `RecoverOnOpen()` verifies `"RSPX"` magic + `footer_xxh3` | 100% committed rows immediately visible; cross-table OLTP + `APPEND_ONLY` atomicity intact |
| `stage_flush_phase1_before_commit` | Phase-1 `.pax` file `fsync`'d on disk; `S_stage_old` untouched; `storage_id` unchanged | Unregistered `.pax` swept on open; `S_stage_old` remains active | 100% committed `S_stage` rows intact; 0 duplicates; 0 orphan `.pax` files |
| `compaction_phase1_before_commit` | Compacted `.pax` file `fsync`'d; old segments still active (`retired_commit_ts == 0`) | Unregistered compacted `.pax` swept on open; old segments verified intact | 100% committed rows intact; 0 orphan `.pax` files |
| Post-Phase-2 `SIGKILL` (after `FlushStagingToPax` or `CompactAppendOnlySegments`) | New `.pax` registered; old segments retired (`retired_commit_ts > 0`); `S_stage_old` in `DeferredDropQueue` | `Catalog::Load()` + `ReclaimRetiredSegments(reclaim_all_retired=true)` immediately unlinks retired `.pax` files and replays deferred drop | 100% committed rows visible from new `.pax` + `S_stage_new`; 0 retired `.pax` files left behind |

**Fail-Closed Integrity Rule**: If a committed `PaxLedgerEntry` (`retired_commit_ts == 0`) for any `APPEND_ONLY` table is missing on disk or fails `"RSPX"` magic / `footer_xxh3` verification during `Database::Open()` or `ColumnarScanSession::OpenAppendOnly()`, RockSQL MUST fail closed with `SqlState::DATA_CORRUPTED` — never silently drop committed rows.

---

## 8. GUCs, Configuration & Telemetry

### 8.1 New GUCs (`src/common/base/config.hpp`, `src/server/session_config.hpp`, `src/server/guc_registry.{hpp,cpp}`, `src/server/database.{hpp,cpp}`)

| GUC Name | Type | Default | Range | Mutability | Effect |
|---|---|---|---|---|---|
| `rocksql.pax_direct_write_min_rows` | `uint64_t` | `4096` | `0 .. 10'000'000` | `USERSET` | Minimum rows in one `INSERT` / `COPY` statement before promoting `AppendOnlyWriteBuffer` to Direct-to-PAX (`0` forces Direct-to-PAX even for 1-row inserts, useful for bulk pipelines & tests). |
| `rocksql.pax_staging_flush_rows` | `uint64_t` | `16384` | `1 .. 100'000'000` | `GLOBAL_ADMIN` | Row-count threshold triggering background `FlushStagingToPax`. |
| `rocksql.pax_staging_flush_bytes` | `uint64_t` | `8388608` (8 MiB) | `4096 .. 4 GiB` | `GLOBAL_ADMIN` | Byte-size threshold triggering background `FlushStagingToPax`. |
| `rocksql.pax_staging_flush_interval_ms` | `uint64_t` | `5000` (5 s) | `100 .. 3'600'000` | `GLOBAL_ADMIN` | Max age of buffered rows in `S_stage` before background `FlushStagingToPax`. |
| `rocksql.pax_compaction_min_segments` | `uint64_t` | `8` | `2 .. 1024` | `GLOBAL_ADMIN` | Minimum eligible active `.pax` segments before background `CompactAppendOnlySegments` triggers. |

Also add `DbConfig::append_only_maintenance_interval_ms` (default `1000` ms, `0` disables background thread — mirroring `partition_maintenance_interval_ms`).

### 8.2 Virtual Catalog & Telemetry Updates
- **`pg_catalog.pg_am`**: Already exposes `pax` (`oid = 3301`, `amtype = 't'`); verify test coverage alongside `heap` (`oid = 2`).
- **`pg_catalog.pg_class`**: Already outputs `relam = 3301` (`kPgPaxTableAmOid`) for `APPEND_ONLY` tables; extend `pg_live_catalog_tables.cpp:312-324` so `reloptions` also emits `columnar_mode=append_only` (plus `columnar_order_by=...`, `columnar_compression=...`, `columnar_row_group_rows=...`).
- **`pg_catalog.rocksql_columnar_tables`** (`src/server/database.cpp:902-905, 938-971`):
  - Only populate `storage_tier` (`"hot"` / `"cold"`) when `tbl->EffectiveColumnarMode() == ColumnarStorageMode::TIERED && !tbl->is_partitioned`; leave `storage_tier` as `NULL` for `REPLICA`, `APPEND_ONLY`, and partitioned parents.
  - Extend the authoritative-PAX stats branch from `if (tbl->IsTieredCold() ...)` to `if (tbl->IsAuthoritativePax() ...)` so `APPEND_ONLY` tables report exact `ledger_segments`, `total_rows` (sum of active `.pax` segment rows), `pax_disk_bytes`, `patch_rows` (live committed `S_stage` row count at pinned `pin_txn->read_ts()`), `order_by`, and `retention`.

---

## 9. Module-Layer Firewall & File Impact Summary

All new and touched files respect `scripts/check_layer_deps.py` strictly (zero cycles, zero upward includes, every TU well below 2,500 LOC):

| Layer | Files | Responsibility |
|---|---|---|
| `src/common/` | `base/config.hpp`, `base/table_stats_delta.hpp` | Stage 2C `DbConfig` defaults & bounds for `pax_*` GUCs & `append_only_maintenance_interval_ms`; `TableCommitStatsDelta::pax_direct_rows` |
| `src/txn/` | `txn.{hpp,cpp}`, `txn_write_buffer.{hpp,cpp}`, `txn_commit_pipeline.cpp`, `txn_commit_barrier.cpp` | `GetWrittenStorageIdsForTable()`, `ForEachCommittedLocalWriteInPrefix()`, `pax_direct_rows` across all 3 commit paths (strictly `pax_write_buffer_`), `TRUNCATE` `op.storage_id` filter in `ExecuteBarrierDdlCommit` |
| `src/catalog/` | `catalog_types.hpp`, `catalog.{hpp,cpp}`, `catalog_ddl_table.cpp`, `sequence_manager.{hpp,cpp}`, `stats_manager.{hpp,cpp}`, `pg_catalog/pg_live_catalog_tables.cpp` | `IsAppendOnly()`, `TableOverlayMutationFlags::storage_gen_only`, `CurrentActiveStorageId()`, `AllocateRowIdRange()`, `CreateTableInTxn` & `TruncateTableInTxn` `APPEND_ONLY` ledger ops, `first_stage_write_steady_ns` + `pax_direct_rows` stats separation, `reloptions` `columnar_mode=append_only` |
| `src/columnar/` | `columnar_manager.{hpp,cpp}`, `columnar_manager_cold.cpp` | Filter truncated `dropped_data_prefixes()` RYOW segments in `PinLedgerSegments`, expose reusable streaming Direct-to-PAX segment builder & `BuildCompactedSegmentsFromSegmentIds` |
| `src/parser/` | `ast.hpp`, `parse_utility.cpp` | Targeted `VACUUM [schema.]table;` AST & parser support (`VacuumStmt::target_schema` / `target_table`) |
| `src/binder/` | `bind_ddl_partition.cpp`, `bind_ddl_alter.cpp`, `bind_ddl.cpp`, `bind_ddl_index.cpp`, `bind_dml.cpp`, `bind_select.cpp` | Lift Stage 2C `0A000` gate; enforce complete `APPEND_ONLY` DDL/DML/index/constraint/locking validation matrix |
| `src/ddl/` | `alter_table_helpers.cpp`, `alter_table_executor.cpp`, `alter_table_rewrite.cpp`, `ddl_partition_executor.cpp` | `CheckNoAuthoritativePaxForRowRewrite`, O(1) metadata reloption update on `APPEND_ONLY` (no `columnar_replica.reset()`), reject cross-family `APPEND_ONLY` transitions, `ATTACH`/`DETACH` zero-copy `APPEND_ONLY` support, `ADD CHECK`/`SET NOT NULL`/`ATTACH` scan via `IsAuthoritativePax()` |
| `src/execution/` | `operators/append_only_write_buffer.{hpp,cpp}` (new), `operators/dml_operators.hpp`, `operators/insert.cpp` (<= 25 lines added, staying < 2,500 LOC), `operators/partition_dml.cpp`, `scan/columnar_scan_session.{hpp,cpp}`, `stats/stats_analyzer.cpp` | Adaptive Direct-to-PAX + `S_stage` write buffer, `OpenAppendOnly()` 3-layer MVCC/RYOW/SSI scan, `ANALYZE` via `IsAuthoritativePax()` |
| `src/plan/` | `explain.cpp` | Surface `stage_rows=` in `EXPLAIN ANALYZE` for `APPEND_ONLY` scans |
| `src/server/` | `append_only_storage_manager.{hpp,cpp}` (new), `resource_scheduler.{hpp,cpp}`, `database.{hpp,cpp}`, `session_config.hpp`, `guc_registry.{hpp,cpp}`, `session.cpp`, `session_utility.cpp`, `mdl_extractor.cpp` | Online `FlushStagingToPax` (with startup recovery seed) & `CompactAppendOnlySegments`, background `append_only_maint_thread_`, `VACUUM` hook, Stage 2C GUCs, `rocksql_columnar_tables` telemetry |

---

## 10. Verification & Fault-Injection Gates

Stage 2C is complete ONLY when all of the following pass on fresh builds after final edits:
1. **Compile Firewall & Hygiene**: `python3 scripts/check_layer_deps.py` exits `0` (0 cycles, 0 firewall violations, 0 new >2,500-LOC TU warnings); 0 compiler warnings on all touched TUs.
2. **Unit Tests**:
   - `PartitionBinderTest` extended with full `APPEND_ONLY` DDL/DML/constraint/index/mode-family rejection & acceptance matrix.
   - `ColumnarManagerTest` extended with `OpenAppendOnly` 3-layer scan (`.pax` + `S_stage` + cross-swap RYOW + Halloween + `SAVEPOINT`).
   - `TxnWriteBufferTest` extended with `ForEachCommittedLocalWriteInPrefix` (in-memory & spilled) + `pax_direct_rows` stats separation.
3. **End-to-End Integration & Oracle Equivalence (`tests/integration/columnar_stage2c_test.cpp`)**:
   - Standalone & partitioned `CREATE TABLE ... USING pax` / `columnar_mode = 'append_only'`, auto-interval creation + TTL retention drop, zero-copy `ATTACH`/`DETACH`, O(1) `ADD`/`DROP COLUMN`, `ADD CHECK`, `SET NOT NULL`, `TRUNCATE`, `DROP`, `pg_am`, `pg_class.relam`, `pg_catalog.rocksql_columnar_tables`.
   - Dual-path write oracle equivalence against flat heap table: small `INSERT`s (`< 4096` -> `S_stage`), bulk `INSERT ... SELECT` (`>= 4096` -> Direct-to-PAX with zero `cf_data` writes verified!), `COPY FROM` & `COPY TO`, `INSERT ... RETURNING`, `INSERT INTO ao_t SELECT * FROM ao_t` (Halloween), TOAST large incompressible payloads across both paths, `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` orphan `.pax` unlink, and cross-table atomic OLTP + `APPEND_ONLY` commits.
   - Concurrency & Isolation: `REPEATABLE READ` writer surviving background 5s `FlushStagingToPax` with **zero `40001`** (`storage_gen_epoch`-only bump) + exact cross-swap RYOW visibility; `SERIALIZABLE` SSI phantom detection (`40001`) across Direct-to-PAX and `S_stage`; Phase-1 concurrent tail-delta injection during `FlushStagingToPax` & concurrent Direct-to-PAX commits during `CompactAppendOnlySegments`.
   - Deterministic clock background `FlushStagingToPax` (rows / bytes / 5s age) + `CompactAppendOnlySegments` (`>= 8` segments + stale `columnar_order_by` re-clustering) + explicit `VACUUM ao_t;` & bare `VACUUM;`.
   - Real `fork() + execve()` `SIGKILL` crash-recovery harness across all 4 crash points (`direct_pax_before_commit`, `direct_pax_after_commit`, `stage_flush_phase1_before_commit`, `compaction_phase1_before_commit` + post-Phase-2).
4. **Triple-Sanitizer Verification**: Default (`build`) + ASan/UBSan (`build-asan`, `ASAN_OPTIONS=detect_container_overflow=0`) + TSan (`build-tsan`) 100% green, followed by an adversarial whole-branch code review.

---

## 11. Decisions Left to the Builder

During `writing-plans` and implementation, the builder may settle these local details without re-consulting the spec author:
- Exact internal helper decomposition across `append_only_write_buffer.cpp` and `columnar_manager_cold.cpp` (keeping every TU < 2,500 LOC).
- Exact chunking cadence (`kTargetDirectPaxSegmentRows` / `kTargetDirectPaxSegmentBytes`) inside `AppendOnlyWriteBuffer` and `kMaxCompactionInputBytes` / `kMaxCompactionInputSegments` inside `AppendOnlyStorageManager`.
- Exact `ColumnarManager` method signatures for exposing streaming Direct-to-PAX segment creation without leaking `PaxSegmentWriter` headers into `src/execution/` (preserving Rule 3c compile firewall!).
