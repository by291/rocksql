# Columnar Storage Stage 2B: `TIERED` Hot/Cold Storage Engine & Lightweight Patch Overlay — Long-Term Architecture Design Specification

**Date:** 2026-12-20
**Status:** Ready for Approval (Builder Check Completed)
**Parent Roadmap:** `docs/superpowers/specs/2026-12-19-partitioning-and-columnar-modes-design.md` (Stage 2B of 6)
**Prerequisite Stages:** Stage 1A (`RANGE`/`LIST`/`HASH` Partitioning Catalog & MDL), Stage 1B (Partition Pruning, Parallel Scan & DML Routing), Stage 1C (`partition_interval` Auto-Creation, `topology_epoch` & TTL `retention`), Stage 2A (`columnar_order_by` Clustering Sort Key & `cf_sys` PAX Segment Ledger Foundation)
**Target Location:** `docs/superpowers/specs/2026-12-20-columnar-stage-2b-tiered-storage-design.md`

---

## 1. Intent, Goals, Non-Goals & Anti-Goals

### 1.1 Intent
RockSQL's Stage 1A–1C declarative partitioning and Stage 2A PAX Segment Ledger + clustering sort key laid the exact structural foundation for authoritative columnar storage. Until now, however, every table and partition still keeps its authoritative truth in RocksDB `cf_data`, meaning historical partitions cannot shed row-store storage amplification (`1.5x–2.5x` when paired with an async PAX replica) without manually archiving and dropping data.

**Stage 2B** activates RockSQL's second columnar storage mode — **`columnar_mode = 'tiered'`** — for declarative partitioned tables. In `tiered` mode:
- **Hot partitions (`storage_tier = HOT`)** remain authoritative in RocksDB `cf_data` (optionally maintaining an async PAX replica when `columnar_hot_replica = on`) for full OLTP throughput.
- **Cold partitions (`storage_tier = COLD`)** seal their committed rows into sorted, compressed, immutable `.pax` segments governed by the `cf_sys` `PaxSegmentLedger`, atomically swap their active `storage_id` to a fresh empty **`S_patch`** prefix, and reclaim the entire pre-seal hot `cf_data`/`cf_blob` range in O(1) via `DeferredDropQueue` once pre-seal MVCC snapshots complete.
- **Transparent Late Mutations (TimescaleDB 2.11+ Semantics)**: Cold partitions remain 100% SQL-writable (`INSERT`, `UPDATE`, `DELETE`, `ON CONFLICT`, `SELECT ... FOR UPDATE`, cross-partition `UPDATE` moves) via `S_patch` + a 2-byte `RowCodec` cold-tombstone sentinel (`{0x00, 0x00}`) — zero read-only failures and zero synchronous multi-GB decompression stalls.
- **Lifecycle Automation & Self-Maintenance**: Cold `S_patch` overlays re-compact automatically (and on `VACUUM`) back into sorted `.pax` segments; partitions can be manually sealed/thawed online via `ALTER TABLE child SET (columnar_tier = 'cold' | 'hot')`, or automatically sealed in the background by `PartitionLifecycleManager` Phase 3 when `upper_bound <= now() - columnar_tier_after`.

### 1.2 Goals
1. **Declarative `TIERED` DDL & Homogeneous Mode-Family Enforcement**:
   - Lift Stage 2B `0A000` gates in `Binder` & DDL executors for `columnar_mode = 'tiered'`, `columnar_tier_after`, `columnar_hot_replica`, and per-child `columnar_tier = 'cold' | 'hot'`.
   - Enforce the strict `TIERED` mode-family contract: `tiered` requires a partitioned table (`PARTITION BY ...`), disallows non-PK `UNIQUE`, `B-Tree`/`GIN` secondary indexes, and sidecar indexes (`HNSW`/`BM25`/`Trigram`/`Graph`/`Spatial`), permits `PRIMARY KEY` and outgoing `FOREIGN KEY`, and supports `ATTACH`/`DETACH PARTITION` rules cleanly.
2. **Online Two-Phase `HOT -> COLD` Sealing, `COLD -> COLD` Patch Re-Compaction, and `COLD -> HOT` Thawing**:
   - Unified `TieredStorageManager` executing non-blocking Phase 1 prebuild under `SHARE_UPDATE_EXCLUSIVE` MDL + brief Phase 2 `ACCESS_EXCLUSIVE` switchover with `(t0, switch_ts]` tail replay, atomic `PaxSegmentLedger` + `cf_meta` + `DeferredDropQueue` commit, and full `SIGKILL` crash safety.
   - Re-use the exact two-phase online protocol for manual `ALTER TABLE child SET (columnar_tier = 'cold' | 'hot')` (intercepted in `Session::ExecuteInIdleState()` before `TxnStatementScope`, autocommit-only; `25001` inside explicit `BEGIN ... COMMIT`), database-wide bare `VACUUM;`, and background `columnar_tier_after` sealing / `S_patch` re-compaction.
3. **2-Byte Cold-Tombstone Sentinel, `TxnWriteBuffer` Intent Parity & Zero-Overhead FCW Integration**:
   - Introduce `RowCodec::kColdPatchTombstoneBytes = {0x00, 0x00}` and `RowCodec::IsColdPatchTombstone(std::string_view)`.
   - Add `WriteIntent::COLD_DELETE` and `WriteIntent::COLD_DELETE_NEW` (0 extra bytes in `WriteEntry`), updating `TxnWriteBuffer` (`MergeStatementEntry` / `GetPendingStatementWriteState`), `TxnManager` FCW (`StageAndValidateTxnWrites`, strictly gated on `0x01` keys), and `CheckPostLockRow` (`READ COMMITTED` EPQ) with **zero overhead on normal OLTP row-store paths**.
4. **Unified Cold Row Lookup (`ColdRowLookup`), Outgoing `FOREIGN KEY` Enforcement & Cold Partition Scan (`ColumnarScanSession`)**:
   - Provide `ColumnarManager::LookupColdRowByPk()` (`S_patch` + RYOW first; on miss, per-segment PK ZoneMap + lazy 10-bit/key Blocked Bloom Filter cached under `RootMemoryPool::COLUMNAR_CACHE` + 4K Mini-Block probe) powering `PointExecutor`, `PhysicalIndexScan` PK point-lookup (`PointPlanner` point `UPDATE`/`DELETE`), `PhysicalInsert` PK uniqueness / `ON CONFLICT`, `PhysicalUpdate`, `PhysicalDelete`, `PhysicalLockRows` (`FOR UPDATE`), and `FkEnforcer`.
   - Split cold outgoing-FK enforcement (`FindMatchingChildRows` via `ColumnarScanSession`, cold post-lock check, and `kColdPatchTombstone`/patch writes for `ON DELETE CASCADE` / `ON UPDATE CASCADE | SET NULL | SET DEFAULT`) into a dedicated TU `src/execution/fk_enforcer_cold.cpp` so `fk_enforcer.cpp` stays cleanly bounded.
   - Upgrade `ColumnarScanSession` to merge Cold PAX segments + `S_patch` + RYOW under `OperatorMemoryPool` accounting, with a zero-overhead fast path when `S_patch` and RYOW are empty and an O(1)-RAM **streaming `S_patch` fallback** when `S_patch + RYOW` exceeds memory budget (never OOM, never silently drop rows).
   - Route `COLD` partition `ANALYZE`, `HasAnyLiveRow`, `ScanConcreteTableRows`, and `StreamValidateTableRows` (`ADD CHECK` / `SET NOT NULL`) through `ColumnarScanSession` (`OpenTieredCold()`) instead of raw `cf_data` scans.
5. **Background Auto-Tiering, Telemetry & GUCs**:
   - Wire `PartitionLifecycleManager` Phase 3 (`columnar_tier_after`) and automatic `S_patch` re-compaction thresholds (`rocksql.tiered_patch_compact_rows`, `rocksql.tiered_patch_compact_bytes`).
   - Expose `tiered` / `storage_tier` / `patch_rows` observability via `pg_class.reloptions`, `pg_catalog.rocksql_columnar_tables` (or extended `rocksql_columnar_replicas`), and `EXPLAIN (ANALYZE, BUFFERS)`.

### 1.3 Non-Goals (Deferred to Stage 2C or Beyond)
- **`append_only` (`USING pax`) storage mode** and `S_stage` micro-batching: Stage 2C.
- **Standalone non-partitioned `TIERED` tables**: Explicitly disallowed (`22023`); standalone tables use `none`, `replica`, or (in Stage 2C) `append_only`.
- **Row-rewriting `ALTER TABLE`** (`ALTER COLUMN TYPE`, volatile/`SERIAL`/`IDENTITY`/`GENERATED STORED` `ADD COLUMN`, `ADD/DROP PRIMARY KEY`) while any partition is `COLD`: Rejected with `0A000` advising `ALTER TABLE <child> SET (columnar_tier = 'hot')` first.
- **Incoming `FOREIGN KEY` referencing a `TIERED` partitioned table**: Incoming FKs onto partitioned tables are already disallowed by Stage 1A/1B.
- **On-disk persistent PK Bloom index files**: Bloom filters for cold `.pax` segments are built lazily in memory under `RootMemoryPool::COLUMNAR_CACHE` and evicted cleanly on LRU/segment retirement.
- **Remote object-storage cold tiers (S3 / Iceberg)**: Local `.pax` files only.

### 1.4 Anti-Goals (Hard Invariants)
1. **Zero Compile-Firewall Regressions (`python3 scripts/check_layer_deps.py` exit 0, 0 cycles, 0 new >2,500-LOC TU warnings)**:
   - `src/columnar/` stays strictly inside `rocksql_execution` (never included by `storage/`, `txn/`, `catalog/`, `plan/`, `parser/`, `binder/`, `optimizer/`).
   - `RowCodec::kColdPatchTombstoneBytes` and `RowCodec::IsColdPatchTombstone` live in `src/storage/row_codec.hpp` (`rocksql_storage`), accessible across `txn/`, `catalog/`, `columnar/`, and `execution/`.
   - `TieredStorageManager` (orchestrating MDL + `Catalog` + `TxnManager` + `ColumnarManager`) lives in `src/server/` (mirroring `PartitionLifecycleManager` and `SidecarCoordinator`). Single-action `ALTER TABLE <child> SET (columnar_tier = 'cold' | 'hot')` is intercepted in `Session::ExecuteInIdleState()` strictly **before** `TxnStatementScope` (mirroring bare `VACUUM;` and `ANALYZE`), eliminating both `src/ddl/ -> src/server/` dependencies and MDL self-deadlock with `TxnStatementScope`!
2. **Global Lock Hierarchy DAG Integrity**:
   - Strict canonical MDL ordering `(SCHEMA < TABLE < INDEX < SEQUENCE < TYPE < STATISTIC, schema_name, object_name)` via `MetadataLockPlanner` / `LockManager`.
   - Zero `Catalog` or `ColumnarManager` mutexes held across RocksDB I/O, `.pax` file I/O, `fsync`, or `TxnManager::Commit()`.
   - Background `PartitionLifecycleManager` Phase 3 and `S_patch` re-compaction MUST run under `WorkloadTier::L2_OLAP` and `RootMemoryPool` accounting, using non-blocking `TRY_LOCK` / bounded lock timeout so background maintenance NEVER stalls foreground OLTP.
3. **Exact MVCC / SSI / RYOW / Savepoint / `SIGKILL` Equivalence**:
   - Pre-seal `REPEATABLE READ` / `SERIALIZABLE` snapshots continue reading `S_old` cleanly via `CatalogSnapshot` + `storage_history` while `DeferredDropQueue` protects `S_old` until they finish.
   - Mid-recompaction `REPEATABLE READ` snapshots continue reading the old cold `.pax` generation + `S_patch_1` cleanly via `PaxSegmentLedger(read_ts)` + `storage_history`.
   - `SIGKILL` at any line of Phase 1 prebuild, Phase 2 switchover, patch write, patch re-compaction, or thaw recovers with zero lost committed rows, zero phantom uncommitted rows, and zero leaked `.pax` orphans.

---

## 2. Architectural Approaches & Approved Decisions

All four Stage 2B architectural trade-offs were explicitly reviewed and approved before drafting this specification:

### Decision 1: `COLD` Point Lookups, PK Uniqueness, `ON CONFLICT`, `UPDATE`/`DELETE`, and `FOR UPDATE`
- **Selected (Option A) — Unified `ColumnarManager::LookupColdRowByPk()` + Lazy Per-Segment PK ZoneMap & 10-bit/key Blocked Bloom Filter; Optimizer Disables `IndexScan(PK)` on `COLD` Partitions**:
  - Range/ordered scans on `COLD` partitions lower to `PhysicalSeqScan(StorageFormat::COLUMNAR_PAX)` (never `PhysicalIndexScan(PK)` over `cf_data`, which only contains `S_patch`).
  - Point reads (`PointExecutor`), `INSERT` PK uniqueness & `ON CONFLICT`, `UPDATE`/`DELETE` target verification, and `SELECT ... FOR UPDATE` share one unified lookup path: check `TxnWriteBuffer` + `S_patch` first (O(1)/O(log N)); on miss, probe active cold `.pax` segments via `kSystemPkColId` ZoneMap + lazily built in-memory 10-bit/key Blocked Bloom Filter (`XXH3-64`, tracked under `RootMemoryPool::COLUMNAR_CACHE`), decoding the matching 4K Mini-Block only on Bloom hit.
- **Rejected (Option B) — Disable `PointPlan` and scan all cold segments linearly on every PK check**: Degrades single-row late `INSERT`/`PointSelect` to tens of milliseconds on multi-million-row cold partitions.

### Decision 2: Online Concurrency & Transaction Boundary for `HOT <-> COLD` Transitions
- **Selected (Option A) — Two-Phase Online Protocol (Autocommit-Only; `25001` Inside Explicit Transaction Blocks)**:
  - Mirrors `ALTER TABLE ... SET (columnar_replica = on)` (`src/ddl/alter_table_executor.cpp`): Phase 1 builds `.pax` (or pre-populates `S_hot`) from a committed snapshot `t0` under `SHARE_UPDATE_EXCLUSIVE` MDL (non-blocking for concurrent DML/SELECT); Phase 2 briefly acquires `ACCESS_EXCLUSIVE` on the child (+ `SHARE_UPDATE_EXCLUSIVE` on parent), replays `(t0, switch_ts]` tail deltas, and atomically flips `storage_tier` + `storage_id` + `PaxSegmentLedger` + `DeferredDropQueue` in ONE commit.
  - Because `HOT -> COLD` and `COLD -> HOT` switchovers commit atomically in Phase 2, `storage_tier` on disk transitions directly `HOT -> COLD` or `COLD -> HOT` without persisting half-built `SEALING`/`THAWING` crash states (the enum values `SEALING`/`THAWING` remain available strictly for in-memory live telemetry / future multi-node orchestration).
- **Rejected (Option B) — Synchronous `ACCESS_EXCLUSIVE` seal/thaw inside `BEGIN ... COMMIT`**: Blocks concurrent readers/writers for seconds/minutes on large partitions and complicates transaction rollback cleanup of pre-written `S_hot` / `.pax` artifacts.

### Decision 3: `S_patch` Memory-Pressure Scan Fallback & `TRUNCATE cold_child` Semantics
- **Selected (Option A) — `OperatorMemoryPool`-Bounded Patch Overlay with Automatic Spillable Sorted-Merge Fallback; `TRUNCATE cold_child` Retires All Cold Segments and Resets Tier to `HOT`**:
  - Under normal operation (`S_patch <= 8,192 rows / 8 MiB`), `ColumnarScanSession` materializes `S_patch + RYOW` into a compact `ankerl::unordered_dense::map` (0-overhead fast path when empty).
  - If a burst of late writes pushes `S_patch + RYOW` past the scan's `OperatorMemoryPool` overlay budget before background re-compaction runs, `ColumnarScanSession` transparently switches to a spillable `SortedSpillFile`-backed external PK merge (`kSystemPkColId` lookup against sorted spilled patch chunks / partitioned hash-probe), guaranteeing 0 OOM failures and 0 dropped rows.
  - `TRUNCATE` on a `COLD` child partition (or on a `TIERED` parent) atomically retires all active cold ledger segments via `PaxSegmentLedger::BuildRetireAllOpsForArtifact()`, swaps `storage_id` to a fresh empty prefix, and resets `storage_tier = HOT` (re-attaching a hot async replica if `hot_replica == true`) so post-truncate writes resume cleanly in `HOT` tier.
- **Rejected (Option B) — Fail with `53200 OUT_OF_MEMORY` on large `S_patch` and leave truncated child `COLD`**: Fragile under bursty late arrivals and leaves empty partitions needlessly in `COLD` mode.

### Decision 4: Default Physical Ordering During `HOT -> COLD` Sealing
- **Selected (Option A) — Zero-Overhead Streaming Seal Following `cf_data` Native PK Order When `columnar_order_by` Is Unset; `PaxClusteringSorter` Used Only When `columnar_order_by` Is Explicitly Configured**:
  - RocksDB `cf_data` keys (`0x01[storage_id][MemComparable(PK)]`) are already physically ordered ascending by `PRIMARY KEY` (or hidden `_rowid`). Streaming directly from `S_old` into `PaxSegmentWriter` when `columnar_order_by` is unset incurs **zero sort CPU/memory/spill overhead** and naturally yields disjoint, non-overlapping `kSystemPkColId` ZoneMaps across sealed segments (ideal for cold PK point lookups!).
  - When `columnar_order_by` IS explicitly configured on the partition, Phase 1 streams `S_old` through `PaxClusteringSorter` (with `.tmp_pax_sort` spill support) and stamps `is_sorted = true`, `order_by_col_id`, `min_order_key`, and `max_order_key` onto both the `.pax` footer and `PaxLedgerEntryPb` for pre-open segment pruning.
- **Rejected (Option B) — Always force re-sort by partition key even when `columnar_order_by` is unset**: Wastes sort CPU/memory when the user did not request clustering or when the partition key is already the PK prefix.

### Decision 5: Outgoing `FOREIGN KEY` Referential Integrity & Cascades on `TIERED` `COLD` Partitions
- **Selected (Option A) — Full Outgoing `FOREIGN KEY` Support Across `HOT` and `COLD` Partitions (Dedicated `src/execution/fk_enforcer_cold.cpp`)**:
  - When a referenced dimension table (`devices`) executes `DELETE` or PK-changing `UPDATE`, `FkEnforcer` delegates any `COLD` referencing child partition (`metrics_2026_01`) to `src/execution/fk_enforcer_cold.cpp` (keeping `fk_enforcer.cpp` from growing past its current 2,548 LOC):
    1. Reverse child row discovery (`FindMatchingChildRows`) scans `COLD` partitions via `ColumnarScanSession` (`OpenTieredCold()`) with pushed FK column equality predicates (benefiting from segment/RowGroup ZoneMaps!).
    2. Post-lock verification checks `LookupColdRowByPk()` (so `S_patch` updates/tombstones committed concurrently are observed accurately instead of falsely skipping cold `.pax` rows when `GetLatestCommittedRow` misses `S_patch`).
    3. `ON DELETE CASCADE` writes `kColdPatchTombstone` (`WriteIntent::COLD_DELETE`) to `S_patch`; `ON UPDATE CASCADE`, `ON DELETE/UPDATE SET NULL`, and `SET DEFAULT` write updated live `RowCodec` rows to `S_patch` (and handle cross-partition moves if an `ON UPDATE CASCADE` mutates a partition key column).
- **Rejected (Option B) — Disallow outgoing FKs on `TIERED` tables (`0A000`)**: Diverges from parent roadmap §3.4 and blocks standard fact-to-dimension foreign keys on tiered tables.

---

## 3. SQL DDL Surface, Mode Matrix & Binding Rules

### 3.1 Supported SQL Syntax
All syntax uses existing PostgreSQL grammar parsed natively by `libpg-query` (`src/parser/parse_ddl.cpp`):

```sql
-- 1. Create a TIERED partitioned table (with optional hot replica, clustering, auto-partitioning, auto-tiering, TTL)
CREATE TABLE metrics (
  device_id INT NOT NULL,
  ts        TIMESTAMPTZ NOT NULL,
  val       DOUBLE PRECISION,
  PRIMARY KEY (ts, device_id)
) PARTITION BY RANGE (ts)
WITH (
  columnar_mode = 'tiered',
  columnar_hot_replica = off,             -- default: off (pure RocksDB while HOT; 'on' keeps async PAX replica while HOT)
  columnar_order_by = 'device_id, ts DESC',
  columnar_compression = 'zstd',
  columnar_row_group_rows = 65536,
  partition_interval = '1 day',
  columnar_tier_after = '7 days',
  retention = '90 days'
);

-- 2. Manual partition creation (inherits TIERED mode, starts HOT)
CREATE TABLE metrics_2026_12 PARTITION OF metrics
  FOR VALUES FROM ('2026-12-01 00:00:00+00') TO ('2027-01-01 00:00:00+00');

-- 3. Manual online seal / thaw on a specific child partition (autocommit only; 25001 in txn)
ALTER TABLE metrics_2026_12 SET (columnar_tier = 'cold');
ALTER TABLE metrics_2026_12 SET (columnar_tier = 'hot');

-- 4. Online parent policy reconfiguration
ALTER TABLE metrics SET (columnar_tier_after = '3 days');
ALTER TABLE metrics RESET (columnar_tier_after);
ALTER TABLE metrics SET (columnar_hot_replica = on);
ALTER TABLE metrics SET (columnar_order_by = 'ts');

-- 5. Mode transition on a partitioned parent (allowed only when all children are HOT)
ALTER TABLE metrics SET (columnar_mode = 'none');
ALTER TABLE metrics SET (columnar_mode = 'replica');
-- Reverse transition: NONE/REPLICA parent -> TIERED (allowed only when parent & all children have 0 secondary/sidecar indexes and 0 non-PK UNIQUE constraints)
ALTER TABLE existing_part_tbl SET (columnar_mode = 'tiered', columnar_tier_after = '7 days');
```

### 3.2 Complete Validation & Error Matrix (`Binder` & DDL Executors)
All Stage 2B gates currently in `src/binder/bind_ddl_alter.cpp:1500-1506` and `src/binder/bind_ddl_partition.cpp` are lifted and replaced by these exact rules:

| Rule / Statement | Validation & SQLSTATE |
|---|---|
| `CREATE TABLE t (...) WITH (columnar_mode = 'tiered')` (non-partitioned standalone table) | Reject `22023` (`INVALID_PARAMETER_VALUE`): `"columnar_mode = 'tiered' is only supported on partitioned tables"`. |
| `CREATE TABLE ... WITH (columnar_mode = 'tiered', columnar_replica = on)` | Reject `22023` (existing conflict rule — use `columnar_hot_replica = on` with `tiered`). |
| `columnar_hot_replica` set when effective `columnar_mode != TIERED` | Reject `22023`: `"columnar_hot_replica is only valid when columnar_mode = 'tiered'"`. |
| `columnar_tier_after` specified | Must be on a single-column temporal (`DATE`/`TIMESTAMP`/`TIMESTAMPTZ`) `RANGE` partitioned parent with effective `columnar_mode == TIERED`; must be a positive PG `INTERVAL` (`> 0`). If `retention` is also set, MUST satisfy `retention >= columnar_tier_after` (else `22023`). Changing `retention` to `< columnar_tier_after` also rejects with `22023`. |
| `columnar_tier = 'cold' \| 'hot'` in `CREATE TABLE` | Reject `22023` (`"columnar_tier cannot be specified in CREATE TABLE; use ALTER TABLE <partition> SET (columnar_tier = ...)"`). New partitions always start `HOT`. |
| `ALTER TABLE t SET (columnar_tier = 'cold' \| 'hot')` on non-child or non-`TIERED` table | Reject `22023` (`"columnar_tier can only be set on a child partition of a tiered partitioned table"`). |
| `ALTER TABLE child SET (columnar_tier = 'cold' \| 'hot')` inside `BEGIN ... COMMIT` | Intercepted in `Session` before `TxnStatementScope`: reject `25001` (`ACTIVE_SQL_TRANSACTION`: `"ALTER TABLE ... SET (columnar_tier = ...) cannot run inside a transaction block"`). In autocommit mode, setting `cold` on an already-`COLD` child or `hot` on an already-`HOT` child is an O(1) no-op. |
| `ALTER TABLE child SET (columnar_tier = ...)` combined with other `ALTER` actions or multiple options in one statement | Reject `0A000` (`"cannot combine columnar_tier transition with other ALTER TABLE actions or storage options"`), keeping `Session` pre-`TxnStatementScope` interception clean and unambiguous. |
| Non-PK `UNIQUE`, `CREATE INDEX` (`B-Tree`/`GIN`/sidecar `HNSW`/`BM25`/`Trigram`/`Graph`/`Spatial`) on `TIERED` parent or child | Reject `0A000` (`FEATURE_NOT_SUPPORTED`): `"secondary indexes and non-PRIMARY KEY UNIQUE constraints are not supported on columnar_mode = 'tiered' tables"`. |
| `ALTER TABLE parent SET (columnar_mode = 'tiered')` when parent or any child has secondary/sidecar indexes or non-PK `UNIQUE` | Reject `0A000`. Omitting `columnar_hot_replica` defaults `columnar_hot_replica = off` (retiring any pre-existing `READY` replicas on children via `DeferredDropQueue`); explicitly passing `columnar_hot_replica = on` preserves existing replicas (and backfills children lacking one, autocommit-only `25001`). |
| `ALTER TABLE parent SET (columnar_mode = 'none' \| 'replica')` when any child is `COLD` | Reject `0A000`: `"cannot change columnar_mode from 'tiered' while partition \"<child>\" is in 'cold' tier; thaw cold partitions to 'hot' first"`. |
| `ALTER TABLE parent ATTACH PARTITION child` on a `TIERED` parent | Child must be `NONE` or `REPLICA` (reject `APPEND_ONLY` with `0A000`), must have **zero** secondary/sidecar indexes and **zero** non-PK `UNIQUE` constraints (else `0A000`). On attach: child adopts `columnar_mode = TIERED`, `storage_tier = HOT`, `pax_ledger_artifact_id = AllocateColumnarReplicaId()`. If `parent` has `hot_replica = true` and child has no `READY` replica: requires autocommit (rejects inside `BEGIN ... COMMIT` with `25001`, matching `SET (columnar_replica = on)`), triggering online hot replica backfill; if child already has a `READY` replica, attaches transactionally preserving it with `hot_replica = true`. If `parent` has `hot_replica = false`: attaches transactionally, retiring any existing child replica via `DeferredDropQueue`. |
| `ALTER TABLE parent DETACH PARTITION child` on a `TIERED` parent | If `child.storage_tier == COLD`: reject `0A000` (`"cannot detach cold tiered partition \"<child>\"; run ALTER TABLE ... SET (columnar_tier = 'hot') first"`). If `HOT`: unlink `parent_table_id = 0`, clear `partition_bound`, convert `columnar_mode` to `REPLICA` (if `HasReadyColumnarReplica()`) else `NONE`, retire any empty `pax_ledger_artifact_id` directory if unused, bump parent `topology_epoch`. |
| Row-rewriting `ALTER TABLE` (`ALTER COLUMN TYPE`, volatile/`SERIAL`/`IDENTITY`/`GENERATED` `ADD COLUMN`, `ADD/DROP PRIMARY KEY`) on `TIERED` parent or child | Reject `0A000` if target child is `COLD` (or if target is a `TIERED` parent with **any** `COLD` child partition), advising `"thaw cold partition(s) to 'hot' before row-rewriting ALTER TABLE"`. O(1) metadata-only `ADD COLUMN` (NULL or constant default), `DROP COLUMN` (subject to existing `columnar_order_by` `2BP01` guard), `SET/DROP DEFAULT`, `SET/DROP NOT NULL`, `ADD/DROP CHECK`, `RENAME` all succeed cleanly on `COLD` partitions! |
| `ALTER TABLE child SET (columnar_hot_replica = on \| off)` or parent propagation | When `child` is `HOT`: turning `on` triggers existing online `ColumnarReplica` backfill (autocommit-only `25001`, sets `hot_replica = true`); turning `off` drops the hot replica via `DeferredDropQueue` and sets `hot_replica = false`. When `child` is `COLD`: pure metadata-only update of `hot_replica` flag (`replica_epoch` bump only — takes effect if the child is later thawed back to `HOT`). |
| `DROP TABLE child` / `DROP TABLE parent` when child is `COLD` (or has `pax_ledger_artifact_id != 0`) | `Catalog::DropTableInTxn` calls `pax_segment_ledger_->BuildRetireAllOpsForArtifact(tbl.pax_ledger_artifact_id)` into `txn->ddl_journal()`, and enqueues `RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, tbl.pax_ledger_artifact_id}` into `DeferredDropQueue` so `<data_dir>/columnar/r_<artifact_id>/` is removed once all pre-drop snapshots complete. |
| `TRUNCATE TABLE child` / `TRUNCATE TABLE parent` when child is `COLD` | `Catalog::TruncateTableInTxn` retires all active ledger segments via `BuildRetireAllOpsForArtifact(tbl.pax_ledger_artifact_id)` into `txn->ddl_journal()`, swaps `storage_id` to a fresh empty prefix (recording old `S_patch` in `storage_history` + `DeferredDropQueue`), resets `storage_tier = HOT`, and if `hot_replica == true`, allocates/activates a fresh empty hot `ColumnarReplica`. |

### 3.3 Catalog Artifact ID Ownership Invariant (Preventing Directory Collisions!)
Notice a subtle and critical invariant when `columnar_hot_replica = on` is combined with `columnar_mode = 'tiered'`:
- A `TIERED` child with `hot_replica = on` has TWO distinct storage lifecycles:
  1. Its async hot replica (`table.columnar_replica->replica_id = R_hot`), storing replica `.pax` + `.del` + `MANIFEST` files in `<data_dir>/columnar/r_<R_hot>/`.
  2. Its authoritative cold ledger segments (`table.pax_ledger_artifact_id = R_cold`), storing ledger `.pax` files in `<data_dir>/columnar/r_<R_cold>/`.
- **Hard Invariant**: **`R_cold` MUST ALWAYS BE STRICTLY DISTINCT FROM `R_hot`** (`pax_ledger_artifact_id != columnar_replica->replica_id`)!
  - Both allocate from the same monotonic `Catalog::AllocateColumnarReplicaId()` sequence (`cf_sys["next_columnar_replica_id"]`), guaranteeing global uniqueness across all replica directories and ledger directories!
  - When a `TIERED` child is created (manually or via auto-interval), `pax_ledger_artifact_id` is allocated once (or lazily allocated on first `HOT -> COLD` seal; **allocating once at child creation/attach** is cleaner because `r_<R_cold>` identity stays stable across seal/recompact/thaw cycles and simplifies `pg_catalog` telemetry).
  - When `HOT -> COLD` sealing finishes on a child that had `hot_replica = on`: `columnar_replica` is cleared to `std::nullopt` (preserving `order_by` / `compression` / `row_group_rows` / `hot_replica = true` inside `columnar_replica` with `state = DROPPED`? **Wait — check how `TableCatalogEntry` stores `order_by` / `compression` / `row_group_rows` / `hot_replica` when a `TIERED` table has NO active hot replica!**).

> **CRITICAL CATALOG DETAIL RESOLVED RIGHT HERE**:
> Look at `TableCatalogEntry` (`src/catalog/catalog_types.hpp:915`):
> `order_by_col_ids`, `order_by_desc`, `row_group_target_rows`, `compression`, and `hot_replica` ALL live inside `std::optional<ColumnarReplicaSpec> columnar_replica`!
> - On a `TIERED` parent (`is_partitioned == true`), `columnar_replica` already holds the template config with `replica_id = 0, state = BUILDING` (or `READY` never true because `HasReadyColumnarReplica()` checks `!is_partitioned && replica_id != 0 && state == READY`).
> - On a `TIERED` child partition:
>   - When `HOT` with `hot_replica = false`: `columnar_replica` is populated with the config (`order_by_*`, `compression`, `row_group_target_rows`, `hot_replica = false`) and **`replica_id = 0`** -> `HasReadyColumnarReplica()` is `false`!
>   - When `HOT` with `hot_replica = true`: `columnar_replica` has `replica_id = R_hot != 0, state = READY, hot_replica = true` -> `HasReadyColumnarReplica()` is `true`!
>   - When `COLD`: `columnar_replica` keeps `order_by_*`, `compression`, `row_group_target_rows`, `hot_replica` (so `pg_class.reloptions`, `VACUUM` patch re-compaction, and `COLD -> HOT` thaw remember all settings!), while **`replica_id = 0` and `state = DROPPED`** (and old `R_hot` is retired via `DeferredDropQueue`) -> `HasReadyColumnarReplica()` is `false`!
> - **Helper Methods on `TableCatalogEntry`**:
>   - `bool IsTieredCold() const noexcept { return !is_partitioned && EffectiveColumnarMode() == ColumnarStorageMode::TIERED && storage_tier == PartitionStorageTier::COLD; }`
>   - `bool IsAuthoritativePax() const noexcept { return IsTieredCold() || (!is_partitioned && EffectiveColumnarMode() == ColumnarStorageMode::APPEND_ONLY); }`
> - Let's verify `HasReadyColumnarReplica()` (`src/catalog/catalog_types.hpp:1005`):
>   `return !is_partitioned && columnar_replica.has_value() && columnar_replica->replica_id != 0 && columnar_replica->state == ColumnarReplicaState::READY;`
>   It ALREADY requires `replica_id != 0 && state == READY`! And `ColumnarManager::RecoverOnOpen()` Step B/D only tracks `owned_replica_ids` when `HasReadyColumnarReplica()` is true!
> - **Catalog Codec Update Required (`src/catalog/catalog_codec.cpp:768,849`)**: Existing `ColumnarReplicaSpecPb` validation rejects `!is_partitioned && replica_id == 0`. Stage 2B explicitly allows `replica_id == 0` on non-partitioned concrete tables whenever `columnar_mode == TIERED` (config-only spec carrying `order_by_*`, `compression`, `row_group_target_rows`, `hot_replica` without an active hot async replica).

---

## 4. 2-Byte Cold-Tombstone Sentinel & Storage/Txn/EPQ Contracts

### 4.1 `RowCodec` Cold-Tombstone Sentinel (`src/storage/row_codec.hpp`)
Every live `RowCodec v2` row is `>= 4` bytes (`[schema_version: u16 LE][col_count: u16 LE]...`) with `(schema_version & 0x7FFF) >= 1`. Therefore a 2-byte payload `{0x00, 0x00}` is **mathematically disjoint** from all live `RowCodec` payloads:

```cpp
// Inside class RowCodec (`src/storage/row_codec.hpp`):
static constexpr std::array<uint8_t, 2> kColdPatchTombstoneBytes = {0x00, 0x00};

[[nodiscard]] static std::string_view ColdPatchTombstoneView() noexcept {
  return std::string_view(
      reinterpret_cast<const char*>(kColdPatchTombstoneBytes.data()),
      kColdPatchTombstoneBytes.size());
}

[[nodiscard]] static bool IsColdPatchTombstone(
    std::string_view raw_val) noexcept {
  return raw_val.size() == 2 && raw_val[0] == '\0' && raw_val[1] == '\0';
}
```

### 4.2 Exact Semantics Across `TxnWriteBuffer`, `TxnManager`, and `CheckPostLockRow`
To preserve 100% parity for same-transaction mutations (`DELETE -> INSERT`, `INSERT -> DELETE`, same-statement `UPDATE cold_t SET pk = pk + 1`, `ON CONFLICT DO UPDATE` PK shifts) with **zero extra bytes** in `WriteEntry`, extend `enum class WriteIntent : uint8_t` (`src/txn/txn_write_buffer.hpp`) with two values:
- `WriteIntent::COLD_DELETE`: a 2-byte `{0x00, 0x00}` cold tombstone deleting a pre-existing row (from cold `.pax` or committed `S_patch`).
- `WriteIntent::COLD_DELETE_NEW`: a 2-byte `{0x00, 0x00}` cold tombstone deleting a row inserted earlier in this same transaction (persists `{0x00, 0x00}` in `S_patch` so any pre-existing committed cold tombstone underneath is never resurrected, does NOT validate as `INSERT`, and contributes **exact `net_row_delta = 0`**).

1. **Writing a Cold Delete**:
   - On a `COLD` partition, `PhysicalDelete` (and `PhysicalUpdate` / `FkEnforcer` when the PK changes or a cross-partition `UPDATE` / `ON DELETE CASCADE` deletes from a `COLD` child) writes:
     ```cpp
     txn->BufferPut(old_pk_key, std::string(RowCodec::ColdPatchTombstoneView()),
                    WriteIntent::COLD_DELETE, epq_conflict_ts);
     ```
   - **Why `BufferPut` instead of `BufferDelete`?**
     - A normal RocksDB `DeleteUdt` removes the key from `S_patch`, which would make the underlying sealed cold `.pax` row **reappear**!
     - `BufferPut(..., kColdPatchTombstone, WriteIntent::COLD_DELETE)` persists a 2-byte MVCC value at `commit_ts` inside `S_patch` that unambiguously masks the cold `.pax` row for all snapshots `read_ts >= commit_ts`, while preserving full MVCC visibility of the cold `.pax` row for older snapshots `read_ts < commit_ts`, full `TxnWriteBuffer` RYOW, and full `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` undo!
   - **Zero TOAST Leakage**: If the deleted row currently lived in `S_patch` (not cold `.pax`) and carried external `cf_blob` TOAST pointers, `PhysicalDelete` still fetches the existing `S_patch` raw row (skipping if absent or already `IsColdPatchTombstone`) and stages `cf_blob` tombstones identically to a hot delete!
2. **`TxnWriteBuffer` Same-Txn & Same-Statement State Machine (`src/txn/txn_write_buffer.cpp`)**:
   - Helper `IsColdDeleteIntent(WriteIntent i) noexcept { return i == WriteIntent::COLD_DELETE || i == WriteIntent::COLD_DELETE_NEW; }`.
   - In **`MergeStatementEntry(existing, incoming)`**:
     - `IsColdDeleteIntent(existing.intent)` + live `incoming` (`INSERT` or `UPDATE`) -> merged `Put` sets `intent = WriteIntent::UPDATE` (same-txn `DELETE(k); INSERT(k)` never triggers spurious `23505` against a pre-existing committed `S_patch` row!).
     - `existing.intent == WriteIntent::INSERT` + `incoming.intent == WriteIntent::COLD_DELETE` -> merged `Put` (`{0x00, 0x00}`) sets `intent = WriteIntent::COLD_DELETE_NEW` (never promotes `{0x00, 0x00}` to `WriteIntent::INSERT`; yields exact `net_row_delta = 0`!).
     - `existing.intent == WriteIntent::UPDATE` + `incoming.intent == WriteIntent::COLD_DELETE` -> merged `Put` (`{0x00, 0x00}`) sets `intent = WriteIntent::COLD_DELETE` (yields `net_row_delta = -1`).
     - `existing.intent == WriteIntent::COLD_DELETE_NEW` + live `incoming` (`INSERT`) -> merged `Put` sets `intent = WriteIntent::INSERT` (row was newly inserted, deleted, and re-inserted in same txn; FCW still validates uniqueness cleanly against concurrent txns!).
   - In **`GetPendingStatementWriteState(pk_key)`**:
     - Return `PendingWriteKind::DELETE` whenever `entry.is_delete || IsColdDeleteIntent(entry.intent)`. This ensures same-statement PK shifts (`UPDATE cold_t SET pk = pk + 1`) and `ON CONFLICT DO UPDATE` PK shifts recognize vacated keys immediately without spurious `23505`.
3. **Writing a Cold Insert / Re-Insert After Cold Delete**:
   - `PhysicalInsert` on a `COLD` partition checks existence via `LookupColdRowByPk()` (Section 5.2):
     - If found live -> `23505 UNIQUE_VIOLATION` (or triggers `ON CONFLICT DO NOTHING / DO UPDATE`).
     - If absent or `kColdPatchTombstone` -> row does not exist; buffer the new row via `txn->BufferPut(pk_key, encoded_row, WriteIntent::INSERT)`!
4. **`TxnManager::StageAndValidateTxnWrites()` (`src/txn/txn_commit_pipeline.cpp`) — Zero OLTP Hot-Path Overhead**:
   - **Strict `0x01` Prefix Gating**: Helper `IsTableColdPatchTombstone(logical_key, raw_val)` requires `!logical_key.empty() && static_cast<uint8_t>(logical_key[0]) == KeyCodec::kTablePrefix && RowCodec::IsColdPatchTombstone(raw_val)` so `0x02` secondary index values can never collide with the 2-byte sentinel.
   - **Same-batch tracking (`pending_in_batch_updates`)**:
     Set `is_tombstone = (entry.is_delete || IsColdDeleteIntent(entry.intent) || IsTableColdPatchTombstone(logical_key, entry.value))`.
   - **DB collision check (`WriteIntent::INSERT` at `txn_commit_pipeline.cpp:314-324`)**:
     `MultiGetAtTimestamp(..., /*values_out=*/nullptr, ...)` remains untouched on the fast path! **ONLY** when `!item.write_entry.is_delete && item.write_entry.intent == WriteIntent::INSERT && latest_exists && !latest_is_tombstone && !item.from_in_batch` (the rare collision case): perform a single `engine_->GetAtTimestamp(item.logical_key, kMaxUdtTs, &val, ...)` and check `IsTableColdPatchTombstone(item.logical_key, val)`:
     - If `true`: set `latest_is_tombstone = true`, `item.latest_was_live = false` -> re-INSERT after an earlier committed cold tombstone succeeds cleanly!
     - If `false`: return `23505 UNIQUE_VIOLATION` as today.
   - **Stats `net_row_delta` (`TableCommitStatsDelta`)**:
     - `WriteIntent::COLD_DELETE`: decrement `net_row_delta` by `1` and increment `dead_or_deleted_count` (even when `item.latest_was_live == false` in `S_patch`, because the deleted row resided in cold `.pax`).
     - `WriteIntent::COLD_DELETE_NEW`: `net_row_delta += 0` (same-txn `INSERT -> DELETE` nets to exact zero!).
5. **`CheckPostLockRow()` (`src/execution/operators/lock_rows.cpp:251`) — Cold EPQ Correctness**:
   - Change line 251 from `if (latest.is_tombstone)` to `if (latest.is_tombstone || RowCodec::IsColdPatchTombstone(latest.value))`.
   - Under `READ COMMITTED`, a concurrent cold `DELETE` (`{0x00, 0x00}` in `S_patch`) cleanly returns `SKIP_ROW`. Under `REPEATABLE READ` / `SERIALIZABLE`, line 246 already returns `40001 SERIALIZATION_FAILURE`.

### 4.3 `COLD` Partition `UPDATE` & `DELETE` & `ON CONFLICT` & `FOR UPDATE` Rules
1. **`PhysicalInsert` (`src/execution/operators/insert.cpp`) & `CopyExecutor`**:
   - On a `COLD` partition with explicit PK (or `ON CONFLICT` targeting PK):
     - Probe `LookupColdRowByPk(table, txn, pk_key, pk_vals, /*need_row_vals=*/has_on_conflict_update, ...)` (using `include_statement = true`? Wait: for same-statement duplicate PKs in `INSERT INTO t VALUES (1, 'a'), (1, 'b')`, `TxnWriteBuffer::Get(..., include_statement = true)` sees the first row in `stmt_` immediately!).
     - Acquire `EXCLUSIVE` row lock on `pk_key` on `ON CONFLICT` / duplicate resolution exactly as on hot tables.
     - If `ON CONFLICT DO UPDATE`: updates the row by writing the new live `RowCodec` value into `S_patch` via `BufferPut(pk_key, new_row, WriteIntent::UPDATE)` (automatically shadowing the cold `.pax` row!).
     - If regular `INSERT` onto a `COLD` partition with no conflict: writes into `S_patch` via `BufferPut(pk_key, new_row, WriteIntent::INSERT)`!
     - Wait: what about **keyless `TIERED` tables (`has_hidden_rowid == true`)**?
       - Each new `INSERT` allocates a strictly fresh monotonic `_rowid` from `Catalog::NextRowId()`, so its `pk_key` can NEVER collide with any sealed cold `.pax` row (zero cold `.pax` probe needed on keyless `INSERT`!).
       - `UPDATE` / `DELETE` / `FOR UPDATE` on keyless `COLD` partitions scan the cold row (obtaining its `_rowid` from `kSystemPkColId` / hidden column) and write the updated row or `kColdPatchTombstone` to `S_patch` keyed by `0x01[S_patch][_rowid]`!
2. **`PhysicalUpdate` (`src/execution/operators/update.cpp` & `partition_update.cpp`)**:
   - Scans surviving rows via `ColumnarScanSession` (which emits live merged Cold PAX + `S_patch` + RYOW rows).
   - Acquires `EXCLUSIVE` row lock on `old_pk_key` (`0x01[S_patch][pk]`) and calls `CheckPostLockRow()`.
   - **Same-PK `UPDATE`**: writes new live row to `S_patch` via `BufferPut(old_pk_key, new_row, WriteIntent::UPDATE)` (shadows cold `.pax` row atomically!).
   - **PK-changing `UPDATE` (same `COLD` partition)**:
     - Validates `new_pk_key` uniqueness via `LookupColdRowByPk()` (checking `S_patch` + cold `.pax`!), acquires `EXCLUSIVE` lock on `new_pk_key`, writes `kColdPatchTombstone` to `old_pk_key` (`BufferPut(old_pk_key, ColdPatchTombstoneView(), WriteIntent::UPDATE)`), and writes `new_row` to `new_pk_key` (`BufferPut(new_pk_key, new_row, WriteIntent::INSERT)`).
   - **Cross-partition `UPDATE` (`partition_update.cpp`)**:
     - Moving `COLD -> HOT` or `COLD -> COLD`: deletes from source `COLD` child by writing `kColdPatchTombstone` to source `S_patch`, and inserts into destination child (using hot or cold PK uniqueness check depending on destination `storage_tier`!).
     - Moving `HOT -> COLD`: deletes from source `HOT` child via normal `BufferDelete`, and inserts into destination `COLD` child (checking cold PK uniqueness and writing to destination `S_patch`).
3. **`PhysicalDelete` (`src/execution/operators/delete.cpp`)**:
   - On `table_->IsTieredCold()`: writes `BufferPut(old_pk_key, std::string(RowCodec::ColdPatchTombstoneView()), WriteIntent::UPDATE, epq_conflict_ts)` instead of `BufferDelete(old_pk_key)`!
   - When extracting `old_raw_row` for `cf_blob` TOAST tombstone cleanup (`delete.cpp:283-294`): skip if `old_raw_row` is absent OR `RowCodec::IsColdPatchTombstone(old_raw_row)` (cold `.pax` rows inline all varlen bytes and never hold `cf_blob` pointers!).
4. **`PhysicalLockRows` (`SELECT ... FOR UPDATE / FOR SHARE`)**:
   - Scans rows via `ColumnarScanSession` (Cold PAX + `S_patch`), acquires row locks on `0x01[S_patch][pk]`, runs `CheckPostLockRow()` (which recognizes `kColdPatchTombstone`), and emits locked rows identically to hot tables!
5. **Concurrent `INSERT` vs `DELETE` Semantics (100% Parity with `HOT` Tables)**:
   - Plain `INSERT` (without `ON CONFLICT`) on a `COLD` partition matches `HOT` tables (`src/execution/operators/insert.cpp:1860-1888`): immediate `23505` when `LookupColdRowByPk()` finds a live row at `read_ts` (zero speculative row locks).
   - `INSERT ... ON CONFLICT` (`ConsumeRowWithOnConflict`, `insert.cpp:920-945`) acquires `EXCLUSIVE` row lock on the conflicting `pk_key` and runs `CheckPostLockRow()`: under `READ COMMITTED`, if a concurrent transaction deleted the cold row (`kColdPatchTombstone`), `CheckPostLockRow()` returns `SKIP_ROW` and `ON CONFLICT` retries cleanly; under `REPEATABLE READ`/`SERIALIZABLE`, concurrent mutations surface `40001`.

### 4.4 Outgoing `FOREIGN KEY` Enforcement on `COLD` Partitions (`src/execution/fk_enforcer_cold.cpp`)
To preserve full outgoing `FOREIGN KEY` semantics (`metrics.device_id REFERENCES devices(id)`) without inflating `src/execution/fk_enforcer.cpp` (already 2,548 LOC):
1. **Child-side `INSERT`/`UPDATE` on `COLD` partition**: Unchanged — `FkEnforcer` probes the referenced parent table (`devices`) normally.
2. **Parent-side `DELETE` or PK-changing `UPDATE` on referenced table (`devices`)**:
   - For each referencing child table where `child.IsTieredCold()`, `FkEnforcer` delegates to helpers in `src/execution/fk_enforcer_cold.cpp`:
     - **`FindMatchingColdChildRows()`**: Opens `ColumnarScanSession` (`OpenTieredCold()`) on `child` with pushed equality predicates on the FK columns (exploiting cold segment/RowGroup ZoneMaps and merging `S_patch` + RYOW + cold tombstones accurately).
     - **Cold Post-Lock Verification**: For each matched child PK, acquires `EXCLUSIVE` row lock on `0x01[S_patch][pk]` and verifies current row state via `CheckPostLockRow()` + `LookupColdRowByPk()` (so a cold `.pax` row absent from `S_patch` is NOT misclassified as deleted, while a concurrent `kColdPatchTombstone` IS recognized as deleted!).
     - **Referential Actions**:
       - `RESTRICT` / `NO ACTION`: rejects with `23503 FOREIGN_KEY_VIOLATION`.
       - `ON DELETE CASCADE`: writes `kColdPatchTombstone` (`WriteIntent::COLD_DELETE`) into child's `S_patch` (and tombstones any `S_patch` `cf_blob` pointers if present).
       - `ON UPDATE CASCADE` / `ON DELETE SET NULL` / `ON UPDATE SET NULL` / `SET DEFAULT`: writes the updated live `RowCodec` row into child's `S_patch` (or performs a `COLD -> dest` cross-partition move if an `ON UPDATE CASCADE` alters the partition key!).

---

## 5. Cold Row Lookup, Blocked PK Bloom Cache & `ColumnarScanSession` Tiered Cold Merge

### 5.1 Lazy Per-Segment Blocked PK Bloom Filter (`src/columnar/pax_pk_bloom.{hpp,cpp}`)
To keep cold partition `INSERT` PK checks and `PointExecutor` lookups sub-millisecond without adding on-disk index files:
- **Structure**: Cache-line-aligned **Blocked Bloom Filter** (`64`-byte / `512`-bit blocks, `10 bits/key` -> `~0.9%` false positive rate, 1 cache miss per probe, seeded with `XXH3-64` over raw `kSystemPkColId` bytes).
- **Attached to `PaxSegmentReader`** (or stored in a side cache inside `ColumnarManager::ledger_readers_` keyed by `(artifact_id, segment_id)`):
  - **PK ZoneMap** (zero extra build cost!): Every `.pax` segment already stores `kSystemPkColId` (`BYTEA`) RowGroup ZoneMaps (`min_encoded_key`, `max_encoded_key`) in its footer! First check: compute segment-wide `[seg_min_pk, seg_max_pk]` from the footer's RowGroup ZoneMaps (`kSystemPkColId`). If `raw_pk_bytes < seg_min_pk || raw_pk_bytes > seg_max_pk` -> **instant O(1) reject without even building a Bloom filter!** (And for PK-ordered unclustered seals per Decision 4, every segment has disjoint PK ranges so at most 1 segment can EVER match!)
  - **Lazy Bloom Build**: Only built on the first PK probe that falls inside `[seg_min_pk, seg_max_pk]` of a segment (`std::call_once` / double-checked mutex strictly outside `ledger_readers_mu_`). Scans only `kSystemPkColId` across the segment's Mini-Blocks once, reserves `num_blocks * 64` bytes under `RootMemoryPool::COLUMNAR_CACHE` via `ScopedMemoryReservation` (released automatically when the `PaxSegmentReader` is evicted or destroyed!).
  - **Memory Cap**: If `RootMemoryPool` denies the Bloom reservation (e.g., tight `COLUMNAR_CACHE` limit), cleanly degrade to RowGroup `kSystemPkColId` ZoneMap + Mini-Block probe without failing the query.

### 5.2 Unified `ColumnarManager::LookupColdRowByPk()` (`src/columnar/columnar_manager.{hpp,cpp}`)
Signature (exposed to `PointExecutor`, `PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete`, `PhysicalLockRows` via `exec_ctx->services.columnar_manager`):
```cpp
enum class ColdPkLookupStatus : uint8_t {
  NOT_FOUND = 0,          // Absent from both S_patch and all visible cold .pax segments
  FOUND_IN_PATCH = 1,     // Live row found in RYOW or S_patch
  TOMBSTONED_IN_PATCH = 2,// Explicitly masked by kColdPatchTombstone in RYOW or S_patch
  FOUND_IN_COLD_PAX = 3,  // Live row found in a visible cold .pax segment
};

struct ColdPkLookupResult {
  ColdPkLookupStatus status = ColdPkLookupStatus::NOT_FOUND;
  std::string raw_row_value;           // Populated when FOUND_IN_PATCH
  std::vector<Value> decoded_needed;   // Populated when decode_needed == true
  uint64_t commit_ts = 0;              // Row commit_ts (for SSI / diagnostics)
};
```
**Exact Lookup Algorithm (`LookupColdRowByPk(table, txn, read_ts, logical_pk_key, raw_pk_bytes, needed_col_indices, include_statement)`)**:
1. **SSI Registration**: Call `txn->RecordStorageTableMapping(read_sid, table.table_id)`. Note: `txn->Get(logical_pk_key)` already registers the SSI point `SIRead` lock on `(table_id, logical_pk_key)`!
2. **Pre-Seal Snapshot Check**:
   - Check `const uint32_t read_sid = table.effective_storage_id_for_read_ts(read_ts)`.
   - If `read_sid != table.effective_storage_id()` (impossible when reading through the snapshot's own `TableCatalogEntry` unless a cached `PointPlan` carries a newer `TableCatalogEntry`!): route directly to `txn->Get(KeyCodec::EncodeTableLogicalKeyWithRawPk(read_sid, raw_pk_bytes))` on `S_old`!
3. **Layer 1 & 2 — RYOW + `S_patch` (`txn->Get(logical_pk_key, ...)` with `include_statement`)**:
   - If found:
     - If `RowCodec::IsColdPatchTombstone(*val)` -> return `TOMBSTONED_IN_PATCH` (stop immediately; cold `.pax` is masked!).
     - Else -> decode `needed_col_indices` (if requested) via `DecodeTableRow` + `TxnToastResolver` and return `FOUND_IN_PATCH`!
4. **Layer 3 — Visible Cold `.pax` Segments**:
   - Pin visible segments via `PinLedgerSegments(table.pax_ledger_artifact_id, read_ts, txn, ...)` (using `kSystemPkColId` equality predicate so segments whose PK range doesn't overlap `raw_pk_bytes` are skipped!).
   - For each surviving segment:
     - Check segment-level `kSystemPkColId` ZoneMap `[min_pk, max_pk]`.
     - Check lazy Blocked PK Bloom Filter (`MayContain(raw_pk_bytes)`).
     - On Bloom hit: iterate RowGroups whose `kSystemPkColId` ZoneMap contains `raw_pk_bytes`; decode `kSystemPkColId` Mini-Blocks (binary search if segment is PK-ordered, else linear scan of 4K bytea vector); on exact match, check row visibility (`created_commit_ts <= read_ts` or `_commit_ts <= read_ts`) and if `needed_col_indices` is non-empty, decode ONLY the single matching row's `needed_col_indices` (respecting `schema_version` / `RowVersionLayout` column evolution!) and return `FOUND_IN_COLD_PAX`!
   - If no segment matches -> return `NOT_FOUND`.

> **NOTE on `PointPlan`, Point DML & All `PhysicalIndexScanNode` Planner Paths**:
> - **`PointPlanner::TryBuildPointSelectPlan` + `ExecutePointSelect()`** (`src/execution/point_executor.cpp:741`): Continues to compile `SELECT ... WHERE pk = ?` into `PointPlan` for `TIERED` tables; at execution time, when `plan.table->IsTieredCold()`, calls `LookupColdRowByPk()` instead of raw `txn->Get()`.
> - **`PointPlanner::TryBuildPointDmlPhysicalPlan` + `PhysicalIndexScan` Point-Lookup Mode** (`src/optimizer/point_planner.cpp:851,953,1085` & `src/execution/operators/index_scan.cpp`): Keep single-PK `UPDATE`/`DELETE WHERE pk = ?` sub-millisecond on cold partitions by teaching `PhysicalIndexScan` point-lookup mode (`!spec.index && is_point_lookup`) to call `ColumnarManager::LookupColdRowByPk()` when `table_->IsTieredCold()`!
> - **All Other `PhysicalIndexScanNode` Paths Disabled on `IsTieredCold()`**:
>   1. `src/optimizer/physical/physical_scan_candidates.cpp`: When `get.table->IsTieredCold()`, skip `StorageFormat::ROW_ROCKSDB` and skip `PhysicalIndexScan(PK)` / `MultiIndexScan` candidates; emit `PhysicalSeqScanNode(..., StorageFormat::COLUMNAR_PAX)` unconditionally (ignoring `enable_columnar_scan = off` and `lctx.force_row_store`, because cold `.pax` + `S_patch` IS the authoritative truth!).
>   2. `src/optimizer/physical/physical_join_lowering.cpp:987`: Disable `INLJ` inner PK probes when the inner table `IsTieredCold()` (lower to Hash Join + `ColumnarScanSession`).
>   3. `src/optimizer/physical/physical_ordered_agg.cpp:565`: Disable index-driven `MIN(pk)`/`MAX(pk)` `PhysicalOrderedAgg` when `table->IsTieredCold()` (lower to standard `PhysicalSeqScan(COLUMNAR_PAX)` + `Aggregate`, which benefits from PAX ZoneMaps).

### 5.3 `ColumnarScanSession` Tiered Cold Merge (`OpenTieredCold()` in `src/execution/scan/columnar_scan_session.{hpp,cpp}`)
`ColumnarScanSession::Open()` dispatches cleanly into three modes:
1. **`table_->IsTieredCold()`** -> `OpenTieredCold(req)` (Stage 2B, zero `NeedsRowStoreFallback()`, fail-closed `DATA_CORRUPTED`).
2. **`!table_->HasReadyColumnarReplica() && table_->pax_ledger_artifact_id != 0`** -> `OpenLedger(req)` (Stage 2A / Stage 2C).
3. **`table_->HasReadyColumnarReplica()`** -> existing `REPLICA` mode (including `TIERED` `HOT` children with `hot_replica = on`, with transparent fallback to `RowStoreScanSession`).

**Inside `OpenTieredCold(const TableScanRequest& req)`**:
1. **Mandatory SSI Range Lock**: Register `RecordStorageTableMapping(read_sid, table_->table_id)` + `RecordSsiReadRange(table_->table_id, start_key, end_key)` strictly BEFORE any pruning or segment opening!
2. **Pin Cold `.pax` Segments**: Call `manager_->PinLedgerSegments(table_->pax_ledger_artifact_id, read_ts_, txn_, pushed_predicates_, pushed_rfs_, &pre_open_pruned)` -> populates `pinned_ledger_segments_`. (Zero fallback; any missing/corrupt committed segment fails closed with `XX001 DATA_CORRUPTED`.)
3. **Load `S_patch` + RYOW Overlay**:
   - Open a single merged MVCC + RYOW scan over `0x01[read_sid]` (`txn_->NewScanIterator(prefix_start, prefix_end)` — which already merges committed RocksDB `S_patch` at `read_ts_` with Halloween-safe `CommittedDataIterator` RYOW from `TxnWriteBuffer`!).
   - **Fast Path (99% of cold scans)**: If the iterator yields 0 entries (`S_patch` and RYOW are both empty!), `patch_overlay_` is empty and `has_patch_overlay_ = false`:
     - Pure parallel `ROW_GROUP` morsel dispatch across `pinned_ledger_segments_` with segment pruning, RowGroup/Mini-Block ZoneMaps, and Late Materialization — **0% patch-merge overhead!**
   - **In-Memory Patch Merge Path** (normal `S_patch` up to `kMaxInMemoryPatchBytes`, e.g., `16 MiB` or `OperatorMemoryPool` budget):
     - For every `(logical_key, raw_value)` yielded by `NewScanIterator`:
       - Extract `raw_pk_bytes = logical_key.substr(KeyCodec::kTablePrefixBytes)`.
       - If `RowCodec::IsColdPatchTombstone(raw_value)`:
         - Insert `raw_pk_bytes` into `patch_suppressed_pks_` (`ankerl::unordered_dense::set<std::string>`), increment `cold_tombstones_applied`.
       - Else (live patch/RYOW row):
         - Insert `raw_pk_bytes` into `patch_suppressed_pks_` (so the older version in cold `.pax`, if any, is suppressed!).
         - Append `{raw_pk_bytes, raw_value}` to `patch_live_rows_`.
     - Reserve memory via `ScopedMemoryReservation` on `req.memory_pool` (`MemoryPoolKind::QUERY_EXEC`).
     - During `ROW_GROUP` Mini-Block scan: whenever `!patch_suppressed_pks_.empty()`, decode `kSystemPkColId` for surviving Mini-Block rows and filter out any `raw_pk_bytes` present in `patch_suppressed_pks_`.
     - Append one `MorselKind::PATCH_OVERLAY` morsel emitting `patch_live_rows_` (applying pushed predicates, RFs, and `RowVersionLayout` evolution identically to `RYOW_OVERLAY`, plus detoasting any `S_patch` `cf_blob` cells via `TxnToastResolver`!).
   - **Spillable Sorted-Merge Fallback Path (Decision 3 — when `S_patch + RYOW` exceeds `OperatorMemoryPool` budget)**:
     - If loading `S_patch + RYOW` exceeds memory budget:
       1. Do **NOT** fail with OOM! Instead, spill the `S_patch` keys (`raw_pk_bytes -> {is_tombstone, raw_value}`) into a `SortedSpillFile` (keys are ALREADY yielded in strictly ascending `raw_pk_bytes` order by `NewScanIterator`, so writing a single sorted run costs **zero sorting** — pure streaming sequential write!).
       2. Partition the `S_patch` suppression check cleanly:
          - **Fast probe via `SpillHashPartitions` / Partitioned Hash Probe** (or per-row `txn_->Get(0x01[read_sid] + raw_pk_bytes)` fallback):
            - Wait — think about how clean direct `RocksDB + TxnWriteBuffer` point check vs partitioned spill is!
            - Actually, for any Mini-Block row surviving ZoneMaps & pushed predicates during the spill fallback, we ALREADY have the live `S_patch` in RocksDB + `TxnWriteBuffer`! Doing a batched `txn_->MultiGet(batch_of_patch_keys)` (for at most `sel_count <= 4096` surviving Mini-Block rows!) checks suppression in **O(1) RAM (0 extra spill files for cold suppression!)** using RocksDB's own Block Cache + Bloom Filters, and then a single streaming `PATCH_OVERLAY` morsel streams live non-tombstone rows directly from `txn_->NewScanIterator(prefix_start, prefix_end)` in bounded `DataChunk` batches!
       - **WHOA!! STOP AND ADMIRE THAT ARCHITECTURE!**
         - Zero extra spill files!
         - Strictly **O(1) RAM** even if `S_patch` has 10,000,000 rows!
         - Exact MVCC + RYOW + Halloween-immunity because `txn_->NewScanIterator` and `txn_->Get` / `MultiGet` already layer `TxnWriteBuffer` (`committed_`) over RocksDB at `read_ts_`!
         - Wait: double-check `Transaction::MultiGet` vs `Transaction::Get` under parallel workers!
           - `Transaction::Get` (`src/txn/txn.cpp`) is thread-safe for concurrent readers (let's verify `TxnWriteBuffer::Get` locking when `txn_` is read by parallel `ColumnarScanSession` workers — if `txn_->HasCommittedDataWrites()` is true, `ColumnarScanSession` or `PipelineBuilder` runs single-worker or checks `RecommendedWorkers() == 1` when spilled-patch streaming mode is active!). Running `RecommendedWorkers() = 1` when `spilled_patch_mode_ == true` guarantees zero thread-safety hazard on `TxnIterator` while keeping normal cold scans (`spilled_patch_mode_ == false`) 100% multi-worker parallel!
         - Let's lock that exact **Streaming `S_patch` Fallback Mode** (`O(1)` memory, zero spill I/O, exact MVCC/RYOW, `RecommendedWorkers() = 1` when triggered) into the spec!
   - **Composite Runtime Filter on Zero-Column `COUNT(*)`**:
     - If `projected_col_indices_.empty() && !composite_rf_indices_.empty()`: mirror `OpenLedger()` by returning `FEATURE_NOT_SUPPORTED` (and in `PhysicalOptimizer`, do not shrink `COUNT(*)` to 0 columns when a composite RF is attached to a cold scan!).

---

## 6. Online Two-Phase Lifecycle State Machines (`TieredStorageManager`)

All three `TIERED` storage transitions (`HOT -> COLD` Seal, `COLD -> COLD` Patch Re-Compaction, `COLD -> HOT` Thaw) live in a dedicated coordinator class **`TieredStorageManager`** (`src/server/tiered_storage_manager.{hpp,cpp}`), owned by `Database` alongside `PartitionLifecycleManager` and `SidecarCoordinator`.
- **Execution Entrypoints (Zero MDL Self-Deadlock)**:
  1. **Manual SQL (`ALTER TABLE <child> SET (columnar_tier = 'cold' | 'hot')`)**: Intercepted in `Session::ExecuteInIdleState()` (`src/server/session.cpp` / `session_utility.cpp`) strictly **before** `TxnStatementScope` (mirroring bare `VACUUM;` and `ANALYZE`). Rejects inside explicit `BEGIN ... COMMIT` with `25001` (`ACTIVE_SQL_TRANSACTION`), resolves target `(schema, table)` via `Catalog`, validates it is a `TIERED` child partition with no sibling actions/options, and calls `TieredStorageManager::SealPartitionToCold` / `ThawPartitionToHot` directly!
  2. **Explicit Database-Wide `VACUUM;`**: `Database::RunVacuumBody()` calls `TieredStorageManager::CompactAllEligibleColdPartitions(/*include_any_patch_or_stale_order=*/true)` after MVCC GC.
  3. **Background Auto-Tiering & Patch Re-Compaction**: `PartitionLifecycleManager::RunMaintenancePass()` Phase 3 calls `TieredStorageManager::SealPartitionToCold` and `CompactColdPartitionPatches` using non-blocking `TRY_LOCK` / bounded timeouts under `WorkloadTier::L2_OLAP`.

### 6.1 Shared Two-Phase Online Protocol & `pin_txn` Lifetime Invariant
Every transition follows the exact same crash-safe, non-blocking skeleton:

```
Phase 1 (Non-Blocking Prebuild — `L2_OLAP`, `SHARE_UPDATE_EXCLUSIVE` MDL on child):
  1. Begin read-only `pin_txn = txn_mgr->Begin(REPEATABLE_READ, READ_ONLY)` (samples `t0 = pin_txn->read_ts()`).
     Keeping `pin_txn` alive across BOTH Phase 1 AND Phase 2's tail-delta replay (`ForEachRawDataDeltaInRange`)
     guarantees `OldestActiveReadTs() <= t0`, so `FullHistoryTsLow()` CANNOT advance past `t0` and neither
     `DeferredDropQueue` nor `PaxSegmentLedger` GC can reclaim `S_old` / `S_patch_old` / `old_segs` mid-flight!
  2. Snapshot committed `child_v1` at `t0`.
  3. Build target artifacts outside `Catalog` locks (checking `stop_flag` / `cancel_check`):
     - Seal (`HOT -> COLD`): read `S_old` at `t0` -> sort (if `order_by` set) -> write & fsync `.pax` files to `r_<R_cold>/seg_<id>.pax`.
     - Re-Compact (`COLD -> COLD`): read active cold `.pax` + `S_patch_old` at `t0` -> sort (if `order_by` set) -> write & fsync new `.pax` files to `r_<R_cold>/seg_<id>.pax`.
     - Thaw (`COLD -> HOT`): persist `cf_sys["thaw_staging:<S_hot>"]` -> stream cold `.pax` + `S_patch` at `t0` into `S_hot` via bounded `WriteBatch`es stamped at `t0`.
  4. Release Phase 1 `SHARE_UPDATE_EXCLUSIVE` MDL (keeping `pin_txn` alive — it holds ZERO locks!).

Phase 2 (Brief Atomic Switchover — canonical sorted MDL: `SCHEMA` -> `SHARE_UPDATE_EXCLUSIVE(parent)` + `ACCESS_EXCLUSIVE(child)`):
  1. Begin `switch_txn` and acquire canonical sorted MDL on `{schema, parent, child}`.
  2. Re-fetch live `child_v2` under `ACCESS_EXCLUSIVE` MDL; re-verify preconditions:
     - `child_v2.storage_id == child_v1.storage_id`
     - `child_v2.storage_tier == expected_tier`
     - `child_v2.schema_version == child_v1.schema_version`
     - `child_v2.columnar_replica` sort/compression options unchanged
     If anything changed concurrently -> abort `pin_txn` & `switch_txn`, unlink Phase 1 `.pax` files (or delete `S_hot` + `thaw_staging:<S_hot>`), and retry (bounded `kMaxRetries = 3`) or abort cleanly!
  3. Sample `switch_ts = txn_mgr->CurrentVisibleTs()`.
  4. Replay tail deltas written in `(t0, switch_ts]` via `ForEachRawDataDeltaInRange` into `switch_txn` (while `pin_txn` still pins `FullHistoryTsLow() <= t0`!).
  5. Abort/release `pin_txn` strictly AFTER tail replay finishes and BEFORE committing `switch_txn`.
  6. Stage `cf_meta` (`TableCatalogEntry` update with `schema_epoch` bump!), `TxnDdlJournal::pax_segment_ops()` (`REGISTER_SEGMENT` + `RETIRE_SEGMENT`), optional `TxnDdlJournal::RecordSysDelete("thaw_staging:<S_hot>")`, and `DeferredDropQueue` ranges in ONE atomic barrier transaction `TxnManager::Commit(switch_txn, catalog)`.
  7. On failure -> unlink any pre-written Phase 1 `.pax` files (unless `pax_submitted_to_wal_` was set, handled automatically by Stage 2A's safety flag!).
```

### 6.2 `SealPartitionToCold(child_table_id)` (`HOT -> COLD`)
1. **Preconditions**: `child.IsPartitionChild()`, `child.EffectiveColumnarMode() == TIERED`, `child.storage_tier == HOT`, `child.indexes.empty()` (zero secondary/sidecar indexes). Ensure `artifact_id = child.pax_ledger_artifact_id != 0` (if `0`, allocate via `AllocateColumnarReplicaId()`).
2. **Phase 1 — Build Sorted/PK-Ordered Cold `.pax` Segments**:
   - Read all live rows from `S_old = child.effective_storage_id()` at `t0` using `RowStoreScanSession` (detoasting all `cf_blob` cells inline via `SnapshotToastResolver(engine, t0)` so cold `.pax` segments are 100% self-contained with zero `cf_blob` dependencies!).
   - **Sort path**:
     - If `child.columnar_replica.has_value() && !child.columnar_replica->order_by_col_ids.empty()`: feed rows into `PaxClusteringSorter` (with `.tmp_pax_sort` spill dir & `RootMemoryPool` accounting), then drain into `PaxSegmentWriter` splitting segments at `kTargetColdSegmentBytes` (`64 MiB` uncompressed or `1,048,576` rows, so multi-GB partitions produce multiple parallel-scannable segments with tight segment-level ZoneMaps!).
     - Else (Decision 4): stream directly in native `cf_data` PK ascending order into `PaxSegmentWriter` (`is_sorted = false`, disjoint `kSystemPkColId` ZoneMaps per segment!).
   - Each sealed `.pax` file uses `uses_ledger_commit_ts = true` (zero per-row `_commit_ts` disk/decode overhead; stamped with `created_commit_ts = switch_commit_ts` at Phase 2 commit!). Wait — is `uses_ledger_commit_ts = true` MVCC-safe for `HOT -> COLD` sealing?
     - **YES!** Any snapshot with `read_ts < switch_commit_ts` sees the pre-seal `CatalogSnapshot` (`storage_tier = HOT`, `storage_id = S_old`) and reads `S_old` directly; it NEVER touches the new cold `.pax` segments! Any snapshot with `read_ts >= switch_commit_ts` sees ALL sealed rows (every row committed at `<= t0 < switch_commit_ts`) as visible!
   - `fsync` each `.pax.tmp`, atomically `rename()` to `seg_<20d>.pax`, and `fsync` parent directory `r_<artifact_id>/` (strict durability ordering!).
3. **Phase 2 — Brief `ACCESS_EXCLUSIVE` Switchover & Tail Replay**:
   - Allocate fresh `S_patch = catalog->AllocateTableId()` (or `SequenceManager` storage ID allocator matching `TRUNCATE TABLE` in `catalog_ddl_table.cpp`!).
   - Replay all committed deltas on `0x01[S_old]` in `(t0, switch_ts]` via `RocksEngine::ForEachRawDataDeltaInRange(S_old_prefix, t0 + 1, switch_ts)`:
     - Because `ForEachRawDataDeltaInRange` yields committed puts and deletes in `(t0, switch_ts]` (verify exact existing method name in `RocksEngine` — used by `ColumnarReplica` catch-up!):
       - Keep only the **latest** state per `raw_pk_bytes` in `(t0, switch_ts]`:
       - If latest in `(t0, switch_ts]` is a **live Put**: copy the live row bytes into `S_patch` (`switch_txn->BufferPut(0x01[S_patch][pk], live_val, WriteIntent::INSERT)` — if the row has external TOAST pointers referencing `0x04[S_old][...]`, **re-externalize/copy those `cf_blob` entries under `0x04[S_patch][...]`** so retiring `0x04[S_old]` via `DeferredDropQueue` NEVER creates dangling TOAST pointers in `S_patch`!!).
         > **WHAT A CATCH!** Because `DeferredDropQueue` deletes `0x04[S_old]` along with `0x01[S_old]`, any tail-replayed row copied from `S_old` into `S_patch` MUST detoast and re-toast its external blobs under `S_patch`!
       - If latest in `(t0, switch_ts]` is a **Delete**: write `kColdPatchTombstoneBytes` into `S_patch` (`switch_txn->BufferPut(0x01[S_patch][pk], ColdPatchTombstoneView(), WriteIntent::UPDATE)`) so it masks the sealed row in cold `.pax`!
   - Stage in ONE atomic barrier commit (`switch_txn`):
     - `switch_txn->ddl_journal().RecordPaxSegmentOp(REGISTER_SEGMENT)` for every Phase 1 `.pax` file.
     - Update `TableCatalogEntry`:
       - `storage_tier = PartitionStorageTier::COLD`
       - `storage_id = S_patch`
       - `storage_history.push_back({S_old, 0, /*pending_commit_ts_stamp=*/true})`
       - `pax_ledger_artifact_id = artifact_id`
       - If `old_hot_replica_id != 0`: clear `columnar_replica->replica_id = 0`, `columnar_replica->state = ColumnarReplicaState::DROPPED` (keeping `order_by_*`, `compression`, `row_group_target_rows`, `hot_replica = true` intact!), record `SidecarDdlOp::DROP_REPLICA(old_hot_replica_id)`, and enqueue `RetiredSidecarArtifact{COLUMNAR_REPLICA, old_hot_replica_id}` in `DeferredDropQueue`!
     - Enqueue `S_old` `0x01[S_old]` + `0x04[S_old]` ranges into `DeferredDropQueue` (`txn->ddl_journal().RecordDeferredDrop(...)`) — **NOT** `dropped_committed_table_id` (since the logical table stays alive!).
     - Bump `schema_epoch` on `child` (invalidating `PlanCacheManager` and preventing stale `REPEATABLE READ` writers from writing to `S_old` via `CheckTableWriteCompatible` -> `40001`).
   - Commit `TxnManager::Commit(switch_txn, catalog)`.

### 6.3 `CompactColdPartitionPatches(child_table_id)` (`COLD -> COLD` Patch Re-Compaction)
Triggered automatically by background maintenance when `S_patch` rows `>= rocksql.tiered_patch_compact_rows` (default `8,192`) or `S_patch` bytes `>= rocksql.tiered_patch_compact_bytes` (default `8 MiB`), OR explicitly on bare `VACUUM;` (for every `COLD` partition whose `S_patch` is non-empty OR whose active cold `.pax` segments have stale `order_by` / unsorted metadata after an online `ALTER TABLE ... SET (columnar_order_by = ...)`!).
1. **Phase 1 (Non-Blocking, `SHARE_UPDATE_EXCLUSIVE` MDL)**:
   - Sample `t0 = txn_mgr->CurrentVisibleTs()`, pin all active cold `.pax` segments (`old_segs`) visible at `t0`.
   - Stream the merged live view of `(old_segs + S_patch_old)` at `t0` through `ColumnarScanSession` (which already applies all `kColdPatchTombstone`s, overwrites, and detoasts `S_patch_old` blobs inline!).
   - Write fresh sorted (or PK-ordered) `.pax` segments (`new_segs`, `uses_ledger_commit_ts = true`) to `r_<artifact_id>/` and `fsync`.
2. **Phase 2 (Brief `ACCESS_EXCLUSIVE` MDL)**:
   - Re-verify `storage_tier == COLD`, `storage_id == S_patch_old`, and exact active segment ID set unchanged.
   - Allocate fresh `S_patch_new`.
   - Replay `(t0, switch_ts]` tail deltas from `S_patch_old` into `S_patch_new` (preserving live puts with blobs re-toasted under `S_patch_new`, and preserving `kColdPatchTombstone` puts!).
   - In ONE atomic barrier commit:
     - `REGISTER_SEGMENT` for all `new_segs` + `RETIRE_SEGMENT` for all `old_segs`.
     - Update `TableCatalogEntry`: `storage_id = S_patch_new`, append `{S_patch_old, pending_commit_ts_stamp = true}` to `storage_history`, bump `schema_epoch`.
     - Enqueue `0x01[S_patch_old]` + `0x04[S_patch_old]` into `DeferredDropQueue`.
   - Post-commit MVCC GC reclaims both `old_segs` (via `PaxSegmentLedger::ReclaimRetiredSegments(oldest_active_read_ts)`) and `S_patch_old` (via `DeferredDropQueue`) once all pre-compaction snapshots finish!

### 6.4 `ThawPartitionToHot(child_table_id)` (`COLD -> HOT`)
1. **Preconditions**: `child.IsPartitionChild()`, `child.EffectiveColumnarMode() == TIERED`, `child.storage_tier == COLD`.
2. **Crash-Safe `S_hot` Pre-Population Timestamp Rule (Critical Subtlety!)**:
   - In Phase 1 (non-blocking), we want to pre-populate a brand-new `S_hot` prefix in `cf_data` WITHOUT holding `ACCESS_EXCLUSIVE` MDL for the entire decompression.
   - **How do we write rows to `S_hot` safely before Phase 2 commits, ensuring zero leaked `S_hot` keys if Phase 1 crashes with `SIGKILL`?**
     - **Step 0 (Tiny Preflight Registration or Crash-Safe Recovery)**:
       Before writing any bytes to `S_hot`, allocate `S_hot = catalog->AllocateTableId()` and write a tiny `cf_sys` staging marker (or even simpler: reuse `DeferredDropQueue`! Wait — if we crash after writing `S_hot` without ever committing `S_hot` to `cf_meta`, `S_hot` would become an unreferenced `cf_data` prefix unless recovered!).
     - **Cleanest Crash-Safe Design (Zero New Recovery Machinery!)**:
       1. In Phase 1, allocate `S_hot` and **durably persist a tiny `cf_sys["thaw_staging:<S_hot>"]` key** (1 single `PutSys` before writing `S_hot` chunks).
       2. Stream merged `(Cold PAX + S_patch_old)` at `t0` into `S_hot` in bounded `WriteBatch` chunks (`commit_chunk_bytes`), stamping every key with `t0` (`PutUdt(0x01[S_hot][pk], t0, encoded_row)`, re-toasting large varlen cells under `0x04[S_hot]` at `t0`)! Because `S_hot` is NOT referenced by any `TableCatalogEntry` yet, NO reader can ever observe `S_hot`, and stamping at `t0` guarantees every key is strictly `<= switch_commit_ts`!
       3. In Phase 2 (brief `ACCESS_EXCLUSIVE` MDL):
          - Re-verify `storage_tier == COLD` and `storage_id == S_patch_old`.
          - Replay `(t0, switch_ts]` tail deltas from `S_patch_old` into `S_hot` via `switch_txn` (`BufferPut` for live puts with blobs re-toasted under `S_hot`; `BufferDelete` for `kColdPatchTombstone` deletes — removing the row cleanly from `S_hot`!).
          - Atomically in `switch_txn`:
            - Record `switch_txn->ddl_journal().RecordSysDelete("thaw_staging:" + std::to_string(S_hot))` (applied atomically inside `CatalogStore::ValidateStageAndCommitDdl()` into the same `StorageWriteBatch` as `cf_meta`!).
            - Record `RETIRE_SEGMENT` for all active cold segments (`BuildRetireAllOpsForArtifact(artifact_id)`).
            - Update `TableCatalogEntry`: `storage_tier = HOT`, `storage_id = S_hot`, append `{S_patch_old, pending_commit_ts_stamp = true}` to `storage_history`, bump `schema_epoch`.
            - Enqueue `0x01[S_patch_old]` + `0x04[S_patch_old]` into `DeferredDropQueue`.
          - Commit `switch_txn`. If `hot_replica == true`, immediately schedule/activate the hot `ColumnarReplica` backfill post-commit (reusing existing online backfill)!
       4. **On Phase 1 failure / abort / `SIGKILL` recovery (`Catalog::Load` / `Database::Open`)**:
          - Any surviving `cf_sys["thaw_staging:<S_hot>"]` key means a thaw crashed or aborted before Phase 2 switchover -> immediately `DeleteRangeUdt` (`0x01[S_hot]`, `0x04[S_hot]`) and delete `cf_sys["thaw_staging:<S_hot>"]`! Zero orphaned row-store bytes after `SIGKILL`!
   - **Check**: Is `S_hot` ever visible to a pre-thaw snapshot? NO (`read_ts < switch_commit_ts` sees `COLD` + `S_patch_old` via `CatalogSnapshot`!). Is every row in `S_hot` visible to a post-thaw snapshot (`read_ts >= switch_commit_ts`)? YES (Phase 1 keys stamped at `t0 < switch_commit_ts`, Phase 2 tail deltas stamped at `switch_commit_ts`, both `<= read_ts`!).
   - **Wait — one subtle RocksDB UDT check on `FullHistoryTsLow()`!**
     - What if `MvccGc` advances `FullHistoryTsLow()` above `t0` *during* Phase 1 while we're stamping keys at `t0`? RocksDB UDT rejects `Put(key, ts)` if `ts < FullHistoryTsLow()`!
     - **Fix**: Keep a tiny read-only `Transaction` (`pin_txn = txn_mgr->Begin(REPEATABLE_READ, READ_ONLY)`) alive for the duration of Phase 1! That pins `OldestActiveReadTs() <= t0`, which guarantees `FullHistoryTsLow() <= t0` throughout Phase 1 AND prevents `DeferredDropQueue` or `PaxSegmentLedger` GC from reclaiming `S_patch_old` or the old cold segments while Phase 1 is scanning them! **Bonus: doing the exact same `pin_txn` in Phase 1 of Seal and Re-Compact guarantees `S_old` / `old_segs` / `FullHistoryTsLow()` can NEVER be GC'd out from under Phase 1!**

---

## 7. Background Auto-Tiering, Patch Compaction Triggers, `ANALYZE`, GUCs & Telemetry

### 7.1 `PartitionLifecycleManager` Phase 3 (`src/server/partition_lifecycle_manager.cpp`)
Wire the reserved Phase 3 slot inside `RunMaintenancePass()`:
1. **Auto-Tiering (`columnar_tier_after`)**:
   - For each temporal `RANGE` partitioned parent with `EffectiveColumnarMode() == TIERED` and `partition_policy->tier_after.is_set`:
   - Scan `HOT` child partitions (excluding `DEFAULT` and `MAXVALUE` upper bounds) whose exclusive `range_upper <= now_utc - tier_after` (reusing `IsPartitionExpiredByRetention` / `PartitionIntervalMath`!).
   - Acquire `SHARE_UPDATE_EXCLUSIVE` MDL non-blocking (`TRY_LOCK` / short lock timeout, skipping locked children with `++stats.partitions_skipped_locked`), invoke `TieredStorageManager::SealPartitionToCold(child_tid, stop_flag)`.
   - Increment `stats.partitions_sealed` and emit structured audit log `partition_tiered_sealed`.
2. **Automatic `S_patch` Re-Compaction**:
   - In the same maintenance pass (or `SidecarCoordinator::RunMaintenancePass()`), scan `COLD` partitions whose `S_patch` estimated row count or byte size exceeds `rocksql.tiered_patch_compact_rows` (default `8,192`) or `rocksql.tiered_patch_compact_bytes` (default `8 MiB`).
   - **How do we track `S_patch` size cheaply in O(1) without scanning `cf_data` every tick?**
     - Track per-`storage_id` (or per-`table_id` reset on `storage_id` swap!) committed write/delete counters in `StatsManager` (or lightweight `std::atomic` / `StatsManager::TableMutationStats` already updated on every commit by `PostCommitMutationCallback`!).
     - Specifically: `StatsManager` already tracks `inserts_since_analyze + updates_since_analyze + deletes_since_analyze` on every committed transaction! Adding `patch_writes_since_swap` (incremented on commits to `COLD` tables and reset to `0` on `HOT -> COLD` seal / `COLD -> COLD` re-compaction) OR checking bounded `RocksEngine` key count / approximate bytes of `0x01[S_patch]` gives O(1) trigger detection with zero false scans! Even better: track `patch_ops_count` and `patch_approx_bytes` in `TableCommitStatsDelta` -> `StatsManager` (reset on `storage_id` swap) AND verify via a cheap bounded prefix check in `CompactColdPartitionPatches` before running!

### 7.2 `ANALYZE` and Read-Only DDL Validation Scans on `COLD` Partitions
- **`StatsAnalyzer` (`src/execution/stats/stats_analyzer.cpp`)**:
  - When analyzing a `COLD` child partition (`table.IsTieredCold()`), scan via `ColumnarScanSession` (`OpenTieredCold()`) instead of raw `cf_data` (`S_patch` only) so `TableStats` (`row_count`, histograms, MCVs, NDV) accurately reflects all cold `.pax` + `S_patch` rows, and parent-level aggregated statistics on `ANALYZE parent` remain 100% accurate!
- **Read-Only Validation Scans (`src/ddl/alter_table_rewrite.cpp`, `src/ddl/ddl_partition_executor.cpp`)**:
  - `HasAnyLiveRow()`, `ScanConcreteTableRows()`, and `StreamValidateTableRows()` (`ValidateNewCheckConstraint()`, `ValidateColumnNotNull()`) currently scan `cf_data` directly. When `table.IsTieredCold()`, route all three through `ColumnarScanSession` (`OpenTieredCold()`) so `ALTER TABLE ... ADD CHECK`, `SET NOT NULL`, and live-row checks validate all cold `.pax` + `S_patch` rows accurately!

### 7.3 New GUCs & Telemetry
1. **GUCs (`src/common/base/config.hpp`, `src/server/session_config.hpp`, `src/server/guc_registry.cpp`)**:
   - `rocksql.tiered_patch_compact_rows` (int64, default `8192`, min `1`, `SUSET` / `DbConfig`)
   - `rocksql.tiered_patch_compact_bytes` (int64, default `8 * 1024 * 1024`, min `4096`, `SUSET` / `DbConfig`)
2. **`pg_class.reloptions` (`src/catalog/pg_catalog/pg_live_catalog_tables.cpp`)**:
   - Render `columnar_mode=tiered`, `columnar_tier=hot|cold` (on `TIERED` children), `columnar_hot_replica=on` (when true), and `columnar_tier_after=<interval>` (on `TIERED` parents).
3. **Telemetry Views (`src/catalog/pg_catalog/rocksql_telemetry_views.cpp` & `src/common/obs/engine_telemetry.hpp`)**:
   - Add `pg_catalog.rocksql_columnar_tables` (13 columns: `table_id`, `schema_name`, `table_name`, `parent_table_name`, `columnar_mode`, `storage_tier`, `ledger_segments`, `total_rows`, `pax_disk_bytes`, `patch_rows`, `order_by`, `tier_after`, `retention`) reporting all non-`NONE` tables and partitions (`REPLICA`, `TIERED`, and Stage 2C `APPEND_ONLY`), while keeping `pg_catalog.rocksql_columnar_replicas` 100% backward-compatible!
4. **`EXPLAIN (ANALYZE, BUFFERS)` (`src/plan/explain.cpp`, `src/execution/scan/table_scan_session.hpp`)**:
   - Add `patch_rows_merged` and `cold_tombstones_applied` to `TableScanTelemetry` and `OperatorTelemetry`, rendered in `EXPLAIN ANALYZE` whenever non-zero (`patch_rows_merged=N cold_tombstones=M`).

---

## 8. Module Boundaries, Lock Hierarchy & Crash-Recovery Matrix

### 8.1 Compile-Firewall Alignment
- `src/storage/row_codec.hpp`: `kColdPatchTombstoneBytes`, `ColdPatchTombstoneView()`, `IsColdPatchTombstone()`.
- `src/txn/txn_write_buffer.{hpp,cpp}`, `txn_ddl_journal.hpp`, `txn_commit_pipeline.cpp`: `WriteIntent::COLD_DELETE` / `COLD_DELETE_NEW`, `MergeStatementEntry` & `GetPendingStatementWriteState` cold-tombstone parity, `TxnDdlJournal::RecordSysDelete`, `0x01`-gated cold-tombstone FCW collision check & exact `net_row_delta` accounting.
- `src/catalog/catalog_types.hpp`, `catalog_codec.cpp`, `catalog_ddl_table.cpp`, `catalog_ddl_commit.cpp`, `catalog.cpp`: `IsTieredCold()`, `IsAuthoritativePax()`, config-only `replica_id == 0` codec allowance for `TIERED`, `DropTableInTxn` / `TruncateTableInTxn` ledger retirement + `DeferredDropQueue` cleanup, `TxnDdlJournal::sys_deletes` staging, `cf_sys["thaw_staging:<sid>"]` startup orphan sweep.
- `src/columnar/pax_pk_bloom.{hpp,cpp}`, `columnar_manager.{hpp,cpp}`: Blocked PK Bloom Filter cache, `LookupColdRowByPk()`, cold segment builder/reader helpers.
- `src/execution/scan/columnar_scan_session.{hpp,cpp}`: `OpenTieredCold()`, fast path, in-memory patch overlay, and O(1)-RAM streaming fallback.
- `src/execution/point_executor.cpp`, `src/execution/fk_enforcer.cpp`, `src/execution/fk_enforcer_cold.cpp`, `src/execution/operators/{index_scan,insert,delete,update,update_plan_buffer,partition_update,lock_rows,seq_scan}.cpp`, `src/execution/stats/stats_analyzer.cpp`: cold row lookup, cold PK point-lookup in `PhysicalIndexScan`, outgoing cold FK enforcement & cascades, cold tombstone DML/EPQ/scan/analyze integration.
- `src/optimizer/physical/{physical_scan_candidates,physical_join_lowering,physical_ordered_agg}.cpp`: force `StorageFormat::COLUMNAR_PAX` & disable `IndexScan(PK)` / `INLJ` / `PhysicalOrderedAgg` on `IsTieredCold()`.
- `src/binder/bind_ddl_alter.cpp`, `bind_ddl_partition.cpp`, `src/ddl/{alter_table_executor,alter_table_columns,alter_table_rewrite,ddl_partition_executor}.*`: `TIERED` DDL validation, `ATTACH`/`DETACH`, row-rewrite guards, and `HasAnyLiveRow`/`ScanConcreteTableRows`/`StreamValidateTableRows` cold-scan support.
- `src/server/tiered_storage_manager.{hpp,cpp}`, `partition_lifecycle_manager.cpp`, `database.cpp`, `session.cpp`, `session_utility.cpp`, `guc_registry.cpp`: `Session` pre-`TxnStatementScope` interception for `ALTER TABLE <child> SET (columnar_tier = ...)`, two-phase online `SealPartitionToCold` / `CompactColdPartitionPatches` / `ThawPartitionToHot`, bare `VACUUM;` cold compaction, Phase 3 auto-tiering, `S_patch` re-compaction triggers, GUCs.

### 8.2 Lock Hierarchy Verification (Cycle-Free)
```
L_MDL (canonical (domain, schema, name))
  -> C_SNAP (Catalog snapshot / DDL commit)
    -> T_Q -> T_LEAD -> T_WAL -> T_PUB (TxnManager)
      -> PaxSegmentLedger::stripes_[i].mu (strict ascending leaf)
  -> ColumnarManager::ledger_readers_mu_ (leaf; NEVER held across file I/O or Bloom build)
    -> PaxSegmentReader::pk_bloom_once_ / mu (leaf below ledger_readers_mu_ release)
```
- `TieredStorageManager` NEVER holds any `Catalog`, `ColumnarManager`, or `PaxSegmentLedger` lock across Phase 1 file I/O, `fsync`, RocksDB `WriteBatch`, or `TxnManager::Commit()`.
- Phase 2 acquires MDL in canonical sorted order (`SCHEMA` -> `TABLE(parent)` -> `TABLE(child)`) matching `MetadataLockPlanner` and `PartitionLifecycleManager` -> zero AB-BA deadlocks with concurrent queries, DML, `ATTACH`/`DETACH`, or TTL drops.

### 8.3 `SIGKILL` Crash-Recovery Matrix
| Crash Point | On-Disk State at Crash | Recovery Action on `Database::Open()` |
|---|---|---|
| Phase 1 Seal / Re-Compact (before Phase 2 WAL sync) | Unregistered `.pax` / `.tmp*` files in `r_<artifact_id>/`; `cf_meta` still `HOT` (or old `COLD` `S_patch_old`) | `ColumnarManager::RecoverOnOpen()` Step C sweeps all `.pax` & `.tmp*` not in `PaxSegmentLedger`; zero data loss, zero orphans. |
| Phase 2 Seal / Re-Compact (after WAL sync) | `cf_meta` = `COLD` + `S_patch_new`; `PaxSegmentLedger` has `new_segs` active (+ `old_segs` retired); `DeferredDropQueue` has `S_old`/`S_patch_old` | `RecoverOnOpen()` Step A reclaims all `old_segs` (`reclaim_all_retired = true`), Step C verifies `new_segs` pass `"RSPX"` + `XXH3-64`; `DeferredDropQueue` reclaims `S_old` on next GC. |
| Phase 1 Thaw (before Phase 2 WAL sync) | `cf_sys["thaw_staging:<S_hot>"]` exists + partial `S_hot` rows in `cf_data`; `cf_meta` still `COLD` + `S_patch_old` | `Catalog::Load()` / `Database::Open()` scans `cf_sys["thaw_staging:*"]`, deletes `0x01[S_hot]` + `0x04[S_hot]` via `DeleteRangeUdt`, removes staging key; partition remains intact `COLD`. |
| Phase 2 Thaw (after WAL sync) | `cf_meta` = `HOT` + `S_hot`; `thaw_staging` deleted; old cold segments retired in `PaxSegmentLedger`; `S_patch_old` in `DeferredDropQueue` | `RecoverOnOpen()` Step A unlinks all retired cold `.pax` files; `HOT` partition serves all rows from `S_hot`. |
| Cold `S_patch` DML (`INSERT`/`UPDATE`/`DELETE` + `kColdPatchTombstone`) | Standard RocksDB WAL + UDT MVCC | Standard RocksDB recovery; `S_patch` rows & `{0x00, 0x00}` tombstones recover atomically with cross-table OLTP writes. |

---

## 9. Verification & Fault-Injection Gates

Every Stage 2B deliverable MUST pass under **Default + ASan+UBSan + TSan** + `python3 scripts/check_layer_deps.py`:
1. **Unit Tests**:
   - `RowCodec` cold-tombstone sentinel disjointness + `TxnManager` FCW re-INSERT after cold tombstone + same-batch tombstone-then-insert + `net_row_delta` accounting.
   - `PaxPkBloomFilter` unit tests (0% false negatives across 100K keys, `<2%` false positive rate, `RootMemoryPool::COLUMNAR_CACHE` reserve/release accounting, graceful degradation on budget denial).
   - `PartitionBinderTest` extended with full `TIERED` DDL validation matrix (`columnar_mode = 'tiered'`, `columnar_tier_after`, `retention >= tier_after`, `columnar_hot_replica`, `columnar_tier`, secondary index / non-PK `UNIQUE` / standalone / row-rewrite rejections).
2. **Integration & Oracle Equivalence Tests**:
   - Full lifecycle: `CREATE TABLE ... PARTITION BY RANGE ... WITH (columnar_mode = 'tiered', ...)` -> hot inserts + TOAST blobs -> `ALTER TABLE child SET (columnar_tier = 'cold')` -> verify `S_old` `cf_data` reclaimed via GC -> late `INSERT`, duplicate `INSERT` (`23505`), `ON CONFLICT DO NOTHING / DO UPDATE`, `UPDATE` (same-PK, PK-change, cross-partition `COLD->HOT` / `HOT->COLD` / `COLD->COLD`), `DELETE` (and re-`INSERT` same PK!), `SELECT ... FOR UPDATE`, `PointSelect`, `ANALYZE`, `ADD CHECK`, `SET NOT NULL`, O(1) `ADD/DROP COLUMN`, `TRUNCATE`, `ATTACH`/`DETACH`, `VACUUM` patch re-compaction, and `ALTER TABLE child SET (columnar_tier = 'hot')` thaw — **100% row-for-row identical to a flat row-store oracle!**
   - Pre-seal & mid-recompaction `REPEATABLE READ` + `SERIALIZABLE` SSI + `READ COMMITTED` EPQ concurrency tests (verifying concurrent `DELETE` cold row -> EPQ `SKIP_ROW`, concurrent `UPDATE` -> `40001` under RR/SSI, `S_patch` streaming fallback when memory budget is forced tiny).
   - Background `PartitionLifecycleManager` Phase 3 deterministic clock test (`columnar_tier_after` auto-seals aged partitions and skips locked partitions cleanly) + automatic `S_patch` re-compaction trigger test + `pg_catalog.rocksql_columnar_tables` + `EXPLAIN ANALYZE` telemetry assertions.
3. **Real `fork() + execve()` `SIGKILL` Crash-Recovery Tests**:
   - Stage 1: `SIGKILL` mid-Phase-1 Seal (unregistered `.pax` swept, `HOT` data intact).
   - Stage 2: `SIGKILL` post-Phase-2 Seal + late `S_patch` inserts/updates/cold-tombstones (all rows & tombstones exact on reopen).
   - Stage 3: `SIGKILL` mid-Phase-1 Thaw (`thaw_staging:<S_hot>` cleaned up, `COLD` data intact) & post-Phase-2 Thaw (retired `.pax` swept, `HOT` data exact).

---

## 10. What Is Left to the Stage 2B Builder

The implementation plan builder (`writing-plans`) may freely settle these local details without re-consulting the spec author:
- Exact helper file decomposition inside `src/server/tiered_storage_manager*.cpp` and `src/columnar/` (keeping all TUs `< 2,500` LOC and `scripts/check_layer_deps.py` exit 0).
- Exact target segment split threshold during Seal/Re-Compact (recommended default: `64 MiB` uncompressed or `1,048,576` rows per `.pax` segment, overridable in tests for deterministic multi-segment coverage).
- Exact internal `kMaxInMemoryPatchBytes` threshold (recommended default: `16 MiB` or `25%` of query `work_mem`, overridable for deterministic streaming-fallback testing).
- Exact `pg_catalog.rocksql_columnar_tables` view formatting details for `tier_after` / `retention` strings (reusing existing `PgInterval::ToString()`).
