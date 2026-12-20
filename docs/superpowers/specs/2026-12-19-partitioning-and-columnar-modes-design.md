# General-Purpose Declarative Partitioning & Three-Mode Columnar Storage (6-Stage Roadmap) — Long-Term Architecture Design Specification

**Date:** 2026-12-19
**Status:** Approved (Builder Check Completed)
**Scope:** Full 6-Milestone (`1A`, `1B`, `1C`, `2A`, `2B`, `2C`) Long-Term Architecture for General-Purpose Declarative Partitioning and Unified Three-Mode Columnar Storage (`replica`, `tiered`, `append_only`) on RockSQL
**Target Location:** `docs/superpowers/specs/2026-12-19-partitioning-and-columnar-modes-design.md`

---

## 1. Intent, Context & Positioning

RockSQL is a single-node, PostgreSQL-compatible, dual-engine HTAP database built around a strongly consistent RocksDB 5-CF UDT row store (`cf_data`, `cf_index`, `cf_meta`, `cf_sys`, `cf_blob` TOAST), an MVCC/SSI transaction manager with 3-stage pipelined Group Commit, a vectorized execution engine, a cost-based optimizer, hierarchical memory governance (`RootMemoryPool`), and five asynchronous `ChangeStream`-driven sidecar engines (`COLUMNAR_REPLICA`, `VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`, `SPATIAL_INDEX`).

Until now, RockSQL's native PAX columnar engine (`src/columnar/`) has been locked into a single architectural role: **an optional asynchronous replica of the authoritative RocksDB row store**. While ideal for full-feature OLTP+OLAP tables, that single mode creates two structural ceilings as tables grow into multi-billion-row time-series, event-log, and multi-tenant workloads:

1. **No table partitioning or O(1) lifecycle management**: Deleting aged data requires row-level `DELETE` tombstones, row locks, MVCC GC amplification, and `.del` file bloat rather than O(1) partition drop.
2. **Mandatory double-write and double-storage amplification**: Every row must be written to RocksDB `cf_data`, pushed through the 64 MiB `ChangeStream` ring, and stored a second time in `.pax` segments — limiting sustained ingest throughput and inflating disk usage 1.5x–2.5x over single-copy columnar storage.

This specification introduces two tightly integrated, **general-purpose** engine capabilities that remove both ceilings while laying the exact storage foundation for a future Time-Series layer (Pillar 3: SQL time-series functions, ALP/Chimp/DoD codecs, and Continuous Aggregates):

- **Pillar 1 — General-Purpose Declarative Partitioning (`Stages 1A–1C`)**: PostgreSQL-compatible single-level declarative partitioning (`RANGE`, `LIST`, `HASH`, `DEFAULT`, `ATTACH`/`DETACH PARTITION`), static and runtime Partition Pruning, parallel partitioned scans, automatic `INSERT` routing and cross-partition `UPDATE` row migration, plus built-in automatic `RANGE` interval partition creation and background TTL retention drop.
- **Pillar 2 — Unified Three-Mode Columnar Storage (`Stages 2A–2C`)**: Extends RockSQL's PAX engine cleanly from a single replica mode to three orthogonal storage modes — **`replica`** (existing full-feature HTAP), **`tiered`** (hot partitions in RocksDB, cold partitions sealed to authoritative `.pax` with `cf_data` reclaimed and TimescaleDB 2.11+-style transparent lightweight patch overlay for late/rare mutations), and **`append_only`** (`USING pax`, strictly immutable high-throughput direct-to-PAX storage with zero `cf_data` double-write) — backed by a lightweight `cf_sys` **PAX Segment Ledger** that borrows RocksDB's Group Commit WAL for cross-table ACID and `SIGKILL` recovery with zero module-layer inversions.

### Goals (6-Stage Phased Delivery)

1. **Stage 1A — Declarative Partitioning Catalog, DDL & MDL Foundation**: Introduce PG-compatible single-level partitioning (`RANGE`, `LIST`, `HASH`, `DEFAULT` partition, `ATTACH`/`DETACH PARTITION`, inherited constraints/cascading parent secondary indexes via `parent_index_id`/homogeneous mode families) using PG first-class child `TableCatalogEntry` records with tree-ready `parent_table_id` metadata and deadlock-free canonical `(MdlObjectDomain, schema, name)` closure MDL.
2. **Stage 1B — Partition Pruning, Parallel Partitioned Scans & DML Routing**: Implement static compile-time pruning, runtime dynamic pruning (for parameterized queries, `PreparedStatement`s, and join runtime filters), parallel multi-partition `PhysicalAppend` / partition-aware scan execution, `INSERT`/`COPY` tuple routing, cross-partition `UPDATE` row movement, and parent-level aggregated optimizer statistics.
3. **Stage 1C — Automatic `RANGE` Interval Partitioning & TTL Retention**: Add declarative `partition_interval` auto-creation (on-demand during `INSERT`/`COPY` plus background lookahead pre-creation for temporal keys), `topology_epoch` separation (so background partition additions/drops never abort concurrent `REPEATABLE READ`/`SERIALIZABLE` writers on untouched partitions), and temporal `retention` background O(1) partition drop via `ResourceScheduler` + `DeferredDropQueue`.
4. **Stage 2A — PAX Clustering Sort Key & `cf_sys` PAX Segment Ledger**: Add `columnar_order_by` clustering sort during PAX flush/compaction, introduce the `cf_sys` PAX Segment Ledger (`pax_seg:<artifact_id>:<segment_id>`), non-barrier `TxnPaxWriteBuffer` Group Commit coalescing for pure DML segment registrations, barrier `TxnDdlJournal::StagedPaxSegmentOp` for compaction/tiering retirements, orphan `.pax` crash-recovery sweeping, and MVCC-safe segment retirement GC — strictly preserving the 19-module compile firewall.
5. **Stage 2B — `tiered` Hot/Cold Storage Engine & Lightweight Patch Overlay**: Implement non-blocking `HOT -> COLD` partition sealing with `storage_id` generation swap + `DeferredDropQueue` `cf_data` reclamation, `RowCodec` 2-byte cold-tombstone sentinel (`[0x00, 0x00]`) in the fresh `S_patch` overlay slot for transparent late `INSERT`/`UPDATE`/`DELETE`, `TieredScanSession` cold-PAX + patch merging (full MVCC/RYOW/SSI), patch re-compaction, explicit `COLD -> HOT` thawing, and automatic temporal `columnar_tier_after` background tiering.
6. **Stage 2C — `append_only` (`USING pax`) Direct-to-PAX Storage Engine**: Implement PostgreSQL Table Access Method syntax `CREATE TABLE ... USING pax` (alias `columnar_mode = 'append_only'`) for both standalone and partitioned tables: bulk `COPY`/`INSERT` encodes directly into `fsync`'d `.pax` files registered atomically via non-barrier `ExecuteDmlGroupBatch` Group Commit (bypassing `cf_data`, `ChangeStream`, and solo DDL barriers), small `INSERT`s batch in a dedicated micro-batch staging slot (`S_stage`) whose background flush is transparent to concurrent `REPEATABLE READ`/`SERIALIZABLE` writers, background `L2_OLAP` segment compaction, and strict fail-fast enforcement of append-only constraints.

### Non-Goals (Explicitly Deferred)

- **Multi-level nested subpartitioning** (e.g., `RANGE` -> `HASH`): Deferred beyond Stage 1C. Catalog metadata (`parent_table_id`, `is_partitioned`, `partition_spec`, `partition_bound`) is structured as an arbitrary-depth tree so adding subpartitioning later requires zero on-disk schema migration.
- **Time-Series SQL surface, floating-point codecs, and Continuous Aggregates (Pillar 3)**: `time_bucket`, `time_bucket_gapfill`, `first`/`last`, ALP/Chimp/Delta-of-Delta PAX encodings, and `ChangeStream`-driven Continuous Aggregates are intentionally a separate follow-on project that builds directly on Pillars 1 & 2.
- **Expression partition keys** (e.g., `PARTITION BY RANGE (date_trunc('day', ts))`): Deferred; partition keys must reference base or `GENERATED ALWAYS AS (...) STORED` columns so MemComparable `KeyCodec` bounds and pruning stay exact and fast.
- **`ALTER TABLE ... MERGE / SPLIT PARTITION`**: Deferred; users can `DETACH`, reorganize, and `ATTACH`.
- **Full OLTP mutability on `append_only` (`USING pax`) tables**: `UPDATE`, `DELETE`, `PRIMARY KEY`, `UNIQUE`, `FOREIGN KEY`, and row-store secondary indexes (`B-Tree`, `GIN`) are explicitly rejected on `append_only` tables.
- **Row-rewriting `ALTER TABLE` over authoritative `.pax` segments**: O(1) metadata-only `ADD/DROP COLUMN` and read-only validation (`ADD CHECK`, `SET NOT NULL`) ARE supported on `COLD` and `APPEND_ONLY` tables, but destructive row-rewriting DDL (`ALTER COLUMN TYPE`, `ADD COLUMN` with volatile/`SERIAL`/`IDENTITY`/`GENERATED STORED` default, `ADD/DROP PRIMARY KEY`) is explicitly rejected (`0A000`) on `APPEND_ONLY` tables and on `TIERED` tables with any `COLD` partition (thaw `COLD` partitions to `HOT` first) — avoiding a separate transactional `.pax` file rewriter.
- **Pre-bind AST literal pruning inside `MetadataLockPlanner` for >64 partitions**: Deferred; Stage 1A/1B eagerly locks `{parent} U {all children}` in RockSQL's canonical `(MdlObjectDomain, schema, name)` order before `TxnManager::Begin()`.
- **Remote object-storage cold tiers (S3 / Iceberg / Parquet)**: All `.pax` segments remain local filesystem artifacts under `<data_dir>/columnar/r_<artifact_id>/`; the `PaxLedgerEntry` layout leaves room for a future `storage_uri` tag without breaking local format.
- **Global cross-partition `UNIQUE` indexes not containing the partition key**: Matching PostgreSQL, every `PRIMARY KEY` or `UNIQUE` constraint on a partitioned table MUST include all partition key columns.

### Anti-Goals (Hard Invariants)

1. **Zero Compile-Firewall Regressions** (`python3 scripts/check_layer_deps.py` MUST pass with 0 errors, 0 SCCs, and 0 new >2,500-LOC TU warnings):
   - `src/columnar/` MUST remain inside `rocksql_execution` and MUST NEVER be included by `src/storage/`, `src/txn/`, `src/catalog/`, `src/plan/`, `src/parser/`, `src/binder/`, or `src/optimizer/`.
   - All shared POD enums/ledger structs (`ColumnarStorageMode`, `PartitionStorageTier`, `StagedPaxSegmentOp`, `PaxLedgerEntry`) live in `src/common/base/` (`index_enums.hpp` or new `storage_enums.hpp`), `src/txn/`, and `src/catalog/` (`rocksql_storage`), while `.pax` binary I/O and encoding stay strictly inside `src/columnar/` (`rocksql_execution`).
   - `<rocksdb/...>`, `.pb.h`, `<pg_query.h>`, `<asio/...>`, `dynamic_cast`, and `thread_local` confinement rules remain strictly unchanged.
   - `sizeof(LogicalType)` MUST remain unchanged (24 bytes).
   - All Protobuf extensions in `catalog.proto` and `columnar.proto` MUST use strictly fresh tag numbers with backward-compatible proto3 defaults.
2. **Global Engine Lock Hierarchy DAG Integrity** (`docs/development/conventions.md`):
   - Never invert `L_MDL -> C_SNAP -> T_Q -> T_LEAD -> T_WAL -> T_PUB -> ...`.
   - All parent/child partition MDL sets MUST be acquired through `MetadataLockPlanner::AcquireClosureMdl` in RockSQL's existing canonical `(MdlObjectDomain, schema_name, object_name)` order (matching `src/server/metadata_lock_planner.cpp:357` — never a separate `table_id` order, preventing AB-BA deadlocks with joins, views, FKs, and DDL).
   - Background auto-partition, TTL drop, tier sealing, and micro-batch compaction workers MUST NEVER hold `Catalog` locks across disk I/O or `TxnManager::Commit`, and MUST run heavy I/O under `WorkloadTier::L2_OLAP` + `RootMemoryPool` accounting.
3. **Zero Silent Data Loss, Wrong Results, or MVCC/SSI Violations**:
   - `SIGKILL` at any point during partition creation, `HOT -> COLD` sealing, `COLD` patch mutation, `COLD -> HOT` thawing, `append_only` bulk `.pax` commit, or micro-batch staging flush MUST recover cleanly to the exact committed transactional state with zero lost committed rows and zero visible uncommitted rows.
   - Every query over a partitioned table (`replica`, `tiered`, or `append_only`) MUST preserve exact Snapshot Isolation (`REPEATABLE READ`), `SERIALIZABLE` SSI rw-antidependency detection, and same-transaction RYOW (including `SAVEPOINT` / `ROLLBACK TO SAVEPOINT`).
4. **100% Backward Compatibility**:
   - Existing `CREATE TABLE ... WITH (columnar_replica = on, ...)` and `ALTER TABLE ... SET/RESET (columnar_replica ...)` continue to work identically, normalizing to `ColumnarStorageMode::REPLICA`.
   - Existing pre-upgrade `cf_meta` tables without new tags deserialize cleanly as non-partitioned `ColumnarStorageMode::NONE` (or `REPLICA` if `columnar_replica` is present).

---

## 2. Architectural Approaches & Key Decisions

### Decision 1: Partitioning Catalog Model — PG First-Class Child Tables vs. Hidden Internal Chunks

- **Option A — PG First-Class Child `TableCatalogEntry` (`parent_table_id` + `PartitionSpec` + `PartitionBoundSpec`) [Selected]**:
  - A partitioned parent table is a logical `TableCatalogEntry` (`is_partitioned = true`, zero physical `cf_data`). Each partition is a normal `TableCatalogEntry` (`parent_table_id = parent.table_id`, own `table_id`, own `storage_id`, own `storage_history`, own `ColumnarStorageMode`/`PartitionStorageTier`, own `StatsManager` entry, and own `DeferredDropQueue` lifecycle).
  - **Why chosen**:
    1. Native compatibility with PG `CREATE TABLE child PARTITION OF parent`, `ALTER TABLE parent ATTACH/DETACH PARTITION child`, direct querying of child partitions, per-partition `ANALYZE`/`VACUUM`, and per-partition `ALTER TABLE child SET (columnar_tier = 'cold'|'hot')`.
    2. Zero structural rewrite of `ColumnarManager`, `SidecarCoordinator`, `StatsManager`, `DeferredDropQueue`, `TableScanSession`, or `LockManager` — every subsystem already keys cleanly by `table_id`.
    3. Tree-ready metadata (`is_partitioned` + `parent_table_id`) supports future multi-level subpartitioning without on-disk migration.
  - **Trade-offs accepted**: Catalog memory grows linearly with partition count (~few KB per partition; comfortable for hundreds to several thousand partitions on a single node).
- **Option B — Hidden Internal Chunk Array inside Parent `TableCatalogEntry` (Rejected)**:
  - Lower catalog footprint for 10,000+ micro-chunks, but incompatible with PG `ATTACH`/`DETACH` and independent child table DDL, and forces every sidecar, scan session, stats table, and lock target in the engine to migrate from `table_id` to `(table_id, chunk_id)`.

### Decision 2: Authoritative Columnar Persistence — `cf_sys` PAX Segment Ledger vs. Dual-WAL + 2PC vs. Row-Buffered Fake Append-Only

- **Option A — Unified `cf_sys` PAX Segment Ledger (RocksDB WAL as Metadata Ledger, PAX as Authoritative Data) [Selected]**:
  - Keep `src/columnar/` in `rocksql_execution` (zero compile-firewall inversion). Add a tiny metadata ledger in `cf_sys` (`pax_seg:<artifact_id>:<segment_id>`) persisted atomically inside `TxnManager`'s existing Group Commit `StorageWriteBatch` alongside `cf_sys["meta:last_commit_ts"]`.
  - Bulk `.pax` writers write and `fsync` immutable `.pax` files to `<data_dir>/columnar/r_<artifact_id>/seg_<id>.pax` *before* commit, then record a compact `StagedPaxSegmentOp` in a dedicated non-barrier **`TxnPaxWriteBuffer`** on `Transaction` (kept separate from `TxnDdlJournal` so pure DML `append_only` commits coalesce inside `ExecuteDmlGroupBatch` alongside concurrent OLTP commits instead of triggering solo `ExecuteBarrierDdlCommit` stalls!). Structural retirements/swaps (compaction, sealing, thawing, truncate) use `TxnDdlJournal` on the barrier path. On `COMMIT`, `TxnManager` stamps `commit_ts` and writes the ledger entry atomically into RocksDB WAL; on `ROLLBACK` or `SIGKILL`, unregistered orphan `.pax` files are unlinked immediately or swept on `Database::Open()`.
  - **Why chosen**:
    1. Free cross-table ACID transactions (a single SQL transaction can write both an OLTP row-store table and an `append_only` PAX table atomically inside the same coalesced DML Group Commit batch) with zero custom WAL, zero 2PC, and zero OLTP barrier stalls.
    2. True zero-double-write ingestion for bulk `append_only` (`COPY` / batch `INSERT` writes only ~100 bytes of segment metadata to RocksDB WAL regardless of batch size).
    3. Preserves the 19-module DAG strictly (`rocksql_storage` never includes `src/columnar/`).
  - **Trade-offs accepted**: Small single-row `INSERT`s into `append_only` tables cannot emit a `.pax` file per row and route through a lightweight micro-batch staging slot (Decision 4).
- **Option B — Push `src/columnar/` into `rocksql_storage` with Independent PAX WAL + Internal 2PC (Rejected)**:
  - Doubles recovery state-machine complexity, breaks clean module layering, and adds 2PC latency for negligible throughput gain over writing ~100-byte segment records to RocksDB WAL.
- **Option C — Route All `append_only` Writes Through `cf_data` First, Flush to PAX Asynchronously, Then Delete `cf_data` (Rejected)**:
  - Reuses existing row-store write path, but retains full RocksDB row-store double-write and compaction amplification, defeating the primary throughput purpose of `append_only`.

### Decision 3: Cold-Partition Mutability in `tiered` Mode — `storage_id` Swap + Lightweight `cf_data` Patch Overlay

- **Option A — `storage_id` Generation Swap + `cf_data` Patch Overlay with 2-Byte Cold-Tombstone Sentinel (TimescaleDB 2.11+ Semantics) [Selected]**:
  - When a `tiered` partition transitions `HOT -> COLD`:
    1. Background `L2_OLAP` worker builds sorted `.pax` segments from a committed snapshot `seal_ts` (non-blocking for concurrent DML).
    2. A brief `ACCESS_EXCLUSIVE` switchover transaction replays any `(seal_ts, switch_ts]` tail deltas from old `S_old` into a small tail `.pax` segment (or directly into the fresh patch slot), registers the `.pax` segments in the PAX Segment Ledger, sets `storage_tier = COLD`, swaps `storage_id` to a brand-new empty prefix `S_patch`, records `{S_old, switch_ts}` in `storage_history`, and enqueues `S_old` into `DeferredDropQueue` for O(1) `DeleteRangeUdt` once all older MVCC snapshots (`read_ts < switch_ts`) finish.
    3. Any subsequent late `INSERT`, `UPDATE`, or `DELETE` on the `COLD` partition writes ONLY to `S_patch` in `cf_data`. Deleting a row residing in cold `.pax` writes a 2-byte `RowCodec` cold-tombstone sentinel (`[0x00, 0x00]`) via normal `PutUdt(S_patch, logical_pk, {0x00, 0x00})` — completely collision-free with `RowCodec v2` (always `>= 4` bytes with `schema_version >= 1`).
    4. Scanning a `COLD` partition merges the immutable ledger `.pax` segments with the tiny `S_patch` overlay (at `read_ts`, including RYOW from `TxnWriteBuffer`). Once `S_patch` grows past configurable thresholds, background re-compaction folds `Cold PAX + S_patch` into fresh sorted `.pax` segments and swaps to a fresh empty `S_patch_2`.
  - **Why chosen**:
    1. Late-arriving out-of-order writes and occasional corrections never fail (avoiding Citus Columnar's biggest production pain point).
    2. Old MVCC snapshots reading `S_old` never block or fail during sealing (`effective_storage_id_for_read_ts(read_ts)` already routes them to `S_old`).
    3. `RowCodec` cold-tombstone sentinel reuses RocksDB UDT MVCC, `TxnWriteBuffer` savepoints/RYOW, `LockManager`, `SsiManager`, and `ON CONFLICT` identically without custom tombstone iterators.
  - **Trade-offs accepted**: `COLD` partitions disallow row-store secondary indexes (`B-Tree`/`GIN`) and sidecar indexes that rely on full `cf_data` point verification (validated at DDL/seal time; see Section 3.3). PK uniqueness on late `INSERT` into a `COLD` partition checks `S_patch` first and probes cold `.pax` PK bloom/sorted index on miss.
- **Option B — Strictly Read-Only Cold Partitions (Citus Columnar) (Rejected)**:
  - Breaks any time-series or archival workload that receives late-arriving rows or GDPR deletion corrections without manual thaw/re-freeze workflows.
- **Option C — Synchronous Full Decompress-on-Write (Rejected)**:
  - One stray late row would stall an OLTP transaction for seconds while decompressing a multi-GB cold partition back into `cf_data`.

### Decision 4: `append_only` (`USING pax`) Small-Write Handling — Direct-to-PAX Bulk Path + Micro-Batch Staging Slot

- **Selected**:
  - **Bulk fast path** (`COPY FROM`, `INSERT ... SELECT`, or multi-row `INSERT` with `rows >= pax_direct_write_min_rows`, default `4,096`, or payload `>= 1 MiB`): `PhysicalInsert` / `CopyExecutor` encodes rows directly into one or more sorted `.pax` segments in `<data_dir>/columnar/r_<artifact_id>/` (with `_commit_ts` stamped cleanly as a constant single-value `commit_ts` resolved via the segment's ledger `created_commit_ts` — see Section 4.3!), `fsync`s them, and attaches `StagedPaxSegmentOp` to `txn->pax_write_buffer()` (coalescing into `ExecuteDmlGroupBatch`). Zero bytes written to `cf_data`.
  - **Small-write staging path** (`rows < pax_direct_write_min_rows`): rows write into the table's dedicated `S_stage` prefix in `cf_data` (reusing normal RocksDB UDT MVCC & RYOW with zero small-file fragmentation). When `S_stage` reaches `pax_staging_flush_rows` (default `16,384`) or `pax_staging_flush_bytes` (default `8 MiB`) or age `pax_staging_flush_interval_ms` (default `5,000 ms`), a background `L1_INTERACTIVE`/`L2_OLAP` worker flushes `S_stage` into a compacted `.pax` segment, registers it in the PAX Segment Ledger, swaps to a fresh `S_stage_2` while bumping ONLY `storage_gen_epoch` (NOT `schema_epoch`), and enqueues `S_stage` into `DeferredDropQueue`. Concurrent `REPEATABLE READ`/`SERIALIZABLE` writers resolve the latest active `S_stage` prefix at write time under `ROW_EXCLUSIVE` MDL (safe because `append_only` has zero `UPDATE`/`DELETE`/uniqueness conflicts), so the 5-second background flusher **never** aborts concurrent snapshot-isolated writers with `40001`!
  - **Why chosen**: Gives bulk loads true zero-double-write columnar throughput while keeping interactive single-row `INSERT`s fast, ACID-safe, transparent to concurrent snapshot-isolated transactions, and free of tiny-segment fragmentation.

### Decision 5: Declarative SQL DDL Surface — Unified `WITH (columnar_mode = ...)` + PG-Native `USING pax`

- **Selected**: Pure PostgreSQL grammar parsed natively by `libpg-query` with zero custom lexer extensions:
  - Standard `PARTITION BY RANGE | LIST | HASH (...)`, `CREATE TABLE child PARTITION OF parent FOR VALUES ... | DEFAULT`, `ALTER TABLE parent ATTACH | DETACH PARTITION child`.
  - Unified `WITH (columnar_mode = 'none' | 'replica' | 'tiered' | 'append_only', ...)` storage parameters plus PG-native `CREATE TABLE ... USING pax` (canonical syntax for `append_only`) and full backward compatibility for `WITH (columnar_replica = on)`.
  - Built-in declarative `partition_interval`, `retention`, `columnar_tier_after`, `columnar_hot_replica`, and `columnar_order_by` inside `WITH (...)` and `ALTER TABLE ... SET/RESET (...)`, plus per-partition manual `ALTER TABLE child SET (columnar_tier = 'cold' | 'hot')`.
- **Rejected**: TimescaleDB-style imperative `SELECT add_tiering_policy(...)` functions as primary interface (fragments schema definition from lifecycle policy and complicates DDL export).

---

## 3. SQL DDL, Semantics & Capability Matrix

### 3.1 Declarative Partitioning DDL

```sql
-- 1. General-purpose RANGE / LIST / HASH partitioned tables
CREATE TABLE sales (
  tenant_id INT NOT NULL,
  sale_ts TIMESTAMPTZ NOT NULL,
  order_id BIGINT NOT NULL,
  amount NUMERIC(12, 2),
  PRIMARY KEY (sale_ts, order_id)
) PARTITION BY RANGE (sale_ts);

CREATE TABLE sales_2026_12 PARTITION OF sales
  FOR VALUES FROM ('2026-12-01 00:00:00+00') TO ('2027-01-01 00:00:00+00');

CREATE TABLE sales_default PARTITION OF sales DEFAULT;

-- LIST partitioning
CREATE TABLE regional_orders (
  region TEXT NOT NULL,
  order_id BIGINT NOT NULL,
  total NUMERIC(12, 2),
  PRIMARY KEY (region, order_id)
) PARTITION BY LIST (region);

CREATE TABLE regional_orders_us PARTITION OF regional_orders FOR VALUES IN ('us-east', 'us-west');

-- HASH partitioning (uses deterministic xxHash64 over canonical Type-normalized MemComparable key)
CREATE TABLE sessions (
  user_id BIGINT NOT NULL,
  session_id UUID NOT NULL,
  PRIMARY KEY (user_id, session_id)
) PARTITION BY HASH (user_id);

CREATE TABLE sessions_p0 PARTITION OF sessions FOR VALUES WITH (MODULUS 4, REMAINDER 0);

-- Attach / Detach existing standalone table (validates schema & partition bound satisfaction)
ALTER TABLE sales ATTACH PARTITION sales_2026_11
  FOR VALUES FROM ('2026-11-01 00:00:00+00') TO ('2026-12-01 00:00:00+00');

ALTER TABLE sales DETACH PARTITION sales_2026_11;
```

### 3.2 Three-Mode Columnar Storage & Auto-Lifecycle DDL

```sql
-- Mode 1: `replica` (existing HTAP mode; `columnar_replica = on` remains an exact alias)
CREATE TABLE users (
  id BIGINT PRIMARY KEY,
  created_at TIMESTAMPTZ NOT NULL,
  email TEXT
) WITH (
  columnar_mode = 'replica',           -- equivalent to `columnar_replica = on`
  columnar_order_by = 'created_at, id',
  columnar_compression = 'zstd',
  columnar_row_group_rows = 65536
);

-- Mode 2: `tiered` — automatic time-based hot/cold tiering + auto-partition + TTL
CREATE TABLE metrics (
  device_id INT NOT NULL,
  ts TIMESTAMPTZ NOT NULL,
  val DOUBLE PRECISION,
  PRIMARY KEY (device_id, ts)
) PARTITION BY RANGE (ts)
WITH (
  partition_interval = '1 day',        -- auto-create RANGE partitions on demand & lookahead
  retention = '90 days',               -- auto-drop expired partitions via DeferredDropQueue
  columnar_mode = 'tiered',            -- hot in RocksDB, cold sealed to pure PAX + patch slot
  columnar_tier_after = '7 days',      -- auto-seal partitions whose upper bound < now() - 7 days
  columnar_hot_replica = off,          -- default off (zero hot double-write); optional `on`
  columnar_order_by = 'device_id, ts', -- sort clustering applied when sealing cold PAX
  columnar_compression = 'zstd'
);

-- Mode 2 (manual): `tiered` on LIST / HASH / manual RANGE partitions
CREATE TABLE orders (
  region TEXT NOT NULL,
  order_id BIGINT NOT NULL,
  amount NUMERIC(12, 2),
  PRIMARY KEY (region, order_id)
) PARTITION BY LIST (region)
WITH (columnar_mode = 'tiered', columnar_order_by = 'order_id');

ALTER TABLE orders_archive SET (columnar_tier = 'cold');  -- seal to pure PAX + reclaim cf_data
ALTER TABLE orders_archive SET (columnar_tier = 'hot');   -- thaw back to row store

-- Mode 3: `append_only` — PG Table AM `USING pax` (standalone or partitioned)
CREATE TABLE events (
  ts TIMESTAMPTZ NOT NULL,
  user_id BIGINT,
  payload JSONB
) USING pax
PARTITION BY RANGE (ts)
WITH (
  partition_interval = '1 day',
  retention = '30 days',
  columnar_order_by = 'user_id, ts',
  columnar_compression = 'zstd'
);

-- Equivalent `WITH` alias on standalone table:
CREATE TABLE audit_logs (ts TIMESTAMPTZ, msg TEXT) WITH (columnar_mode = 'append_only');
```

### 3.3 Storage Parameter Validation Matrix

| Parameter | Accepted Values | Default | Valid Targets | Conflict / Error Rules (`SQLSTATE`) |
|---|---|---|---|---|
| `USING pax` / `USING heap` | `pax`, `heap` (case-insensitive) | `heap` | Standalone, partitioned parent, or child partition | `USING pax` normalizes to `columnar_mode = 'append_only'`. Conflict with `columnar_mode = 'replica'/'tiered'` or `columnar_replica = on` -> `22023`. Unknown AM -> `42704` (`UNDEFINED_OBJECT`). |
| `columnar_mode` | `'none'`, `'replica'`, `'tiered'`, `'append_only'` | `'none'` | Any table (`'tiered'` requires partitioned parent or child of a `tiered` parent) | `'tiered'` on non-partitioned table -> `22023`. Changing existing table to/from `'append_only'` via `ALTER TABLE` -> `0A000` (`FEATURE_NOT_SUPPORTED`). |
| `columnar_replica` | Boolean (`on`/`off`) | `off` | Standalone, parent, or child | Legacy alias: `on` == `columnar_mode = 'replica'`, `off` == `columnar_mode = 'none'`. Conflict with explicit `columnar_mode` -> `22023`. |
| `columnar_order_by` | Comma-separated column list with optional `ASC`/`DESC` (e.g. `'device_id, ts DESC'`) | empty (PK/insertion order) | Tables with `columnar_mode != 'none'` | Unknown column -> `42703`. Non-orderable type (e.g. `GEOMETRY`, `VECTOR`, `JSONB`) -> `22023`. Setting when `columnar_mode = 'none'` -> `22023`. |
| `columnar_compression` | `'zstd'`, `'lz4'`, `'none'` | `'zstd'` | Tables with `columnar_mode != 'none'` | Unchanged validation (`22023` if `columnar_mode = 'none'`). |
| `columnar_row_group_rows` | Integer in `[1024, 1048576]` | `65536` | Tables with `columnar_mode != 'none'` | Unchanged validation (`22023` if `columnar_mode = 'none'`). |
| `columnar_tier_after` | Positive PG `INTERVAL` literal (temporal keys ONLY: `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`) | unset (manual tiering only) | Single-column temporal `RANGE` partitioned parent with `columnar_mode = 'tiered'` | Non-RANGE, multi-column RANGE, integer/non-temporal key, or `columnar_mode != 'tiered'` -> `22023`. |
| `columnar_hot_replica` | Boolean (`on`/`off`) | `off` | `tiered` parent or `HOT` child | Setting when `columnar_mode != 'tiered'` -> `22023`. |
| `columnar_tier` | `'hot'`, `'cold'` | `'hot'` | Child partition of a `tiered` parent (`ALTER TABLE child SET (...)` only) | On parent or non-`tiered` table -> `22023`. Inside explicit `BEGIN ... COMMIT` txn -> `25001` (`ACTIVE_SQL_TRANSACTION`, matching online columnar backfill rule). |
| `partition_interval` | Positive `INTERVAL` (temporal key: on-demand + lookahead) or positive `INT8` (integer `INT4`/`INT8` key: on-demand only) | unset (manual partitioning) | Single-column `RANGE` partitioned parent with NO `DEFAULT` partition | Non-RANGE, multi-column RANGE, unsupported key type, or parent has a `DEFAULT` partition -> `22023`. Creating a `DEFAULT` partition while `partition_interval` is set -> `22023`. |
| `retention` | Positive PG `INTERVAL` literal (temporal keys ONLY: `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`) | unset | Single-column temporal `RANGE` partitioned parent | Non-RANGE, multi-column RANGE, or non-temporal key -> `22023`. Must be `>= columnar_tier_after` if both set (else `22023`). |

### 3.4 Mode Capability & Constraint Matrix

| Capability | `none` (Row Store) | `replica` | `tiered` (`HOT` Partition) | `tiered` (`COLD` Partition) | `append_only` (`USING pax`) |
|---|---|---|---|---|---|
| Authoritative truth | `cf_data` | `cf_data` | `cf_data` | PAX Segment Ledger + `S_patch` (`cf_data`) | PAX Segment Ledger + `S_stage` (`cf_data`) |
| `INSERT` / `COPY FROM` | Full | Full | Full | Full (routes to `S_patch`) | Full (bulk direct `.pax`; small -> `S_stage`) |
| `UPDATE` / `DELETE` | Full | Full | Full | Full (writes row / `[0x00, 0x00]` sentinel to `S_patch`) | **Rejected** (`0A000`) |
| `TRUNCATE` / `DROP` | O(1) | O(1) | O(1) | O(1) | O(1) |
| `PRIMARY KEY` | Full | Full | Full (must include partition key) | Full (enforced via `S_patch` + cold `.pax` `kSystemPkColId` Bloom/ZoneMap probe) | **Rejected** (`0A000`) |
| Non-PK `UNIQUE` constraints | Full | Full | **Disallowed** (`0A000`) | **Disallowed** (`0A000`) | **Rejected** (`0A000`) |
| `FOREIGN KEY` | Full | Full | Full (outgoing; incoming FK onto partitioned table deferred) | Outgoing FK enforced on `S_patch` writes | **Rejected** (`0A000`) |
| `CHECK` / `NOT NULL` / `DEFAULT` / `GENERATED STORED` | Full | Full | Full | Full | Full (evaluated prior to `.pax` encode) |
| `ALTER TABLE` (O(1) `ADD`/`DROP COLUMN`, `ADD CHECK`, `SET NOT NULL`) | Full | Full | Full | Full (`RowVersionLayout` evolution + `ColumnarScanSession` validation) | Full (`RowVersionLayout` evolution + `ColumnarScanSession` validation) |
| `ALTER TABLE` (row-rewriting: `ALTER TYPE`, volatile/`SERIAL`/`IDENTITY`/`GENERATED` `ADD COLUMN`, `ADD/DROP PK`) | Full | Full | Full (if all sibling partitions are `HOT`) | **Rejected** (`0A000`; thaw `COLD` partitions to `HOT` first) | **Rejected** (`0A000`) |
| `B-Tree` / `GIN` secondary indexes | Full | Full | **Disallowed** (`0A000`) | **Disallowed** (`0A000`) | **Rejected** (`0A000`) |
| Sidecar Indexes (`HNSW`/`BM25`/`Trigram`/`Graph`/`Spatial`) | Full | Full | **Disallowed** (`0A000`) | **Disallowed** (`0A000`) | **Rejected** (`0A000`) |
| `TOAST` (`cf_blob`) | Full | Full | Full | Cold `.pax` stores inline detoasted varlen values directly in PAX Mini-Blocks (compressed with ZSTD/LZ4); `S_patch` may use `cf_blob` | Direct inline varlen in PAX Mini-Blocks (no `cf_blob`) |
| `MVCC` / `RYOW` / `SAVEPOINT` / `SSI` | Full | Full | Full | Full | Full (Snapshot Isolation + RYOW + table-level SSI) |

> **Strict Homogeneous Mode-Family & Index Invariant**:
> 1. **Index / Non-PK `UNIQUE` rule on `tiered`**: On any table with `columnar_mode = 'tiered'` (both `HOT` and `COLD` partitions), `PRIMARY KEY` is fully enforced via `S_patch` + cold `.pax` `kSystemPkColId` probing, whereas non-PK `UNIQUE` constraints, user-created `B-Tree`/`GIN` indexes, and sidecar indexes (`HNSW`/`BM25`/`Trigram`/`Graph`/`Spatial`) are uniformly disallowed (`0A000`). Enabling `tiered` on a table that already has secondary indexes or non-PK `UNIQUE` constraints fails fast with `0A000`.
> 2. **Homogeneous Mode Families across Parent & Children**:
>    - `NONE` / `REPLICA` parent -> children may be `NONE` or `REPLICA` (cannot mix `TIERED` or `APPEND_ONLY` children).
>    - `TIERED` parent -> all children are `TIERED` (`HOT` or `COLD`). `ATTACH PARTITION` of a standalone `NONE` (heap) table (with zero secondary/sidecar indexes and zero non-PK `UNIQUE` constraints) automatically converts it to `TIERED` (`HOT`); attaching a `REPLICA` table adopts `TIERED (HOT, hot_replica = on)` if `hot_replica = on` on the parent (else retires its replica on attach); attaching an `APPEND_ONLY` table rejects with `0A000`.
>    - `APPEND_ONLY` parent -> all children MUST be `APPEND_ONLY` (`ATTACH PARTITION` of a non-`APPEND_ONLY` table rejects with `0A000`).
>    - `ALTER TABLE parent SET (columnar_mode = 'none' | 'replica')` on a `TIERED` parent rejects with `0A000` while any child partition is `COLD` (must thaw all `COLD` children to `HOT` first).

---

## 4. Shared Cross-Stage Contracts (Locked Up Front)

### 4.1 Catalog C++ Types & `catalog.proto` Extensions

All new Protobuf fields strictly append fresh tag numbers so pre-existing databases load with zero migration.

#### 4.1.1 New Shared Enums (`src/common/base/index_enums.hpp`)
```cpp
enum class ColumnarStorageMode : uint8_t {
  NONE = 0,         // Pure RocksDB row store
  REPLICA = 1,      // RocksDB authoritative + async PAX replica (existing behavior)
  TIERED = 2,       // Partitioned hot/cold lifecycle (RocksDB hot -> pure PAX + patch cold)
  APPEND_ONLY = 3,  // Pure PAX authoritative storage (`USING pax`)
};

enum class PartitionStorageTier : uint8_t {
  HOT = 0,      // Authoritative in `cf_data` (optional async replica if `hot_replica`)
  SEALING = 1,  // Transitional state during online `HOT -> COLD` prebuild
  COLD = 2,     // Authoritative in PAX Segment Ledger + lightweight `S_patch` in `cf_data`
  THAWING = 3,  // Transitional state during `COLD -> HOT` decompression
};

enum class PartitionStrategy : uint8_t {
  NONE = 0,
  RANGE = 1,
  LIST = 2,
  HASH = 3,
};
```

#### 4.1.2 `catalog.proto` Schema Additions

1. **`ColumnarReplicaSpecPb` (existing tags `1..5`; fresh tags `6..9`)**:
   ```protobuf
   message ColumnarReplicaSpecPb {
     // Existing tags 1..5 unchanged:
     //   1: replica_id, 2: state, 3: row_group_target_rows,
     //   4: compression, 5: auto_managed
     repeated uint32 order_by_col_ids = 6;   // Persistent `ColumnDef::col_id`s
     repeated bool order_by_desc = 7;        // Parallel to `order_by_col_ids`
     bool hot_replica = 8;                   // For `TIERED`: keep async PAX replica while HOT
   }
   ```
2. **Partitioning & Lifecycle Messages (new messages in `catalog.proto`)**:
   ```protobuf
   enum ColumnarStorageModePb {
     COLUMNAR_MODE_NONE = 0;
     COLUMNAR_MODE_REPLICA = 1;
     COLUMNAR_MODE_TIERED = 2;
     COLUMNAR_MODE_APPEND_ONLY = 3;
   }

   enum PartitionStorageTierPb {
     PARTITION_TIER_HOT = 0;
     PARTITION_TIER_SEALING = 1;
     PARTITION_TIER_COLD = 2;
     PARTITION_TIER_THAWING = 3;
   }

   enum PartitionStrategyPb {
     PARTITION_STRATEGY_NONE = 0;
     PARTITION_STRATEGY_RANGE = 1;
     PARTITION_STRATEGY_LIST = 2;
     PARTITION_STRATEGY_HASH = 3;
   }

   enum PartitionBoundKindPb {
     BOUND_VALUE = 0;
     BOUND_MINVALUE = 1;
     BOUND_MAXVALUE = 2;
   }

   message PartitionBoundDatumPb {
     PartitionBoundKindPb kind = 1;
     bytes encoded_asc_key = 2;  // Canonical `KeyCodec::EncodeValueAsc` bytes when `BOUND_VALUE`
     StatValuePb typed_value = 3; // Typed value for SQL rendering / interval arithmetic
   }

   message PartitionSpecPb {
     PartitionStrategyPb strategy = 1;
     repeated uint32 key_col_ids = 2;  // Persistent `ColumnDef::col_id`s (1..N for RANGE/HASH, 1 for LIST)
   }

   message PartitionBoundSpecPb {
     bool is_default = 1;
     // RANGE: lower_bounds (inclusive) and upper_bounds (exclusive), len == key_col_ids.size()
     repeated PartitionBoundDatumPb range_lower = 2;
     repeated PartitionBoundDatumPb range_upper = 3;
     // LIST: sorted ascending unique `encoded_asc_key` values + `has_null`
     repeated PartitionBoundDatumPb list_values = 4;
     bool list_has_null = 5;
     // HASH: `modulus > 0`, `0 <= remainder < modulus`
     uint32 hash_modulus = 6;
     uint32 hash_remainder = 7;
   }

   message PartitionIntervalValuePb {
     bool is_set = 1;
     bool is_time_interval = 2;  // true -> PG Interval (months, days, usecs); false -> int64_step
     int32 months = 3;
     int32 days = 4;
     int64 usecs = 5;
     int64 int64_step = 6;
   }

   message PartitionLifecyclePolicyPb {
     PartitionIntervalValuePb partition_interval = 1;
     PartitionIntervalValuePb retention = 2;
     PartitionIntervalValuePb tier_after = 3;
     uint32 auto_create_lookahead = 4;  // Default 2 future partitions pre-created
   }
   ```
3. **`IndexCatalogEntryPb` (existing tags `1..19`; fresh tag `20`)**:
   ```protobuf
   message IndexCatalogEntryPb {
     // Existing tags 1..19 unchanged
     uint32 parent_index_id = 20;  // Non-zero on child partition indexes cloned/linked from a parent index
   }
   ```
4. **`TableCatalogEntryPb` (existing tags `1..22`, reserved `18`; fresh tags `23..31`)**:
   ```protobuf
   message TableCatalogEntryPb {
     // Existing tags 1..22 unchanged (18 reserved)
     bool is_partitioned = 23;
     uint32 parent_table_id = 24;                    // 0 for standalone / root parent
     PartitionSpecPb partition_spec = 25;            // Set when `is_partitioned == true`
     PartitionBoundSpecPb partition_bound = 26;      // Set when `parent_table_id != 0`
     PartitionLifecyclePolicyPb partition_policy = 27; // Set on partitioned parents
     ColumnarStorageModePb columnar_mode = 28;       // Legacy compat: if 0 && has columnar_replica -> REPLICA
     PartitionStorageTierPb storage_tier = 29;       // Valid when `columnar_mode == TIERED`
     uint64 pax_ledger_artifact_id = 30;             // Owning `r_<id>` dir for `TIERED`/`APPEND_ONLY`
     bool auto_created_partition = 31;               // True for auto-interval partitions
   }
   ```
5. **Catalog Snapshot Derived Indexing & 4-Epoch Invalidation (`TableEpochState`)**:
   - `CatalogSnapshot` adds `ankerl::unordered_dense::map<uint32_t, std::vector<uint32_t>> partitions_by_parent_id` built deterministically when publishing every `CatalogSnapshot`:
     - For `RANGE` parents: sorted ascending by MemComparable `range_lower` (with `DEFAULT` partition, if any, tracked separately as `default_partition_id` in `PartitionDirectory`) enabling **$O(\log P)$ binary-search routing and pruning**.
     - For `LIST` parents: flat value-to-`child_table_id` hash map (`encoded_asc_key -> table_id`) + `null_partition_id` + `default_partition_id`, enabling **$O(1)$ routing and pruning**.
     - For `HASH` parents: `hash_modulus`-indexed lookup table (validating consistent remainder coverage) enabling **$O(1)$ routing and pruning** via deterministic `xxHash64` over `KeyCodec::EncodeValueAsc` bytes of the partition key columns (with fixed seed `0x5253514C50415254ULL` `"RSQLPART"` so hash partition routing is 100% platform/version-stable).
   - **Epoch Separation (Preventing Spurious `40001` Aborts on Background Maintenance)**:
     Extend `TableEpochPair` (`schema_epoch`, `replica_epoch`) with two additional monotonic counters: `topology_epoch` and `storage_gen_epoch`:
     - **`replica_epoch` only**: Pure online reloption updates (`partition_policy`, `columnar_compression`, `columnar_row_group_rows`, `columnar_order_by`, `columnar_hot_replica`) — zero `PlanCacheManager` invalidation for unrelated scans and zero `CheckTableWriteCompatible` aborts.
     - **`topology_epoch` (on parent)**: Partition list changes (`CREATE/DROP/ATTACH/DETACH PARTITION`, auto-interval creation, TTL retention drop) — invalidates `PlanCacheManager` cached plans referencing the parent, **WITHOUT** bumping parent `schema_epoch`, so concurrent `REPEATABLE READ`/`SERIALIZABLE` transactions writing to untouched sibling partitions are **never** aborted with `40001`!
     - **`storage_gen_epoch` (on `APPEND_ONLY` table/partition)**: Background `S_stage` micro-batch flush swaps `S_stage -> S_stage_2` and bumps ONLY `storage_gen_epoch` (NOT `schema_epoch`), keeping 5-second background flushes completely transparent to concurrent `REPEATABLE READ`/`SERIALIZABLE` writers (see Section 5 Stage 2C).
     - **`schema_epoch`**: Schema-altering DDL (`ADD/DROP COLUMN`, `TRUNCATE`, `CREATE/DROP INDEX`), `columnar_mode` changes, and low-frequency `TIERED` `HOT <-> COLD` transitions or `COLD` patch re-compaction (`storage_id` swap on a mutable `tiered` child) — invalidates `PlanCacheManager` and triggers standard `CheckTableWriteCompatible` `40001` protection for pre-switchover snapshot-isolated writers targeting that specific child partition.

### 4.2 `cf_sys` PAX Segment Ledger & Transactional Commit Contract

To make `.pax` segments authoritative in `TIERED` (`COLD`) and `APPEND_ONLY` modes **without** moving `src/columnar/` into `rocksql_storage` or writing a second WAL:

#### 4.2.1 `cf_sys` Key Layout & Protobuf Entry (`catalog.proto`)
- **Key**: `"pax_seg:" + 10-digit zero-padded artifact_id + ":" + 20-digit zero-padded segment_id`
  - Prefix scan `"pax_seg:<artifact_id>:"` retrieves the exact authoritative segment manifest for one table/partition in deterministic `segment_id` order.
- **Allocator**: `"seq:next_pax_segment_id"` (managed by `SequenceManager` in monotonic chunks of 64, identical to `seq:next_table_id`).
- **Value (`PaxLedgerEntryPb` in `catalog.proto`)**:
  ```protobuf
  message PaxLedgerEntryPb {
    uint64 artifact_id = 1;
    uint64 segment_id = 2;
    uint32 table_id = 3;
    uint32 storage_id = 4;             // Active generation when created
    string pax_filename = 5;           // e.g. "seg_00000000000000000042.pax"
    uint64 row_count = 6;
    uint64 file_size_bytes = 7;
    uint64 created_commit_ts = 8;      // Stamped at TxnManager COMMIT (0 if pending)
    uint64 retired_commit_ts = 9;      // 0 = active; >0 = retired by compaction/thaw/truncate
    bool is_sorted = 10;
    bytes min_order_key = 11;          // Capped 128B MemComparable min key on first order_by col
    bytes max_order_key = 12;          // Capped 128B MemComparable max key on first order_by col
    uint32 schema_version = 13;        // Schema version at segment write time
  }
  ```

#### 4.2.2 Transactional Staging: Non-Barrier `TxnPaxWriteBuffer` vs. Barrier `TxnDdlJournal`
To keep high-concurrency bulk `append_only` writes coalescing inside `TxnManager::ExecuteDmlGroupBatch()` (never forcing `req.is_barrier = true` -> `ExecuteBarrierDdlCommit()` in `src/txn/txn_manager.cpp:490,524,534`!), segment staging is cleanly split by commit path using the same plain-POD struct (100% free of `src/catalog/` and `src/columnar/` dependencies):
```cpp
enum class PaxLedgerOpKind : uint8_t {
  REGISTER_SEGMENT = 0,  // Publish a pre-written, fsync'd .pax file at COMMIT
  RETIRE_SEGMENT = 1,    // Mark an existing ledger segment retired at COMMIT
};

struct StagedPaxSegmentOp {
  PaxLedgerOpKind op = PaxLedgerOpKind::REGISTER_SEGMENT;
  uint64_t artifact_id = 0;
  uint64_t segment_id = 0;
  uint32_t table_id = 0;
  uint32_t storage_id = 0;
  std::string pax_filename;
  uint64_t row_count = 0;
  uint64_t file_size_bytes = 0;
  bool is_sorted = false;
  std::string min_order_key;
  std::string max_order_key;
  uint32_t schema_version = 1;
};
```
- **Path 1 — Non-Barrier Coalesced DML Group Commit (`Transaction::pax_write_buffer()`, `src/txn/txn.hpp`)**:
  - Used exclusively by pure DML bulk `append_only` `INSERT`/`COPY` (`REGISTER_SEGMENT` only).
  - Does **NOT** set `has_ddl = true` (`has_ddl` stays `txn->HasMetaWrites() || !txn->ddl_journal_.Empty()`).
  - Inside `TxnManager::ExecuteDmlGroupBatch()`, Stage 1 invokes a lightweight registered `StagePaxLedgerOpsCallback(txn, commit_ts, &group_batch)` that encodes each `REGISTER_SEGMENT` into `cf_sys["pax_seg:<artifact_id>:<segment_id>"]` with `created_commit_ts = commit_ts` inside the shared Group Commit `StorageWriteBatch` (zero `CatalogSnapshot` copy, zero OLTP drain!).
  - Strictly after `ReleaseOrHandoffLeader()` (post-WAL sync), `TxnManager` invokes `PublishPaxLedgerOpsCallback(ops, commit_ts)` to insert the committed entries into `PaxSegmentLedger`'s in-memory cache (`sharded/striped shared_mutex`, strict leaf below `publish_mu_`).
  - **SSI Interaction**: Pure `append_only` `REGISTER_SEGMENT` records a table-level write touch for `table_id` inside `SsiManager` so concurrent `SERIALIZABLE` scans on that table still detect phantom inserts accurately.
- **Path 2 — Barrier DDL / Compaction Path (`TxnDdlJournal::pax_segment_ops()`, `src/txn/txn_ddl_journal.hpp`)**:
  - Used for structural lifecycle operations that pair `REGISTER_SEGMENT` + `RETIRE_SEGMENT` + `cf_meta` updates (`HOT -> COLD` sealing, `COLD` patch re-compaction, `COLD -> HOT` thawing, `S_stage` flush, and `L2_OLAP` segment compaction).
  - Staged atomically inside `CatalogStore::ValidateStageAndCommitDdl()` alongside `cf_meta` and `DeferredDropQueue`, then published into `PaxSegmentLedger` post-commit.
- **Savepoint, Rollback & RYOW Semantics (Unified Across Both Paths)**:
  - Both `TxnPaxWriteBuffer` and `TxnDdlJournal` track savepoint watermarks (`pax_segment_ops_len`).
  - On `ROLLBACK TO SAVEPOINT` or full `ROLLBACK`: unwound `REGISTER_SEGMENT` entries are appended to a per-txn orphan-unlink list executed immediately post-abort via an injected cleanup callback (and swept on `Database::Open()` after `SIGKILL`).
  - **RYOW inside the same transaction**: `ColumnarScanSession` inspects `txn->pax_write_buffer()` (and `txn->ddl_journal().pax_segment_ops()`) and includes active uncommitted `REGISTER_SEGMENT` files (treating them as visible to this txn) alongside committed ledger entries.
- **Cross-Table ACID Guarantee**: Because both Path 1 and Path 2 write `cf_sys["pax_seg:..."]` into the SAME RocksDB `StorageWriteBatch` as `cf_data` / `cf_meta` / `cf_sys["meta:last_commit_ts"]` under a single WAL sync, **cross-table transactions spanning OLTP row-store tables and `append_only`/`tiered` PAX tables are 100% atomic and durable with zero 2PC**.
- **MVCC Visibility Rule for Ledger Segments**:
  A ledger segment `seg` is visible to a transaction at `read_ts` iff:
  ```cpp
  seg.created_commit_ts <= read_ts &&
  (seg.retired_commit_ts == 0 || seg.retired_commit_ts > read_ts)
  ```
- **Crash Recovery (`SIGKILL`)**:
  1. On `Database::Open()`, `Catalog` loads `cf_sys["pax_seg:*"]` into an in-memory `PaxSegmentLedger` cache (`artifact_id -> sorted vector<PaxLedgerEntry>`).
  2. `ColumnarManager::RecoverOnOpen()` scans every `<data_dir>/columnar/r_<artifact_id>/` belonging to a `TIERED` or `APPEND_ONLY` table:
     - Any `.tmp*` file or `.pax` file NOT present in `PaxSegmentLedger` is an uncommitted/rolled-back orphan and is unlinked immediately.
     - Every committed `PaxLedgerEntry` MUST exist on disk and pass `"RSPX"` magic + `footer_xxh3` verification (fail-closed corruption error if a committed authoritative `.pax` file is missing or corrupt — never silently drop committed data!).
     - Any `PaxLedgerEntry` with `retired_commit_ts > 0` (since no pre-crash snapshots survive restart) is immediately unlinked and deleted from `cf_sys`.

### 4.3 `columnar.proto` & `.pax` Segment Extensions

1. **`PaxSegmentFooterPb` (existing tags `1..9`; fresh tags `10..13`)**:
   ```protobuf
   message PaxSegmentFooterPb {
     // Existing tags 1..9 unchanged
     repeated uint32 order_by_col_ids = 10;
     repeated bool order_by_desc = 11;
     bool is_sorted = 12;
     bool uses_ledger_commit_ts = 13;  // True for `APPEND_ONLY` direct-write segments
   }
   ```
2. **Deferred `commit_ts` for `append_only` Direct-Write Segments**:
   - Notice a subtle invariant: when `PhysicalInsert` / `CopyExecutor` writes a direct `.pax` file *before* `TxnManager::Commit()`, the final `commit_ts` has not been assigned yet!
   - Setting `uses_ledger_commit_ts = true` in the `.pax` footer solves this cleanly:
     - During pre-commit encoding, `kSystemCommitTsColId` is omitted (0 bytes on disk!).
     - At `COMMIT`, `TxnManager` stamps `PaxLedgerEntry::created_commit_ts = effective_commit_ts` in `cf_sys`.
     - At read time, segment-level visibility (`seg.created_commit_ts <= read_ts`) decides visibility of all rows in that `.pax` segment in O(1) — zero per-row `_commit_ts` decoding overhead!
     - When `L2_OLAP` background compaction merges multiple `append_only` segments with different `created_commit_ts`, the compacted segment sets `uses_ledger_commit_ts = false` and materializes `kSystemCommitTsColId` (compressed via `RLE` — only 1 run per merged input batch!) if any active snapshot requires per-row `commit_ts` differentiation, OR sets `uses_ledger_commit_ts = true` with `created_commit_ts = max(input.created_commit_ts)` once `max(input.created_commit_ts) <= OldestActiveReadTs()`!

### 4.4 `RowCodec` 2-Byte Cold-Tombstone Sentinel (`src/storage/row_codec.hpp`)

In `TIERED` `COLD` partitions, `S_patch` in `cf_data` stores incremental inserts, updates, and deletions against the immutable cold `.pax` segments:
- **Live insert/update in `S_patch`**: Standard `RowCodec v2` payload (`>= 4 bytes`, `(u16_le(bytes[0..1]) & 0x7FFF) >= 1`).
- **Delete of a cold `.pax` row in `S_patch`**: Normal RocksDB `PutUdt(S_patch_key, kColdPatchTombstone)` where:
  ```cpp
  inline constexpr std::array<uint8_t, 2> kColdPatchTombstoneBytes = {0x00, 0x00};
  [[nodiscard]] inline bool IsColdPatchTombstone(std::string_view raw_val) noexcept {
    return raw_val.size() == 2 && raw_val[0] == '\0' && raw_val[1] == '\0';
  }
  ```
- **Exact Visibility & Precedence Rules for `COLD` Partition Reads (at `read_ts`)**:
  1. **Highest precedence — Same-txn RYOW (`TxnWriteBuffer` on `S_patch`)**:
     - Live row -> emit RYOW row, suppress `S_patch` & cold `.pax` for this `logical_pk`.
     - `kColdPatchTombstone` or `is_delete` -> suppress both `S_patch` & cold `.pax` for this `logical_pk`.
  2. **Second precedence — Committed `S_patch` in RocksDB `cf_data` (at `read_ts`)**:
     - Live row -> emit `S_patch` row, suppress cold `.pax` for this `logical_pk`.
     - `kColdPatchTombstone` -> suppress cold `.pax` for this `logical_pk`.
  3. **Base layer — Committed cold `.pax` segments (via `PaxSegmentLedger` where `created_commit_ts <= read_ts && (retired_commit_ts == 0 || retired_commit_ts > read_ts)`)**:
     - Emit all rows whose `logical_pk` is not suppressed by (1) or (2), applying pushed predicates, ZoneMaps, and Late Materialization normally.
- **PK Uniqueness & `PointExecutor` on `COLD` Partitions**:
  - Each sealed cold `.pax` segment optionally caches a compact in-memory **per-segment PK Bloom Filter + sorted PK min/max range** (tracked under `RootMemoryPool::COLUMNAR_CACHE`).
  - On `INSERT` (PK check) or `PointExecutor` PK lookup against a `COLD` partition:
    1. Check `TxnWriteBuffer` + `S_patch` in RocksDB (O(1) / O(log N)). If found live -> row exists (`23505` on insert); if `kColdPatchTombstone` -> row does not exist.
    2. If absent from `S_patch`, probe each cold `.pax` segment's PK ZoneMap + Bloom Filter; only on Bloom hit does it decode the matching Mini-Block's `kSystemPkColId` to verify exact PK presence.
  - Because `COLD` partitions receive only rare/late writes, this keeps `INSERT`/`UPDATE`/`DELETE` correctness 100% identical to row-store tables with negligible memory overhead.

---

## 5. Detailed Subsystem Architecture Across the 6 Stages

### Stage 1A: Declarative Partitioning Catalog, DDL & MDL Foundation

- **Parser (`src/parser/parse_ddl.cpp`, `src/parser/ast.hpp`)**:
  - Enable `stmt.partspec` (`RANGE`/`LIST`/`HASH` + column list), `stmt.partbound` (`FOR VALUES FROM (...) TO (...)`, `FOR VALUES IN (...)`, `FOR VALUES WITH (MODULUS m, REMAINDER r)`, `DEFAULT`), `stmt.access_method` (`USING pax | heap`), and `ALTER TABLE ... ATTACH / DETACH PARTITION`.
  - Extend `ParseTableStorageOptions` to accept `columnar_mode`, `columnar_order_by`, `columnar_tier_after`, `columnar_hot_replica`, `columnar_tier`, `partition_interval`, and `retention`.
- **Binder (`src/binder/bind_ddl.cpp`, `src/binder/bind_ddl_alter.cpp`)**:
  - Validate partition key columns exist, are non-nullable or handled consistently (`LIST` allows `NULL` explicitly; `RANGE` forbids `NULL` in bounds, routing `NULL` to `DEFAULT` if present), and have orderable/hashable types (`RANGE`: orderable scalar types; `LIST`: equality-comparable scalar types; `HASH`: hashable scalar types).
  - Validate `PRIMARY KEY` / `UNIQUE` constraints on partitioned parents include every partition key column (PG rule, `SQLSTATE 0A000` / `22023`).
  - Validate non-overlapping bounds across sibling partitions at `CREATE TABLE ... PARTITION OF` and `ATTACH PARTITION` (`SQLSTATE 42P17` `INVALID_OBJECT_DEFINITION` or `23514` `CHECK_VIOLATION` if existing rows in an attached table violate the bound).
  - Inherit parent's column definitions, defaults, `CHECK` constraints, `NOT NULL`, `PK`, parent-level secondary indexes, and storage mode family onto newly created child partitions, enforcing the Homogeneous Mode-Family invariant (Section 3.4) while allowing per-child override of `columnar_compression`, `columnar_row_group_rows`, `columnar_hot_replica`, or `NONE`/`REPLICA` under a `NONE`/`REPLICA` parent.
- **Partitioned Secondary Indexes & DDL Propagation (`src/ddl/ddl_executor.cpp`, `src/ddl/alter_table_executor.cpp`, `src/catalog/catalog_ddl_table.cpp`, `src/catalog/catalog_ddl_index.cpp`)**:
  - **`CREATE INDEX idx ON parent (...)`**: Creates a logical `IndexCatalogEntry` on the parent (`parent_index_id = 0`) and automatically clones & backfills concrete child indexes (`parent_index_id = parent_idx.index_id`) on every existing child partition (and automatically clones onto all future manually created or auto-interval child partitions). Rejected with `0A000` on `TIERED` and `APPEND_ONLY` parents.
  - **`DROP INDEX`**: Dropping a parent index atomically cascades to drop all linked child indexes (`parent_index_id == parent_idx.index_id`). Directly dropping an inherited child index (`parent_index_id != 0`) rejects with `2BP01` (`"cannot drop index ... because index ... requires it"`).
  - `DROP TABLE parent`: Atomically drops parent + all child partitions (reusing existing `DropTableInTxn` deferred drops and sidecar retirements in one transaction).
  - `TRUNCATE TABLE parent`: Atomically truncates all child partitions in one transaction.
  - `ALTER TABLE parent ADD/DROP COLUMN`: Applies O(1) metadata evolution uniformly across parent + all child partitions (keeping `col_id`s aligned between parent and every child!). Row-rewriting `ALTER TABLE` (`ALTER COLUMN TYPE`, volatile/`SERIAL`/`IDENTITY`/`GENERATED` `ADD COLUMN`, `ADD/DROP PK`) rejects with `0A000` on `APPEND_ONLY` tables and on `TIERED` tables with any `COLD` child partition.
  - `ALTER TABLE parent ATTACH PARTITION child`:
    1. Verifies exact column name/type/not-null compatibility, homogeneous mode-family compatibility (Section 3.4; standalone `NONE` table attached to a `TIERED` parent automatically adopts `TIERED`/`HOT` if it has zero secondary/sidecar indexes and zero non-PK `UNIQUE` constraints), and runs a single-pass partition-bound + `CHECK` verification scan over `child`.
    2. For each parent-level index on `parent`: matches an equivalent existing index on `child` (linking `parent_index_id`) or creates/backfills the missing child index automatically.
    3. Links `child.parent_table_id = parent.table_id` and bumps parent `topology_epoch` (NOT `schema_epoch`).
  - `ALTER TABLE parent DETACH PARTITION child`: Rejects with `0A000` if `child.storage_tier == COLD` (must thaw to `HOT` first so standalone tables remain strictly within `{NONE, REPLICA, APPEND_ONLY}`). Otherwise unlinks `child.parent_table_id = 0`, clears `partition_bound` and `parent_index_id = 0` on its indexes (keeping them as independent standalone indexes), converts `TIERED (HOT)` back to `NONE` (or `REPLICA` if `hot_replica = on`), and bumps parent `topology_epoch`.
- **MDL Locking (`src/server/metadata_lock_planner.cpp`)**:
  - `AcquireClosureMdl` expands any partitioned parent target eagerly into `{parent} U {all child partitions}` strictly before `TxnManager::Begin()` / `Binder::Bind()`, preserving `Session`'s existing pre-bind MDL invariant and RockSQL's canonical `(MdlObjectDomain, schema_name, object_name)` global lock order (zero AB-BA deadlocks with joins, views, FKs, or DDL):
    - `SELECT`: `ACCESS_SHARE` on parent + all children.
    - `INSERT`/`UPDATE`/`DELETE`: `ROW_EXCLUSIVE` on parent + all children.
    - `DROP`/`TRUNCATE`/`ALTER SCHEMA`: `ACCESS_EXCLUSIVE` on parent + all children.
    - `CREATE PARTITION`/`ATTACH`/`DETACH`/auto-interval/TTL drop: `SHARE_UPDATE_EXCLUSIVE` on parent + `ACCESS_EXCLUSIVE` on the specific target child.

### Stage 1B: Partition Pruning, Parallel Execution & DML Routing

- **Logical & Physical IR (`src/optimizer/logical_plan.hpp`, `src/plan/physical_plan.hpp`)**:
  - `LogicalPartitionedScan` (or `LogicalScan` carrying `is_partitioned = true` + `pruned_child_ids` + `dynamic_pruning_predicates`) lowers during `PhysicalOptimizer` into:
    - **0 surviving children**: `PhysicalEmptyResult` (zero I/O!).
    - **1 surviving child**: Direct child scan (`PhysicalSeqScan` / `PhysicalIndexScan` / `PointPlan` — zero `Append` overhead!).
    - **K > 1 surviving children**: `PhysicalPartitionAppend` (or enhanced `PhysicalUnion` with `is_partition_append = true` + optional `DynamicPruneFilter` descriptors) executing child scan pipelines in parallel via `DagScheduler` + `ParallelGather` under `RootMemoryPool`.
- **Static & Dynamic Partition Pruning (`src/optimizer/rewrites/partition_pruning.{hpp,cpp}`)**:
  - **Static pruning (RBO/Physical lowering)**: Extracts `=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, `IN (...)`, `IS NULL` predicates on partition key columns (reusing `src/optimizer/analysis/value_domain.hpp` intervals!), encodes bounds via `KeyCodec::EncodeValueAsc`, and eliminates non-matching partitions in $O(\log P)$ (`RANGE`) or $O(1)$ (`LIST`/`HASH`).
  - **Dynamic pruning (Execution time)**:
    1. **PreparedStatement / `$1` parameters**: Evaluates bound parameter values against `PartitionDirectory` at `PhysicalPartitionAppend::Open()` before opening any child `TableScanSession`.
    2. **Join Runtime Filters (`RuntimeFilter`)**: When a partitioned fact table is on the probe side of a Hash Join on the partition key, `PhysicalPartitionAppend` inspects the incoming `PushedRuntimeFilter` (`min`/`max` + hash/IN-list bloom) after build-side completion and skips entire pruned child partitions before opening them!
- **DML Routing (`src/execution/operators/insert.cpp`, `update.cpp`, `delete.cpp`, `src/server/copy/copy_executor.cpp`)**:
  - **`INSERT` / `COPY FROM` onto parent**: Computes target `child_table_id` per row (vectorized batch grouping by `child_table_id` so contiguous runs route as whole `DataChunk` slices to each child's writer — critical for bulk `COPY` throughput!). If no partition matches and no `DEFAULT` partition exists (and auto-interval is disabled), raises `23514` (`CHECK_VIOLATION`: `"no partition of relation ... found for row"`).
  - **`UPDATE` onto parent**: Scans surviving child partitions; if an updated row's partition key changes to a different child partition `C_new != C_old`, atomically executes `DELETE(C_old)` + `INSERT(C_new)` within the same transaction (preserving `RETURNING`, `CHECK`, `PK`, and `SSI` invariants). (`UPDATE` on an `append_only` parent is already rejected at bind time with `0A000`.)
  - **`DELETE` onto parent**: Prunes child partitions and runs child deletes across surviving partitions.
- **Statistics (`src/catalog/stats_manager.cpp`, `src/execution/stats/stats_analyzer.cpp`)**:
  - `ANALYZE parent` analyzes each child partition and synthesizes a parent-level summary `TableStats` (sum of `row_count`, merged min/max, weighted NDV/MCV) so CBO join ordering above `PhysicalPartitionAppend` has accurate cardinality estimates.

### Stage 1C: Automatic `RANGE` Interval Partitioning & TTL Retention

- **Canonical Bucket Alignment**:
  - For temporal `RANGE` keys (`DATE`, `TIMESTAMP`, `TIMESTAMPTZ`) with `partition_interval`: buckets align deterministically to PG epoch / calendar boundaries (e.g., `'1 day'` -> `[YYYY-MM-DD 00:00:00, next day)`, `'1 hour'` -> top-of-hour, `'1 month'` -> 1st of month; `'7 days'` -> fixed epoch-aligned 7-day windows).
  - For integer `RANGE` keys (`INT4`, `INT8`) with integer step `S`: `[floor_div(v, S) * S, (floor_div(v, S) + 1) * S)`.
  - Deterministic child partition naming: `<parent_name>__p_<canonical_lower_tag>` (e.g., `metrics__p_20261219`, `metrics__p_20261219T14`, or `metrics__p_1000000`), truncated safely if needed with collision suffix.
- **On-Demand Creation During `INSERT` / `COPY` (No Nested-Txn Pitfall)**:
  - **Key Architectural Invariant**: Creating a missing partition modifies `cf_meta` and requires `SHARE_UPDATE_EXCLUSIVE` MDL on the parent.
  - Inside an **autocommit** `INSERT`/`COPY` (or before `Begin` / via a dedicated internal **Autonomous Maintenance Sub-Transaction** committed on a separate internal `Transaction` handle before continuing the user statement):
    1. When `InsertOperator` / `CopyExecutor` encounters a partition key value `v` with no matching partition on an auto-interval parent, it computes the required bucket `[lo, hi)`.
    2. It invokes an injected `EnsureAutoPartitionCallback(parent_table_id, lo, hi)` provided by `Server`/`DdlContext` (respecting the `execution -> server` compile firewall via callback injection on `ExecContext`!).
    3. The callback executes an idempotent internal DDL transaction (`IF NOT EXISTS` / bound-overlap check under parent `SHARE_UPDATE_EXCLUSIVE` MDL), commits the new child partition (bumping ONLY parent `topology_epoch`), and refreshes the caller's catalog pointer. **Transaction-block rule**: under autocommit `INSERT`/`COPY`, autonomous creation + re-snapshot runs seamlessly; inside an explicit multi-statement `BEGIN ... COMMIT` transaction, `CreatePartitionInTxn` executes inside the caller's own transaction if the lock can be upgraded without deadlock, otherwise fails fast with `55000` advising pre-creation (the background lookahead worker pre-creates `auto_create_lookahead = 2` future temporal partitions so steady-state real-time ingestion almost never hits on-demand creation inside a user transaction).
- **Background Lifecycle Worker (`ResourceScheduler` / `PartitionLifecycleWorker`)**:
  - Periodic tick (configurable GUC `rocksql.partition_maintenance_interval_ms`, default `10,000 ms`) scheduled cooperatively at `WorkloadTier::L2_OLAP`:
    1. **Lookahead Pre-Creation (Temporal `RANGE` keys only)**: For temporal `RANGE` parents with `partition_interval`, pre-creates up to `auto_create_lookahead` (default `2`) partitions ahead of `now()`, bumping ONLY parent `topology_epoch` (never aborting concurrent `REPEATABLE READ`/`SERIALIZABLE` writers on untouched partitions). (Integer `RANGE` parents with `partition_interval` create partitions strictly on-demand.)
    2. **TTL Retention Drop (Temporal `RANGE` keys only)**: For temporal `RANGE` parents with `retention`, identifies child partitions whose **exclusive upper bound** satisfies `upper_bound <= now() - retention` (never drops a partition still spanning active retention time, never drops `DEFAULT`), acquires parent `SHARE_UPDATE_EXCLUSIVE` + child `ACCESS_EXCLUSIVE` MDL in canonical `(domain, schema, name)` order, and executes `DropTableInTxn(child)` (O(1) `DeferredDropQueue` + `DeleteRangeUdt` + sidecar dir removal, bumping ONLY parent `topology_epoch`).
    3. **Auto-Tiering Trigger (Temporal `RANGE` keys only, wired in Stage 2B)**: Identifies `HOT` partitions whose exclusive upper bound satisfies `upper_bound <= now() - columnar_tier_after` and schedules `SealPartitionToCold`.

### Stage 2A: PAX Clustering Sort Key & Segment Ledger Foundation

- **PAX Sort Key Clustering (`src/columnar/pax_segment_writer.{hpp,cpp}`, `columnar_replica.cpp`)**:
  - When `columnar_order_by` is configured on any mode (`replica`, `tiered`, `append_only`), rows buffered for a `.pax` segment flush or compaction are sorted by the specified `(order_by_col_ids, order_by_desc)` tuple (via vectorized radix/timsort over MemComparable sort keys under `OperatorMemoryPool` / `COLUMNAR_CACHE` memory accounting, falling back to `SpillEngine` external sort if a single compaction exceeds memory budget!).
  - Sorted segments populate `PaxSegmentFooterPb::is_sorted = true` and `PaxLedgerEntryPb::{min_order_key, max_order_key}`, enabling both **segment-level pruning** (skipping entire `.pax` files without opening footers!) and **dramatically tighter RowGroup/Mini-Block ZoneMaps + RLE/Delta compression**.
- **Segment Ledger Engine (`src/catalog/pax_segment_ledger.{hpp,cpp}`)**:
  - Lives in `rocksql_storage` (`src/catalog/`), owned by `CatalogStore`, loaded on `Catalog::Load()`.
  - Exposes lock-free snapshot reads (`GetActiveSegments(artifact_id, read_ts)`) for `ColumnarScanSession` and atomic commit staging (`StageLedgerOpsInBatch(...)`) invoked inside `CatalogStore::ValidateStageAndCommitDdl()`.
  - Exposes `ReclaimRetiredSegments(safe_gc_ts, unlink_cb)` called by `MvccGc` / `SidecarCoordinator::RunMaintenancePass()` so retired `.pax` files are unlinked strictly after `retired_commit_ts < OldestActiveReadTs()`.
  - `ColumnarManager` (in `rocksql_execution`) remains the sole owner of `<data_dir>/columnar/r_<artifact_id>/` file I/O, `.pax` encoding/decoding, `PaxSegmentReader` handle caching, and orphan file sweeping.

### Stage 2B: `tiered` Hot/Cold Storage Engine & Lightweight Patch Overlay

- **Sealing State Machine (`HOT -> SEALING -> COLD`)**:
  1. **Prebuild Phase (Non-Blocking, `SHARE_UPDATE_EXCLUSIVE` MDL on child)**:
     - Verify child has `columnar_mode == TIERED`, `storage_tier == HOT`, and zero user secondary/sidecar indexes.
     - Sample committed `seal_ts = txn_mgr->CurrentVisibleTs()`.
     - Read all live rows at `seal_ts` from child's `S_old` (`RowStoreScanSession` or existing hot PAX replica), sort by `columnar_order_by`, write immutable `.pax` files to `<data_dir>/columnar/r_<artifact_id>/` (`fsync` + `XXH3-64`).
  2. **Atomic Switchover Phase (Brief `ACCESS_EXCLUSIVE` MDL on child + `SHARE_UPDATE_EXCLUSIVE` on parent)**:
     - Re-verify child is still `HOT` and `storage_id == S_old`.
     - Allocate fresh `S_patch = next_table_id` (or `next_storage_id`).
     - Replay any tail rows written to `S_old` in `(seal_ts, switch_ts]` via `ForEachRawDataDeltaInRange`:
       - Copy those (typically zero or tiny) tail puts/deletes into `S_patch` (converting deletes of sealed PKs to `kColdPatchTombstoneBytes`).
     - In ONE atomic transaction:
       - Record `StagedPaxSegmentOp::REGISTER_SEGMENT` for all sealed `.pax` segments.
       - Update child `TableCatalogEntry`: `storage_tier = COLD`, `storage_id = S_patch`, append `{S_old, pending_commit_ts_stamp = true}` to `storage_history`, set `pax_ledger_artifact_id = artifact_id`, detach any hot async `ChangeStream` subscription (if `hot_replica` was on, retire old hot replica dir via `DeferredDropQueue`).
       - Enqueue `S_old` `cf_data` + `cf_blob` key ranges into `DeferredDropQueue` (`DeleteRangeUdt` runs automatically once all snapshots with `read_ts < switch_ts` complete!).
  3. **Post-Seal Steady State**:
     - Zero `ChangeStream` overhead on the `COLD` partition.
     - Disk holds ONLY the sorted compressed `.pax` files (plus whatever tiny late writes arrive in `S_patch`).
- **Reading a `COLD` Partition (`ColumnarScanSession` / `TieredColdScan`)**:
  - If `read_ts` falls into an older `storage_history` entry (`effective_storage_id_for_read_ts(read_ts) == S_old`, i.e., a pre-seal long-running `REPEATABLE READ` transaction): routes transparently to `RowStoreScanSession(S_old)`!
  - Otherwise (`read_ts >= switch_ts`):
    - Pins active `PaxLedgerEntry` segments visible at `read_ts` + opens `S_patch` RocksDB MVCC iterator (and `TxnWriteBuffer` RYOW overlay).
    - Fast path when `S_patch` and RYOW are empty (the 99% case for cold partitions!): **zero-overhead pure parallel PAX scan** with segment pruning, RowGroup/Mini-Block ZoneMaps, and Late Materialization!
    - Merge path when `S_patch` or RYOW is non-empty: loads `S_patch` + RYOW entries into a compact PK hash map (bounded by `OperatorMemoryPool`; if `S_patch` ever exceeds memory cap, streams merge by PK or triggers patch re-compaction), suppresses shadowed/tombstoned rows during PAX scan, and emits surviving live `S_patch`/RYOW rows!
    - Registers mandatory `SERIALIZABLE` SSI range lock on `S_patch` table prefix unconditionally (matching existing `ColumnarScanSession` Rule 1).
- **Patch Re-Compaction (`COLD -> COLD`)**:
  - When `S_patch` exceeds `rocksql.tiered_patch_compact_rows` (default `8,192`) or `rocksql.tiered_patch_compact_bytes` (default `8 MiB`) or on explicit `VACUUM child`:
    - Background `L2_OLAP` task merges existing active cold `.pax` segments + `S_patch` (applying `kColdPatchTombstoneBytes` physically), writes fresh sorted `.pax` segments, atomically registers the new segments + retires the old segments + swaps `S_patch` to a fresh empty `S_patch_new` + enqueues old `S_patch` into `DeferredDropQueue`.
- **Thawing (`COLD -> HOT`, `ALTER TABLE child SET (columnar_tier = 'hot')`)**:
  - Reverse of sealing: pre-populates a fresh `S_hot` prefix in `cf_data` by streaming `Cold PAX + S_patch` at `thaw_ts`, brief `ACCESS_EXCLUSIVE` switchover replays `(thaw_ts, switch_ts]` from `S_patch` into `S_hot`, flips `storage_tier = HOT`, retires all cold ledger segments (subject to MVCC GC), swaps `storage_id = S_hot`, and enqueues `S_patch` into `DeferredDropQueue`.

### Stage 2C: `append_only` (`USING pax`) Direct-to-PAX Engine

- **Write Path (`PhysicalInsert` & `CopyExecutor`)**:
  - **Bulk Direct-to-PAX Path** (`total_buffered_rows >= rocksql.pax_direct_write_min_rows` [default `4,096`] or `COPY FROM` streaming chunks of up to `row_group_target_rows` = `65,536` rows):
    1. Evaluates `DEFAULT`, `GENERATED STORED`, `NOT NULL`, and `CHECK` constraints in vectorized chunks.
    2. Optionally sorts each segment batch by `columnar_order_by`.
    3. Streams directly into `PaxSegmentWriter` -> `<data_dir>/columnar/r_<artifact_id>/seg_<id>.pax.tmp`, `fsync`s, atomically renames to `seg_<id>.pax`, and records `StagedPaxSegmentOp::REGISTER_SEGMENT` in `txn->pax_write_buffer()` (non-barrier coalesced Group Commit via `ExecuteDmlGroupBatch`!).
    4. Zero `cf_data` writes, zero `LockManager` row locks (only table-level `ROW_EXCLUSIVE` MDL), zero `ChangeStream` traffic, zero DDL barrier stalls!
  - **Small-Write Micro-Batch Staging Path** (`total_buffered_rows < rocksql.pax_direct_write_min_rows`):
    1. Writes rows into the table's **current latest active `S_stage` prefix** in `cf_data` (resolved from `CatalogStore::CurrentActiveStorageId(table_id)` under `ROW_EXCLUSIVE` MDL — NOT the stale `storage_id` from a `REPEATABLE READ` snapshot — with monotonic `_rowid` keys). Because `append_only` permits zero `UPDATE`/`DELETE` and zero PK/UNIQUE constraints, writing into the latest `S_stage` under `ROW_EXCLUSIVE` MDL is 100% safe and eliminates any risk of rows landing in a flushed/dropped `S_stage_old`.
    2. Background `AppendOnlyCompactionWorker` (and `VACUUM table`) monitors `S_stage` size/age via `StatsManager` mutation counters: once `>= 16,384` rows or `>= 8 MiB` or `>= 5s` idle with rows, flushes `S_stage` to a sorted `.pax` segment, briefly acquires `ACCESS_EXCLUSIVE` MDL (waiting cleanly for in-flight `ROW_EXCLUSIVE` writers to finish), replays any tiny tail deltas, registers the `.pax` segment in the PAX Segment Ledger, swaps `storage_id` to a fresh `S_stage_new` while bumping **ONLY `storage_gen_epoch` (NOT `schema_epoch`)**, records `{S_stage, switch_ts}` in `storage_history`, and enqueues `S_stage` into `DeferredDropQueue`.
    3. Result: Concurrent `REPEATABLE READ`/`SERIALIZABLE` writers are **never** aborted with `40001` by the 5-second background `S_stage` flusher, while concurrent `REPEATABLE READ` readers with `read_ts < switch_ts` safely read `S_stage` via `storage_history` until their snapshot ends!
- **Read Path (`ColumnarScanSession`)**:
  - Reads committed `PaxLedgerEntry` segments visible at `read_ts` + same-txn RYOW segments from `txn->pax_write_buffer()` + any committed rows in `effective_storage_id_for_read_ts(read_ts)` (`S_stage` generation active at `read_ts`) and same-txn `TxnWriteBuffer` RYOW rows (scanning both the snapshot `S_stage` and the current write `S_stage` if this transaction wrote into `S_stage_new` after a background flush).
  - No `NeedsRowStoreFallback()` — PAX + `S_stage` IS the authoritative source of truth.
- **L2 Compaction for `append_only`**:
  - Merges small `.pax` segments (when segment count >= `compaction_min_segments`, default `8`, or unsorted overlap is high) into larger `columnar_order_by`-sorted `.pax` segments, atomically registering merged segments and retiring source segments in the PAX Segment Ledger (old segments unlinked once `retired_commit_ts < OldestActiveReadTs()`).

---

## 6. Observability, GUCs & Verification Gates

### 6.1 Virtual Catalog & Telemetry Views (`src/catalog/pg_catalog/`)
- **PostgreSQL-compatible views**:
  - `pg_catalog.pg_class`: `relkind = 'p'` for partitioned parents, `relispartition = true` for child partitions, `relam` distinguishing `heap` vs `pax`.
  - `pg_catalog.pg_partitioned_table` & `pg_catalog.pg_inherits`: standard PG partition topology metadata so `psql \d+` and BI tools introspect partitioned tables natively.
  - `pg_catalog.pg_am`: add row for `pax` (`amtype = 't'`, Table Access Method) alongside `heap`.
- **RockSQL telemetry views**:
  - Extend `pg_catalog.rocksql_columnar_replicas` (or add `pg_catalog.rocksql_columnar_tables`) reporting: `table_id`, `schema_name`, `table_name`, `parent_table_name`, `columnar_mode`, `storage_tier`, `ledger_segments`, `total_rows`, `pax_disk_bytes`, `patch_or_stage_rows`, `order_by`, `tier_after`, `retention`.
  - `EXPLAIN (ANALYZE, BUFFERS)`:
    - `PartitionAppend`: reports `Partitions Total`, `Partitions Pruned (Static)`, `Partitions Pruned (Dynamic)`.
    - `ColumnarScan` on `TIERED` / `APPEND_ONLY`: reports `Segments Pruned (Ledger)`, `Patch/Stage Rows Merged`, `Cold Tombstones Applied`.

### 6.2 New GUCs (`src/server/session_config.hpp` & `src/common/base/config.hpp`)
- `rocksql.enable_partition_pruning` (bool, default `on`, `USERSET`)
- `rocksql.partition_maintenance_interval_ms` (int, default `10000`, `POSTMASTER_RO` / runtime config)
- `rocksql.tiered_patch_compact_rows` (int, default `8192`)
- `rocksql.tiered_patch_compact_bytes` (int64, default `8 MiB`)
- `rocksql.pax_direct_write_min_rows` (int, default `4096`)
- `rocksql.pax_staging_flush_rows` (int, default `16384`)
- `rocksql.pax_staging_flush_bytes` (int64, default `8 MiB`)
- `rocksql.pax_staging_flush_interval_ms` (int, default `5000`)

### 6.3 Cross-Stage Verification & Fault-Injection Gates
Each stage (`1A` through `2C`) MUST pass:
1. **Compile Firewall & Hygiene**: `python3 scripts/check_layer_deps.py` (0 errors, 0 SCCs, 0 >2,500-LOC TU warnings) + ASan/UBSan + TSan presets.
2. **Oracle Equivalence**: Every query over a partitioned table (`replica`, `tiered` hot/cold with active patches/tombstones, or `append_only` with mixed direct `.pax` + `S_stage`) MUST match an equivalent flat row-store table 100% row-for-row under `READ COMMITTED`, `REPEATABLE READ`, `SERIALIZABLE` SSI, and `SAVEPOINT` / `ROLLBACK TO SAVEPOINT`.
3. **Real `SIGKILL` Crash Recovery Harness (`fork() + execve()`)**:
   - Kill during `HOT -> COLD` sealing (pre-switchover & post-switchover) -> zero lost writes, zero orphan `.pax` leaks.
   - Kill during `COLD` patch writes + patch re-compaction -> exact committed rows & cold tombstones preserved.
   - Kill during `append_only` bulk `COPY` direct `.pax` commit (before vs after WAL sync) -> atomic all-or-nothing visibility, orphan `.pax` files swept on reopen.
4. **Concurrency Stress**: Concurrent `INSERT`/`UPDATE`/`DELETE` + `SELECT` + `SEAL`/`THAW` + `ATTACH`/`DETACH` + auto-interval creation + TTL drop under TSan -> zero deadlocks, zero data races, zero use-after-free on `ReplicaSnapshot` or `PaxLedgerEntry`.

---

## 7. What Is Left to the Stage-Level Builders

When creating individual implementation plans (`writing-plans`) for Stages `1A`–`2C`, the builder is free to settle these local details without re-consulting the spec author:
- Exact internal C++ helper file splits under `src/catalog/`, `src/optimizer/rewrites/`, `src/columnar/`, and `src/execution/` (provided all TUs stay under the 2,500-LOC advisory and satisfy `scripts/check_layer_deps.py`).
- Exact Bloom filter bit-per-key sizing and hash function count for optional cold `.pax` PK lookup acceleration (recommended: 10 bits/key blocked Bloom using `XXH3-64`, capped under `RootMemoryPool::COLUMNAR_CACHE`).
- Exact batch-grouping buffer size inside `InsertOperator` / `CopyExecutor` for partitioned routing and `append_only` segment chunking.
- Exact `pg_catalog` column formatting helpers for `pg_get_expr(partbound)` and `pg_get_partkeydef()`.
