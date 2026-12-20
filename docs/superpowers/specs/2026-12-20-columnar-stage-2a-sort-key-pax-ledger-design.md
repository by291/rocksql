# Columnar Storage Stage 2A: PAX Clustering Sort Key & `cf_sys` PAX Segment Ledger — Long-Term Architecture Design Specification

**Date:** 2026-12-20
**Status:** Builder Check Completed — Ready for User Approval
**Parent Master Spec:** `docs/superpowers/specs/2026-12-19-partitioning-and-columnar-modes-design.md` (Milestone `2A` of 6-Stage Roadmap `1A`–`2C`)
**Target Location:** `docs/superpowers/specs/2026-12-20-columnar-stage-2a-sort-key-pax-ledger-design.md`

---

## 1. Intent, Goals, Non-Goals & Hard Invariants

### 1.1 Intent & Architectural Role

Stages `1A`–`1C` established general-purpose declarative partitioning, static/runtime pruning, parallel partitioned execution, DML routing, automatic `RANGE` interval partitioning, and background TTL retention.

Stage `2A` builds the **two shared columnar infrastructure pillars** required before `TIERED` hot/cold storage (`Stage 2B`) and `APPEND_ONLY` direct-to-PAX storage (`Stage 2C`) can become authoritative over RocksDB:

1. **PAX Clustering Sort Key (`columnar_order_by`)**:
   - Allows any columnar-enabled table (`REPLICA` immediately in Stage 2A; inherited cleanly by `TIERED` in 2B and `APPEND_ONLY` in 2C) to cluster rows across entire `.pax` segments by an explicit multi-column `(col_id, ASC|DESC)` sort key using a memory-bounded, spill-capable **`PaxClusteringSorter`**.
   - Extends `PaxSegmentFooterPb` with tags `10..13` (`order_by_col_ids`, `order_by_desc`, `is_sorted`, `uses_ledger_commit_ts`), computes segment-wide `[min_order_key, max_order_key]` ZoneMap bounds, and enables **segment-level pruning** in `ColumnarScanSession` (skipping entire `.pax` files before RowGroup evaluation) alongside dramatically tighter RowGroup ZoneMaps and RLE/Delta compression.
2. **`cf_sys` PAX Segment Ledger & Dual-Path Transactional Commit**:
   - Makes `.pax` segments durably and transactionally trackable in RocksDB `cf_sys` (`pax_seg:<10-digit artifact_id>:<20-digit segment_id>`) **without** moving `src/columnar/` out of `rocksql_execution` or introducing a second WAL / 2PC.
   - Splits transactional segment commits cleanly into:
     - **Path 1 — Non-Barrier Coalesced DML Group Commit (`TxnPaxWriteBuffer`)**: pure DML `REGISTER_SEGMENT` commits coalesce inside `TxnManager::ExecuteDmlGroupBatch()` alongside concurrent OLTP commits (zero barrier stalls, full cross-table OLTP+PAX atomicity, table-level `SERIALIZABLE` SSI write tracking, savepoint/abort orphan `.pax` unlinking).
     - **Path 2 — Barrier Structural Commit (`TxnDdlJournal::pax_segment_ops()`)**: paired `REGISTER_SEGMENT` + `RETIRE_SEGMENT` + `cf_meta` mutations (compaction, sealing, thawing, staging flush, truncate/drop), plus **Path 3 — Spilled Large-Txn Chunked Commit** (`ExecuteLargeTxnChunkedCommit`) staging surviving `TxnPaxWriteBuffer` ops atomically in the final chunk.
   - Delivers a **complete, `SIGKILL`-verified authoritative ledger runtime** right in Stage 2A: `PaxSegmentLedger` in `CatalogStore`, `SequenceManager` `seq:next_pax_segment_id` allocator, `ColumnarManager` ledger `PaxSegmentReader` cache, `uses_ledger_commit_ts = true` O(1) segment-level MVCC decoding, fail-closed `RecoverOnOpen()` orphan sweep + checksum verification, and MVCC-safe `ReclaimRetiredSegments()` GC wired into `SidecarCoordinator` / `VACUUM`.

### 1.2 Goals

1. **Full `columnar_order_by` SQL Surface on `REPLICA` Tables (Standalone & Partitioned)**:
   - `CREATE TABLE ... WITH (columnar_replica = on, columnar_order_by = 'col1, col2 DESC')` (and `columnar_mode = 'replica'`).
   - Online O(1) `ALTER TABLE ... SET/RESET (columnar_order_by ...)` (bumping `replica_epoch` only; allowed inside explicit transactions; propagated from partitioned parent to columnar children; taking effect on subsequent flushes and `Compact` / `VACUUM`).
   - `ALTER TABLE ... DROP COLUMN c` fails fast with `2BP01` (`DEPENDENT_OBJECTS_STILL_EXIST`) when `c` is referenced by `columnar_order_by`.
   - `pg_class.reloptions` and `pg_catalog.rocksql_columnar_replicas` accurately reflect `columnar_order_by`, sorted segment counts, and ledger segment counts.
2. **Global Segment-Wide Clustering with Bounded Memory & Exact Delete-Map Carry-Over**:
   - `PaxClusteringSorter` produces globally sorted `.pax` segments across all RowGroups (`is_sorted = true`) within `RootMemoryPool` accounting, spilling sorted runs to `SpillEngine` (`SortedSpillFile`) + k-way merge when a large backfill or compaction exceeds the sort buffer budget.
   - During `ColumnarReplica::Compact()`, `PaxClusteringSorter` carries `(source_seg_idx, source_gid)` metadata through both in-memory and spilled merge paths so concurrent `SegmentDeleteMap` deletions arriving during Phase 2 remap to exact post-sort `new_gid` positions with zero lost deletes.
3. **Production-Ready, `SIGKILL`-Verified `cf_sys` PAX Segment Ledger**:
   - Atomic `cf_sys["pax_seg:<artifact_id>:<segment_id>"]` persistence via `PaxLedgerEntryPb` in `catalog.proto`.
   - Linearizable visibility: `PaxSegmentLedger::PublishCommittedOps()` runs strictly AFTER durable WAL write/sync and strictly BEFORE `watermark_->Complete()` on all three `TxnManager` commit paths (Path 1 Group Commit, Path 2 Barrier DDL, Path 3 Chunked Large Txn).
   - Full `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RollbackStatement` / `Abort` / `~Transaction()` orphan `.pax` unlinking.
   - `uses_ledger_commit_ts = true` encoding/decoding omitting `kSystemCommitTsColId` on disk (0 bytes) and filling/short-circuiting at scan time in O(1).
   - Fail-closed `SIGKILL` recovery (`ColumnarManager::RecoverOnOpen()`) + MVCC GC retirement reclamation (`ReclaimRetiredSegments()`).

### 1.3 Non-Goals (Deferred to Stages 2B & 2C)

- Enabling `columnar_mode = 'tiered'`, `columnar_tier_after`, `columnar_hot_replica`, `columnar_tier = 'cold'|'hot'`, `S_patch` cold-tombstone overlay, and `HOT <-> COLD` sealing/thawing (Stage 2B; DDL remains gated with `0A000` in Stage 2A).
- Enabling `CREATE TABLE ... USING pax` / `columnar_mode = 'append_only'`, bulk direct-to-PAX `PhysicalInsert` / `CopyExecutor` routing, `S_stage` micro-batch staging, and `AppendOnlyCompactionWorker` (Stage 2C; DDL remains gated with `0A000` in Stage 2A).
- `PaxSegmentReader` optional PK Bloom Filter cache for cold-partition point PK uniqueness probes (Stage 2B).
- Per-column custom `NULLS FIRST` / `NULLS LAST` syntax inside `columnar_order_by` (PostgreSQL canonical default applies: `ASC` = `NULLS LAST`, `DESC` = `NULLS FIRST`, matching `KeyCodec::EncodeValueAsc` / `EncodeValueDesc`).

### 1.4 Hard Invariants (Anti-Goals)

1. **19-Module Compile Firewall (`python3 scripts/check_layer_deps.py` MUST exit 0 with 0 cycles and 0 new `>2,500`-LOC TU warnings)**:
   - `src/columnar/` stays strictly in `rocksql_execution` (`src/storage/`, `src/txn/`, `src/catalog/`, `src/plan/`, `src/parser/`, `src/binder/`, `src/optimizer/` MUST NEVER include `columnar/*`).
   - `src/txn/` MUST NEVER include `catalog/*` or `columnar/*`; `StagedPaxSegmentOp` and `TxnPaxWriteBuffer` live in `src/txn/txn_pax_write_buffer.hpp` as pure POD/value types.
   - `.pb.h` confinement (Rule 2g): `PaxLedgerEntryPb` serialization/deserialization lives strictly in `src/catalog/catalog_codec_partition.cpp` (already allowlisted, avoiding growth of `catalog_codec.cpp`); `PaxSegmentFooterPb` tags `10..13` stay strictly in `src/columnar/pax_encoder.cpp`.
   - `sizeof(LogicalType)` remains strictly 24 bytes; zero bare `__int128` (`Int128`/`UInt128` only), zero `dynamic_cast`, zero unallowlisted `thread_local`, zero raw POSIX calls outside allowed storage/columnar layers.
2. **Global Lock Hierarchy DAG Integrity**:
   - `PaxSegmentLedger::stripes_[i].mu` (`std::shared_mutex`, 64 cache-line-aligned shards) is a **strict leaf mutex** acquired in ascending stripe order when locking multiple stripes, NEVER held across disk I/O, RocksDB writes, `LockManager`, `CatalogStore::snapshot_lock_`, or `TxnManager` locks:
     - Path 1 (Group Commit): `publish_mu_ -> PaxSegmentLedger::stripes_[i].mu` (identical leaf rank to `TableWriteTsTracker::mu_`).
     - Path 2 (Barrier DDL) & Path 3 (Chunked Large Txn): `[Active Leader Role] -> publish_mu_ (if acquired) -> PaxSegmentLedger::stripes_[i].mu`.
   - `ColumnarManager::ledger_readers_mu_` is a leaf `std::shared_mutex` never held across `PaxSegmentReader::Open()` disk I/O (double-checked open outside lock).
3. **100% Backward Compatibility & Crash Safety**:
   - Existing `.pax` v1 files without tags `10..13` deserialize cleanly (`is_sorted = false`, `uses_ledger_commit_ts = false`, `order_by_col_ids = {}`).
   - Existing `REPLICA` tables without `columnar_order_by` incur zero extra sorting overhead or behavioral change.
   - `SIGKILL` at any point before or after WAL sync NEVER leaks orphan `.pax` files permanently and NEVER exposes partial/uncommitted segments or silently drops committed segments.

---

## 2. Architectural Approaches & Selected Decisions

### Decision 1: `columnar_order_by` Clustering Scope & Memory Bounding

- **Option A — Dedicated `PaxClusteringSorter` with Memory-Bounded In-Memory Sort + `SortedSpillFile` External K-Way Merge [Selected]**:
  - Encapsulates clustering sort cleanly in `src/columnar/pax_clustering_sorter.{hpp,cpp}` (keeping `pax_segment_writer.cpp` and `columnar_replica.cpp` lean).
  - Encodes MemComparable composite sort keys (`KeyCodec::EncodeValueAsc` / `EncodeValueDesc` + `pk_bytes` tie-breaker), sorts in memory under `RootMemoryPool::COLUMNAR_CACHE` when within budget, and spills sorted runs to `SortedSpillFile` + `SpillMergeCursor` when a large backfill, compaction, or future Stage 2B/2C cold seal exceeds budget — guaranteeing **segment-wide global sort order (`is_sorted = true`) across all RowGroups**.
- **Option B — Per-RowGroup In-Memory Sort Only (Rejected)**:
  - Leaves multi-RowGroup segments globally unsorted (`is_sorted` cannot be asserted across RowGroups), causing overlapping RowGroup ZoneMaps and forfeiting most clustering pruning benefits on multi-GB partitions.

### Decision 2: Online `ALTER TABLE ... SET/RESET (columnar_order_by = ...)` & `DROP COLUMN` Dependency

- **Option A — Online O(1) Metadata Update (`replica_epoch` Only) + `IsCompactionEligible` Stale-Order Detection + `DROP COLUMN` `2BP01` Guard [Selected]**:
  - Matches master spec §4.1.2: pure `columnar_order_by` `SET/RESET` updates bump ONLY `replica_epoch` (allowed inside explicit `BEGIN ... COMMIT` transactions, zero `40001` aborts on concurrent `REPEATABLE READ` writers, zero OLTP stalls), while keeping existing `columnar_compression` / `columnar_row_group_rows` on their backward-compatible online rebuild (`25001`-in-txn) path.
  - Subsequent `FlushDelta` and `Compact` passes cluster with the updated key; `ColumnarReplica::IsCompactionEligible()` treats any segment that is unsorted (`!footer.is_sorted`) or sorted by a stale `(order_by_col_ids, order_by_desc)` as compaction-eligible, so bare `VACUUM;` (synchronous) and background `L2_OLAP` MVCC GC automatically re-cluster stale segments without adding new `VACUUM <table>` SQL syntax.
  - `ALTER TABLE ... DROP COLUMN c` rejects with `2BP01` (`DEPENDENT_OBJECTS_STILL_EXIST`) if `c` is in `order_by_col_ids`, preventing silent loss of clustering metadata.
- **Option B — Synchronous Full Replica Rewrite on `ALTER TABLE SET (columnar_order_by)` (Rejected)**:
  - Conflicts with online `replica_epoch` semantics, blocks explicit transactions (`25001`), and stalls OLTP on large tables.

### Decision 3: Stage 2A Verification Depth for `PaxSegmentLedger` & `uses_ledger_commit_ts`

- **Option A — Full End-to-End Authoritative Ledger Runtime + `uses_ledger_commit_ts` Scan Path + Real `SIGKILL` Crash Harness in Stage 2A [Selected]**:
  - Stage 2A implements and verifies the complete ledger persistence, all 3 `TxnManager` commit paths, savepoint/abort orphan cleanup, `ColumnarManager` ledger reader cache + `RecoverOnOpen()` fail-closed verification, MVCC GC reclamation, `uses_ledger_commit_ts = true` scan decoding, and real `fork() + execve()` `SIGKILL` crash tests so Stages 2B and 2C build atop a fully proven ledger engine.
- **Option B — Ledger CRUD Skeleton Only in Stage 2A (Rejected)**:
  - Defers subtle Group Commit, SSI, and crash-recovery interactions into Stages 2B/2C, compounding debugging risk.

---

## 3. Component 1: `columnar_order_by` DDL, Binding, Catalog & `pg_catalog`

### 3.1 Grammar & Parsing

`libpg-query` already parses `WITH (columnar_order_by = '...')` and `ALTER TABLE ... SET/RESET (columnar_order_by ...)` into `ast::TableStorageOption` (`src/binder/bind_ddl_alter.cpp:1249-1262`).

**Option Value Grammar** (`columnar_order_by = '<item> [, <item> ...]'`):
- Empty or whitespace-only string on `SET (columnar_order_by = '')` is rejected with `22023` (`INVALID_PARAMETER_VALUE`); clearing the clustering key uses `ALTER TABLE t RESET (columnar_order_by)`.
- Each comma-separated `<item>` has the form:
  - `<identifier> [ASC | DESC]` (optional surrounding ASCII whitespace).
  - `<identifier>` supports both unquoted identifiers (folded to lowercase ASCII, matching PostgreSQL identifier rules) and double-quoted identifiers (`"MixedCase"`, with `""` unescaped to `"`).
  - Direction token is case-insensitive `ASC` (default when omitted) or `DESC`. Any trailing tokens (including `NULLS FIRST`/`NULLS LAST` or extra words) reject with `22023` (`"invalid columnar_order_by specification ..."`).
  - Trailing/leading empty items (e.g., `'a, '` or `', a'`) reject with `22023`.

### 3.2 Binder Validation & Normalization (`src/binder/bind_ddl_alter.cpp`, `src/binder/bind_ddl_partition.cpp`)

1. **Lift Stage 2A Gate**: Remove the Stage 1A `0A000` gate `"columnar_order_by clustering requires Stage 2A"` at `src/binder/bind_ddl_alter.cpp:1482-1486` (while keeping `TIERED` and `APPEND_ONLY` gated with `0A000` until Stages 2B/2C).
2. **Mode Compatibility**:
   - Setting `columnar_order_by` when effective `columnar_mode == ColumnarStorageMode::NONE` fails with `22023` (`"columnar_order_by requires columnar_mode != 'none' (or columnar_replica = on)"`).
   - Setting `columnar_replica = off` / `columnar_mode = 'none'` clears `columnar_replica` (and therefore clears `order_by_col_ids` / `order_by_desc`).
3. **Column Resolution & Type Validation** (helper `Binder::ResolveColumnarOrderBySpec(std::string_view raw_spec, std::span<const ColumnDef> columns, std::vector<uint32_t>* col_ids_out, std::vector<bool>* desc_out)`):
   - Maximum key columns: `<= 32` (`kMaxColumnarOrderByColumns = 32`, else `22023`).
   - Unknown column name -> `42703` (`UNDEFINED_COLUMN`).
   - Duplicate column in the same `columnar_order_by` list -> `22023` (`"duplicate column \"...\" in columnar_order_by"`).
   - Type orderability check: MUST satisfy `KeyCodec::IsOrderableType(col.type)` (rejecting `GEOMETRY`, `VECTOR`, `JSONB`, `JSONPATH`, `ARRAY`, `COMPOSITE` with `22023`: `"column \"...\" of type ... cannot be used in columnar_order_by"`).
   - Note: `GENERATED ALWAYS AS (...) STORED` columns ARE allowed (they are stored columns with persistent `col_id`s in `TableCatalogEntry::columns`).
4. **Partitioned Table Inheritance & Propagation**:
   - `CREATE TABLE child PARTITION OF parent`: already copies `parent.columnar_replica` (`order_by_col_ids` + `order_by_desc`, since parent and child share identical `col_id`s); child may override `columnar_order_by` explicitly if `child` has `columnar_mode != NONE`, or reset it.
   - Stage 1C auto-created partitions (`PartitionLifecycleManager::BuildAutoPartitionCreateRequest`): already copies `parent.columnar_replica` verbatim (including `order_by_col_ids` and `order_by_desc`).
   - `ALTER TABLE parent SET/RESET (columnar_order_by ...)`:
     - Updates `parent.columnar_replica` (bumping `replica_epoch` only; allowed inside explicit `BEGIN ... COMMIT` transactions).
     - Propagates to every existing child partition whose `EffectiveColumnarMode() != NONE` (bumping `replica_epoch` only, skipping any `NONE` child on a mixed `NONE`/`REPLICA` parent without failing).
5. **Standalone / Child Online `ALTER TABLE SET/RESET (columnar_order_by ...)` [Settled Call — Preserving Existing `columnar_compression` / `columnar_row_group_rows` Rebuild Semantics]**:
   - In the current codebase (`src/ddl/alter_table_executor.cpp:983-1164`, `src/ddl/ddl_partition_executor.cpp:1421-1502`), changing `columnar_compression` or `columnar_row_group_rows` allocates a new `replica_id`, runs an online backfill/rebuild, and rejects inside explicit transactions (`25001`). Stage 2A **preserves** that exact existing contract for `columnar_compression` and `columnar_row_group_rows` (100% backward compatible with existing DDL tests).
   - Pure `columnar_order_by`-only `SET`/`RESET` statements (not combined with `columnar_replica`, `columnar_mode`, `columnar_compression`, or `columnar_row_group_rows`) take a dedicated O(1) metadata-only branch (matching `toast_*` reloptions): allowed inside explicit transactions, bumps `replica_epoch` only, preserves existing `replica_id`, and updates `order_by_col_ids` / `order_by_desc` in place.
   - Mixed statements (e.g. `ALTER TABLE t SET (columnar_compression = 'lz4', columnar_order_by = 'a')`) follow the existing online rebuild path (`25001` in explicit txn), building the new replica already clustered by `'a'`.
   - `ColumnarReplica` reads the live `table->columnar_replica` during `FlushDelta`, `Compact`, `IsCompactionEligible`, and `BuildTelemetryRow` so O(1) `columnar_order_by` changes take effect immediately with zero `SidecarDdlOp` churn.
6. **`ALTER TABLE ... DROP COLUMN c` Dependency Guard (`src/ddl/alter_table_executor.cpp`)**:
   - Before dropping column `col` (on standalone, child, or partitioned parent), check if `table.columnar_replica.has_value()` and `col.col_id` is in `table.columnar_replica->order_by_col_ids` (and for partitioned parents, also check if any child overrode `columnar_order_by` to include `col.col_id`).
   - If referenced, fail fast with `SQLSTATE 2BP01` (`DEPENDENT_OBJECTS_STILL_EXIST`):
     `"cannot drop column \"<col>\" of table \"<table>\" because columnar_order_by depends on it; run ALTER TABLE ... RESET (columnar_order_by) first"`.

### 3.3 `pg_catalog` Observability (`src/catalog/pg_catalog/`)

1. **`pg_catalog.pg_class.reloptions` (`pg_live_catalog_tables.cpp`)**:
   - When `tbl.columnar_replica.has_value() && !tbl.columnar_replica->order_by_col_ids.empty()`, format `columnar_order_by=<col1>[, <col2> DESC, ...]` by looking up each `col_id` in `tbl.columns` (quoting identifiers containing uppercase/spaces/special chars) and append to `reloptions`.
2. **`pg_catalog.rocksql_columnar_replicas` & `ColumnarReplicaTelemetryRow` (`src/common/obs/engine_telemetry.hpp`, `src/catalog/pg_catalog/pg_live_catalog_runtime.cpp`)**:
   - Add three backward-compatible trailing columns to `ColumnarReplicaTelemetryRow` and `pg_catalog.rocksql_columnar_replicas`:
     - `order_by` (`TEXT`): formatted sort key (e.g. `"device_id, ts DESC"`, or `""` when unset).
     - `sorted_segments` (`INT8`): count of active segments with `is_sorted == true`.
     - `ledger_segments` (`INT8`): count of active committed entries in `PaxSegmentLedger` for `table->pax_ledger_artifact_id` (`0` for `REPLICA` tables; populated seamlessly in Stages 2B/2C).
   - Verify any existing tests querying `SELECT * FROM pg_catalog.rocksql_columnar_replicas` by column count and update assertions cleanly if needed.

---

## 4. Component 2: `.pax` Format Extensions (`PaxSegmentFooterPb` Tags 10..13) & `uses_ledger_commit_ts`

### 4.1 `src/columnar/proto/columnar.proto` Extensions

Append four strictly fresh proto3 tags `10..13` to `PaxSegmentFooterPb` (tags `1..9` untouched):

```protobuf
message PaxSegmentFooterPb {
  // Existing tags 1..9 unchanged
  repeated uint32 order_by_col_ids = 10;
  repeated bool order_by_desc = 11;
  bool is_sorted = 12;
  bool uses_ledger_commit_ts = 13;  // True for authoritative direct-write segments
}
```

### 4.2 `src/columnar/pax_format.hpp` C++ Extensions

1. **`PaxSegmentFooter`**:
   ```cpp
   std::vector<uint32_t> order_by_col_ids;
   std::vector<bool> order_by_desc;
   bool is_sorted = false;
   bool uses_ledger_commit_ts = false;
   ```
   - `pax_encoder.cpp` validates on decode: `order_by_col_ids.size() == order_by_desc.size()` (else `DATA_CORRUPTED`).
2. **`PaxWriterOptions`**:
   ```cpp
   std::vector<uint32_t> order_by_col_ids;
   std::vector<bool> order_by_desc;
   bool is_sorted = false;
   bool uses_ledger_commit_ts = false;
   ```
3. **`PaxSegmentMeta`**:
   ```cpp
   bool is_sorted = false;
   // Persistent `ColumnDef::col_id` of `order_by_col_ids[0]` used to encode
   // `min_order_key` / `max_order_key` (`0` when unsorted or no valid ZoneMap).
   uint32_t order_by_col_id = 0;
   // Capped 128-byte MemComparable ascending min/max bounds across all RowGroups
   // for `order_by_col_id` when `is_sorted == true` and every RowGroup has
   // a valid non-NULL ZoneMap on `order_by_col_id` (empty otherwise).
   std::string min_order_key;
   std::string max_order_key;
   ```
   - **Important detail on `min_order_key` / `max_order_key`**: Always store **MemComparable ASCENDING** (`KeyCodec::EncodeValueAsc`) min and max bounds across all non-NULL values of `order_by_col_ids[0]` (identical to `ColumnZoneMap::{min_encoded_key, max_encoded_key}`!), regardless of whether `order_by_desc[0]` is `true` or `false`!
     - Why: Existing ZoneMap predicate evaluation (`CanPruneRowGroup` / `PushedColumnPredicate`) compares against MemComparable ascending bounds (`KeyCodec::EncodeValueAsc`). Storing ascending `[min_order_key, max_order_key]` guarantees segment-level pruning reuses the exact same predicate comparison logic with zero direction-inversion bugs!
     - Computation in `PaxSegmentWriter::Finish()`: when `options_.is_sorted && !options_.order_by_col_ids.empty()`, scan `row_groups_` for `col_id = options_.order_by_col_ids[0]`: if every non-empty RowGroup has `chunk->zone_map.has_zone_map == true` and at least one RowGroup has `has_non_null == true`, set `meta.min_order_key = min(rg.min_encoded_key)` and `meta.max_order_key = max(rg.max_encoded_key)` (already guaranteed `<= 128` bytes by `kMaxZoneMapKeyBytes`). If any RowGroup had `has_zone_map == false` (a wide `>128B` value) or any NULL exists?
     - **NULL Safety Invariant**: If `order_by_col_ids[0]` contains any SQL NULL in the segment (`any_rg_null_count > 0`), `min_order_key`/`max_order_key` still tightly bound all non-NULL values, and segment-level pruning MUST NOT prune an `IS NULL` predicate (or `IS NOT DISTINCT FROM NULL`), matching `ColumnZoneMap`'s exact NULL semantics! Specifically:
       - Segment-level pruning from `PaxLedgerEntry` (before opening the `.pax` file) ONLY prunes **strictly non-NULL predicates** (`=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, `IN` without NULL, `RuntimeFilter` without NULL), which can NEVER match SQL NULL rows!
       - Segment-level pruning on an already-opened `PaxSegmentReader` ALSO knows exact `total_null_count` across `row_groups_` and can prune `IS NULL` when `total_null_count == 0` and `IS NOT NULL` when `total_null_count == total_rows`.

### 4.3 `uses_ledger_commit_ts = true` Fast-Path Contract

1. **Writer (`PaxSegmentWriter`)**:
   - When `options_.uses_ledger_commit_ts == true`:
     - `InitColumnBuffers()` omits the `kSystemCommitTsColId` buffer completely (0 memory, 0 bytes on disk!).
     - `AppendRow()` / `AppendBatch()` ignores the `commit_ts` parameter (does not track `min_commit_ts_` / `max_commit_ts_`; footer writes `min_commit_ts = 0`, `max_commit_ts = 0`, `uses_ledger_commit_ts = true`).
2. **Reader (`PaxSegmentReader`)**:
   - `DecodeMiniBlockCommitTs(rg_idx, mb_idx, out_ts, bytes_read_out, scratch, uint64_t ledger_commit_ts = 0)`:
     - When `footer_.uses_ledger_commit_ts == true`: performs ZERO disk I/O (`*bytes_read_out` unchanged) and executes `out_ts->assign(mb_rows, ledger_commit_ts)`!
     - When `footer_.uses_ledger_commit_ts == false`: decodes `kSystemCommitTsColId` Mini-Block identically to today.
3. **Scan Session (`ColumnarScanSession`)**:
   - For ledger-backed segments where `seg.uses_ledger_commit_ts == true`:
     - Segment-level visibility is already proven at `Open()` (`seg.created_commit_ts <= read_ts`, or uncommitted RYOW segment owned by `txn_`).
     - Therefore `AdvanceRowGroupMiniBlock()` **skips decoding `kSystemCommitTsColId` entirely** and treats all `mb_rows` as MVCC-visible (0 bytes read, 0 per-row timestamp comparisons!).

---

## 5. Component 3: `PaxClusteringSorter` & `ColumnarReplica` Integration

### 5.1 `PaxClusteringSorter` (`src/columnar/pax_clustering_sorter.{hpp,cpp}`)

A standalone, reusable clustering sorter in `src/columnar/` (used in Stage 2A by `ColumnarReplica` flush/backfill/compact, in Stage 2B by `HOT -> COLD` sealing & patch re-compaction, and in Stage 2C by bulk direct-to-PAX & `L2_OLAP` compaction).

#### Public API
```cpp
struct PaxClusteringSortOptions {
  std::vector<uint32_t> order_by_col_ids;
  std::vector<bool> order_by_desc;

  // Soft in-memory buffer ceiling before spilling a sorted run to
  // `SortedSpillFile` (default 32 MiB; further clamped by `memory_pool`).
  uint64_t memory_budget_bytes = 32ULL * 1024ULL * 1024ULL;

  // Optional spill directory & engine for external k-way merge fallback.
  // When empty/null, sorts entirely in memory (bounded by `memory_pool`).
  std::string spill_dir;
  SpillEngine* spill_engine = nullptr;
  RootMemoryPool* memory_pool = nullptr;

  // Optional cooperative scheduler + cancellation check for L2_OLAP tasks.
  CooperativeScheduler* scheduler = nullptr;
  const std::atomic<bool>* stop_flag = nullptr;
};

// Optional origin tag carried intact through in-memory and spilled sorts so
// `ColumnarReplica::Compact()` can build exact `old_to_new` delete-map
// remappings after rows are reordered!
struct PaxSortRowOrigin {
  uint32_t src_seg_idx = 0;
  uint64_t src_gid = 0;
};

class PaxClusteringSorter {
 public:
  PaxClusteringSorter(std::shared_ptr<const TableCatalogEntry> table,
                      PaxClusteringSortOptions options);
  ~PaxClusteringSorter() noexcept;

  // Validates `order_by_col_ids` against `table->columns`, builds fast column
  // index mapping, and prepares memory reservation.
  [[nodiscard]] Status Init();

  // Buffers one row (with optional `origin` for compaction delete remapping).
  // Automatically sorts and flushes an immutable run to `SortedSpillFile`
  // whenever buffered bytes exceed the effective memory budget.
  [[nodiscard]] Status AppendRow(std::string_view pk_bytes, uint64_t commit_ts,
                                 std::span<const Value> values,
                                 PaxSortRowOrigin origin = {});

  // Buffers a vectorized `DataChunk` batch (extracting sort keys per row
  // without full-row `Value` vector allocation when possible).
  [[nodiscard]] Status AppendBatch(
      const DataChunk& chunk, std::span<const std::string_view> pk_bytes,
      std::span<const uint64_t> commit_ts,
      std::span<const PaxSortRowOrigin> origins = {});

  // Sorts remaining in-memory rows (or executes k-way merge across all spilled
  // runs + in-memory tail via `SpillMergeCursor`) and streams all rows in
  // global ascending sort-key order into `writer`.
  // Invokes optional `on_row_emitted(origin, new_gid)` for each row written.
  [[nodiscard]] Status DrainTo(
      PaxSegmentWriter* writer,
      const std::function<void(PaxSortRowOrigin origin, uint64_t new_gid)>&
          on_row_emitted = nullptr);

  // Discards buffered rows, unlinks any spill file, and releases all tracked
  // `COLUMNAR_CACHE` memory. Idempotent.
  void Reset() noexcept;

  [[nodiscard]] uint64_t total_rows() const noexcept { return total_rows_; }
  [[nodiscard]] bool did_spill() const noexcept { return spill_file_.HasRuns(); }
};
```

#### Composite Sort Key & Spill Payload Layout
1. **Composite Sort Key (`key_bytes`)**:
   - For `k = 0 .. order_by_col_ids.size() - 1`:
     - If `!order_by_desc[k]`: `KeyCodec::EncodeValueAsc(val_k, &sort_key)`
     - If `order_by_desc[k]`: `KeyCodec::EncodeValueDesc(val_k, &sort_key)`
   - Tie-breaker suffix: append `pk_bytes` (raw MemComparable PK bytes, ensuring strict deterministic total order across identical clustering keys).
   - **Duplicate Sort Key Handling in `SortedSpillFile`**:
     - Note: in `append_only` tables without PK (or keyless tables), `pk_bytes` is the unique 8-byte `_rowid` (unique per row!). Even if two rows in a unit test share identical `(sort_key, pk_bytes)`, `SpillMergeCursor` with `MergeOrder::OLDEST_FIRST` emits **every** duplicate record (Wait: verify `SpillMergeCursor` does NOT deduplicate identical keys! Let's check during planning — if `SpillMergeCursor` deduplicates identical keys, appending a monotonic 8-byte big-endian `seq_no` tie-breaker guarantees 100% unique sort keys with zero risk of silent deduplication!).
     - **Design Rule**: Always append `binary_codec::AppendU64Be(&sort_key, next_seq_no_++)` after `pk_bytes`! Cost: 8 bytes per key; guarantees **strictly unique keys** across all runs so `SortedSpillFile` / `SpillMergeCursor` can NEVER lose or deduplicate two rows!
2. **Compact Row Payload (`payload_bytes`, used both in memory and in `SortedSpillFile` values)**:
   - `[commit_ts: u64 LE][src_seg_idx: u32 LE][src_gid: u64 LE][pk_len: u32 LE][pk_bytes][RowCodec::EncodeRow(table->schema_version, values)]`
   - Why reuse `RowCodec::EncodeRow`?
     - Zero custom binary value serializer! Handles all 17+ RockSQL types (including `NUMERIC`, `INTERVAL`, `UUID`, `JSONB`, `ARRAY`, `COMPOSITE`, `VECTOR`, `GEOMETRY`, NULL bitmaps, schema evolution) out of the box with bit-identical fidelity!
     - On `DrainTo()`, `RowCodec::DecodeRowInto(payload, table, &row_values)` decodes into one reusable `std::vector<Value>` scratch buffer and feeds `writer->AppendRow(pk, commit_ts, row_values)` (or batches into a reusable 4K `DataChunk` for `writer->AppendBatch(...)`).
3. **Memory Accounting**:
   - Tracks in-memory buffer bytes against `RootMemoryPool` under `MemoryPoolKind::COLUMNAR_CACHE` (identical to `PaxSegmentWriter`).
   - Checks `memory_pool->TryReserve(MemoryPoolKind::COLUMNAR_CACHE, delta)` — if either `buffered_bytes_ >= options_.memory_budget_bytes` OR `TryReserve` hits soft pressure (when `spill_dir` is configured), immediately sorts the current in-memory run, flushes it via `spill_file_.AppendSortedRun(...)`, clears the in-memory vectors, and releases the reservation back to 0!
   - Cooperative yields: during `Append*` and `DrainTo()`, checks `stop_flag` and calls `CooperativeScheduler::MaybeYield()` every 4,096 rows so `L2_OLAP` sorts never starve `L0_OLTP`.

### 5.2 Integration Across `ColumnarReplica` Paths (`src/columnar/columnar_replica.cpp`)

All three `.pax` production paths in `ColumnarReplica` adopt `PaxClusteringSorter` cleanly when `!table->columnar_replica->order_by_col_ids.empty()`:

1. **`FlushDelta(table, storage)`**:
   - Reads `order_by_col_ids` / `order_by_desc` from the **live `table->columnar_replica`** (not stale `spec_`), so online `ALTER TABLE SET/RESET (columnar_order_by ...)` takes effect immediately on the very next flush!
   - When `order_by_col_ids` is non-empty: passes `DeltaStore` rows through `PaxClusteringSorter` -> `PaxSegmentWriter` (with `options.is_sorted = true`, `options.order_by_col_ids`, `options.order_by_desc`).
   - When `order_by_col_ids` is empty: streams directly into `PaxSegmentWriter` as today (zero overhead!).
2. **`BuildSegmentsFromStorage(table, storage, snapshot_ts, ...)`** (used by `OnReplicaCommitted`, `RebuildFromStorage`, `PrebuildReplicaSnapshotToDir`):
   - When `order_by_col_ids` is non-empty: streams RocksDB snapshot rows through `PaxClusteringSorter` (with `spill_dir` configured from `ColumnarManager` so large initial backfills spill safely if needed!) -> `PaxSegmentWriter`.
3. **`Compact(table, fetch_latest_table, ...)`**:
   - Reads live `order_by_col_ids` / `order_by_desc` from `table->columnar_replica` (captured at Phase 1; also checks in Phase 3 that `order_by_col_ids`/`order_by_desc` did not change concurrently — or if changed, aborts compaction cleanly just like `schema_version` change).
   - When `order_by_col_ids` is non-empty:
     - Phase 2 feeds every surviving row from `base_segments[s]` into `PaxClusteringSorter` with `PaxSortRowOrigin{static_cast<uint32_t>(s), old_gid}`.
     - `sorter.DrainTo(&writer, [&](PaxSortRowOrigin origin, uint64_t new_gid) { old_to_new[origin.src_seg_idx].emplace(origin.src_gid, new_gid); })` populates the exact post-sort `old_to_new` map!
     - Phase 3 carries over every concurrent `SegmentDeleteMap` deletion arriving during Phase 2 into `new_del_map` via `old_to_new[s][old_gid]` — 100% lossless even after full global reordering and disk spill!
4. **Compaction Eligibility & Live Spec Sync (`IsCompactionEligible`) [Settled Call]**:
   - Extend `ColumnarReplica::IsCompactionEligible(safe_gc_ts, min_segments, delete_ratio_threshold, const ColumnarReplicaSpec* live_spec = nullptr)` so that when `live_spec` (falling back to `snap->spec`) has a non-empty `order_by_col_ids`, any segment in `snap->segments` whose `Footer()` has `!is_sorted || order_by_col_ids != live_spec->order_by_col_ids || order_by_desc != live_spec->order_by_desc` makes the replica compaction-eligible immediately.
   - Consequence: after online `ALTER TABLE t SET (columnar_order_by = 'col1')`, bare `VACUUM;` (synchronous) and background `L2_OLAP` MVCC GC automatically re-cluster stale/unsorted segments into a sorted segment without requiring new `VACUUM <table>` SQL syntax in Stage 2A. Once all segments match the live sort key, eligibility returns to normal `(segment_count, delete_ratio)` thresholds (zero compaction loops).
   - `BuildTelemetryRow` already accepts `latest_table` (`columnar_replica.hpp:255`) and reads live `order_by_col_ids` / `order_by_desc` alongside `sorted_segments` (`seg->reader->Footer().is_sorted`).

### 5.3 Segment-Level Pruning in `PaxSegmentReader` & `ColumnarScanSession`

1. **`PaxSegmentReader::CanPruneSegment`** (`src/columnar/pax_segment_reader.{hpp,cpp}`):
   - Evaluates a segment-level `ColumnZoneMap` synthesized for `footer_.order_by_col_ids[0]` (when `footer_.is_sorted && !footer_.order_by_col_ids.empty()`) against `pushed_predicates` and `pushed_rfs`, returning `ZoneMapPruneResult` (`KEEP`, `PRUNED_BY_PREDICATE`, `PRUNED_BY_RUNTIME_FILTER`).
2. **Pre-Open Ledger Segment Pruning Helper** (`CanPruneSortedSegmentByLedgerBounds` in `src/columnar/pax_segment_reader.hpp`):
   - Evaluates `PaxLedgerEntry::{is_sorted, order_by_col_id, min_order_key, max_order_key}` against strictly non-NULL pushed predicates / RFs targeting **`entry.order_by_col_id`** (NEVER the table's possibly-reconfigured live `order_by_col_ids[0]`!) **before even opening or touching the `.pax` file on disk**! If `entry.order_by_col_id == 0` or `min_order_key.empty()` or `max_order_key.empty()`, returns `KEEP` cleanly.
3. **`ColumnarScanSession::Open()` Authoritative Ledger Dispatch & RYOW Contract [Settled Call]**:
   - `ColumnarScanSession::Open(req)` inspects `table_`:
     - **Replica path** (`table_->HasReadyColumnarReplica()`): existing `ColumnarReplica` scan (with `ReplicaSnapshot`, `DeltaStore`, `TxnWriteBuffer` `ryow_overlay_`, and silent `NeedsRowStoreFallback()`), upgraded with `PaxSegmentReader::CanPruneSegment` segment-level pruning.
     - **Authoritative Ledger path (`OpenLedger(req)`)** (dispatched automatically when `table_->pax_ledger_artifact_id != 0 && !table_->HasReadyColumnarReplica()` — which directly matches Stage 2B `COLD` partitions, Stage 2C `APPEND_ONLY` tables, and Stage 2A authoritative ledger tests):
       - Registers mandatory `SERIALIZABLE` SSI table read range lock strictly BEFORE pruning (identical to Rule 1).
       - **Never sets `NeedsRowStoreFallback()`**: authoritative PAX segments have no fallback row store; any missing or corrupt committed `.pax` file fails closed with `DATA_CORRUPTED`.
       - Pins segments via `ColumnarManager::PinLedgerSegments(table_->pax_ledger_artifact_id, read_ts_, txn_, &pushed_predicates_, &pushed_rfs_, table_.get(), &ledger_segments_pruned)` (which includes both committed visible ledger entries AND uncommitted same-txn `TxnPaxWriteBuffer`/`TxnDdlJournal` `REGISTER_SEGMENT` RYOW `.pax` files, with pre-open `CanPruneSortedSegmentByLedgerBounds` pruning!).
       - Scans ONLY pinned ledger/RYOW `.pax` segments (zero `DeltaStore`, zero `TxnWriteBuffer` `cf_data` overlay in Stage 2A — `S_patch` cold-tombstone merging attaches in Stage 2B and `S_stage` micro-batch merging attaches in Stage 2C).
       - For any segment with `entry.uses_ledger_commit_ts == true`, short-circuits per-row `_commit_ts` decoding completely (O(1) segment-level MVCC visibility).
   - Before adding a segment's RowGroups to `morsels_`, checks segment-level pruning: if pruned, skips ALL RowGroups of that segment and increments `TableScanTelemetry::segments_pruned` (surfaced in `EXPLAIN ANALYZE` alongside `RowGroups Pruned`).

---

## 6. Component 4: `cf_sys` `PaxSegmentLedger` & `CatalogStore` Ownership

### 6.1 `cf_sys` Key Layout, Allocator & Protobuf Schema

1. **Key Format (`PaxSegmentLedger::LedgerKey(uint64_t artifact_id, uint64_t segment_id)`)**:
   - Prefix: `"pax_seg:"`
   - Full key: `"pax_seg:" + 10-digit zero-padded decimal artifact_id + ":" + 20-digit zero-padded decimal segment_id` (e.g., `"pax_seg:0000000007:00000000000000000042"`).
   - Artifact scan prefix: `"pax_seg:" + 10-digit zero-padded artifact_id + ":"`.
   - Note: `artifact_id` uses `%010llu` (handles up to `9,999,999,999` artifacts; if ever `>= 10^10` we can format `%020llu` — wait: why not use `%020llu` for BOTH `artifact_id` and `segment_id` from day 1?!).
   - **Refinement**: Format `"pax_seg:%020llu:%020llu"` (50 bytes)! Zero width overflow across full `uint64_t` range and 100% exact lexicographical order by `(artifact_id, segment_id)`!
2. **Monotonic Segment ID Allocator (`SequenceManager`)**:
   - Add 8th chunked monotonic ID counter in `SequenceManager` (`src/catalog/sequence_manager.{hpp,cpp}`):
     - Key: `kNextPaxSegmentIdKey = "seq:next_pax_segment_id"` (chunk size `64`, `uint64_t`, starting at `1`, persisted to `cf_sys` on chunk rollover under `id_mu_`).
     - Exposed via `Catalog::AllocatePaxSegmentId() -> Result<uint64_t>`.
3. **Protobuf Schema (`src/catalog/proto/catalog.proto`)**:
   ```protobuf
   message PaxLedgerEntryPb {
     uint64 artifact_id = 1;
     uint64 segment_id = 2;
     uint32 table_id = 3;
     uint32 storage_id = 4;
     string pax_filename = 5;
     uint64 row_count = 6;
     uint64 file_size_bytes = 7;
     uint64 created_commit_ts = 8;
     uint64 retired_commit_ts = 9;
     bool is_sorted = 10;
     bytes min_order_key = 11;
     bytes max_order_key = 12;
     uint32 schema_version = 13;
     bool uses_ledger_commit_ts = 14;
     uint32 order_by_col_id = 15;  // Col ID whose ascending bounds are in min/max_order_key (0 if unsorted)
   }
   ```
   - Tag `14` (`uses_ledger_commit_ts`): persists directly in the ledger entry so `ColumnarScanSession` knows before reading Mini-Blocks whether the segment uses `created_commit_ts` as a constant.
   - Tag `15` (`order_by_col_id`): pins the exact `ColumnDef::col_id` that `min_order_key` / `max_order_key` were encoded for, guaranteeing pre-open ledger segment pruning stays 100% sound even after online `ALTER TABLE SET (columnar_order_by = '<different_col>')`!
   - Codec functions `EncodePaxLedgerEntry(const PaxLedgerEntry&)` and `DecodePaxLedgerEntry(std::string_view)` live in `src/catalog/catalog_codec_partition.cpp` (already in Rule 2g allowlist!).

### 6.2 `PaxSegmentLedger` Engine (`src/catalog/pax_segment_ledger.{hpp,cpp}`)

Owned by `Catalog` (alongside `SequenceManager`, `StatsManager`, `DeferredDropQueue`, `CatalogStore`), exposed via `Catalog::pax_segment_ledger()`.

```cpp
class PaxSegmentLedger {
 public:
  static constexpr size_t kNumStripes = 64;
  static constexpr std::string_view kKeyPrefix = "pax_seg:";

  explicit PaxSegmentLedger(RocksEngine* engine, bool sync_wal) noexcept;

  [[nodiscard]] static std::string EncodeKey(uint64_t artifact_id,
                                             uint64_t segment_id);
  [[nodiscard]] static bool ParseKey(std::string_view key,
                                     uint64_t* artifact_id_out,
                                     uint64_t* segment_id_out) noexcept;

  // Loads all `cf_sys["pax_seg:*"]` entries into the 64-stripe in-memory map
  // during `Catalog::Load()`. Validates key/value consistency (fail-closed on
  // corrupt protobuf).
  [[nodiscard]] Status Load();

  // Lock-free-friendly (`shared_lock` on 1 of 64 stripes) MVCC snapshot lookup:
  // returns committed entries for `artifact_id` sorted ascending by
  // `segment_id` satisfying:
  //   `created_commit_ts <= read_ts &&
  //    (retired_commit_ts == 0 || retired_commit_ts > read_ts)`.
  [[nodiscard]] std::vector<PaxLedgerEntry> GetActiveSegments(
      uint64_t artifact_id, uint64_t read_ts) const;

  // Returns ALL entries (active + retired) for `artifact_id` (used by
  // `ColumnarManager::RecoverOnOpen()` and telemetry).
  [[nodiscard]] std::vector<PaxLedgerEntry> GetAllEntries(
      uint64_t artifact_id) const;

  // Returns all distinct `artifact_id`s currently present in the ledger.
  [[nodiscard]] std::vector<uint64_t> GetAllArtifactIds() const;

  // Returns the count of currently active (`retired_commit_ts == 0`) ledger
  // segments for `artifact_id` (telemetry fast path).
  [[nodiscard]] size_t ActiveSegmentCount(uint64_t artifact_id) const;

  // Encodes `ops` into `cf_sys` writes inside `batch` with `commit_ts`:
  //   - `REGISTER_SEGMENT`: validates `(artifact_id, segment_id)` is not
  //     already registered, writes `PaxLedgerEntryPb` with
  //     `created_commit_ts = commit_ts, retired_commit_ts = 0`.
  //   - `RETIRE_SEGMENT`: looks up existing active entry (`retired_commit_ts ==
  //     0`), fails with `40001 SERIALIZATION_FAILURE` if already retired or
  //     absent (preventing double-compaction races!), writes updated
  //     `PaxLedgerEntryPb` with `retired_commit_ts = commit_ts`.
  [[nodiscard]] Status StageOpsIntoBatch(
      std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts,
      StorageWriteBatch* batch) const;

  // Publishes durably committed `ops` into the in-memory 64-stripe cache.
  // Acquires affected stripes in strictly ascending stripe index order.
  // MUST be called strictly AFTER WAL write/sync succeeds and strictly BEFORE
  // `watermark_->Complete()`.
  void PublishCommittedOps(std::span<const StagedPaxSegmentOp> ops,
                           uint64_t commit_ts);

  // Purges all ledger entries with `retired_commit_ts > 0 && retired_commit_ts
  // <= safe_gc_ts` (or ALL `retired_commit_ts > 0` when `reclaim_all_retired`
  // is true during startup `RecoverOnOpen()`):
  //   1. Durably deletes their `cf_sys["pax_seg:..."]` keys via one batch.
  //   2. Removes them from the in-memory stripes.
  //   3. Invokes `unlink_cb(artifact_id, segment_id, pax_filename)` for each
  //      reclaimed segment strictly AFTER step 1 & 2 (so a crash between step 1
  //      and step 3 leaves an unregistered file swept cleanly on next reopen).
  [[nodiscard]] Result<size_t> ReclaimRetiredSegments(
      uint64_t safe_gc_ts,
      const std::function<void(uint64_t artifact_id, uint64_t segment_id,
                               std::string_view pax_filename)>& unlink_cb,
      bool reclaim_all_retired = false);

  // Immediately retires all active ledger segments belonging to `artifact_id`
  // inside a barrier DDL transaction (helper for `DROP TABLE` / `TRUNCATE` /
  // `COLD -> HOT` thaw in Stages 2B/2C).
  [[nodiscard]] std::vector<StagedPaxSegmentOp> BuildRetireAllOpsForArtifact(
      uint64_t artifact_id) const;

 private:
  struct alignas(64) Stripe {
    mutable std::shared_mutex mu;
    ankerl::unordered_dense::map<uint64_t, std::vector<PaxLedgerEntry>>
        by_artifact;
  };

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  std::array<Stripe, kNumStripes> stripes_;
};
```

#### Concurrent Compaction Race Guard (`RETIRE_SEGMENT` Validation)
Notice the built-in optimistic concurrency guard in `StageOpsIntoBatch()`:
- If two background compaction workers raced to compact the same `segment_id`, the first commits and sets `retired_commit_ts = T1`; when the second enters `ExecuteBarrierDdlCommit` and calls `StageOpsIntoBatch()`, `RETIRE_SEGMENT` sees `retired_commit_ts != 0` and immediately returns `40001 SERIALIZATION_FAILURE` (unlinking the losing worker's newly built merged `.pax` file cleanly!).
- Furthermore, if a single transaction both `REGISTER_SEGMENT(id)` and `RETIRE_SEGMENT(id)` for the same `segment_id` (e.g. bulk insert + truncate in the same explicit txn), `StageOpsIntoBatch` handles intra-txn cancellation cleanly (skipping persistence of the dead segment and letting the abort/post-commit cleanup unlink the file).

---

## 7. Component 5: Dual-Path Transactional Commit, Savepoints, SSI & Orphan Cleanup (`src/txn/`)

### 7.1 `TxnPaxWriteBuffer` (`src/txn/txn_pax_write_buffer.hpp`)

Pure POD/value header in `src/txn/` (zero `catalog/` or `columnar/` includes):

```cpp
enum class PaxLedgerOpKind : uint8_t {
  REGISTER_SEGMENT = 0,
  RETIRE_SEGMENT = 1,
};

struct StagedPaxSegmentOp {
  PaxLedgerOpKind op = PaxLedgerOpKind::REGISTER_SEGMENT;
  uint64_t artifact_id = 0;
  uint64_t segment_id = 0;
  uint32_t table_id = 0;
  uint32_t storage_id = 0;
  std::string pax_filename;
  // Absolute path to the pre-written `.pax` file on disk for immediate orphan
  // `unlink()` on `RollbackStatement()`, `RollbackToSavepoint()`, or `Abort()`.
  // Empty for `RETIRE_SEGMENT` ops.
  std::string staging_file_path;
  uint64_t row_count = 0;
  uint64_t file_size_bytes = 0;
  bool is_sorted = false;
  bool uses_ledger_commit_ts = false;
  uint32_t order_by_col_id = 0;  // Col ID for min_order_key / max_order_key (0 if unsorted)
  std::string min_order_key;
  std::string max_order_key;
  uint32_t schema_version = 1;
};
```

**Two-Tier Statement / Savepoint Lifecycle on `TxnPaxWriteBuffer`**:
- `stmt_ops_`: ops staged during the currently executing SQL statement (invisible to RYOW reads until `CommitStatement()`, preventing Halloween anomalies!).
- `committed_ops_`: ops from completed statements within this transaction (visible to RYOW scans via `CommittedOps()`, rolled back to `savepoint_watermarks_.back()` on `RollbackToSavepoint()`).
- **Orphan File Cleanup Rule**:
  - `RollbackStatement(orphans_out)`: appends `staging_file_path` of every `REGISTER_SEGMENT` in `stmt_ops_` to `orphans_out`, clears `stmt_ops_`.
  - `RollbackToSavepoint(orphans_out)`: first unwinds `stmt_ops_`, then unwinds `committed_ops_` back to watermark, appending all unwound `REGISTER_SEGMENT` `staging_file_path`s to `orphans_out`.
  - `TakeAllUncommittedOrphanPaths(orphans_out)`: invoked on `TxnManager::Abort()` and `~Transaction()` to collect every `REGISTER_SEGMENT` `staging_file_path` in both `stmt_ops_` and `committed_ops_`.
  - `Transaction` immediately invokes its injected `PaxOrphanCleanupCallback(paths)` (wired by `Database` to unlink files best-effort — or default `std::filesystem::remove` if no custom callback is installed) so rolled-back `.pax` files never accumulate disk space during long-lived server runs!

**`TxnDdlJournal` Extension (`src/txn/txn_ddl_journal.hpp`)**:
- Add `std::vector<StagedPaxSegmentOp> pax_segment_ops_;` plus `size_t pax_segment_ops_len` in `SavepointMark`.
- `Empty()` returns `false` when `!pax_segment_ops_.empty()` (ensuring barrier commit path!).
- `RollbackToSavepoint()` / `Clear()` also collect unwound `REGISTER_SEGMENT` `staging_file_path`s for immediate orphan unlink.

### 7.2 Three `TxnManager` Commit Paths & Linearizability Guarantee

`TxnManager` exposes two lightweight injected callbacks wired once by `Database` (preserving `txn -> catalog` isolation, identical to `SetPostCommitMutationCallback` / `SetPostCommitSidecarDdlCallback`):

```cpp
using StagePaxLedgerOpsCallback =
    std::function<Status(std::span<const StagedPaxSegmentOp> ops,
                         uint64_t commit_ts, StorageWriteBatch* batch)>;
using PublishPaxLedgerOpsCallback =
    std::function<void(std::span<const StagedPaxSegmentOp> ops,
                       uint64_t commit_ts)>;
using PaxOrphanCleanupCallback =
    std::function<void(std::span<const std::string> orphan_paths)>;
```

#### Exact Commit Path Routing (`TxnManager::Commit`)
1. **Read-Only Guard**: If `txn->is_read_only()` and (`!txn->write_buffer_.Empty()` || `!txn->ddl_journal_.Empty()` || `!txn->pax_write_buffer_.Empty()`), reject with `25006` (`READ_ONLY_SQL_TRANSACTION`).
2. **Net-Empty Fast Path**: Only skip the commit pipeline when `write_buffer_.Empty() && ddl_journal_.Empty() && pax_write_buffer_.Empty()`.
3. **`has_ddl` Classification**:
   - `const bool has_ddl = txn->HasMetaWrites() || !txn->ddl_journal_.Empty();`
   - **Crucially**, `!txn->pax_write_buffer_.Empty()` does **NOT** set `has_ddl = true`!
4. **Path 1 — Non-Barrier Coalesced DML Group Commit (`!has_ddl && !is_spilled`, `ExecuteDmlGroupBatch`)**:
   - **Stage 1**:
     - For each accepted txn in the batch with `!txn->pax_write_buffer_.Empty()`:
       - Validate `stage_pax_ledger_cb_` is installed; invoke `stage_pax_ledger_cb_(ops, commit_ts, &group_batch)` to append `cf_sys["pax_seg:..."]` into the **same** coalesced `StorageWriteBatch` as all concurrent OLTP `cf_data` writes and `meta:last_commit_ts`.
       - Record `batch_written_table_max_ts[op.table_id] = max(..., commit_ts)` (so `TableWriteTsTracker::HasWritesAfter()` stays exact!).
       - Add `op.table_id` to `item.escalated_write_tables` for `SERIALIZABLE` SSI (so `SsiManager` detects rw-antidependency cycles with concurrent `SERIALIZABLE` scans holding `SIReadLock` on `op.table_id`!).
       - Record `{commit_ts, ops}` in `batch_pax_publish_items`.
   - **Stage 2**: Shared `SyncWAL()`.
   - **Stage 3 (under `publish_mu_`)**:
     - On WAL failure / `wal_sync_poisoned_`: skip publication (orphan `.pax` files remain unlinked on abort/reopen).
     - On WAL success:
       1. `table_write_ts_tracker_->RecordTableWrite(...)`
       2. `for (auto& [ts, ops] : batch_pax_publish_items) publish_pax_ledger_cb_(ops, ts);` (**strictly BEFORE `watermark_->Complete()`!**)
       3. `watermark_->Complete(first_ts, accepted_count);`
       4. `ssi_manager_->FinalizeCommitBatch(...)`
       5. `ChangeStream::Publish(...)`
5. **Path 2 — Barrier DDL / Compaction Commit (`has_ddl`, `ExecuteBarrierDdlCommit`)**:
   - Collects merged ops from BOTH `txn->pax_write_buffer_.CommittedOps()` and `txn->ddl_journal_.pax_segment_ops()` (skipping any `REGISTER_SEGMENT` for a `table_id` present in `ddl_journal_.dropped_data_prefixes()` — e.g., if a table was created, bulk-loaded, and dropped in the same transaction — and scheduling its file for post-commit unlink!).
   - Stages them into `batch` inside `CatalogStore::ValidateStageAndCommitDdl()` (which calls `pax_ledger_->StageOpsIntoBatch(merged_ops, effective_commit_ts, batch)`).
   - Inside `write_and_publish_fn`, strictly AFTER durable `WriteBatch` succeeds and strictly BEFORE `watermark_->Complete(effective_commit_ts, 1)`, invokes `publish_pax_ledger_cb_(merged_ops, effective_commit_ts)`.
   - Also records `op.table_id` into `TableWriteTsTracker` and `SsiManager` `escalated_write_tables`!
6. **Path 3 — Spilled Large-Transaction Chunked Commit (`!has_ddl && is_spilled`, `ExecuteLargeTxnChunkedCommit`)**:
   - Stages `txn->pax_write_buffer_.CommittedOps()` into a dedicated `pax_final_batch` appended into `CommitChunkedWriteStream`'s **final atomic chunk** (the exact chunk carrying `meta:last_commit_ts` and deleting `pending_large_txn:*`).
   - Invokes `publish_pax_ledger_cb_` strictly AFTER the final chunk's durable `WriteBatch` succeeds and strictly BEFORE `watermark_->Complete()`.
   - Result: Even a spilled multi-GB OLTP + PAX cross-table transaction is 100% atomic across `SIGKILL`!

---

## 8. Component 6: `ColumnarManager` Ledger Reader Cache, Recovery & MVCC GC

### 8.1 Authoritative Ledger Reader Cache (`src/columnar/columnar_manager.{hpp,cpp}`)

```cpp
struct PinnedLedgerSegment {
  PaxLedgerEntry entry;                      // Committed or uncommitted RYOW metadata
  std::shared_ptr<PaxSegmentReader> reader;  // Cached thread-safe `pread` reader
  bool is_uncommitted_ryow = false;
};
```

- `ColumnarManager` adds a leaf-locked cache:
  ```cpp
  mutable std::shared_mutex ledger_readers_mu_;
  ankerl::unordered_dense::map<std::pair<uint64_t, uint64_t>,
                               std::shared_ptr<PaxSegmentReader>>
      ledger_readers_;
  ```
- **`OpenOrGetLedgerReader(uint64_t artifact_id, uint64_t segment_id, std::string_view pax_filename)`**:
  1. Fast path: `shared_lock(ledger_readers_mu_)` -> cache hit -> return `shared_ptr<PaxSegmentReader>`.
  2. Cache miss: release lock, call `PaxSegmentReader::Open(ReplicaDirPath(artifact_id) + "/" + pax_filename, memory_pool_)` **strictly outside `ledger_readers_mu_`**!
  3. Acquire `unique_lock(ledger_readers_mu_)`, `try_emplace((artifact_id, segment_id), reader)` -> return canonical `shared_ptr`.
- **`PinLedgerSegments(uint64_t artifact_id, uint64_t read_ts, const Transaction* txn = nullptr, ...)`**:
  1. Queries `catalog_->pax_segment_ledger()->GetActiveSegments(artifact_id, read_ts)`.
  2. Optionally filters out pruned segments BEFORE opening their readers using `CanPruneSortedSegmentByLedgerBounds(...)` (counting `segments_pruned`!).
  3. Opens/fetches cached `PaxSegmentReader` for each surviving committed segment.
  4. If `txn != nullptr`, appends any uncommitted `REGISTER_SEGMENT` ops for `artifact_id` from `txn->pax_write_buffer().CommittedOps()` and `txn->ddl_journal().pax_segment_ops()` (opening an uncached temporary `PaxSegmentReader` on `op.staging_file_path` so uncommitted files never pollute the committed cache, and marking `is_uncommitted_ryow = true`).
- **`EvictLedgerReader(uint64_t artifact_id, uint64_t segment_id)`**:
  - Removes `(artifact_id, segment_id)` from `ledger_readers_` (called during MVCC GC retirement reclamation and `Stop()`).

### 8.2 Fail-Closed Startup Crash Recovery (`ColumnarManager::RecoverOnOpen()`)

Startup recovery order inside `Database::Open()` (`Catalog::Load()` runs BEFORE `SidecarCoordinator::RecoverAllOnOpen()`):

1. `Catalog::Load()` loads `cf_meta`, `SequenceManager` (including `seq:next_pax_segment_id`), `DeferredDropQueue`, and `PaxSegmentLedger::Load()` (`cf_sys["pax_seg:*"]`).
2. `ColumnarManager::RecoverOnOpen()` executes:
   - **Step A (Reclaim pre-crash retired ledger segments)**:
     Calls `catalog_->pax_segment_ledger()->ReclaimRetiredSegments(/*safe_gc_ts=*/0, unlink_cb, /*reclaim_all_retired=*/true)` — immediately deletes all `retired_commit_ts > 0` entries from `cf_sys` and unlinks their `.pax` files (safe because zero pre-crash MVCC snapshots exist at startup!).
   - **Step B (Collect all live artifact directories)**:
     Build `live_replica_ids` (all `table->columnar_replica->replica_id` where `HasReadyColumnarReplica()`) and `live_ledger_artifact_ids` (all `table->pax_ledger_artifact_id != 0` across live tables **UNION** all `artifact_id`s remaining in `PaxSegmentLedger::GetAllArtifactIds()`).
   - **Step C (Verify committed authoritative ledger segments — Fail-Closed!)**:
     For each `artifact_id` in `live_ledger_artifact_ids`:
     - Fetch active entries from `PaxSegmentLedger::GetAllEntries(artifact_id)` (`retired_commit_ts == 0`).
     - Build `expected_filenames` set.
     - For every active `PaxLedgerEntry`:
       - Verify `<data_dir>/columnar/r_<artifact_id>/<pax_filename>` exists on disk and passes `PaxSegmentReader::Open(...)` (`"RSPX"` magic + `footer_xxh3` + footer metadata consistency).
       - **Fail-Closed**: if missing or corrupt, return `Status::Error(SqlState::DATA_CORRUPTED, "missing or corrupt authoritative PAX segment ...")` immediately — aborting `Database::Open()` rather than silently dropping committed data!
       - Optionally cache the opened `PaxSegmentReader` directly into `ledger_readers_`!
     - Scan `<data_dir>/columnar/r_<artifact_id>/` (if it exists): unlink every `.tmp*` file and every `.pax` file NOT in `expected_filenames` (sweeping orphans left by `SIGKILL` before WAL sync or aborted txns!).
   - **Step D (Existing `REPLICA` recovery & global directory sweep)**:
     - Unowned directory sweep under `<data_dir>/columnar/` MUST preserve EVERY `r_<id>` in `live_replica_ids UNION live_ledger_artifact_ids` (never accidentally deleting a ledger artifact directory!).
     - Run existing `REPLICA` Zero-WAL manifest + tail-replay/rebuild recovery for `live_replica_ids`.

### 8.3 MVCC GC & `VACUUM` Retirement Reclamation

Inside `Database::RunMvccGc` / `SidecarCoordinator::RunMaintenancePass(trigger, oldest_active_read_ts)`:
- Invoke `catalog_->pax_segment_ledger()->ReclaimRetiredSegments(safe_gc_ts, unlink_cb)` where `unlink_cb`:
  1. Calls `columnar_manager_->EvictLedgerReader(artifact_id, segment_id)` (closing the cached fd once any final reference drops).
  2. Unlinks `<data_dir>/columnar/r_<artifact_id>/<pax_filename>`.
- Safe boundary invariant: `retired_commit_ts <= safe_gc_ts` (where `safe_gc_ts = txn_mgr_->OldestActiveReadTs()`), matching `DeferredDropQueue::Reclaim` identically: every active and future transaction has `read_ts >= safe_gc_ts >= retired_commit_ts`, so `retired_commit_ts > read_ts` is strictly false for every active or future snapshot!

---

## 9. Verification & Fault-Injection Matrix

Stage 2A is complete ONLY when all of the following pass cleanly on Default, ASan+UBSan, and TSan builds with `python3 scripts/check_layer_deps.py` exiting 0:

1. **Unit Tests (`tests/unit/pax_clustering_sorter_test.cpp`)**:
   - Multi-column `ASC`/`DESC` ordering, SQL NULL ordering (`ASC -> NULLS LAST`, `DESC -> NULLS FIRST`), duplicate key tie-breaking via `(pk_bytes, seq_no)`.
   - Forced spill path (`memory_budget_bytes = 4 KiB` over 20,000 rows -> multiple `SortedSpillFile` runs + `SpillMergeCursor` k-way merge) verified 100% bit-identical to in-memory sort, with `RootMemoryPool::COLUMNAR_CACHE` returning to `0` and spill temp file unlinked cleanly.
   - `PaxSortRowOrigin` -> `new_gid` remapping parity across both in-memory and spilled runs.
   - `PaxSegmentFooterPb` tags `10..13` round-trip (`is_sorted`, `order_by_col_ids`, `order_by_desc`, `uses_ledger_commit_ts`), legacy segment decode compatibility, and `uses_ledger_commit_ts = true` zero-I/O `DecodeMiniBlockCommitTs`.
   - Segment-level ZoneMap bounds (`min_order_key`, `max_order_key`) and `CanPruneSegment` / `CanPruneSortedSegmentByLedgerBounds` (including NULL safety for `IS NULL` / `IS NOT NULL` and wide `>128B` cap).
2. **Unit Tests (`tests/unit/pax_segment_ledger_test.cpp`)**:
   - `PaxSegmentLedger` key/protobuf codec round-trip, `Catalog::AllocatePaxSegmentId()` monotonic persistence across reopen.
   - MVCC visibility matrix (`read_ts < created`, `read_ts == created`, `created <= read_ts < retired`, `read_ts == retired`, `read_ts > retired`).
   - Non-barrier `TxnPaxWriteBuffer` Group Commit coalescing: 8 concurrent writers registering segments -> `GetCommitPipelineStats().barrier_batches == 0` and `coalesced_batches > 0`, cross-table OLTP row-store + PAX ledger commit atomicity, and `READ_ONLY` `25006` rejection.
   - `RollbackStatement()`, `ROLLBACK TO SAVEPOINT`, `TxnManager::Abort()`, and RAII `~Transaction()` immediately unlinking uncommitted `.pax` files.
   - `SERIALIZABLE` SSI rw-antidependency conflict detection when a concurrent writer commits a `REGISTER_SEGMENT` on a table scanned by a `SERIALIZABLE` reader (`40001`).
   - Barrier `REGISTER + RETIRE` atomicity + double-retire concurrency rejection (`40001`).
   - `ReclaimRetiredSegments(safe_gc_ts)` preserving retired segments while an older snapshot pins `read_ts < retired_commit_ts` and reclaiming + unlinking immediately once the snapshot ends.
3. **Integration & Real `SIGKILL` Crash-Recovery Tests (`tests/integration/columnar_stage2a_test.cpp`)**:
   - `columnar_order_by` SQL DDL matrix (`CREATE TABLE`, `ALTER TABLE SET/RESET`, partitioned parent inheritance & child propagation, invalid column `42703`, non-orderable `GEOMETRY`/`JSONB`/`VECTOR` `22023`, duplicate column `22023`, `DROP COLUMN` dependency `2BP01`, `pg_class.reloptions`, `pg_catalog.rocksql_columnar_replicas`).
   - `REPLICA` sorted flush + sorted `Compact` + concurrent mid-compaction `DELETE`s (via `after_phase2_hook_for_test`) verifying exact row-store oracle equivalence, `EXPLAIN ANALYZE` `Segments Pruned` / `RowGroups Pruned`, and measurable compression/pruning gains.
   - Authoritative Ledger scan test (`PinLedgerSegments` + `uses_ledger_commit_ts = true` + same-txn RYOW uncommitted segment + segment-level pruning + fail-closed `DATA_CORRUPTED` when a committed `.pax` file is deleted/corrupted on disk).
   - Real `fork() + execve()` `SIGKILL` crash tests:
     1. Kill pre-WAL-sync on non-barrier `TxnPaxWriteBuffer` -> orphan `.pax` swept on reopen, 0 segments in ledger.
     2. Kill post-WAL-sync on cross-table OLTP + PAX Group Commit -> both row-store row and PAX ledger segment recovered atomically.
     3. Kill post-WAL-sync on barrier `REGISTER + RETIRE` compaction -> active merged segment verified, retired segments immediately unlinked & deleted from `cf_sys` on reopen.

---

## 10. What Is Left to the Stage 2A Builder

The implementation plan builder may settle these local details without re-consulting the author:
- Exact internal helper decomposition inside `src/columnar/pax_clustering_sorter.cpp` and `src/catalog/pax_segment_ledger.cpp` (staying well under 2,500 LOC per TU).
- Exact default in-memory sort threshold (`32 MiB` recommended, overridable in unit tests to `4 KiB` for deterministic spill testing).
- Exact `ColumnarManager` spill directory path for background `BuildSegmentsFromStorage` / `Compact` sorts (recommended: `<data_dir>/tmp` or `db_->spill_dir()`, falling back to `<data_dir>/columnar/.sort_tmp` when `spill_dir` is unset in standalone unit tests).
- Exact `EXPLAIN ANALYZE` formatting line for `Segments Pruned` alongside existing `RowGroups Pruned` lines in `src/execution/explain.cpp`.
