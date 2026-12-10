# Storage Engine & Native PAX Columnar Replicas

RockSQL implements a **dual-engine HTAP storage architecture**:

1. **Primary Row Store (`rocksql_storage`)**: A single RocksDB instance partitioned into 4 specialized Column Families using RocksDB's native User-Defined Timestamps (UDT) for MVCC versioning.
2. **Native PAX Columnar Replicas (`rocksql_columnar`)**: Optional, per-table, pure C++20 PAX columnar replicas maintained asynchronously from RocksDB commits and queried seamlessly through a unified `TableScanSession` interface.

---

## Part 1: RocksDB 4-CF UDT Primary Row Store

All `<rocksdb/...>` types are hidden behind `RocksEngine::Impl` (Pimpl) and `StorageWriteBatch` in `src/storage/rocks_engine.cpp`. Upper layers interact solely through the abstract `StorageAccess` interface.

### Column Family Layout

Alongside RocksDB's required `default` CF, RockSQL manages four dedicated Column Families:

| Column Family | Key Prefix | UDT (`u64`) | Block Size | Bloom Filter | Compression | Contents |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cf_data` | `0x01` | Yes | 16 KiB | 6-byte prefix + 10-bit whole-key full Bloom | L0/L1: LZ4; L2..L6 & bottommost: ZSTD | MVCC-versioned table rows |
| `cf_index` | `0x02` | Yes | 4 KiB | 9-byte prefix + 14-bit whole-key full Bloom | All levels: LZ4 | MVCC-versioned secondary & unique index entries |
| `cf_meta` | `0x03` | Yes | 4 KiB | 10-bit whole-key full Bloom | All levels: LZ4 | MVCC-versioned Protobuf catalog objects (tables, schemas, views, types, sequences) |
| `cf_sys` | (string keys) | No | Default | 10-bit Bloom | LZ4 | Non-transactional watermarks (`meta:last_commit_ts`), sequence counters, stats, mutation counters (`stats_mut:<tid>`), deferred drops, `pending_large_txn:*` markers |

All UDT Column Families share `rocksdb::BytewiseComparatorWithU64Ts()` so every logical key carries an 8-byte commit timestamp managed natively by RocksDB snapshots, `MultiGet`, and `full_history_ts_low` compaction.

### MemComparable Key Encoding (`KeyCodec`)

Keys are encoded in big-endian, bytewise-comparable format so RocksDB range scans directly match SQL sort orders:

- **Table Data Key (`cf_data`)**:
  - `0x01 || storage_id (4B BE) || EncodedPK (MemComparable)`
  - Tables without an explicit `PRIMARY KEY` allocate a hidden monotonic `INT8` `_rowid` column as their storage key.
  - Using `storage_id` (distinct from `table_id`) enables **O(1) `TRUNCATE TABLE`** and atomic full-table rewrites by allocating a fresh `storage_id` and enqueueing the old `storage_id` key range into `DeferredDropQueue`.
- **Secondary Index Key (`cf_index`)**:
  - `0x02 || storage_id (4B BE) || index_id (4B BE) || EncodedIndexCols || [EncodedPK]`
  - Non-unique indexes append the encoded PK for uniqueness; unique indexes store the PK in the value payload and enforce SQL `NULLS DISTINCT` / `NULLS NOT DISTINCT` semantics.
  - Supports `ASC` / `DESC` and `NULLS FIRST` / `NULLS LAST` per key column via bitwise inversion.
- **Catalog Metadata Key (`cf_meta`)**:
  - `0x03 || object_tag ('T'|'S'|'V'|'Y'|'Q') || object_id (4B BE)`
- **Range Splitting**: `KeyCodec::ComputeMidpointKey` computes binary midpoint keys used by both `StatsAnalyzer` SST range sampling and parallel scan `DynamicRangeQueue` splitting.

### Compact Row Format & O(1) Schema Evolution (`RowCodec` v2)

Deleted rows use native RocksDB UDT tombstones (`WriteBatch::Delete(cf, key, ts)`), so live rows store zero tombstone tag bytes:

```
┌──────────────────┬────────────────┬─────────────────────────┬──────────────────────────────┬────────────────────────┐
│ schema_version   │ col_count      │ null_bitmap             │ col_offsets                  │ payloads               │
│ uint16 LE (2 B)  │ uint16 LE (2 B)│ ceil(col_count / 8) B   │ col_count * uint32 LE        │ contiguous non-NULL    │
│                  │                │ (bit i = 1 iff NULL)    │ (cumulative end offsets)     │ column byte payloads   │
└──────────────────┴────────────────┴─────────────────────────┴──────────────────────────────┴────────────────────────┘
```

- **O(1) projection decoding**: Cumulative end offsets give instant `[start_i, end_i)` byte slices for any projected column without scanning preceding variable-length columns.
- **Zero-boxing encoding**: `RowCodec::LiveRowBuilder` streams vectorized columns directly into an output `std::string` without boxing into `Value`.
- **O(1) `ALTER TABLE ADD/DROP COLUMN`**: Historical rows retain their original `schema_version` header. `TableCatalogEntry` precomputes `RowVersionLayout` tables (`O(V * C)`, schema history capped at `256` versions, cleared on `TRUNCATE`):
  - When `row_version == current_schema_version`, decoding takes the zero-lookup fast path.
  - For older `schema_version`s, newly added columns (`physical_slot == kAbsentSlot`) emit their pre-evaluated `default_value` (or `NULL`); dropped columns are skipped in O(1) without reading their bytes.
- **Binary JSONB**: Stored in compact binary format rather than raw JSON text, avoiding re-parsing during predicate evaluation and path extraction.

---

## Part 2: Format-Agnostic `TableScanSession` Boundary

Both storage engines sit behind a single pure-virtual scan contract defined in `src/columnar/table_scan_session.hpp`:

- **`RowStoreScanSession`** (`src/execution/row_store_scan_session.cpp`): Scans RocksDB `cf_data` via `TxnIterator` with O(1) projection, schema evolution, and SQL 3VL fault-preserving single-column predicate pushdown (deferring potentially faulting expressions to the pipeline filter).
- **`ColumnarScanSession`** (`src/columnar/columnar_scan_session.cpp`): Scans a table's active PAX columnar replica (`ColumnarReplica`), combining immutable `.pax` segments, `.del` delete maps, and the in-memory `DeltaStore` with transactional RYOW and mandatory SSI tracking.

`PhysicalSeqScan` delegates all scan lifecycle operations (`Init`, `NextChunk`, `SplitMorsels`, `PopulateTelemetry`) to whichever `TableScanSession` the optimizer selected, keeping the execution engine completely decoupled from physical storage layouts.

---

## Part 3: Native PAX Columnar Replica Engine (`rocksql_columnar`)

RockSQL's columnar engine is implemented in pure C++20 with zero external columnar framework dependencies. Columnar replicas are **opt-in per table** via standard PostgreSQL storage-parameter syntax.

### Enabling & Configuring Columnar Replicas

```sql
-- Create a table with an active PAX columnar replica
CREATE TABLE events (
    id BIGINT PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL,
    tenant_id INT NOT NULL,
    amount NUMERIC(18, 2),
    payload TEXT
) WITH (
    columnar_replica = on,
    columnar_compression = 'zstd',      -- 'zstd' (default) | 'lz4' | 'none'
    columnar_row_group_rows = 65536     -- target rows per RowGroup (1024..1048576)
);

-- Enable online on an existing table (non-blocking SHARE_UPDATE_EXCLUSIVE backfill)
ALTER TABLE orders SET (columnar_replica = on, columnar_compression = 'lz4');

-- Adjust tuning parameters for future segments/compactions
ALTER TABLE orders SET (columnar_compression = 'zstd', columnar_row_group_rows = 32768);

-- Disable and reclaim columnar replica storage
ALTER TABLE orders RESET (columnar_replica);
-- or: ALTER TABLE orders SET (columnar_replica = off);
```

#### Operational Rules
- `ALTER TABLE ... SET/RESET (columnar_replica ...)` is **rejected inside explicit multi-statement transactions** (`SQLSTATE 25001`) because online snapshot backfill runs outside an `ACCESS_EXCLUSIVE` lock under `SHARE_UPDATE_EXCLUSIVE`, allowing concurrent `SELECT` and DML traffic to continue uninterrupted.
- All 15 PostgreSQL data types (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `TEXT`, `BYTEA`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `JSONB`, `ARRAY`, `STRUCT`) and keyless `_rowid` tables are supported natively.
- **Schema evolution & DDL lifecycle**:
  - `ADD COLUMN` / `DROP COLUMN`: O(1) metadata-only! Old `.pax` segments omit the new `col_id` and synthesize its default/`NULL` on read; dropped `col_id`s are simply never read and are physically stripped on next compaction.
  - Full-table rewrites (`ALTER COLUMN TYPE`, `ADD/DROP PRIMARY KEY`, `SET NOT NULL` rewrite, `TRUNCATE`): Atomically allocate a new `replica_id` and `storage_id`, build fresh segments, and enqueue the retired `replica_id` directory into `DeferredDropQueue`.
  - Pure replica option changes bump `TableEpochPair::replica_epoch` (invalidating cached plans) without bumping `schema_epoch` (avoiding unnecessary MVCC write-conflict aborts).

---

### On-Disk `.pax` Segment Format

Each replica resides under `<data_dir>/columnar/r_<replica_id>/` and contains:

- `seg_<id>.pax`: Immutable PAX columnar data segments
- `seg_<id>.del`: Optional companion timestamped delete map
- `manifest.pb`: Crash-safe atomic Protobuf manifest (`write .tmp -> fsync -> atomic rename -> dir fsync`)

#### `.pax` Binary Layout

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Magic Header: "RSPAX001" (8 bytes)                                      │
├─────────────────────────────────────────────────────────────────────────┤
│ RowGroup 0 (default 65,536 rows)                                        │
│   ├── System Col _commit_ts (col_id = kSystemCommitTsColId):            │
│   │     MiniBlock 0 (4,096 rows) | MiniBlock 1 | ... | MiniBlock 15     │
│   ├── User Col 0 (col_id):                                              │
│   │     MiniBlock 0 (4,096 rows) | MiniBlock 1 | ... | MiniBlock 15     │
│   ├── User Col 1 (col_id): ...                                          │
│   └── ...                                                               │
├─────────────────────────────────────────────────────────────────────────┤
│ RowGroup 1 ... RowGroup N                                               │
├─────────────────────────────────────────────────────────────────────────┤
│ Protobuf Footer (PaxSegmentFooterPb):                                   │
│   format_version, segment_id, table_id, storage_id, schema_version,     │
│   total_rows, min_commit_ts, max_commit_ts,                             │
│   RowGroupMetaPb[] -> ColumnChunkMetaPb[] -> (ZoneMap + MiniBlockMeta[])│
├─────────────────────────────────────────────────────────────────────────┤
│ 16-Byte Trailer:                                                        │
│   [footer_len: uint32 LE][footer_xxh3: uint64 LE][magic: "PAX1" (4 B)]  │
└─────────────────────────────────────────────────────────────────────────┘
```

#### Two-Level Hierarchy (64K RowGroups / 4K Mini-Blocks)
- **RowGroups** (default `65,536` rows): Coarse pruning unit carrying per-column `ColumnZoneMapPb` (`has_zone_map`, `has_non_null`, `null_count`, `min_encoded_key`, `max_encoded_key` in MemComparable format capped at `128` bytes). Both pushed single-column predicates and pushed Runtime Filters prune entire RowGroups in O(1).
- **Mini-Blocks** (`4,096` rows): Fine-grained decompression and **O(1) Late Materialization** unit. Filter columns are decoded first to produce a `SelectionVector`; payload columns only decode the specific Mini-Blocks containing surviving rows, and `DecodePaxMiniBlockToVector` skips string/composite allocation for unselected rows.

#### Adaptive Per-Mini-Block Encodings & Compression

`PaxSegmentWriter` inspects each Mini-Block and selects the most compact encoding adaptively:

| Encoding | When Selected | Notes |
| :--- | :--- | :--- |
| `RLE` | Long runs of repeated values (including all-NULL / constant blocks) | Ideal for low-cardinality flags, status columns, sorted foreign keys |
| `DICTIONARY` | Low-to-moderate distinct cardinality in a 4K block | Supports scalar and variable-length columns; preserves bit-exact `FLOAT8` (`-0.0` vs `+0.0` via `std::bit_cast<uint64_t>`) |
| `DELTA_BITPACK` | Monotonic or near-monotonic integers, timestamps, `_commit_ts`, `_rowid` | Stores first value + bit-packed deltas |
| `FOR_BITPACK` | Narrow-range integers/dates/timestamps (Frame-of-Reference) | Stores `min_val` + fixed bit-width offsets |
| `PLAIN` | High-entropy data where specialized encodings do not shrink size | Contiguous typed values or offset+byte arrays |

After encoding, the configured outer compressor (`ZSTD` level 3, `LZ4`, or `NONE`) is applied **conditionally only when compressed size < 95% of encoded size**, avoiding CPU waste on incompressible payloads. Every Mini-Block and the Protobuf footer are verified by `XXH3-64` checksums on read. Decoded column chunks and segment caches are accounted against `RootMemoryPool`'s `COLUMNAR_CACHE` tier.

---

### Real-Time Sync, Deletes, Compaction & Zero-WAL Crash Recovery

#### 1. Asynchronous Replication (`ReplicaSyncWorker`)
- When transactions commit into RocksDB, `TxnManager` publishes committed `cf_data` deltas into a lock-free ring buffer (`ChangeStream`) and invokes `ColumnarManager::WakeSync()`.
- `ReplicaSyncWorker` runs cooperatively on `CooperativeScheduler` at `WorkloadTier::L1_INTERACTIVE` (zero dedicated thread pool, zero OLTP commit-path blocking).
- Incoming inserts/updates/deletes are applied to the replica's evolution-aware in-memory **`DeltaStore`** and, for deleted/updated rows residing in immutable `.pax` segments, recorded as timestamped entries (`row_id -> delete_ts`) in **`SegmentDeleteMap`** (`.del`).
- When `DeltaStore` reaches `16 MiB` (`delta_flush_bytes`), it flushes to a new immutable `.pax` segment and atomically updates `manifest.pb`.

#### 2. MVCC Visibility, Bounded Catch-Up & RYOW
- Every `.pax` segment stores a `_commit_ts` system column, and every `.del` entry stores its exact `delete_ts`. A row is visible at snapshot `read_ts` iff `commit_ts <= read_ts` and (`not deleted` or `delete_ts > read_ts`).
- Before scanning, `ColumnarScanSession` calls `ColumnarManager::WaitForVisibleTs()` with a bounded catch-up wait (honoring `ScopedBlockingWait` and query cancellation). If the replica is missing, resyncing, or times out, the scan transparently falls back to `RowStoreScanSession` (`NeedsRowStoreFallback()`).
- If the active transaction has uncommitted writes on the scanned table, `ColumnarScanSession` overlays those writes safely (Halloween-safe, spill-aware RYOW) or falls back to the row store when needed.
- Under `SERIALIZABLE` isolation, `ColumnarScanSession` unconditionally calls `RecordSsiReadRange` so predicate-lock anomaly detection is identical across row and columnar scans.

#### 3. 3-Phase Lock-Free Background Compactor
Triggered cooperatively at `WorkloadTier::L2_OLAP` when a replica accumulates `>= 8` segments or `>= 20%` reclaimable deleted rows (`delete_ts <= safe_gc_ts`):
- **Phase 1 (Snapshot)**: Pin current segment list under short lock.
- **Phase 2 (Rewrite, lock-free)**: Stream live rows (purging rows strictly where `delete_ts <= safe_gc_ts` and dropping obsolete `col_id`s) into merged `.pax` segment(s) with fresh ZoneMaps and encodings, yielding cooperatively.
- **Phase 3 (Atomic Swap)**: Reconcile any concurrent `.del` timestamps that arrived during Phase 2, write new `manifest.pb` atomically, swap in-memory segment list, and unlink obsolete files once old readers release their `std::shared_ptr<LiveSegment>`.

#### 4. Zero-WAL `SIGKILL` Crash Recovery & GC Watermark Coordination
Columnar replicas require **zero separate WAL**:
- `RocksEngine::RunVacuumBody()` clamps `full_history_ts_low` using `min(oldest_active_read_ts, columnar_manager->MinDurableAppliedTs())`, ensuring RocksDB never garbage-collects UDT history that has not yet been durably flushed to a replica's `manifest.pb`.
- On startup (`ColumnarManager::RecoverOnOpen()`):
  1. Removes stray `.tmp*` files and unowned `r_<id>` directories.
  2. Subscribes each ready replica to `ChangeStream` **before** sampling `recovered_ts` (Dekker fence preventing missed deltas).
  3. Validates `manifest.pb` and `.pax`/`.del` `XXH3-64` checksums.
  4. If `manifest.applied_ts + 1 >= engine->FullHistoryTsLow()`, replays the exact tail `(applied_ts, recovered_ts]` directly from RocksDB via `RocksEngine::ForEachRawDataDeltaInRange` (`rocksdb::ParseEntry`). Otherwise (e.g., missing/corrupted files), rebuilds the replica cleanly from the live RocksDB snapshot at `recovered_ts`.
- Dropped or replaced replicas are reclaimed lazily via `DeferredDropQueue` (`columnar_replica_ids`) only after `oldest_active_read_ts >= drop_ts`.
