# Native PAX Columnar Replicas

`src/columnar/` (compiled into `rocksql_execution`) implements an opt-in, per-table native PAX (Partition Attributes Across) columnar replica engine designed for HTAP analytical acceleration. Columnar replicas lag asynchronously behind RockSQL's authoritative RocksDB UDT row store via `ChangeStream`, share `SidecarSyncDriver` and `SidecarEngine` under `SidecarCoordinator`, never block OLTP commits, guarantee full MVCC snapshot consistency (including `REPEATABLE READ`, `SERIALIZABLE` SSI, and same-transaction RYOW), and require zero dedicated WAL for crash recovery.

`src/columnar/` is strictly isolated from `vector_index/`, `text_index/`, `text/`, `notify/`, upper engine layers, `<rocksdb/...>`, and `<asio/...>` (Rule 3c), with `protobuf::libprotobuf`, `lz4`, and `zstd` linked `PRIVATE`.

Related documentation:
- [System Architecture Overview](../architecture/overview.md)
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [RocksDB Row Store](../storage/row-store.md)
- [Cost-Based Query Optimizer](../query/optimizer.md)
- [Operational Runbooks](../operations/runbooks.md)

---

## 1. Manual DDL Syntax & `ColumnarReplicaSpec`

Columnar replicas are configured explicitly per table via PostgreSQL-compatible `WITH (...)` / `ALTER TABLE ... SET (...)` / `RESET (...)` storage parameters (`src/binder/bind_ddl.cpp`, `src/binder/bind_ddl_alter.cpp`, `src/catalog/catalog_types.hpp`):

```sql
-- Enable at table creation
CREATE TABLE orders (
    id BIGINT PRIMARY KEY,
    region TEXT NOT NULL,
    amount NUMERIC(12, 2),
    created_at TIMESTAMPTZ
) WITH (
    columnar_replica = on,
    columnar_compression = 'zstd',
    columnar_row_group_rows = 65536
);

-- Enable or reconfigure online on an existing table (non-blocking backfill)
ALTER TABLE orders SET (columnar_replica = on, columnar_compression = 'lz4');

-- Disable or reset replica parameters
ALTER TABLE orders SET (columnar_replica = off);
ALTER TABLE orders RESET (columnar_replica);
```

### Parameter Specification & Validation Rules

| Option | Accepted Values | Default | Validation / SQLSTATE |
|---|---|---|---|
| `columnar_replica` | Boolean (`on`/`off`, `true`/`false`, `1`/`0`, or bare key = `on`) | `off` | `22023` (`INVALID_PARAMETER_VALUE`) on invalid values or duplicate keys |
| `columnar_compression` | `'zstd'`, `'lz4'`, `'none'` (case-insensitive string) | `'zstd'` | `22023` if non-string, unrecognized, or set while `columnar_replica` is disabled/being disabled |
| `columnar_row_group_rows` | Integer in `[1024, 1048576]` | `65536` | `22023` if non-integer, out of range, or set while `columnar_replica` is disabled/being disabled |

- Any unrecognized storage parameter fails with `22023`.
- `ALTER TABLE ... SET/RESET (columnar_replica ...)` is forbidden inside an explicit multi-statement `BEGIN ... COMMIT` transaction block and raises `25001` (`ACTIVE_SQL_TRANSACTION`).

### Persisted Catalog Descriptor (`ColumnarReplicaSpec`)

Stored optionally inside `TableCatalogEntry::columnar_replica` (`cf_meta` Protobuf):

```cpp
enum class ColumnarReplicaState : uint8_t { BACKFILLING = 0, READY = 1, DROPPING = 2 };
enum class ColumnarCompression  : uint8_t { ZSTD = 0, LZ4 = 1, NONE = 2 };

struct ColumnarReplicaSpec {
  uint64_t replica_id = 0;                 // Monotonic ID from cf_sys["next_columnar_replica_id"]
  ColumnarReplicaState state = ColumnarReplicaState::BACKFILLING;
  uint32_t row_group_target_rows = 65536;  // Target rows per PAX RowGroup
  ColumnarCompression compression = ColumnarCompression::ZSTD;
  bool auto_managed = false;
};
```

---

## 2. Format-Agnostic `TableScanSession` Contract

`src/execution/scan/table_scan_session.hpp` defines the unified vectorized scan interface bridging `PhysicalSeqScan` (`src/execution/operators/seq_scan.cpp`) to both `ColumnarScanSession` (`src/execution/scan/columnar_scan_session.cpp`) and `RowStoreScanSession` (`src/execution/scan/row_store_scan_session.cpp`):

- **`TableScanRequest`**: Carries `table`, `projected_col_indices` (empty for zero-column `SELECT COUNT(*)`), `txn`, `pushed_predicates` (`PushedColumnPredicate` supporting `EQ`, `NE`, `LT`, `LE`, `GT`, `GE`, `IS_NULL`, `IS_NOT_NULL`, `IN_LIST`, `BETWEEN` with pre-encoded `KeyCodec::EncodeValueAsc` bounds), `pushed_rfs` (`PushedRuntimeFilter` with optional MemComparable `[encoded_min_key, encoded_max_key]` and `always_false` flag), `preserve_order`, `max_batch_rows` (`1,024`), `memory_pool`, `workload_budget`, `activity`, `cancel_flag`, and `catchup_timeout_ms` (default `100 ms`).
- **Lifecycle**: `Open(req)` -> check `NeedsRowStoreFallback()` -> `RecommendedWorkers(max)` -> parallel `OpenWorker(id, n)` / `NextChunk(id, &out)` / `CloseWorker(id)` -> `Telemetry()` -> `Close()`.
- **`TableScanTelemetry`**: Reports `rows_scanned`, `rows_filtered_pushed`, `rows_filtered_rf`, `row_groups_total`, `row_groups_pruned_zonemap`, `row_groups_pruned_rf`, `mini_blocks_total`, `mini_blocks_skipped_late_mat`, `delta_rows_merged`, `pax_bytes_read`, and `fell_back_to_row_store` into `EXPLAIN (ANALYZE, BUFFERS)`.

---

## 3. On-Disk Directory & File Layout

Each live replica owns an isolated directory keyed by its monotonic `replica_id`:

```text
<data_dir>/
  columnar/
    r_<replica_id>/
      manifest.pb                  # Atomic Protobuf manifest (ColumnarManifestPb)
      manifest.pb.tmp.<pid>.<seq>  # Transient atomic staging file (cleaned on crash)
      seg_<segment_id>.pax         # Immutable PAX columnar segment file
      seg_<segment_id>.pax.tmp     # Transient staging file during writer Finish()
      seg_<segment_id>.del         # Optional timestamped delete map (SegmentDeleteMap)
      seg_<segment_id>.del.tmp     # Transient staging file during SaveAtomic()
```

Every persistent file (`.pax`, `.del`, `manifest.pb`) uses the strict POSIX atomic publication protocol (`src/common/base/atomic_file.{hpp,cpp}`): write temporary staging file -> `fsync(fd)` -> `close(fd)` -> atomic `rename(tmp, target)` -> `fsync(parent_dir)`. Unfinished `.tmp*` files or orphaned `r_<id>` directories are automatically swept during `ColumnarManager::RecoverOnOpen()`.

---

## 4. Native `.pax` Segment Binary Format

`PaxSegmentWriter` (`src/columnar/pax_segment_writer.{hpp,cpp}`), `PaxSegmentReader` (`src/columnar/pax_segment_reader.{hpp,cpp}`), `pax_format.hpp`, and `src/columnar/proto/columnar.proto` define the immutable `.pax` file layout:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Header (8 bytes)                                                             │
│   [0..3] Magic "RSPX" (4B)  |  [4..5] version = 1 (u16 LE)  |  [6..7] flags │
├──────────────────────────────────────────────────────────────────────────────┤
│ RowGroup 0  (target 65,536 rows; early flush if any varlen col >= 128 MiB)   │
│   ColumnChunk(kSystemPkColId = 0xFFFFFFFE):        Mini-Block 0 .. M-1       │
│   ColumnChunk(kSystemCommitTsColId = 0xFFFFFFFF):  Mini-Block 0 .. M-1       │
│   ColumnChunk(col_id_0):                           Mini-Block 0 .. M-1       │
│   ...                                                                        │
│   ColumnChunk(col_id_{K-1})  (includes _rowid on keyless tables): MB 0..M-1  │
├──────────────────────────────────────────────────────────────────────────────┤
│ RowGroup 1 .. R-1                                                            │
├──────────────────────────────────────────────────────────────────────────────┤
│ Footer (variable N bytes): Protobuf `PaxSegmentFooterPb`                     │
│   format_version, segment_id, table_id, storage_id, schema_version,          │
│   total_rows, min_commit_ts, max_commit_ts, repeated RowGroupMetaPb {        │
│     row_group_id, row_count, base_row_id, mini_block_rows (4096),            │
│     repeated ColumnChunkMetaPb {                                             │
│       col_id, type_id, ColumnZoneMapPb, repeated MiniBlockMetaPb {           │
│         offset, compressed_size, uncompressed_size, row_count, null_count,   │
│         encoding, compression, checksum_xxh3 } } }                           │
├──────────────────────────────────────────────────────────────────────────────┤
│ Trailer (16 bytes)                                                           │
│   [0..3] footer_len (u32 LE) | [4..11] footer_xxh3 (u64 LE) | [12..15] RSPX  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Structural Invariants & Safety Caps

- **System Columns**: Every RowGroup stores two reserved internal columns alongside every user column (keyed by immutable `ColumnDef::col_id` so column drops/additions never shift IDs):
  - `kSystemPkColId` (`0xFFFFFFFE`): raw MemComparable `logical_pk` bytes (`TypeId::BYTEA`) used for `SegmentDeleteMap` lazy PK index construction and `DeltaStore`/RYOW override suppression.
  - `kSystemCommitTsColId` (`0xFFFFFFFF`): `uint64_t` MVCC `_commit_ts` (`is_unsigned_u64 = true`), typically compressed densely via `DELTA_BITPACK` or `RLE`.
- **Mini-Block Granularity**: Default `kMiniBlockRows = 4096` rows per Mini-Block (`16` Mini-Blocks per full `65,536`-row RowGroup).
- **Varlen Early Flush & Decompression Safety Cap**: If any single column's buffered variable-length payload hits `kEarlyFlushVarlenBytes = 128 MiB`, `PaxSegmentWriter` flushes the RowGroup early so no single Mini-Block can ever approach `kMaxMiniBlockUncompressedBytes = 256 MiB` (enforced by `PaxSegmentReader` before allocating decompression buffers).
- **Validity Bitmap & All-NULL Zero-Byte Optimization**:
  - When `null_count == row_count` (all-NULL): **0 bytes** written on disk (`PLAIN`, `NONE`).
  - When `null_count == 0` (all non-NULL): validity bitmap is omitted.
  - When `0 < null_count < row_count`: Mini-Block payload starts with a `ceil(row_count / 8)`-byte LSB-first validity bitmap (`bit r = 1` iff row `r` is non-NULL), followed by densely packed encoded non-NULL values.
- **Integrity**: Every Mini-Block payload is protected by `XXH3-64` (`checksum_xxh3` in `MiniBlockMetaPb`), and the serialized footer is protected by `footer_xxh3` in the 16-byte trailer. `PaxSegmentReader::Open()` validates both `"RSPX"` magics, footer checksum, and every Mini-Block offset/length bound before exposing the segment. All reads use stateless, lock-free `::pread`.

---

## 5. Adaptive Encodings, Conditional Compression & Type Matrix

`EncodePaxMiniBlock` (`src/columnar/pax_encoder.cpp` / `src/columnar/pax_decoder.cpp`) analyzes each Mini-Block's `n` non-NULL values in a single pass and selects the smallest eligible encoding in strict priority order:

| Priority | Encoding (`PaxEncoding`) | Selection Criteria | Uncompressed Payload Wire Layout (after optional validity bitmap) |
|---|---|---|---|
| 1 | `RLE` | `n >= 4`, `num_runs <= n / 4`, and `rle_size < plain_size` | `[num_runs: u32 LE][run_lens: num_runs * u32 LE][PLAIN run values]` (bit-exact `FLOAT8` and exact `{months, days, usecs}` `INTERVAL`) |
| 2 | `DICTIONARY` | `n >= 4`, `distinct <= min(4096, n / 2)`, and `dict_size < plain_size` | `[dict_size: u32 LE][PLAIN dict entries][code_bit_width: u8][bit-packed n codes]` |
| 3 | `DELTA_BITPACK` | Integer-like types (`INT4`, `INT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `_commit_ts`), `n >= 2`, monotonic non-decreasing, `delta_size <= for_size && delta_size < plain_size` | `[first_val: u64 LE][bit_width: u8][bit-packed (n - 1) non-negative deltas]` |
| 4 | `FOR_BITPACK` | Integer-like types, `n >= 2`, `for_size < plain_size` | `[min_val: u64 LE][bit_width: u8][bit-packed n offsets (val - min_val)]` |
| 5 | `PLAIN` | Fallback for all types | Fixed-width: contiguous little-endian elements; Varlen: `[offsets: (n + 1) * u32 LE][flat_bytes]` |

### Key Encoding & Compression Details

- **Bit-Exact `DICTIONARY` Keys**: `FLOAT8` deduplicates on raw `std::bit_cast<uint64_t>(double)`; 16-byte types (`NUMERIC`, `INTERVAL`, `UUID`) deduplicate via `Raw16Key` hashed with `HashRawBytes64`; varlen types deduplicate on zero-copy `std::string_view`.
- **Tight `0..64`-Bit Packing**: `BitPackU64` / `BitUnpackU64` (`src/columnar/pax_bitpack.cpp`) pack codes, FOR offsets, and deltas tightly (`bit_width = 0` emits 0 bytes for constant sequences).
- **`PaxDecodeScratch` & `<zstd.h>` Isolation**: Caller-owned, move-only `PaxDecodeScratch` reuses `raw_io_buf`, `decompressed_buf`, selection maps, `dict_views_buf`, and an opaque `ZSTD_DCtx` across Mini-Blocks with zero steady-state allocations and zero `thread_local` state (`<zstd.h>` stays private to `pax_bitpack.cpp`).
- **Zero-Churn Varlen Decode**: `DICTIONARY` varlen columns intern entries lazily/eagerly into `StringHeap` via `dict_views_buf`; `PLAIN` identity varlen columns allocate a single contiguous slab in `StringHeap` and perform one bulk `std::memcpy`.
- **Conditional Outer Block Compression (`< 95%` Gate)**: Outer `ZSTD` (level 3) or `LZ4` compression is kept **strictly when `comp_size * 100 < raw.size() * 95`**; otherwise the Mini-Block is stored verbatim (`ColumnarCompression::NONE`). High-entropy `VECTOR(d)` columns default to uncompressed `PLAIN` to avoid wasted compression CPU.

### All 16 SQL Types + `_rowid` Support Matrix

| SQL Type | PAX Physical Storage | Eligible Encodings | RowGroup ZoneMap (`KeyCodec::EncodeValueAsc`) |
|---|---|---|---|
| `BOOLEAN` | 1B fixed (`0x00`/`0x01`) | `RLE`, `DICTIONARY`, `PLAIN` | Exact (`<= 128B`) |
| `INT4`, `DATE` | 4B LE (`i32`; sign-extended to `i64` for bitpack) | All 5 | Exact (5B) |
| `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `_rowid` | 8B LE (`i64`) | All 5 | Exact (9B) |
| `FLOAT8` | 8B LE (`bit_cast<u64>`, bit-exact `-0.0`/NaN) | `RLE`, `DICTIONARY`, `PLAIN` | Exact (9B, PG float order) |
| `NUMERIC(p, s)` | 16B LE (`Int128` unscaled) | `RLE`, `DICTIONARY`, `PLAIN` | Exact (17B) |
| `INTERVAL` | 16B LE (`months:u32 \| days:u32 \| usecs:i64`) | `RLE`, `DICTIONARY`, `PLAIN` | Exact (17B via `IntervalTotalUsecs`) |
| `UUID` | 16B raw bytes | `RLE`, `DICTIONARY`, `PLAIN` | Exact (17B) |
| `TEXT`, `BYTEA`, `JSONB` | Varlen `[offsets][flat_bytes]` | `RLE`, `DICTIONARY`, `PLAIN` | Exact if all non-NULL encoded keys `<= 128B`; disabled otherwise |
| `VECTOR(d)` | Varlen `[offsets][packed float32[d]]` | `PLAIN` | Disabled (non-scalar; relational ZoneMaps still prune before materializing vectors) |
| `ARRAY`, `STRUCT` | Varlen `[offsets][EncodeCompositeCell bytes]` | `RLE`, `DICTIONARY`, `PLAIN` | Exact if all non-NULL encoded keys `<= 128B`; disabled otherwise |

---

## 6. 128-Byte ZoneMap Pruning & O(1) Mini-Block Late Materialization

### 6.1 RowGroup ZoneMap & Runtime Filter Pruning (`EvaluateZoneMapPruning`)

Each `ColumnChunkMeta` stores a `ColumnZoneMap { has_zone_map, has_non_null, null_count, min_encoded_key, max_encoded_key }`. Bounds are MemComparable ascending keys capped at `kMaxZoneMapKeyBytes = 128` bytes. Before reading any Mini-Block of a RowGroup, `PaxSegmentReader::CanPruneRowGroup()` evaluates every `PushedColumnPredicate` (`IS_NULL`, `IS_NOT_NULL`, `EQ`, `NE`, `LT`, `LE`, `GT`, `GE`, `BETWEEN`, `IN_LIST`) and `PushedRuntimeFilter` in O(1). For historical pre-`ADD COLUMN` segments, `SynthesizeMissingColumnZoneMap` synthesizes an exact constant ZoneMap from `col_def.missing_default_value` (or all-NULL).

### 6.2 Two-Stage 4K Mini-Block Late Materialization (`ColumnarScanSession`)

```text
  Mini-Block (4,096 rows)
         │
         ▼
  [Step 1] MVCC & Delete Visibility:
           • Fast path when `footer.max_commit_ts <= read_ts`: skips `_commit_ts` decode entirely.
           • Historical snapshot path: decodes `_commit_ts` + filters via `SegmentDeleteMap`.
           • (Only if DeltaStore/RYOW non-empty) Decodes `_pk_bytes` & suppresses overridden PKs
           ──► mb_sel (0 .. 4,096 visible row offsets)
         │ (if empty -> skip entire Mini-Block!)
         ▼
  [Step 2] Zero-column fast path (`SELECT COUNT(*)` with no filters):
           emit `pending_zero_col_rows = mb_sel_count` with ZERO user column I/O!
         │
         ▼
  [Step 3] Stage 1 (Filter Columns): For each Stage1ColGroup:
           • DecodeMiniBlockColumn(..., &mb_sel, mb_sel_count) compactly into [0..mb_sel_count)
           • EvalPushedPredicateOnVector + single-column RF
           • Compose surviving local indices into `stage1_out_maps` for projected Stage-1 cols
           • If 0 survivors: ++mini_blocks_skipped_late_mat -> SKIP ALL STAGE-2 COLUMNS (0 disk I/O!)
         │
         ▼
  [Step 4] Stage 2 (Deferred Payload Columns & Stage-1 Handoff):
           • Projected Stage-1 columns reuse decoded vectors (zero-copy `std::swap` on 100%
             pass-through; compact `GatherFlatVector` when narrowed) — zero duplicate disk I/O
           • Non-Stage-1 payload columns: DecodeMiniBlockColumn ONLY for surviving row offsets
           • Apply composite Runtime Filters via reusable `w->comp_sel` (cleared per Mini-Block)
           • Slice out `<= 1,024`-row flat DataChunks (`VectorType::FLAT`)
```

---

## 7. Mutable Layer: `SegmentDeleteMap`, `DeltaStore` & `SidecarSyncDriver`

### 7.1 `SegmentDeleteMap` (`.del`, `src/columnar/segment_delete_map.{hpp,cpp}`)

Immutable `.pax` segments handle `UPDATE` and `DELETE` via a companion timestamped delete map (`global_row_id -> delete_ts`):
- **Exact MVCC Visibility**: Physical row `r` with creation timestamp `commit_ts` is visible at `read_ts` iff `commit_ts <= read_ts && (r not in delete_map || delete_map[r] > read_ts)`.
- **Lazy PK Hash Index**: Built outside `mu_` (serialized by `pk_index_build_mu_`) on the first `MarkPkDeleted` without blocking concurrent scan readers holding `shared_lock(mu_)`.
- **Binary `.del` Layout**: `[magic "RSDL" (4B) | version = 1 (u16 LE) | flags = 0 (u16 LE) | count (u32 LE)][(global_row_id: u32 LE, delete_ts: u64 LE) × count][xxh3_64 (u64 LE)]`.

### 7.2 Evolution-Aware `DeltaStore` & Auto-Flush (`src/columnar/delta_store.{hpp,cpp}`)

- Maps `logical_pk -> vector<DeltaVersion{commit_ts, is_delete, raw_row_payload}>` ascending by `commit_ts`, preserving each row's 2-byte `RowCodec` `schema_version` header.
- **Multi-Version Flush (`FlushToPaxSegment`)**: Writes every `PUT` version in a PK's chain into the new `.pax` segment and stamps superseded rows in the new segment's `SegmentDeleteMap` with their successor's `commit_ts`, preserving exact historical `REPEATABLE READ` visibility across flushes.
- **Auto-Flush**: Triggers once `RowCount() >= row_group_target_rows` (default `65,536`) or `ApproxBytes() >= delta_flush_bytes` (default `16 MiB`), swapping in a brand-new `DeltaStore` so pinned `ReplicaSnapshot` readers stay isolated.

### 7.3 Cooperative Sync via `SidecarSyncDriver`

`ColumnarManager` delegates cooperative `L1_INTERACTIVE` sync wakeups, total-order Dekker `sync_requested_` / `sync_scheduled_` handshakes, coalesced `L2_OLAP` compaction scheduling, and `StopAndDrain()` barriers to `SidecarSyncDriver` (`src/runtime/sidecar_sync_driver.{hpp,cpp}`; see [Unified Sidecar Framework](../architecture/sidecar-framework.md)). On `ChangePollStatus::RESYNC_REQUIRED`, `SyncFromChangeStream` marks `resyncing_ = true` (forcing concurrent scans to fall back immediately), calls `resync_ts = change_stream->ResetCursorToLatest(&sub_)` strictly before rebuilding from RocksDB, and advances `min_visible_snapshot_ts_`.

---

## 8. `ColumnarScanSession`: Visibility, SSI, RYOW & Fallback Matrix

`ColumnarScanSession::Open(req)` (`src/execution/scan/columnar_scan_session.cpp`) enforces a strict 4-step order:
1. **Mandatory `SERIALIZABLE` SSI Registration**: Unconditionally calls `txn->RecordStorageTableMapping(read_sid, table_id)` and `txn->RecordSsiReadRange(table_prefix, table_prefix_end)` **before** fallback checks or ZoneMap pruning.
2. **Bounded Catch-Up**: Waits up to `catchup_timeout_ms` (default `100 ms`) via `ColumnarManager::WaitForVisibleTs` under `ScopedBlockingWait` with `10 ms` cancellation polling.
3. **Halloween-Safe, Spill-Aware RYOW Overlay**: Iterates `txn->NewCommittedDataIterator(...)` (prior committed statements only, capped at `kMaxRyowOverlayEntries = 65,536`).
4. **Lock-Free Parallel Morsel Queue**: Enqueues one `ROW_GROUP` morsel per `(seg_idx, rg_idx)` plus optional `DELTA_STORE` and `RYOW_OVERLAY` morsels.

| `NeedsRowStoreFallback()` Condition | Reason |
|---|---|
| `ColumnarManager == nullptr` or `!table->HasReadyColumnarReplica()` | No ready replica in catalog |
| `read_ts < table->min_compatible_read_ts` | Historical snapshot predates a storage-rewriting DDL |
| Replica missing, `replica_id`/`storage_id` mismatch, `DROPPING`, or `RESYNCING` | Active lifecycle transition or rebuild |
| `WaitForVisibleTs` times out (`catchup_timeout_ms`) | Bounds OLAP tail latency during heavy OLTP bursts |
| `read_ts < snapshot->min_visible_snapshot_ts` | Historical snapshot predates `TRUNCATE` or `RESYNC_REQUIRED` rebuild |
| `ryow_overlay_.size() >= 65536` | Avoids unbounded RAM for huge uncommitted write sets |
| `projected_col_indices.empty() && !composite_rf_indices.empty()` | Zero-column `COUNT(*)` combined with composite Runtime Filter |

---

## 9. 3-Step Lock-Free `L2_OLAP` Compactor & Zero-WAL `SIGKILL` Recovery

### 9.1 3-Step Lock-Free Compaction (`ColumnarReplica::Compact`)

Triggered during GC (`L2_OLAP` async) or explicit `VACUUM` (sync) when `segment_count >= 8` or `reclaimable_deleted_rows (delete_ts <= safe_gc_ts) / total_segment_rows >= 0.20`. Lock hierarchy: `mutate_mu_ -> snapshot_mu_` (disk I/O strictly outside `mutate_mu_`):
1. **Snapshot** (brief `mutate_mu_`): captures `base_segments`, `base_structural_epoch`, `base_schema_version`, reserves `new_seg_id`.
2. **Rewrite** (outside `mutate_mu_`): streams all Mini-Blocks, purging rows with `del_ts <= safe_gc_ts` while retaining live rows and rows with `del_ts > safe_gc_ts`, writing `seg_<new_seg_id>.pax` atomically.
3. **Atomic Swap** (re-acquire `mutate_mu_`): aborts cleanly if `DROPPING` or epoch/schema changed; carries over concurrent Step-2 deletes via `old_to_new`, merges newer concurrently flushed segments, commits `manifest.pb`, marks replaced `LiveSegment`s `unlink_on_destroy = true`, and publishes the new `ReplicaSnapshot`.

### 9.2 Zero-WAL `SIGKILL` Recovery (`ColumnarManager::RecoverOnOpen`)

1. Sweeps stray `.tmp*` files, orphaned `r_<id>` dirs, and unreferenced `.pax`/`.del` files.
2. Per `READY` table, subscribes `ChangeStream` **before** sampling `recovered_ts = txn_mgr_->CurrentTimestamp()` (Dekker fence), validates `manifest.pb`, `.pax` footers, and `.del` `XXH3-64` checksums.
3. **3-Branch Recovery**:
   - **Branch 1 (`applied_ts == recovered_ts`)**: Registers immediately.
   - **Branch 2 (`applied_ts < recovered_ts && applied_ts + 1 >= FullHistoryTsLow()`)**: Streams `(applied_ts + 1, recovered_ts]` via `ForEachRawDataDeltaInRange`, applies deltas, and flushes.
   - **Branch 3 (Missing/corrupt or GC passed `applied_ts + 1`)**: Rebuilds clean `.pax` segments + `manifest.pb` from a live RocksDB snapshot.

### 9.3 Memory Accounting & Telemetry

Every long-lived allocation (`PaxSegmentWriter`, `PaxSegmentReader`, `SegmentDeleteMap`, `DeltaStore`) is tracked in `RootMemoryPool` under `MemoryPoolKind::COLUMNAR_CACHE` and returns deterministically to `0` on destruction. Live per-replica health is exposed via `pg_catalog.rocksql_columnar_replicas`.
