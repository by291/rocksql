# Native PAX Columnar Storage (`REPLICA`, `TIERED`, `APPEND_ONLY`)

`src/columnar/` (compiled into `rocksql_sidecars` inside the 7-library, 24-module acyclic CMake DAG enforced by `scripts/check_layer_deps.py`) implements RockSQL's native **PAX (Partition Attributes Across) v2** columnar engine across **three unified storage modes**:

1. **`REPLICA` (`columnar_mode = 'replica'`)** — classic opt-in HTAP shadow replica lagging asynchronously behind RocksDB `cf_data` via `ChangeStream`.
2. **`TIERED` (`columnar_mode = 'tiered'`)** — range-partitioned `HOT` / `COLD` lifecycle storing active partitions in `cf_data` (optionally with an async `hot_replica`) and sealing aged partitions into authoritative immutable `.pax` segments tracked by `PaxSegmentLedger` plus a lightweight `S_patch` delta/tombstone overlay.
3. **`APPEND_ONLY` (`CREATE TABLE ... USING pax` / `columnar_mode = 'append_only'`)** — pure PAX authoritative storage with zero RocksDB row-store duplication, adaptive dual-path writes (`S_stage` buffering + Direct-to-PAX streaming), and online `L2_OLAP` compaction.

`src/columnar/` depends strictly on `storage_stack` (`common/`, `runtime/`, `storage/`, `txn/`, `catalog/`) and `sidecar/`, with `protobuf::libprotobuf`, `lz4`, and `zstd` linked `PRIVATE` (`.pb.h` confined strictly to `pax_encoder.cpp` and `columnar_manifest.cpp`).

Related documentation:
- [System Architecture Overview](../architecture/overview.md)
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Declarative Partitioning & Lifecycle](../storage/partitioning.md)
- [RocksDB Row Store](../storage/row-store.md)
- [Spatial HTAP Stack (`SpatialZoneMapPb`)](./spatial-htap.md)
- [Cost-Based Query Optimizer](../query/optimizer.md)
- [Hands-On Three-Mode Example (`17_partitioning_and_three_mode_columnar.sql`)](../../examples/17_partitioning_and_three_mode_columnar.sql)

---

## 1. DDL Surface, Catalog Split & GUCs (`0.2.0`)

### 1.1 Storage Modes & DDL Syntax

```sql
-- Mode 1: Classic HTAP async shadow replica
CREATE TABLE orders (
    id BIGINT PRIMARY KEY,
    region TEXT NOT NULL,
    amount NUMERIC(12, 2),
    created_at TIMESTAMPTZ
) WITH (
    columnar_mode = 'replica',
    columnar_compression = 'zstd',
    columnar_row_group_rows = 65536,
    columnar_order_by = 'created_at ASC, region ASC'
);

-- Enable or reconfigure online on an existing table (non-blocking backfill)
ALTER TABLE orders SET (columnar_mode = 'replica', columnar_compression = 'lz4');
ALTER TABLE orders SET (columnar_mode = 'none');

-- Mode 2: Partitioned HOT / COLD tiered storage
CREATE TABLE events (
    ts TIMESTAMPTZ NOT NULL,
    tenant_id INT NOT NULL,
    payload JSONB,
    PRIMARY KEY (ts, tenant_id)
) PARTITION BY RANGE (ts) WITH (
    columnar_mode = 'tiered',
    columnar_hot_replica = true,
    columnar_tier_after = '7 days',
    retention = '90 days',
    columnar_order_by = 'tenant_id ASC, ts ASC'
);

-- Explicit online child partition tier transitions (single-option ALTER TABLE)
ALTER TABLE events_2026_12 SET (columnar_tier = 'cold');
ALTER TABLE events_2026_12 SET (columnar_tier = 'hot');

-- Mode 3: Authoritative APPEND_ONLY PAX table (`USING pax`, pg_am.oid = 3301)
CREATE TABLE telemetry (
    ts TIMESTAMPTZ NOT NULL,
    device_id INT8 NOT NULL,
    value FLOAT8
) USING pax WITH (
    columnar_compression = 'zstd',
    columnar_order_by = 'device_id ASC, ts ASC'
);
```

- **Breaking Change (`0.2.0`)**: The single authoritative storage option is `columnar_mode = 'none' | 'replica' | 'tiered' | 'append_only'` (with `USING pax` as PostgreSQL Table AM sugar for `'append_only'`; `pg_am.oid = 3301` vs `heap = 2`). `pg_class.reloptions` emits `columnar_mode=replica` (etc.) uniformly.
- **Validation Rules**:
  - `columnar_compression`: `'zstd'` (default), `'lz4'`, or `'none'` (`22023` otherwise).
  - `columnar_row_group_rows`: integer in `[1024, 1048576]` (default `65536`).
  - `columnar_order_by`: up to `kMaxColumnarOrderByColumns = 32` 1D MemComparable scalar columns (`IsColumnarOrderByType()` rejects `GEOMETRY`, `VECTOR`, `JSONB`, `JSONPATH`, `ARRAY`, `STRUCT`).
  - `columnar_hot_replica`: valid only when `columnar_mode = 'tiered'`.
  - `columnar_tier_after` / `retention`: valid only on single-column `RANGE` partitioned parents (`columnar_tier_after` requires `TIERED`, and `retention >= columnar_tier_after`).
  - `columnar_tier = 'cold' | 'hot'`: valid only on a `TIERED` child partition and cannot be combined with other `ALTER TABLE` options.
  - Secondary indexes and non-PK `UNIQUE` constraints are rejected on `TIERED` tables (`0A000`).
  - **`APPEND_ONLY` / `USING pax` Constraints**:
    - Rejected with `0A000` (`FEATURE_NOT_SUPPORTED`): `PRIMARY KEY`, `UNIQUE`, secondary indexes, outgoing and incoming `FOREIGN KEY`s (`bind_ddl.cpp`, `bind_ddl_partition.cpp`, `bind_ddl_index.cpp`), `UPDATE`, `DELETE`, `INSERT ... ON CONFLICT` (`bind_dml.cpp`), `SELECT ... FOR UPDATE/SHARE` (`bind_cte.cpp`), partition-child `columnar_mode` divergence, and cross-family `ALTER TABLE` transitions to or from `APPEND_ONLY` (`ddl_partition_executor.cpp`).
    - Rejected with `22023` (`INVALID_PARAMETER_VALUE`): conflicting `USING heap` with `columnar_mode = 'append_only'` (or `USING pax` with a conflicting `columnar_mode`).

### 1.2 Catalog Split: `ColumnarStorageOptions` vs. `ColumnarReplicaRuntime`

`TableCatalogEntryPb` (`src/catalog/proto/catalog.proto`) cleanly separates static configuration from live async replica state (`src/catalog/catalog_partition_types.hpp`):

- **`ColumnarStorageOptions` (`TableCatalogEntryPb::columnar_options`, tag `33`)**: Persisted whenever `columnar_mode != NONE` (`REPLICA`, `TIERED`, `APPEND_ONLY`):
  - `row_group_target_rows` (`65536`), `compression` (`ZSTD`), `order_by_col_ids[]`, `order_by_desc[]`, `hot_replica` (`bool`, `false` outside `TIERED`).
- **`ColumnarReplicaRuntime` (`TableCatalogEntryPb::columnar_replica`, tag `21`)**: Persisted **only** on concrete non-partitioned tables hosting an active async replica (`REPLICA`, or `TIERED` `HOT` with `hot_replica = true`), always with `replica_id != 0` allocated from the unified monotonic `cf_sys["seq:next_sidecar_artifact_id"]` counter:
  - `replica_id` (`uint64_t`), `state` (`BACKFILLING = 0`, `READY = 1`, `DROPPING = 2`).
- **`pax_ledger_artifact_id` (`TableCatalogEntryPb` tag `30`)**: Monotonic artifact ID owning authoritative `.pax` ledger segments for `TIERED` `COLD` and `APPEND_ONLY` tables.

### 1.3 Runtime GUCs (`src/common/base/config.hpp`, `src/server/guc_registry.cpp`)

| GUC | Default | Range | Purpose |
| :--- | :---: | :---: | :--- |
| `enable_columnar_scan` | `on` | bool | Optimizer toggle for PAX scans |
| `rocksql.pax_enable_ts_codecs` | `true` | bool (`GLOBAL_ADMIN`) | Enables adaptive `DELTA_OF_DELTA`, `ALP`, and `CHIMP128` selection |
| `rocksql.tiered_patch_compact_rows` | `8192` | `[1, 100M]` | `S_patch` row count triggering cold re-compaction |
| `rocksql.tiered_patch_compact_bytes` | `8 MiB` | `[4 KiB, 1 GiB]` | `S_patch` byte size triggering cold re-compaction |
| `rocksql.pax_direct_write_min_rows` | `4096` | `[0, 10M]` | Row threshold promoting `APPEND_ONLY` writes to Direct-to-PAX (`0` = immediate) |
| `rocksql.pax_staging_flush_rows` | `16384` | `[1, 100M]` | `S_stage` row count triggering background flush to `.pax` |
| `rocksql.pax_staging_flush_bytes` | `8 MiB` | `[4 KiB, 4 GiB]` | `S_stage` byte threshold triggering background flush |
| `rocksql.pax_staging_flush_interval_ms` | `5000` | `[100, 3600000]` | Max `S_stage` age before background flush |
| `rocksql.pax_compaction_min_segments` | `8` | `[2, 1024]` | Fragmented `.pax` segment count triggering `L2_OLAP` compaction |

---

## 2. Format-Agnostic `TableScanSession` Contract

`src/execution/scan/table_scan_session.hpp` bridges `PhysicalSeqScan` to both `ColumnarScanSession` (`src/execution/scan/columnar_scan_session.{hpp,cpp}`) and `RowStoreScanSession`:

- **`TableScanRequest`**: Carries `table`, `projected_col_indices` (empty for zero-column `COUNT(*)`), `txn`, `pushed_predicates` (`EQ`, `NE`, `LT`, `LE`, `GT`, `GE`, `IS_NULL`, `IS_NOT_NULL`, `IN_LIST`, `BETWEEN` with pre-encoded `KeyCodec::EncodeValueAsc` bounds), `pushed_spatial_predicates`, `pushed_rfs` (`PushedRuntimeFilter`), `preserve_order`, `max_batch_rows` (`1,024`), `memory_pool`, `workload_budget`, `activity`, `cancel_flag`, and `catchup_timeout_ms` (`100 ms`).
- **Morsel Kinds**: `ROW_GROUP`, `DELTA_STORE`, `RYOW_OVERLAY`, `PATCH_OVERLAY` (`TIERED` `COLD`), and `STAGE_SCAN` (`APPEND_ONLY` `S_stage`).
- **Telemetry**: Reports `rows_scanned`, `rows_filtered_pushed`, `rows_filtered_rf`, `row_groups_total`, `row_groups_pruned_zonemap`, `row_groups_pruned_rf`, `mini_blocks_total`, `mini_blocks_skipped_late_mat`, `delta_rows_merged`, `pax_bytes_read`, and `fell_back_to_row_store` into `EXPLAIN (ANALYZE, BUFFERS)`.

---

## 3. On-Disk Directory & PAX v2 Segment Format (`kPaxFormatVersion = 2`)

Artifacts live under `<data_dir>/columnar/r_<artifact_id>/` and publish via `atomic_file::WriteFileAtomically` (`tmp -> fsync -> rename -> dir fsync`):
- `manifest.pb` (`kColumnarManifestVersion = 2`, `ColumnarManifestPb`) — used by `REPLICA` (and `TIERED` `HOT` replicas).
- `seg_<segment_id>.pax` — immutable PAX v2 columnar segment (shared across all 3 modes).
- `seg_<segment_id>.del` — optional timestamped delete map (`SegmentDeleteMap`, magic `"RSDL"`).

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Header (8 bytes)                                                             │
│   [0..3] Magic "RSPX" (4B) | [4..5] version = 2 (u16 LE) | [6..7] flags      │
├──────────────────────────────────────────────────────────────────────────────┤
│ RowGroup 0 .. R-1  (target 65,536 rows; early flush if varlen >= 128 MiB)    │
│   ColumnChunk(kSystemPkColId = 0xFFFFFFFE):        Mini-Block 0 .. M-1       │
│   ColumnChunk(kSystemCommitTsColId = 0xFFFFFFFF):  Mini-Block 0 .. M-1       │
│     (OMITTED = 0B on disk when footer.uses_ledger_commit_ts == true!)        │
│   ColumnChunk(col_id_0 .. col_id_{K-1}):           Mini-Block 0 .. M-1       │
├──────────────────────────────────────────────────────────────────────────────┤
│ Footer (variable N bytes): Protobuf `PaxSegmentFooterPb`                     │
│   format_version (2), segment_id, table_id, storage_id, schema_version,      │
│   total_rows, min_commit_ts, max_commit_ts, repeated RowGroupMetaPb {        │
│     row_group_id, row_count, base_row_id, mini_block_rows (4096),            │
│     repeated ColumnChunkMetaPb {                                             │
│       col_id, type_id, ColumnZoneMapPb { ..., SpatialZoneMapPb (tag 6) },    │
│       repeated MiniBlockMetaPb {                                             │
│         offset, compressed_size, uncompressed_size, row_count, null_count,   │
│         encoding (0..7), compression, checksum_xxh3,                         │
│         SpatialZoneMapPb (tag 9) } } },                                      │
│   order_by_col_ids[], order_by_desc[], is_sorted, uses_ledger_commit_ts      │
├──────────────────────────────────────────────────────────────────────────────┤
│ Trailer (16 bytes)                                                           │
│   [0..3] footer_len (u32 LE) | [4..11] footer_xxh3 (u64 LE) | [12..15] RSPX  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Key PAX v2 Structural Invariants

- **Authoritative Ledger Commit-TS Elision (`uses_ledger_commit_ts = true`)**: When all rows in a segment share a single authoritative `PaxLedgerEntry::created_commit_ts` (e.g., `APPEND_ONLY` Direct-to-PAX or `S_stage` flush), `kSystemCommitTsColId` is omitted completely (`0` bytes on disk) and `min_commit_ts = max_commit_ts = 0` in the footer.
- **Nested `SpatialZoneMapPb` (`columnar.proto`)**: Replaces flat boolean flags using proto3 submessage presence on both `ColumnZoneMapPb` (tag `6`) and `MiniBlockMetaPb` (tag `9`), storing the 40-byte `SpatialZoneMap` (`has_bbox`, `min_x`, `min_y`, `max_x`, `max_y`, `uniform_srid`, `has_empty`) for `TypeId::GEOMETRY` chunks.
- **Safety Caps & Checksums**: Default `kMiniBlockRows = 4096` (`16`/RowGroup), `kEarlyFlushVarlenBytes = 128 MiB`, `kMaxMiniBlockUncompressedBytes = 256 MiB`, per-Mini-Block `XXH3-64` checksums, footer `XXH3-64` trailer, stateless lock-free `::pread`.
- **Validity Bitmap**: All-NULL Mini-Blocks write **0 bytes** (`PLAIN`, `NONE`); all-non-NULL omit the bitmap; mixed Mini-Blocks prepend a `ceil(row_count / 8)` LSB-first validity bitmap.

---

## 4. All 8 Adaptive `PaxEncoding`s & Byte-Cost Selection (`src/columnar/pax_encoder.cpp`, `pax_ts_codecs.{hpp,cpp}`)

| Tag | `PaxEncoding` | Eligible Types | Minimum Rows | Wire Payload / Core Mechanism |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `PLAIN` | All (direct for `VECTOR`, `GEOMETRY`) | `1` | Contiguous LE elements or `[offsets: (n+1)*u32 LE][flat_bytes]` |
| `1` | `RLE` | All except `VECTOR`, `GEOMETRY` | `4` | `[num_runs: u32][run_lens][PLAIN run values]` (bit-exact `FLOAT8`/`INTERVAL`) |
| `2` | `DICTIONARY` | All except `VECTOR`, `GEOMETRY` | `4` | `[dict_size: u32][PLAIN dict][bit_width: u8][bit-packed n codes]`, `distinct <= min(4096, n/2)` |
| `3` | `FOR_BITPACK` | `INT4`, `DATE`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `_commit_ts` | `2` | `[min_val: u64 LE][bit_width: u8][bit-packed n (val - min_val)]` |
| `4` | `DELTA_BITPACK` | Same integer-like types (monotonic) | `2` | `[first_val: u64 LE][bit_width: u8][bit-packed (n-1) non-negative deltas]` |
| `5` | `DELTA_OF_DELTA` | Same integer-like types (`enable_ts_codecs`) | `3` | **17B header** (`v0: u64 LE`, `d1_init: u64 LE`, `bit_width: u8`) + `BitPackedBytes(n - 2, bit_width)` of UB-free unsigned ZigZag64 2nd-order deltas |
| `6` | `ALP` | `FLOAT8` (`enable_ts_codecs`) | `16` (`<= 65535`) | SIGMOD 2024: **13B header** (`e: u8`, `f: u8`, `base_u64: u64 LE`, `bit_width: u8`, `exc_count: u16 LE`) + `BitPackedBytes(n, bit_width)` + `exc_count × 10B` (`exc_pos: u16 LE`, `exc_raw_bits: u64 LE`); shared `DecodeAlpDouble` verify/decode; `<= 15%` exceptions (`-0.0`, `±Inf`, `NaN`, subnormals, outliers) |
| `7` | `CHIMP128` | `FLOAT8` (`enable_ts_codecs`) | `16` | VLDB 2022: **12B header** (`v0: u64 LE`, `bitstream_bytes: u32 LE`) + MSB-first bitstream (`00`/`01`/`10`/`11` tags, 128-slot ring buffer, 14-bit LSB hash, trailing-zero threshold `13`) |

### Unified Byte-Cost Selection Rules & `ALP` Search Invariant

1. **`VECTOR` and `GEOMETRY` Fast Path**: Immediately select `PLAIN` (skipping ineffective RLE/dictionary/TS passes on high-entropy `float32[d]` / WKB payloads).
2. **Dominant `RLE` Fast Path**: If `n >= 4 && num_runs <= n / 4 && rle_size < plain_size`, immediately select `RLE`.
3. **Byte-Cost Competition (Starting from `best_bytes = plain_size`)**:
   - Try `DICTIONARY` (`n >= 4`, `distinct <= min(4096, n / 2)`). Update `best_bytes` if strictly smaller.
   - **Integer-Like Columns**: Pick `DELTA_BITPACK` (if monotonic and `delta_size <= for_size`) or `FOR_BITPACK`. When `enable_ts_codecs` is true and `DELTA_OF_DELTA` is eligible (`n >= 3`), prefer `DELTA_OF_DELTA` over `DELTA_BITPACK` iff **`dod_bytes <= 0.95 * delta_bytes`** (at least 5% savings), and over `FOR_BITPACK`/`PLAIN` whenever strictly smaller.
   - **`FLOAT8` Columns (`enable_ts_codecs && n >= 16`)**: Try `ALP` (`n <= 65535`, exceptions `<= 15%`). Its outer `e` loop (`0..18`) breaks **only** when `sample * 10^e` overflows IEEE-754 double to `±Inf` for every finite sample — **never** on `kAlpMaxScaledAbs` — so high-precision values (`|v| >= 23`) still reach `(e = 14, f = 12..13)` where `kAlpInvPow10[14]` minimizes ULP error (only the inner downward `f` loop breaks when all finite samples exceed `kAlpMaxScaledAbs`). **Skip `CHIMP128` trial when `ALP` already compresses below `30%` of `PLAIN`** (`>= 3.3×`). Compare each candidate against `best_bytes` first; when both beat `best_bytes`, apply a **10% decode-speed tie-break favoring vectorized `ALP`** (`alp_bytes * 100 <= chimp_bytes * 110`).
4. **Outer Block Compression (`< 95%` Gate)**: Keeps `ZSTD` (level 3) or `LZ4` strictly when `comp_size * 100 < raw.size() * 95`; otherwise stores `NONE`.
5. **18 SQL Types + `_rowid`**: Supports `BOOLEAN`, `INT4`, `DATE`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `_rowid`, `FLOAT8`, `NUMERIC(p,s)`, `INTERVAL`, `UUID`, `TEXT`, `BYTEA`, `JSONB`, `JSONPATH`, `VECTOR(d)` (no ZoneMap), `GEOMETRY` (40B `SpatialZoneMap` instead of 1D ZoneMap), `ARRAY`, and `STRUCT`. 1D `ColumnZoneMap` caps MemComparable keys at `kMaxZoneMapKeyBytes = 128`.

---

## 5. `PaxClusteringSorter` & `PaxSegmentLedger`

### 5.1 Memory-Bounded Spillable `PaxClusteringSorter` (`src/columnar/pax_clustering_sorter.{hpp,cpp}`)

Sorts incoming rows globally across all RowGroups of a `.pax` segment according to `columnar_order_by`:
- **Composite Sort Key**: `[EncodeValueAsc/Desc(col_0)] ... [EncodeValueAsc/Desc(col_k)][pk_bytes][seq_no: u64 BE]`. The trailing monotonic `seq_no` guarantees unique keys so `SortedSpillFile` / `SpillMergeCursor` never deduplicates ties.
- **Origin Tagging (`PaxSortRowOrigin{src_seg_idx, src_gid}`)**: Preserved through both in-memory sorts and spilled K-Way merges so `ColumnarReplica::Compact()` remaps concurrent Phase-2 deletions to exact post-sort `new_gid`s.
- **Memory & Cooperative Yielding**: Accounts buffered rows against `MemoryPoolKind::COLUMNAR_CACHE`, spills sorted runs at `memory_budget_bytes` (default `32 MiB`), polls `stop_flag`, and yields at `WorkloadTier::L2_OLAP`.
- **Segment-Wide Bounds**: Stamps `order_by_col_ids`, `order_by_desc`, and `is_sorted = true` into `PaxSegmentFooterPb` and stores ascending bounds of `order_by_col_ids[0]` into `PaxLedgerEntry::{min_order_key, max_order_key}` (regardless of `ASC`/`DESC`).

### 5.2 Authoritative `cf_sys` `PaxSegmentLedger` (`src/catalog/pax_segment_ledger.{hpp,cpp}`)

Backs both `TIERED` `COLD` partitions and `APPEND_ONLY` (`USING pax`) tables with zero second WAL and zero 2PC:

- **Key, Value & ID Allocator**: `cf_sys["pax_seg:<20-digit artifact_id>:<20-digit segment_id>"]` (`"pax_seg:%020llu:%020llu"`) -> Protobuf `PaxLedgerEntryPb` (`artifact_id`, `segment_id`, `table_id`, `storage_id`, `pax_filename`, `row_count`, `file_size_bytes`, `created_commit_ts`, `retired_commit_ts`, `is_sorted`, `min_order_key`, `max_order_key`, `schema_version`, `uses_ledger_commit_ts`, `order_by_col_id`). Monotonic `segment_id`s are leased in chunks of 64 from `cf_sys["seq:next_pax_segment_id"]` (`SequenceManager::kNextPaxSegmentIdKey`, harmonized above `PaxSegmentLedger::MaxSegmentId()` on startup).
- **Concurrency**: 64 cache-line-aligned striped `std::shared_mutex` buckets (`artifact_id & 63`). Each stripe mutex is a **strict leaf mutex** acquired in ascending index order, never held across disk I/O or RocksDB writes.
- **MVCC Visibility Rule**: A segment is visible at `read_ts` iff `created_commit_ts <= read_ts && (retired_commit_ts == 0 || retired_commit_ts > read_ts)`.
- **Transactional Operations**: `REGISTER_SEGMENT` and `RETIRE_SEGMENT` write atomically inside RocksDB Group Commit / Barrier WAL batches (`TxnPaxWriteBuffer`). Double-retiring an already retired segment aborts with `40001 SERIALIZATION_FAILURE`. Intra-batch `REGISTER` + `RETIRE` cancels cleanly with zero `cf_sys` writes.
- **Crash-Safe Reclamation (`ReclaimRetiredSegments`)**: Deletes `cf_sys` keys first, removes in-memory stripe entries second, and unlinks `.pax` files strictly third (a crash in between leaves an unregistered orphan `.pax` swept on reopen).

---

## 6. Three-Mode Architecture in Detail

### 6.1 Mode 1: `REPLICA` (Async HTAP Shadow Replica)

- **Mutable Layer**: `SegmentDeleteMap` (`.del`, `"RSDL"`, lazy PK hash index outside `mu_`), evolution-aware `DeltaStore` (auto-flush at `row_group_target_rows` or `delta_flush_bytes = 16 MiB`), and cooperative `SidecarSyncDriver` (`L1_INTERACTIVE` Dekker wakeup + `L2_OLAP` compaction).
- **Visibility, SSI & Fallback (`ColumnarScanSession`)**: Registers `SERIALIZABLE` `SIRead` range locks before pruning or fallback, waits up to `catchup_timeout_ms` (`100 ms`), applies Halloween-safe RYOW overlay (capped at `65,536` entries), and runs lock-free parallel RowGroup morsels with 4K Mini-Block Late Materialization (zero-column `COUNT(*)` fast path + Stage-1 filter/RF decode skipping Stage-2 payload I/O when `0` survivors).
- **3-Step Lock-Free Compaction**: Triggered at `>= 8` segments or `>= 20%` reclaimable deleted rows (`delete_ts <= safe_gc_ts`). Snapshot under `mutate_mu_` -> rewrite off-lock -> atomic swap carrying over concurrent Step-2 deletes via `old_to_new`.

### 6.2 Mode 2: `TIERED` (HOT / COLD Partition Lifecycle)

Each child partition of a `TIERED` parent tracks `PartitionStorageTier`: `HOT (0)`, `SEALING (1)`, `COLD (2)`, `THAWING (3)`:

- **Cold Mutation Overlay (`S_patch` & Tombstones)**:
  - Deleting or updating a row residing in a cold `.pax` segment writes into a lightweight RocksDB prefix `S_patch`:
    - Updated rows store the new full row payload under `[0x01][S_patch: 4B BE][0x00][pk]` (`KeyCodec::EncodeTableLogicalKey`).
    - Deleted cold rows write the **2-byte sentinel `kColdPatchTombstoneBytes = {0x00, 0x00}`** (`src/storage/row_codec.hpp`) using `WriteIntent::COLD_DELETE` (or **`WriteIntent::COLD_DELETE_NEW = 3`** when deleting a row inserted earlier inside the same transaction, preserving `{0x00, 0x00}` against older cold `.pax` rows).
- **Cache-Line `PaxPkBloomFilter` (`src/columnar/pax_pk_bloom.{hpp,cpp}`)**: Attached lazily to immutable `PaxSegmentReader`s for sub-millisecond cold PK lookups (`ColumnarManager::LookupColdRowByPk()`): 64-byte (512-bit) cache-line-aligned blocks, **10 bits/key**, `k = 7` probes per block (~0.95% FP rate, 0% FN), `XXH3-64` + SplitMix64 with zero modulo division.
- **Cold Outgoing FK Enforcement (`src/execution/fk_enforcer_cold.cpp`)**: Uses `ColumnarScanSession` (`OpenTieredCold()`) with pushed FK equality predicates + `S_patch` overlay (`FindMatchingColdChildRows`), post-lock `VerifyColdChildPostLock` distinguishing unpatched cold rows from `kColdPatchTombstone` deletes (`RC` EPQ / `RR`/`SER` `40001` parity), and `CheckColdChildDestPkUnique`.
- **Cold Scan Streaming Fallback**: `OpenTieredCold()` overlays `S_patch + RYOW` in memory up to `kDefaultMaxInMemoryPatchBytes = 16 MiB`; beyond that, switches cleanly to O(1)-RAM streaming patch fallback (`IsStreamingPatchFallback()`).
- **Three Crash-Safe Two-Phase Online Transitions (`src/server/tiered_storage_manager.{hpp,cpp}`)**:
  1. **`SealPartitionToCold` (`HOT -> COLD`)**: Phase 1 (`SHARE_UPDATE_EXCLUSIVE` MDL) streams `S_old` (clustering via `PaxClusteringSorter` if `columnar_order_by` is set) into `.pax` files under `r_<pax_ledger_artifact_id>/`; Phase 2 (`ACCESS_EXCLUSIVE` MDL) replays `(t0, switch_ts]` tail deltas into fresh `S_patch` (re-externalizing TOAST blobs), flips `storage_tier = COLD`, registers segments in `PaxSegmentLedger`, and enqueues `S_old` (+ retired hot replica) in `DeferredDropQueue`.
  2. **`CompactColdPartitionPatches` (`COLD -> COLD`)**: Merges active cold `.pax` segments with `S_patch_old` into fresh sorted/PK-ordered `.pax` segments, replays tail deltas into `S_patch_new`, and atomically retires old segments + `S_patch_old`.
  3. **`ThawPartitionToHot` (`COLD -> HOT`)**: Persists crash-safe `cf_sys["thaw_staging:<S_hot>"]`, populates `S_hot` at `t0`, replays `(t0, switch_ts]` tail deltas, then atomically clears the staging marker, retires all cold ledger segments, flips `storage_tier = HOT`, and reactivates `hot_replica` if configured.
- **Shared Two-Phase Helpers**: `src/server/online_storage_ops.{hpp,cpp}` deduplicates MDL target acquisition, tail re-encoding, deferred drop ranges, and crash-point test hooks across `TieredStorageManager`, `AppendOnlyStorageManager`, and `PartitionLifecycleManager`.

### 6.3 Mode 3: `APPEND_ONLY` (`CREATE TABLE ... USING pax`)

- **Adaptive Dual-Path Writes (`AppendOnlyWriteBuffer`, `src/execution/operators/append_only_write_buffer.{hpp,cpp}`)**:
  - **Path A (Small Batches, `total_rows < pax_direct_write_min_rows`, default `4,096`)**: Buffers validated rows under `OperatorMemoryPool` and flushes to RocksDB staging prefix `S_stage` with zero row locks and zero secondary index writes.
  - **Path B (Bulk Loads, `total_rows >= pax_direct_write_min_rows`)**: Promotes seamlessly into `AppendOnlySegmentStream` (PIMPL hiding `PaxSegmentWriter` + `PaxClusteringSorter` from `execution/`), writes immutable `.pax` files (`uses_ledger_commit_ts = true`), `fsync`s files + directory, and stages `REGISTER_SEGMENT` records in `TxnPaxWriteBuffer` for lock-free Group Commit with **zero `cf_data` writes**.
- **3-Layer Vectorized Scan (`OpenAppendOnly`)**: Reads (1) sealed `PaxSegmentLedger` `.pax` segments, (2) committed `S_stage` rows (`STAGE_SCAN` morsel), and (3) uncommitted same-transaction RYOW buffer (`extra_stage_ryow_rows_` + uncommitted direct `.pax` segments).
- **Online `S_stage` Flush & `L2_OLAP` Compaction (`src/server/append_only_storage_manager.{hpp,cpp}`)**:
  - `FlushStagingToPax`: Triggered automatically by row (`16384`), byte (`8 MiB`), or age (`5000 ms`) thresholds, or unconditionally via targeted `VACUUM <table>;`. Phase 2 performs a `storage_gen_only = true` catalog swap (**zero `schema_epoch` bump** -> zero `40001` aborts on concurrent `REPEATABLE READ` writers) and retires `S_stage_old` via `DeferredDropQueue`.
  - `CompactAppendOnlySegments`: Merges up to 64 fragmented segments / 512 MiB per pass (or re-clusters all active segments when `columnar_order_by` changed, or compacts all `>= 2` segments on `VACUUM <table>;`) with zero `TableCatalogEntry` mutation.
  - One-time startup recovery (`SeedNonEmptyStagesOnStartup`) performs an O(1) prefix seek on each `APPEND_ONLY` table's `S_stage` so pre-restart staged rows auto-flush within `pax_staging_flush_interval_ms`.

---

## 7. Stage 3 Sidecar Parity, Crash Recovery & Telemetry Views

### 7.1 `ColumnarManager` Durability & Control-Plane Parity

While `ColumnarManager` implements `SidecarEngine` directly rather than inheriting the index-keyed CRTP `SidecarIndexManagerBase` (it is table-keyed and BlockCache-backed rather than holding evictable in-memory graphs), it achieves full `0.2.0` durability parity with all four index sidecars:

- **`ArtifactIoGate`** (`src/sidecar/artifact_io_gate.hpp`): Coordinates replica and cold-ledger `.pax`/`.del`/`manifest.pb` writes against `DeferredDropQueue` directory reclamation.
- **Drop-Tombstone Fencing & Startup Orphan Sweeps**: Sweeps stray `.tmp*` files, orphaned `r_<id>` directories, and unreferenced `.pax`/`.del` files during `RecoverOnOpen()`.
- **`MinDurableAppliedTs()` Fix**: Pins **every non-`DROPPING` replica** (`BACKFILLING`, `READY`, and `RESYNCING`), preventing MVCC GC from prematurely pruning history needed for delta replay or recovery.
- **Unified Control Plane**: Prebuild/activate hooks (`PrebuildReplicaSnapshotToDir`, `ActivatePrebuiltBackfill`), `OnDdlOpsCommitted(ops, commit_ts)` coalescing multi-DDL transactions, and `Database::FlushSidecar(SidecarKind::COLUMNAR_REPLICA)`.
- **Memory Accounting**: Tracked in `RootMemoryPool` under `MemoryPoolKind::COLUMNAR_CACHE` (returns deterministically to `0` on destruction).

### 7.2 Telemetry Virtual Views (`src/catalog/pg_catalog/rocksql_telemetry_views.cpp`)

- **`pg_catalog.rocksql_columnar_tables`** (**13 columns** — unified view across `REPLICA`, `TIERED`, `APPEND_ONLY`):
  `table_id`, `schema_name`, `table_name`, `parent_table_name`, `columnar_mode`, `storage_tier`, `ledger_segments`, `total_rows`, `pax_disk_bytes`, `patch_rows`, `order_by`, `tier_after`, `retention`.
- **`pg_catalog.rocksql_columnar_replicas`** (**21 columns** — live async replica health):
  `table_id`, `schema_name`, `table_name`, `replica_id`, `state`, `compression`, `row_group_target_rows`, `applied_ts`, `visible_ts`, `lag_ts`, `segment_count`, `row_group_count`, `live_rows`, `deleted_rows`, `delta_rows`, `compressed_bytes`, `uncompressed_bytes`, `compaction_count`, `order_by`, `sorted_segments`, `ledger_segments`.
- **`pg_catalog.rocksql_pax_encoding_stats`** (**11 columns** — per-column Mini-Block encoding breakdown):
  `table_id`, `schema_name`, `table_name`, `columnar_mode`, `column_name`, `encoding`, `mini_block_count`, `row_count`, `encoded_bytes`, `compressed_bytes`, `compression_ratio`.
