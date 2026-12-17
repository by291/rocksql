# RocksDB Row Store

RockSQL's authoritative transactional row store (`rocksql_storage`, `src/storage/`) is built on a single RocksDB instance configured with native 64-bit User-Defined Timestamps (UDT). All `<rocksdb/...>` headers are strictly isolated behind a Pimpl boundary (`RocksEngine::Impl`, `StorageWriteBatch::Impl`, and `storage_perf.cpp`) so upper engine layers interact exclusively through the format-agnostic `StorageAccess`, `StorageIterator`, and `StorageWriteBatch` APIs.

Related documentation:
- [System Architecture Overview](../architecture/overview.md)
- [Compile-Time Architecture Firewalls](../architecture/compile-firewalls.md)
- [MVCC Transaction Engine](./transactions.md)
- [Transactional Catalog](./catalog.md)
- [Native PAX Columnar Replicas](../indexes/columnar-pax.md)
- [Document Database Stack (`JSONB`, Inline `GIN`, `JSONPath`, `SQL/JSON` & `TOAST`)](../indexes/document-jsonb-gin.md)

---

## 1. RocksDB 5-Column-Family Architecture (3 UDT + 2 Non-UDT)

A RockSQL data directory (`<data_dir>`) contains one RocksDB instance with **5 active Column Families** alongside RocksDB's required sentinel `default` CF (`src/storage/rocks_engine.hpp`, `src/storage/rocks_engine.cpp`):

```text
                        RocksEngine (Pimpl: RocksEngine::Impl)
  ┌──────────────────────────────────────────────────────────────────────────────────────────┐
  │ Shared LRU Block Cache (default 128 MiB, elastic via RootMemoryPool)                     │
  │  • 25% High-Priority Pool: index + Bloom filter blocks (L0 pinned)                       │
  │  • 75% Standard Pool:      hot OLTP data blocks (OLAP scans bypass cache)                │
  ├──────────────────────────────────────────────────────────────────────────────────────────┤
  │ Independent Stalling WriteBufferManager (default 64 MiB, cache = nullptr)                │
  │  • Bounds MemTable RAM across all CFs without evicting hot OLTP read cache               │
  └──────────────┬─────────────────┬─────────────────┬─────────────────┬─────────────────────┘
                 ▼                 ▼                 ▼                 ▼                 ▼
         ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
         │   cf_data    │  │   cf_index   │  │   cf_meta    │  │    cf_sys    │  │   cf_blob    │
         │  Prefix 0x01 │  │  Prefix 0x02 │  │  Prefix 0x03 │  │  ASCII keys  │  │  Prefix 0x04 │
         │  UDT u64 Ts  │  │  UDT u64 Ts  │  │  UDT u64 Ts  │  │   Non-UDT    │  │ Non-UDT Blob │
         │  16 KiB blk  │  │   4 KiB blk  │  │   4 KiB blk  │  │   4 KiB blk  │  │  16 KiB blk  │
         │  6B Prefix + │  │  9B Prefix + │  │  10b Whole-  │  │  10b Whole-  │  │  Integrated  │
         │  10b Bloom   │  │  14b Bloom   │  │  Key Bloom   │  │  Key Bloom   │  │  BlobDB + BF │
         │  L0/L1 LZ4   │  │  All LZ4     │  │  All LZ4     │  │  LZ4         │  │  App LZ4/ZSTD│
         │  L2..L6 ZSTD │  │ (B-Tree+GIN) │  │              │  │ (+blob_gc:*) │  │ (TOAST Blobs)│
         └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘
```

### Exact Column Family Configuration Matrix

| Column Family | Key Prefix | UDT Comparator (`u64` Ts) | Block Size | Prefix Extractor | Bloom Filter (`whole_key_filtering = true`) | Compression Policy | Write Buffer (`wbs × max_num`) |
|---|---|---|---|---|---|---|---|
| `cf_data` | `0x01` | `BytewiseComparatorWithU64Ts` (`persist_user_defined_timestamps = true`, 7 levels) | `16 KiB` | `FixedPrefixTransform(6)` (`[0x01][sid:4B][0x00]`) | 10-bit Full Filter | L0/L1: `LZ4`<br>L2..L6 & bottommost: `ZSTD` | `clamp(wbm/4, 4 MiB, 64 MiB)` × 4 |
| `cf_index` | `0x02` | `BytewiseComparatorWithU64Ts` (`persist_user_defined_timestamps = true`, 7 levels) | `4 KiB` | `FixedPrefixTransform(9)` (`[0x02][sid:4B][iid:4B]`) | 14-bit Full Filter | All 7 levels & bottommost: `LZ4` | `clamp(wbm/4, 4 MiB, 64 MiB)` × 4 |
| `cf_meta` | `0x03` | `BytewiseComparatorWithU64Ts` (`persist_user_defined_timestamps = true`, 7 levels) | `4 KiB` | None | 10-bit Full Filter | All 7 levels & bottommost: `LZ4` | `clamp(wbm/16, 1 MiB, 4 MiB)` × 2 |
| `cf_sys` | ASCII keys | None (plain bytewise) | `4 KiB` | None | 10-bit Full Filter | `LZ4` | `clamp(wbm/16, 1 MiB, 4 MiB)` × 2 |
| `cf_blob` | `0x04` | None (plain bytewise, **Integrated BlobDB**: `enable_blob_files = true`, `min_blob_size = 2048`, `enable_blob_garbage_collection = true`) | `16 KiB` | None | 10-bit Full Filter | RocksDB `NoCompression` (TOAST payloads carry per-table `LZ4`/`ZSTD`/`NONE` headers) | `clamp(wbm/8, 4 MiB, 32 MiB)` × 3 |
| `default` | *(unused)* | None | Default | None | None | `LZ4` | `1 MiB` × 2 |

> **Why `cf_blob` is Non-UDT with Atomic `cf_sys["blob_gc:*"]` Reclamation**: RocksDB's Integrated BlobDB stores immutable `.blob` records outside SSTs while bottommost UDT compaction zeros timestamps `< full_history_ts_low` in SST keys. Keeping `cf_blob` non-UDT with monotonically unique `[0x04][storage_id:4B][blob_id:8B]` keys eliminates timestamp mismatch hazards completely; obsolete blobs from `UPDATE`/`DELETE` are retired atomically via `cf_sys["blob_gc:<retire_ts_BE><blob_key>"]` and reclaimed by `MvccGc::ReclaimRetiredBlobs()` once `retire_ts < safe_gc_ts` (see [Document Database Stack](../indexes/document-jsonb-gin.md#5-toast--cf_blob-integrated-blobdb-srcstoragetoast_codec)).

### Shared Storage Budgets, Compaction & Lifecycle Invariants (`RocksEngine::Open`)

- **Shared LRU Block Cache**: One `rocksdb::NewLRUCache` (`default 128 MiB`, range `[1 MiB, 64 GiB]`) with `high_pri_pool_ratio = 0.25`. Every active CF sets `cache_index_and_filter_blocks = true`, `cache_index_and_filter_blocks_with_high_priority = true`, and `pin_l0_filter_and_index_blocks_in_cache = true`. Supports live elastic resizing via `RocksEngine::SetBlockCacheCapacity()`.
- **Independent Stalling `WriteBufferManager`**: One `rocksdb::WriteBufferManager` (`default 64 MiB`, range `[4 MiB, 16 GiB]`) constructed with `cache = nullptr, allow_stall = true` so OLTP write bursts stall gracefully at the MemTable ceiling rather than evicting hot read blocks from the block cache.
- **Background Concurrency & Rate Limiting**:
  - `max_background_jobs`: defaults to `clamp(hardware_concurrency, 4, 8)` (explicit range `[1, 64]`).
  - `max_subcompactions`: `clamp(eff_bg_jobs / 2, 1, 4)` (parallel subcompactions are enabled because native UDT handles MVCC pruning via `full_history_ts_low` without a single-threaded `CompactionFilter`).
  - `bytes_per_sync = 1 MiB`, `wal_bytes_per_sync = 1 MiB` to smooth OS page-cache writeback latency.
  - Optional background write rate limiter (`rocksdb_rate_limit_bytes_per_sec`, up to `10 GiB/s`): `NewGenericRateLimiter(..., refill_period_us = 100'000, fairness = 10, Mode::kWritesOnly, auto_tuned = true)`.
- **Compression Capability Check**: `RocksEngine::Open` verifies at startup via `rocksdb::GetSupportedCompressions()` that both `kLZ4Compression` and `kZSTD` are compiled in.
- **Diagnostics Bridge**: `RocksEngine::Open` attaches `RocksSpdlogLogger` (bridging `WARN`/`ERROR`/`FATAL` into `LogComp::STORAGE`) and `RocksEventListener` (bridging write stalls, background errors, flushes, and compactions; see [Observability](../operations/observability.md)).
- **Teardown & `full_history_ts_low` Harmonization**:
  - `RocksEngine::Impl::~Impl()` destroys every `ColumnFamilyHandle*` (`cf_sys`, `cf_index`, `cf_data`, `cf_meta`, `cf_default`) strictly before calling `db->Close()` and destroying `db`, and declares `block_cache`, `write_buffer_manager`, and `statistics` before `db` so C++ reverse member destruction keeps them alive until `db` closes.
  - On `Open()`, RocksDB's MANIFEST-persisted `full_history_ts_low` is loaded from `cf_data`, `cf_index`, and `cf_meta`. If a prior crash occurred mid-advancement, `recovered_ts_low = max(data_ts_low, index_ts_low, meta_ts_low)` is harmonized across all three UDT CFs.

---

## 2. Pimpl Facades: `StorageAccess`, `StorageIterator` & `StorageWriteBatch`

To keep `<rocksdb/...>` transitive fan-in `<= 2.5%`, `src/storage/` exposes four RocksDB-free abstractions:

1. **`StorageAccess` (`src/storage/storage_access.hpp`)**: Narrow virtual interface implemented by `RocksEngine` (`StorageFormat::ROW_ROCKSDB`) exposing `data_dir()`, `FullHistoryTsLow()`, `NewStorageIterator(...)`, `CollectTableSplitKeys(...)`, `CollectRangeSplitKeys(...)`, `EstimateRangesApproximateBytes(...)`, `PlanTableSampleRanges(...)`, `ForEachRawDataDeltaInRange(...)`, and `NotifyDataRangeDeleted()`. `src/execution/`, `src/columnar/`, `src/vector_index/`, and `src/text_index/` depend exclusively on `StorageAccess`, never `RocksEngine`.
2. **`StorageWriteBatch` (`src/storage/rocks_engine.hpp`)**: Opaque atomic write batch with automatic key-prefix CF routing (`0x01 -> cf_data`, `0x02 -> cf_index`, `0x03 -> cf_meta`):
   - `PutUdt(logical_key, ts, value)` / `DeleteUdt(logical_key, ts)` / `DeleteRangeUdt(start, end, ts)` encode 8-byte UDT timestamps via `rocksdb::EncodeU64Ts`.
   - `PutSys(key, value)` / `DeleteSys(key)` target non-UDT `cf_sys`.
   - `AppendFrom(other)` replays buffered records from another batch on the same engine via a `rocksdb::WriteBatch::Handler` (`ReplayHandler`), stripping and re-attaching the trailing 8-byte UDT timestamp on UDT CFs so chunked DDL commits can merge staged `cf_meta` + `cf_sys` mutations atomically into the final UDT data chunk.
   - `SetSavePoint()` / `RollbackToSavePoint()` / `PopSavePoint()` isolate per-transaction write-write conflicts during single-pass Group Commit staging.
3. **UDT Point & Batched Reads (`RocksEngine`)**:
   - `GetAtTimestamp(logical_key, read_ts, value_out, commit_ts_out, read_opts)`: Direct `DB::Get` with `PinnableSlice` (zero iterator allocation, probes Whole-Key Full Bloom Filters).
   - `MultiGetAtTimestamp(sorted_keys, read_ts, ...)`: Partitions ascending `sorted_keys` into contiguous same-CF runs (at most 3 native `DB::MultiGet(..., sorted_input = true)` calls because `0x01 < 0x02 < 0x03`). Pass `values_out = nullptr` during conflict validation to skip copying row payloads.
   - `HasPutInTimestampRange(key, start_ts, end_ts)` & `BatchHasPutInTimestampRange(sorted_keys, start_ts_per_key, end_ts, out)`: Opens at most one UDT range iterator per CF run with `iter_start_ts = max(min_start_ts, FullHistoryTsLow())` and `timestamp = end_ts`. Because `ReadOptions::iter_start_ts` exposes raw RocksDB `InternalKey` bytes (`[logical_key][8B UDT ts][8B seqno|type]`, 16-byte trailer) in descending timestamp order per key, a single `Seek(logical_key)` lands on the newest committed write (Put or Delete) in `[eff_start_ts, end_ts]` and checks `entry_ts >= key_start_ts`.
4. **`StorageIterator` (`RocksStorageIterator` / `RocksPlainStorageIterator`)**:
   - **Buffer Lifetime Invariant**: `ts_buf_`, `lower_bound_buf_`, `upper_bound_buf_`, and their `rocksdb::Slice` views are declared strictly before `std::unique_ptr<rocksdb::Iterator> iter_` so `iter_` is destroyed before any `ReadOptions` backing string is freed.
   - **Prefix-Bloom vs. Total-Order Seek (`ShouldUsePrefixSeek`)**: Enables `prefix_same_as_start = true, total_order_seek = false` strictly for `ScanDirection::FORWARD` scans on `cf_data` (`prefix_len = 6`) or `cf_index` (`prefix_len = 9`) when `lower_bound.size() >= prefix_len`, `upper_bound` is non-empty, and `upper_bound` either starts with `lower_prefix` or equals `KeyCodec::PrefixUpperBound(lower_prefix)`. Backward scans (`SeekToLast()`/`Prev()`), unbounded scans, and cross-prefix spans always use `total_order_seek = true`.
5. **Telemetry Bridges (`RocksStorageStats` & `storage_perf.{hpp,cpp}`)**:
   - `RocksEngine::GetStorageStats()` collects shared block-cache capacity/usage/hits/misses, write-buffer capacity/usage, total L0 file count, pending compaction bytes, write-stop/delayed-write flags, total SST bytes, and active MemTable bytes across all 4 active CFs.
   - `EnterStoragePerfTiming()` / `ReadStoragePerfCounters()` / `RestoreStoragePerfLevel()` isolate `<rocksdb/perf_context.h>` to surface thread-local `block_read_time_ns`, `block_cache_hit_count`, `block_read_count`, and `logical_read_bytes` (`get + multiget + iter`) for `EXPLAIN (ANALYZE, BUFFERS)`.

---

## 3. `KeyCodec` Binary Key Formats & MemComparable Encoding

`KeyCodec` (`src/storage/key_codec.hpp`, `src/storage/key_codec.cpp`) encodes SQL keys into prefix-free byte strings whose unsigned `memcmp` order matches PostgreSQL sort semantics.

### 3.1 Keyspace Prefix Table

| CF | Prefix / Namespace | Exact Binary Key Layout | Value Payload |
|---|---|---|---|
| `cf_data` | `0x01` (`kTablePrefix`) | `[0x01][storage_id: 4B BE][0x00][pk_col_1 (ASC) ... pk_col_k (ASC)]` *(6-byte prefix)* | `RowCodec` v2 live row bytes (deletions use native UDT `Delete`) |
| `cf_data` (keyless table) | `0x01` (`kTablePrefix`) | `[0x01][storage_id: 4B BE][0x00][0x00][(_rowid ^ (1<<63)): 8B BE]` | `RowCodec` v2 live row (includes hidden `_rowid` `INT8` column) |
| `cf_index` (non-unique) | `0x02` (`kIndexPrefix`) | `[0x02][storage_id: 4B BE][index_id: 4B BE][idx_cols (ASC/DESC)...][pk_cols (ASC)...]` *(9-byte prefix)* | `""` (0-byte empty payload) |
| `cf_index` (unique, all non-NULL) | `0x02` (`kIndexPrefix`) | `[0x02][storage_id: 4B BE][index_id: 4B BE][0x01][idx_cols (ASC/DESC)...]` *(PK omitted so duplicate non-NULLs collide for `23505`)* | `[pk_cols (ASC)...]` |
| `cf_index` (unique, any NULL) | `0x02` (`kIndexPrefix`) | `[0x02][storage_id: 4B BE][index_id: 4B BE][0x00][idx_cols (ASC/DESC)...][pk_cols (ASC)...]` *(PG semantics: multiple NULLs are distinct)* | `""` (0-byte empty payload) |
| `cf_meta` | `0x03` (`kMetaPrefix`) | `[0x03][kind: 1B][object_id: 4B BE]` *(fixed 6 bytes; `kind` in `{'T'=Table, 'S'=Schema, 'V'=View, 'Y'=Type, 'Q'=Sequence}`)* | Protobuf `catalog.proto` message (UDT-versioned for transactional DDL) |

#### Non-UDT `cf_sys` Keys

| `cf_sys` Key Pattern | Owner | Value Content |
|---|---|---|
| `meta:last_commit_ts` | `TxnManager` | 8-byte BE highest committed global timestamp |
| `pending_large_txn:<commit_ts>:<chunk_idx>` | `TxnManager` | Crash-recovery journal for in-flight chunked pre-write commits |
| `meta:schemas_initialized` | `CatalogStore` | `"1"` bootstrap sentinel once `public` (`schema_id = 1`) exists |
| `seq:next_{table,index,seq,schema,view,type,stat}_id` | `SequenceManager` | ASCII decimal high-water marks for monotonic object IDs |
| `seq:rowid:<table_id>` | `SequenceManager` | ASCII decimal `_rowid` lease high-water mark (leased in `1024`-ID chunks) |
| `seq_val:<seq_id>` | `SequenceManager` | Protobuf sequence runtime state `(last_value, is_called)` (leased in `>= 256`-step chunks) |
| `next_columnar_replica_id` | `CatalogStore` | Monotonic `uint64_t` allocator watermark for sidecar artifact / replica IDs |
| `stats:<table_id>` | `StatsManager` | Protobuf table/column/extended statistics (`ANALYZE` / `AUTO-ANALYZE`) |
| `stats_mut:<table_id>` | `StatsManager` | Sharded committed mutation counter deltas driving `AUTO-ANALYZE` |
| `gc_drop:<20-digit zero-padded drop_id>` | `DeferredDropQueue` | Protobuf deferred physical drop entry (storage key ranges + retired columnar/vector/text sidecar artifact IDs) |

### 3.2 MemComparable Per-Type Encoding

Every column cell begins with a **1-byte nullability prefix**:
- **Ascending (`EncodeValueAsc`)**: `0x00` = non-NULL (followed by payload), `0x01` = NULL (no payload). Because `0x00 < 0x01`, NULLs sort **LAST** in ASC (PostgreSQL default `ASC NULLS LAST`).
- **Descending (`EncodeValueDesc`)**: Encodes in ASC first, then **bitwise-inverts** (`b -> ~b`) every emitted byte. NULL becomes `0xFE` and non-NULL becomes `0xFF...` (`0xFE < 0xFF`), yielding PostgreSQL default `DESC NULLS FIRST` while reversing non-NULL order.

| SQL Type | ASC Non-NULL Payload (after `0x00`) | Size | Key Ordering Invariants |
|---|---|---|---|
| `BOOLEAN` | `0x00` (`false`) or `0x01` (`true`) | 1 B | `false < true` |
| `INT4`, `DATE` | `(static_cast<uint32_t>(v) ^ 0x80000000)` big-endian | 4 B | Maps `[INT32_MIN..INT32_MAX]` onto `[0x00000000..0xFFFFFFFF]` |
| `INT8`, `TIMESTAMP`, `TIMESTAMPTZ` | `(static_cast<uint64_t>(v) ^ (1ULL << 63))` big-endian | 8 B | Maps `[INT64_MIN..INT64_MAX]` onto `[0..2^64-1]` (UTC usecs since `2000-01-01` for timestamps) |
| `NUMERIC(p, s)` | `(static_cast<UInt128>(v) ^ (UInt128{1} << 127))` big-endian | 16 B | Exact decimal order across fixed column scale `s` |
| `FLOAT8` | Canonicalize `-0.0 -> +0.0`, all `NaN -> 0x7FF8000000000000ULL`; if sign bit `1`: `~bits`, else `bits ^ (1ULL << 63)`, big-endian | 8 B | `-Inf < neg < +0.0 == -0.0 < pos < +Inf < NaN` (matches PG `float8` B-tree) |
| `INTERVAL` | `IntervalTotalUsecs(iv)` (`months * 30d + days * 24h + usecs`) as sign-flipped 128-bit big-endian | 16 B | Semantically equal intervals (`1 day == 24 hours`, `1 mon == 30 days`) produce identical keys |
| `UUID` | Raw 16 bytes verbatim | 16 B | Unsigned byte lexicographical order |
| `TEXT`, `BYTEA` | TiDB-style 8-byte chunks: full 8B block + `0xFF`; final block (`0..7` bytes) zero-padded to 8B + marker `0xFF - pad_count` (`0xF7..0xFE`) | `9 * (floor(len/8) + 1)` B | Binary-safe across embedded `\0` bytes, prefix-free in composite keys; under DESC inversion full chunks end in `0x00` and final chunk ends in `0x01..0x08` |
| `JSONB` | `jsonb::EncodeJsonbAsc`: 1B `JsonbKind` rank (`1=null < 2=string < 3=number < 4=bool < 5=array < 6=object`) + recursive payload (see Section 5) | Variable | Matches PostgreSQL `compareJsonbContainers` total order |
| `ARRAY` | For each element: `[0x01][EncodeValueAsc(elem)]`, terminated by `[0x00]` | Variable | Shorter prefix arrays sort first (`0x00 < 0x01`); matches PG `array_cmp` |
| `STRUCT` | Concatenation of `EncodeValueAsc(field_i)` for fixed field arity | Variable | Matches PG `record_cmp` lexicographical order; max nesting depth `LogicalType::kMaxNestingDepth` (`54000` on overflow) |

#### Worked Binary Key Examples

```text
1. Table Row Key (storage_id = 7, PK = (INT4 -1, TEXT "hi")):
   [01] [00 00 00 07] [00]           -- 6B table prefix
   [00] [7F FF FF FF]                -- non-NULL INT4 (-1 ^ 0x80000000)
   [00] [68 69 00 00 00 00 00 00 F9] -- non-NULL TEXT "hi" + 6 pad bytes (0xFF - 6 = 0xF9)

2. Unique Index Entry (sid = 7, iid = 3, idx = (INT4 42 DESC), PK = (INT4 10)):
   Key: [02] [00 00 00 07] [00 00 00 03] [01]  -- 9B prefix + 0x01 non-NULL marker
        [FF] [7F FF FF D5]                     -- ~(0x00, 0x8000002A)
   Val: [00] [80 00 00 0A]                     -- ASC PK payload

3. Unique Index Entry with NULL (sid = 7, iid = 3, idx = (NULL DESC), PK = (INT4 10)):
   Key: [02] [00 00 00 07] [00 00 00 03] [00]  -- 9B prefix + 0x00 NULL marker
        [FE]                                   -- ~(0x01) NULLS FIRST in DESC
        [00] [80 00 00 0A]                     -- PK appended so NULLs remain distinct
   Val: ""                                     -- 0-byte value

4. Transactional Catalog Key (Table ID = 7):
   Key: [03] [54 ('T')] [00 00 00 07]          -- 6B fixed cf_meta key
```

### 3.3 Unboxed Hot Paths, `PrefixUpperBound` & `ComputeMidpointKey`

- **Zero-Boxing Helpers**: `KeyCodec::KeyBuilder` encodes keys directly from raw C++ scalars without `Value` allocation. `SkipKeyCell`, `ExtractEncodedPkFromIndexEntry`, `BuildTableLogicalKeyFromIndexEntry`, and `ForEachKeyCell` / `UnboxedKeyCell` extract primary keys and index columns in `O(cols)` with zero heap allocations for scalar types.
- **`PrefixUpperBound(prefix)`**: Scans backwards for the rightmost byte `< 0xFF`, truncates there, and increments it by `1` (returns `""` for empty or all-`0xFF` prefixes).
- **`ComputeMidpointKey(lo, hi)`**: Computes a strictly prefix-free separator `mid` (`lo < mid < hi`) where every proper prefix of `mid` is already a proper prefix of `lo` or `hi` (preserving `TxnIterator`'s `iterate_upper_bound` invariant for parallel range morsels and `ANALYZE` bisection):
  - **Case A (`lo` and `hi` diverge at `diff_idx < min(lo.size(), hi.size())`, bytes `a < b`)**:
    - If `b - a >= 2`: returns `lo[0..diff_idx) + char((a + b) / 2)`.
    - If `b - a == 1`:
      - *Subcase A0*: When both carry trailing bytes past `diff_idx`, averages `width = min(4, min_len - diff_idx)` big-endian bytes as unsigned integers whenever `hi_val - lo_val >= 2`, truncating at the first byte diverging from the matching bound (`lo` or `hi`). This splits big-endian `INT4`/`INT8` primary keys evenly without skewing to empty tails.
      - *Subcase A1*: Finds the first trailing byte in `lo[diff_idx+1..]` with `v < 0xFF` and emits `(v + 0x100) / 2`.
      - *Subcase A2*: Finds the first trailing byte in `hi[diff_idx+1..]` with `v > 0x00` and emits `v / 2`.
      - *Subcase A3*: Returns `std::nullopt` (adjacent keys with gap `<= 1`).
  - **Case B (`lo` is a strict prefix of `hi`)**: Finds the first non-zero trailing byte in `hi[lo.size()..]` and halves it (`v / 2`).

---

## 4. `RowCodec` v2 & O(1) Schema Evolution

`RowCodec` (`src/storage/row_codec.hpp`, `src/storage/row_codec.cpp`) stores live MVCC row payloads in `cf_data` without any live/tombstone tag byte (deletions use native RocksDB UDT `WriteBatch::Delete`):

```text
Byte Offset
 0          2          4                 4 + B                       4 + B + 4*N              End
┌──────────┬──────────┬─────────────────┬───────────────────────────┬──────────────────────────┐
│ schema_  │ col_     │ null_bitmap     │ col_offsets[0 .. N-1]     │ contiguous non-NULL      │
│ version  │ count N  │ ceil(N / 8) B   │ N × uint32 LE             │ column payloads          │
│ (u16 LE) │ (u16 LE) │ bit i = 1: NULL │ cumulative end offsets    │ cell_i = [off_{i-1},     │
└──────────┴──────────┴─────────────────┴───────────────────────────┴────────── off_i) ────────┘
```

### Per-Column Cell Payload Representation (`src/common/types/composite_codec.hpp`)

- **Fixed-width scalars (little-endian)**: `BOOLEAN` (1B `0x00`/`0x01`), `INT4`/`DATE` (4B), `INT8`/`TIMESTAMP`/`TIMESTAMPTZ` (8B), `FLOAT8` (8B `std::bit_cast<uint64_t>` preserving `-0.0`/NaN bits), `NUMERIC` (16B `UInt128` LE), `INTERVAL` (16B: `months: u32 LE | days: u32 LE | usecs: i64 LE`), `UUID` (16B raw bytes).
- **Variable-length scalars**: Raw UTF-8 (`TEXT`), raw bytes (`BYTEA`), self-contained Binary JSONB (`JSONB`), or packed IEEE-754 little-endian `float32[dim]` (`VECTOR(d)`) with no inner length prefix (bounds come directly from `[start_off, end_off)` in `col_offsets`, enabling **O(1) random projection** without decoding skipped columns).
- **Composite cells (`ARRAY` / `STRUCT`)**: Self-contained recursive layout shared with runtime tuple buffers:
  `[count: u32 LE][null_bitmap: ceil(count / 8) B][end_offsets: count * u32 LE][non-NULL item payloads...]`.
- **Zero-Boxing Streaming Encoder (`RowCodec::LiveRowBuilder`)**: `Begin(schema_version, col_count, &out)` -> `col_count` typed `Append*()` calls -> `Finish()`. Re-indexes `(*out_)[offsets_pos_ + cur_col_ * 4]` after each payload append so string reallocations never dangle pointers. Produces byte-for-byte identical output to `EncodeLiveRow`.

### O(1) Metadata-Only Schema Evolution (`RowVersionLayout`)

Metadata-only `ALTER TABLE ADD COLUMN` (with constant/NULL default) and `ALTER TABLE DROP COLUMN` (non-PK) record the prior physical `col_id` layout into `TableCatalogEntry::schema_history` and increment `schema_version` (`src/catalog/catalog_types.hpp`, `src/ddl/alter_table_executor.cpp`):

- **Fast Path**: `ForEachProjectedCellWithEvolution` reads the 2-byte `row_version`. When `row_version == current_schema_version`, it delegates directly to `ForEachProjectedCell` with zero evolution lookup.
- **Historical Path**: Binary-searches `TableCatalogEntry::evolution_layouts` (sorted ascending by `schema_version`) to locate the `RowVersionLayout`:
  - Each current logical column maps to an `EvolvedColumnBinding { physical_slot, type, default_value }`.
  - **Added columns** (`physical_slot == kAbsentSlot` = `UINT32_MAX`) emit their pre-evaluated `default_value` (or `Value::Null(type)`) directly.
  - **Dropped columns** do not appear in the current logical schema and are skipped in O(1) without touching their payload bytes.
- **256-Version History Cap**: `kMaxSchemaHistoryVersions = 256`. On the 257th metadata-only evolution without an intervening rewrite or `TRUNCATE` (or when `schema_version == UINT16_MAX`, which wraps cleanly back to `1`), `ALTER TABLE` automatically performs a single-pass streaming table rewrite to bound metadata and decode lookup tables.

---

## 5. Binary JSONB Format (`src/common/types/jsonb_utils.hpp`, `src/common/types/jsonb_{codec,ops,key_codec}.cpp`)

RockSQL parses RFC 8259 JSON text via `simdjson` On-Demand directly into a self-contained, offset-indexed binary format (`ParseTextToBinary`) whose leading `BinaryTag` bytes match PostgreSQL `compareJsonbContainers` type rank (`null < string < number < false < true < array < object`):

| `BinaryTag` | Name | Exact Binary Layout | Notes |
|---|---|---|---|
| `0x01` | `kNull` | `[0x01]` | JSON `null` |
| `0x02` | `kString` | `[0x02][len: u32 LE][utf8_bytes: len]` | Rejects `\u0000` with SQLSTATE `22P05` |
| `0x03` | `kNumber` | `[0x03][flags: u8][exp10: i32 LE][sig_len: u32 LE][sig_digits]` + optional `[raw_len: u32 LE][raw_text]` | `flags` bit 0 (`0x01`) = negative; bit 1 (`0x02`) = `raw` matches `sig_digits` (omits duplicate raw text). Preserves arbitrary-precision decimals (e.g., `1e500`, exponent magnitude up to `10^9`) and canonical equality (`1 == 1.0 == 1e0`, `-0.0 == 0`). |
| `0x04` | `kBoolFalse` | `[0x04]` | JSON `false` |
| `0x05` | `kBoolTrue` | `[0x05]` | JSON `true` |
| `0x06` | `kArray` | `[0x06][count: u32 LE][end_offsets: count * u32 LE][elem_0 ...]` | O(1) element lookup (`BinaryGetIndex`, supports negative indices) |
| `0x07` | `kObject` | `[0x07][count: u32 LE][key_end_offsets: count * u32 LE][val_end_offsets: count * u32 LE][key_0 ...][val_0 ...]` | Keys deduplicated last-wins and sorted by PostgreSQL `(key.size(), memcmp(key))` for O(log N) binary search (`BinaryGetField`) |

### Validation, Zero-DOM Operators & MemComparable Key Encoding

- **Validation Errors**: `\u0000` in keys/strings -> `22P05`; nesting depth `> kMaxNestingDepth (256)` -> `54000`; malformed JSON / invalid UTF-8 / trailing tokens -> `22P02`; `jsonb_array_length` or `jsonb - idx` on non-array -> `22023`.
- **Zero-DOM Read Path**: `BinaryTypeOf`, `BinaryArrayLength`, `BinaryGetField`, `BinaryGetIndex`, `BinaryExtractPath`, `BinaryExists`, `BinaryContains`, `CompareBinary`, `FormatBinaryToText`, and `FormatBinaryPretty` inspect binary slices directly without building a `JsonbNode` DOM. Mutating operators (`||`, `-`, `#-`, `jsonb_set`, `jsonb_strip_nulls`) decode into `JsonbNode`, transform, and re-encode.
- **MemComparable Key Encoding (`EncodeJsonbAsc`)**: Emits 1-byte `JsonbKind` (`1..6`), followed by:
  - `STRING`: TiDB 8-byte chunked UTF-8.
  - `NUMBER`: sign byte (`0x01` negative, `0x02` zero, `0x03` positive); for positive, sign-flipped `exp10` (4B BE) + 8-byte chunked `sig_digits`; for negative, bitwise-inverted `(sign-flipped exp10 + chunked sig_digits)` so `-10 < -2 < -1.5`. (`ScanInvertedJsonbPayloadSpan` tracks double-inverted negative chunks for `DESC` key decoding.)
  - `BOOL`: `0x00` or `0x01`.
  - `ARRAY`: `count: u32 BE` + recursively encoded elements.
  - `OBJECT`: `count: u32 BE` + for each entry `[key_len: u32 BE][key_bytes][EncodeJsonbAsc(val)]` (length-prefixed keys match PG `(key.size(), memcmp)` directly in byte order).

---

## 6. Scan Hints, Raw Delta Streaming, Compaction & Range Sizing

### 6.1 `ScanReadOptions` (`src/storage/scan_options.hpp`)

```cpp
struct ScanReadOptions {
  bool fill_cache = true;
  bool auto_readahead = false;
  size_t readahead_size = 0;  // 0 = default or adaptive when auto_readahead
};
inline constexpr ScanReadOptions kOltpScanReadOptions{true, false, 0};
inline constexpr ScanReadOptions kOlapScanReadOptions{false, true, 0};
```

OLAP sequential scans, `ANALYZE`, `AUTO-ANALYZE`, index backfills, and sidecar backfills pass `kOlapScanReadOptions` so cold full-table scans bypass the shared LRU Block Cache while engaging RocksDB adaptive sequential readahead. If a query starts on `kOltpScanReadOptions` and trips runtime MLFQ workload demotion (`ExecContext::IsWorkloadDemoted()`), `RowStoreScanSession` seamlessly reopens its iterator at the next unread key with `kOlapScanReadOptions` across all three scan modes (`SERIAL`, `PARALLEL_MODE_A`, and `PARALLEL_MODE_B`).

### 6.2 `ForEachRawDataDeltaInRange` (`src/storage/rocks_engine.cpp`)

Streams committed `cf_data` writes (`kEntryPut` and `kEntryDeleteWithTimestamp`) in `[start_key, end_key)` with commit timestamps in `[min_ts, max_ts]` for Zero-WAL sidecar recovery and tail catch-up:
- Rejects `min_ts < FullHistoryTsLow()` with `INTERNAL_ERROR` rather than silently skipping GC-purged deltas.
- Opens a `cf_data` iterator with `iter_start_ts = min_ts`, `timestamp = max_ts`, `fill_cache = false`, `total_order_seek = true`, and `iterate_upper_bound = end_key`.
- Parses each internal key via `rocksdb::ParseEntry()`. Because `BytewiseComparatorWithU64Ts` returns versions per `logical_key` in strictly descending timestamp order, it invokes `cb(logical_key, commit_ts, is_delete, value)` strictly once for the **first (newest)** version per distinct `logical_key` in `[min_ts, max_ts]`, skipping older shadowed versions.

### 6.3 MVCC Watermark Advancement & Compaction APIs

- **`AdvanceFullHistoryTsLow(ts_low)`**: Lock-free fast path when `ts_low <= last_ts_low_`; otherwise acquires `ts_low_mu_` and advances `cf_data`, `cf_index`, and `cf_meta` monotonically (tracking per-CF `data_ts_low_`, `index_ts_low_`, `meta_ts_low_` so a transient failure on a later CF never trips RocksDB's monotonicity assertion on retry).
- **`CompactData(canceled)`**: Non-exclusive manual full compaction across `cf_data`, `cf_index`, and `cf_meta` (`bottommost_level_compaction = kForceOptimized`, `max_subcompactions = 4`, serialized by `compact_mu_`, cooperatively abortable with `QUERY_CANCELED`).
- **`CompactKeyRanges(ranges, canceled)`**: Targeted non-exclusive manual compaction strictly over half-open `[start, end)` dropped key ranges (routed per prefix to `cf_data`/`cf_index`/`cf_meta`, `kForceOptimized`). Used by background GC to physically reclaim `DeferredDropQueue` `DeleteRange` tombstones without compacting unrelated tables.

### 6.4 Parallel Split Discovery & `ANALYZE` Sampling

- **`CollectTableSplitKeys(table_id, max_splits)`**: Inspects `cf_data` `ColumnFamilyMetaData` SST boundaries, strips trailing 8-byte UDT timestamps, filters strictly interior endpoints `(global_min, global_max)`, and downsamples to `<= max_splits - 1` equal-byte quantiles using batched `DB::GetApproximateSizes(INCLUDE_FILES | INCLUDE_MEMTABLES)`.
- **`EstimateRangesApproximateBytes(ranges)`**: Passes raw logical keys (RocksDB's UDT `GetApproximateSizes` appends `kMaxU64Ts` internally). For closed ranges `[start, end]` (`inclusive_end = true`), passes `(start, end + '\0')`, which lies strictly above every version of `end` and strictly below every distinct key `> end` in the prefix-free keyspace.
- **`PlanTableSampleRanges(storage_id, target_buckets, min_bytes_for_sampling)`**: Returns an exact single-range plan below `min_bytes_for_sampling` (default `4 MiB`). Above threshold, collects interior SST boundaries (falling back to O(log N) first/last key probes + up to 12 rounds of `ComputeMidpointKey` bisection on single-SST or unflushed-MemTable tables), coalesces zero-byte sub-block slices, and selects `target_buckets` disjoint ascending ranges via deterministic Efraimidis-Spirakis byte-weighted sampling without replacement (`score_i = log(u_i) / weight_i`, seeded by `(storage_id, estimated_total_bytes)`).

---

## 7. `RowStoreScanSession`: Parallel Execution, Pushdown & 3VL Fault Preservation

`RowStoreScanSession` (`src/execution/scan/row_store_scan_session.cpp`) implements `TableScanSession` over RocksDB MVCC `TxnIterator`s, coordinated by `PhysicalSeqScan` (`src/execution/operators/seq_scan.cpp`).

### 7.1 Execution Modes & Leading-PK Range Narrowing

```text
                      TableScanRequest (+ Pushed RFs & Predicates)
                                           │
               1. Intersect leading-PK Min/Max RFs -> [narrowed_start, narrowed_end)
                  (short-circuit immediately if any RF always_false or min > max)
                                           │
                ┌──────────────────────────┴──────────────────────────┐
                ▼                                                     ▼
      !want_parallel / preserve_order                           want_parallel
                │                                         (Register SSI range ONCE)
                ▼                                                     │
        [Mode::SERIAL]                           ┌────────────────────┴────────────────────┐
        Single lazy TxnIterator                  ▼                                         ▼
        via txn->ScanRange(...)       Split keys found (SSTs or                 Unsplittable keyspace
                                      single-SST bisection >= 8,192 rows)                  │
                                                 │                                         ▼
                                                 ▼                                [Mode::PARALLEL_MODE_B]
                                      [Mode::PARALLEL_MODE_A]                     Shared `ScanRangeNoSsi`
                                      • `DynamicRangeQueue` (4× workers morsels)  under `iter_mu_` -> copy
                                      • Independent per-worker `ScanRangeNoSsi`   raw rows into worker
                                      • Chunk-boundary work-stealing splits       `RawRowArena` -> decode
                                        via `MaybeSplitActive()`                  & filter lock-free
```

- **Leading-PK Runtime Filter Narrowing**: `ComputeNarrowedTableRangeFromPushedRfs` intersects pre-encoded MemComparable `[encoded_min_key, encoded_max_key]` bounds from all pushed single-column HashJoin Runtime Filters targeting `table.pk_col_indices[0]` (skipped on keyless `_rowid` tables).
- **Single-SST Mode-A Bisection**: Even when a large table resides in 1–2 SSTs or an unflushed MemTable, if `estimated_rows >= max(min_parallel_rows, 8192)`, `Open()` probes `[first_key, last_key]` in O(log N) via `ScanRangeNoSsi` and breadth-first bisects with `ComputeMidpointKey` up to `4 * requested_workers` balanced morsels.

### 7.2 Pushed Predicate Extraction & PostgreSQL 3VL Fault Preservation

`ExtractPushedAndResidualPredicates` (`src/execution/operators/seq_scan.cpp`) flattens top-level `AND` conjuncts and extracts single-column `PushedColumnPredicate`s (`EQ`, `NE`, `LT`, `LE`, `GT`, `GE`, `IS_NULL`, `IS_NOT_NULL`, `IN_LIST` from homogeneous `OR`-of-`EQ`, and coalesced `(GE, LE)` pairs merged into `BETWEEN`) with strict exact-type validation (including `NUMERIC(precision, scale)`).

To preserve PostgreSQL's strict left-to-right three-valued logic (3VL) runtime error semantics (for example, `WHERE a = 1 AND 1 / b > 0` where a row has `a IS NULL` and `b = 0`):
1. `MayPhysicalExprFault(expr)` conservatively flags any expression containing `UNARY`, `CAST`, `SCALAR_FUNC`, `SUBQUERY`, or non-comparison `BINARY` operators (`/`, `%`, `+`, `-`, `*`).
2. A backward suffix pass computes `has_trailing_faulting[i]` (`true` iff any later conjunct `j > i` may fault).
3. **Barrier Rule 1 (After a Faulting Conjunct)**: Once any potentially-faulting conjunct is encountered (`seen_potentially_faulting = true`), **no** later conjunct may be pushed ahead of it into Stage 1.
4. **Barrier Rule 2 (Ahead of a Faulting Conjunct)**: Because `FALSE AND <fault>` short-circuits cleanly while `NULL AND <fault>` **must** evaluate `<fault>` (raising division-by-zero), any conjunct `i` with `has_trailing_faulting[i] == true` may be pushed **only** if it can never evaluate to SQL `NULL`:
   - `IS NULL` / `IS NOT NULL`, or
   - A comparison on a column that is statically `NOT NULL` (`!col.nullable` or part of `pk_col_indices`).
   All other conjuncts remain in `residual_filter` to execute in exact left-to-right order.

### 7.3 Two-Stage Late Materialization & Adaptive Arena Bounding

When a scan projects columns not referenced by pushed predicates, Runtime Filters, or `residual_filter`, `BuildLateMatPlan()` partitions projected columns into `early_targets_` and `late_targets_` (plus `extra_stage1_targets_` for non-projected filter columns):

1. **Inline Stage-1 Rejection**: When pushed predicates exist and no Runtime Filters require pre-predicate RF counters (`use_inline_pushed_filter_`), `FetchSerialBatch` and `FetchModeABatch` decode only `early_targets_` + `extra_stage1_targets_` per row and invoke `EvalInlinePushedPreds` **before** copying raw wide row bytes into `RawRowArena`. Rejected rows never enter the arena and never touch deferred columns.
2. **Adaptive Soft Arena Limit**: `ComputeRowStoreSoftArenaLimit` caps `RawRowArena` batch growth (`RawRowArena::kMaxRetainedBytes` when pool headroom `> 4 MiB`; tightens to `max(32 KiB, avail / 8)` when remaining `RootMemoryPool` headroom drops to `<= 4 MiB`), and gracefully stops the batch early on `OUT_OF_MEMORY` once at least one row is buffered.
3. **Stage-2 Deferred Decode**: After pushed RFs, batch pushed predicates, and `residual_filter` narrow surviving indices to `final_count`, Stage 2 decodes `late_targets_` strictly for `final_raw_idx[0 .. final_count - 1]`, then clears `RawRowArena` (shrinking retained capacity back to `<= 256 KiB`).
