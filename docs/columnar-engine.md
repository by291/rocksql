# RockSQL Native PAX Columnar Engine (`src/columnar/`)

`src/columnar/` (compiled into `rocksql_execution`) implements an opt-in, per-table native PAX (Partition Attributes Across) columnar replica engine designed for HTAP analytical acceleration. Columnar replicas lag asynchronously behind RockSQL's authoritative RocksDB UDT row store via `ChangeStream`, never block OLTP commits, guarantee full MVCC snapshot consistency (including `REPEATABLE READ`, `SERIALIZABLE` SSI, and same-transaction RYOW), and require zero dedicated WAL for crash recovery.

`src/columnar/` is strictly acyclic over `src/catalog/` (with `protobuf::libprotobuf`, `lz4`, and `zstd` linked `PRIVATE`), maintaining zero transitive dependencies on `parser/`, `binder/`, `function/`, `plan/`, `optimizer/`, `execution/`, `ddl/`, `server/`, `<rocksdb/...>`, or `<asio/...>`.

See [architecture.md](architecture.md) for the module DAG, [storage-engine.md](storage-engine.md) for the authoritative RocksDB row store, and [query-optimizer.md](query-optimizer.md) for cost-based `ROW_ROCKSDB` vs. `COLUMNAR_PAX` access-path selection.

---

## 1. Manual DDL Syntax & `ColumnarReplicaSpec`

Columnar replicas are configured explicitly per table via PostgreSQL-compatible `WITH (...)` / `ALTER TABLE ... SET (...)` / `RESET (...)` storage parameters (`src/binder/bind_ddl.cpp`, `src/catalog/catalog_types.hpp`):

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

`src/execution/scan/table_scan_session.hpp` defines the unified vectorized scan interface bridging `PhysicalSeqScan` (`rocksql_execution`) to both `ColumnarScanSession` (`src/execution/scan/columnar_scan_session.cpp`) and `RowStoreScanSession` (`rocksql_execution`):

- **`TableScanRequest`**: Carries `table`, `projected_col_indices` (empty for zero-column `SELECT COUNT(*)`), `txn`, `pushed_predicates` (`PushedColumnPredicate` supporting `EQ`, `NE`, `LT`, `LE`, `GT`, `GE`, `IS_NULL`, `IS_NOT_NULL`, `IN_LIST`, `BETWEEN` with pre-encoded `KeyCodec::EncodeValueAsc` bounds), `pushed_rfs` (`PushedRuntimeFilter` with optional MemComparable `[encoded_min_key, encoded_max_key]` and `always_false` flag), `preserve_order`, `max_batch_rows` (`1,024`), `memory_pool`, `workload_budget`, `activity`, `cancel_flag`, and `catchup_timeout_ms` (default `100 ms`).
- **Lifecycle**: `Open(req)` -> check `NeedsRowStoreFallback()` -> `RecommendedWorkers(max)` -> parallel `OpenWorker(id, n)` / `NextChunk(id, &out)` / `CloseWorker(id)` -> `Telemetry()` -> `Close()`.
- **`TableScanTelemetry`**: Reports `rows_scanned`, `rows_filtered_pushed`, `rows_filtered_rf`, `row_groups_total`, `row_groups_pruned_zonemap`, `row_groups_pruned_rf`, `mini_blocks_total`, `mini_blocks_skipped_late_mat`, `delta_rows_merged`, `pax_bytes_read`, and `fell_back_to_row_store` into `EXPLAIN (ANALYZE, BUFFERS)`.

---

## 3. On-Disk Directory & File Layout

Each live replica owns an isolated directory keyed by its monotonic `replica_id`:

```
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

Every persistent file (`.pax`, `.del`, `manifest.pb`) uses a strict POSIX atomic publication protocol: write temporary staging file -> `fsync(fd)` -> `close(fd)` -> atomic `rename(tmp, target)` -> `fsync(parent_dir)`. Unfinished `.tmp*` files or orphaned `r_<id>` directories are automatically swept during `ColumnarManager::RecoverOnOpen()`.

---

## 4. Native `.pax` Segment Binary Format

`PaxSegmentWriter` (`src/columnar/pax_segment_writer.{hpp,cpp}`), `PaxSegmentReader` (`src/columnar/pax_segment_reader.{hpp,cpp}`), `pax_format.hpp`, and `src/columnar/proto/columnar.proto` define the immutable `.pax` file layout:

```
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
| 1 | `RLE` | `n >= 4`, `num_runs <= n / 4`, and `rle_size < plain_size` | `[num_runs: u32 LE][run_lens: num_runs * u32 LE][PLAIN run values]` (uses `ElementsBitEqual`: bit-exact `FLOAT8` and exact `{months, days, usecs}` `INTERVAL`) |
| 2 | `DICTIONARY` | `n >= 4`, `distinct <= min(4096, n / 2)`, and `dict_size < plain_size` | `[dict_size: u32 LE][PLAIN dict entries][code_bit_width: u8][bit-packed n codes]` |
| 3 | `DELTA_BITPACK` | Integer-like types (`INT4`, `INT8`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `_commit_ts`), `n >= 2`, monotonic non-decreasing, `delta_size <= for_size && delta_size < plain_size` | `[first_val: u64 LE][bit_width: u8][bit-packed (n - 1) non-negative deltas]` |
| 4 | `FOR_BITPACK` | Integer-like types, `n >= 2`, `for_size < plain_size` | `[min_val: u64 LE][bit_width: u8][bit-packed n offsets (val - min_val)]` |
| 5 | `PLAIN` | Fallback for all types | Fixed-width: contiguous little-endian elements; Varlen: `[offsets: (n + 1) * u32 LE][flat_bytes]` |

### Key Encoding & Compression Details

- **Bit-Exact `DICTIONARY` Keys**:
  - `FLOAT8` keys deduplicate on raw `std::bit_cast<uint64_t>(double)` so `-0.0` vs. `+0.0` and distinct NaN payloads survive bit-exact.
  - 16-byte types (`NUMERIC`, `INTERVAL`, `UUID`) deduplicate via `Raw16Key` hashed with `HashRawBytes64`.
  - Variable-length types deduplicate on zero-copy `std::string_view` keys.
- **Tight `0..64`-Bit Packing**: `BitPackU64` / `BitUnpackU64` pack codes, FOR offsets, and deltas tightly using word-level extraction (`bit_width = 0` emits 0 bytes for constant sequences). `DecodePaxMiniBlockToVector` hoists fixed-width type dispatch outside inner row loops.
- **`PaxDecodeScratch` & `<zstd.h>` Header Isolation (`src/columnar/pax_codec.hpp`, `src/columnar/pax_bitpack.cpp`, `src/columnar/pax_decoder.cpp`)**: `PaxSegmentReader` and `ColumnarScanSession` pass a caller-owned, move-only `PaxDecodeScratch` across Mini-Blocks (`raw_io_buf`, `decompressed_buf`, `slot_to_dense`, `row_to_dense`, `dense_to_run`, `u64_buf`, `dict_views_buf`, and `zstd_dctx`) for zero steady-state allocations and zero `thread_local` state:
  - **Opaque `ZSTD_DCtx` ownership**: `pax_codec.hpp` keeps `<zstd.h>` strictly private to `pax_bitpack.cpp` by storing `std::unique_ptr<void, ZstdDCtxDeleter> zstd_dctx` whose custom deleter `ZstdDCtxDeleter::operator()(void*)` calls `ZSTD_freeDCtx` inside `pax_bitpack.cpp` (making `PaxDecodeScratch` default-constructible and move-only / non-copyable).
  - **Lazy reuse & error fallback**: On the first ZSTD-compressed Mini-Block, `VerifyAndDecompressMiniBlock` lazily initializes `scratch->zstd_dctx` via `ZSTD_createDCtx()` and decompresses with `ZSTD_decompressDCtx` (resetting the context via `ZSTD_DCtx_reset` on error). If `scratch == nullptr` or `ZSTD_createDCtx()` fails, it falls back cleanly to one-shot `ZSTD_decompress`.
- **Zero-Churn Varlen Decode & `StringHeap` Reuse (`src/columnar/pax_encoder.cpp` / `src/columnar/pax_decoder.cpp`, `src/common/vector/vector.{hpp,cpp}`)**:
  - **Unaligned LE offset parsing**: `ParseVarlenPlain` and `ParsedVarlenPlain::At` read `[offsets: (n + 1) * u32 LE]` via `LoadU32Le` instead of byte-shift loops.
  - **`DICTIONARY` varlen interning (`dict_views_buf`)**: For byte-slice varlen columns (`TEXT`, `BYTEA`, `JSONB`), `DecodeDictVarlenBytesTyped` detaches `out_vec` once via `GetData<std::string_view>()` and obtains `StringHeap& heap = out_vec->GetStringHeapMutable()`. When `is_identity || dict_size <= out_n`, it eagerly interns all `dict_size` dictionary entries once into `ws->dict_views_buf` and scatters `std::string_view` handles per row; on sparse selections (`out_n < dict_size`), it fills `ws->dict_views_buf` with empty `std::string_view{}` (`data() == nullptr` sentinel) and interns each referenced dictionary code lazily on first hit. Composite `ARRAY` and `STRUCT` dictionary entries continue decoding through `DecodeCompositeCell` into `out_vec`.
  - **`PLAIN` varlen bulk slab copy**: On the identity fast path (`row_map.is_identity`), `TEXT`/`BYTEA`/`JSONB` decoding allocates a single contiguous slab via `heap.AllocateBytes(parsed.total_bytes)`, performs one bulk `std::memcpy` of `flat_bytes`, and populates `str_dst[k]` directly from `LoadU32Le` offsets; on non-identity (`optional_sel != nullptr`), it copies each selected cell directly via `heap.AddString(parsed.At(dense_idx))` with zero per-row `DetachForWrite()` calls.
  - **Growable reusable `StringHeap`**: Blocks grow geometrically from `256 B` / `4 KiB` up to `kMaxBlockSize = 64 KiB`, while `Reset()` clears oversized `large_blocks_` (`> 64 KiB`) and retains up to `kMaxRetainedBlockBytes = 256 KiB` of reusable slabs across batches.
- **Conditional Outer Block Compression (`< 95%` Gate)**: `ApplyOuterCompression` attempts the replica's configured `ZSTD` (default level `3`) or `LZ4` codec on the encoded Mini-Block bytes. Outer compression is kept **strictly when `comp_size * 100 < raw.size() * 95`**; otherwise the Mini-Block is stored verbatim with `ColumnarCompression::NONE` to avoid wasted decompression CPU on incompressible data.

### All 15 PostgreSQL Types + `_rowid` Support Matrix

| SQL Type | PAX Physical Storage | Eligible Encodings | RowGroup ZoneMap (`KeyCodec::EncodeValueAsc`) |
|---|---|---|---|
| `BOOLEAN` | 1B fixed (`0x00`/`0x01`) | `RLE`, `DICTIONARY`, `PLAIN` | Exact (`<= 128B`) |
| `INT4`, `DATE` | 4B LE (`i32`; sign-extended to `i64` for bitpack) | All 5 (`RLE`, `DICTIONARY`, `DELTA_BITPACK`, `FOR_BITPACK`, `PLAIN`) | Exact (5B) |
| `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `_rowid` | 8B LE (`i64`) | All 5 (`RLE`, `DICTIONARY`, `DELTA_BITPACK`, `FOR_BITPACK`, `PLAIN`) | Exact (9B) |
| `FLOAT8` | 8B LE (`bit_cast<u64>`, bit-exact `-0.0`/NaN) | `RLE`, `DICTIONARY`, `PLAIN` | Exact (9B, PG float order) |
| `NUMERIC(p, s)` | 16B LE (`Int128` unscaled) | `RLE`, `DICTIONARY`, `PLAIN` | Exact (17B) |
| `INTERVAL` | 16B LE (`months:u32 \| days:u32 \| usecs:i64`) | `RLE`, `DICTIONARY`, `PLAIN` | Exact (17B via `IntervalTotalUsecs`) |
| `UUID` | 16B raw bytes | `RLE`, `DICTIONARY`, `PLAIN` | Exact (17B) |
| `TEXT`, `BYTEA`, `JSONB` | Varlen `[offsets][flat_bytes]` (JSONB binary) | `RLE`, `DICTIONARY`, `PLAIN` | Exact if all non-NULL encoded keys `<= 128B`; disabled otherwise |
| `ARRAY`, `STRUCT` | Varlen `[offsets][EncodeCompositeCell bytes]` | `RLE`, `DICTIONARY`, `PLAIN` | Exact if all non-NULL encoded keys `<= 128B`; disabled otherwise |

---

## 6. 128-Byte ZoneMap Pruning & O(1) Mini-Block Late Materialization

### 6.1 RowGroup ZoneMap & Runtime Filter Pruning (`EvaluateZoneMapPruning`)

Each `ColumnChunkMeta` stores a `ColumnZoneMap { has_zone_map, has_non_null, null_count, min_encoded_key, max_encoded_key }`. Bounds are MemComparable ascending keys (`KeyCodec::EncodeValueAsc`) capped at `kMaxZoneMapKeyBytes = 128` bytes; if any non-NULL value in a RowGroup exceeds 128 encoded bytes, `has_zone_map` is cleared to `false` so wide blobs never inflate footers or cause false pruning.

Before reading any Mini-Block of a RowGroup, `PaxSegmentReader::CanPruneRowGroup()` evaluates every `PushedColumnPredicate` and `PushedRuntimeFilter` in O(1):
- **`IS_NULL`**: prunes iff `null_count == 0`.
- **`IS_NOT_NULL`**: prunes iff `!has_non_null`.
- **`EQ`**: prunes if literal is NULL, `!has_non_null`, or `encoded_lo < min || encoded_lo > max`.
- **`NE`**: prunes if literal is NULL, `!has_non_null`, or `has_zone_map && min == max && min == encoded_lo`.
- **`LT` / `LE` / `GT` / `GE`**: prunes when `min >= lo` / `min > lo` / `max <= lo` / `max < lo` (or NULL / all-NULL).
- **`BETWEEN`**: prunes if either bound is NULL, `lo > hi`, `!has_non_null`, or `max < lo || min > hi`.
- **`IN_LIST`**: prunes if no non-NULL literals exist, `!has_non_null`, or every `encoded_in[i]` lies outside `[min, max]`.
- **Pushed Runtime Filters**: prunes immediately on `always_false == true`, or for single-column RFs when `!has_non_null` or `[min, max]` is disjoint from `[rf.encoded_min_key, rf.encoded_max_key]`.
- **Historical Pre-`ADD COLUMN` Segments**: When a predicate targets a `col_id` absent from an older `.pax` RowGroup, `SynthesizeMissingColumnZoneMap` synthesizes an exact constant ZoneMap from `col_def.missing_default_value` (or all-NULL when unset), enabling O(1) pruning without ever falsely dropping rows.

### 6.2 Two-Stage 4K Mini-Block Late Materialization (`ColumnarScanSession`)

For each non-pruned RowGroup, `AdvanceRowGroupMiniBlock` processes one 4,096-row Mini-Block at a time:

```
  Mini-Block (4,096 rows)
         │
         ▼
  [Step 1] MVCC & Delete Visibility:
           • Fast path when `footer.max_commit_ts <= read_ts`: skips `_commit_ts` decode entirely
             (if `delete_map` is empty, marks all `0..mb_rows` visible in O(1); otherwise filters
             deletes via `SegmentDeleteMap::FilterVisibleMiniBlockRows(..., commit_ts = nullptr)`).
           • Historical snapshot path (`max_commit_ts > read_ts`): decodes `_commit_ts` + filters
             via `SegmentDeleteMap::FilterVisibleMiniBlockRows(read_ts)`.
           • (Only if DeltaStore/RYOW non-empty) Decodes `_pk_bytes` & suppresses overridden PKs
           ──► mb_sel (0 .. 4,096 visible row offsets)
         │ (if empty -> skip entire Mini-Block!)
         ▼
  [Step 2] Zero-column fast path (`SELECT COUNT(*)` with no filters):
           emit `pending_zero_col_rows = mb_sel_count` with ZERO user column I/O!
         │
         ▼
  [Step 3] Stage 1 (Filter Columns): For each Stage1ColGroup (grouped by col_idx):
           • DecodeMiniBlockColumn(..., &mb_sel, mb_sel_count) compactly into [0..mb_sel_count)
           • EvalPushedPredicateOnVector + single-column RF (swapping `filter_vec` in/out of
             `rf_chunk` via RAII guard so `VectorBuffer` refcount stays 1 with zero CoW churn)
           • Remap surviving local indices back onto `mb_sel` (recording `stage1_out_maps`
             for any projected Stage-1 column)
           • If 0 survivors: ++mini_blocks_skipped_late_mat -> SKIP ALL STAGE-2 COLUMNS (0 disk I/O!)
         │
         ▼
  [Step 4] Stage 2 (Deferred Payload Columns & Stage-1 Handoff):
           • Projected Stage-1 columns reuse their already-decoded vectors (zero-copy `std::swap`
             when 100% pass-through; compact `GatherFlatVector` across composed Stage-1 maps when
             narrowed) — zero duplicate disk reads or decodes
           • Non-Stage-1 payload columns: DecodeMiniBlockColumn(..., &mb_sel, mb_sel_count) ONLY
             for surviving row offsets
           • Apply composite Runtime Filters via reusable `w->comp_sel` (cleared per Mini-Block)
           • Slice out `<= 1,024`-row DataChunks (`kStandardVectorSize`)
```

#### Stage-1 -> Stage-2 Handoff & Per-Mini-Block Scratch Invariants

- **Zero-Duplicate-Decode Stage-1 Reuse (`out_slot_to_stage1_group_` & `stage1_out_maps`)**: `BuildColumnPlans()` precomputes `out_slot_to_stage1_group_` (sized to `projected_col_indices_.size()`, `-1` for non-Stage-1 columns). For each Stage-1 group `g`, `WorkerState::stage1_out_maps[g]` starts empty (representing identity `[0..mb_sel_count)` relative to `w->stage1_vecs[g]`). Whenever any Stage-1 group `g` narrows surviving rows (`local_count < mb_sel_count`), `AdvanceRowGroupMiniBlock` composes `stage1_out_maps[p]` in-place (`ComposeSelectionInPlace`) in $O(\text{local\_count})$ across every already-decoded projected group `p <= g`, handling arbitrary multi-group filter chains (e.g., `l_shipdate`, `l_discount`, and `l_quantity` all filtered and projected). At Stage 2, for every `out_slot` backed by Stage-1 group `g`:
  - **100% pass-through (`stage1_out_maps[g].empty()`)**: Executes an $O(1)$ zero-copy `std::swap(w->mb_chunk.data(out_slot), w->stage1_vecs[g])`; the recycled buffer is reset/detached in-place on the next Mini-Block.
  - **Narrowed (`!stage1_out_maps[g].empty()`)**: Resets `out_vec` and runs `GatherFlatVector(w->stage1_vecs[g], out_map, mb_sel_count, &out_vec)`, issuing zero disk `::pread`s and zero PAX decodes.
  - **Strict `VectorType::FLAT` output contract**: Both paths keep every column of `w->mb_chunk` strictly `VectorType::FLAT` across all 15 SQL types (including `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, and `STRUCT`), satisfying downstream execution operators without dictionary indirection.
- **Reusable `WorkerState::comp_sel` for Composite Runtime Filters**: Multi-column composite Runtime Filters evaluate against `w->mb_chunk` using the worker's persistent `SelectionVector comp_sel` passed in-place (`out_sel == in_sel`) into `RuntimeFilterState::FilterChunkComposite`, eliminating per-Mini-Block `SelectionVector` heap allocations. As a strict correctness invariant, `AdvanceRowGroupMiniBlock` explicitly calls `w->comp_sel.clear()` at the start of every Mini-Block before the `composite_rf_indices_` loop so surviving indices from Mini-Block `N` can never leak into Mini-Block `N + 1`, and slices `w->mb_chunk` iff `comp_count < mb_sel_count && !w->comp_sel.empty()`.
- **Zero-I/O Late Materialization**: Because `DecodePaxMiniBlockToVector` accepts `optional_sel` + `sel_count`, varlen strings and composite `ARRAY`/`STRUCT` cells are never materialized for unselected rows, and when `sel_count == 0`, `DecodeMiniBlockColumn` issues **zero** `::pread` calls.

---

## 7. Mutable Layer: `SegmentDeleteMap`, `DeltaStore` & `ReplicaSyncWorker`

### 7.1 `SegmentDeleteMap` (`.del`, `src/columnar/segment_delete_map.{hpp,cpp}`)

Immutable `.pax` segments handle `UPDATE` and `DELETE` via a companion timestamped delete map (`global_row_id -> delete_ts`):

- **Exact MVCC Visibility Rule**: Physical row `r` with creation timestamp `commit_ts` is visible at `read_ts` iff:
  ```
  commit_ts <= read_ts  &&  (r not in delete_map  ||  delete_map[r] > read_ts)
  ```
- **Monotonic Write-Once Invariant**: A physical row in an immutable `.pax` segment can only be logically deleted once; `MarkRowDeleted(row_id, delete_ts)` preserves any existing smaller or equal `delete_ts`.
- **Lazy PK Hash Index**: On the first `MarkPkDeleted(reader, pk_bytes, delete_ts)` against a segment, `EnsurePkIndexBuilt` scans `kSystemPkColId` outside `mu_` (serialized by `pk_index_build_mu_`) to build `pk_hash -> vector<uint32_t>` without blocking concurrent scan readers holding `std::shared_lock<std::shared_mutex>(mu_)`, then swaps it under `mu_`.
- **Binary `.del` Persistence Layout** (written in sorted `global_row_id` order via `SaveAtomic`):
  ```
  [magic "RSDL" (4B) | version = 1 (u16 LE) | flags = 0 (u16 LE) | count (u32 LE)]
  [(global_row_id: u32 LE, delete_ts: u64 LE) × count]
  [xxh3_64 (u64 LE)]
  ```

### 7.2 Evolution-Aware `DeltaStore` & Auto-Flush (`src/columnar/delta_store.{hpp,cpp}`)

- **Per-PK MVCC Version Chains**: Maps `logical_pk -> vector<DeltaVersion{commit_ts, is_delete, raw_row_payload}>` strictly ascending by `commit_ts`. Raw payloads retain their original 2-byte `RowCodec` `schema_version` header so mixed pre-/post-`ADD COLUMN`/`DROP COLUMN` writes decode accurately against `TableCatalogEntry::schema_history`.
- **Snapshot Materialization (`BuildSnapshotAt(read_ts)`)**: Produces an immutable `DeltaSnapshot` containing:
  - `override_pks`: every `logical_pk` with **any** version at `commit_ts <= read_ts` (suppressing older `.pax` physical rows even before `.del` persistence).
  - `visible_rows`: live rows whose newest version `<= read_ts` has `!is_delete`.
- **Multi-Version Flush (`FlushToPaxSegment`)**: Writes **every** `PUT` version in a PK's chain into the new `.pax` segment and records every superseded row in the new segment's `SegmentDeleteMap` with its successor's `commit_ts` (e.g., `PUT@10`, `PUT@20`, `DELETE@30` -> `row(10) del_ts=20`, `row(20) del_ts=30`), preserving 100% MVCC visibility for concurrent historical `REPEATABLE READ` snapshots across the flush boundary.
- **Auto-Flush & Reader-Safe Swap**: `SyncFromChangeStream` auto-flushes `DeltaStore` to a new `.pax` segment + atomic `manifest.pb` once `RowCount() >= row_group_target_rows` (default `65,536`) **or** `ApproxBytes() >= delta_flush_bytes` (default `16 MiB`). Flushing swaps in a **brand-new `DeltaStore`** instance rather than clearing the old one, keeping pinned `ReplicaSnapshot` readers isolated.

### 7.3 `ReplicaSyncWorker` & `ChangeStream` Dekker Handshake

- **Cooperative `L1_INTERACTIVE` Execution**: `ColumnarManager::WakeSync()` schedules `RunCooperativeSyncPass()` on `CooperativeScheduler` at `WorkloadTier::L1_INTERACTIVE` (`bypass_queue_cap = true`), yielding cooperatively to `L0_OLTP` via `ShouldYieldFast` / `YieldIfHigherPriorityWaiting` — requiring zero dedicated OS threads and never delaying OLTP commits.
- **Total-Order Dekker Wakeup Fence**: `WakeSync()` executes `sync_wake_requested_.store(true, seq_cst)` followed by `sync_scheduled_.exchange(true, seq_cst)`. `RunCooperativeSyncPass()` drains while `sync_wake_requested_.exchange(false, seq_cst)`, stores `sync_scheduled_.store(false, seq_cst)`, and re-checks `sync_wake_requested_.load(seq_cst)` — closing StoreLoad reordering lost-wakeup races on ARM64 and x86-TSO.
- **Idle Watermark Advancement**: When unrelated tables commit, `SyncFromChangeStream` checks `TableWriteTsTracker` (`!txn_mgr_->HasTableWritesAfter(tid, cur_vis)` after sampling `now_ts`), advancing `visible_ts_` cleanly so analytical reads on quiet tables never wait.
- **`RESYNC_REQUIRED` Catch-Up Ordering Contract**: If `ChangeStream` (`64 MiB` / `65,536`-batch ring) evicts ahead of a slow replica or encounters an oversized commit, `SyncFromChangeStream` sets `resyncing_ = true` (forcing concurrent scans to fall back immediately), calls `resync_ts = change_stream->ResetCursorToLatest(&sub_)` **strictly before** `RebuildFromStorageLocked(table, storage, resync_ts)` (advancing `min_visible_snapshot_ts_ = max(min_visible_snapshot_ts_, resync_ts)`), and loops to drain subsequent deltas.

---

## 8. `ColumnarScanSession`: Visibility, SSI, RYOW & Fallback Matrix

`ColumnarScanSession::Open(req)` (`src/execution/scan/columnar_scan_session.cpp`) enforces a strict 4-step initialization order:

1. **Mandatory `SERIALIZABLE` SSI Registration**: Unconditionally calls `txn->RecordStorageTableMapping(read_sid, table_id)` and `txn->RecordSsiReadRange(table_prefix, table_prefix_end)` **before** fallback checks or ZoneMap pruning, ensuring even empty or 100%-pruned columnar scans detect write-skew and phantom inserts.
2. **Replica Lookup & Bounded Catch-Up**: Checks `replica->visible_ts() >= read_ts_`. If lagging, calls `ColumnarManager::WaitForVisibleTs(table_id, expected_replica_id, read_ts_, catchup_timeout_ms)` which wakes `ReplicaSyncWorker` and waits in bounded `5 ms` slices (under `ScopedBlockingWait` with `10 ms` cancellation checks for `statement_timeout` / `pg_cancel_backend`).
3. **Halloween-Safe, Spill-Aware RYOW Overlay**: If `req.txn->HasCommittedDataWrites()`, iterates `req.txn->NewCommittedDataIterator(table_prefix, table_prefix_end)` (which exposes only prior committed statements of the current transaction, never the currently executing DML statement — preserving Halloween protection — and transparently merges spilled write-buffer tiers). Builds `ryow_overlay_` (to suppress overridden `.pax` and `DeltaStore` PKs) and `ryow_live_rows_`. Capped at `kMaxRyowOverlayEntries = 65,536`.
4. **Lock-Free Parallel Morsel Queue**: Enqueues one `ROW_GROUP` morsel per `(seg_idx, rg_idx)` in the pinned `ReplicaSnapshot`, plus optional `DELTA_STORE` and `RYOW_OVERLAY` morsels. Parallel scan workers claim morsels lock-free via `next_morsel_idx_.fetch_add(1, memory_order_relaxed)`.

### Complete `NeedsRowStoreFallback()` Trigger Matrix

Whenever `ColumnarScanSession::Open()` sets `NeedsRowStoreFallback() == true`, `OpenUnifiedScanSession` (`src/execution/operators/seq_scan.cpp`) transparently closes the columnar session and executes the query on `RowStoreScanSession`:

| Condition | Why Fallback Triggers |
|---|---|
| `ColumnarManager == nullptr` or `!table->HasReadyColumnarReplica()` | No ready replica exists in catalog |
| `read_ts < table->min_compatible_read_ts` | Historical snapshot predates a storage-rewriting DDL |
| Replica missing, `replica_id` or `storage_id` mismatch, `DROPPING`, or `RESYNCING` | Active lifecycle transition or rebuild in progress |
| `WaitForVisibleTs` returns `false` (expired `catchup_timeout_ms`, default `100 ms`) | Bounds OLAP tail latency during heavy OLTP bursts |
| `read_ts < snapshot->min_visible_snapshot_ts` | Historical snapshot predates an in-place `TRUNCATE` or `RESYNC_REQUIRED` rebuild |
| `ryow_overlay_.size() >= 65536` (`kMaxRyowOverlayEntries`) | Avoids unbounded RAM for huge uncommitted write sets |
| `projected_col_indices.empty() && !composite_rf_indices.empty()` | Zero-column `COUNT(*)` combined with a multi-column composite Runtime Filter |

---

## 9. Online Non-Blocking Backfill & DDL / Schema Evolution Lifecycle

### 9.1 Online Non-Blocking `ALTER TABLE SET (columnar_replica = on)`

Pure reloption `ALTER TABLE ... SET/RESET (columnar_replica ...)` acquires only `SHARE_UPDATE_EXCLUSIVE` MDL (`src/server/mdl_extractor.cpp`), allowing concurrent OLTP `SELECT` (`ACCESS_SHARE`) and `INSERT`/`UPDATE`/`DELETE` (`ROW_EXCLUSIVE`) to proceed unobstructed (`src/ddl/alter_table_executor.cpp`, `src/server/session_utility.cpp`):

```
  1. Allocate fresh `new_replica_id` from `cf_sys["next_columnar_replica_id"]`
  2. Subscribe `pre_backfill_sub = change_stream->Subscribe({table_id})`
  3. Open `backfill_txn` (`REPEATABLE_READ`, `READ_ONLY`) -> captures `backfill_read_ts`
     and pins `OldestActiveReadTs <= backfill_read_ts` so GC cannot purge `(backfill_read_ts, ...]`
  4. `ColumnarManager::PrebuildReplicaSnapshotToDir(table, new_rid, backfill_read_ts, cancel_check)`
     • Streams `cf_data` at `backfill_read_ts` with `kOlapScanReadOptions` (zero BlockCache pollution)
     • Yields cooperatively on `CooperativeScheduler` at `WorkloadTier::L2_OLAP` every 256 rows
     • Writes `.pax` + atomic `manifest.pb` (`applied_ts = backfill_read_ts`) into `r_<new_rid>/`
     • Removes staging dir immediately on any error or `statement_timeout` / cancellation
  5. Close `backfill_txn`
  6. Stage `TableCatalogEntry::columnar_replica` with `flags.replica_only = true`
     • Zero `schema_epoch` bump -> concurrent `REPEATABLE READ` OLTP writers experience ZERO `40001` aborts!
     • Enqueue `old_replica_id` (if reconfiguring) into `DeferredDropQueue`
  7. Commit DDL transaction (on commit failure, RAII `PrebuiltColumnarBackfill` deletes staging dir)
  8. Post-commit (`Session::ExecuteDdl`): `ColumnarManager::ActivatePrebuiltReplica(...)`
     • Loads prebuilt segments from `r_<new_rid>/`
     • Drains `(backfill_read_ts, commit_ts]` from `pre_backfill_sub`
     • If `pre_backfill_sub` hit `RESYNC_REQUIRED`, preserves prebuilt `.pax` files by replaying
       `(backfill_read_ts + 1, ceiling_ts]` via `ForEachRawDataDeltaInRange` (rebuilding only if GC passed it)
     • Attaches `pre_backfill_sub`, registers replica atomically, and calls `WakeSync()`
```

### 9.2 Complete DDL & Schema Evolution Lifecycle

| DDL Operation | MDL Mode | Columnar Replica Handling |
|---|---|---|
| `CREATE TABLE ... WITH (columnar_replica = on)` | `ACCESS_EXCLUSIVE` | Post-commit `OnReplicaCommitted` subscribes `ChangeStream` (Dekker fence), builds `.pax` + `manifest.pb` at `sub.attached_visible_ts()`, and activates. |
| O(1) `ALTER TABLE ADD COLUMN` / `DROP COLUMN` | `ACCESS_EXCLUSIVE` | **Zero replica rewrite.** `replica_id` is preserved; post-commit syncs same-txn DML and advances `visible_ts`. Older `.pax` segments synthesize added columns from `missing_default_value` (or NULL) in O(1) and ignore dropped `col_id`s; `DeltaStore` decodes mixed versions via `schema_history`. |
| `TRUNCATE TABLE` | `ACCESS_EXCLUSIVE` | Rotates `storage_id` and `replica_id` on commit (or clears segments via `ChangeOp::TRUNCATE` advancing `structural_epoch_` and `min_visible_snapshot_ts_`); old segments retire via `LiveSegment::unlink_on_destroy` and old directories reclaim via `DeferredDropQueue`. |
| Full-Table Rewrite `ALTER TABLE` (e.g. `ALTER TYPE`) | `ACCESS_EXCLUSIVE` | Rotates `replica_id`, retires `old_replica_id` to `DeferredDropQueue`, and builds a fresh replica post-commit via `OnReplicaCommitted`. |
| `DROP TABLE` / `ALTER TABLE SET (columnar_replica = off)` | `ACCESS_EXCLUSIVE` / `SHARE_UPDATE_EXCLUSIVE` | Calls `OnReplicaDisabledOrDropped(table_id, old_rid)` (records `old_rid` in a bounded 4,096-entry FIFO `retired_replica_ids_` to reject racing post-MDL activations) and enqueues `old_rid` into `DeferredDropQueue`; `ReclaimRetiredReplicaDir` removes `r_<old_rid>/` once `oldest_active_read_ts >= drop_ts`. |

---

## 10. 3-Step Lock-Free `L2_OLAP` Background Compactor

`ColumnarReplica::Compact` (`src/columnar/columnar_replica.cpp`) merges fragmented `.pax` segments and physically purges obsolete deleted rows strictly where `delete_ts <= safe_gc_ts` without blocking concurrent `ReplicaSyncWorker` updates or analytical scans.

### Trigger Thresholds (`ColumnarManagerConfig`)

A replica is eligible for compaction when **either**:
- `segment_count >= 8` (`compaction_min_segments`), **or**
- `reclaimable_deleted_rows (delete_ts <= safe_gc_ts) / total_segment_rows >= 0.20` (`compaction_delete_ratio_threshold`).

Explicit `VACUUM` flushes all replicas and runs compaction synchronously; background GC schedules one coalesced `WorkloadTier::L2_OLAP` task via `CompactEligibleReplicas(oldest_active_read_ts, schedule_async = true)`.

### Lock Hierarchy & 3-Step Algorithm

**Lock Hierarchy Invariant**: `mutate_mu_` -> `snapshot_mu_` (strictly one direction). `snapshot_mu_` is a leaf mutex never held across disk I/O or `ChangeStream` calls. Compaction I/O executes strictly **outside** `mutate_mu_`:

```
  Step 1: Snapshot  [brief lock on mutate_mu_]
    • Reject if `compacting_`, `DROPPING`, or ineligible.
    • Set `compacting_ = true`, capture `base_segments`, `base_structural_epoch`,
      `base_schema_version = table->schema_version`, reserve `new_seg_id = next_segment_id_++`.
    • Release `mutate_mu_`!

  Step 2: Rewrite  [strictly OUTSIDE mutate_mu_ — concurrent sync/flushes continue!]
    • Open `PaxSegmentWriter` for `seg_<new_seg_id>.pax`.
    • Stream every Mini-Block of `base_segments` (yielding cooperatively at `L2_OLAP` per Mini-Block):
        - Purge rows where `del_ts <= safe_gc_ts`.
        - Keep live rows AND rows where `del_ts > safe_gc_ts` (preserving their `del_ts` in
          `new_del_map` so active historical `REPEATABLE READ` snapshots remain exact).
        - Record `old_to_new[s][old_global_row_id] = new_row_id`.
    • Finish `.pax` file (`fsync` + atomic rename) and open `PaxSegmentReader`.

  Step 3: Atomic Swap  [re-acquire mutate_mu_]
    • Clear `compacting_ = false`.
    • Abort & unlink `created_seg` cleanly if `DROPPING`, `structural_epoch_ != base_structural_epoch`,
      or `latest_table->schema_version != base_schema_version` / `replica_id` changed.
    • Carry over any concurrent deletes that landed on `base_segments[s]` during Step 2 into
      `new_del_map` via `old_to_new[s]`.
    • Merge `[created_seg]` with any newer segments flushed concurrently during Step 2.
    • Persist `new_del_map` (if non-empty) and commit `ColumnarManifest::SaveAtomic`.
    • Mark every replaced `base_segments` entry `unlink_on_destroy = true` (RAII `~LiveSegment()`
      unlinks `.pax`/`.del` only after the last pinned `ReplicaSnapshot` drops to refcount 0).
    • Publish new `ReplicaSnapshot` and increment `compaction_count_`.
```

---

## 11. Atomic Manifest, Zero-WAL `SIGKILL` Recovery & Memory Governance

### 11.1 Atomic `manifest.pb` & Zero-WAL `RecoverOnOpen()`

`ColumnarReplica` maintains **zero columnar WAL**. Durability and `SIGKILL` crash recovery rely solely on atomic `manifest.pb` (`ColumnarManifestPb`: `format_version`, `replica_id`, `table_id`, `storage_id`, `applied_ts`, `next_segment_id`, `generation`, and segment entries) combined with RocksDB's authoritative UDT history (`ColumnarManager::RecoverOnOpen()`, `src/columnar/columnar_manager.cpp`):

1. **Orphan & Temp Sweep**: Deletes stray `.tmp*` files and any `r_<id>` directory whose `replica_id` is not owned by a `READY` table in `Catalog`. Inside valid directories, removes any `.pax`/`.del` file not referenced by `manifest.pb`.
2. **Dekker Fence per `READY` Table**: Subscribes `ChangeStream` **before** sampling `recovered_ts = txn_mgr_->CurrentTimestamp()`, then loads and validates `manifest.pb`, `.pax` footers/headers, and `.del` `XXH3-64` checksums.
3. **3-Branch Recovery Decision**:
   - **Branch 1 (`valid_manifest && applied_ts == recovered_ts`)**: Manifest is already current — zero replay; registers replica immediately.
   - **Branch 2 (`valid_manifest && applied_ts < recovered_ts && applied_ts + 1 >= storage->FullHistoryTsLow()`)**: Zero-WAL incremental tail replay — streams `(applied_ts + 1, recovered_ts]` directly from RocksDB UDT `cf_data` via `ForEachRawDataDeltaInRange`, applies each `PUT`/`DELETE`, advances `visible_ts`, and durably flushes (`FlushDelta`).
   - **Branch 3 (Missing/corrupt manifest, checksum mismatch, `storage_id` mismatch, or `FullHistoryTsLow() > applied_ts + 1`)**: Clears the directory and rebuilds clean `.pax` segments + `manifest.pb` from a live RocksDB snapshot at `rebuild_ts`.

### 11.2 MVCC GC Watermark Clamp (`MinDurableAppliedTs`)

To maximize fast Branch 2 incremental recovery after an unclean crash without allowing a stalled replica to pin RocksDB MVCC GC indefinitely, `Database::RunVacuumInternal` (`src/server/database.cpp`) clamps RocksDB's `full_history_ts_low` advancement against `ColumnarManager::MinDurableAppliedTs()` (the minimum durable `applied_ts` across all active `READY` replicas):

- Defines a staleness escape valve `kColumnarGcLagGuardTs = 100'000` (`min_allowed_gc_ts = max(0, oldest_active_read_ts - 100'000)`).
- Clamps `safe_gc_ts = max(min_applied, min_allowed_gc_ts)` when `min_applied < safe_gc_ts` and caps the final `gc_ts_low` at `max(min_applied + 1, min_allowed_gc_ts)`. If a replica ever falls more than `100,000` timestamps behind, RocksDB GC proceeds safely and `RecoverOnOpen()` detects `applied_ts + 1 < FullHistoryTsLow()` and executes Branch 3 cleanly.

### 11.3 `COLUMNAR_CACHE` Memory Accounting & Observability

Every long-lived columnar heap allocation is accounted against `RootMemoryPool` under `MemoryPoolKind::COLUMNAR_CACHE` (`ForceReserve` / `Release`) and deterministically returns to `0` on close/destruction:
- `PaxSegmentWriter`: in-memory RowGroup `ColumnBuffer` arrays (released on every `FlushRowGroup()`, `Finish()`, and `Abort()`).
- `PaxSegmentReader`: parsed `PaxSegmentFooter` metadata and per-RowGroup `col_id` hash indexes (released on `Close()` / destruction).
- `SegmentDeleteMap`: `row_id_to_delete_ts_` map and lazy `pk_hash_to_row_ids_` index.
- `DeltaStore`: buffered per-PK `DeltaVersion` chains and raw row payloads.

Live per-replica health is exposed via the virtual system table `pg_catalog.rocksql_columnar_replicas` (`ColumnarManager::GetTelemetryRows()`), reporting `table_id`, `schema_name`, `table_name`, `replica_id`, `state` (`READY`/`RESYNCING`/`BACKFILLING`/`DROPPING`), `compression`, `row_group_target_rows`, `applied_ts`, `visible_ts`, `lag_ts`, `segment_count`, `row_group_count`, `live_rows`, `deleted_rows`, `delta_rows`, `compressed_bytes`, `uncompressed_bytes`, and `compaction_count`.
