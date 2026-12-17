# RockSQL Stage 5: Large-Document & Out-of-Line Value Storage Separation (TOAST + `cf_blob` BlobDB) Design Specification

**Date**: 2026-12-17  
**Status**: Builder-Checked — Ready for Approval & Implementation Planning  
**Scope**: Stage 5 of RockSQL's 5-stage PostgreSQL-compatible document database roadmap (following Stage 1 JSONB Foundation, Stage 2 Document Indexing & CBO, Stage 3 SQL/JSON Path, and Stage 4A/4B Standard SQL/JSON + `JSON_TABLE`).

---

## 1. Motivation & Design Goals

RockSQL currently encodes every column of a live table row inline into a single RocksDB value in `cf_data` (`RowCodec v2`). Although `RowCodec::ForEachProjectedCell` already skips unprojected varlen columns in O(1) via cumulative end-offsets, storing multi-kilobyte or multi-megabyte `JSONB`, `TEXT`, or `BYTEA` payloads inline inside `cf_data` causes four structural bottlenecks for document workloads:

1. **Projected Scan & Filter Read Amplification**: `SELECT id, status FROM docs WHERE status = 'open'` must still read and decompress entire 2 MB `cf_data` rows from RocksDB SST blocks just to extract 12 bytes of scalar columns. Even `RowStoreScanSession`'s two-stage late materialization copies full inline rows into `RawRowArena` for surviving rows.
2. **Non-Document `UPDATE` Write Amplification & `ChangeStream` Pressure**: `UPDATE docs SET status = 'done' WHERE id = 1` reads the entire 2 MB `doc JSONB`, re-encodes it, rewrites 2 MB into `cf_data`, and pushes 2 MB into the 64 MiB `ChangeStream` ring buffer (triggering avoidable `RESYNC_REQUIRED` storms on attached PAX columnar replicas).
3. **RocksDB LSM Compaction Write Amplification**: Large inline values in `cf_data` are repeatedly rewritten across L0 -> L6 LSM compaction levels, evicting hot OLTP rows from the shared RocksDB Block Cache.
4. **O(1) DDL Reclamation**: Metadata-only `ALTER TABLE DROP COLUMN` cannot reclaim space for dropped large columns without a full table rewrite unless large values are addressable by `(storage_id, col_id)`.

### Core Goals
- **Two-Layer Long-Term Separation**: Combine **per-column PostgreSQL-style TOAST** (inline compression + fixed 28-byte out-of-line `ExternalToastPointer` in `cf_data`) with a **dedicated UDT column family `cf_blob` (`0x04`) backed by RocksDB 11.8.1 Integrated BlobDB**.
- **Uniform Varlen Coverage**: Support `JSONB`, `TEXT`, and `BYTEA` uniformly (all three share raw varlen cell encoding in `RowCodec`).
- **Zero-Migration Backward Compatibility**: Existing `RowCodec v2` rows remain valid in-place with zero byte overhead on small rows; opening a pre-Stage-5 data directory auto-creates `cf_blob` and harmonizes `full_history_ts_low`.
- **Zero-Scan Native UDT MVCC GC**: Preserve RockSQL's scan-free MVCC GC architecture (`IncreaseFullHistoryTsLow`) via strict **single-owner blob lifecycle + atomic UDT delete tombstones** — no background `cf_data` scanner, no cross-row refcounting.
- **Zero Read/Write Amplification on Non-Doc `UPDATE` & Projected Scans**:
  - `SELECT id, status FROM docs` performs **0** `cf_blob` reads.
  - `RowStoreScanSession` Stage 1 filters on compact `cf_data`; Stage 2 fetches needed blobs strictly for surviving rows in a single batched `MultiGet`.
  - `UPDATE docs SET status = 'done'` preserves unchanged 28-byte `ExternalToastPointer`s verbatim without reading or writing `cf_blob` (including across PK-changing updates, point-update plans, and EPQ refreshes).
- **O(1) `DROP TABLE`, `TRUNCATE`, and `ALTER TABLE DROP COLUMN` Reclamation**: Keying `cf_blob` by `[0x04][storage_id:4B BE][col_id:4B BE][blob_id:8B BE]` enables instant range-delete reclamation via `DeferredDropQueue` + `DeleteRangeUdt` + `CompactKeyRanges`.
- **Full HTAP / Sidecar / `ANALYZE` Transparency**: `StorageAccess` exposes snapshot-scoped `GetBlobAtTimestamp` / `MultiGetBlobsAtTimestamp` so `ColumnarReplica`, `DeltaStore`, `Vector/Text/Graph` sidecars, and `StatsAnalyzer` work transparently without requiring a `Transaction*`.
- **Strict Layering & Zero New Dependencies**: Respect `scripts/check_layer_deps.py` (`<rocksdb/...>` strictly confined to `storage/rocks_engine*.cpp`; `<lz4.h>` / `<zstd.h>` strictly confined to `storage/toast_codec.cpp`; zero new `vcpkg.json` packages; zero `dynamic_cast`; zero new `thread_local`).

### Non-Goals
- Content-addressed cross-row deduplication (avoids refcount write conflicts and mark-and-sweep GC).
- Partial/chunked sub-document byte-range reads inside a single `cf_blob` value (Stage 1's zero-DOM `jsonb_patch` already avoids DOM parsing during updates, and Stage 5 eliminates `cf_data` / LSM amplification).
- `enable_blob_direct_write` in RocksDB 11.8.1 (explicitly incompatible with User-Defined Timestamps).
- Per-column TOAST for composite `ARRAY`/`STRUCT` or `VECTOR` in Stage 5 (the `RowCodec` TOAST bitmap and 28-byte `ExternalToastPointer` are type-agnostic, so additional varlen types can opt in later with zero format change).
- Toasting secondary/unique B-Tree index keys inside `cf_index` (secondary/unique B-Tree indexes on multi-MB raw values continue storing inline index keys in `cf_index`; large JSONB columns should be indexed via `USING gin` or functional/generated columns).

---

## 2. Storage Layer Architecture (`src/storage/`)

### 2.1 Dedicated UDT Column Family `cf_blob` (`0x04`)

Add a fourth UDT column family `cf_blob` alongside `cf_meta` (`0x03`), `cf_data` (`0x01`), and `cf_index` (`0x02`) in `RocksEngine`:

| Property | Value | Rationale |
|---|---|---|
| Name | `"cf_blob"` (`kCfBlobName`) | Distinct CF keeps `cf_data` hot in Block Cache & preserves `ANALYZE` byte-space consistency |
| Key prefix byte | `KeyCodec::kBlobPrefix = 0x04` | Routed automatically in `DataCfAndNameForKey` (`0x04 -> cf_blob`) |
| Comparator | `BytewiseComparatorWithU64Ts()` (`persist_user_defined_timestamps = true`) | Native MVCC snapshot visibility & zero-scan `IncreaseFullHistoryTsLow` GC |
| Prefix extractor | `NewFixedPrefixTransform(9)` (`[0x04][storage_id:4B][col_id:4B]`) | Matches table+column range drops & bloom prefix seeks (`PrefixLenForCf` returns `9`) |
| Bloom filter | 10-bit Whole-Key Full Bloom Filter, 4 KiB SST blocks | Fast point / `MultiGet` lookups for compact `cf_blob` index SSTs |
| SST compression | All-level `kLZ4Compression` | SSTs only store tiny ~40-byte BlobDB index pointers once blobs spill to `.blob` files |
| **Integrated BlobDB** | `enable_blob_files = true` | Appends large blob payloads to `.blob` files, eliminating LSM compaction write amplification |
| `min_blob_size` | `1024` bytes | All out-of-line blobs (and compressed blobs >= 1 KiB) spill to `.blob` files |
| `blob_file_size` | `256 MiB` (configurable via `DbConfig::blob_file_size_bytes` / `RocksEngineOptions::blob_file_size_bytes`) | Standard RocksDB BlobDB file size; tests can override smaller (e.g. `1 MiB`) to verify GC |
| `blob_compression_type` | `kNoCompression` | **Prevents double compression**: RockSQL compresses per-table (`LZ4`/`ZSTD`/`NONE`) before writing to `cf_blob` |
| `blob_cache` | `nullptr` | Keeps OS page cache serving large blobs without evicting hot `cf_data`/`cf_index` blocks from shared `block_cache` |
| `enable_blob_garbage_collection` | `true` | Automatic blob file compaction once UDT tombstones drop below `full_history_ts_low` |
| `blob_garbage_collection_age_cutoff` | `0.25` (background compaction) | Reclaims oldest 25% of blob files eligible for GC |
| `blob_garbage_collection_force_threshold` | `0.50` | Forces rewrite of blob files with >= 50% dead space |
| `enable_blob_direct_write` | `false` (MUST stay disabled) | RocksDB 11.8.1 forbids direct-write BlobDB with User-Defined Timestamps |

#### Mandatory `RocksEngine` CF Touchpoints (Exhaustive)
Every CF list, switch, and lifecycle hook across `src/storage/rocks_engine*.{hpp,cpp}` must include `cf_blob`:
1. **`RocksEngine::Open` (`rocks_engine.cpp`)**:
   - `db_options.create_missing_column_families = true` (already set at `rocks_engine.cpp:560`) auto-creates `cf_blob` on existing pre-Stage-5 data directories.
   - Recover and harmonize `full_history_ts_low` across **all four** UDT CFs (`cf_data`, `cf_index`, `cf_meta`, `cf_blob`) via `std::max(...)` + `IncreaseFullHistoryTsLow`.
   - Persist `sync_wal_` on `RocksEngine::Impl` from `RocksEngineOptions::sync_wal` (forwarded from `DbConfig::sync_wal`).
2. **`RocksEngine::Impl::~Impl()` (`rocks_engine_internal.hpp:74-93`)**: `DestroyColumnFamilyHandle(cf_blob)` before `db->Close()`.
3. **`DataCfAndNameForKey` / `DataCfForKey` / `Impl::CfHandleById` / `Impl::PrefixLenForCf` (`rocks_engine_internal.hpp:108-190`)**: route `0x04 -> cf_blob`, return `9` (`kBlobColumnPrefixBytes`) from `PrefixLenForCf`.
4. **`StorageWriteBatch::AppendFrom::ReplayHandler::IsUdtCf` (`rocks_engine_io.cpp:191-195`)**: MUST include `cf_blob`! (Without this, `AppendFrom` would treat `cf_blob` entries as non-UDT keys and corrupt their 8-byte timestamps.)
5. **`RocksEngine::AdvanceFullHistoryTsLow` (`rocks_engine.cpp:961-1021`)**: advance all four UDT CFs (`cf_data`, `cf_index`, `cf_meta`, `cf_blob`).
6. **`RocksEngine::CompactData` & `RocksEngine::CompactKeyRanges` (`rocks_engine.cpp:1023-1100`)**:
   - Compact `cf_blob` alongside `cf_data`, `cf_index`, `cf_meta` in `CompactData`.
   - For `cf_blob` compactions in both `CompactData` and `CompactKeyRanges`, explicitly set `compact_opts.blob_garbage_collection_policy = rocksdb::BlobGarbageCollectionPolicy::kForce` and `compact_opts.blob_garbage_collection_age_cutoff = 1.0` (`rocksdb/options.h:2783-2790`) so `VACUUM` and `DeferredDropQueue` range compactions reliably reclaim dead `.blob` files even when a database has fewer than 4 blob files!
   - Guard `CompactKeyRanges` CF routing: require non-empty `start` when routing via `DataCfForKey` so `KeyCodec::EncodeMetaPrefixUpperBound() == "\x04"` used as an `end` key can never misroute a `cf_meta` range to `cf_blob`.
7. **`RocksEngine::GetStorageStats` (`rocks_engine.cpp:912-913`)** and **`RocksEngineTestAccess::{Increase,Get}SingleCfFullHistoryTsLow` (`rocks_engine.cpp:391-471`)**: include `cf_blob`.

### 2.2 `KeyCodec` Layout for `cf_blob` (`src/storage/key_codec.hpp`)

```
Key (fixed 17 bytes):
  [kBlobPrefix: 0x04 (1B)] [storage_id: uint32 BE (4B)] [col_id: uint32 BE (4B)] [blob_id: uint64 BE (8B)]
```

New static helpers on `KeyCodec`:
- `static constexpr uint8_t kBlobPrefix = 0x04;`
- `static constexpr size_t kBlobKeyBytes = 17;`
- `static constexpr size_t kBlobTablePrefixBytes = 5;` (`[0x04][storage_id:4B BE]`)
- `static constexpr size_t kBlobColumnPrefixBytes = 9;` (`[0x04][storage_id:4B BE][col_id:4B BE]`)
- `EncodeBlobKey(uint32_t storage_id, uint32_t col_id, uint64_t blob_id) -> std::string`
- `EncodeBlobTablePrefix(uint32_t storage_id) -> std::string`
- `EncodeBlobColumnPrefix(uint32_t storage_id, uint32_t col_id) -> std::string`
- `IsBlobKey(std::string_view key) noexcept -> bool`

**Why `col_id` is in the key prefix**:
- `ColumnDef::col_id` is immutable across the lifetime of a column (unlike positional index `c`, which shifts on `DROP COLUMN`).
- Placing `[storage_id][col_id]` as the 9-byte prefix allows:
  - **O(1) `DROP TABLE` / `TRUNCATE`**: `DeleteRangeUdt` on `[0x04][storage_id]`.
  - **O(1) `ALTER TABLE DROP COLUMN`**: `DeleteRangeUdt` on `[0x04][storage_id][col_id]` via `DeferredDropQueue` without scanning or rewriting `cf_data`!

### 2.3 Crash-Safe Monotonic `BlobId` Lease Allocator

`RocksEngine` maintains a durable monotonic 64-bit blob ID generator backed by `cf_sys["blob_id:next_lease"]` (`kSysBlobIdLeaseKey`):
- `constexpr uint64_t kBlobIdLeaseStride = 65536;`
- Members in `RocksEngine::Impl`:
  - `std::atomic<uint64_t> next_blob_id_{1};`
  - `std::atomic<uint64_t> leased_blob_id_end_{1};`
  - `std::mutex blob_id_lease_mu_;`
- **On `RocksEngine::Open`**:
  - Read `cf_sys["blob_id:next_lease"]` (8-byte LE `uint64_t`; defaults to `1` if absent).
  - Persist `base + kBlobIdLeaseStride` to `cf_sys` (`sync = sync_wal_`), then initialize `next_blob_id_ = base` and `leased_blob_id_end_ = base + kBlobIdLeaseStride`.
- **On `AllocateBlobId()`** (race-free CAS + lease refill loop):
  ```cpp
  for (;;) {
    uint64_t cur = next_blob_id_.load(std::memory_order_relaxed);
    uint64_t end = leased_blob_id_end_.load(std::memory_order_acquire);
    while (cur < end) {
      if (next_blob_id_.compare_exchange_weak(cur, cur + 1,
                                              std::memory_order_relaxed,
                                              std::memory_order_relaxed)) {
        return cur;
      }
    }
    // Slow path (once per 65,536 blobs): extend durable lease, publish new
    // ceiling with release ordering, then retry the outer CAS loop so fast-path
    // and slow-path threads can never claim overlapping IDs.
    std::lock_guard<std::mutex> lk(blob_id_lease_mu_);
    end = leased_blob_id_end_.load(std::memory_order_relaxed);
    if (next_blob_id_.load(std::memory_order_relaxed) < end) {
      continue;
    }
    const uint64_t new_end = end + kBlobIdLeaseStride;
    if (Status st = PersistBlobLeaseLocked(new_end); !st.ok()) {
      return st;
    }
    leased_blob_id_end_.store(new_end, std::memory_order_release);
  }
  ```
- **Crash Safety**: After `SIGKILL`, `cf_sys["blob_id:next_lease"]` is strictly greater than every `blob_id` ever issued before the crash — **zero ID reuse or collision possible**.

### 2.4 `StorageAccess` Extensions (`src/storage/storage_access.hpp`)

Add three RocksDB-free methods to `StorageAccess` (implemented by `RocksEngine`):

```cpp
// Allocates a globally unique, crash-safe monotonic 64-bit blob ID for `cf_blob`.
[[nodiscard]] virtual Result<uint64_t> AllocateBlobId() = 0;

// Reads a single `cf_blob` entry visible at MVCC snapshot `read_ts`.
// Returns `std::nullopt` if absent or tombstoned at `read_ts`.
[[nodiscard]] virtual Result<std::optional<std::string>> GetBlobAtTimestamp(
    std::string_view blob_key, uint64_t read_ts,
    ScanReadOptions scan_opts = kOltpScanReadOptions) const = 0;

// Batched `MultiGet` over `cf_blob` at MVCC snapshot `read_ts`.
// Preserves 1:1 positional correspondence with `blob_keys` (internally sorts
// and deduplicates keys for native RocksDB `DB::MultiGet(..., sorted_input=true)`).
[[nodiscard]] virtual Result<std::vector<std::optional<std::string>>>
MultiGetBlobsAtTimestamp(
    std::span<const std::string_view> blob_keys, uint64_t read_ts,
    ScanReadOptions scan_opts = kOltpScanReadOptions) const = 0;
```

- `RocksEngine::EstimateRangesApproximateBytes` (`src/storage/rocks_engine_range.cpp`): keeps `cf_data` sizing strictly on `cf_data` (unchanged), so `StatsAnalyzer`'s `bucket_raw_bytes` vs `estimated_total_bytes` remain in the exact same inline byte space. When estimating ranges on `cf_blob`, set `SizeApproximationOptions::include_blob_files = true`.

---

## 3. Row Format & TOAST Codec (`src/storage/row_codec.*`, `src/storage/toast_codec.*`)

### 3.1 Backward-Compatible `RowCodec` Header Extension

In `RowCodec` (`src/storage/row_codec.hpp`), bytes `0..1` hold a `uint16_t` header word:

```cpp
static constexpr uint16_t kMaxSchemaVersion    = 0x7FFFu;  // 32,767 (bit 15 reserved)
static constexpr uint16_t kSchemaVersionMask   = 0x7FFFu;
static constexpr uint16_t kRowFlagHasToastMeta = 0x8000u;  // bit 15: toast_bitmap present
```

- **Authoritative `schema_version` Ceiling**: Update `alter_table_columns.cpp:382,1096`, `NextRewriteSchemaVersion` (`alter_table_internal.hpp:134-139`), and `DeserializeTableProto` (`catalog_codec.cpp:747,1386`) to wrap/validate against `RowCodec::kMaxSchemaVersion` (`32767`) instead of `UINT16_MAX` (`65535`). Existing tables (`schema_version` starting at 1) are 100% compatible.
- **Masking in Evolution Fast Path**: `RowCodec::ReadSchemaVersion(raw_val)` AND `RowCodec::ForEachProjectedCellWithEvolution` (`row_codec.hpp:243-244`) MUST mask `DecodeU16Le(raw_val.data()) & kSchemaVersionMask` before comparing `row_version == current_schema_version`!
- **Small Rows (Zero Overhead — `kRowFlagHasToastMeta == 0`)**:
  Byte-for-byte identical to existing `RowCodec v2`:
  ```
  [schema_version: u16 LE] [col_count: u16 LE] [null_bitmap: B bytes] [col_offsets: col_count * u32 LE] [payloads...]
  ```
- **Rows with >= 1 TOAST-Encoded Cell (`kRowFlagHasToastMeta == 1`)**:
  ```
  [schema_version | 0x8000 : u16 LE]
  [col_count               : u16 LE]
  [null_bitmap             : B bytes]   (B = ceil(col_count / 8); bit i == 1 => NULL)
  [toast_bitmap            : B bytes]   (bit i == 1 => cell i carries a TOAST header)
  [col_offsets             : col_count * u32 LE]
  [payloads                : contiguous cell bytes]
  ```
- `RowCodec::HasToastMeta(raw_val)` checks `(DecodeU16Le(raw_val.data()) & kRowFlagHasToastMeta) != 0` in O(1).
- `RowCodec::LiveRowBuilder` adds `Begin(schema_version, col_count, out, /*has_toast_meta=*/false)` and `AppendToastedCell(toast_cell_bytes)` (setting bit `cur_col_` in `toast_bitmap`). If `has_toast_meta == true` was pre-reserved by a streaming caller and zero cells ended up toasted, `Finish()` compacts out the zeroed `toast_bitmap` and clears bit 15 so small rows ALWAYS persist in compact v2 layout!

### 3.2 Per-Cell TOAST Wire Format (`src/storage/toast_codec.hpp`, `src/storage/toast_codec.cpp`)

Every non-NULL cell whose `toast_bitmap` bit is `1` starts with a 1-byte `ToastCellTag`:

```cpp
enum class ToastCellTag : uint8_t {
  INLINE_COMPRESSED = 0x01,
  EXTERNAL_POINTER  = 0x02,
};

enum class ToastCompression : uint8_t {
  NONE = 0,
  LZ4  = 1,
  ZSTD = 2,
};
```

1. **`INLINE_COMPRESSED` (`tag == 0x01`, `6 + compressed_size` bytes)**:
   ```
   [tag = 0x01       : 1 byte]
   [codec            : 1 byte]     (1=LZ4, 2=ZSTD)
   [raw_size         : 4 bytes LE] (uncompressed size; bounds decompression allocation)
   [compressed_bytes : N bytes]
   ```
   - Self-contained inside `cf_data` — requires **zero** `cf_blob` I/O and decompresses cleanly even when `ToastResolver* == nullptr`.

2. **`EXTERNAL_POINTER` (`tag == 0x02`, fixed `28` bytes)**:
   ```
   [tag = 0x02  : 1 byte]
   [codec       : 1 byte]     (0=NONE, 1=LZ4, 2=ZSTD — compression of bytes stored in cf_blob)
   [reserved    : 2 bytes]    (0x0000; must be 0)
   [raw_size    : 4 bytes LE] (uncompressed logical byte length)
   [stored_size : 4 bytes LE] (exact byte length persisted in cf_blob; validated on read)
   [storage_id  : 4 bytes LE] (physical table storage_id owning this blob)
   [col_id      : 4 bytes LE] (immutable ColumnDef::col_id owning this blob)
   [blob_id     : 8 bytes LE] (unique monotonic 64-bit blob ID)
   ```
   - Self-describing across schema evolutions (`storage_id` + `col_id` + `blob_id` directly reconstruct the 17-byte `cf_blob` key), and validates `blob_payload.size() == ptr.stored_size` on read (`INTERNAL_ERROR` on mismatch).

### 3.3 TOAST Encoding Policy & Compression Confinement

- **Eligible types**: `IsToastEligibleType(TypeId id)` returns `true` for `TypeId::JSONB`, `TypeId::TEXT`, `TypeId::BYTEA`.
- **Per-table configuration (`ToastStorageOptions`)**:
  - `uint32_t toast_threshold = 4096;` (`0` disables externalization; valid range `0` or `[256, 16 * 1024 * 1024]`)
  - `uint32_t inline_compress_min = 1024;` (minimum raw byte size before attempting inline compression; internally clamped to `toast_threshold` when `toast_threshold > 0 && toast_threshold < 1024`)
  - `ToastCompression compression = ToastCompression::LZ4;` (`none` / `lz4` / `zstd`; ZSTD level `3`)
- **Decision Tree for a non-NULL toast-eligible cell of length `raw_size`**:
  1. **Below inline threshold** (`raw_size < eff_inline_min` and `(toast_threshold == 0 || raw_size < toast_threshold)`):
     -> Store **inline raw** (`toast_bit = 0`).
  2. **Medium value** (`toast_threshold == 0 || raw_size < toast_threshold`):
     -> If `compression != NONE`: compress into scratch buffer. If `compressed_size + 6 <= raw_size - (raw_size >> 3)` (saves `>= 12.5%`), store **`INLINE_COMPRESSED`** (`toast_bit = 1`); else store **inline raw** (`toast_bit = 0`).
  3. **Large value** (`toast_threshold > 0 && raw_size >= toast_threshold`):
     -> First try compression (when `compression != NONE`):
        - If compressed payload fits **inline** (`compressed_size + 6 < toast_threshold` AND saves `>= 12.5%`): store **`INLINE_COMPRESSED`** in `cf_data`!
        - Otherwise, externalize to `cf_blob`: store compressed bytes if compression saved `>= 12.5%` (`codec = compression`), else store raw bytes (`codec = NONE`). Allocate `blob_id`, buffer `Put(EncodeBlobKey(storage_id, col_id, blob_id), blob_bytes)`, and emit 28-byte **`EXTERNAL_POINTER`** (`toast_bit = 1`) in `cf_data`!
- **Third-Party Header Confinement & Build Linkage**:
  - `<lz4.h>` and `<zstd.h>` are included strictly inside `src/storage/toast_codec.cpp` (added to `lz4_zstd_allowlist` in `scripts/check_layer_deps.py`).
  - Link `PRIVATE lz4::lz4 zstd::libzstd` into `rocksql_storage` in `CMakeLists.txt` (matching `rocksql_common` at `CMakeLists.txt:211-212`).

### 3.4 Unified `ToastResolver` Interface & Visibility Modes

Declared in `src/storage/toast_codec.hpp` (depends only on `common/` and `storage/`):

```cpp
class ToastResolver {
 public:
  virtual ~ToastResolver() = default;

  // Resolves a single `cf_blob` key (`0x04...`). Returns `std::nullopt` if missing.
  [[nodiscard]] virtual Result<std::optional<std::string>> GetBlob(
      std::string_view blob_key) const = 0;

  // Resolves a batch of `cf_blob` keys in 1:1 positional order.
  [[nodiscard]] virtual Result<std::vector<std::optional<std::string>>>
  MultiGetBlobs(std::span<const std::string_view> blob_keys) const = 0;

  // Optional telemetry hook incremented by callers on actual `cf_blob` fetches.
  virtual void RecordToastFetch(uint64_t fetches, uint64_t bytes) const noexcept {}
};
```

Two concrete implementations cover every visibility regime in RockSQL:
1. **`TxnToastResolver(const Transaction* txn, bool include_statement = false, ScanReadOptions opts = kOltpScanReadOptions)`** (`src/txn/txn.hpp` / `txn.cpp`):
   - `include_statement == false` (**default**): checks `write_buffer_.GetCommitted(key)` (RYOW, preserving Halloween immunity) then falls back to `RocksEngine` at `txn->read_ts()`.
   - `include_statement == true`: checks `write_buffer_.FindIncludingStatement(key)` first, then falls back to `RocksEngine` at `txn->read_ts()`. Required strictly for in-flight statement self-reads before `CommitStatement()` (e.g. `PhysicalUpdate::FinalizeSlowPath` decoding `plan.new_encoded_row`, `FkEnforcer::VerifyChildRowOutgoingFks` decoding `GetIncludingStatement`, and `FkEnforcer` local `stmt_` entries).
2. **`SnapshotToastResolver(const StorageAccess* storage, uint64_t read_ts, ScanReadOptions opts = kOltpScanReadOptions)`** (`src/storage/toast_codec.hpp`):
   - Delegates directly to `storage->GetBlobAtTimestamp` / `MultiGetBlobsAtTimestamp` at `read_ts`.
   - Used by:
     - Background readers (`ColumnarReplica`, `DeltaStore`, `ColumnarScanSession`, `Vector/Text/Graph` sidecars).
     - **Post-snapshot committed rows** (`commit_ts > txn->read_ts()` under `READ COMMITTED`, e.g. `CheckPostLockRow` in `lock_rows.cpp:259`, `PhysicalInsert` `ON CONFLICT`, `FkEnforcer` `GetLatestCommittedRow` / post-snapshot `ForEachPrefixIncludingLatest`): always construct with `effective_ts = std::max(row_commit_ts, txn->read_ts())` so unmodified historical rows with `row_commit_ts < full_history_ts_low <= txn->read_ts()` never trigger RocksDB `InvalidArgument`!

---

## 4. Catalog, Reloptions & DDL Lifecycle

### 4.1 `ToastStorageOptions` in Catalog, Reloptions & Concurrency

- Add `ToastStorageOptions` (`toast_threshold`, `compression`) to `TableCatalogEntry` (`src/catalog/catalog_types.hpp`) and `TableCatalogEntryPb` (`src/catalog/proto/catalog.proto`, optional submessage field so existing protobuf entries decode cleanly with defaults `{toast_threshold = 4096, compression = LZ4}`).
- Extend `Binder::BindTableStorageOptions` (`src/binder/bind_ddl_alter.cpp`) and `HandleSetOrResetRelOptions` (`src/ddl/alter_table_executor.cpp`) to accept:
  - `toast_threshold = <int>` (`0` or `256..16777216`, default `4096`; invalid -> `22023 INVALID_PARAMETER_VALUE`)
  - `toast_compression = 'lz4' | 'zstd' | 'none'` (default `'lz4'`; invalid -> `22023`)
- Supported in both `CREATE TABLE t (...) WITH (...)` and `ALTER TABLE t SET/RESET (...)`, surfaced in `pg_class.reloptions` (`src/catalog/pg_live_catalog_tables.cpp`).
- **Reloptions Commit & Concurrency Fix (`alter_table_executor.cpp:956-1203`, `catalog_ddl_commit.cpp:300`)**:
  - Split `HandleSetOrResetRelOptions` cleanly between `columnar_replica` transitions (which require non-explicit-txn background backfill/activation) and pure `toast_*` metadata updates (which are O(1), valid inside explicit transactions, and must NOT short-circuit when `columnar_replica` is off or unchanged!).
  - Generalize `TableDiffersOnlyInColumnarReplica` (`catalog_ddl_commit.cpp:300`) to `TableDiffersOnlyInOnlineReloptions` (allowing `columnar_replica` and/or `toast_options` changes under `SHARE_UPDATE_EXCLUSIVE` without bumping `schema_epoch`, which is 100% safe because every encoded cell is self-describing via its per-cell TOAST header!).
- Add `bool TableCatalogEntry::HasToastEligibleColumn() const noexcept`.

### 4.2 O(1) Reclamation on `DROP TABLE`, `TRUNCATE`, and `ALTER TABLE DROP COLUMN`

1. **`DROP TABLE` & O(1) `TRUNCATE TABLE`** (`src/catalog/catalog_ddl_table.cpp`):
   - `AppendTableAndIndexDeleteRanges(storage_id, table, context, &deferred_ranges)` appends `[KeyCodec::EncodeBlobTablePrefix(storage_id), PrefixUpper)` alongside `cf_data` and `cf_index` ranges.
   - `TxnDdlJournal::RecordDroppedTableDataPrefix(storage_id)` (`src/txn/txn_ddl_journal.hpp`) is extended so `IsKeyDropped` matches BOTH `0x01`/`0x02` AND `0x04` (`[0x04][storage_id]`) prefixes for uncommitted same-txn writes!
   - `DeferredDropQueue::Reclaim(safe_gc_ts)` atomically issues `DeleteRangeUdt` across `cf_data`, `cf_index`, and `cf_blob`, followed by targeted `CompactKeyRanges` (with forced BlobDB GC).
2. **O(1) Metadata-Only `ALTER TABLE DROP COLUMN`** (`src/ddl/alter_table_columns.cpp`, `src/txn/txn_ddl_journal.hpp`):
   - Add `RecordDroppedBlobColumnPrefix(uint32_t storage_id, uint32_t col_id)` to `TxnDdlJournal` (extending `DroppedDataPrefix` with a `BLOB_COLUMN` kind and full `savepoints_` undo support) so `IsKeyDropped` strips uncommitted `0x04` writes for the dropped column.
   - When dropping a toast-eligible column `dropped_col_id`:
     1. Call `txn->ddl_journal().RecordDroppedBlobColumnPrefix(storage_id, dropped_col_id)`.
     2. Enqueue `[KeyCodec::EncodeBlobColumnPrefix(storage_id, dropped_col_id), PrefixUpper)` into `txn->ddl_journal().RecordDeferredDrop(...)` at `drop_ts = commit_ts`.
   - **MVCC Snapshot Safety**: Concurrent readers with `read_ts < commit_ts` still see the old `TableCatalogEntry` and read `[0x04][storage_id][dropped_col_id][blob_id]` cleanly until `safe_gc_ts >= commit_ts`, when background GC / `VACUUM` runs `DeleteRangeUdt` + `CompactKeyRanges` in O(1)!
3. **Rewriting & Validating `ALTER TABLE` (`src/ddl/alter_table_*.cpp`)**:
   - `StreamRewriteNonPkTable` and `StreamRewritePkTable` (`alter_table_rewrite.cpp:426-734`):
     - Decode old rows via `DecodeTableRow(..., &txn_resolver)` (and Stage 2 of `StreamRewritePkChangingTable` at line `734` passes `&txn_resolver` after `CommitStatement()` at line `690`).
     - For preserved columns (same `col_id`, same `type`, unchanged value): copy old `ExternalToastPointer` verbatim; for transformed/dropped columns: emit `txn->BufferDelete(old_blob_key)` and encode new values via `ToastRowEncoder`.
   - **All DDL validation callers** pass `TxnToastResolver(txn)` to `DecodeTableRow`:
     - `alter_table_columns.cpp:565` (`HandleAddColumn` unique backfill)
     - `alter_table_executor.cpp:608` (`HandleAddUnique`)
     - `alter_table_helpers.cpp:638` (`CheckFkParentExists` on `ADD FOREIGN KEY`)
     - `alter_table_rewrite.cpp:98` (`StreamValidateTableRows` on `ADD CHECK`)

---

## 5. Transaction Layer, Single-Owner GC & Crash Recovery (`src/txn/`)

### 5.1 Single-Owner Blob Lifecycle Invariant

Every live `ExternalToastPointer` stored in the newest committed version of a row in `cf_data` has **strictly one owner**: that row.
- Blobs are **never shared across two different rows** (`INSERT INTO dst SELECT * FROM src` always detoasts and allocates fresh `blob_id`s).
- Across successive MVCC versions of the **same row**:
  - **Insert (`ts = 10`)**: `Put(cf_data[pk], ptr_100) @ 10` + `Put(cf_blob[100], payload) @ 10`.
  - **Non-doc `UPDATE` (`ts = 20`)**: `Put(cf_data[pk], ptr_100) @ 20`. `cf_blob[100]` is untouched.
  - **Doc-modifying `UPDATE` (`ts = 30`)**: `Put(cf_data[pk], ptr_200) @ 30` + `Put(cf_blob[200], new_payload) @ 30` + **`Delete(cf_blob[100]) @ 30`**.
  - **Row `DELETE` (`ts = 40`)**: `Delete(cf_data[pk]) @ 40` + **`Delete(cf_blob[200]) @ 40`**.
- **MVCC Snapshot Isolation & Automatic GC**:
  - Reader at `read_ts = 25` reads `cf_data[pk] @ 25` -> `ptr_100` -> `cf_blob[100] @ 25` (sees `Put @ 10`; `Delete @ 30` is invisible).
  - Once `full_history_ts_low >= 30`, RocksDB compaction drops both `Put(100) @ 10` and `Delete(100) @ 30` and BlobDB GC reclaims the `.blob` file space.
- **Same-Txn `INSERT` -> `SAVEPOINT` -> `UPDATE` -> `ROLLBACK TO SAVEPOINT` / `DELETE`**:
  - `TxnWriteBuffer`'s `MergeStatementEntry` and `UndoRecord` accurately preserve `Put(100)` across savepoint rollback and overwrite with `Delete(100)` on delete/update.

### 5.2 `TxnManager` Commit Pipeline Integration (`src/txn/txn_commit_pipeline.cpp`)

In `StageAndValidateTxnWrites`:
- Intercept `KeyCodec::IsBlobKey(logical_key)` (`0x04`) right after `KeyCodec::kMetaPrefix (0x03)`:
  1. If `ddl_journal != nullptr && ddl_journal->IsKeyDropped(logical_key)` -> skip.
  2. Set `out->has_surviving_data_writes = true`.
  3. If `batch != nullptr`, stage directly via `batch->PutUdt(logical_key, candidate_ts, entry.value)` or `batch->DeleteUdt(logical_key, candidate_ts)`!
  4. **Mandatory Bypass of FCW, SSI, `TableWriteTsTracker`, `AutoAnalyze`, and `ChangeStream`**:
     - `SsiManager::DecodeKeyTableId` (`src/txn/ssi_manager.cpp:120-134`) returns `0` for non-`0x01`/`0x02` prefixes — bypassing SSI for `0x04` is **required for correctness** so blobs never collide under `table_id = 0` in shard 0 (all write-write and SSI conflict detection is enforced on the owning `0x01` PK row key!).
     - Skipping `ChangeStream` keeps `ChangeStream`'s 64 MiB ring compact (containing only `0x01` rows with 28-byte pointers).
     - Because `0x01 < 0x02 < 0x04`, all `0x01`/`0x02` FCW/SSI checks complete before `0x04` is staged, and `batch->RollbackToSavePoint()` unwinds any staged `0x04` writes cleanly on abort.
- **Chunked Large Transactions (`txn_commit_barrier.cpp`)**: Automatically handles `0x04` via `DataCfAndNameForKey` routing and `pending_large_txn:<ts>:<chunk>` replay/rollback.

### 5.3 `Transaction` Blob Read APIs (`src/txn/txn.hpp`, `src/txn/txn.cpp`)

Add to `Transaction` (deliberately separate from `Get`/`MultiGet` so `SsiManager::OnReadPoint` is never invoked on `0x04` keys):
- `Result<std::optional<std::string>> GetBlob(std::string_view blob_key, bool include_statement = false, ScanReadOptions scan_opts = kOltpScanReadOptions) const`
- `Result<std::vector<std::optional<std::string>>> MultiGetBlobs(std::span<const std::string_view> blob_keys, bool include_statement = false, ScanReadOptions scan_opts = kOltpScanReadOptions) const`
- `StorageAccess* storage_access() const noexcept` (or `RocksEngine*` already held as `engine_`, exposed as `StorageAccess*` for post-snapshot `SnapshotToastResolver`).

---

## 6. Execution Engine Integration: Scans, Late Materialization, DML, FK & Sidecars

### 6.1 Unified Row Decoding (`catalog/table_row_codec.hpp`, `execution/tuple_utils.cpp`)

Extend `RowCodec::ForEachProjectedCell[WithEvolution]` and `ForEachTableRowCell`:
- Pass `bool is_toasted` (from `toast_bitmap` when `kRowFlagHasToastMeta` is set, else `false`) into `on_cell(out_col_idx, col_type, is_null, is_toasted, cell_bytes)`.
- `DecodeTableRow` / `DecodeFullTableRow` / `DecodeLiveRowToChunk` / `DecodeLiveRowColumnsToChunk` accept an optional `const ToastResolver* toast_resolver = nullptr` and optional `std::span<const uint8_t> skip_detoast_cols = {}`:
  - `!is_toasted`: unchanged zero-overhead fast path.
  - `is_toasted && INLINE_COMPRESSED`: decompresses directly via `ToastCodec::DecompressInlineCell` (works even when `toast_resolver == nullptr`).
  - `is_toasted && EXTERNAL_POINTER`: if `skip_detoast_cols` marks this table column skipped, writes typed `NULL` placeholder with zero I/O; otherwise resolves via `toast_resolver` and decompresses via `ToastCodec::DecompressPayload`.

### 6.2 Batched `MultiGet` Detoast Across All Scan Paths

Provide `DecodeLiveRowBatchColumnsToChunk(raw_rows, surviving_indices, table, full_schema, targets, dst, toast_resolver, skip_detoast_cols)` in `src/execution/tuple_utils.cpp`:
1. Pass 1 decodes all non-toasted, `INLINE_COMPRESSED`, and skipped cells directly into `dst`; any live `EXTERNAL_POINTER` appends `(dst_row, out_col_idx, col_type, ExternalToastPointer)` to a reusable scratch vector.
2. If non-empty: deduplicate & sort the 17-byte `cf_blob` keys, issue **1 single `toast_resolver->MultiGetBlobs(keys)`**, record `(fetches, bytes)` into telemetry, decompress each payload, and write into `dst->data(out_col_idx)`.

Applied across ALL scan operators:
- **`RowStoreScanSession`** (`src/execution/scan/row_store_scan_session.cpp`):
  - Two-stage late materialization: Stage 1 filters on compact `cf_data` (0 `cf_blob` reads unless a filter references a toasted column); Stage 2 calls `DecodeLiveRowBatchColumnsToChunk` strictly on surviving rows (`final_raw_idx`).
  - Single-stage paths (`FetchSerialBatch` Path B, `FetchModeABatch`, `FinishSingleStageChunk`): when `table.HasToastEligibleColumn()` and any projected column is toast-eligible, buffer the chunk's raw `cf_data` spans into `raw_arena` (compact since blobs are out-of-line!) and decode via `DecodeLiveRowBatchColumnsToChunk` so non-filtered full scans (`SELECT id, doc FROM docs`) ALSO batch `cf_blob` reads via `MultiGet`!
- **`PhysicalIndexScan`, `PhysicalMultiIndexScan`, `PhysicalGinIndexScan`, `SidecarScanHelper`**: already collect batches of `cf_data` rows via `MultiGet` -> pass them directly into `DecodeLiveRowBatchColumnsToChunk`!
- **`PointExecutor`** (`src/execution/point_executor.cpp`): passes `TxnToastResolver(txn)` to `DecodeTableRow` (only detoasting `plan.needed_col_indices`).

### 6.3 Zero-Amplification DML (`PhysicalInsert`, `PhysicalUpdate`, `PhysicalDelete`, `FkEnforcer`)

#### `ToastRowEncoder` (`src/storage/toast_codec.{hpp,cpp}`)
Single shared write helper used by `PhysicalInsert`, `PhysicalUpdate`, `FkEnforcer`, and `AlterTableRewrite`:
- Takes `(schema_version, storage_id, col_ids, col_types, ToastStorageOptions, StorageAccess* blob_id_alloc, BufferPutFn)` and per-column either a fresh value OR a verbatim passthrough `(is_null, is_toasted, raw_cell_bytes)` from `old_raw_row`.
- Also provides `ExtractExternalToastPointers(raw_row, ...)` and `ReadRawCellWithEvolution(raw_row, table_schema_version, evolution_lookup, logical_col_idx)` (handling `physical_slot == kAbsentSlot` explicitly!).

#### `PhysicalInsert` (`src/execution/operators/insert.cpp`)
- Encodes inserted rows via `ToastRowEncoder` under `table_->toast_options`.
- On `ON CONFLICT DO NOTHING` (`insert.cpp:819-834`): decodes conflicting row with `SnapshotToastResolver(txn->storage_access(), std::max(commit_ts, txn->read_ts()))` if from post-snapshot commit.
- On `ON CONFLICT DO UPDATE` (`insert.cpp:924-936`):
  - Obtains `old_raw_row` from `epq_res.value().fresh_raw_row` when `REFRESHED`, otherwise from `txn_->Get(conflict_pk_key)`.
  - Preserves unchanged toasted columns verbatim from `old_raw_row` (checking `kAbsentSlot` for evolved schemas) and emits `txn_->BufferDelete(old_blob_key)` for modified toasted columns.

#### `PhysicalUpdate` (`src/execution/operators/update.cpp`, `update_plan_buffer.cpp`, `physical_dml_lowering.cpp`, `point_planner.cpp`)
1. **`skip_detoast_columns` Computation (`physical_dml_lowering.cpp` AND `point_planner.cpp`)**:
   - Compute `detoast_needed_cols` (`1` for every column referenced by `SET` RHS, `WHERE`/join predicate, `RETURNING`, `CHECK` constraints, recomputed `GENERATED` columns, affected inline/sidecar indexes, FK constraints, or PK columns; `0` for unmodified AND unreferenced toast-eligible columns).
   - Attach `skip_detoast_columns` (inverted) strictly to the target table scan matching `upd.table_index` (never to self-joined `FROM` scans of the same `table_id`!), across **both** `physical_dml_lowering.cpp` and `point_planner.cpp::BuildPointUpdatePhysicalPlan` (which places `PhysicalLockRowsNode` between `PhysicalIndexScanNode` and `PhysicalUpdateNode`).
   - Add `std::vector<uint8_t> skip_detoast_columns;` to `PhysicalSeqScanNode`, `PhysicalIndexScanNode`, `PhysicalMultiIndexScanNode`, and `PhysicalGinIndexScanNode` (`src/plan/physical_plan.hpp`).
2. **`PhysicalUpdate::Consume` & `ApplyAssignedValuesAndCheckNotNull`**:
   - Gate `can_use_unboxed_fast_path` (`update.cpp:884`) on `!table_->HasToastEligibleColumn()` (when `HasToastEligibleColumn()` is true, use the `ToastRowEncoder` path reading compact `old_raw_row`).
   - Obtain `old_raw_row`: from `epq_res.value().fresh_raw_row` when `REFRESHED` (`lock_rows.cpp:259` `CheckPostLockRow` populates `fresh_raw_row`!), otherwise from `txn_->Get(old_pk_key)`.
   - **NOT NULL validation (`ApplyAssignedValuesAndCheckNotNull`)**: for unmodified columns with `skip_detoast_columns[c] == 1`, validate nullability directly against `old_raw_row` (`!is_null`, or non-null `missing_default_value` when `kAbsentSlot`) instead of checking the `NULL` placeholder in `chunk` (preventing false `23502` violations!).
   - **Unmodified column `c` (`col_to_assign_idx[c] < 0`)**:
     - Look up raw cell in `old_raw_row` via `ReadRawCellWithEvolution`:
       - If present (`physical_slot != kAbsentSlot`): copy `(is_null, is_toasted, raw_cell_bytes)` **verbatim** into `ToastRowEncoder` (**0 `cf_blob` reads, 0 `cf_blob` writes**, works even across PK-changing updates and EPQ refreshes!).
       - If absent (`physical_slot == kAbsentSlot`, O(1) `ALTER TABLE ADD COLUMN` with large default): encode `table_->columns[c].missing_default_value` via `ToastRowEncoder`!
   - **Modified column `c` (`col_to_assign_idx[c] >= 0`)**:
     - If `old_raw_row` had an `ExternalToastPointer` at column `c`, emit `txn_->BufferDelete(KeyCodec::EncodeBlobKey(ptr.storage_id, ptr.col_id, ptr.blob_id))`.
     - Encode the new value via `ToastRowEncoder`.
3. **`UpdatePlanBuffer` Slow Path (`update_plan_buffer.cpp`, `update.cpp:1339-1458`)**:
   - `Consume()` encodes `plan.new_encoded_row` via `ToastRowEncoder` (statement rollback on `23505` discards staged `stmt_` blob puts/deletes cleanly).
   - `FinalizeSlowPath` decodes `plan.old_encoded_row` (`1339, 1458`) with `TxnToastResolver(txn_, /*include_statement=*/false)` (so Step C1's `Delete(old_blob)` does not hide `old_blob`!) and decodes `plan.new_encoded_row` (`1392` `RETURNING`, `1416` GIN new row) with `TxnToastResolver(txn_, /*include_statement=*/true)` (reading newly staged `Put(new_blob)` from `stmt_write_set_`)!

#### `PhysicalDelete` (`src/execution/operators/delete.cpp`)
- When `table_->HasToastEligibleColumn()`:
  - Even on `pk_only_fast_path`, obtain compact `old_raw_row` (`epq_res.value().fresh_raw_row` if `REFRESHED`, else `txn_->Get(old_pk_key)`).
  - If `RowCodec::HasToastMeta(old_raw_row)` (2-byte O(1) check), extract every `ExternalToastPointer` across all physical columns of `old_raw_row` and emit `txn_->BufferDelete(blob_key)` — **0 `cf_blob` reads**!

#### `FkEnforcer` (`src/execution/fk_enforcer.cpp`)
- **Cascade Delete (`ApplyChildWaveDelete`, line 983)**: inspect `old_raw_row` and emit `txn_->BufferDelete` for all child `ExternalToastPointer`s (eliminating cascade orphan blob leaks!).
- **Cascade Update (`ApplyChildWaveUpdate`, line 1621)**: encode updated child rows via `ToastRowEncoder`, preserving unmodified child pointers verbatim and tombstoning modified child pointers!
- **FK Reads (`554, 741-754, 803, 936, 1231, 1677-1690, 1851`)**: project only needed FK/PK/index columns where possible, pass `TxnToastResolver(txn, /*include_statement=*/true)` for `GetIncludingStatement` / local `stmt_` entries, and pass `SnapshotToastResolver(txn->storage_access(), std::max(commit_ts, txn->read_ts()))` for post-snapshot committed DB entries!

### 6.4 PAX Columnar Replica, `DeltaStore`, Sidecars & `ANALYZE`

1. **`ColumnarReplica` & `DeltaStore` (`src/columnar/`)**:
   - `BuildSnapshotSegmentsToDir` (`columnar_replica.cpp:1003-1093`) and `ColumnarScanSession` (`columnar_scan_session.cpp:1132`) decode via `SnapshotToastResolver(storage, read_ts, kOlapScanReadOptions)`.
   - **`DeltaStore::FlushToPaxSegment` (`delta_store.cpp:173-212`) & `ColumnarReplica::FlushDeltaLocked` (`columnar_replica.cpp:1240-1280`)**:
     - Thread `StorageAccess*` into `FlushDeltaLocked` / `FlushToPaxSegment`.
     - Because `FlushToPaxSegment` writes every `PUT` version in `chain.versions` (marking superseded ones in `intra_segment_deletes`), resolve **each** `DeltaVersion` using `SnapshotToastResolver(storage, ver.commit_ts, kOlapScanReadOptions)`!
     - **Escape-Valve GC Guard**: Before resolving `ver`, check `const uint64_t ts_low = storage->FullHistoryTsLow()`. If `ver.commit_ts < ts_low`:
       - If `ver` is superseded by a subsequent version in `chain.versions` with `next_ver.commit_ts <= ts_low`, `ver` is unreachable to every possible future snapshot (`read_ts >= ts_low`) -> safely skip it!
       - If `ver` is still live at `ts_low`, resolve at `std::max(ver.commit_ts, ts_low)` (still visible because no tombstone existed `<= ts_low`); if a blob lookup still reports a history gap, abort the flush cleanly and trigger `RebuildFromStorageLocked`.
   - **PAX Mini-Block Size Cap**: In `PaxEncoder`, guard against `MiniBlockMeta::uncompressed_size` (`uint32_t`, 4 GiB max) overflow by capping/flushing mini-blocks whenever accumulated varlen bytes approach `kMaxMiniBlockBytes` (e.g. `128 MiB`).
2. **Async Sidecar Indexes (`src/vector_index/`, `src/text_index/`, `src/graph_index/`)**:
   - Thread `StorageAccess*` and `ev.commit_ts` into `TextIndex::ApplySingleEvent`, `VectorIndex::ApplySingleEvent`, `GraphIndex::ApplySingleEvent` (`GraphEdgeRowDecoder::DecodeRow`), and all three `*IndexManager::ReplayDeltaTailIntoDeltaStore` loops.
   - Resolve `ChangeEvent::row_payload` via `SnapshotToastResolver(storage_, std::max(ev.commit_ts, storage_->FullHistoryTsLow()), kOlapScanReadOptions)` (using `ev.commit_ts` when `ev.commit_ts >= ts_low`); treat any history-gap blob lookup failure as `RESYNC_REQUIRED` -> full snapshot rebuild!
3. **`StatsAnalyzer` (`src/execution/stats/stats_analyzer.cpp`)**:
   - Passes `TxnToastResolver(txn)` to `DecodeTableRow` so `JsonbColumnStats` (top keys & path frequencies for GIN CBO) continues profiling large toasted `JSONB` documents, while `cf_data` byte-space row-count extrapolation remains 100% consistent.

### 6.5 Observability (`EXPLAIN (ANALYZE, BUFFERS)`)

Add two counters to `OperatorTelemetry` (`src/plan/physical_plan.hpp`) and `PipelineTelemetryTable`:
- `uint64_t toast_fetches = 0;`
- `uint64_t toast_bytes_read = 0;`

When `EXPLAIN (ANALYZE, BUFFERS)` runs and `toast_fetches > 0`, `src/plan/explain.cpp` appends `toast_fetches=N toast_bytes=B` to the operator's `Buffers:` line. Projected scans and non-doc `UPDATE`s emit `toast_fetches == 0` (omitted), directly proving zero blob read amplification.

---

## 7. Failure Modes, Edge Cases & Invariants Checklist

| Edge Case | Guaranteed Behavior |
|---|---|
| Pre-Stage-5 DB reopened | `create_missing_column_families = true` creates `cf_blob` and harmonizes `full_history_ts_low` across all 4 UDT CFs; existing v2 rows decode with zero migration |
| Small row (all cols < `inline_compress_min`) | Emits exact `RowCodec v2` layout (`kRowFlagHasToastMeta == 0`), 0 bytes overhead |
| `schema_version` wraparound | Unified `RowCodec::kMaxSchemaVersion = 0x7FFFu` across DDL, rewrite, and catalog codec |
| Incompressible 100 KB `BYTEA` | Fails 12.5% savings guard -> stored raw (`codec = NONE`) in `cf_blob` |
| Highly compressible 8 KB JSONB (< 4 KiB compressed) | Stored as `INLINE_COMPRESSED` in `cf_data`, avoiding `cf_blob` I/O |
| `SELECT id FROM docs` (not projecting 2 MB `doc`) | `toast_fetches == 0`; `cf_blob` never touched |
| `SELECT id, doc FROM docs WHERE status = 'rare'` | Stage 1 filters on compact `cf_data`; Stage 2 fetches surviving blobs in 1 batched `MultiGet` |
| `UPDATE docs SET status = 'done'` (regular & point-update) | Scan skips detoasting `doc`; `PhysicalUpdate` copies 28-byte pointer verbatim; 0 `cf_blob` reads, 0 `cf_blob` writes, no false `23502` |
| `UPDATE docs SET id = 2 WHERE id = 1` (PK-changing, `doc` untouched) | `cf_blob` key is PK-independent -> pointer preserved verbatim |
| `UPDATE` on old `schema_version` row with O(1) added large-default column | `kAbsentSlot` detected -> encodes `missing_default_value` via `ToastRowEncoder` |
| `READ COMMITTED` concurrent `UPDATE` + EPQ refresh | `CheckPostLockRow` (`lock_rows.cpp:259`) returns `fresh_raw_row` and resolves post-snapshot blobs at `std::max(commit_ts, read_ts)` |
| `UPDATE` slow path (`UpdatePlanBuffer`) + `RETURNING` + GIN | `old_encoded_row` decoded with `include_statement = false`; `new_encoded_row` decoded with `include_statement = true` |
| `ON DELETE CASCADE` / `ON UPDATE CASCADE` in `FkEnforcer` | Child blobs tombstoned on cascade delete and preserved/re-toasted on cascade update; 0 orphan blobs |
| `INSERT` -> `SAVEPOINT` -> `UPDATE` -> `ROLLBACK TO SAVEPOINT` | `TxnWriteBuffer` undo restores `Put(old_blob_id)` and discards `Put(new_blob_id)` |
| Same-txn `INSERT` -> `SELECT` (RYOW) | `TxnToastResolver` reads `0x04` from `TxnWriteBuffer::committed_` tier before RocksDB |
| O(1) `ALTER TABLE DROP COLUMN doc` | Enqueues `[0x04][storage_id][dropped_col_id]` into `DeferredDropQueue` + `TxnDdlJournal`; old snapshots still read `doc` until `safe_gc_ts >= commit_ts` |
| `ALTER TABLE SET (toast_threshold = ...)` inside explicit txn | Metadata-only online reloption update without bumping `schema_epoch` or disturbing `columnar_replica` |
| `VACUUM` / background `MvccGc` | `AdvanceFullHistoryTsLow` advances all 4 UDT CFs; `CompactData`/`CompactKeyRanges` force BlobDB GC (`kForce`, cutoff `1.0`) to reclaim dead `.blob` files |
| `SIGKILL` mid-commit or right after `AllocateBlobId` | WAL atomicity keeps `cf_data` + `cf_blob` consistent; `cf_sys["blob_id:next_lease"]` prevents `blob_id` collision on restart |
| PAX `DeltaStore::FlushToPaxSegment` multi-version chain | Each `DeltaVersion` resolved at `ver.commit_ts` (with `ts_low` escape-valve handling) |
| Async `TextIndex`/`VectorIndex`/`GraphIndex` lagging behind GC | History-gap blob error triggers clean `RESYNC_REQUIRED` snapshot rebuild |

---

## 8. Recommended Decomposition & Verification Strategy

Implementation decomposes cleanly into **6 focused, independently testable semantic commits**:

1. **Storage Foundation (`cf_blob`, `KeyCodec`, `ToastCodec`, `RowCodec`, `BlobId` lease, `StorageAccess`)**:
   - `KeyCodec` `kBlobPrefix = 0x04` helpers, `ToastCodec` (`INLINE_COMPRESSED` + 28-byte `EXTERNAL_POINTER`, `<lz4.h>`/`<zstd.h>` strictly in `storage/toast_codec.cpp`, `scripts/check_layer_deps.py` allowlist, `CMakeLists.txt` `lz4::lz4` + `zstd::libzstd`), `RowCodec` `kRowFlagHasToastMeta` + `kMaxSchemaVersion = 0x7FFFu` + `toast_bitmap`, all `RocksEngine` `cf_blob` hooks (`Open`, `~Impl`, `IsUdtCf`, `CfHandleById`, `PrefixLenForCf`, `AdvanceFullHistoryTsLow`, `CompactData`/`CompactKeyRanges` forced BlobDB GC, `AllocateBlobId`, `GetBlobAtTimestamp`/`MultiGetBlobsAtTimestamp`).
   - Unit tests: `ToastCodecTest`, `RowCodecToastTest`, `RocksEngineBlobTest` (pre-Stage-5 reopen, `AppendFrom` UDT preservation, `BlobId` crash-restart monotonicity).
2. **Transaction Layer (`TxnToastResolver`, `GetBlob`/`MultiGetBlobs`, `StageAndValidateTxnWrites`, `TxnDdlJournal`)**:
   - `Transaction::GetBlob` / `MultiGetBlobs` (`include_statement` flag), `TxnToastResolver`, `StageAndValidateTxnWrites` `0x04` fast path (bypassing FCW/SSI/ChangeStream), `TxnDdlJournal` `0x04` table & column drop prefix support.
   - Unit tests: RYOW, savepoint rollback, MVCC snapshot isolation across blob Put/Delete, chunked large txn commit, SSI non-interference.
3. **Catalog, Reloptions & O(1) DDL Reclamation**:
   - `ToastStorageOptions` in `TableCatalogEntry` + `catalog.proto` + `BindTableStorageOptions` + `HandleSetOrResetRelOptions` + `TableDiffersOnlyInOnlineReloptions` + `pg_class.reloptions`.
   - `AppendTableAndIndexDeleteRanges`, O(1) `ALTER TABLE DROP COLUMN` deferred blob-column range drop, `AlterTableRewrite` + all 5 DDL `DecodeTableRow` sites + `kMaxSchemaVersion` alignment.
4. **Read Path, Batched Late-Materialization Detoasting & Telemetry**:
   - `table_row_codec.hpp`, `tuple_utils.cpp` (`DecodeLiveRowBatchColumnsToChunk`), `RowStoreScanSession` (both two-stage and single-stage batched detoast), `PhysicalIndexScan`, `PhysicalMultiIndexScan`, `PhysicalGinIndexScan`, `PointExecutor`, `PhysicalLockRows`/`CheckPostLockRow` (`fresh_raw_row`), `IndexBackfill`, `StatsAnalyzer`, `OperatorTelemetry` + `EXPLAIN (ANALYZE, BUFFERS)`.
5. **Zero-Amplification DML (`Insert`, `Update` pointer passthrough + `skip_detoast`, `Delete`, `FkEnforcer`) & PAX/Sidecar Integration**:
   - `PhysicalInsert` (+ `ON CONFLICT`), `PhysicalUpdate` (unchanged pointer verbatim passthrough, `kAbsentSlot` handling, `NOT NULL` validation, `UpdatePlanBuffer` `include_statement` split, `skip_detoast_columns` in both `physical_dml_lowering.cpp` and `point_planner.cpp`), `PhysicalDelete`, `FkEnforcer` cascade blob tombstones/re-toasting + visibility modes, `ColumnarReplica` + `DeltaStore::FlushToPaxSegment` per-version timestamp resolution + `Vector/Text/Graph` sidecar `StorageAccess*` + `RESYNC_REQUIRED` fallback.
6. **End-to-End Integration, `SIGKILL` Crash Recovery, Live Wire E2E, ASan/UBSan & Docs**:
   - Dedicated `tests/integration/toast_storage_test.cpp` (multi-MB `JSONB`/`TEXT`/`BYTEA`, `EXPLAIN (ANALYZE, BUFFERS)` `toast_fetches == 0` proof on projected scans & non-doc `UPDATE`, late-mat `MultiGet` batching, MVCC snapshots + `VACUUM` BlobDB GC space reclamation, O(1) `DROP COLUMN`/`TRUNCATE`/`DROP TABLE`, FK cascades, PAX replica + GIN + `ANALYZE`, `SIGKILL` crash recovery), `tests/e2e/test_toast_storage.py`, docs update, full CTest + ASan/UBSan + independent whole-branch `pro` code review.
