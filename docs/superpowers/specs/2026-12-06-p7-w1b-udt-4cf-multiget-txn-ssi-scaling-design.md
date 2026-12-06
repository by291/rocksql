# Phase 7 Wave 1b Design Spec: 4-CF RocksDB UDT Storage, Native `DB::MultiGet`, Simplified `TxnIterator`, Single-Pass Commit & SSI/Lock Scaling

- **Date**: 2026-12-06
- **Status**: Approved (Executing)
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R8` (Phase 6.4b absorbed), `R11-fk`, `R13`, `R17-txn`, `R1-lower` (`storage <-> txn <-> catalog` SCC broken)

---

## 1. Intent & Why Now

Wave 1a landed tiered RocksDB compression (`LZ4` + `ZSTD`), `simdjson`-backed Binary `JSONB`, `RowCodec v2` schema-version evolution, `common/composite_codec`, and the `StorageAccess` facade without introducing temporary UDT shims.

**Wave 1b** executes the atomic storage/transaction MVCC reset (absorbing Phase 6.4b) so RockSQL stops fighting RocksDB with manual `[logical_key][~commit_ts BE]` key suffixes and unlocks native LSM HTAP capabilities:
1. **4-CF Storage Engine on RocksDB 11.8.1 User-Defined Timestamps (UDT)**: Split table rows (`0x01`) into `cf_data` and secondary/unique index entries (`0x02`) into `cf_index`, both using `rocksdb::BytewiseComparatorWithU64Ts()` with Whole-Key Full Bloom Filters, `max_subcompactions > 1`, and native `DB::IncreaseFullHistoryTsLow` GC. Add non-UDT `cf_sys` for high-water runtime state (`meta:last_commit_ts`). Keep `cf_meta` non-UDT in Wave 1b so Wave 1c can flip `cf_meta` atomically to UDT + Protobuf (Option B) with zero throwaway glue.
2. **Zero-Tag `RowCodec v2` & `KeyCodec` Cleanup**: Delete `KeyCodec::EncodeMvccKey` / `DecodeMvccKey` / `kIndexValueTag` and `RowCodec::kLiveTag` / `kTombstoneTag` / `EncodeTombstone` / `IsTombstone`, replacing application-level tombstones with native RocksDB UDT `WriteBatch::Delete(cf, key, ts)`.
3. **Native `DB::Get` / Batched `DB::MultiGet`, Simplified `TxnIterator` & Streaming FK Scan**: Replace iterator-seeking point reads with `DB::Get`, replace serial-`Seek` pseudo-`MultiGet` with batched `DB::MultiGet(..., sorted_input=true)`, collapse `TxnIterator` into a thin 2-way merge backed by an abstract `StorageIterator` (removing `<rocksdb/iterator.h>` from `txn_iterator.hpp` and all of `src/execution/`), and convert `ScanPrefixIncludingLatest` to O(1)-RAM streaming `ForEachPrefixIncludingLatest`.
4. **Unified Single-Pass Commit Pipeline & Acyclic Lower Layers**: Merge `TxnManager`'s duplicated 3-pass DML/DDL commit loops into a single `ForEachCommittedWrite` pass with `WriteBatch::SetSavePoint()` + batched `DB::MultiGet` conflict validation; introduce `TxnCommitParticipant` to break `txn -> catalog` includes; delete `MvccCompactionFilter` to break `storage -> txn` includes — **completely eliminating the `storage <-> txn <-> catalog` circular SCC**.
5. **HTAP `SsiManager` & `LockManager` Scaling**: Eliminate O(W) per-read linear scans in `SsiManager` via a per-key committed-writer index, replace 64-shard stop-the-world locking in `LockManager::Snapshot()` with shard-by-shard scanning, and switch control-plane hash tables to `ankerl::unordered_dense`.

### Explicit Non-Goals (Deferred to Wave 1c / Wave 2)
- Migrating `Catalog` metadata (`table:*`, `schema:*`, `view:*`, `type:*`, `seq_def:*`) to Protobuf in UDT-backed `cf_meta`, deleting `TxnCatalogOverlay`, and removing `nlohmann-json` — belongs atomically in **Wave 1c**.
- Moving `seq:*`, `gc_drop:*`, `stats:*` from `cf_meta` to `cf_sys` — belongs in **Wave 1c** alongside the Protobuf catalog rewrite (Wave 1b introduces `cf_sys` and places `meta:last_commit_ts` in `cf_sys` immediately).
- Splitting `CMakeLists.txt` into separate `rocksql_common` / `rocksql_storage` / `rocksql_txn` / `rocksql_catalog` static libraries — belongs in **Wave 1c** (Wave 1b enforces the acyclic include boundary in `scripts/check_layer_deps.py`).
- Migrating `ALTER TABLE` / DDL rewrites to `src/ddl/` — belongs in **Wave 2**.

---

## 2. Approaches Considered

- **Approach A (Chosen — Zero-Shim 4-CF UDT Cut on `cf_data` + `cf_index`, Non-UDT `cf_meta` Until Wave 1c)**:
  - Opens `default`, `cf_data` (UDT), `cf_index` (UDT), `cf_sys` (non-UDT, hosts `meta:last_commit_ts`), and `cf_meta` (non-UDT, keeping all 44 existing JSON `Catalog` call sites untouched).
  - Delivers 100% of UDT MVCC, `cf_index` isolation, native `DB::MultiGet`, `max_subcompactions > 1`, `IncreaseFullHistoryTsLow` GC, zero-tag `RowCodec v2`, single-pass commit, `TxnCommitParticipant`, and `SsiManager`/`LockManager` scaling with **zero throwaway UDT catalog shims**.
  - Wave 1c flips `cf_meta` to UDT + Protobuf in one clean step (fresh on-disk format is explicitly authorized for both Wave 1b and Wave 1c).
- **Approach B (Switch `cf_meta` to UDT Inside Wave 1b)**:
  - Requires wrapping all 44 legacy JSON `Catalog` reads/writes in temporary UDT timestamps that Wave 1c will immediately delete, violating guardrail **A-G2**. Rejected.

---

## 3. Detailed Design

### Track 1: 4-CF UDT `RocksEngine`, Zero-Tag `RowCodec v2` & Native UDT GC

#### 1.1 Column Family Configuration (`src/storage/rocks_engine.{hpp,cpp}`)
`RocksEngine::Open` creates/opens 5 RocksDB column families (`default` + 4 named CFs):

| CF | Comparator | Block Size | Bloom Filter | Compression | Purpose |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `default` | `BytewiseComparator()` | default | none | `kLZ4Compression` | RocksDB required default (unused) |
| `cf_data` | `BytewiseComparatorWithU64Ts()` | `16 KiB` | 10-bit Whole-Key Full Bloom (`whole_key_filtering = true`, `prefix_extractor = nullptr`) | `num_levels = 7`: L0/L1 `kLZ4Compression`, L2..L6 & bottommost `kZSTD` | Table PK rows (`0x01`), `RowCodec v2` payloads |
| `cf_index` | `BytewiseComparatorWithU64Ts()` | `4 KiB` | 14-bit Whole-Key Full Bloom (`whole_key_filtering = true`, `prefix_extractor = nullptr`) | `num_levels = 7`: `kLZ4Compression` all levels & bottommost | Secondary & unique index entries (`0x02`) |
| `cf_sys` | `BytewiseComparator()` | default | none | `kLZ4Compression` | Non-MVCC runtime state (`meta:last_commit_ts` in 1b; `seq:*`, `gc_drop:*`, `stats:*` in 1c) |
| `cf_meta` | `BytewiseComparator()` | default | none | `kLZ4Compression` | Legacy JSON catalog in 1b (flipped to UDT + Protobuf in 1c) |

Additional RocksDB 11.8.1 options:
- `persist_user_defined_timestamps = true` on `cf_data` and `cf_index` (explicitly pinned).
- `cache_index_and_filter_blocks = true` and `pin_l0_filter_and_index_blocks_in_cache = true` on `cf_data` and `cf_index`.
- `db_options.max_subcompactions = 4` (replacing the legacy `max_subcompactions = 1` lock) and `compact_opts.max_subcompactions = 4` in `CompactData()`.
- All 5 CF handles are explicitly destroyed via `db_->DestroyColumnFamilyHandle(...)` before resetting `db_` in `~RocksEngine()`.

#### 1.2 Transparent CF Routing & SST Split-Key Collection
- `RocksEngine::DataCfForKey(std::string_view logical_key) const noexcept`:
  - Returns `cf_index_` iff `!logical_key.empty() && static_cast<uint8_t>(logical_key[0]) == KeyCodec::kIndexPrefix`.
  - Otherwise returns `cf_data_` (covering `0x01` table keys and synthetic unit-test keys).
- `RocksEngine::CollectRangeSplitKeys(start_key, end_key, max_splits)`:
  - Selects `cf = DataCfForKey(start_key)`.
  - Calls `db_->GetColumnFamilyMetaData(cf, &meta)`.
  - For each SST file's `smallestkey` and `largestkey`, strips the trailing `kU64TsSize` (`8`) bytes (`s.size() >= 8`) to obtain the raw user logical key before filtering strictly inside `(start_key, end_key)` and downsampling.
- `RocksEngine::CollectTableSplitKeys(table_id, max_splits)` reads `cf_data_` SST metadata, strips the trailing 8-byte UDT timestamp from `smallestkey`/`largestkey`, and **preserves its existing `(global_min, global_max)` stripping and `endpoints.size() < 3 -> {}` single-SST empty contract** so `SeqScan`'s single-SST morsel path stays unchanged.

#### 1.3 `RowCodec v2` & `KeyCodec` Tag Removal
- `src/storage/row_codec.{hpp,cpp}`:
  - Delete `kTombstoneTag`, `kLiveTag`, `EncodeTombstone()`, and `IsTombstone()`.
  - Live row binary layout becomes:
    ```text
    [schema_version: u16 LE][col_count: u16 LE][null_bitmap: ceil(N/8) B][col_offsets: N * u32 LE][payloads...]
    ```
    with `kHeaderFixedBytes = 4` (down from 5).
  - Update `EncodeLiveRow`, `LiveRowBuilder`, `ReadSchemaVersion`, `ForEachProjectedCell`, and `ForEachProjectedCellWithEvolution` to read `schema_version` at offset `0` and `col_count` at offset `2`.
- `src/storage/key_codec.{hpp,cpp}`:
  - Delete `kMvccTimestampBytes`, `EncodeMvccKey()`, `DecodeMvccKey()`, and `kIndexValueTag`.
  - `EncodeNonUniqueIndexValue()` returns empty `""` (0 bytes).
  - `EncodeUniqueIndexValue(pk_vals)` writes raw `[pk_cols...]` without a leading `0x01` byte; `DecodeUniqueIndexValue()` decodes directly from offset `0`.
- `src/txn/txn_write_buffer.cpp`:
  - `BufferDelete` stores `WriteEntry{is_delete=true, WriteIntent::UPDATE_OR_DELETE, ""}` (empty value).

#### 1.4 Native UDT MVCC GC & Breaking `storage -> txn`
- Delete `MvccCompactionFilter`, `MvccCompactionFilterFactory`, `CreateMvccCompactionFilterFactory`, `MvccLogicalKeyPrefixTransform`, and the 2-pass bottommost consolidation loop in `RocksEngine::CompactData()`.
- Remove `#include "txn/mvcc_gc.hpp"` and `GcState` from `src/storage/rocks_engine.{hpp,cpp}`! `RocksEngine` owns zero `txn/` types and exposes:
  - `std::atomic<uint64_t> ddl_delete_gen_{0}` + `NotifyDataRangeDeleted()` + `ddl_delete_gen()` accessor.
  - `uint64_t FullHistoryTsLow() const noexcept`: initialized in `RocksEngine::Open` by reading RocksDB's MANIFEST-persisted watermark via `db_->GetFullHistoryTsLow(cf_data_, ...)` and `db_->GetFullHistoryTsLow(cf_index_, ...)` (`max` of both, `0` on fresh DB).
  - `Status AdvanceFullHistoryTsLow(uint64_t ts_low)`:
    - Serializes updates with a lightweight `ts_low_mu_` mutex and monotonic `last_ts_low_` tracker.
    - When `ts_low == 0` or `ts_low <= last_ts_low_`, returns `Status::Ok()` (no-op).
    - Otherwise encodes `ts_buf` via `rocksdb::EncodeU64Ts(ts_low, &ts_buf)` and calls `db_->IncreaseFullHistoryTsLow(cf_data_, ts_buf)` and `db_->IncreaseFullHistoryTsLow(cf_index_, ts_buf)`. Updates `last_ts_low_ = ts_low` on success.
  - `Status CompactData(std::atomic<bool>* canceled = nullptr)`:
    - Serialized via `RocksEngine::compact_mu_` (replacing `GcState::compact_mu`).
    - Runs single-pass `CompactRange` with `exclusive_manual_compaction = true`, `bottommost_level_compaction = kForceOptimized`, `max_subcompactions = 4`, `canceled = canceled` across **both** `cf_data_` and `cf_index_`.
- **Resolving RocksDB 11.8.1's Strict-`<` `full_history_ts_low` Boundary on Idle `VACUUM` / `DeleteRange`** *(Builder-Check Call #1)*:
  - In RocksDB 11.8.1, `full_history_ts_low` preserves full history for `ts >= full_history_ts_low` and rejects any read with `timestamp < full_history_ts_low`. On an idle DB whose latest `DELETE` or `ReclaimDeferredDrops` `DeleteRange` has `ts == T`, setting `ts_low = T` would leave `ts == T` tombstones/range tombstones unreclaimed until an unrelated commit happens.
  - **Solution**:
    1. `TxnManager` initializes `watermark_` on startup to `std::max(cf_sys["meta:last_commit_ts"], engine->FullHistoryTsLow())`, guaranteeing post-restart readers always satisfy `read_ts >= full_history_ts_low` without extra WAL fsyncs.
    2. `TxnManager::TryAdvanceIdleWatermarkForGc(uint64_t expected_ts)` checks atomically under `ActiveTxnRegistry` + `CommitWatermarkTracker`: if `ActiveTxnCount() == 0` and `VisibleTs() == expected_ts > 0`, it advances `watermark_` by `+1` to `expected_ts + 1` (preventing any subsequent `Begin()` from observing `read_ts == expected_ts`) and returns `expected_ts + 1`; otherwise returns `OldestActiveReadTs()`.
    3. `Database::RunVacuumInternal` runs `catalog_->ReclaimDeferredDrops(safe_gc_ts)` (emitting `DeleteRange(..., EncodeU64Ts(safe_gc_ts))`), then calls `uint64_t gc_ts_low = txn_manager_->TryAdvanceIdleWatermarkForGc(safe_gc_ts)` before calling `MvccGc::RunOnce(engine_.get(), gc_ts_low, cancel_flag)`. When idle, `gc_ts_low == T + 1 > T`, so all `ts <= T` tombstones, shadowed versions, and `DeleteRange` tombstones are **physically reclaimed in the very same `VACUUM` sweep** while every active or future snapshot strictly satisfies `read_ts >= full_history_ts_low`!
- `src/txn/mvcc_gc.{hpp,cpp}` & `ActiveTxnRegistry` *(Builder-Check Call #4)*:
  - Delete `GcState` (`live_safe_gc_ts`, `override_safe_gc_ts`, `manual_*` counters) and `<rocksdb/compaction_filter.h>` completely; `ActiveTxnRegistry` no longer maintains a dead `GcState` pointer.
  - `MvccGc::RunOnce(RocksEngine* engine, uint64_t gc_ts_low, std::atomic<bool>* canceled)` calls `engine->AdvanceFullHistoryTsLow(gc_ts_low)` followed by `engine->CompactData(canceled)` and returns `GcStats{.safe_gc_ts = gc_ts_low}`.
  - Natural background auto-compaction GC works whenever `Database::GcLoop` or `engine->AdvanceFullHistoryTsLow(...)` advances `full_history_ts_low` (tests verify physical SST reclamation via `db->GetPropertiesOfAllTables(cf, &props)` — `num_entries`, `num_deletions`, `num_range_deletions` — and `GetColumnFamilyMetaData()`, avoiding `iter_start_ts < full_history_ts_low` errors).
- `Catalog::ReclaimDeferredDrops(uint64_t safe_gc_ts)` (`src/catalog/catalog_txn_overlay.cpp`):
  - For each range `[start, end)` in `entry.data_delete_ranges`, routes to `engine_->DataCfForKey(start)` and emits `batch.DeleteRange(cf, start, end, rocksdb::EncodeU64Ts(safe_gc_ts, &ts_buf))` (using `safe_gc_ts >= drop_ts` guarantees the range tombstone timestamp is always `>= full_history_ts_low` and `>= all dropped keys' commit_ts`).
- `Catalog::CreateIndex` legacy backfill (`src/catalog/catalog.cpp:1802`):
  - Emits `batch->Put(engine_->cf_index(), idx_key, rocksdb::EncodeU64Ts(commit_ts, &ts_buf), idx_val)` (routing to `cf_index` with UDT timestamp instead of `EncodeMvccKey` into `cf_data`).

---

### Track 2: `StorageIterator`, Native `DB::Get` / `DB::MultiGet`, Simplified `TxnIterator` & Streaming FK Scan

#### 2.1 `StorageIterator` & Point/Batch Read Helpers (`src/storage/storage_access.hpp`, `src/storage/rocks_engine.{hpp,cpp}`)
Add a lightweight virtual cursor `StorageIterator` in `src/storage/storage_access.hpp` (zero `<rocksdb/...>` types in the header):
```cpp
class StorageIterator {
 public:
  virtual ~StorageIterator() = default;
  [[nodiscard]] virtual bool Valid() const noexcept = 0;
  virtual void Seek(std::string_view key) = 0;
  virtual void SeekForPrev(std::string_view key) = 0;
  virtual void SeekToFirst() = 0;
  virtual void SeekToLast() = 0;
  virtual void Next() = 0;
  virtual void Prev() = 0;
  [[nodiscard]] virtual std::string_view Key() const noexcept = 0;
  [[nodiscard]] virtual std::string_view Value() const noexcept = 0;
  [[nodiscard]] virtual uint64_t Timestamp() const noexcept = 0;
  [[nodiscard]] virtual Status status() const = 0;
};
```
`RocksEngine` implements:
- `NewStorageIterator(std::string_view cf_key_hint, uint64_t read_ts, std::string_view start_key, std::string_view end_key, ScanReadOptions scan_opts)`:
  - Owns `start_key_`, `end_key_`, `ts_buf_`, `lower_slice_`, `upper_slice_`, `ts_slice_`, and `std::unique_ptr<rocksdb::Iterator>` in strict destruction order (`db_iter_` destroyed first!).
  - Configures `ro.timestamp = &ts_slice_` (`EncodeU64Ts(read_ts)`), `ro.iter_start_ts = nullptr`, `ro.iterate_lower_bound` (if non-empty), `ro.iterate_upper_bound` (if non-empty), `ro.fill_cache`, `ro.auto_readahead_size`, `ro.readahead_size`.
  - `Timestamp()` decodes `db_iter_->timestamp()` via `rocksdb::DecodeU64Ts`.
- `GetAtTimestamp(std::string_view logical_key, uint64_t read_ts, std::string* value_out, uint64_t* commit_ts_out = nullptr) const -> Result<bool>`:
  - Calls `db_->Get(ro_ts, DataCfForKey(logical_key), logical_key, &pinnable_val, commit_ts_out ? &ts_out : nullptr)` directly (zero iterator allocation!).
  - Returns `true` if found (filling `*value_out` and decoded `*commit_ts_out`), `false` on `NotFound`, or `Status::Error` on I/O error.
- `MultiGetAtTimestamp(std::span<const std::string_view> sorted_keys, uint64_t read_ts, std::vector<std::optional<std::string>>* values_out, std::vector<uint64_t>* commit_ts_out = nullptr) const -> Status`:
  - Splits `sorted_keys` by CF (`cf_data_` vs `cf_index_`; in practice callers are homogeneous so 1 single batched call!).
  - Invokes native `db_->MultiGet(ro_ts, cf, n, slices.data(), pinnable_vals.data(), timestamps_ptr, statuses.data(), /*sorted_input=*/true)`!
- `GetSys(std::string_view key) const` (reads `cf_sys_`, used for `meta:last_commit_ts`).

#### 2.2 `Transaction` Point/Batch Reads & Tombstone-Aware `GetLatestCommittedRow` (`src/txn/txn.{hpp,cpp}`)
- `Transaction::Get(lk)` & `Transaction::GetIncludingStatement(lk)`:
  - Checks `write_buffer_` first (RYOW); on miss calls `engine_->GetAtTimestamp(lk, read_ts_, &val)`.
- `Transaction::MultiGet(logical_keys)`:
  - Resolves local `write_buffer_` entries first; sorts + deduplicates remaining keys by `(DataCfForKey, key)` and calls `engine_->MultiGetAtTimestamp(..., read_ts_, ...)` in one native RocksDB batched call!
- `Transaction::GetLatestCommittedRow(lk)` *(Builder-Check Call #2b — full parity including post-snapshot insert-then-delete)*:
  - Computes `visible_ts = watermark_ ? watermark_->VisibleTs() : UINT64_MAX`.
  - Calls `engine_->GetAtTimestamp(lk, visible_ts, &val, &commit_ts)`.
  - If found -> returns `{exists=true, is_tombstone=false, commit_ts=commit_ts, value=std::move(val)}`.
  - If `NotFound`:
    - If `visible_ts <= read_ts_` -> no post-snapshot write is possible -> return `{exists=false}`.
    - Probe `engine_->GetAtTimestamp(lk, read_ts_, &snap_val)`: if found, `lk` was live at `read_ts_` and is now absent at `visible_ts`, proving a concurrent `DELETE` committed in `(read_ts_, visible_ts]` -> return `{exists=true, is_tombstone=true, commit_ts=visible_ts}`.
    - Otherwise (key absent at both `read_ts_` and `visible_ts` while `visible_ts > read_ts_`): probe `engine_->HasPutInTimestampRange(lk, read_ts_ + 1, visible_ts)` (bounded single-key UDT iterator `iter_start_ts = EncodeU64Ts(read_ts_ + 1)`, `timestamp = EncodeU64Ts(visible_ts)`, `Seek(lk)` — note `read_ts_ + 1 > read_ts_ >= full_history_ts_low`, so it never violates `iter_start_ts >= full_history_ts_low`!). If a `Put` existed in `[read_ts_ + 1, visible_ts]` while `Get(visible_ts)` is `NotFound`, `lk` was concurrently inserted and deleted after `read_ts_` -> return `{exists=true, is_tombstone=true, commit_ts=visible_ts}` (preserving 100% `40001` parity for `RR`/`SERIALIZABLE` `INSERT ... ON CONFLICT DO UPDATE` and `FkEnforcer`). Else return `{exists=false}`.
- `Transaction::ForEachPrefixIncludingLatest(prefix, callback)` (replaces unbounded `std::vector<LatestScanEntry> ScanPrefixIncludingLatest` in `src/txn/txn.{hpp,cpp}` and updates all 3 call sites in `src/execution/fk_enforcer.cpp`):
  - Opens a UDT `StorageIterator` at `visible_ts` over `[prefix, prefix_upper)` merged in ascending key order with `write_buffer_.NewIncludingStatementIterator(prefix, prefix_upper)` — **O(1) RAM streaming** (no vector materialization!).
  - Yields `LatestScanEntryView{logical_key, value, from_local_write, from_post_snapshot_commit}` where `from_post_snapshot_commit = (!from_local_write && db_iter->Timestamp() > read_ts_)`. Callback returns `Result<bool>` (`false` stops scan early on first match/violation!).

#### 2.3 Simplified `TxnIterator` (`src/txn/txn_iterator.{hpp,cpp}`)
- Removes `#include <rocksdb/iterator.h>` and `#include <rocksdb/slice.h>` completely from `src/txn/txn_iterator.hpp`!
- Holds `std::unique_ptr<StorageIterator> db_iter_` positioned via `engine->NewStorageIterator(start_key, read_ts_, start_key, end_key, scan_read_opts)`.
- Because RocksDB UDT natively filters `commit_ts > read_ts_`, skips superseded versions, and hides tombstones in BOTH `FORWARD` and `BACKWARD` directions:
  - Delete `FindNextVisibleDbEntry()`, `FindPrevVisibleDbEntry()`, `AdvancePastCurrentDbKey()`, `db_logical_key_`, and `db_value_`.
  - Constructor simply does `db_iter_->Seek(start_key_)` (FORWARD) or `end_key_.empty() ? db_iter_->SeekToLast() : (db_iter_->SeekForPrev(end_key_), if Key() == end_key_ Prev())` (BACKWARD).
  - `PositionToNextLiveEntry()` performs a pure 2-way merge between `mem_iter_` and `db_iter_`:
    - `mem_iter_` wins on equal keys (suppressing DB entry if `mem_iter_.IsDelete()`).
    - `LogicalKey()` and `Value()` return zero-copy `std::string_view` directly from `mem_iter_` or `db_iter_`!

---

### Track 3: Unified Single-Pass `TxnManager` Commit Pipeline & `TxnCommitParticipant`

#### 3.1 Breaking `txn -> catalog` via `TxnCommitParticipant` (`src/txn/txn_commit_participant.hpp`)
Define a narrow interface in `src/txn/txn_commit_participant.hpp` (depends only on `common/` and forward-declared `rocksdb::WriteBatch`) covering all five `ExecuteBarrierDdlCommit` contracts *(Builder-Check Call #3)*:
```cpp
class TxnCommitPlan {
 public:
  virtual ~TxnCommitPlan() = default;
  [[nodiscard]] virtual bool HasDdlChanges() const noexcept = 0;
  [[nodiscard]] virtual bool NeedsTimestampBump() const noexcept = 0;
  [[nodiscard]] virtual bool IsKeyDropped(
      std::string_view logical_key) const noexcept = 0;
  [[nodiscard]] virtual const std::vector<uint32_t>&
  DroppedCommittedTableIds() const noexcept = 0;
  [[nodiscard]] virtual const std::vector<uint32_t>&
  RewrittenTableIds() const noexcept = 0;
  [[nodiscard]] virtual bool ShouldSkipStatsCount(
      uint32_t table_id) const noexcept = 0;
};

class TxnCommitParticipant {
 public:
  virtual ~TxnCommitParticipant() = default;
  [[nodiscard]] virtual bool HasActiveOverlay(uint64_t txn_id) const = 0;
  [[nodiscard]] virtual Result<std::unique_ptr<TxnCommitPlan>> PrepareCommit(
      uint64_t txn_id) = 0;
  // Stages catalog metadata, monotonic sequence HWMs, and deferred-drop records
  // into `batch` (mutating `plan` for allocated drop IDs) and invokes
  // `write_batch_fn()` while holding any required persistence mutex (such as
  // `Catalog::meta_seq_persist_mu_`), guaranteeing crash-safe sequence ordering.
  [[nodiscard]] virtual Status StageAndWriteBatch(
      TxnCommitPlan* plan, uint64_t commit_ts, rocksdb::WriteBatch* batch,
      const std::function<Status()>& write_batch_fn) = 0;
  virtual void ApplyCommit(uint64_t txn_id, const TxnCommitPlan& plan,
                           uint64_t commit_ts) = 0;
  virtual void ReleasePreparedBarriers(const TxnCommitPlan& plan) = 0;
};
```
- `Catalog` implements `TxnCommitParticipant` (`class Catalog : public TxnCommitParticipant`).
- `TxnManager::Commit(Transaction* txn, TxnCommitParticipant* participant = nullptr)` takes `TxnCommitParticipant*` (existing callers passing `Catalog*` compile unchanged via implicit base conversion!).
- **Deletes `#include "catalog/catalog.hpp"` and `#include "catalog/catalog_codec.hpp"` from `src/txn/txn_manager.cpp`** — zero `txn -> catalog` includes!

#### 3.2 Single-Pass `WriteBatch::SetSavePoint()` Commit Pipeline (`src/txn/txn_manager.cpp`)
Replace the duplicated 3-pass `ForEachCommittedWrite` loops in `ExecuteDmlGroupBatch` and `ExecuteBarrierDdlCommit` with ONE shared helper `StageAndValidateTxnWrites(...)`:
1. Calls `batch->SetSavePoint()` before staging a transaction's writes.
2. Executes **one single** `txn.write_buffer_.ForEachCommittedWrite(...)` pass over the transaction's writes, processing chunks of up to `256` keys:
   - Skips keys where `plan && plan->IsKeyDropped(lk)`.
   - Checks `in_batch_writes` (for earlier accepted txns in the same Group Commit batch) first; collects remaining non-in-batch keys into a sorted chunk and runs **one batched `engine_->MultiGetAtTimestamp(..., MaxU64Ts(), &vals, &ts_out)`**!
   - For `INSERT`: if `latest_exists && !latest_is_tombstone` -> `SQLSTATE 23505` (`UNIQUE_VIOLATION`).
   - For `UPDATE_OR_DELETE` *(Builder-Check Call #2a)*:
     - Let `conflict_ts = (RC && recorded_conflict_ts) ? *recorded_conflict_ts : txn.read_ts_`.
     - If `from_in_batch`: any newer write in the same batch (`latest_ts > conflict_ts`, whether live **or tombstone**) -> `SQLSTATE 40001`!
     - Else if DB `MultiGet` found a live row with `latest_ts > conflict_ts` -> `SQLSTATE 40001`.
     - Else (DB `MultiGet` returned `NotFound`): probe `GetAtTimestamp(lk, conflict_ts)` (and if `visible_ts > conflict_ts`, `HasPutInTimestampRange(lk, conflict_ts + 1, visible_ts)`) — if found, a concurrent `DELETE` committed after `conflict_ts` -> `SQLSTATE 40001`!
   - In the SAME pass:
     - Appends `batch->Put(cf, lk, ts_slice, entry.value)` or `batch->Delete(cf, lk, ts_slice)` directly into `batch`.
     - If `track_ssi`, records `lk` into `written_keys_by_table[table_id]`.
     - If `lk[0] == kTablePrefix`: records `table_id` into `written_table_ids` (unconditionally for `table_last_write_ts_`) and, unless `plan && plan->ShouldSkipStatsCount(table_id)`, increments `txn_table_mutations[table_id]` (for `AUTO-ANALYZE`).
     - Buffers `(lk, is_delete)` in `pending_in_batch_updates`.
3. If any validation error occurred OR SSI `ValidateCommit(...)` returns `40001`:
   - Calls `batch->RollbackToSavePoint()` (O(1) rollback of the rejected txn's staged writes without touching earlier accepted txns in the group batch!) and rejects only that txn.
4. Otherwise calls `batch->PopSavePoint()` and applies `pending_in_batch_updates` into `in_batch_writes` (for subsequent txns in the same group batch).
5. Persists `meta:last_commit_ts` into `cf_sys` (`batch->Put(engine_->cf_sys(), kLastCommitTsMetaKey, ts_bytes)`), executes `engine_->WriteBatch(&batch, sync_wal_)` (wrapped in `participant->StageAndWriteBatch(...)` for barrier DDL commits), updates `table_last_write_ts_`, publishes `watermark_->Complete()`, and runs `SsiManager::FinalizeCommitBatch()`.

#### 3.3 O(1) `HasTableWritesAfter` Replacing Full-Table Scans
- `TxnManager` maintains a leaf-locked map `ankerl::unordered_dense::map<uint32_t, uint64_t> table_last_write_ts_` (protected by `std::shared_mutex table_write_ts_mu_`, updated in `ExecuteDmlGroupBatch` and `ExecuteBarrierDdlCommit` for every table in `written_table_ids` — including all surviving `kTablePrefix` writes **plus `plan->RewrittenTableIds()` and `plan->DroppedCommittedTableIds()`** so `TRUNCATE` and row-rewriting `ALTER TABLE` are always tracked even when skipped for `AUTO-ANALYZE` *(Builder-Check Call #5)* — right before `watermark_->Complete()`).
- Exposes `bool HasTableWritesAfter(uint32_t table_id, uint64_t read_ts) const` (acquires `shared_lock`, returns `it != end && it->second > read_ts`).
- `Transaction` holds a non-owning pointer (or `std::shared_ptr` to a tiny `TableWriteTsTracker` shared with `TxnManager`) so `Catalog::CreateIndexInTxn` and `Catalog::HasPostSnapshotCommittedWrites` check `txn.HasTableWritesAfter(table_id)` in **O(1)** instead of scanning all MVCC keys in RocksDB!
  - Handles `INSERT`, `UPDATE`, **and `DELETE`** uniformly with zero RocksDB I/O.
  - Safe across restarts: after restart, every new `txn.read_ts() >= last_commit_ts`, so no prior committed write has `commit_ts > read_ts`.

---

### Track 4: `SsiManager` & `LockManager` HTAP Scaling

#### 4.1 `SsiManager` (`src/txn/ssi_manager.{hpp,cpp}`)
- Replace `std::unordered_map` / `std::unordered_set` with `ankerl::unordered_dense::map` / `set` for `active_txns`, `committed_txns` (storing `std::unique_ptr<SsiTxn>` so `SsiTxn*` pointers remain stable!), `TablePredLocks::point_keys`, `TableWriteSet::keys`, `in_conflicts`, `out_conflicts`, and `readers_by_table`.
- In `TableSsiShard`:
  - Keep `writers_by_table` (`ankerl::unordered_dense::map<uint32_t, std::deque<CommittedTableWrite>>`) sorted in monotonic `commit_ts` order for range reads (`OnReadRange`) and fast pruning.
  - Add TWO secondary indexes on `TableSsiShard` *(Builder-Check Call #6a — preserving full escalated write/read conflict detection)*:
    ```cpp
    struct CommittedKeyWriter {
      uint64_t txn_id = 0;
      uint64_t commit_ts = 0;
    };
    ankerl::unordered_dense::map<uint32_t,
        ankerl::unordered_dense::map<std::string, std::vector<CommittedKeyWriter>,
                                     TransparentStringHash, std::equal_to<>>>
        writers_by_key_by_table;
    // Escalated bulk writers (`table_write_lock == true` with empty `keys` set)
    // indexed separately so point reads check them without scanning non-escalated
    // writers.
    ankerl::unordered_dense::map<uint32_t, std::vector<CommittedKeyWriter>>
        table_lock_writers_by_table;
    ```
  - `OnReadPoint` and `OnReadPoints`:
    - When `tl.table_lock` is false (normal point reads): probe `writers_by_key_by_table[table_id].find(key)` in **O(1)** PLUS check `table_lock_writers_by_table[table_id]` (empty in normal OLTP).
    - When `tl.table_lock` is true or escalates (`> max_point_locks_per_table_`): scan `writers_by_table[table_id]` as before so table-locked readers catch every committed writer on `table_id` with `commit_ts > reader_read_ts`.
  - `EraseTxnAndCleanEdgesLocked` removes the pruned txn's entries from `writers_by_key_by_table[tid]`, `table_lock_writers_by_table[tid]`, and `writers_by_table[tid]` (deleting empty containers so memory stays strictly bounded).
  - Add a unit test verifying 500+ concurrent committed writers on a table with a long-running snapshot + point reads produces exact rw-antidependency detection and cleans up 100% of `writers_by_key_by_table` entries once the snapshot finishes.

#### 4.2 `LockManager` (`src/txn/lock_manager.{hpp,cpp}`)
- Replace `std::unordered_map` / `std::unordered_set` with `ankerl::unordered_dense::map` / `set` in `KeyShard::table`, `LockBucket::holders`, `TxnLockState::held_locks`, `TxnShard::txns`, `wait_for`, and `ComputeDirectBlockersLocked`.
- Refactor `LockManager::Snapshot()` (`lock_manager.cpp:1027-1080`) to iterate `shard_idx = 0..63`, acquiring `std::lock_guard<std::mutex> lock(key_shards_[shard_idx].mu)` **one shard at a time** instead of locking all 64 shards simultaneously (`std::array<std::unique_lock<std::mutex>, 64>`), eliminating stop-the-world stalls during `SELECT * FROM pg_locks`.
  - Add a concurrency test exercising `LockManager::Snapshot()` concurrently with heavy multi-threaded lock acquire/release across shards under TSan.

---

### Track 5: Compile-Firewall Tightening & Verification Gates

- Update `scripts/check_layer_deps.py`:
  1. Add hard invariant: `src/storage/` has **ZERO** includes of `txn/` or `catalog/`.
  2. Add hard invariant: `src/txn/` has **ZERO** includes of `catalog/`.
  3. Tighten `src/execution/` invariant: **ZERO** `storage/rocks_engine.hpp` AND **ZERO** `<rocksdb/...>` transitive includes via `txn/txn_iterator.hpp` (verify actual `<rocksdb/...>` fan-in drops sharply and lower the threshold accordingly!).
- Verification gate (fresh run after final commit):
  - `python3 scripts/check_layer_deps.py`: PASS (and confirm `storage <-> txn <-> catalog` SCC is completely gone!).
  - `cmake --build --preset default` (0 warnings under `-Wall -Wextra -Wpedantic`).
  - `ctest --preset default -LE e2e --output-on-failure -j4`: 100% PASS (858+ tests).
  - `ctest --preset default -L e2e --output-on-failure`: `e2e_pytest` PASS.
  - `asan-ubsan`: PASS on `StorageCodecTest.*`, `IndexCodecRangeTest.*`, `MvccGcTest.*`, `TxnMvccTest.*`, `TxnWriteBufferTest.*`, `SsiManagerTest.*`, `LockManagerTest.*`, `Phase54aTest.*`, `Phase6_1Test.*`, `Phase6_2Test.*`.
  - `tsan`: PASS on `MvccGcTest.*`, `TxnMvccTest.*`, `SsiManagerTest.*`, `LockManagerTest.*`, `Phase54aTest.*`, `WorkerPoolTest.*`, `AsioServerTest.*`.
  - Whole-branch code review via fresh `research` subagent.
