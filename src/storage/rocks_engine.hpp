#pragma once

// =============================================================================
// storage/rocks_engine.hpp — 6-CF RocksDB User-Defined Timestamp Storage Engine
// =============================================================================
//
// Manages the single RocksDB database instance backing a RockSQL cluster,
// hiding every `<rocksdb/...>` header behind `RocksEngine::Impl` (Pimpl) and
// `StorageWriteBatch` so `RocksDB::rocksdb` remains strictly `PRIVATE` inside
// `rocksql_storage`.
//
// Data is partitioned across six dedicated Column Families alongside RocksDB's
// required `default` Column Family:
//   - `cf_data`  (UDT `BytewiseComparatorWithU64Ts`): MVCC-versioned table rows
//                (`0x01` prefix), 16 KiB data blocks, 6-byte Prefix + 10-bit
//                Whole-Key Full Bloom Filter, L0/L1 LZ4 + L2..L6/bottommost ZSTD.
//   - `cf_index` (UDT `BytewiseComparatorWithU64Ts`): MVCC-versioned secondary
//                & unique index entries (`0x02` prefix), 4 KiB data blocks,
//                9-byte Prefix + 14-bit Whole-Key Full Bloom Filter, all-level LZ4.
//   - `cf_sys`   (non-UDT, LZ4, 10-bit Bloom): Non-transactional runtime
//                watermarks (`meta:last_commit_ts`, sequence counters, stats,
//                deferred drops, bootstrap sentinel).
//   - `cf_meta`  (UDT `BytewiseComparatorWithU64Ts`, 4 KiB blocks, 10-bit
//                Whole-Key Full Bloom, LZ4): MVCC-versioned persistent catalog
//                definitions (`0x03` prefix: tables, schemas, views, types,
//                sequence definitions).
//   - `cf_blob`  (non-UDT, Integrated BlobDB, LZ4, 10-bit Bloom): Out-of-line
//                TOAST values (`0x04` prefix), reclaimed explicitly once
//                `retire_ts <= safe_gc_ts`.
//   - `cf_kv`    (non-UDT, LZ4, 14-bit Whole-Key Full Bloom): Low-latency
//                non-MVCC key-value records with `KvNamespacePrefixTransform`
//                and `KvTtlCompactionFilterFactory`.
//
// Lifecycle Invariant (RocksDB Requirement):
//   Every `rocksdb::ColumnFamilyHandle*` returned by `rocksdb::DB::Open` MUST
//   be destroyed via `db->DestroyColumnFamilyHandle(...)` BEFORE destroying
//   the `rocksdb::DB` instance itself. `RocksEngine::Impl::~Impl()` enforces
//   this ordering unconditionally.
//
// Layer Boundary Invariant:
//   `src/storage/` has ZERO dependencies on `txn/` or `catalog/`, and
//   `storage/rocks_engine.hpp` exposes ZERO `<rocksdb/...>` types.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"

namespace rocksql {

class RocksEngine;
class RocksEngineTestAccess;

// Tuning options for `RocksEngine::Open`. Zero values select safe HTAP
// defaults (128 MiB shared LRU block cache, 64 MiB independent write-buffer
// budget, `clamp(hardware_concurrency, 4, 8)` background jobs, and unthrottled
// background writes when `rate_limit_bytes_per_sec == 0`).
struct RocksEngineOptions {
  uint64_t block_cache_bytes = 0;
  uint64_t write_buffer_bytes = 0;
  uint32_t max_background_jobs = 0;
  uint64_t rate_limit_bytes_per_sec = 0;
  uint64_t blob_file_size_bytes = 0;
  bool sync_wal = true;
};

// Live snapshot of RocksDB cache, write-buffer, SST, and stall telemetry
// collected by `RocksEngine::GetStorageStats()`.
struct RocksStorageStats {
  uint64_t block_cache_capacity_bytes = 0;
  uint64_t block_cache_usage_bytes = 0;
  uint64_t block_cache_hits = 0;
  uint64_t block_cache_misses = 0;
  uint64_t write_buffer_capacity_bytes = 0;
  uint64_t write_buffer_usage_bytes = 0;
  uint64_t l0_file_count = 0;
  uint64_t pending_compaction_bytes = 0;
  bool is_write_stopped = false;
  uint64_t delayed_write_rate_bps = 0;
  uint64_t total_sst_bytes = 0;
  uint64_t cur_size_all_mem_tables = 0;
};

// Point-in-time `cf_kv` storage properties exposed for `pg_catalog.rocksql_kv_stats`.
struct KvCfStorageStats {
  uint64_t estimated_keys = 0;
  uint64_t sst_bytes = 0;
  uint64_t memtable_bytes = 0;
  uint64_t ttl_compacted_keys = 0;
};

// Opaque, RocksDB-free atomic write batch bound to a `RocksEngine` instance.
// Supports savepoints for single-pass commit conflict isolation and auto-routes
// UDT keys (`0x01` -> `cf_data`, `0x02` -> `cf_index`, `0x03` -> `cf_meta`).
class StorageWriteBatch {
 public:
  explicit StorageWriteBatch(const RocksEngine* engine);
  ~StorageWriteBatch();

  StorageWriteBatch(const StorageWriteBatch&) = delete;
  StorageWriteBatch& operator=(const StorageWriteBatch&) = delete;
  StorageWriteBatch(StorageWriteBatch&& other) noexcept;
  StorageWriteBatch& operator=(StorageWriteBatch&& other) noexcept;

  // Buffers a UDT Put into the CF owning `logical_key` (`cf_data` / `cf_index`
  // / `cf_meta`) at commit timestamp `ts`.
  void PutUdt(std::string_view logical_key, uint64_t ts,
              std::string_view value);

  // Buffers a UDT Delete tombstone into the CF owning `logical_key` at `ts`.
  void DeleteUdt(std::string_view logical_key, uint64_t ts);

  // Buffers a UDT DeleteRange `[start_key, end_key)` into the CF owning
  // `start_key` at timestamp `ts`.
  void DeleteRangeUdt(std::string_view start_key, std::string_view end_key,
                      uint64_t ts);

  // Buffers a non-UDT Put/Delete into `cf_sys`.
  void PutSys(std::string_view key, std::string_view value);
  void DeleteSys(std::string_view key);

  // Buffers a non-UDT Put/Delete into `cf_kv`.
  void PutKv(std::string_view encoded_key, std::string_view encoded_value);
  void DeleteKv(std::string_view encoded_key);

  // Buffers an immediate non-UDT Delete directly into `cf_blob` (strictly for
  // rolling back uncommitted orphan blobs in `RollbackPendingLargeTxn`).
  void DeleteBlobImmediate(std::string_view blob_key);

  // Appends all buffered Put, Delete, and DeleteRange operations from `other`
  // (which must belong to the same `RocksEngine`) into this batch in order.
  // Used by chunked DDL commits to merge pre-staged `cf_meta` and `cf_sys`
  // mutations atomically into the final UDT data chunk.
  [[nodiscard]] Status AppendFrom(const StorageWriteBatch& other);

  // Savepoint stack matching RocksDB `WriteBatch` semantics for single-pass
  // conflict isolation during Group Commit staging.
  void SetSavePoint();
  [[nodiscard]] Status RollbackToSavePoint();
  [[nodiscard]] Status PopSavePoint();
  void Clear();

  [[nodiscard]] uint32_t Count() const noexcept;
  [[nodiscard]] size_t ApproximateDataSize() const noexcept;

 private:
  friend class RocksEngine;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Owns the RocksDB instance and its `default`, `cf_meta`, `cf_data`,
// `cf_index`, and `cf_sys` handles behind an opaque Pimpl. Implements
// `StorageAccess` so upper layers interact with storage without depending on
// `<rocksdb/...>`. Non-copyable and non-movable.
class RocksEngine final : public StorageAccess {
 public:
  static constexpr const char* kCfMetaName = "cf_meta";
  static constexpr const char* kCfDataName = "cf_data";
  static constexpr const char* kCfIndexName = "cf_index";
  static constexpr const char* kCfSysName = "cf_sys";
  static constexpr const char* kCfBlobName = "cf_blob";
  static constexpr const char* kCfKvName = "cf_kv";

  // Durable `cf_sys` on-disk format version marker enforced by `Open()`.
  // RockSQL 0.2.0 writes `"2"` atomically on fresh initialization and rejects
  // existing directories missing this key or carrying any other version.
  static constexpr std::string_view kSysFormatVersionKey =
      "meta:format_version";
  static constexpr std::string_view kCurrentOnDiskFormatVersion = "2";

  ~RocksEngine() override;

  RocksEngine(const RocksEngine&) = delete;
  RocksEngine& operator=(const RocksEngine&) = delete;
  RocksEngine(RocksEngine&&) = delete;
  RocksEngine& operator=(RocksEngine&&) = delete;

  // Opens an existing RocksDB format-v2 directory or initializes a fresh one
  // with `default`, `cf_meta`, `cf_data`, `cf_index`, `cf_sys`, `cf_blob`, and
  // `cf_kv`. Rejects existing directories missing any column family or whose
  // `cf_sys["meta:format_version"]` is missing or not `"2"`. Recovers and
  // harmonizes `full_history_ts_low` across all UDT CFs from RocksDB MANIFEST
  // metadata.
  [[nodiscard]] static Result<std::unique_ptr<RocksEngine>> Open(
      const std::string& data_dir, const RocksEngineOptions& opts = {});

  [[nodiscard]] StorageFormat format() const noexcept override {
    return StorageFormat::ROW_ROCKSDB;
  }

  // Returns the filesystem directory passed to `RocksEngine::Open()`.
  [[nodiscard]] const std::string& data_dir() const noexcept override {
    return data_dir_;
  }

  // Shared block-cache and write-buffer-manager telemetry (bytes) and elastic
  // cache resizing.
  [[nodiscard]] uint64_t BlockCacheCapacityBytes() const noexcept;
  [[nodiscard]] uint64_t BlockCacheUsageBytes() const noexcept;
  [[nodiscard]] uint64_t WriteBufferCapacityBytes() const noexcept;
  [[nodiscard]] uint64_t WriteBufferUsageBytes() const noexcept;
  void SetBlockCacheCapacity(size_t new_capacity_bytes) noexcept;
  [[nodiscard]] RocksStorageStats GetStorageStats() const noexcept;

  // Constructs a new `StorageWriteBatch` bound to this engine.
  [[nodiscard]] StorageWriteBatch NewWriteBatch() const {
    return StorageWriteBatch(this);
  }

  // Signals that DDL or deferred-drop reclamation wrote `DeleteRange`
  // tombstones into `cf_data`/`cf_index` so background GC wakes on its next
  // tick and compacts away the dropped key ranges.
  void NotifyDataRangeDeleted() noexcept override;

  // Returns the monotonically incremented DDL range-deletion generation counter
  // (`acquire` load paired with `release` increment in
  // `NotifyDataRangeDeleted()`).
  [[nodiscard]] uint64_t ddl_delete_gen() const noexcept {
    return ddl_delete_gen_.load(std::memory_order_acquire);
  }

  // Returns the highest `full_history_ts_low` watermark durably applied across
  // all UDT column families. Recovered on `Open()`.
  [[nodiscard]] uint64_t FullHistoryTsLow() const noexcept override {
    return last_ts_low_.load(std::memory_order_acquire);
  }

  // Monotonically raises RocksDB's native `full_history_ts_low` across all UDT
  // column families so background and manual compactions physically drop
  // obsolete MVCC versions, point tombstones, and `DeleteRange` tombstones
  // strictly older than `ts_low`. No-op when `ts_low == 0` or
  // `ts_low <= FullHistoryTsLow()`.
  [[nodiscard]] Status AdvanceFullHistoryTsLow(uint64_t ts_low);

  // Runs a non-exclusive manual compaction over all UDT column families with
  // `bottommost_level_compaction = kForceOptimized` and
  // `max_subcompactions = 4`. Serialized by `compact_mu_` and cooperatively
  // abortable via `canceled` (returning `SqlState::QUERY_CANCELED`). Increments
  // `manual_full_compactions_` upon completion.
  [[nodiscard]] Status CompactData(std::atomic<bool>* canceled = nullptr);

  // Runs a non-exclusive targeted manual compaction strictly over the supplied
  // half-open `[start, end)` logical key ranges (routing `0x01 -> cf_data`,
  // `0x02 -> cf_index`, `0x03 -> cf_meta`) with
  // `bottommost_level_compaction = kForceOptimized`. Used by background GC to
  // reclaim deferred-drop `DeleteRange` tombstones without running a full-DB
  // compaction. Cooperatively abortable via `canceled`.
  [[nodiscard]] Status CompactKeyRanges(
      std::span<const std::pair<std::string, std::string>> ranges,
      std::atomic<bool>* canceled = nullptr);

  // Compaction counters distinguishing explicit full-DB sweeps (`CompactData`)
  // from targeted deferred-drop range compactions (`CompactKeyRanges`).
  [[nodiscard]] uint64_t manual_full_compactions() const noexcept {
    return manual_full_compactions_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t targeted_range_compactions() const noexcept {
    return targeted_range_compactions_.load(std::memory_order_acquire);
  }

  // Point-reads, writes, deletes, or prefix-scans non-UDT `cf_sys` entries.
  [[nodiscard]] Result<std::optional<std::string>> GetSys(
      std::string_view key) const;
  [[nodiscard]] Status PutSys(std::string_view key, std::string_view value,
                              bool sync_wal = false);
  [[nodiscard]] Status DeleteSys(std::string_view key, bool sync_wal = false);
  [[nodiscard]] std::unique_ptr<StorageIterator> NewSysPrefixIterator(
      std::string_view prefix) const;

  // --- Dedicated Non-UDT Low-Latency KV (`cf_kv`) APIs ---

  // Point-reads `encoded_key` directly from `cf_kv` via `DB::Get` (probing
  // 14-bit Whole-Key Full Bloom Filters, zero iterator allocation).
  [[nodiscard]] Result<std::optional<std::string>> GetKv(
      std::string_view encoded_key) const;

  // Batched point-read of ascending `sorted_encoded_keys` directly from `cf_kv`
  // via native `DB::MultiGet(..., sorted_input = true)`.
  [[nodiscard]] Result<std::vector<std::optional<std::string>>> MultiGetKv(
      std::span<const std::string_view> sorted_encoded_keys) const;

  // Writes or deletes a single `cf_kv` entry with WAL enabled.
  [[nodiscard]] Status PutKv(std::string_view encoded_key,
                             std::string_view encoded_value, bool sync_wal);
  [[nodiscard]] Status DeleteKv(std::string_view encoded_key, bool sync_wal);

  // O(1) RocksDB `DeleteRange` over half-open `[start_key, end_key)` in `cf_kv`.
  [[nodiscard]] Status DeleteRangeKv(std::string_view start_key,
                                     std::string_view end_key, bool sync_wal);

  // Opens a prefix-bloom-accelerated iterator over half-open `[lower, upper)`
  // inside `cf_kv` (all keys in `[lower, upper)` share one namespace prefix).
  [[nodiscard]] std::unique_ptr<StorageIterator> NewKvRangeIterator(
      std::string_view lower_bound, std::string_view upper_bound) const;

  // Runs a non-exclusive manual compaction across `cf_kv` with
  // `BottommostLevelCompaction::kForce` so `KvTtlCompactionFilter` physically
  // reclaims expired bottommost SST keys and `DeleteRange` tombstones.
  [[nodiscard]] Status CompactKv(std::atomic<bool>* canceled = nullptr);

  // Injectable UTC Unix-microsecond clock shared with `KvTtlCompactionFilter`.
  void SetKvClockForTest(std::function<int64_t()> clock_fn);
  [[nodiscard]] int64_t NowKvUnixUs() const noexcept;

  // Returns O(1) `cf_kv` storage properties + TTL compaction counter.
  [[nodiscard]] KvCfStorageStats GetKvCfStats() const noexcept;

  // Atomically commits `batch` across one or more column families with WAL
  // enabled and configurable fsync durability (`sync_wal`).
  [[nodiscard]] Status WriteBatch(StorageWriteBatch* batch, bool sync_wal);

  // Durably flushes and fsyncs all previously written WAL records without
  // blocking concurrent non-sync `WriteBatch(..., false)` appends. Used by
  // Stage 2 of the pipelined group-commit engine to coalesce WAL fsyncs
  // across overlapping commit batches.
  [[nodiscard]] Status SyncWAL();

  // --- Native RocksDB UDT Read & Scan APIs (`cf_data` / `cf_index` / `cf_meta`) ---

  // Point-reads `logical_key` at MVCC snapshot `read_ts` directly via
  // `DB::Get` (zero iterator allocation, probing Whole-Key Full Bloom Filters),
  // applying cache hints from `read_opts`. Returns `true` if a live version
  // exists at `<= read_ts` (writing its bytes to `*value_out` when non-null
  // and its decoded commit timestamp to `*commit_ts_out` when non-null), or
  // `false` if absent/deleted.
  [[nodiscard]] Result<bool> GetAtTimestamp(
      std::string_view logical_key, uint64_t read_ts, std::string* value_out,
      uint64_t* commit_ts_out = nullptr,
      ScanReadOptions read_opts = kOltpScanReadOptions) const;

  // Batched point-read of `sorted_keys` (caller MUST pass keys in ascending
  // byte order) at MVCC snapshot `read_ts` via native `DB::MultiGet`
  // (`sorted_input = true`), partitioning seamlessly across UDT column
  // families when mixed and applying cache hints from `read_opts`.
  //
  // Output pointers are all optional (pass `nullptr` to skip unused work, e.g.
  // `values_out = nullptr` during commit-time conflict validation avoids
  // copying row payloads). Non-null outputs are resized to `sorted_keys.size()`
  // and aligned 1-to-1 with `sorted_keys`.
  [[nodiscard]] Status MultiGetAtTimestamp(
      std::span<const std::string_view> sorted_keys, uint64_t read_ts,
      std::vector<std::optional<std::string>>* values_out,
      std::vector<uint64_t>* commit_ts_out = nullptr,
      std::vector<bool>* found_out = nullptr,
      ScanReadOptions read_opts = kOltpScanReadOptions) const;

  // Probes whether `logical_key` received ANY committed write (`Put` or
  // `Delete`) whose UDT timestamp falls within the closed interval
  // `[start_ts, end_ts]` using a bounded single-key UDT iterator
  // (`iter_start_ts` + `timestamp`). Used to detect post-snapshot
  // insert-then-delete or delete sequences in `GetLatestCommittedRow` and
  // commit-time conflict validation.
  [[nodiscard]] Result<bool> HasPutInTimestampRange(
      std::string_view logical_key, uint64_t start_ts, uint64_t end_ts) const;

  // Batched variant of `HasPutInTimestampRange` over ascending `sorted_keys`.
  // Partitions `sorted_keys` into contiguous same-CF runs (`cf_data` ->
  // `cf_index` -> `cf_meta`), opening at most ONE `rocksdb::Iterator` per CF
  // run with `iter_start_ts = max(min_start_ts_in_run, FullHistoryTsLow())`
  // and `timestamp = end_ts`, seeking each key in ascending order, and setting
  // `(*has_put_out)[i] = true` iff an entry matching `sorted_keys[i]` has
  // decoded UDT timestamp `>= start_ts_per_key[i]` (and `<= end_ts`).
  [[nodiscard]] Status BatchHasPutInTimestampRange(
      std::span<const std::string_view> sorted_keys,
      std::span<const uint64_t> start_ts_per_key, uint64_t end_ts,
      std::vector<bool>* has_put_out) const;

  // Streams committed `cf_data` writes (puts and UDT deletion tombstones) in
  // `[start_key, end_key)` with commit timestamp in `[min_ts, max_ts]`,
  // invoking `cb` strictly on the FIRST (newest) version per distinct
  // `logical_key`. Used by Zero-WAL columnar replica recovery and tail catch-up.
  [[nodiscard]] Status ForEachRawDataDeltaInRange(
      std::string_view start_key, std::string_view end_key, uint64_t min_ts,
      uint64_t max_ts,
      const std::function<Status(std::string_view logical_key,
                                 uint64_t commit_ts, bool is_delete,
                                 std::string_view value)>& cb) const override;

  // Opens a RocksDB-free `StorageIterator` over the UDT CF owning
  // `cf_key_hint`, scoped to MVCC snapshot `read_ts` and logical key bounds
  // `[start_key, end_key)` (empty `start_key`/`end_key` denotes unbounded end),
  // applying HTAP cache/readahead hints from `scan_opts` and prefix-bloom vs
  // total-order seek selection for `direction`.
  [[nodiscard]] std::unique_ptr<StorageIterator> NewStorageIterator(
      std::string_view cf_key_hint, uint64_t read_ts,
      std::string_view start_key, std::string_view end_key,
      ScanReadOptions scan_opts = kOltpScanReadOptions,
      ScanDirection direction = ScanDirection::FORWARD) const override;

  // Inspects `cf_data` SST metadata to collect up to `max_splits - 1` sorted,
  // deduplicated **interior** logical split keys strictly inside table
  // `table_id`'s `(global_min_key, global_max_key)` span for parallel range
  // morsels. Returns empty when the table spans at most a single SST.
  [[nodiscard]] std::vector<std::string> CollectTableSplitKeys(
      uint32_t table_id, size_t max_splits) const override;

  // Inspects the UDT CF owning `start_key` (falling back to `end_key`) SST
  // metadata to collect up to `max_splits - 1` sorted, deduplicated
  // **interior** logical split keys strictly inside `(start_key, end_key)`
  // (empty `end_key` denotes `+infinity`).
  [[nodiscard]] std::vector<std::string> CollectRangeSplitKeys(
      std::string_view start_key, std::string_view end_key,
      size_t max_splits) const override;

  // Estimates total storage bytes (SST files + unflushed MemTables) strictly
  // scoped to each UDT logical key range via `DB::GetApproximateSizes`.
  [[nodiscard]] uint64_t EstimateRangesApproximateBytes(
      std::span<const std::pair<std::string, std::string>> ranges,
      bool inclusive_end = false) const override;

  [[nodiscard]] uint64_t EstimateRangesApproximateBytes(
      std::span<const KeyRangeSpec> ranges) const override;

  // Plans table-scoped exact or byte-weighted random SST/MemTable sample ranges
  // for `StatsAnalyzer::ScanAndSampleTable`.
  [[nodiscard]] TableSamplePlan PlanTableSampleRanges(
      uint32_t storage_id, size_t target_buckets,
      uint64_t min_bytes_for_sampling) const override;

  // --- Out-of-Line TOAST Blob Storage (`cf_blob`, `0x04` prefix) -----------

  [[nodiscard]] Result<uint64_t> AllocateBlobId() override;

  [[nodiscard]] Result<std::optional<std::string>> GetBlobAtTimestamp(
      std::string_view blob_key, uint64_t read_ts,
      ScanReadOptions scan_opts = kOltpScanReadOptions) const override;

  [[nodiscard]] Result<std::vector<std::optional<std::string>>>
  MultiGetBlobsAtTimestamp(
      std::span<const std::string_view> blob_keys, uint64_t read_ts,
      ScanReadOptions scan_opts = kOltpScanReadOptions) const override;

  // Encodes the `cf_sys` MVCC-deferred blob reclamation key
  // `"blob_gc:" || retire_ts (8B BE) || blob_key (17B)` written atomically
  // whenever `StorageWriteBatch::DeleteUdt` retires a `0x04` blob key.
  [[nodiscard]] static std::string EncodeBlobGcKey(uint64_t retire_ts,
                                                   std::string_view blob_key);

  // Returns true in O(1) iff at least one retired blob marker in `cf_sys` has
  // `retire_ts <= safe_gc_ts` and is ready for physical deletion from `cf_blob`.
  [[nodiscard]] bool HasReclaimableRetiredBlobs(uint64_t safe_gc_ts) const;

  // Physically deletes every retired `cf_blob` key whose atomic `cf_sys`
  // marker has `retire_ts <= safe_gc_ts` (strictly safe because all active
  // snapshots have `read_ts >= safe_gc_ts` and see newer row versions).
  [[nodiscard]] Result<size_t> ReclaimRetiredBlobs(uint64_t safe_gc_ts);

 private:
  // Batched internal helper populating per-range approximate byte sizes
  // (SST files + MemTables) aligned 1-to-1 with `ranges`.
  void EstimateRangesApproximateBytesPerRange(
      std::span<const KeyRangeSpec> ranges,
      std::vector<uint64_t>* out_sizes) const;
  friend class StorageWriteBatch;
  friend class RocksEngineTestAccess;

  struct Impl;

  RocksEngine(std::string data_dir, std::unique_ptr<Impl> impl,
              uint64_t initial_ts_low) noexcept;

  std::string data_dir_;
  std::unique_ptr<Impl> impl_;

  // Monotonic DDL/deferred-drop range-delete notification counter and native
  // RocksDB UDT `full_history_ts_low` coordination state. Per-CF applied
  // watermarks (`data_ts_low_`, `index_ts_low_`, `meta_ts_low_`, guarded by
  // `ts_low_mu_`) preserve monotonicity across partial-failure retries.
  std::atomic<uint64_t> ddl_delete_gen_{0};
  std::atomic<uint64_t> last_ts_low_{0};
  std::atomic<uint64_t> manual_full_compactions_{0};
  std::atomic<uint64_t> targeted_range_compactions_{0};
  mutable std::atomic<uint64_t> cache_bypass_get_calls_{0};
  mutable std::atomic<uint64_t> cache_bypass_multiget_calls_{0};
  mutable std::atomic<uint64_t> cache_bypass_iterator_calls_{0};
  mutable std::atomic<uint64_t> total_get_at_ts_calls_{0};
  uint64_t data_ts_low_ = 0;
  uint64_t index_ts_low_ = 0;
  uint64_t meta_ts_low_ = 0;
  std::mutex ts_low_mu_;
  std::mutex compact_mu_;
};

}  // namespace rocksql
