#pragma once

// =============================================================================
// storage/rocks_engine.hpp — 4-CF RocksDB User-Defined Timestamp Storage Engine
// =============================================================================
//
// Manages the single RocksDB database instance backing a RockSQL cluster.
// Data is partitioned across four dedicated Column Families alongside RocksDB's
// required `default` Column Family:
//   - `cf_data`  (UDT `BytewiseComparatorWithU64Ts`): MVCC-versioned table rows
//                (`0x01` prefix), 16 KiB data blocks, 10-bit Whole-Key Full
//                Bloom Filter, L0/L1 LZ4 + L2..L6/bottommost ZSTD.
//   - `cf_index` (UDT `BytewiseComparatorWithU64Ts`): MVCC-versioned secondary
//                & unique index entries (`0x02` prefix), 4 KiB data blocks,
//                14-bit Whole-Key Full Bloom Filter, all-level LZ4.
//   - `cf_sys`   (non-UDT, LZ4): System watermarks (`meta:last_commit_ts`).
//   - `cf_meta`  (non-UDT in Wave 1b, LZ4): Persistent JSON catalog schemas,
//                sequences, deferred drop markers, and table statistics.
//
// Lifecycle Invariant (RocksDB Requirement):
//   Every `rocksdb::ColumnFamilyHandle*` returned by `rocksdb::DB::Open` MUST
//   be destroyed via `db->DestroyColumnFamilyHandle(...)` BEFORE destroying
//   the `rocksdb::DB` instance itself. `RocksEngine::~RocksEngine()` enforces
//   this ordering unconditionally.
//
// Layer Boundary Invariant:
//   `src/storage/` has ZERO dependencies on `txn/` or `catalog/`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <rocksdb/cache.h>
#include <rocksdb/db.h>
#include <rocksdb/options.h>
#include <rocksdb/write_batch.h>
#include <rocksdb/write_buffer_manager.h>

#include "common/status.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"

namespace rocksql {

// Tuning options for `RocksEngine::Open`. Zero values select safe HTAP
// defaults (128 MiB shared LRU block cache, 64 MiB independent write-buffer
// budget, and `clamp(hardware_concurrency / 2, 2, 4)` background jobs).
struct RocksEngineOptions {
  uint64_t block_cache_bytes = 0;
  uint64_t write_buffer_bytes = 0;
  uint32_t max_background_jobs = 0;
};

// Owns the RocksDB instance and its `default`, `cf_meta`, `cf_data`,
// `cf_index`, and `cf_sys` handles. Implements `StorageAccess` so upper layers
// (`execution/`, `server/`) interact with storage metadata without depending
// on `<rocksdb/...>`. Non-copyable and non-movable.
class RocksEngine final : public StorageAccess {
 public:
  static constexpr const char* kCfMetaName = "cf_meta";
  static constexpr const char* kCfDataName = "cf_data";
  static constexpr const char* kCfIndexName = "cf_index";
  static constexpr const char* kCfSysName = "cf_sys";

  ~RocksEngine() override;

  RocksEngine(const RocksEngine&) = delete;
  RocksEngine& operator=(const RocksEngine&) = delete;
  RocksEngine(RocksEngine&&) = delete;
  RocksEngine& operator=(RocksEngine&&) = delete;

  // Opens an existing RocksDB directory or initializes a fresh one with the
  // `default`, `cf_meta`, `cf_data`, `cf_index`, and `cf_sys` column families.
  // Recovers and harmonizes `full_history_ts_low` across `cf_data` and
  // `cf_index` from RocksDB MANIFEST metadata.
  [[nodiscard]] static Result<std::unique_ptr<RocksEngine>> Open(
      const std::string& data_dir, const RocksEngineOptions& opts = {});

  [[nodiscard]] StorageFormat format() const noexcept override {
    return StorageFormat::ROW_ROCKSDB;
  }

  [[nodiscard]] rocksdb::DB* db() const noexcept { return db_.get(); }

  // Returns the shared RocksDB LRU block cache attached to all column families.
  [[nodiscard]] std::shared_ptr<rocksdb::Cache> block_cache() const noexcept {
    return block_cache_;
  }

  // Returns the shared RocksDB `WriteBufferManager` bounding memtables across
  // all column families independently of `block_cache_`.
  [[nodiscard]] std::shared_ptr<rocksdb::WriteBufferManager>
  write_buffer_manager() const noexcept {
    return write_buffer_manager_;
  }

  // Returns the filesystem directory passed to `RocksEngine::Open()`.
  [[nodiscard]] const std::string& data_dir() const noexcept override {
    return data_dir_;
  }

  [[nodiscard]] rocksdb::ColumnFamilyHandle* cf_meta() const noexcept {
    return cf_meta_;
  }

  [[nodiscard]] rocksdb::ColumnFamilyHandle* cf_data() const noexcept {
    return cf_data_;
  }

  [[nodiscard]] rocksdb::ColumnFamilyHandle* cf_index() const noexcept {
    return cf_index_;
  }

  [[nodiscard]] rocksdb::ColumnFamilyHandle* cf_sys() const noexcept {
    return cf_sys_;
  }

  // Routes a logical key (or keyspace prefix) to its owning UDT Column Family:
  // `cf_index` iff `key[0] == KeyCodec::kIndexPrefix (0x02)`, else `cf_data`.
  [[nodiscard]] rocksdb::ColumnFamilyHandle* DataCfForKey(
      std::string_view logical_key) const noexcept;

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
  // both UDT column families (`cf_data` and `cf_index`). Recovered on `Open()`.
  [[nodiscard]] uint64_t FullHistoryTsLow() const noexcept {
    return last_ts_low_.load(std::memory_order_acquire);
  }

  // Monotonically raises RocksDB's native `full_history_ts_low` across both
  // `cf_data` and `cf_index` so background and manual compactions physically
  // drop obsolete MVCC versions, point tombstones, and `DeleteRange` tombstones
  // strictly older than `ts_low`. No-op when `ts_low == 0` or
  // `ts_low <= FullHistoryTsLow()`.
  [[nodiscard]] Status AdvanceFullHistoryTsLow(uint64_t ts_low);

  // Runs an exclusive manual compaction over BOTH `cf_data` and `cf_index`
  // with `bottommost_level_compaction = kForceOptimized` and
  // `max_subcompactions = 4`. Serialized by `compact_mu_` and cooperatively
  // abortable via `canceled` (returning `SqlState::QUERY_CANCELED`).
  [[nodiscard]] Status CompactData(std::atomic<bool>* canceled = nullptr);

  // Point-reads a metadata entry from `cf_meta` (`std::nullopt` on NotFound).
  [[nodiscard]] Result<std::optional<std::string>> GetMeta(
      std::string_view key) const;

  // Point-reads a system watermark entry from `cf_sys` (`std::nullopt` on
  // NotFound).
  [[nodiscard]] Result<std::optional<std::string>> GetSys(
      std::string_view key) const;

  // Atomically commits a WriteBatch across one or more column families with WAL
  // enabled and configurable fsync durability (`sync_wal`).
  [[nodiscard]] Status WriteBatch(rocksdb::WriteBatch* batch, bool sync_wal);

  // --- Native RocksDB UDT Read & Scan APIs (`cf_data` / `cf_index`) --------

  // Point-reads `logical_key` at MVCC snapshot `read_ts` directly via
  // `DB::Get` (zero iterator allocation, probing Whole-Key Full Bloom Filters).
  // Returns `true` if a live version exists at `<= read_ts` (writing its bytes
  // to `*value_out` when non-null and its decoded commit timestamp to
  // `*commit_ts_out` when non-null), or `false` if absent/deleted.
  [[nodiscard]] Result<bool> GetAtTimestamp(
      std::string_view logical_key, uint64_t read_ts, std::string* value_out,
      uint64_t* commit_ts_out = nullptr) const;

  // Batched point-read of `sorted_keys` (caller MUST pass keys in ascending
  // byte order) at MVCC snapshot `read_ts` via native `DB::MultiGet`
  // (`sorted_input = true`), partitioning seamlessly across `cf_data` and
  // `cf_index` when mixed.
  //
  // Output pointers are all optional (pass `nullptr` to skip unused work, e.g.
  // `values_out = nullptr` during commit-time conflict validation avoids
  // copying row payloads). Non-null outputs are resized to `sorted_keys.size()`
  // and aligned 1-to-1 with `sorted_keys`.
  [[nodiscard]] Status MultiGetAtTimestamp(
      std::span<const std::string_view> sorted_keys, uint64_t read_ts,
      std::vector<std::optional<std::string>>* values_out,
      std::vector<uint64_t>* commit_ts_out = nullptr,
      std::vector<bool>* found_out = nullptr) const;

  // Probes whether `logical_key` received ANY committed write (`Put` or
  // `Delete`) whose UDT timestamp falls within the closed interval
  // `[start_ts, end_ts]` using a bounded single-key UDT iterator
  // (`iter_start_ts` + `timestamp`). Used to detect post-snapshot
  // insert-then-delete or delete sequences in `GetLatestCommittedRow` and
  // commit-time conflict validation.
  [[nodiscard]] Result<bool> HasPutInTimestampRange(
      std::string_view logical_key, uint64_t start_ts, uint64_t end_ts) const;

  // Opens a RocksDB-free `StorageIterator` over `DataCfForKey(cf_key_hint)`
  // scoped to MVCC snapshot `read_ts` and logical key bounds
  // `[start_key, end_key)` (empty `start_key`/`end_key` denotes unbounded end),
  // applying HTAP cache/readahead hints from `scan_opts`.
  [[nodiscard]] std::unique_ptr<StorageIterator> NewStorageIterator(
      std::string_view cf_key_hint, uint64_t read_ts,
      std::string_view start_key, std::string_view end_key,
      ScanReadOptions scan_opts = kOltpScanReadOptions) const;

  // Inspects `cf_data` SST metadata to collect up to `max_splits - 1` sorted,
  // deduplicated **interior** logical split keys strictly inside table
  // `table_id`'s `(global_min_key, global_max_key)` span for parallel range
  // morsels. Returns empty when the table spans at most a single SST.
  [[nodiscard]] std::vector<std::string> CollectTableSplitKeys(
      uint32_t table_id, size_t max_splits) const override;

  // Inspects `DataCfForKey(start_key)` SST metadata to collect up to
  // `max_splits - 1` sorted, deduplicated **interior** logical split keys
  // strictly inside `(start_key, end_key)` (empty `end_key` denotes `+infinity`).
  [[nodiscard]] std::vector<std::string> CollectRangeSplitKeys(
      std::string_view start_key, std::string_view end_key,
      size_t max_splits) const override;

 private:
  RocksEngine(std::string data_dir,
              std::shared_ptr<rocksdb::Cache> block_cache,
              std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager,
              std::unique_ptr<rocksdb::DB> db,
              rocksdb::ColumnFamilyHandle* cf_default,
              rocksdb::ColumnFamilyHandle* cf_meta,
              rocksdb::ColumnFamilyHandle* cf_data,
              rocksdb::ColumnFamilyHandle* cf_index,
              rocksdb::ColumnFamilyHandle* cf_sys,
              uint64_t initial_ts_low) noexcept;

  std::string data_dir_;

  // Declared BEFORE `db_` so C++ reverse member destruction destroys `db_`
  // before `block_cache_` and `write_buffer_manager_`.
  std::shared_ptr<rocksdb::Cache> block_cache_;
  std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager_;

  // Declaration order is deliberate as an extra safety net, while ~RocksEngine
  // explicitly destroys all CF handles before resetting `db_`.
  std::unique_ptr<rocksdb::DB> db_;
  rocksdb::ColumnFamilyHandle* cf_default_ = nullptr;
  rocksdb::ColumnFamilyHandle* cf_meta_ = nullptr;
  rocksdb::ColumnFamilyHandle* cf_data_ = nullptr;
  rocksdb::ColumnFamilyHandle* cf_index_ = nullptr;
  rocksdb::ColumnFamilyHandle* cf_sys_ = nullptr;

  // Monotonic DDL/deferred-drop range-delete notification counter and native
  // RocksDB UDT `full_history_ts_low` coordination state.
  std::atomic<uint64_t> ddl_delete_gen_{0};
  std::atomic<uint64_t> last_ts_low_{0};
  std::mutex ts_low_mu_;
  std::mutex compact_mu_;
};

}  // namespace rocksql
