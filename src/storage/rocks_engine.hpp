#pragma once

// =============================================================================
// storage/rocks_engine.hpp — RocksDB Column Family Storage Wrapper
// =============================================================================
//
// Manages the single RocksDB database instance backing a RockSQL cluster.
// Data is partitioned across two dedicated Column Families alongside RocksDB's
// required `default` Column Family:
//   - `cf_meta`: Non-MVCC persistent metadata (JSON catalog definitions,
//     table/index/rowid sequence high-water marks, statistics, last_commit_ts).
//   - `cf_data`: MVCC-versioned table rows and secondary index entries, sorted
//     bytewise via `KeyCodec` MemComparable keys.
//
// Lifecycle Invariant (RocksDB Requirement):
//   Every `rocksdb::ColumnFamilyHandle*` returned by `rocksdb::DB::Open` MUST
//   be destroyed via `db->DestroyColumnFamilyHandle(...)` BEFORE destroying
//   the `rocksdb::DB` instance itself. `RocksEngine::~RocksEngine()` enforces
//   this ordering unconditionally.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <rocksdb/cache.h>
#include <rocksdb/db.h>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/write_batch.h>
#include <rocksdb/write_buffer_manager.h>

#include "common/status.hpp"
#include "storage/storage_access.hpp"

namespace rocksql {

struct GcState;

// Tuning options for `RocksEngine::Open`. Zero values select safe HTAP
// defaults (128 MiB shared LRU block cache, 64 MiB independent write-buffer
// budget, and `clamp(hardware_concurrency / 2, 2, 4)` background jobs).
struct RocksEngineOptions {
  uint64_t block_cache_bytes = 0;
  uint64_t write_buffer_bytes = 0;
  uint32_t max_background_jobs = 0;
};

// Owns the RocksDB instance and its `default`, `cf_meta`, and `cf_data` handles.
// Implements `StorageAccess` so upper layers (`execution/`, `server/`) interact
// with storage metadata without depending on `<rocksdb/...>`.
// Non-copyable and non-movable so callers manage ownership via `unique_ptr`.
class RocksEngine final : public StorageAccess {
 public:
  static constexpr const char* kCfMetaName = "cf_meta";
  static constexpr const char* kCfDataName = "cf_data";

  ~RocksEngine() override;

  RocksEngine(const RocksEngine&) = delete;
  RocksEngine& operator=(const RocksEngine&) = delete;
  RocksEngine(RocksEngine&&) = delete;
  RocksEngine& operator=(RocksEngine&&) = delete;

  // Opens an existing RocksDB directory or initializes a fresh one with the
  // `default`, `cf_meta`, and `cf_data` column families.
  [[nodiscard]] static Result<std::unique_ptr<RocksEngine>> Open(
      const std::string& data_dir, const RocksEngineOptions& opts = {});

  [[nodiscard]] StorageFormat format() const noexcept override {
    return StorageFormat::ROW_ROCKSDB;
  }

  [[nodiscard]] rocksdb::DB* db() const noexcept { return db_.get(); }

  // Returns the shared RocksDB LRU block cache attached to all column families
  // (`default`, `cf_meta`, `cf_data`).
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
  // Used by `Database::Open()` and `TxnManager` to place transaction-private
  // temporary spill files under `<data_dir>/tmp` on the same filesystem.
  [[nodiscard]] const std::string& data_dir() const noexcept override {
    return data_dir_;
  }

  [[nodiscard]] rocksdb::ColumnFamilyHandle* cf_meta() const noexcept {
    return cf_meta_;
  }

  [[nodiscard]] rocksdb::ColumnFamilyHandle* cf_data() const noexcept {
    return cf_data_;
  }

  // Returns the lock-free MVCC GC watermark and compaction metrics state
  // shared with `MvccCompactionFilterFactory` and `TxnManager`.
  [[nodiscard]] std::shared_ptr<GcState> gc_state() const noexcept {
    return gc_state_;
  }

  // Signals that a DDL operation wrote `DeleteRange` tombstones directly into
  // `cf_data` (without advancing `TxnManager::global_ts_`) so background GC
  // wakes on its next tick and compacts away the dropped key ranges.
  void NotifyDataRangeDeleted() noexcept override;

  // Runs an exclusive full-range manual compaction over `cf_data`.
  //
  // Configures `exclusive_manual_compaction = true` (draining background
  // compactions and flushing memtables internally under the exclusive gate so
  // no auto-compaction can race between flush and compact),
  // `bottommost_level_compaction = kForceOptimized` (re-filtering existing
  // bottommost SSTs without double-compacting newly created files), and
  // `max_subcompactions = 1` (preserving per-logical-key version ordering).
  // When pass 1 did not observe a full compaction and multiple SSTs remain
  // within `max_compaction_bytes` (e.g., disjoint upper `[k||~new]` and lower
  // `[k||~old]` MVCC SSTs pushed adjacent at bottommost), runs at most one
  // bounded bottommost consolidation pass so dead tombstones can be reclaimed.
  // When `canceled` is non-null and transitions to `true`, RocksDB aborts the
  // in-flight `CompactRange` cooperatively (returning `SqlState::QUERY_CANCELED`)
  // so `~Database()` never stalls behind a background compaction.
  [[nodiscard]] Status CompactData(std::atomic<bool>* canceled = nullptr);

  // Point-reads a metadata entry from `cf_meta`.
  // Returns `std::nullopt` when the key does not exist (NotFound is not an error).
  [[nodiscard]] Result<std::optional<std::string>> GetMeta(
      std::string_view key) const;

  // Atomically commits a WriteBatch across one or both column families with WAL
  // enabled and configurable fsync durability (`sync_wal`).
  [[nodiscard]] Status WriteBatch(rocksdb::WriteBatch* batch, bool sync_wal);

  // Creates a full-order RocksDB iterator over `cf_data` using the caller's
  // ReadOptions (`total_order_seek = true` and `prefix_same_as_start = false`
  // are enforced unconditionally so range and backward scans traverse cleanly
  // across distinct MVCC logical keys even with `cf_data`'s prefix extractor).
  [[nodiscard]] std::unique_ptr<rocksdb::Iterator> NewDataIterator(
      const rocksdb::ReadOptions& opts = {}) const;

  // Creates a prefix-Bloom-accelerated MVCC point-lookup iterator over
  // `cf_data` (`total_order_seek = false`, `prefix_same_as_start = true`,
  // `iterate_upper_bound = nullptr`). Callers MUST seek only full MVCC keys
  // (`EncodeMvccKey(logical_key, ts)` with `size > kMvccTimestampBytes`) and
  // validate `decoded_lk == logical_key`.
  [[nodiscard]] std::unique_ptr<rocksdb::Iterator> NewPointDataIterator(
      const rocksdb::ReadOptions& opts = {}) const;

  // Inspects `cf_data` SST metadata to collect up to `max_splits - 1` sorted,
  // deduplicated **interior** logical split keys strictly inside the table's
  // `(global_min_key, global_max_key)` span for parallel range morsels.
  // Returns an empty vector when the table lives only in MemTable or a single
  // SST (allowing callers to switch cleanly to batched morsel scanning).
  [[nodiscard]] std::vector<std::string> CollectTableSplitKeys(
      uint32_t table_id, size_t max_splits) const override;

  // Inspects `cf_data` SST metadata to collect up to `max_splits - 1` sorted,
  // deduplicated **interior** MVCC logical keys strictly inside
  // `(start_key, end_key)` (where empty `end_key` denotes `+infinity`).
  // Filters strictly inside `(start_key, end_key)` BEFORE downsampling so wide
  // single-range PK (`[0x01]`) AND secondary index (`[0x02]`) scans receive
  // exact split points without clipping bias.
  [[nodiscard]] std::vector<std::string> CollectRangeSplitKeys(
      std::string_view start_key, std::string_view end_key,
      size_t max_splits) const override;

 private:
  RocksEngine(std::string data_dir,
              std::shared_ptr<GcState> gc_state,
              std::shared_ptr<rocksdb::Cache> block_cache,
              std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager,
              std::unique_ptr<rocksdb::DB> db,
              rocksdb::ColumnFamilyHandle* cf_default,
              rocksdb::ColumnFamilyHandle* cf_meta,
              rocksdb::ColumnFamilyHandle* cf_data) noexcept;

  std::string data_dir_;

  // Declared BEFORE `db_` so C++ reverse member destruction destroys `db_`
  // before `gc_state_`, `block_cache_`, and `write_buffer_manager_`.
  std::shared_ptr<GcState> gc_state_;
  std::shared_ptr<rocksdb::Cache> block_cache_;
  std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager_;

  // Declaration order is deliberate as an extra safety net, while ~RocksEngine
  // explicitly destroys all CF handles before resetting `db_`.
  std::unique_ptr<rocksdb::DB> db_;
  rocksdb::ColumnFamilyHandle* cf_default_ = nullptr;
  rocksdb::ColumnFamilyHandle* cf_meta_ = nullptr;
  rocksdb::ColumnFamilyHandle* cf_data_ = nullptr;
};

}  // namespace rocksql
