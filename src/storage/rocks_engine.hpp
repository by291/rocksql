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

#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <rocksdb/db.h>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/write_batch.h>

#include "common/status.hpp"

namespace rocksql {

// Owns the RocksDB instance and its `default`, `cf_meta`, and `cf_data` handles.
// Non-copyable and non-movable so callers manage ownership via `unique_ptr`.
class RocksEngine {
 public:
  static constexpr const char* kCfMetaName = "cf_meta";
  static constexpr const char* kCfDataName = "cf_data";

  ~RocksEngine();

  RocksEngine(const RocksEngine&) = delete;
  RocksEngine& operator=(const RocksEngine&) = delete;
  RocksEngine(RocksEngine&&) = delete;
  RocksEngine& operator=(RocksEngine&&) = delete;

  // Opens an existing RocksDB directory or initializes a fresh one with the
  // `default`, `cf_meta`, and `cf_data` column families.
  [[nodiscard]] static Result<std::unique_ptr<RocksEngine>> Open(
      const std::string& data_dir);

  [[nodiscard]] rocksdb::DB* db() const noexcept { return db_.get(); }

  [[nodiscard]] rocksdb::ColumnFamilyHandle* cf_meta() const noexcept {
    return cf_meta_;
  }

  [[nodiscard]] rocksdb::ColumnFamilyHandle* cf_data() const noexcept {
    return cf_data_;
  }

  // Point-reads a metadata entry from `cf_meta`.
  // Returns `std::nullopt` when the key does not exist (NotFound is not an error).
  [[nodiscard]] Result<std::optional<std::string>> GetMeta(
      std::string_view key) const;

  // Atomically commits a WriteBatch across one or both column families with WAL
  // enabled and configurable fsync durability (`sync_wal`).
  [[nodiscard]] Status WriteBatch(rocksdb::WriteBatch* batch, bool sync_wal);

  // Creates a RocksDB iterator over `cf_data` using the caller's ReadOptions.
  [[nodiscard]] std::unique_ptr<rocksdb::Iterator> NewDataIterator(
      const rocksdb::ReadOptions& opts = {}) const;

 private:
  RocksEngine(std::unique_ptr<rocksdb::DB> db,
              rocksdb::ColumnFamilyHandle* cf_default,
              rocksdb::ColumnFamilyHandle* cf_meta,
              rocksdb::ColumnFamilyHandle* cf_data) noexcept;

  // Declaration order is deliberate as an extra safety net, while ~RocksEngine
  // explicitly destroys all CF handles before resetting `db_`.
  std::unique_ptr<rocksdb::DB> db_;
  rocksdb::ColumnFamilyHandle* cf_default_ = nullptr;
  rocksdb::ColumnFamilyHandle* cf_meta_ = nullptr;
  rocksdb::ColumnFamilyHandle* cf_data_ = nullptr;
};

}  // namespace rocksql
