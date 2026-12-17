#pragma once

// =============================================================================
// storage/rocks_engine_test_access.hpp — White-Box Test-Only RocksDB Inspector
// =============================================================================
//
// Exposes internal RocksDB handles (`rocksdb::DB*`, `ColumnFamilyHandle*`,
// `Cache`, `WriteBufferManager`) strictly for white-box storage / MVCC GC unit
// and integration tests under `tests/`.
//
// Production code under `src/` MUST NEVER include this header (enforced by
// `scripts/check_layer_deps.py`), preserving `RocksDB::rocksdb` as `PRIVATE`
// inside `rocksql_storage`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string_view>

#include <rocksdb/advanced_cache.h>
#include <rocksdb/cache.h>
#include <rocksdb/db.h>
#include <rocksdb/write_buffer_manager.h>

#include "common/base/status.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {

// Friend-granted white-box accessor implemented in `storage/rocks_engine.cpp`.
class RocksEngineTestAccess {
 public:
  [[nodiscard]] static rocksdb::DB* Db(const RocksEngine* engine) noexcept;

  [[nodiscard]] static rocksdb::ColumnFamilyHandle* CfMeta(
      const RocksEngine* engine) noexcept;

  [[nodiscard]] static rocksdb::ColumnFamilyHandle* CfData(
      const RocksEngine* engine) noexcept;

  [[nodiscard]] static rocksdb::ColumnFamilyHandle* CfIndex(
      const RocksEngine* engine) noexcept;

  [[nodiscard]] static rocksdb::ColumnFamilyHandle* CfSys(
      const RocksEngine* engine) noexcept;

  [[nodiscard]] static rocksdb::ColumnFamilyHandle* CfBlob(
      const RocksEngine* engine) noexcept;

  [[nodiscard]] static std::shared_ptr<rocksdb::Cache> BlockCache(
      const RocksEngine* engine) noexcept;

  [[nodiscard]] static std::shared_ptr<rocksdb::WriteBufferManager>
  WriteBufferManager(const RocksEngine* engine) noexcept;

  [[nodiscard]] static uint64_t BypassCacheGetCalls(
      const RocksEngine* engine) noexcept;

  [[nodiscard]] static uint64_t BypassCacheMultiGetCalls(
      const RocksEngine* engine) noexcept;

  [[nodiscard]] static uint64_t BypassCacheIteratorCalls(
      const RocksEngine* engine) noexcept;

  [[nodiscard]] static uint64_t GetAtTimestampCalls(
      const RocksEngine* engine) noexcept;

  // Advances `full_history_ts_low` on a single UDT column family (`"cf_data"`,
  // `"cf_index"`, or `"cf_meta"`), leaving the other two CFs untouched so
  // crash-recovery tests can simulate a `SIGKILL` midway through
  // `RocksEngine::AdvanceFullHistoryTsLow()`.
  [[nodiscard]] static Status IncreaseSingleCfFullHistoryTsLow(
      RocksEngine* engine, std::string_view cf_name, uint64_t ts_low);

  // Queries RocksDB's exact MANIFEST-persisted `full_history_ts_low` for a
  // single UDT column family (`"cf_data"`, `"cf_index"`, or `"cf_meta"`).
  [[nodiscard]] static Result<uint64_t> GetSingleCfFullHistoryTsLow(
      const RocksEngine* engine, std::string_view cf_name);
};

}  // namespace rocksql
