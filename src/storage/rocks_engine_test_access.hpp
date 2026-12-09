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

#include <rocksdb/advanced_cache.h>
#include <rocksdb/cache.h>
#include <rocksdb/db.h>
#include <rocksdb/write_buffer_manager.h>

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
};

}  // namespace rocksql
