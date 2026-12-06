#pragma once

// =============================================================================
// storage/storage_access.hpp — Storage-Format-Agnostic Access Facade
// =============================================================================
//
// Decouples upper engine layers (`execution/`, `planner/`, `optimizer/`,
// `server/`) from concrete RocksDB types (`RocksEngine`, `<rocksdb/...>`).
//
// Design Intent (HTAP Dual-Format Extensibility):
//   - Upper layers query SST/partition split keys, storage format metadata,
//     and range-deletion notifications strictly through `StorageAccess*`
//     without importing `<rocksdb/...>`.
//   - `RocksEngine` implements `StorageAccess` directly (`StorageFormat::ROW_ROCKSDB`),
//     while future columnar/PAX replicas can implement the same narrow facade
//     without touching scan coordinators or query planners.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers (zero `<rocksdb/...>`).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rocksql {

// Identifies the physical storage representation backing a `StorageAccess`
// instance (reserved for future HTAP columnar/PAX engines alongside RocksDB).
enum class StorageFormat : uint8_t {
  ROW_ROCKSDB = 0,
};

// Narrow, RocksDB-free interface exposing storage-level metadata and parallel
// split-key discovery to upper layers (`execution/`, `server/`, `optimizer/`).
class StorageAccess {
 public:
  virtual ~StorageAccess();

  [[nodiscard]] virtual StorageFormat format() const noexcept = 0;

  // Returns the root filesystem directory backing this storage engine.
  [[nodiscard]] virtual const std::string& data_dir() const noexcept = 0;

  // Inspects underlying storage metadata (e.g. RocksDB SST boundaries) to
  // collect up to `max_splits - 1` sorted, deduplicated **interior** logical
  // split keys strictly inside table `table_id`'s key span for parallel range
  // morsels. Returns empty when the table spans at most a single file/memtable.
  [[nodiscard]] virtual std::vector<std::string> CollectTableSplitKeys(
      uint32_t table_id, size_t max_splits) const = 0;

  // Inspects underlying storage metadata to collect up to `max_splits - 1`
  // sorted, deduplicated **interior** logical split keys strictly inside
  // `(start_key, end_key)` (empty `end_key` denotes `+infinity`).
  [[nodiscard]] virtual std::vector<std::string> CollectRangeSplitKeys(
      std::string_view start_key, std::string_view end_key,
      size_t max_splits) const = 0;

  // Signals that DDL committed range-delete tombstones so background GC wakes
  // on its next tick to reclaim dropped key ranges.
  virtual void NotifyDataRangeDeleted() noexcept = 0;
};

}  // namespace rocksql
