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
//   Depends ONLY on C++ standard library headers and `common/base/status.hpp`
//   (zero `<rocksdb/...>`).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "storage/scan_options.hpp"

namespace rocksql {

// Identifies the physical storage representation backing a `StorageAccess`
// instance or `TableCatalogEntry` (enabling dual-format HTAP cost modeling and
// future columnar/PAX storage engines alongside RocksDB).
enum class StorageFormat : uint8_t {
  ROW_ROCKSDB = 0,
  COLUMNAR_PAX = 1,
};

// RocksDB-free snapshot range iterator abstraction backing `TxnIterator` and
// `Transaction::ForEachPrefixIncludingLatest` so upper layers (`txn/`,
// `execution/`) never depend on `<rocksdb/iterator.h>` or `<rocksdb/slice.h>`.
//
// Visibility Contract:
//   Implementations configured with an MVCC read timestamp `read_ts` yield
//   strictly the newest live committed version (`commit_ts <= read_ts`) for
//   each distinct logical key in sorted byte order (suppressing newer versions
//   and deletion tombstones natively in both forward and backward directions).
class StorageIterator {
 public:
  virtual ~StorageIterator();

  // True iff positioned on a valid live entry and no storage error occurred.
  [[nodiscard]] virtual bool Valid() const noexcept = 0;

  // Positions at the first entry with logical key >= `key`.
  virtual void Seek(std::string_view key) = 0;

  // Positions at the last entry with logical key <= `key`.
  virtual void SeekForPrev(std::string_view key) = 0;

  // Positions at the first / last entry within the iterator's configured bounds.
  virtual void SeekToFirst() = 0;
  virtual void SeekToLast() = 0;

  // Advances one live logical key forward or backward.
  virtual void Next() = 0;
  virtual void Prev() = 0;

  // Zero-copy views of the current logical key and encoded value payload.
  // Precondition: `Valid()` is true. Views remain valid until the next seek,
  // `Next()`, `Prev()`, or iterator destruction.
  [[nodiscard]] virtual std::string_view Key() const noexcept = 0;
  [[nodiscard]] virtual std::string_view Value() const noexcept = 0;

  // Returns the MVCC commit timestamp of the current entry (decoded from
  // RocksDB's User-Defined Timestamp metadata).
  [[nodiscard]] virtual uint64_t Timestamp() const noexcept = 0;

  // Returns any underlying storage I/O or decoding error.
  [[nodiscard]] virtual Status status() const = 0;
};

// Result of planning table-scoped scan ranges for `ANALYZE` statistics
// collection (`StorageAccess::PlanTableSampleRanges`).
struct TableSamplePlan {
  // False => exact full-table scan over a single range `[prefix, prefix_end)`.
  // True  => bounded random-range sampling across disjoint ascending buckets.
  bool is_sampled = false;
  uint64_t estimated_total_bytes = 0;
  uint64_t estimated_total_entries = 0;
  double estimated_sampling_fraction = 1.0;

  // Disjoint, strictly ascending half-open `[start, end)` logical key ranges.
  std::vector<std::pair<std::string, std::string>> ranges;
};

// Describes one logical key interval for approximate storage-size estimation
// (`StorageAccess::EstimateRangesApproximateBytes`), supporting both half-open
// `[start, end)` (`inclusive_end = false`) and closed `[start, end]`
// (`inclusive_end = true`) ranges on UDT storage.
struct KeyRangeSpec {
  std::string start;
  std::string end;
  bool inclusive_end = false;
};

// Narrow, RocksDB-free interface exposing storage-level metadata and parallel
// split-key discovery to upper layers (`execution/`, `server/`, `optimizer/`).
class StorageAccess {
 public:
  virtual ~StorageAccess();

  [[nodiscard]] virtual StorageFormat format() const noexcept = 0;

  // Returns the root filesystem directory backing this storage engine.
  [[nodiscard]] virtual const std::string& data_dir() const noexcept = 0;

  // Returns the highest `full_history_ts_low` watermark durably applied across
  // all UDT column families. Used by Zero-WAL columnar recovery to verify
  // whether incremental delta replay `(applied_ts, recovered_ts]` is still
  // retained in storage history.
  [[nodiscard]] virtual uint64_t FullHistoryTsLow() const noexcept = 0;

  // Opens a RocksDB-free `StorageIterator` over the UDT column family owning
  // `cf_key_hint`, scoped to MVCC snapshot `read_ts` and logical key bounds
  // `[start_key, end_key)` (empty `start_key`/`end_key` denotes unbounded).
  [[nodiscard]] virtual std::unique_ptr<StorageIterator> NewStorageIterator(
      std::string_view cf_key_hint, uint64_t read_ts,
      std::string_view start_key, std::string_view end_key,
      ScanReadOptions scan_opts = kOltpScanReadOptions,
      ScanDirection direction = ScanDirection::FORWARD) const = 0;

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

  // Estimates total storage bytes (both SST files and unflushed MemTables)
  // strictly scoped to the supplied logical key ranges. When
  // `inclusive_end == false`, each range is interpreted as half-open
  // `[start, end)`; when `inclusive_end == true`, as closed `[start, end]`.
  [[nodiscard]] virtual uint64_t EstimateRangesApproximateBytes(
      std::span<const std::pair<std::string, std::string>> ranges,
      bool inclusive_end = false) const = 0;

  // Mixed-boundary overload accepting per-range `inclusive_end` flags (used
  // when combining exhausted `[lo, hi)` buckets and early-stopped
  // `[lo, last_scanned_key]` buckets in a single batched storage query).
  [[nodiscard]] virtual uint64_t EstimateRangesApproximateBytes(
      std::span<const KeyRangeSpec> ranges) const = 0;

  // Plans table-scoped scan ranges for `ANALYZE`: returns an exact single-range
  // plan when the table's approximate byte footprint is below
  // `min_bytes_for_sampling`, or up to `target_buckets` byte-weighted disjoint
  // ascending `[lo, hi)` sub-ranges when sampling is triggered.
  [[nodiscard]] virtual TableSamplePlan PlanTableSampleRanges(
      uint32_t storage_id, size_t target_buckets,
      uint64_t min_bytes_for_sampling) const = 0;

  // Streams committed `cf_data` writes (puts and deletion tombstones) whose
  // logical key lies in `[start_key, end_key)` (empty `end_key` denotes
  // unbounded) and whose UDT commit timestamp lies in `[min_ts, max_ts]`.
  //
  // Invokes `cb(logical_key, commit_ts, is_delete, value)` strictly once per
  // distinct `logical_key` for its FIRST (newest) entry in `[min_ts, max_ts]`
  // (skipping older shadowed versions in that window). Returns `Status::Ok()`
  // immediately when `min_ts > max_ts`.
  [[nodiscard]] virtual Status ForEachRawDataDeltaInRange(
      std::string_view start_key, std::string_view end_key, uint64_t min_ts,
      uint64_t max_ts,
      const std::function<Status(std::string_view logical_key,
                                 uint64_t commit_ts, bool is_delete,
                                 std::string_view value)>& cb) const = 0;

  // Signals that DDL committed range-delete tombstones so background GC wakes
  // on its next tick to reclaim dropped key ranges.
  virtual void NotifyDataRangeDeleted() noexcept = 0;

  // --- Out-of-Line TOAST Blob Storage (`cf_blob`, `0x04` prefix) -----------

  // Allocates a globally unique, crash-safe monotonic 64-bit blob ID backed
  // by a durable lease in `cf_sys`.
  [[nodiscard]] virtual Result<uint64_t> AllocateBlobId() = 0;

  // Reads a single `cf_blob` entry visible at MVCC snapshot `read_ts`.
  // Returns `std::nullopt` if absent or tombstoned at `read_ts`.
  [[nodiscard]] virtual Result<std::optional<std::string>> GetBlobAtTimestamp(
      std::string_view blob_key, uint64_t read_ts,
      ScanReadOptions scan_opts = kOltpScanReadOptions) const = 0;

  // Batched `MultiGet` over `cf_blob` at MVCC snapshot `read_ts`.
  // Preserves 1:1 positional correspondence with `blob_keys` while sorting
  // and deduplicating keys internally for native RocksDB `sorted_input=true`.
  [[nodiscard]] virtual Result<std::vector<std::optional<std::string>>>
  MultiGetBlobsAtTimestamp(
      std::span<const std::string_view> blob_keys, uint64_t read_ts,
      ScanReadOptions scan_opts = kOltpScanReadOptions) const = 0;
};

}  // namespace rocksql
