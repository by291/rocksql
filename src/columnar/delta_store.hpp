#pragma once

// =============================================================================
// columnar/delta_store.hpp — Bounded In-Memory MVCC DeltaStore for Live PAX
//                            Columnar Replicas
// =============================================================================
//
// Buffers recently committed `PUT` and `DELETE` mutations streamed from
// `ChangeStream` prior to flushing into immutable `.pax` segments.
//
// Per-PK MVCC Version Chains:
//   - Each distinct `logical_pk` maintains a vector of `DeltaVersion` records
//     ordered strictly ascending by `commit_ts`.
//   - `BuildSnapshotAt(read_ts)` returns an immutable `DeltaSnapshot`:
//       * `override_pks`: every `logical_pk` having ANY entry with
//         `commit_ts <= read_ts` (suppressing older `.pax` physical rows even
//         before `.del` persistence).
//       * `visible_rows`: live rows whose newest version `<= read_ts` has
//         `!is_delete`.
//   - Raw row payloads (`raw_row_payload`) preserve their original `RowCodec`
//     2-byte `schema_version` header so mixed pre-/post-`ADD COLUMN` /
//     `DROP COLUMN` payloads decode cleanly via evolution-aware
//     `DecodeTableRow` / `DecodeFullTableRow` against
//     `TableCatalogEntry::schema_history` during both live scans and `.pax`
//     flushes.
//
// Memory Accounting:
//   All key, chain, and payload heap footprints are tracked against
//   `RootMemoryPool` under `MemoryPoolKind::COLUMNAR_CACHE` and released back
//   to `0` on `Clear()` or destruction.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "columnar/pax_format.hpp"
#include "common/base/hash_utils.hpp"
#include "common/base/status.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {

class SegmentDeleteMap;

// Single MVCC mutation version inside a per-PK version chain.
struct DeltaVersion {
  uint64_t commit_ts = 0;
  bool is_delete = false;
  std::string raw_row_payload;
};

// One live row visible at a specific `read_ts` snapshot.
struct DeltaVisibleRow {
  std::string logical_pk;
  uint64_t commit_ts = 0;
  std::string raw_row_payload;
};

// Immutable point-in-time snapshot materialized by `DeltaStore::BuildSnapshotAt`
// for a `ColumnarScanSession` at `read_ts`.
struct DeltaSnapshot {
  // Set of all `logical_pk`s with ANY entry in `DeltaStore` at
  // `commit_ts <= read_ts` (both puts and deletes). Used to suppress older
  // `.pax` versions cleanly during scans.
  ankerl::unordered_dense::set<std::string, TransparentStringHash,
                               std::equal_to<>>
      override_pks;

  // Live non-delete rows whose newest version `<= read_ts` has `!is_delete`.
  std::vector<DeltaVisibleRow> visible_rows;
};

// Full copy of one PK's ascending version chain used during `.pax` flush.
struct DeltaPkChain {
  std::string logical_pk;
  std::vector<DeltaVersion> versions;
};

class DeltaStore {
 public:
  explicit DeltaStore(RootMemoryPool* memory_pool = nullptr) noexcept;
  ~DeltaStore() noexcept;

  DeltaStore(const DeltaStore&) = delete;
  DeltaStore& operator=(const DeltaStore&) = delete;
  DeltaStore(DeltaStore&&) = delete;
  DeltaStore& operator=(DeltaStore&&) = delete;

  // Appends a committed `PUT` mutation into `logical_pk`'s version chain in
  // ascending `commit_ts` order (idempotent if `commit_ts` already exists).
  void AppendPut(std::string_view logical_pk, uint64_t commit_ts,
                 std::string_view raw_row_payload);

  // Appends a committed `DELETE` tombstone into `logical_pk`'s version chain
  // in ascending `commit_ts` order (idempotent if `commit_ts` already exists).
  void AppendDelete(std::string_view logical_pk, uint64_t commit_ts);

  // Discards all buffered chains and releases tracked `COLUMNAR_CACHE` memory
  // back to `0`.
  void Clear() noexcept;

  // Builds an immutable `DeltaSnapshot` visible at MVCC timestamp `read_ts`.
  [[nodiscard]] DeltaSnapshot BuildSnapshotAt(uint64_t read_ts) const;

  // Copies all buffered per-PK version chains (ordered deterministically by
  // `logical_pk`) for flushing into an immutable `.pax` segment.
  [[nodiscard]] std::vector<DeltaPkChain> SnapshotAllChains() const;

  // Flushes all buffered `PUT` versions from this `DeltaStore` into a new
  // immutable `.pax` segment at `pax_path`, decoding each `raw_row_payload`
  // with evolution-aware `DecodeFullTableRow(*table, ...)` against
  // `table->schema_history`.
  //
  // Multi-Version Flush Invariant:
  //   If a PK has multiple versions in this `DeltaStore` (e.g., `PUT@10`,
  //   `PUT@20`, `DELETE@30`), EVERY `PUT` version is written to the new `.pax`
  //   segment and each superseded row is recorded in `*out_del_map` with its
  //   successor's `commit_ts` (e.g., `row(10) -> del_ts=20`, `row(20) ->
  //   del_ts=30`), preserving 100% MVCC visibility for concurrent historical
  //   `REPEATABLE READ` snapshots across the flush boundary!
  //
  // Returns `std::nullopt` when the `DeltaStore` contains zero `PUT` versions
  // (e.g., empty or delete-only tombstones targeting existing `.pax` segments).
  [[nodiscard]] Result<std::optional<PaxSegmentMeta>> FlushToPaxSegment(
      const std::shared_ptr<const TableCatalogEntry>& table,
      uint64_t segment_id, const std::string& pax_path,
      const PaxWriterOptions& writer_opts, RootMemoryPool* memory_pool,
      SegmentDeleteMap* out_del_map,
      const StorageAccess* storage = nullptr) const;

  // Total number of version entries buffered across all PK chains.
  [[nodiscard]] size_t RowCount() const noexcept {
    return row_count_.load(std::memory_order_acquire);
  }

  // Number of distinct primary keys buffered in this `DeltaStore`.
  [[nodiscard]] size_t DistinctPkCount() const noexcept {
    return distinct_pk_count_.load(std::memory_order_acquire);
  }

  // Approximate tracked heap bytes currently held by this `DeltaStore`.
  [[nodiscard]] uint64_t ApproxBytes() const noexcept {
    return approx_bytes_.load(std::memory_order_acquire);
  }

  [[nodiscard]] bool Empty() const noexcept { return RowCount() == 0; }

 private:
  void AppendVersionLocked(std::string_view logical_pk, uint64_t commit_ts,
                           bool is_delete, std::string_view raw_row_payload);
  void SyncTrackedMemoryLocked() noexcept;
  void ReleaseTrackedMemory() noexcept;

  RootMemoryPool* memory_pool_ = nullptr;

  mutable std::shared_mutex mu_;
  ankerl::unordered_dense::map<std::string, std::vector<DeltaVersion>,
                               TransparentStringHash, std::equal_to<>>
      chains_;

  uint64_t estimated_bytes_ = 0;
  uint64_t tracked_bytes_ = 0;

  std::atomic<size_t> row_count_{0};
  std::atomic<size_t> distinct_pk_count_{0};
  std::atomic<uint64_t> approx_bytes_{0};
};

}  // namespace rocksql
