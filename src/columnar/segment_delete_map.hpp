#pragma once

// =============================================================================
// columnar/segment_delete_map.hpp — Timestamped Per-Segment MVCC Delete Map
// =============================================================================
//
// Maintains timestamped row deletions (`global_row_id -> delete_ts`) for a
// single immutable `.pax` segment alongside a lazily constructed primary-key
// hash lookup index (`pk_hash -> vector<global_row_id>`) so live `UPDATE` and
// `DELETE` events from `ChangeStream` locate superseded physical rows in O(1)
// amortized time without rewriting `.pax` segments.
//
// MVCC Visibility Rule:
//   A physical row `r` with creation timestamp `commit_ts` is visible at
//   snapshot `read_ts` iff:
//     commit_ts <= read_ts && (r not in del_map || del_map[r] > read_ts)
//
// Binary `.del` Persistence Layout:
//   [magic "RSDL" (4B) | version (u16 LE = 1) | flags (u16 LE = 0) |
//    count (u32 LE) | (row_id: u32 LE, delete_ts: u64 LE) * count |
//    xxh3 (u64 LE)]
//   Persisted atomically via `.tmp -> fsync -> rename -> parent dir fsync`.
//
// Concurrency & Memory Accounting:
//   - Concurrent scan readers acquire `std::shared_lock<std::shared_mutex>`
//     (once per 4K Mini-Block via `FilterVisibleMiniBlockRows` or per probe via
//     `IsRowVisible`).
//   - Lazy PK hash index construction scans `kSystemPkColId` strictly outside
//     `mu_` (serialized by `pk_index_build_mu_`) so active readers are never
//     blocked across disk I/O.
//   - All map and PK-index heap footprints are tracked against
//     `RootMemoryPool` under `MemoryPoolKind::COLUMNAR_CACHE` and released back
//     to `0` on destruction.
// =============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "columnar/pax_segment_reader.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "common/base/status.hpp"
#include "runtime/vector/vector.hpp"

namespace rocksql {

inline constexpr std::array<char, 4> kDeleteMapMagic = {'R', 'S', 'D', 'L'};
inline constexpr uint16_t kDeleteMapFormatVersion = 1;
inline constexpr size_t kDeleteMapHeaderBytes = 12;
inline constexpr size_t kDeleteMapEntryBytes = 12;
inline constexpr size_t kDeleteMapTrailerBytes = 8;

class SegmentDeleteMap {
 public:
  explicit SegmentDeleteMap(RootMemoryPool* memory_pool = nullptr) noexcept;
  ~SegmentDeleteMap() noexcept;

  SegmentDeleteMap(const SegmentDeleteMap&) = delete;
  SegmentDeleteMap& operator=(const SegmentDeleteMap&) = delete;
  SegmentDeleteMap(SegmentDeleteMap&&) = delete;
  SegmentDeleteMap& operator=(SegmentDeleteMap&&) = delete;

  // Loads and validates a binary `.del` file from `file_path`, verifying its
  // `"RSDL"` header, format version, exact record byte length, and trailing
  // `XXH3-64` checksum.
  [[nodiscard]] static Result<std::unique_ptr<SegmentDeleteMap>> Load(
      const std::string& file_path, RootMemoryPool* memory_pool = nullptr);

  // Atomically persists all `(global_row_id, delete_ts)` entries to `file_path`
  // via `.tmp -> fsync -> rename -> parent dir fsync`. Entries are written in
  // sorted `global_row_id` order for deterministic output.
  [[nodiscard]] Status SaveAtomic(const std::string& file_path) const;

  // Records a timestamped deletion for segment-local `global_row_id`.
  //
  // Monotonic Write-Once Invariant:
  //   A physical row in an immutable `.pax` segment can only be logically
  //   deleted once; if `global_row_id` already carries a smaller or equal
  //   `delete_ts`, the existing earlier timestamp is preserved. Returns `true`
  //   iff the map was newly modified.
  bool MarkRowDeleted(uint32_t global_row_id, uint64_t delete_ts);

  // Locates every physical row in `reader` whose exact `_pk_bytes` equals
  // `pk_bytes` and whose `_commit_ts < delete_ts`, recording `delete_ts` in
  // this delete map. Lazily builds the in-memory PK hash lookup index on the
  // first call for this segment.
  //
  // Returns the number of newly marked (or tightened) rows in this segment.
  [[nodiscard]] Result<size_t> MarkPkDeleted(const PaxSegmentReader& reader,
                                             std::string_view pk_bytes,
                                             uint64_t delete_ts);

  // Evaluates exact MVCC visibility for segment-local `global_row_id` with
  // creation timestamp `commit_ts` at snapshot `read_ts`:
  //   `commit_ts <= read_ts && (not in del_map || del_map[r] > read_ts)`
  [[nodiscard]] bool IsRowVisible(uint32_t global_row_id, uint64_t commit_ts,
                                  uint64_t read_ts) const noexcept;

  // Acquires a single shared lock over a Mini-Block `[base_row_id, base_row_id
  // + row_count)` and appends every MVCC-visible Mini-Block row offset `r in
  // [0, row_count)` to `out_sel->indices`, setting `*out_count`.
  //
  // When `commit_ts == nullptr`, all rows in the Mini-Block are already proven
  // `commit_ts <= read_ts` (e.g., `reader.Footer().max_commit_ts <= read_ts`),
  // skipping per-row creation timestamp comparisons. When `deleted_count_ == 0`
  // and `commit_ts == nullptr`, returns identity (`out_sel->indices.clear()`
  // and `*out_count = row_count`).
  void FilterVisibleMiniBlockRows(uint64_t base_row_id, uint32_t row_count,
                                  const uint64_t* commit_ts, uint64_t read_ts,
                                  SelectionVector* out_sel,
                                  uint32_t* out_count) const;

  // Returns the deletion timestamp for `global_row_id`, or `std::nullopt` if
  // the row has never been marked deleted.
  [[nodiscard]] std::optional<uint64_t> FindDeleteTs(
      uint32_t global_row_id) const noexcept;

  // Returns the total number of marked-deleted rows in this segment.
  [[nodiscard]] size_t DeletedRowCount() const noexcept {
    return deleted_count_.load(std::memory_order_acquire);
  }

  // Returns true iff no rows are marked deleted in this segment.
  [[nodiscard]] bool Empty() const noexcept { return DeletedRowCount() == 0; }

  // Counts rows whose `delete_ts <= watermark_ts` (eligible for physical purge
  // during background compaction).
  [[nodiscard]] size_t CountDeletedAtOrBefore(uint64_t watermark_ts) const;

  // Tracks whether in-memory mutations have not yet been persisted via
  // `SaveAtomic()`.
  [[nodiscard]] bool IsDirty() const noexcept {
    return dirty_.load(std::memory_order_acquire);
  }
  void ClearDirty() noexcept { dirty_.store(false, std::memory_order_release); }

  // Returns true iff the lazy PK hash index has already been built.
  [[nodiscard]] bool HasPkIndex() const noexcept {
    return pk_index_built_.load(std::memory_order_acquire);
  }

  // Returns a point-in-time snapshot of all `(global_row_id, delete_ts)` pairs.
  [[nodiscard]] std::vector<std::pair<uint32_t, uint64_t>> SnapshotEntries()
      const;

 private:
  [[nodiscard]] Status EnsurePkIndexBuilt(const PaxSegmentReader& reader);
  [[nodiscard]] static bool LocateRowInReader(const PaxSegmentReader& reader,
                                              uint32_t global_row_id,
                                              uint32_t* rg_idx_out,
                                              uint32_t* mb_idx_out,
                                              uint32_t* row_in_mb_out) noexcept;
  [[nodiscard]] uint64_t EstimateTrackedBytesLocked() const noexcept;
  void SyncTrackedMemoryLocked() noexcept;
  void ReleaseTrackedMemory() noexcept;

  RootMemoryPool* memory_pool_ = nullptr;

  // Guards `row_id_to_delete_ts_` and `pk_hash_to_row_ids_`. Never held across
  // disk I/O (`EnsurePkIndexBuilt` builds a local index before swapping under
  // `mu_`).
  mutable std::shared_mutex mu_;
  ankerl::unordered_dense::map<uint32_t, uint64_t> row_id_to_delete_ts_;
  ankerl::unordered_dense::map<uint64_t, std::vector<uint32_t>>
      pk_hash_to_row_ids_;
  uint64_t pk_index_vector_entries_ = 0;
  uint64_t tracked_bytes_ = 0;

  // Serializes one-time lazy PK hash index construction strictly outside `mu_`.
  mutable std::mutex pk_index_build_mu_;
  std::atomic<bool> pk_index_built_{false};

  std::atomic<size_t> deleted_count_{0};
  std::atomic<bool> dirty_{false};
};

}  // namespace rocksql
