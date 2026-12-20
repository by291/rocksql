#pragma once

// =============================================================================
// columnar/pax_segment_reader.hpp — Thread-Safe Immutable PAX Segment Reader
// =============================================================================
//
// Opens an immutable `.pax` segment file, validates its `"RSPX"` header,
// 16-byte trailer, `footer_xxh3` integrity checksum, and Mini-Block bounds,
// and exposes lock-free concurrent `pread`-based Mini-Block decoding directly
// into RockSQL `Vector`s with:
//   - RowGroup ZoneMap + RuntimeFilter pruning (`CanPruneRowGroup`)
//   - O(1) Mini-Block Late Materialization (`optional_sel` + `sel_count`,
//     issuing zero disk reads when `sel_count == 0`)
//   - O(1) `ADD COLUMN` schema evolution synthesis (`missing_default` / NULL
//     when a `col_id` is absent from an older segment)
//   - Exact `XXH3-64` checksum verification on every Mini-Block read
//   - `RootMemoryPool` `COLUMNAR_CACHE` accounting returning cleanly to `0`
//     on `Close()` or destruction.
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

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "columnar/pax_format.hpp"
#include "columnar/pax_pk_bloom.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/scan_predicate.hpp"

namespace rocksql {

struct PaxDecodeScratch;

// Segment-wide raw MemComparable primary-key range derived from every
// RowGroup's `kSystemPkColId` ZoneMap in the `.pax` footer.
struct PaxPkRangeBounds {
  std::string_view min_pk;
  std::string_view max_pk;
};

// Result of probing one immutable `.pax` segment for a single raw primary key
// (`kSystemPkColId`) at MVCC snapshot `read_ts`.
struct PaxPkLookupMatch {
  bool found = false;
  uint32_t row_group_idx = 0;
  uint32_t mini_block_idx = 0;
  uint32_t row_in_mini_block = 0;
  uint64_t commit_ts = 0;
  std::vector<Value> values;
};

class PaxSegmentReader {
 public:
  // Opens and validates an immutable `.pax` file on disk.
  [[nodiscard]] static Result<std::unique_ptr<PaxSegmentReader>> Open(
      std::string file_path, RootMemoryPool* memory_pool = nullptr);

  ~PaxSegmentReader() noexcept;

  PaxSegmentReader(const PaxSegmentReader&) = delete;
  PaxSegmentReader& operator=(const PaxSegmentReader&) = delete;
  PaxSegmentReader(PaxSegmentReader&&) = delete;
  PaxSegmentReader& operator=(PaxSegmentReader&&) = delete;

  // Releases file descriptor and `COLUMNAR_CACHE` memory reservation.
  void Close() noexcept;

  [[nodiscard]] const PaxSegmentFooter& Footer() const noexcept {
    return footer_;
  }

  [[nodiscard]] uint32_t RowGroupCount() const noexcept {
    return static_cast<uint32_t>(footer_.row_groups.size());
  }

  [[nodiscard]] const RowGroupMeta& RowGroup(uint32_t rg_idx) const {
    return footer_.row_groups.at(rg_idx);
  }

  [[nodiscard]] uint64_t FileSizeBytes() const noexcept { return file_size_; }

  [[nodiscard]] const std::string& FilePath() const noexcept {
    return file_path_;
  }

  // O(1) column lookup within RowGroup `rg_idx` by immutable `col_id`.
  [[nodiscard]] const ColumnChunkMeta* FindColumn(
      uint32_t rg_idx, uint32_t col_id) const noexcept;

  // Evaluates segment-wide ZoneMap & RuntimeFilter pruning on this opened
  // segment's leading clustering column (`order_by_col_ids[0]`).
  [[nodiscard]] ZoneMapPruneResult CanPruneSegment(
      std::span<const PushedColumnPredicate> pushed_predicates,
      std::span<const PushedRuntimeFilter> pushed_rfs = {},
      const TableCatalogEntry* table = nullptr) const;

  // Evaluates pre-open segment-level pruning directly against a committed or
  // uncommitted `PaxLedgerEntry`'s persisted bounds (`entry.order_by_col_id`,
  // `min_order_key`, `max_order_key`) without touching the `.pax` file on disk.
  // Strictly NULL-safe (never prunes `IS NULL` / `IS NOT NULL`).
  [[nodiscard]] static ZoneMapPruneResult CanPruneSortedSegmentByLedgerBounds(
      const PaxLedgerEntry& entry,
      std::span<const PushedColumnPredicate> pushed_predicates,
      std::span<const PushedRuntimeFilter> pushed_rfs = {});

  // Evaluates RowGroup ZoneMap, RuntimeFilter & spatial ZoneMap pruning for
  // `rg_idx`.
  [[nodiscard]] ZoneMapPruneResult CanPruneRowGroup(
      uint32_t rg_idx, std::span<const PushedColumnPredicate> pushed_predicates,
      std::span<const PushedRuntimeFilter> pushed_rfs = {},
      const TableCatalogEntry* table = nullptr,
      std::span<const PushedSpatialPredicate> pushed_spatial_predicates = {})
      const;

  // Evaluates pre-decode Mini-Block spatial ZoneMap pruning for
  // `(rg_idx, mb_idx)` using strict two-phase parity-then-disjointness checks.
  [[nodiscard]] bool CanPruneMiniBlockSpatial(
      uint32_t rg_idx, uint32_t mb_idx,
      std::span<const PushedSpatialPredicate> pushed_spatial_predicates,
      const TableCatalogEntry* table = nullptr) const;

  // Thread-safe (`pread`-backed) column Mini-Block decode into `out_vec`.
  //
  // Behavior:
  //   - When `optional_sel != nullptr && sel_count == 0`: performs ZERO disk
  //     I/O (`bytes_read_out` unchanged), resets `out_vec` to 0, and returns
  //     `Status::Ok()`.
  //   - When `col_id` is absent from `rg_idx` (historical segment written
  //     prior to O(1) `ADD COLUMN`): performs ZERO disk I/O and materializes
  //     `missing_default` (or SQL NULL when unset) into `out_vec`.
  //   - When `optional_sel == nullptr`: decodes all Mini-Block rows into
  //     `out_vec[0 .. mb_rows - 1]`.
  //   - When `optional_sel != nullptr`: decodes ONLY the `sel_count` selected
  //     Mini-Block rows compactly into `out_vec[0 .. sel_count - 1]`.
  [[nodiscard]] Status DecodeMiniBlockColumn(
      uint32_t rg_idx, uint32_t mb_idx, uint32_t col_id,
      const LogicalType& col_type, Vector* out_vec,
      const SelectionVector* optional_sel = nullptr, uint32_t sel_count = 0,
      const std::optional<Value>& missing_default = std::nullopt,
      uint64_t* bytes_read_out = nullptr,
      PaxDecodeScratch* scratch = nullptr) const;

  // Convenience decoder for system `_commit_ts` (`kSystemCommitTsColId`).
  // When `footer_.uses_ledger_commit_ts == true`, performs ZERO disk I/O and
  // fills `*out_ts` with `ledger_commit_ts` across all Mini-Block rows.
  [[nodiscard]] Status DecodeMiniBlockCommitTs(
      uint32_t rg_idx, uint32_t mb_idx, std::vector<uint64_t>* out_ts,
      uint64_t* bytes_read_out = nullptr, PaxDecodeScratch* scratch = nullptr,
      uint64_t ledger_commit_ts = 0) const;

  // Convenience decoder for system `_pk_bytes` (`kSystemPkColId`) into a
  // `TypeId::BYTEA` `Vector`.
  [[nodiscard]] Status DecodeMiniBlockPkBytes(
      uint32_t rg_idx, uint32_t mb_idx, Vector* out_bytea_vec,
      const SelectionVector* optional_sel = nullptr, uint32_t sel_count = 0,
      uint64_t* bytes_read_out = nullptr,
      PaxDecodeScratch* scratch = nullptr) const;

  // --- Cold-Partition Primary-Key ZoneMap, Lazy Bloom & Point Lookup --------

  // Returns the segment-wide `[min_pk, max_pk]` MemComparable byte range when
  // every non-empty RowGroup has a valid `kSystemPkColId` ZoneMap, or
  // `std::nullopt` if the segment is empty or any RowGroup exceeded the
  // ZoneMap key length cap (`kMaxZoneMapKeyBytes`).
  [[nodiscard]] std::optional<PaxPkRangeBounds> PkRange() const noexcept;

  // Probes this segment for `raw_pk_bytes` visible at `read_ts`:
  //   1. O(1) ledger/footer `commit_ts` and segment `PkRange()` rejection
  //      (without building the Bloom filter).
  //   2. Lazy per-segment Blocked PK Bloom Filter (`COLUMNAR_CACHE`-accounted,
  //      gracefully degrading on memory-pool budget denial).
  //   3. RowGroup `kSystemPkColId` ZoneMap + 4K Mini-Block probe.
  //   4. On match, decodes ONLY `needed_col_indices` for the matching row
  //      (respecting O(1) `ADD COLUMN` `missing_default_value` evolution).
  [[nodiscard]] Result<PaxPkLookupMatch> LookupRowByPk(
      const TableCatalogEntry& table, std::string_view raw_pk_bytes,
      uint64_t read_ts, uint64_t ledger_commit_ts,
      std::span<const uint32_t> needed_col_indices = {},
      PaxDecodeScratch* scratch = nullptr) const;

  // Diagnostic accessors for lazy Blocked PK Bloom Filter state.
  [[nodiscard]] bool HasPkBloom() const noexcept {
    return pk_bloom_built_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool PkBloomBudgetDenied() const noexcept {
    return pk_bloom_budget_denied_.load(std::memory_order_acquire);
  }
  [[nodiscard]] uint64_t PkBloomMemoryBytes() const noexcept {
    return tracked_bloom_bytes_.load(std::memory_order_acquire);
  }

 private:
  PaxSegmentReader(std::string file_path, int fd, uint64_t file_size,
                   PaxSegmentFooter footer, RootMemoryPool* memory_pool);

  void EnsurePkBloomBuilt() const;

  [[nodiscard]] Status PreadExact(uint64_t offset, void* dst, size_t len) const;
  [[nodiscard]] uint64_t EstimateMetadataBytes() const noexcept;

  std::string file_path_;
  int fd_ = -1;
  uint64_t file_size_ = 0;
  PaxSegmentFooter footer_;
  std::vector<ankerl::unordered_dense::map<uint32_t, uint32_t>> rg_col_index_;
  RootMemoryPool* memory_pool_ = nullptr;
  uint64_t tracked_metadata_bytes_ = 0;

  // Segment-wide `kSystemPkColId` ZoneMap bounds precomputed from footer.
  bool has_pk_range_ = false;
  std::string seg_min_pk_;
  std::string seg_max_pk_;

  // Lazily constructed Blocked PK Bloom Filter (built at most once on the
  // first in-range PK probe, strictly accounted under `COLUMNAR_CACHE`).
  mutable std::once_flag pk_bloom_once_;
  mutable std::unique_ptr<PaxPkBloomFilter> pk_bloom_;
  mutable std::atomic<bool> pk_bloom_built_{false};
  mutable std::atomic<bool> pk_bloom_budget_denied_{false};
  mutable std::atomic<uint64_t> tracked_bloom_bytes_{0};
};

}  // namespace rocksql
