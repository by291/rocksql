#pragma once

// =============================================================================
// columnar/pax_segment_writer.hpp — Immutable Native PAX Segment Writer
// =============================================================================
//
// Streams rows (via `AppendRow` or vectorized `AppendBatch`) into buffered
// RowGroups (default 65,536 rows) subdivided into 4,096-row Mini-Blocks,
// writes adaptive-encoded & compressed Mini-Blocks sequentially to disk,
// appends the Protobuf `PaxSegmentFooterPb` + 16-byte `XXH3-64` trailer, and
// atomically publishes the immutable `.pax` segment via `.tmp -> fsync ->
// rename -> dir fsync`.
//
// Memory Accounting:
//   All in-memory RowGroup buffers are accounted against `RootMemoryPool`
//   under `MemoryPoolKind::COLUMNAR_CACHE` and released deterministically on
//   each `FlushRowGroup()`, `Finish()`, `Abort()`, or destruction.
// =============================================================================

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "columnar/pax_format.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {

class PaxSegmentWriter {
 public:
  PaxSegmentWriter(std::shared_ptr<const TableCatalogEntry> table,
                   uint64_t segment_id, std::string output_path,
                   PaxWriterOptions options = {},
                   RootMemoryPool* memory_pool = nullptr);

  ~PaxSegmentWriter() noexcept;

  PaxSegmentWriter(const PaxSegmentWriter&) = delete;
  PaxSegmentWriter& operator=(const PaxSegmentWriter&) = delete;
  PaxSegmentWriter(PaxSegmentWriter&&) = delete;
  PaxSegmentWriter& operator=(PaxSegmentWriter&&) = delete;

  // Creates the staging file and writes the 8-byte `"RSPX"` header.
  [[nodiscard]] Status Open();

  // Appends one row (`pk_bytes` = raw MemComparable `logical_pk`, `commit_ts`,
  // and `values` covering every column in `table->columns`, including `_rowid`
  // on keyless tables). Automatically flushes a RowGroup when reaching
  // `options_.row_group_target_rows`.
  [[nodiscard]] Status AppendRow(std::string_view pk_bytes, uint64_t commit_ts,
                                 std::span<const Value> values);

  // Appends a vectorized `DataChunk` batch (with matching `pk_bytes` and
  // `commit_ts` spans of length `chunk.size()`), avoiding `Value` boxing for
  // all scalar columns.
  [[nodiscard]] Status AppendBatch(const DataChunk& chunk,
                                   std::span<const std::string_view> pk_bytes,
                                   std::span<const uint64_t> commit_ts);

  // Flushes any buffered rows into a complete RowGroup on disk and releases
  // buffered `COLUMNAR_CACHE` memory. No-op when `buffered_rows_ == 0`.
  [[nodiscard]] Status FlushRowGroup();

  // Flushes remaining rows, writes Protobuf footer + `XXH3-64` trailer,
  // fsyncs, atomically renames to `output_path_`, and returns segment metadata.
  [[nodiscard]] Result<PaxSegmentMeta> Finish();

  // Closes any open descriptor, unlinks unfinished staging file, and releases
  // all tracked `COLUMNAR_CACHE` memory.
  void Abort() noexcept;

  [[nodiscard]] uint64_t total_rows_written() const noexcept {
    return total_rows_flushed_ + buffered_rows_;
  }

  [[nodiscard]] uint32_t buffered_rows() const noexcept {
    return buffered_rows_;
  }

 private:
  struct ColumnBuffer {
    uint32_t col_id = 0;
    LogicalType type{TypeId::INVALID};
    bool is_system_pk = false;
    bool is_system_commit_ts = false;

    bool has_any_null = false;
    std::vector<uint8_t> valid;

    std::vector<uint8_t> bools;
    std::vector<int32_t> i32s;
    std::vector<int64_t> i64s;
    std::vector<uint64_t> u64s;
    std::vector<Int128> i128s;
    std::vector<PgInterval> intervals;
    std::vector<PgUuid> uuids;

    std::string varlen_bytes;
    std::vector<uint64_t> varlen_offsets;

    // Incremental RowGroup ZoneMap state.
    ColumnZoneMap zone_map;

    void ResetForRowGroup();
    [[nodiscard]] uint64_t EstimatedBytes() const noexcept;
  };

  void InitColumnBuffers();
  void UpdateZoneMapNonNull(ColumnBuffer* buf, std::string_view encoded_key);
  [[nodiscard]] bool ShouldFlushRowGroupEarly() const noexcept;
  void SyncTrackedMemory() noexcept;
  void ReleaseTrackedMemory() noexcept;
  [[nodiscard]] Status WriteAll(const void* data, size_t len);

  std::shared_ptr<const TableCatalogEntry> table_;
  uint64_t segment_id_ = 0;
  std::string output_path_;
  std::string staging_path_;
  PaxWriterOptions options_;
  RootMemoryPool* memory_pool_ = nullptr;

  int fd_ = -1;
  bool opened_ = false;
  bool finished_ = false;
  uint64_t current_offset_ = 0;

  std::vector<ColumnBuffer> col_buffers_;
  // Index of the first user column in `col_buffers_` (`2` when `_commit_ts` is
  // materialized per row, or `1` when `options_.uses_ledger_commit_ts` omits
  // `kSystemCommitTsColId`).
  size_t user_col_offset_ = 2;
  uint32_t buffered_rows_ = 0;
  uint64_t total_rows_flushed_ = 0;
  bool has_commit_ts_ = false;
  uint64_t min_commit_ts_ = 0;
  uint64_t max_commit_ts_ = 0;

  std::vector<RowGroupMeta> row_groups_;

  // Reusable scratch buffer for incremental ZoneMap key encoding.
  std::string key_scratch_;

  // Exact bytes currently reserved in `memory_pool_` (`COLUMNAR_CACHE`).
  uint64_t tracked_bytes_ = 0;
};

}  // namespace rocksql
