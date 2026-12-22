#pragma once

// =============================================================================
// columnar/pax_format.hpp — Native PAX Segment Metadata & Format Constants
// =============================================================================
//
// Defines the Protobuf-free C++ metadata structures and on-disk layout
// constants for RockSQL's immutable `.pax` columnar segments:
//
//   File Layout:
//     [Header: 8B]     Magic "RSPX" (4B) | Version (u16 LE) | Flags (u16 LE)
//     [RowGroup 0 .. R-1]
//       Each RowGroup (default 65,536 rows) stores Mini-Blocks (default 4,096
//       rows) for:
//         - `kSystemPkColId`       (0xFFFFFFFE): raw MemComparable PK bytes
//         - `kSystemCommitTsColId` (0xFFFFFFFF): uint64_t MVCC `_commit_ts`
//         - Every column in `TableCatalogEntry::columns` (including `_rowid`
//           on keyless tables), keyed by immutable `ColumnDef::col_id`.
//     [Footer: N bytes] Protobuf `PaxSegmentFooterPb`
//     [Trailer: 16B]   footer_len (u32 LE) | footer_xxh3 (u64 LE) | "RSPX" (4B)
//
// Dependency Invariant:
//   Zero Protobuf, RocksDB, or upper-layer includes.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/type.hpp"

namespace rocksql {

// On-disk `.pax` file framing constants.
inline constexpr std::array<char, 4> kPaxMagic = {'R', 'S', 'P', 'X'};
inline constexpr uint16_t kPaxFormatVersion = 2;
inline constexpr size_t kPaxHeaderBytes = 8;
inline constexpr size_t kPaxTrailerBytes = 16;

// Default RowGroup and Mini-Block granularities.
inline constexpr uint32_t kDefaultRowGroupRows = 65536;
inline constexpr uint32_t kMiniBlockRows = 4096;

// Maximum encoded key length stored in `ColumnZoneMap`. Columns containing any
// non-NULL encoded key exceeding this cap set `has_zone_map = false` so wide
// blobs never inflate the segment footer.
inline constexpr size_t kMaxZoneMapKeyBytes = 128;

// Reserved internal system column IDs stored in every PAX RowGroup.
inline constexpr uint32_t kSystemPkColId = 0xFFFFFFFEu;
inline constexpr uint32_t kSystemCommitTsColId = 0xFFFFFFFFu;

// Adaptive per-Mini-Block encoding tag.
enum class PaxEncoding : uint8_t {
  PLAIN = 0,
  RLE = 1,
  DICTIONARY = 2,
  FOR_BITPACK = 3,
  DELTA_BITPACK = 4,
  DELTA_OF_DELTA = 5,  // Stage 3B: modular 2nd-order ZigZag64 + BitPack
  ALP = 6,             // Stage 3B: SIGMOD 2024 Adaptive Lossless Floating-Point
  CHIMP128 = 7,        // Stage 3B: VLDB 2022 128-slot ring-buffer XOR
};

// Returns the canonical uppercase SQL/telemetry name for a `PaxEncoding` tag.
[[nodiscard]] constexpr std::string_view PaxEncodingName(
    PaxEncoding enc) noexcept {
  switch (enc) {
    case PaxEncoding::PLAIN:
      return "PLAIN";
    case PaxEncoding::RLE:
      return "RLE";
    case PaxEncoding::DICTIONARY:
      return "DICTIONARY";
    case PaxEncoding::FOR_BITPACK:
      return "FOR_BITPACK";
    case PaxEncoding::DELTA_BITPACK:
      return "DELTA_BITPACK";
    case PaxEncoding::DELTA_OF_DELTA:
      return "DELTA_OF_DELTA";
    case PaxEncoding::ALP:
      return "ALP";
    case PaxEncoding::CHIMP128:
      return "CHIMP128";
  }
  return "UNKNOWN";
}

// Per-column, per-RowGroup ZoneMap summary storing MemComparable ascending
// bounds (`KeyCodec::EncodeValueAsc` for user columns; raw PK bytes for
// `kSystemPkColId`; 8-byte big-endian for `kSystemCommitTsColId`).
struct ColumnZoneMap {
  bool has_zone_map = false;
  bool has_non_null = false;
  uint32_t null_count = 0;
  std::string min_encoded_key;
  std::string max_encoded_key;

  // Stage 3A spatial summary populated iff this column chunk is `GEOMETRY`
  // and was written with validated `RSG1` header bounds. Remains `false` on
  // legacy `.pax` segments so old files never falsely prune.
  bool has_spatial_zone_map = false;
  SpatialZoneMap spatial_zone_map{};

  bool operator==(const ColumnZoneMap&) const = default;
};

// Physical directory descriptor for one encoded Mini-Block on disk.
struct MiniBlockMeta {
  uint64_t offset = 0;
  uint32_t compressed_size = 0;
  uint32_t uncompressed_size = 0;
  uint32_t row_count = 0;
  uint32_t null_count = 0;
  PaxEncoding encoding = PaxEncoding::PLAIN;
  ColumnarCompression compression = ColumnarCompression::NONE;
  uint64_t checksum_xxh3 = 0;

  // Stage 3A per-Mini-Block spatial summary (inline POD; zero heap churn).
  bool has_spatial_zone_map = false;
  SpatialZoneMap spatial_zone_map{};

  bool operator==(const MiniBlockMeta&) const = default;
};

// Metadata for one column across all Mini-Blocks of a single RowGroup.
struct ColumnChunkMeta {
  uint32_t col_id = 0;
  TypeId type_id = TypeId::INVALID;
  ColumnZoneMap zone_map;
  std::vector<MiniBlockMeta> mini_blocks;

  bool operator==(const ColumnChunkMeta&) const = default;
};

// Metadata for one horizontal RowGroup partition inside a `.pax` segment.
struct RowGroupMeta {
  uint32_t row_group_id = 0;
  uint32_t row_count = 0;
  uint64_t base_row_id = 0;
  uint32_t mini_block_rows = kMiniBlockRows;
  std::vector<ColumnChunkMeta> columns;

  // Linear lookup by immutable `col_id` (hot scan paths use `PaxSegmentReader`'s
  // pre-built O(1) per-RowGroup hash index).
  [[nodiscard]] const ColumnChunkMeta* FindColumn(
      uint32_t col_id) const noexcept {
    for (const ColumnChunkMeta& col : columns) {
      if (col.col_id == col_id) {
        return &col;
      }
    }
    return nullptr;
  }

  [[nodiscard]] uint32_t MiniBlockCount() const noexcept {
    if (row_count == 0 || mini_block_rows == 0) {
      return 0;
    }
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(row_count) + mini_block_rows - 1u) /
        mini_block_rows);
  }

  bool operator==(const RowGroupMeta&) const = default;
};

// Complete segment footer persisted as Protobuf before the 16-byte trailer.
struct PaxSegmentFooter {
  uint32_t format_version = kPaxFormatVersion;
  uint64_t segment_id = 0;
  uint32_t table_id = 0;
  uint32_t storage_id = 0;
  uint16_t schema_version = 1;
  uint64_t total_rows = 0;
  uint64_t min_commit_ts = 0;
  uint64_t max_commit_ts = 0;
  std::vector<RowGroupMeta> row_groups;

  // Stage 2A clustering sort key metadata (`order_by_col_ids.size() ==
  // order_by_desc.size()`) and authoritative ledger commit-ts optimization flag.
  std::vector<uint32_t> order_by_col_ids;
  std::vector<bool> order_by_desc;
  bool is_sorted = false;
  bool uses_ledger_commit_ts = false;

  bool operator==(const PaxSegmentFooter&) const = default;
};

// Summary returned by `PaxSegmentWriter::Finish()`.
struct PaxSegmentMeta {
  uint64_t segment_id = 0;
  std::string file_path;
  uint64_t file_size_bytes = 0;
  uint64_t total_rows = 0;
  uint64_t min_commit_ts = 0;
  uint64_t max_commit_ts = 0;
  uint32_t row_group_count = 0;

  // Stage 2A segment-wide clustering summary for `order_by_col_ids[0]`.
  // `min_order_key` and `max_order_key` always store MemComparable ASCENDING
  // (`KeyCodec::EncodeValueAsc`) bounds across all non-NULL values of
  // `order_by_col_id` (capped at `kMaxZoneMapKeyBytes`), regardless of
  // `order_by_desc[0]`, so segment-level pruning reuses exact ZoneMap bounds.
  bool is_sorted = false;
  uint32_t order_by_col_id = 0;
  std::string min_order_key;
  std::string max_order_key;

  PaxSegmentFooter footer;
};

// Configuration options governing `PaxSegmentWriter` RowGroup/Mini-Block sizing,
// outer block compression, clustering metadata, and durability.
struct PaxWriterOptions {
  uint32_t row_group_target_rows = kDefaultRowGroupRows;
  uint32_t mini_block_rows = kMiniBlockRows;
  ColumnarCompression compression = ColumnarCompression::ZSTD;
  int zstd_level = 3;
  bool fsync_on_finish = true;
  bool atomic_rename = true;

  // Optional test/diagnostic override forcing a specific encoding whenever
  // structurally compatible with the column type (default `std::nullopt` uses
  // adaptive automatic selection).
  std::optional<PaxEncoding> forced_encoding = std::nullopt;

  // Stage 2A clustering sort key metadata stamped into `PaxSegmentFooterPb`.
  std::vector<uint32_t> order_by_col_ids;
  std::vector<bool> order_by_desc;
  bool is_sorted = false;

  // When true, all rows in this segment share a single authoritative ledger
  // commit timestamp (`PaxLedgerEntry::created_commit_ts`). The writer omits
  // `kSystemCommitTsColId` completely on disk (`0` bytes) and writes
  // `min_commit_ts = max_commit_ts = 0` in the footer.
  bool uses_ledger_commit_ts = false;

  // Stage 3B toggle controlling adaptive selection of time-series lossless
  // codecs (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`). Populated from
  // `rocksql.pax_enable_ts_codecs` (`GLOBAL_ADMIN`, default `true`).
  bool enable_ts_codecs = true;
};

// Outcome of RowGroup-level ZoneMap and RuntimeFilter pruning.
enum class ZoneMapPruneResult : uint8_t {
  KEEP = 0,
  PRUNED_BY_PREDICATE = 1,
  PRUNED_BY_RUNTIME_FILTER = 2,
};

}  // namespace rocksql
