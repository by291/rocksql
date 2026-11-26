#pragma once

// =============================================================================
// storage/row_codec.hpp — Compact Row & MVCC Tombstone Value Codec
// =============================================================================
//
// Encodes MVCC row versions stored as RocksDB values in `cf_data`:
//
//   - Tombstone (deleted MVCC version):
//       `[kTombstoneTag: 0x00]` (1 byte)
//
//   - Live Table Row:
//       `[kLiveTag: 0x01]`
//       `[schema_version: uint16 LE]`
//       `[col_count: uint16 LE]`
//       `[null_bitmap: ceil(col_count / 8) bytes]` (bit i = 1 iff col i is NULL)
//       `[col_offsets: col_count * uint32 LE]` (cumulative end offsets into payload)
//       `[payloads: contiguous raw bytes for non-NULL columns]`
//
// Using cumulative end offsets relative to the start of the payload section
// allows O(1) random access `[start_i, end_i)` for every column, so `SeqScan`
// decodes only the columns retained after projection pruning.
// =============================================================================

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"

namespace rocksql {

class RowCodec {
 public:
  static constexpr uint8_t kTombstoneTag = 0x00;
  static constexpr uint8_t kLiveTag = 0x01;

  // Returns the 1-byte MVCC deletion tombstone `[0x00]`.
  [[nodiscard]] static std::string EncodeTombstone();

  // Serializes a live row with its schema version, null bitmap, O(1) column
  // end-offsets, and contiguous non-NULL payloads.
  [[nodiscard]] static std::string EncodeLiveRow(uint16_t schema_version,
                                                 std::span<const Value> cols);

  // True iff `raw_val` begins with `kTombstoneTag` (`0x00`).
  [[nodiscard]] static bool IsTombstone(std::string_view raw_val) noexcept;

  // Decodes only the columns listed in `projected_col_indices` (in the order
  // requested) from a live row payload matching `schema`.
  [[nodiscard]] static Result<std::vector<Value>> DecodeRow(
      std::string_view raw_val,
      std::span<const LogicalType> schema,
      std::span<const uint32_t> projected_col_indices);
};

}  // namespace rocksql
