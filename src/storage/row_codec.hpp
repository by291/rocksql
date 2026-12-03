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

  // Encodes a non-null `ARRAY` or `STRUCT` `Value` into RockSQL's self-
  // contained recursive binary cell format (`[count:u32][null_bitmap]
  // [end_offsets...][payloads...]`). Shared by `RowCodec` (storage) and
  // `RowLayout` `CompactStringSlot` (`TupleDataCollection` / spill files).
  static void EncodeCompositeCell(const Value& val, std::string* out);

  // Decodes a binary composite cell payload produced by `EncodeCompositeCell`
  // back into a typed `Value` matching `type` (`ARRAY` or `STRUCT`).
  [[nodiscard]] static Result<Value> DecodeCompositeCell(
      LogicalType type, std::string_view cell);

  // Zero-allocation visitor decoding projected columns from a live row payload
  // without boxing `Value`s or allocating `std::vector<Value>` / `std::string`.
  // Validates the row header (`kLiveTag`, `col_count == schema.size()`,
  // directory bounds, and monotonic per-column `[start_off, end_off]` spans)
  // identically to `DecodeRow`, then invokes:
  //   `Status on_cell(size_t out_col_idx, LogicalType col_type,
  //                   bool is_null, std::string_view cell_bytes)`
  // for each column in `projected_col_indices`. Keeps `storage/` completely
  // decoupled from `execution/` (`DataChunk` / `Vector`).
  template <typename CellFn>
  [[nodiscard]] static Status ForEachProjectedCell(
      std::string_view raw_val,
      std::span<const LogicalType> schema,
      std::span<const uint32_t> projected_col_indices,
      CellFn&& on_cell) {
    constexpr size_t kHeaderFixedBytes = 5;  // tag(1) + ver(2) + col_count(2)

    if (raw_val.size() < kHeaderFixedBytes) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RowCodec::DecodeRow: truncated row header");
    }

    const uint8_t tag = static_cast<uint8_t>(raw_val[0]);
    if (tag != kLiveTag) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RowCodec::DecodeRow: expected live row tag");
    }

    const uint16_t col_count =
        static_cast<uint16_t>(static_cast<uint8_t>(raw_val[3])) |
        static_cast<uint16_t>(
            static_cast<uint16_t>(static_cast<uint8_t>(raw_val[4])) << 8);
    if (col_count != schema.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRow: row column count does not match schema");
    }

    const size_t bitmap_bytes = (static_cast<size_t>(col_count) + 7u) / 8u;
    const size_t offsets_pos = kHeaderFixedBytes + bitmap_bytes;
    const size_t header_size =
        offsets_pos + static_cast<size_t>(col_count) * 4u;
    if (raw_val.size() < header_size) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RowCodec::DecodeRow: truncated row directory");
    }

    auto read_u32_le = [](const char* p) noexcept -> uint32_t {
      return static_cast<uint32_t>(static_cast<uint8_t>(p[0])) |
             (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8) |
             (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16) |
             (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24);
    };

    const size_t payload_size = raw_val.size() - header_size;

    for (size_t out_c = 0; out_c < projected_col_indices.size(); ++out_c) {
      const uint32_t col_idx = projected_col_indices[out_c];
      if (col_idx >= col_count) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RowCodec::DecodeRow: projected column index out of range");
      }

      const uint8_t bitmap_byte =
          static_cast<uint8_t>(raw_val[kHeaderFixedBytes + (col_idx / 8u)]);
      if ((bitmap_byte & (1u << (col_idx % 8u))) != 0) {
        if (Status st =
                on_cell(out_c, schema[col_idx], /*is_null=*/true, {});
            !st.ok()) {
          return st;
        }
        continue;
      }

      const uint32_t start_off =
          (col_idx == 0)
              ? 0u
              : read_u32_le(raw_val.data() + offsets_pos +
                            static_cast<size_t>(col_idx - 1u) * 4u);
      const uint32_t end_off =
          read_u32_le(raw_val.data() + offsets_pos +
                      static_cast<size_t>(col_idx) * 4u);
      if (start_off > end_off || end_off > payload_size) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec::DecodeRow: corrupt column offsets");
      }

      const std::string_view cell =
          raw_val.substr(header_size + start_off, end_off - start_off);
      if (Status st =
              on_cell(out_c, schema[col_idx], /*is_null=*/false, cell);
          !st.ok()) {
        return st;
      }
    }

    return Status::Ok();
  }
};

}  // namespace rocksql
