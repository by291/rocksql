#pragma once

// =============================================================================
// storage/row_codec.hpp — Compact Row, Schema Evolution & Tombstone Value Codec
// =============================================================================
//
// Encodes MVCC row versions stored as RocksDB values in `cf_data`:
//
//   - Tombstone (deleted MVCC version — retired in Wave 1b via UDT deletes):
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
//
// Schema-Version Evolution (`RowVersionLayout`):
//   Rows persisted before metadata-only `ALTER TABLE ADD/DROP COLUMN` carry an
//   older `schema_version` in their 2-byte header. `DecodeRowWithEvolution` and
//   `ForEachProjectedCellWithEvolution` fast-path directly when
//   `row_version == current_schema_version` (zero extra lookup), and otherwise
//   translate current logical column indices through `RowVersionLayout`:
//     - Columns added after `row_version` (`physical_slot == kAbsentSlot`)
//       materialize their pre-evaluated `default_value` (or `NULL`).
//     - Columns dropped after `row_version` are never referenced by the current
//       projection and are skipped in O(1) without touching their payload bytes.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/binary_codec.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"

namespace rocksql {

// Maps a single current logical table column onto its physical slot inside a
// historical `RowCodec` row version (or `kAbsentSlot` if added later).
struct EvolvedColumnBinding {
  static constexpr uint32_t kAbsentSlot = std::numeric_limits<uint32_t>::max();

  // Physical slot index inside rows tagged with `RowVersionLayout::schema_version`,
  // or `kAbsentSlot` if the column did not exist in that historical version.
  uint32_t physical_slot = kAbsentSlot;

  // Target logical type of the current table column.
  LogicalType type;

  // Pre-evaluated default `Value` emitted when `physical_slot == kAbsentSlot`
  // (e.g., `ALTER TABLE ADD COLUMN c INT DEFAULT 42` or `Value::Null(type)`).
  Value default_value;
};

// Describes how to project current logical columns from rows written at an
// older `schema_version`.
struct RowVersionLayout {
  uint16_t schema_version = 0;
  uint16_t physical_col_count = 0;

  // Indexed by CURRENT logical column index (`0 .. current_col_count - 1`).
  std::vector<EvolvedColumnBinding> logical_to_physical;
};

class RowCodec {
 public:
  static constexpr uint8_t kTombstoneTag = 0x00;
  static constexpr uint8_t kLiveTag = 0x01;
  static constexpr size_t kHeaderFixedBytes = 5;  // tag(1) + ver(2) + col_count(2)

  // Returns the 1-byte MVCC deletion tombstone `[0x00]`.
  [[nodiscard]] static std::string EncodeTombstone();

  // Serializes a live row with its schema version, null bitmap, O(1) column
  // end-offsets, and contiguous non-NULL payloads.
  [[nodiscard]] static std::string EncodeLiveRow(uint16_t schema_version,
                                                 std::span<const Value> cols);

  // Streaming zero-boxing live-row encoder producing byte-for-byte identical
  // output to `EncodeLiveRow` directly into a caller-provided `std::string`
  // buffer without constructing `Value` objects or coupling `storage/` to
  // `execution/` (`DataChunk` / `Vector`).
  //
  // Usage contract:
  //   1. Call `Begin(schema_version, col_count, &out)`.
  //   2. Invoke exactly `col_count` `Append*()` methods in column order
  //      `0 .. col_count - 1`.
  //   3. Call `Finish()`.
  class LiveRowBuilder {
   public:
    void Begin(uint16_t schema_version, uint16_t col_count, std::string* out);
    void AppendNull();
    void AppendBool(bool v);
    void AppendInt4(int32_t v);
    void AppendInt8(int64_t v);
    void AppendFloat8(double v);
    void AppendNumeric(Int128 v);
    void AppendDate(int32_t v);
    void AppendTimestamp(int64_t v);
    void AppendTimestampTz(int64_t v);
    void AppendInterval(const PgInterval& iv);
    void AppendUuid(const PgUuid& uuid);

    // Appends raw variable-length bytes (`TEXT`, `BYTEA`, `JSONB`) directly
    // without allocating or copying into a temporary `Value`.
    void AppendRawBytes(std::string_view bytes);

    // Appends a non-NULL composite `ARRAY` or `STRUCT` value via
    // `EncodeCompositeCell`.
    void AppendCompositeValue(const Value& val);
    void Finish() noexcept;

   private:
    void RecordColumnEndOffset() noexcept;

    std::string* out_ = nullptr;
    size_t offsets_pos_ = 0;
    size_t header_size_ = 0;
    uint16_t col_count_ = 0;
    uint16_t cur_col_ = 0;
  };

  // True iff `raw_val` begins with `kTombstoneTag` (`0x00`).
  [[nodiscard]] static bool IsTombstone(std::string_view raw_val) noexcept;

  // Reads the 2-byte `schema_version` from a live row header after validating
  // minimum header length and `kLiveTag`.
  [[nodiscard]] static Result<uint16_t> ReadSchemaVersion(
      std::string_view raw_val);

  // Decodes only the columns listed in `projected_col_indices` (in the order
  // requested) from a live row payload matching `schema`.
  [[nodiscard]] static Result<std::vector<Value>> DecodeRow(
      std::string_view raw_val,
      std::span<const LogicalType> schema,
      std::span<const uint32_t> projected_col_indices);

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
    if (raw_val.size() < kHeaderFixedBytes) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RowCodec::DecodeRow: truncated row header");
    }

    const uint8_t tag = static_cast<uint8_t>(raw_val[0]);
    if (tag != kLiveTag) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RowCodec::DecodeRow: expected live row tag");
    }

    const uint16_t col_count = binary_codec::DecodeU16Le(raw_val.data() + 3);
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
              : binary_codec::DecodeU32Le(raw_val.data() + offsets_pos +
                                          static_cast<size_t>(col_idx - 1u) *
                                              4u);
      const uint32_t end_off = binary_codec::DecodeU32Le(
          raw_val.data() + offsets_pos + static_cast<size_t>(col_idx) * 4u);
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

  // Zero-allocation schema-evolution visitor decoding projected current-schema
  // columns from a live row written at any historical `schema_version`.
  //
  // Fast path: when `row_version == current_schema_version`, delegates directly
  // to `ForEachProjectedCell` without invoking `version_lookup_fn`.
  //
  // Historical path: queries `const RowVersionLayout* version_lookup_fn(uint16_t)`,
  // validates `physical_col_count == row_col_count`, invokes:
  //   - `Status on_default_value(size_t out_col_idx, const Value& default_val)`
  //     when a projected column was added after `row_version`, or
  //   - `Status on_cell(size_t out_col_idx, LogicalType col_type,
  //                     bool is_null, std::string_view cell_bytes)`
  //     for columns physically present in the historical row.
  template <typename VersionLookupFn, typename CellFn, typename DefaultFn>
  [[nodiscard]] static Status ForEachProjectedCellWithEvolution(
      std::string_view raw_val,
      uint16_t current_schema_version,
      std::span<const LogicalType> current_schema,
      VersionLookupFn&& version_lookup_fn,
      std::span<const uint32_t> projected_col_indices,
      CellFn&& on_cell,
      DefaultFn&& on_default_value) {
    if (raw_val.size() < kHeaderFixedBytes) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRowWithEvolution: truncated row header");
    }

    const uint8_t tag = static_cast<uint8_t>(raw_val[0]);
    if (tag != kLiveTag) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRowWithEvolution: expected live row tag");
    }

    const uint16_t row_version = binary_codec::DecodeU16Le(raw_val.data() + 1);
    if (row_version == current_schema_version) {
      return ForEachProjectedCell(raw_val, current_schema,
                                  projected_col_indices,
                                  std::forward<CellFn>(on_cell));
    }

    const RowVersionLayout* layout = version_lookup_fn(row_version);
    if (layout == nullptr) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRowWithEvolution: unknown row schema_version {}",
          row_version);
    }

    if (layout->schema_version != row_version) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRowWithEvolution: lookup returned schema_version {} "
          "for row schema_version {}",
          layout->schema_version, row_version);
    }

    const uint16_t row_col_count =
        binary_codec::DecodeU16Le(raw_val.data() + 3);
    if (row_col_count != layout->physical_col_count) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRowWithEvolution: row col_count {} does not match "
          "schema_version {} physical_col_count {}",
          row_col_count, row_version, layout->physical_col_count);
    }

    if (layout->logical_to_physical.size() != current_schema.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRowWithEvolution: evolution map size does not match "
          "current schema");
    }

    const size_t bitmap_bytes = (static_cast<size_t>(row_col_count) + 7u) / 8u;
    const size_t offsets_pos = kHeaderFixedBytes + bitmap_bytes;
    const size_t header_size =
        offsets_pos + static_cast<size_t>(row_col_count) * 4u;
    if (raw_val.size() < header_size) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRowWithEvolution: truncated row directory");
    }

    const size_t payload_size = raw_val.size() - header_size;

    for (size_t out_c = 0; out_c < projected_col_indices.size(); ++out_c) {
      const uint32_t logical_idx = projected_col_indices[out_c];
      if (logical_idx >= current_schema.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RowCodec::DecodeRowWithEvolution: projected column index out of "
            "range");
      }

      const EvolvedColumnBinding& binding =
          layout->logical_to_physical[logical_idx];
      if (binding.type != current_schema[logical_idx]) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RowCodec::DecodeRowWithEvolution: evolved column binding type "
            "does not match current schema");
      }

      if (binding.physical_slot == EvolvedColumnBinding::kAbsentSlot) {
        if (binding.default_value.Type() != current_schema[logical_idx]) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "RowCodec::DecodeRowWithEvolution: absent column default value "
              "type does not match current schema");
        }
        if (Status st = on_default_value(out_c, binding.default_value);
            !st.ok()) {
          return st;
        }
        continue;
      }

      const uint32_t phys_idx = binding.physical_slot;
      if (phys_idx >= row_col_count) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RowCodec::DecodeRowWithEvolution: evolved physical slot out of "
            "range");
      }

      const uint8_t bitmap_byte =
          static_cast<uint8_t>(raw_val[kHeaderFixedBytes + (phys_idx / 8u)]);
      if ((bitmap_byte & (1u << (phys_idx % 8u))) != 0) {
        if (Status st =
                on_cell(out_c, binding.type, /*is_null=*/true, {});
            !st.ok()) {
          return st;
        }
        continue;
      }

      const uint32_t start_off =
          (phys_idx == 0)
              ? 0u
              : binary_codec::DecodeU32Le(raw_val.data() + offsets_pos +
                                          static_cast<size_t>(phys_idx - 1u) *
                                              4u);
      const uint32_t end_off = binary_codec::DecodeU32Le(
          raw_val.data() + offsets_pos + static_cast<size_t>(phys_idx) * 4u);
      if (start_off > end_off || end_off > payload_size) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RowCodec::DecodeRowWithEvolution: corrupt column offsets");
      }

      const std::string_view cell =
          raw_val.substr(header_size + start_off, end_off - start_off);
      if (Status st =
              on_cell(out_c, binding.type, /*is_null=*/false, cell);
          !st.ok()) {
        return st;
      }
    }

    return Status::Ok();
  }

  // Materializing convenience wrapper around
  // `ForEachProjectedCellWithEvolution` returning `std::vector<Value>` in the
  // exact order of `projected_col_indices`.
  template <typename VersionLookupFn>
  [[nodiscard]] static Result<std::vector<Value>> DecodeRowWithEvolution(
      std::string_view raw_val,
      uint16_t current_schema_version,
      std::span<const LogicalType> current_schema,
      VersionLookupFn&& version_lookup_fn,
      std::span<const uint32_t> projected_col_indices) {
    std::vector<Value> result;
    result.reserve(projected_col_indices.size());

    const Status st = ForEachProjectedCellWithEvolution(
        raw_val, current_schema_version, current_schema,
        std::forward<VersionLookupFn>(version_lookup_fn), projected_col_indices,
        [&result](size_t /*out_c*/, LogicalType col_type, bool is_null,
                  std::string_view cell) -> Status {
          if (is_null) {
            result.push_back(Value::Null(std::move(col_type)));
            return Status::Ok();
          }

          auto decoded = DecodeCellValue(std::move(col_type), cell);
          if (!decoded.ok()) {
            return decoded.status();
          }
          result.push_back(std::move(decoded).value());
          return Status::Ok();
        },
        [&result](size_t /*out_c*/, const Value& default_val) -> Status {
          result.push_back(default_val);
          return Status::Ok();
        });

    if (!st.ok()) {
      return st;
    }

    return result;
  }

 private:
  // Out-of-line bridge to `common/composite_codec.hpp` so `row_codec.hpp` stays
  // lightweight without pulling composite decoder headers into every caller.
  [[nodiscard]] static Result<Value> DecodeCellValue(LogicalType type,
                                                     std::string_view cell);
};

}  // namespace rocksql
