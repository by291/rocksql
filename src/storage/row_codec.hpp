#pragma once

// =============================================================================
// storage/row_codec.hpp — Zero-Tag Compact Row & Schema Evolution Value Codec
// =============================================================================
//
// Encodes live MVCC table row versions stored as RocksDB values in `cf_data`
// (deletions use native RocksDB UDT `WriteBatch::Delete(cf, key, ts)` so no
// per-row live/tombstone tag byte is stored):
//
//   - Live Table Row (`RowCodec v2`, compact small row):
//       `[schema_version: uint16 LE]` (bit 15 == 0)
//       `[col_count: uint16 LE]`
//       `[null_bitmap: ceil(col_count / 8) bytes]` (bit i = 1 iff col i is NULL)
//       `[col_offsets: col_count * uint32 LE]` (cumulative end offsets into payload)
//       `[payloads: contiguous raw bytes for non-NULL columns]`
//
//   - Live Table Row with TOAST metadata (`RowCodec v2 + TOAST`, bit 15 == 1):
//       `[schema_version | 0x8000: uint16 LE]`
//       `[col_count: uint16 LE]`
//       `[null_bitmap: ceil(col_count / 8) bytes]` (bit i = 1 iff col i is NULL)
//       `[toast_bitmap: ceil(col_count / 8) bytes]` (bit i = 1 iff col i has a
//                                                    TOAST cell header)
//       `[col_offsets: col_count * uint32 LE]`
//       `[payloads: contiguous raw or TOAST-encoded bytes]`
//
// Rows with zero TOAST-encoded cells omit `toast_bitmap` and clear bit 15,
// guaranteeing 0-byte overhead and full backward compatibility with pre-Stage-5
// rows.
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

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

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
  static constexpr size_t kHeaderFixedBytes = 4;  // ver(2) + col_count(2)

  // 2-byte cold-tombstone sentinel written into a `TIERED` `COLD` partition's
  // `S_patch` overlay (`cf_data`) to mask a deleted row residing in immutable
  // cold `.pax` segments. Every live `RowCodec v2` payload is >= 4 bytes with
  // `(schema_version & 0x7FFF) >= 1`, so `{0x00, 0x00}` is mathematically
  // disjoint from all live row encodings.
  static constexpr std::array<uint8_t, 2> kColdPatchTombstoneBytes = {0x00,
                                                                      0x00};

  [[nodiscard]] static std::string_view ColdPatchTombstoneView() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(kColdPatchTombstoneBytes.data()),
        kColdPatchTombstoneBytes.size());
  }

  [[nodiscard]] static bool IsColdPatchTombstone(
      std::string_view raw_val) noexcept {
    return raw_val.size() == 2 && raw_val[0] == '\0' && raw_val[1] == '\0';
  }

  // Bit 15 of the 2-byte `schema_version` header word indicates whether a
  // `toast_bitmap` immediately follows `null_bitmap`. Bits 0..14 hold the
  // schema version (`0 .. 32,767`).
  static constexpr uint16_t kMaxSchemaVersion = 0x7FFFu;
  static constexpr uint16_t kSchemaVersionMask = 0x7FFFu;
  static constexpr uint16_t kRowFlagHasToastMeta = 0x8000u;

  // Lightweight zero-copy inspection result returned by
  // `ReadRawCellWithEvolution` for single-column raw/NULL/TOAST access (used
  // by zero-amplification `UPDATE` pointer passthrough and `NOT NULL` checks).
  struct RawCellView {
    bool is_absent = false;
    bool is_null = false;
    bool is_toasted = false;
    std::string_view cell_bytes;
  };

  // Returns true iff `raw_val` carries a valid header with `kRowFlagHasToastMeta`
  // (bit 15) set. Runs in O(1) without touching the column directory.
  [[nodiscard]] static bool HasToastMeta(std::string_view raw_val) noexcept {
    return raw_val.size() >= kHeaderFixedBytes &&
           (binary_codec::DecodeU16Le(raw_val.data()) & kRowFlagHasToastMeta) !=
               0;
  }

  // Serializes a live row with its schema version, null bitmap, O(1) column
  // end-offsets, and contiguous non-NULL payloads (always compact v2 layout
  // with bit 15 == 0).
  [[nodiscard]] static std::string EncodeLiveRow(uint16_t schema_version,
                                                 std::span<const Value> cols);

  // Streaming zero-boxing live-row encoder producing byte-for-byte identical
  // output to `EncodeLiveRow` directly into a caller-provided `std::string`
  // buffer without constructing `Value` objects or coupling `storage/` to
  // `execution/` (`DataChunk` / `Vector`).
  //
  // Usage contract:
  //   1. Call `Begin(schema_version, col_count, &out, reserve_toast_meta)`.
  //   2. Invoke exactly `col_count` `Append*()` methods in column order
  //      `0 .. col_count - 1`.
  //   3. Call `Finish()`. If `reserve_toast_meta == true` and zero cells were
  //      appended via `AppendToastedCell`, `Finish()` compacts out the unused
  //      `toast_bitmap` and clears bit 15 so small rows always persist in
  //      compact v2 layout.
  class LiveRowBuilder {
   public:
    void Begin(uint16_t schema_version, uint16_t col_count, std::string* out,
               bool reserve_toast_meta = false);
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

    // Appends a TOAST-encoded cell (`INLINE_COMPRESSED` or 28-byte
    // `EXTERNAL_POINTER`), setting bit `cur_col_` in `toast_bitmap`.
    // Precondition: `Begin(..., /*reserve_toast_meta=*/true)` was called.
    void AppendToastedCell(std::string_view toast_bytes);

    // Appends any non-NULL `Value` using standard `RowCodec` inline cell
    // encoding (or `AppendNull()` if `val.IsNull()`).
    void AppendValue(const Value& val);

    // Appends a non-NULL composite `ARRAY` or `STRUCT` value via
    // `EncodeCompositeCell`.
    void AppendCompositeValue(const Value& val);
    void Finish() noexcept;

   private:
    void RecordColumnEndOffset() noexcept;

    std::string* out_ = nullptr;
    size_t bitmap_bytes_ = 0;
    size_t toast_bitmap_pos_ = 0;
    size_t offsets_pos_ = 0;
    size_t header_size_ = 0;
    uint16_t col_count_ = 0;
    uint16_t cur_col_ = 0;
    bool reserve_toast_meta_ = false;
    bool any_toasted_ = false;
  };

  // Reads the masked 15-bit `schema_version` (`& kSchemaVersionMask`) from a
  // live row header after validating minimum header length (`4` bytes).
  [[nodiscard]] static Result<uint16_t> ReadSchemaVersion(
      std::string_view raw_val);

  // Decodes only the columns listed in `projected_col_indices` (in the order
  // requested) from a compact (non-TOAST) live row payload matching `schema`.
  [[nodiscard]] static Result<std::vector<Value>> DecodeRow(
      std::string_view raw_val, std::span<const LogicalType> schema,
      std::span<const uint32_t> projected_col_indices);

  // Extended zero-allocation visitor decoding projected columns from a live
  // row payload (with or without `toast_bitmap`), invoking:
  //   `Status on_cell(size_t out_col_idx, LogicalType col_type,
  //                   bool is_null, std::string_view cell_bytes,
  //                   bool is_toasted)`
  // for each column in `projected_col_indices`.
  template <typename CellFn>
  [[nodiscard]] static Status ForEachProjectedCellEx(
      std::string_view raw_val, std::span<const LogicalType> schema,
      std::span<const uint32_t> projected_col_indices, CellFn&& on_cell) {
    if (raw_val.size() < kHeaderFixedBytes) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RowCodec::DecodeRow: truncated row header");
    }

    const uint16_t raw_header = binary_codec::DecodeU16Le(raw_val.data());
    const bool has_toast = (raw_header & kRowFlagHasToastMeta) != 0;
    const uint16_t col_count = binary_codec::DecodeU16Le(raw_val.data() + 2);
    if (col_count != schema.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRow: row column count does not match schema");
    }

    const size_t bitmap_bytes = (static_cast<size_t>(col_count) + 7u) / 8u;
    const size_t toast_bitmap_pos = kHeaderFixedBytes + bitmap_bytes;
    const size_t offsets_pos =
        kHeaderFixedBytes + (has_toast ? 2u * bitmap_bytes : bitmap_bytes);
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
        if (Status st = on_cell(out_c, schema[col_idx], /*is_null=*/true, {},
                                /*is_toasted=*/false);
            !st.ok()) {
          return st;
        }
        continue;
      }

      const uint32_t start_off =
          (col_idx == 0) ? 0u
                         : binary_codec::DecodeU32Le(
                               raw_val.data() + offsets_pos +
                               static_cast<size_t>(col_idx - 1u) * 4u);
      const uint32_t end_off = binary_codec::DecodeU32Le(
          raw_val.data() + offsets_pos + static_cast<size_t>(col_idx) * 4u);
      if (start_off > end_off || end_off > payload_size) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "RowCodec::DecodeRow: corrupt column offsets");
      }

      const bool is_toasted =
          has_toast && ((static_cast<uint8_t>(
                             raw_val[toast_bitmap_pos + (col_idx / 8u)]) &
                         (1u << (col_idx % 8u))) != 0);
      const std::string_view cell =
          raw_val.substr(header_size + start_off, end_off - start_off);
      if (Status st = on_cell(out_c, schema[col_idx], /*is_null=*/false, cell,
                              is_toasted);
          !st.ok()) {
        return st;
      }
    }

    return Status::Ok();
  }

  // Backward-compatible 4-argument visitor for callers that do not handle
  // TOAST cells. Fails loudly with `INTERNAL_ERROR` if a projected cell is
  // TOAST-encoded rather than silently misinterpreting TOAST bytes.
  template <typename CellFn>
  [[nodiscard]] static Status ForEachProjectedCell(
      std::string_view raw_val, std::span<const LogicalType> schema,
      std::span<const uint32_t> projected_col_indices, CellFn&& on_cell) {
    return ForEachProjectedCellEx(
        raw_val, schema, projected_col_indices,
        [&on_cell](size_t out_c, const LogicalType& col_type, bool is_null,
                   std::string_view cell, bool is_toasted) -> Status {
          if (is_toasted) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "RowCodec::ForEachProjectedCell: encountered TOAST-encoded "
                "cell without TOAST-aware visitor");
          }
          return on_cell(out_c, col_type, is_null, cell);
        });
  }

  // Extended zero-allocation schema-evolution visitor decoding projected
  // current-schema columns from a live row written at any historical
  // `schema_version` (with or without `toast_bitmap`).
  //
  // Masks `kSchemaVersionMask` before comparing `row_version` against
  // `current_schema_version` so toasted current-version rows stay on the fast
  // path without touching `version_lookup_fn`.
  template <typename VersionLookupFn, typename CellFn, typename DefaultFn>
  [[nodiscard]] static Status ForEachProjectedCellWithEvolutionEx(
      std::string_view raw_val, uint16_t current_schema_version,
      std::span<const LogicalType> current_schema,
      VersionLookupFn&& version_lookup_fn,
      std::span<const uint32_t> projected_col_indices, CellFn&& on_cell,
      DefaultFn&& on_default_value) {
    if (raw_val.size() < kHeaderFixedBytes) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RowCodec::DecodeRowWithEvolution: truncated row header");
    }

    const uint16_t raw_header = binary_codec::DecodeU16Le(raw_val.data());
    const uint16_t row_version = raw_header & kSchemaVersionMask;
    const bool has_toast = (raw_header & kRowFlagHasToastMeta) != 0;
    if (row_version == current_schema_version) {
      return ForEachProjectedCellEx(raw_val, current_schema,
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
        binary_codec::DecodeU16Le(raw_val.data() + 2);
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
    const size_t toast_bitmap_pos = kHeaderFixedBytes + bitmap_bytes;
    const size_t offsets_pos =
        kHeaderFixedBytes + (has_toast ? 2u * bitmap_bytes : bitmap_bytes);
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
        if (Status st = on_cell(out_c, binding.type, /*is_null=*/true, {},
                                /*is_toasted=*/false);
            !st.ok()) {
          return st;
        }
        continue;
      }

      const uint32_t start_off =
          (phys_idx == 0) ? 0u
                          : binary_codec::DecodeU32Le(
                                raw_val.data() + offsets_pos +
                                static_cast<size_t>(phys_idx - 1u) * 4u);
      const uint32_t end_off = binary_codec::DecodeU32Le(
          raw_val.data() + offsets_pos + static_cast<size_t>(phys_idx) * 4u);
      if (start_off > end_off || end_off > payload_size) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RowCodec::DecodeRowWithEvolution: corrupt column offsets");
      }

      const bool is_toasted =
          has_toast && ((static_cast<uint8_t>(
                             raw_val[toast_bitmap_pos + (phys_idx / 8u)]) &
                         (1u << (phys_idx % 8u))) != 0);
      const std::string_view cell =
          raw_val.substr(header_size + start_off, end_off - start_off);
      if (Status st = on_cell(out_c, binding.type, /*is_null=*/false, cell,
                              is_toasted);
          !st.ok()) {
        return st;
      }
    }

    return Status::Ok();
  }

  // Backward-compatible 4-argument schema-evolution visitor. Fails loudly on
  // TOAST-encoded cells so non-TOAST callers never corrupt TOAST payloads.
  template <typename VersionLookupFn, typename CellFn, typename DefaultFn>
  [[nodiscard]] static Status ForEachProjectedCellWithEvolution(
      std::string_view raw_val, uint16_t current_schema_version,
      std::span<const LogicalType> current_schema,
      VersionLookupFn&& version_lookup_fn,
      std::span<const uint32_t> projected_col_indices, CellFn&& on_cell,
      DefaultFn&& on_default_value) {
    return ForEachProjectedCellWithEvolutionEx(
        raw_val, current_schema_version, current_schema,
        std::forward<VersionLookupFn>(version_lookup_fn), projected_col_indices,
        [&on_cell](size_t out_c, const LogicalType& col_type, bool is_null,
                   std::string_view cell, bool is_toasted) -> Status {
          if (is_toasted) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "RowCodec::ForEachProjectedCellWithEvolution: encountered "
                "TOAST-encoded cell without TOAST-aware visitor");
          }
          return on_cell(out_c, col_type, is_null, cell);
        },
        std::forward<DefaultFn>(on_default_value));
  }

  // Inspects a single logical column inside `raw_val` (handling schema
  // evolution) in O(1) without detoasting or allocating. Returns whether the
  // column was absent in the historical row (`kAbsentSlot`), NULL, TOASTed,
  // and its exact raw cell byte slice inside `raw_val`.
  template <typename VersionLookupFn>
  [[nodiscard]] static Result<RawCellView> ReadRawCellWithEvolution(
      std::string_view raw_val, uint16_t current_schema_version,
      std::span<const LogicalType> current_schema,
      VersionLookupFn&& version_lookup_fn, uint32_t logical_col_idx) {
    RawCellView view;
    const uint32_t col_arr[1] = {logical_col_idx};
    const Status st = ForEachProjectedCellWithEvolutionEx(
        raw_val, current_schema_version, current_schema,
        std::forward<VersionLookupFn>(version_lookup_fn),
        std::span<const uint32_t>(col_arr, 1),
        [&view](size_t /*out_c*/, const LogicalType& /*col_type*/, bool is_null,
                std::string_view cell, bool is_toasted) -> Status {
          view.is_absent = false;
          view.is_null = is_null;
          view.is_toasted = is_toasted;
          view.cell_bytes = cell;
          return Status::Ok();
        },
        [&view](size_t /*out_c*/, const Value& /*default_val*/) -> Status {
          view.is_absent = true;
          view.is_null = false;
          view.is_toasted = false;
          view.cell_bytes = {};
          return Status::Ok();
        });
    if (!st.ok()) {
      return st;
    }
    return view;
  }

  // Materializing convenience wrapper around
  // `ForEachProjectedCellWithEvolution` returning `std::vector<Value>` in the
  // exact order of `projected_col_indices`.
  template <typename VersionLookupFn>
  [[nodiscard]] static Result<std::vector<Value>> DecodeRowWithEvolution(
      std::string_view raw_val, uint16_t current_schema_version,
      std::span<const LogicalType> current_schema,
      VersionLookupFn&& version_lookup_fn,
      std::span<const uint32_t> projected_col_indices) {
    std::vector<Value> result;
    result.reserve(projected_col_indices.size());

    const Status st = ForEachProjectedCellWithEvolution(
        raw_val, current_schema_version, current_schema,
        std::forward<VersionLookupFn>(version_lookup_fn), projected_col_indices,
        [&result](size_t /*out_c*/, const LogicalType& col_type, bool is_null,
                  std::string_view cell) -> Status {
          if (is_null) {
            result.push_back(Value::Null(col_type));
            return Status::Ok();
          }

          auto decoded = DecodeCellValue(col_type, cell);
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

  // Out-of-line bridge to `common/types/composite_codec.hpp` so `row_codec.hpp`
  // and `table_row_codec.hpp` stay lightweight without pulling composite
  // decoder headers into every caller.
  [[nodiscard]] static Result<Value> DecodeCellValue(const LogicalType& type,
                                                     std::string_view cell);
};

}  // namespace rocksql
