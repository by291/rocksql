// =============================================================================
// columnar/pax_encoder.cpp — PAX Adaptive Mini-Block Encoder, Protobuf Footer
//                            Serialization & Exact RowGroup ZoneMap Pruning
// =============================================================================
//
// Confines `columnar/proto/columnar.pb.h` strictly to this translation unit
// inside the PAX codec (enforced by `scripts/check_layer_deps.py` Rule 2g).
// Implements adaptive encoding selection (`PLAIN`, `RLE`, `DICTIONARY`,
// `FOR_BITPACK`, `DELTA_BITPACK`, `DELTA_OF_DELTA`, `ALP`, `CHIMP128`),
// Protobuf footer serialization, and exact RowGroup ZoneMap / RuntimeFilter
// pruning.
// =============================================================================

#include "columnar/pax_codec.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "columnar/pax_codec_internal.hpp"
#include "columnar/pax_ts_codecs.hpp"
#include "columnar/proto/columnar.pb.h"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

namespace pb = ::rocksql::columnar::pb;

[[nodiscard]] inline bool IsRowValid(const PaxRawColumnSlice& slice,
                                     uint32_t local_idx) noexcept {
  if (slice.valid == nullptr) {
    return true;
  }
  return slice.valid[slice.start_row + local_idx] != 0;
}

[[nodiscard]] inline std::string_view SliceVarlenAt(
    const PaxRawColumnSlice& slice, uint32_t local_idx) noexcept {
  const uint32_t abs_idx = slice.start_row + local_idx;
  const uint64_t begin = slice.varlen_offsets[abs_idx];
  const uint64_t end = slice.varlen_offsets[abs_idx + 1u];
  return std::string_view(slice.varlen_bytes + begin,
                          static_cast<size_t>(end - begin));
}

// Reads an integer-like column element at `local_idx` as a `uint64_t` bit
// pattern (sign-extending `int32_t` to `int64_t` first so two's-complement
// modular arithmetic is uniform across 32-bit and 64-bit integers).
[[nodiscard]] inline uint64_t ReadIntAsU64(const PaxRawColumnSlice& slice,
                                           uint32_t local_idx) noexcept {
  const uint32_t abs_idx = slice.start_row + local_idx;
  if (slice.is_unsigned_u64) {
    return slice.u64s[abs_idx];
  }

  switch (slice.type.id) {
    case TypeId::INT4:
    case TypeId::DATE:
      return static_cast<uint64_t>(static_cast<int64_t>(slice.i32s[abs_idx]));
    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return static_cast<uint64_t>(slice.i64s[abs_idx]);
    default:
      return 0;
  }
}

// Exact bit-for-bit equality check between two non-NULL rows inside `slice`
// (preserving `-0.0` vs `+0.0` for `FLOAT8` and exact `{months, days, usecs}`
// structure for `INTERVAL`).
[[nodiscard]] bool ElementsBitEqual(const PaxRawColumnSlice& slice,
                                    uint32_t local_a,
                                    uint32_t local_b) noexcept {
  const uint32_t a = slice.start_row + local_a;
  const uint32_t b = slice.start_row + local_b;

  switch (slice.type.id) {
    case TypeId::BOOLEAN:
      return (slice.bools[a] != 0) == (slice.bools[b] != 0);
    case TypeId::INT4:
    case TypeId::DATE:
      return slice.i32s[a] == slice.i32s[b];
    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return slice.is_unsigned_u64 ? (slice.u64s[a] == slice.u64s[b])
                                   : (slice.i64s[a] == slice.i64s[b]);
    case TypeId::FLOAT8:
      return slice.u64s[a] == slice.u64s[b];
    case TypeId::NUMERIC:
      return slice.i128s[a] == slice.i128s[b];
    case TypeId::INTERVAL:
      return slice.intervals[a] == slice.intervals[b];
    case TypeId::UUID:
      return slice.uuids[a] == slice.uuids[b];
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return SliceVarlenAt(slice, local_a) == SliceVarlenAt(slice, local_b);
    default:
      return false;
  }
}

// -----------------------------------------------------------------------------
// Plain Encoding Helpers (Used Directly and Inside RLE / Dictionary Payloads)
// -----------------------------------------------------------------------------

[[nodiscard]] Status EncodePlainValues(const PaxRawColumnSlice& slice,
                                       std::span<const uint32_t> local_indices,
                                       std::string* out) {
  if (!pax_detail::IsVarLenPaxType(slice.type.id)) {
    for (uint32_t idx : local_indices) {
      pax_detail::AppendFixedElement(slice, idx, out);
    }
    return Status::Ok();
  }

  const uint32_t n = static_cast<uint32_t>(local_indices.size());
  uint64_t running = 0;
  binary_codec::AppendU32Le(out, 0);

  static_assert(pax_detail::kMaxMiniBlockUncompressedBytes <=
                std::numeric_limits<uint32_t>::max());
  for (uint32_t i = 0; i < n; ++i) {
    running += SliceVarlenAt(slice, local_indices[i]).size();
    if (running > pax_detail::kMaxMiniBlockUncompressedBytes) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "PAX encode: varlen Mini-Block payload {} bytes exceeds ceiling {}",
          running, pax_detail::kMaxMiniBlockUncompressedBytes);
    }
    binary_codec::AppendU32Le(out, static_cast<uint32_t>(running));
  }

  for (uint32_t idx : local_indices) {
    const std::string_view sv = SliceVarlenAt(slice, idx);
    out->append(sv.data(), sv.size());
  }

  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Adaptive Dictionary Candidate Builder (Zero-Copy Keys, Bit-Exact FLOAT8)
// -----------------------------------------------------------------------------

struct DictionaryCandidate {
  bool eligible = false;
  std::vector<uint32_t>
      dict_local_indices;       // First occurrence per distinct val
  std::vector<uint64_t> codes;  // Dense code per non-NULL value
  uint8_t code_bit_width = 0;
  size_t encoded_bytes = 0;
};

// Fixed-width 16-byte canonical key for `NUMERIC` / `INTERVAL` / `UUID`
// dictionary deduplication.
struct Raw16Key {
  std::array<uint8_t, 16> bytes{};
  bool operator==(const Raw16Key&) const noexcept = default;
};

struct Raw16Hash {
  using is_avalanching = void;
  size_t operator()(const Raw16Key& k) const noexcept {
    return static_cast<size_t>(HashRawBytes64(k.bytes.data(), 16));
  }
};

[[nodiscard]] DictionaryCandidate BuildDictionaryCandidate(
    const PaxRawColumnSlice& slice, std::span<const uint32_t> non_null_rows,
    size_t max_distinct) {
  DictionaryCandidate cand;
  const size_t n = non_null_rows.size();
  if (n == 0 || max_distinct == 0) {
    return cand;
  }

  cand.codes.reserve(n);
  size_t dict_payload_bytes = 0;

  if (pax_detail::IsVarLenPaxType(slice.type.id)) {
    ankerl::unordered_dense::map<std::string_view, uint32_t,
                                 TransparentStringHash, std::equal_to<>>
        seen;
    seen.reserve(std::min<size_t>(n, max_distinct + 1u));

    for (uint32_t row : non_null_rows) {
      const std::string_view sv = SliceVarlenAt(slice, row);
      auto [it, inserted] = seen.emplace(
          sv, static_cast<uint32_t>(cand.dict_local_indices.size()));
      if (inserted) {
        if (cand.dict_local_indices.size() >= max_distinct) {
          return cand;  // Exceeded cardinality ceiling -> ineligible.
        }
        cand.dict_local_indices.push_back(row);
        dict_payload_bytes += sv.size();
      }
      cand.codes.push_back(it->second);
    }

    dict_payload_bytes += (cand.dict_local_indices.size() + 1u) * 4u;
  } else {
    const size_t elem_bytes = pax_detail::FixedElementBytes(slice.type.id);
    if (elem_bytes <= 8u) {
      ankerl::unordered_dense::map<uint64_t, uint32_t> seen;
      seen.reserve(std::min<size_t>(n, max_distinct + 1u));

      for (uint32_t row : non_null_rows) {
        const uint32_t abs_idx = slice.start_row + row;
        uint64_t key = 0;
        switch (slice.type.id) {
          case TypeId::BOOLEAN:
            key = slice.bools[abs_idx] != 0 ? 1u : 0u;
            break;
          case TypeId::INT4:
          case TypeId::DATE:
            key = static_cast<uint32_t>(slice.i32s[abs_idx]);
            break;
          case TypeId::INT8:
          case TypeId::TIMESTAMP:
          case TypeId::TIMESTAMPTZ:
            key = slice.is_unsigned_u64
                      ? slice.u64s[abs_idx]
                      : static_cast<uint64_t>(slice.i64s[abs_idx]);
            break;
          case TypeId::FLOAT8:
            // Bit-exact `uint64_t` key preserves `-0.0` vs `+0.0` and NaN bits.
            key = slice.u64s[abs_idx];
            break;
          default:
            break;
        }

        auto [it, inserted] = seen.emplace(
            key, static_cast<uint32_t>(cand.dict_local_indices.size()));
        if (inserted) {
          if (cand.dict_local_indices.size() >= max_distinct) {
            return cand;
          }
          cand.dict_local_indices.push_back(row);
        }
        cand.codes.push_back(it->second);
      }
    } else {
      ankerl::unordered_dense::map<Raw16Key, uint32_t, Raw16Hash> seen;
      seen.reserve(std::min<size_t>(n, max_distinct + 1u));

      for (uint32_t row : non_null_rows) {
        const uint32_t abs_idx = slice.start_row + row;
        Raw16Key key;
        if (slice.type.id == TypeId::NUMERIC) {
          const UInt128 u = static_cast<UInt128>(slice.i128s[abs_idx]);
          std::memcpy(key.bytes.data(), &u, 16);
        } else if (slice.type.id == TypeId::INTERVAL) {
          const PgInterval& iv = slice.intervals[abs_idx];
          binary_codec::EncodeU32Le(static_cast<uint32_t>(iv.months),
                                    key.bytes.data());
          binary_codec::EncodeU32Le(static_cast<uint32_t>(iv.days),
                                    key.bytes.data() + 4);
          const uint64_t u = static_cast<uint64_t>(iv.usecs);
          std::memcpy(key.bytes.data() + 8, &u, 8);
        } else {
          key.bytes = slice.uuids[abs_idx].bytes;
        }

        auto [it, inserted] = seen.emplace(
            key, static_cast<uint32_t>(cand.dict_local_indices.size()));
        if (inserted) {
          if (cand.dict_local_indices.size() >= max_distinct) {
            return cand;
          }
          cand.dict_local_indices.push_back(row);
        }
        cand.codes.push_back(it->second);
      }
    }

    dict_payload_bytes = cand.dict_local_indices.size() * elem_bytes;
  }

  const uint32_t dict_size =
      static_cast<uint32_t>(cand.dict_local_indices.size());
  cand.code_bit_width =
      (dict_size <= 1u) ? 0u
                        : static_cast<uint8_t>(std::bit_width(dict_size - 1u));
  cand.encoded_bytes = 4u + dict_payload_bytes + 1u +
                       pax_detail::BitPackedBytes(n, cand.code_bit_width);
  cand.eligible = true;
  return cand;
}

// -----------------------------------------------------------------------------
// Protobuf Enum Mapping Helpers (Confined to `pax_encoder.cpp`)
// -----------------------------------------------------------------------------

pb::PaxEncodingPb ToPbEncoding(PaxEncoding enc) noexcept {
  switch (enc) {
    case PaxEncoding::PLAIN:
      return pb::PAX_ENCODING_PLAIN;
    case PaxEncoding::RLE:
      return pb::PAX_ENCODING_RLE;
    case PaxEncoding::DICTIONARY:
      return pb::PAX_ENCODING_DICTIONARY;
    case PaxEncoding::FOR_BITPACK:
      return pb::PAX_ENCODING_FOR_BITPACK;
    case PaxEncoding::DELTA_BITPACK:
      return pb::PAX_ENCODING_DELTA_BITPACK;
    case PaxEncoding::DELTA_OF_DELTA:
      return pb::PAX_ENCODING_DELTA_OF_DELTA;
    case PaxEncoding::ALP:
      return pb::PAX_ENCODING_ALP;
    case PaxEncoding::CHIMP128:
      return pb::PAX_ENCODING_CHIMP128;
  }
  return pb::PAX_ENCODING_PLAIN;
}

Result<PaxEncoding> FromPbEncoding(pb::PaxEncodingPb enc) {
  switch (enc) {
    case pb::PAX_ENCODING_PLAIN:
      return PaxEncoding::PLAIN;
    case pb::PAX_ENCODING_RLE:
      return PaxEncoding::RLE;
    case pb::PAX_ENCODING_DICTIONARY:
      return PaxEncoding::DICTIONARY;
    case pb::PAX_ENCODING_FOR_BITPACK:
      return PaxEncoding::FOR_BITPACK;
    case pb::PAX_ENCODING_DELTA_BITPACK:
      return PaxEncoding::DELTA_BITPACK;
    case pb::PAX_ENCODING_DELTA_OF_DELTA:
      return PaxEncoding::DELTA_OF_DELTA;
    case pb::PAX_ENCODING_ALP:
      return PaxEncoding::ALP;
    case pb::PAX_ENCODING_CHIMP128:
      return PaxEncoding::CHIMP128;
    default:
      return Status::Errorf(SqlState::DATA_CORRUPTED,
                            "PAX footer: unknown PaxEncodingPb {}",
                            static_cast<int>(enc));
  }
}

pb::PaxCompressionPb ToPbCompression(ColumnarCompression comp) noexcept {
  switch (comp) {
    case ColumnarCompression::NONE:
      return pb::PAX_COMPRESSION_NONE;
    case ColumnarCompression::LZ4:
      return pb::PAX_COMPRESSION_LZ4;
    case ColumnarCompression::ZSTD:
      return pb::PAX_COMPRESSION_ZSTD;
  }
  return pb::PAX_COMPRESSION_NONE;
}

Result<ColumnarCompression> FromPbCompression(pb::PaxCompressionPb comp) {
  switch (comp) {
    case pb::PAX_COMPRESSION_NONE:
      return ColumnarCompression::NONE;
    case pb::PAX_COMPRESSION_LZ4:
      return ColumnarCompression::LZ4;
    case pb::PAX_COMPRESSION_ZSTD:
      return ColumnarCompression::ZSTD;
    default:
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "PAX footer: unknown PaxCompressionPb {}",
                            static_cast<int>(comp));
  }
}

bool IsValidPaxTypeId(uint32_t raw_id) noexcept {
  switch (static_cast<TypeId>(raw_id)) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TEXT:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return true;
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return false;
  }
  return false;
}

// Evaluates a single `PushedColumnPredicate` against one `ColumnZoneMap`.
// Returns `true` iff the entire RowGroup is guaranteed to contain zero matching
// rows and can be safely pruned.
[[nodiscard]] bool PredicatePrunesZoneMap(const PushedColumnPredicate& pred,
                                          const ColumnZoneMap& zm) noexcept {
  switch (pred.op) {
    case ScanPredOp::IS_NULL:
      // Prune strictly when there are zero NULLs in the RowGroup.
      return zm.null_count == 0;

    case ScanPredOp::IS_NOT_NULL:
      // Prune strictly when the RowGroup is all-NULL.
      return !zm.has_non_null;

    case ScanPredOp::EQ: {
      if (pred.literal.IsNull() || !zm.has_non_null) {
        return true;
      }
      if (!zm.has_zone_map || pred.encoded_lo.empty()) {
        return false;
      }
      return pred.encoded_lo < zm.min_encoded_key ||
             pred.encoded_lo > zm.max_encoded_key;
    }

    case ScanPredOp::NE: {
      // `NULL != x` and `x != NULL` are both SQL UNKNOWN (falsy).
      if (pred.literal.IsNull() || !zm.has_non_null) {
        return true;
      }
      if (!zm.has_zone_map || pred.encoded_lo.empty()) {
        return false;
      }
      return zm.min_encoded_key == zm.max_encoded_key &&
             zm.min_encoded_key == pred.encoded_lo;
    }

    case ScanPredOp::LT: {
      if (pred.literal.IsNull() || !zm.has_non_null) {
        return true;
      }
      if (!zm.has_zone_map || pred.encoded_lo.empty()) {
        return false;
      }
      return zm.min_encoded_key >= pred.encoded_lo;
    }

    case ScanPredOp::LE: {
      if (pred.literal.IsNull() || !zm.has_non_null) {
        return true;
      }
      if (!zm.has_zone_map || pred.encoded_lo.empty()) {
        return false;
      }
      return zm.min_encoded_key > pred.encoded_lo;
    }

    case ScanPredOp::GT: {
      if (pred.literal.IsNull() || !zm.has_non_null) {
        return true;
      }
      if (!zm.has_zone_map || pred.encoded_lo.empty()) {
        return false;
      }
      return zm.max_encoded_key <= pred.encoded_lo;
    }

    case ScanPredOp::GE: {
      if (pred.literal.IsNull() || !zm.has_non_null) {
        return true;
      }
      if (!zm.has_zone_map || pred.encoded_lo.empty()) {
        return false;
      }
      return zm.max_encoded_key < pred.encoded_lo;
    }

    case ScanPredOp::BETWEEN: {
      if (pred.literal.IsNull() || pred.literal_hi.IsNull() ||
          !zm.has_non_null) {
        return true;
      }
      if (!pred.encoded_lo.empty() && !pred.encoded_hi.empty() &&
          pred.encoded_lo > pred.encoded_hi) {
        return true;
      }
      if (!zm.has_zone_map || pred.encoded_lo.empty() ||
          pred.encoded_hi.empty()) {
        return false;
      }
      return zm.max_encoded_key < pred.encoded_lo ||
             zm.min_encoded_key > pred.encoded_hi;
    }

    case ScanPredOp::IN_LIST: {
      if (pred.in_values.empty()) {
        return true;
      }

      size_t non_null_literals = 0;
      for (const Value& v : pred.in_values) {
        if (!v.IsNull()) {
          ++non_null_literals;
        }
      }
      if (non_null_literals == 0 || !zm.has_non_null) {
        return true;
      }

      // Only prune via `encoded_in` when every non-NULL literal has an encoded
      // key in `encoded_in`.
      if (!zm.has_zone_map || pred.encoded_in.size() != non_null_literals) {
        return false;
      }

      for (const std::string& key : pred.encoded_in) {
        if (key >= zm.min_encoded_key && key <= zm.max_encoded_key) {
          return false;
        }
      }
      return true;
    }
  }

  return false;
}

// Synthesizes an exact constant `ColumnZoneMap` for an absent column written
// prior to an O(1) `ALTER TABLE ADD COLUMN` evolution.
ColumnZoneMap SynthesizeMissingColumnZoneMap(const ColumnDef& col_def,
                                             uint32_t rg_row_count) {
  ColumnZoneMap zm;
  if (!col_def.missing_default_value.has_value() ||
      col_def.missing_default_value->IsNull()) {
    zm.has_zone_map = false;
    zm.has_non_null = false;
    zm.null_count = rg_row_count;
    return zm;
  }

  std::string enc;
  KeyCodec::EncodeValueAsc(*col_def.missing_default_value, &enc);
  zm.has_non_null = (rg_row_count > 0);
  zm.null_count = 0;
  if (rg_row_count > 0 && enc.size() <= kMaxZoneMapKeyBytes) {
    zm.has_zone_map = true;
    zm.min_encoded_key = enc;
    zm.max_encoded_key = std::move(enc);
  }
  return zm;
}

// Encodes a `SpatialZoneMap` into its nested `SpatialZoneMapPb` submessage.
// Callers only invoke `mutable_spatial_zone_map()` when a spatial summary is
// present, letting proto3 submessage presence (`has_spatial_zone_map()`)
// represent absence directly on the wire.
void EncodeSpatialZoneMapFields(const SpatialZoneMap& zm,
                                pb::SpatialZoneMapPb* pb_zm) {
  pb_zm->set_has_bbox(zm.has_bbox);
  if (zm.has_bbox) {
    pb_zm->set_min_x(zm.bbox.min_x);
    pb_zm->set_min_y(zm.bbox.min_y);
    pb_zm->set_max_x(zm.bbox.max_x);
    pb_zm->set_max_y(zm.bbox.max_y);
  }
  pb_zm->set_uniform_srid(zm.uniform_srid);
  pb_zm->set_has_empty(zm.has_empty);
}

// Decodes and validates an optional nested `SpatialZoneMapPb` submessage.
// When `has_zm` is false, `*out_zm` is reset to its default empty value.
[[nodiscard]] Status DecodeSpatialZoneMapFields(
    bool has_zm, const pb::SpatialZoneMapPb& pb_zm, std::string_view label,
    bool* out_has_zm, SpatialZoneMap* out_zm) {
  *out_has_zm = has_zm;
  *out_zm = SpatialZoneMap{};
  if (!has_zm) {
    return Status::Ok();
  }

  out_zm->has_bbox = pb_zm.has_bbox();
  out_zm->uniform_srid = pb_zm.uniform_srid();
  if (out_zm->uniform_srid != -1 &&
      !IsValidGeometrySrid(out_zm->uniform_srid)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX footer: invalid spatial uniform_srid {} in {}",
                          out_zm->uniform_srid, label);
  }
  out_zm->has_empty = pb_zm.has_empty();
  if (out_zm->has_bbox) {
    const double min_x = pb_zm.min_x();
    const double min_y = pb_zm.min_y();
    const double max_x = pb_zm.max_x();
    const double max_y = pb_zm.max_y();
    if (!std::isfinite(min_x) || !std::isfinite(min_y) ||
        !std::isfinite(max_x) || !std::isfinite(max_y) || min_x > max_x ||
        min_y > max_y) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "PAX footer: invalid spatial bbox in {} ([{}, {}] x [{}, {}])", label,
          min_x, max_x, min_y, max_y);
    }
    out_zm->bbox = BBox2D{min_x, min_y, max_x, max_y};
  }

  return Status::Ok();
}

// Synthesizes the exact `SpatialZoneMap` for an absent `GEOMETRY` column
// written prior to an O(1) `ALTER TABLE ADD COLUMN`. Leaves `*out_has_zm`
// false whenever the table schema is unavailable or the default cannot be
// decoded safely.
void ResolveMissingSpatialZoneMap(uint32_t col_id, uint32_t block_row_count,
                                  const TableCatalogEntry* table,
                                  SpatialZoneMap* out_zm, bool* out_has_zm,
                                  uint32_t* out_null_count) {
  *out_zm = SpatialZoneMap{};
  *out_has_zm = false;
  *out_null_count = block_row_count;

  if (table == nullptr) {
    return;
  }
  for (const ColumnDef& col_def : table->columns) {
    if (col_def.col_id != col_id) {
      continue;
    }
    if (!col_def.missing_default_value.has_value() ||
        col_def.missing_default_value->IsNull()) {
      *out_has_zm = true;
      *out_null_count = block_row_count;
      return;
    }
    if (col_def.missing_default_value->Type().id != TypeId::GEOMETRY) {
      return;
    }
    auto hdr_res = geometry_codec::ReadHeader(
        col_def.missing_default_value->GetGeometryBytes());
    if (!hdr_res.ok()) {
      return;
    }
    const GeometryHeader& hdr = hdr_res.value();
    *out_null_count = 0;
    if (block_row_count > 0) {
      out_zm->uniform_srid = hdr.srid;
      if (hdr.is_empty()) {
        out_zm->has_empty = true;
      } else {
        out_zm->has_bbox = true;
        out_zm->bbox = hdr.bbox;
      }
    }
    *out_has_zm = true;
    return;
  }
}

void ResolveRowGroupSpatialZoneMap(const RowGroupMeta& rg, uint32_t col_id,
                                   const TableCatalogEntry* table,
                                   SpatialZoneMap* out_zm, bool* out_has_zm,
                                   uint32_t* out_null_count) {
  const ColumnChunkMeta* col = rg.FindColumn(col_id);
  if (col != nullptr) {
    *out_has_zm = col->zone_map.has_spatial_zone_map;
    *out_zm = col->zone_map.spatial_zone_map;
    *out_null_count = col->zone_map.null_count;
    return;
  }
  ResolveMissingSpatialZoneMap(col_id, rg.row_count, table, out_zm, out_has_zm,
                               out_null_count);
}

void ResolveMiniBlockSpatialZoneMap(const RowGroupMeta& rg, uint32_t mb_idx,
                                    uint32_t col_id,
                                    const TableCatalogEntry* table,
                                    SpatialZoneMap* out_zm, bool* out_has_zm,
                                    uint32_t* out_null_count) {
  const uint64_t mb_start = static_cast<uint64_t>(mb_idx) * rg.mini_block_rows;
  const uint32_t mb_row_count = static_cast<uint32_t>(
      std::min<uint64_t>(rg.mini_block_rows, rg.row_count - mb_start));
  const ColumnChunkMeta* col = rg.FindColumn(col_id);
  if (col != nullptr) {
    if (mb_idx >= col->mini_blocks.size()) {
      *out_zm = SpatialZoneMap{};
      *out_has_zm = false;
      *out_null_count = mb_row_count;
      return;
    }
    const MiniBlockMeta& mb = col->mini_blocks[mb_idx];
    *out_has_zm = mb.has_spatial_zone_map;
    *out_zm = mb.spatial_zone_map;
    *out_null_count = mb.null_count;
    return;
  }
  ResolveMissingSpatialZoneMap(col_id, mb_row_count, table, out_zm, out_has_zm,
                               out_null_count);
}

template <typename ResolveFn>
[[nodiscard]] bool TwoPhaseSpatialPrune(
    std::span<const PushedSpatialPredicate> pushed_spatial_predicates,
    ResolveFn&& resolve_fn) {
  if (pushed_spatial_predicates.empty()) {
    return false;
  }

  // Phase 1: verify ALL fault-safety parity gates first so no disjoint
  // predicate can suppress another predicate's `22023` or `22012` error.
  for (const PushedSpatialPredicate& sp : pushed_spatial_predicates) {
    SpatialZoneMap zm{};
    bool has_zm = false;
    uint32_t null_count = 0;
    resolve_fn(sp.col_id, &zm, &has_zm, &null_count);
    if (!SpatialZoneMapPassesParityGates(zm, has_zm, null_count, sp)) {
      return false;
    }
  }

  // Phase 2: prune if ANY predicate is disjoint on this block.
  for (const PushedSpatialPredicate& sp : pushed_spatial_predicates) {
    SpatialZoneMap zm{};
    bool has_zm = false;
    uint32_t null_count = 0;
    resolve_fn(sp.col_id, &zm, &has_zm, &null_count);
    if (SpatialZoneMapIsDisjoint(zm, sp)) {
      return true;
    }
  }

  return false;
}

}  // namespace

// =============================================================================
// Mini-Block Encoder
// =============================================================================

Result<EncodedMiniBlock> EncodePaxMiniBlock(
    const PaxRawColumnSlice& slice, ColumnarCompression compression,
    int zstd_level, std::optional<PaxEncoding> forced_encoding,
    bool enable_ts_codecs) {
  EncodedMiniBlock result;
  result.meta.row_count = slice.row_count;

  if (slice.row_count == 0) {
    result.meta.null_count = 0;
    result.meta.encoding = PaxEncoding::PLAIN;
    result.meta.compression = ColumnarCompression::NONE;
    result.meta.uncompressed_size = 0;
    result.meta.compressed_size = 0;
    result.meta.checksum_xxh3 = HashBytes64(std::string_view{});
    return result;
  }

  // Step 1: Collect dense non-NULL row indices and count NULLs.
  std::vector<uint32_t> non_null_rows;
  non_null_rows.reserve(slice.row_count);
  uint32_t null_count = 0;

  for (uint32_t i = 0; i < slice.row_count; ++i) {
    if (IsRowValid(slice, i)) {
      non_null_rows.push_back(i);
    } else {
      ++null_count;
    }
  }

  result.meta.null_count = null_count;

  // All-NULL Mini-Block: omit both validity bitmap and value payload completely
  // (`0` bytes on disk).
  if (non_null_rows.empty()) {
    result.meta.encoding = PaxEncoding::PLAIN;
    result.meta.compression = ColumnarCompression::NONE;
    result.meta.uncompressed_size = 0;
    result.meta.compressed_size = 0;
    result.meta.checksum_xxh3 = HashBytes64(std::string_view{});
    return result;
  }

  const size_t n = non_null_rows.size();
  const bool is_varlen = pax_detail::IsVarLenPaxType(slice.type.id);
  const size_t elem_bytes = pax_detail::FixedElementBytes(slice.type.id);

  // Compute exact `PLAIN` byte size as the baseline for adaptive selection.
  size_t plain_size = 0;
  if (is_varlen) {
    plain_size = (n + 1u) * 4u;
    for (uint32_t r : non_null_rows) {
      plain_size += SliceVarlenAt(slice, r).size();
    }
  } else {
    plain_size = n * elem_bytes;
  }

  // Step 2: Analyze RLE runs in a single linear pass.
  std::vector<uint32_t> rle_val_rows;
  std::vector<uint32_t> rle_run_lens;
  size_t rle_varlen_bytes = 0;
  {
    uint32_t cur_row = non_null_rows[0];
    uint32_t cur_len = 1;
    for (size_t i = 1; i < n; ++i) {
      if (ElementsBitEqual(slice, cur_row, non_null_rows[i])) {
        ++cur_len;
      } else {
        rle_val_rows.push_back(cur_row);
        rle_run_lens.push_back(cur_len);
        if (is_varlen) {
          rle_varlen_bytes += SliceVarlenAt(slice, cur_row).size();
        }
        cur_row = non_null_rows[i];
        cur_len = 1;
      }
    }
    rle_val_rows.push_back(cur_row);
    rle_run_lens.push_back(cur_len);
    if (is_varlen) {
      rle_varlen_bytes += SliceVarlenAt(slice, cur_row).size();
    }
  }

  const size_t num_runs = rle_val_rows.size();
  const size_t rle_val_bytes = is_varlen
                                   ? ((num_runs + 1u) * 4u + rle_varlen_bytes)
                                   : (num_runs * elem_bytes);
  const size_t rle_size = 4u + num_runs * 4u + rle_val_bytes;

  // Step 3: Analyze `DELTA_BITPACK`, `FOR_BITPACK`, and (when Stage 3B time-
  // series codecs are enabled) `DELTA_OF_DELTA` for integer-like types.
  const bool int_bitpackable =
      pax_detail::IsBitpackableIntType(slice.type.id) || slice.is_unsigned_u64;
  bool is_monotonic = false;
  uint8_t delta_bw = 64;
  size_t delta_size = std::numeric_limits<size_t>::max();
  uint64_t for_min_u64 = 0;
  uint8_t for_bw = 64;
  size_t for_size = std::numeric_limits<size_t>::max();

  std::vector<uint64_t> dense_int_u64;
  pax_ts::DeltaOfDeltaAnalysis dod_analysis;

  if (int_bitpackable && n >= 2u) {
    is_monotonic = true;
    uint64_t max_delta = 0;

    const bool need_dod =
        (n >= pax_ts::kDeltaOfDeltaMinRows) &&
        (enable_ts_codecs || (forced_encoding.has_value() &&
                              *forced_encoding == PaxEncoding::DELTA_OF_DELTA));
    if (need_dod) {
      dense_int_u64.resize(n);
    }

    if (slice.is_unsigned_u64) {
      uint64_t prev = ReadIntAsU64(slice, non_null_rows[0]);
      if (need_dod) {
        dense_int_u64[0] = prev;
      }
      uint64_t min_v = prev;
      uint64_t max_v = prev;
      for (size_t i = 1; i < n; ++i) {
        const uint64_t cur = ReadIntAsU64(slice, non_null_rows[i]);
        if (need_dod) {
          dense_int_u64[i] = cur;
        }
        if (cur < min_v)
          min_v = cur;
        if (cur > max_v)
          max_v = cur;
        if (is_monotonic) {
          if (cur < prev) {
            is_monotonic = false;
          } else {
            const uint64_t d = cur - prev;
            if (d > max_delta)
              max_delta = d;
          }
        }
        prev = cur;
      }
      for_min_u64 = min_v;
      const uint64_t range = max_v - min_v;
      for_bw = (range == 0) ? 0u : static_cast<uint8_t>(std::bit_width(range));
    } else {
      int64_t prev =
          static_cast<int64_t>(ReadIntAsU64(slice, non_null_rows[0]));
      if (need_dod) {
        dense_int_u64[0] = static_cast<uint64_t>(prev);
      }
      int64_t min_v = prev;
      int64_t max_v = prev;
      for (size_t i = 1; i < n; ++i) {
        const int64_t cur =
            static_cast<int64_t>(ReadIntAsU64(slice, non_null_rows[i]));
        if (need_dod) {
          dense_int_u64[i] = static_cast<uint64_t>(cur);
        }
        if (cur < min_v)
          min_v = cur;
        if (cur > max_v)
          max_v = cur;
        if (is_monotonic) {
          if (cur < prev) {
            is_monotonic = false;
          } else {
            const uint64_t d =
                static_cast<uint64_t>(cur) - static_cast<uint64_t>(prev);
            if (d > max_delta)
              max_delta = d;
          }
        }
        prev = cur;
      }
      for_min_u64 = static_cast<uint64_t>(min_v);
      const uint64_t range =
          static_cast<uint64_t>(max_v) - static_cast<uint64_t>(min_v);
      for_bw = (range == 0) ? 0u : static_cast<uint8_t>(std::bit_width(range));
    }

    for_size = 9u + pax_detail::BitPackedBytes(n, for_bw);
    if (is_monotonic) {
      delta_bw = (max_delta == 0)
                     ? 0u
                     : static_cast<uint8_t>(std::bit_width(max_delta));
      delta_size = 9u + pax_detail::BitPackedBytes(n - 1u, delta_bw);
    }
    if (need_dod) {
      dod_analysis = pax_ts::AnalyzeDeltaOfDelta(dense_int_u64);
    }
  }

  // Helper materializing dense `FLOAT8` bit patterns on demand for `ALP` and
  // `CHIMP128`.
  std::vector<uint64_t> dense_f64_bits;
  auto ensure_dense_f64 = [&]() -> std::span<const uint64_t> {
    if (dense_f64_bits.empty() && slice.type.id == TypeId::FLOAT8) {
      dense_f64_bits.resize(n);
      for (size_t i = 0; i < n; ++i) {
        dense_f64_bits[i] = slice.u64s[slice.start_row + non_null_rows[i]];
      }
    }
    return dense_f64_bits;
  };

  // Step 4: Choose encoding (either forced for testing or unified byte-cost
  // competition across `RLE`, `DICTIONARY`, integer bitpackers, and Stage 3B
  // time-series codecs `DELTA_OF_DELTA` / `ALP` / `CHIMP128`).
  PaxEncoding chosen = PaxEncoding::PLAIN;
  DictionaryCandidate dict_cand;
  std::string preencoded_ts_payload;

  if (forced_encoding.has_value()) {
    switch (*forced_encoding) {
      case PaxEncoding::PLAIN:
        chosen = PaxEncoding::PLAIN;
        break;
      case PaxEncoding::RLE:
        chosen = PaxEncoding::RLE;
        break;
      case PaxEncoding::DICTIONARY:
        dict_cand = BuildDictionaryCandidate(slice, non_null_rows, n);
        chosen =
            dict_cand.eligible ? PaxEncoding::DICTIONARY : PaxEncoding::PLAIN;
        break;
      case PaxEncoding::FOR_BITPACK:
        chosen = (int_bitpackable && n >= 2u) ? PaxEncoding::FOR_BITPACK
                                              : PaxEncoding::PLAIN;
        break;
      case PaxEncoding::DELTA_BITPACK:
        chosen = (int_bitpackable && n >= 2u && is_monotonic)
                     ? PaxEncoding::DELTA_BITPACK
                     : PaxEncoding::PLAIN;
        break;
      case PaxEncoding::DELTA_OF_DELTA:
        chosen = (int_bitpackable && dod_analysis.eligible)
                     ? PaxEncoding::DELTA_OF_DELTA
                     : PaxEncoding::PLAIN;
        break;
      case PaxEncoding::ALP: {
        if (slice.type.id == TypeId::FLOAT8 && n >= pax_ts::kAlpMinRows &&
            n <= pax_ts::kAlpMaxRows &&
            pax_ts::TryEncodeAlp(ensure_dense_f64(),
                                 /*allow_all_exceptions=*/true,
                                 &preencoded_ts_payload)) {
          chosen = PaxEncoding::ALP;
        } else {
          chosen = PaxEncoding::PLAIN;
        }
        break;
      }
      case PaxEncoding::CHIMP128: {
        if (slice.type.id == TypeId::FLOAT8 && n >= pax_ts::kChimp128MinRows &&
            pax_ts::EncodeChimp128(ensure_dense_f64(),
                                   &preencoded_ts_payload)) {
          chosen = PaxEncoding::CHIMP128;
        } else {
          chosen = PaxEncoding::PLAIN;
        }
        break;
      }
    }
  } else if (slice.type.id == TypeId::VECTOR ||
             slice.type.id == TypeId::GEOMETRY) {
    // High-entropy float32 embedding / WKB geometry payloads use direct `PLAIN`
    // encoding so flush paths skip ineffective RLE / dictionary passes.
    chosen = PaxEncoding::PLAIN;
  } else {
    // Fast dominant RLE path (constant or heavily run-length columns).
    const bool rle_eligible =
        (n >= 4u) && (num_runs <= n / 4u) && (rle_size < plain_size);
    if (rle_eligible) {
      chosen = PaxEncoding::RLE;
    } else {
      // Unified byte-cost competition starting from `PLAIN`.
      size_t best_bytes = plain_size;

      const size_t dict_cap = std::min<size_t>(4096u, n / 2u);
      if (n >= 4u && dict_cap >= 1u) {
        dict_cand = BuildDictionaryCandidate(slice, non_null_rows, dict_cap);
        if (dict_cand.eligible && dict_cand.encoded_bytes < best_bytes) {
          chosen = PaxEncoding::DICTIONARY;
          best_bytes = dict_cand.encoded_bytes;
        }
      }

      if (int_bitpackable && n >= 2u) {
        PaxEncoding int_best = PaxEncoding::PLAIN;
        size_t int_best_bytes = plain_size;

        if (is_monotonic && delta_size <= for_size &&
            delta_size < int_best_bytes) {
          int_best = PaxEncoding::DELTA_BITPACK;
          int_best_bytes = delta_size;
        } else if (for_size < int_best_bytes) {
          int_best = PaxEncoding::FOR_BITPACK;
          int_best_bytes = for_size;
        }

        // Prefer `DELTA_OF_DELTA` over `DELTA_BITPACK` when it saves at least
        // 5% (`dod_bytes <= 0.95 * delta_bytes`), and over `FOR_BITPACK` /
        // `PLAIN` whenever strictly smaller.
        if (enable_ts_codecs && dod_analysis.eligible) {
          const bool beats_delta =
              (int_best != PaxEncoding::DELTA_BITPACK) ||
              (dod_analysis.encoded_bytes * 100u <= delta_size * 95u);
          if (beats_delta && dod_analysis.encoded_bytes < int_best_bytes) {
            int_best = PaxEncoding::DELTA_OF_DELTA;
            int_best_bytes = dod_analysis.encoded_bytes;
          }
        }

        if (int_best != PaxEncoding::PLAIN && int_best_bytes < best_bytes) {
          chosen = int_best;
          best_bytes = int_best_bytes;
        }
      } else if (enable_ts_codecs && slice.type.id == TypeId::FLOAT8 &&
                 n >= pax_ts::kChimp128MinRows) {
        std::span<const uint64_t> f64_bits = ensure_dense_f64();
        std::string alp_buf;
        const bool alp_ok =
            (n <= pax_ts::kAlpMaxRows) &&
            pax_ts::TryEncodeAlp(f64_bits, /*allow_all_exceptions=*/false,
                                 &alp_buf);

        // Skip `CHIMP128` trial when `ALP` already compresses below `30%` of
        // `PLAIN` (`>= 3.3x`), saving encoding CPU on decimal telemetry.
        std::string chimp_buf;
        const bool try_chimp =
            !alp_ok || (alp_buf.size() * 100u > plain_size * 30u);
        const bool chimp_ok =
            try_chimp && pax_ts::EncodeChimp128(f64_bits, &chimp_buf);

        // Compare each candidate against `best_bytes` (`DICTIONARY`/`PLAIN`)
        // first so the 10% decode-speed tie-break for vectorized `ALP` never
        // discards a winning `CHIMP128` in favor of a losing `ALP`.
        const bool alp_beats = alp_ok && alp_buf.size() < best_bytes;
        const bool chimp_beats = chimp_ok && chimp_buf.size() < best_bytes;

        PaxEncoding fp_best = PaxEncoding::PLAIN;
        std::string* fp_buf = nullptr;
        if (alp_beats && chimp_beats) {
          if (alp_buf.size() * 100u <= chimp_buf.size() * 110u) {
            fp_best = PaxEncoding::ALP;
            fp_buf = &alp_buf;
          } else {
            fp_best = PaxEncoding::CHIMP128;
            fp_buf = &chimp_buf;
          }
        } else if (alp_beats) {
          fp_best = PaxEncoding::ALP;
          fp_buf = &alp_buf;
        } else if (chimp_beats) {
          fp_best = PaxEncoding::CHIMP128;
          fp_buf = &chimp_buf;
        }

        if (fp_buf != nullptr) {
          chosen = fp_best;
          best_bytes = fp_buf->size();
          preencoded_ts_payload = std::move(*fp_buf);
        }
      }
    }
  }

  // Step 5: Assemble uncompressed Mini-Block payload `[optional validity bitmap
  // | encoded non-NULL values]`.
  std::string raw;
  const bool emit_bitmap = (null_count > 0 && null_count < slice.row_count);
  const size_t bitmap_bytes =
      emit_bitmap ? pax_detail::ValidityBitmapBytes(slice.row_count) : 0u;
  raw.reserve(bitmap_bytes + std::min(plain_size, size_t{65536}));

  if (emit_bitmap) {
    raw.resize(bitmap_bytes, '\0');
    for (uint32_t i = 0; i < slice.row_count; ++i) {
      if (IsRowValid(slice, i)) {
        raw[i >> 3u] = static_cast<char>(static_cast<uint8_t>(raw[i >> 3u]) |
                                         static_cast<uint8_t>(1u << (i & 7u)));
      }
    }
  }

  switch (chosen) {
    case PaxEncoding::PLAIN:
      if (Status st = EncodePlainValues(slice, non_null_rows, &raw); !st.ok()) {
        return st;
      }
      break;

    case PaxEncoding::RLE: {
      binary_codec::AppendU32Le(&raw, static_cast<uint32_t>(num_runs));
      for (uint32_t len : rle_run_lens) {
        binary_codec::AppendU32Le(&raw, len);
      }
      if (Status st = EncodePlainValues(slice, rle_val_rows, &raw); !st.ok()) {
        return st;
      }
      break;
    }

    case PaxEncoding::DICTIONARY: {
      binary_codec::AppendU32Le(
          &raw, static_cast<uint32_t>(dict_cand.dict_local_indices.size()));
      if (Status st =
              EncodePlainValues(slice, dict_cand.dict_local_indices, &raw);
          !st.ok()) {
        return st;
      }
      raw.push_back(static_cast<char>(dict_cand.code_bit_width));
      pax_detail::BitPackU64(dict_cand.codes, dict_cand.code_bit_width, &raw);
      break;
    }

    case PaxEncoding::FOR_BITPACK: {
      binary_codec::AppendU64Le(&raw, for_min_u64);
      raw.push_back(static_cast<char>(for_bw));
      std::vector<uint64_t> offsets(n);
      for (size_t i = 0; i < n; ++i) {
        offsets[i] = ReadIntAsU64(slice, non_null_rows[i]) - for_min_u64;
      }
      pax_detail::BitPackU64(offsets, for_bw, &raw);
      break;
    }

    case PaxEncoding::DELTA_BITPACK: {
      uint64_t prev = ReadIntAsU64(slice, non_null_rows[0]);
      binary_codec::AppendU64Le(&raw, prev);
      raw.push_back(static_cast<char>(delta_bw));
      std::vector<uint64_t> deltas(n - 1u);
      for (size_t i = 1; i < n; ++i) {
        const uint64_t cur = ReadIntAsU64(slice, non_null_rows[i]);
        deltas[i - 1u] = cur - prev;
        prev = cur;
      }
      pax_detail::BitPackU64(deltas, delta_bw, &raw);
      break;
    }

    case PaxEncoding::DELTA_OF_DELTA:
      pax_ts::EncodeDeltaOfDelta(dense_int_u64, dod_analysis.bit_width, &raw);
      break;

    case PaxEncoding::ALP:
    case PaxEncoding::CHIMP128:
      raw.append(preencoded_ts_payload);
      break;
  }

  if (raw.size() > pax_detail::kMaxMiniBlockUncompressedBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX encode: Mini-Block uncompressed payload {} bytes exceeds limit {}",
        raw.size(), pax_detail::kMaxMiniBlockUncompressedBytes);
  }

  // Step 6: Conditional outer compression (< 95% threshold; stricter < 90%
  // threshold for high-entropy float32 `VECTOR` blocks so SIMD scans avoid
  // decompression CPU overhead when compression gains are negligible) and XXH3.
  ColumnarCompression actual_comp = ColumnarCompression::NONE;
  pax_detail::ApplyOuterCompression(raw, compression, zstd_level,
                                    &result.payload, &actual_comp);
  if (slice.type.id == TypeId::VECTOR &&
      actual_comp != ColumnarCompression::NONE &&
      result.payload.size() * 10u >= raw.size() * 9u) {
    result.payload = raw;
    actual_comp = ColumnarCompression::NONE;
  }

  if (result.payload.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX encode: compressed Mini-Block exceeds 4 GiB");
  }

  result.meta.encoding = chosen;
  result.meta.compression = actual_comp;
  result.meta.uncompressed_size = static_cast<uint32_t>(raw.size());
  result.meta.compressed_size = static_cast<uint32_t>(result.payload.size());
  result.meta.checksum_xxh3 = HashBytes64(result.payload);
  return result;
}

// =============================================================================
// Protobuf Footer Serialization (`columnar/proto/columnar.pb.h`)
// =============================================================================

Result<std::string> EncodePaxFooter(const PaxSegmentFooter& footer) {
  if (footer.order_by_col_ids.size() != footer.order_by_desc.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX footer: order_by_col_ids count {} != order_by_desc count {}",
        footer.order_by_col_ids.size(), footer.order_by_desc.size());
  }

  pb::PaxSegmentFooterPb msg;
  msg.set_format_version(footer.format_version);
  msg.set_segment_id(footer.segment_id);
  msg.set_table_id(footer.table_id);
  msg.set_storage_id(footer.storage_id);
  msg.set_schema_version(footer.schema_version);
  msg.set_total_rows(footer.total_rows);
  msg.set_min_commit_ts(footer.min_commit_ts);
  msg.set_max_commit_ts(footer.max_commit_ts);

  for (uint32_t col_id : footer.order_by_col_ids) {
    msg.add_order_by_col_ids(col_id);
  }
  for (bool desc : footer.order_by_desc) {
    msg.add_order_by_desc(desc);
  }
  msg.set_is_sorted(footer.is_sorted);
  msg.set_uses_ledger_commit_ts(footer.uses_ledger_commit_ts);

  for (const RowGroupMeta& rg : footer.row_groups) {
    auto* rg_pb = msg.add_row_groups();
    rg_pb->set_row_group_id(rg.row_group_id);
    rg_pb->set_row_count(rg.row_count);
    rg_pb->set_base_row_id(rg.base_row_id);
    rg_pb->set_mini_block_rows(rg.mini_block_rows);

    for (const ColumnChunkMeta& col : rg.columns) {
      auto* col_pb = rg_pb->add_columns();
      col_pb->set_col_id(col.col_id);
      col_pb->set_type_id(static_cast<uint32_t>(col.type_id));

      auto* zm_pb = col_pb->mutable_zone_map();
      zm_pb->set_has_zone_map(col.zone_map.has_zone_map);
      zm_pb->set_has_non_null(col.zone_map.has_non_null);
      zm_pb->set_null_count(col.zone_map.null_count);
      if (col.zone_map.has_zone_map) {
        zm_pb->set_min_encoded_key(col.zone_map.min_encoded_key);
        zm_pb->set_max_encoded_key(col.zone_map.max_encoded_key);
      }
      if (col.zone_map.has_spatial_zone_map) {
        EncodeSpatialZoneMapFields(col.zone_map.spatial_zone_map,
                                   zm_pb->mutable_spatial_zone_map());
      }

      for (const MiniBlockMeta& mb : col.mini_blocks) {
        auto* mb_pb = col_pb->add_mini_blocks();
        mb_pb->set_offset(mb.offset);
        mb_pb->set_compressed_size(mb.compressed_size);
        mb_pb->set_uncompressed_size(mb.uncompressed_size);
        mb_pb->set_row_count(mb.row_count);
        mb_pb->set_null_count(mb.null_count);
        mb_pb->set_encoding(ToPbEncoding(mb.encoding));
        mb_pb->set_compression(ToPbCompression(mb.compression));
        mb_pb->set_checksum_xxh3(mb.checksum_xxh3);
        if (mb.has_spatial_zone_map) {
          EncodeSpatialZoneMapFields(mb.spatial_zone_map,
                                     mb_pb->mutable_spatial_zone_map());
        }
      }
    }
  }

  std::string out;
  if (!msg.SerializeToString(&out)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX footer: Protobuf serialization failed");
  }
  return out;
}

Result<PaxSegmentFooter> DecodePaxFooter(std::string_view footer_bytes) {
  if (footer_bytes.size() >
      static_cast<size_t>(std::numeric_limits<int>::max())) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX footer: oversized Protobuf payload");
  }

  pb::PaxSegmentFooterPb msg;
  if (!msg.ParseFromArray(footer_bytes.data(),
                          static_cast<int>(footer_bytes.size()))) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX footer: corrupt Protobuf payload");
  }

  if (msg.format_version() != kPaxFormatVersion) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX footer: unsupported format_version {}",
                          msg.format_version());
  }

  if (msg.order_by_col_ids_size() != msg.order_by_desc_size()) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "PAX footer: order_by_col_ids count {} != order_by_desc count {}",
        msg.order_by_col_ids_size(), msg.order_by_desc_size());
  }

  PaxSegmentFooter out;
  out.format_version = msg.format_version();
  out.segment_id = msg.segment_id();
  out.table_id = msg.table_id();
  out.storage_id = msg.storage_id();
  out.schema_version = static_cast<uint16_t>(msg.schema_version());
  out.total_rows = msg.total_rows();
  out.min_commit_ts = msg.min_commit_ts();
  out.max_commit_ts = msg.max_commit_ts();

  out.order_by_col_ids.reserve(
      static_cast<size_t>(msg.order_by_col_ids_size()));
  for (uint32_t col_id : msg.order_by_col_ids()) {
    out.order_by_col_ids.push_back(col_id);
  }
  out.order_by_desc.reserve(static_cast<size_t>(msg.order_by_desc_size()));
  for (bool desc : msg.order_by_desc()) {
    out.order_by_desc.push_back(desc);
  }
  out.is_sorted = msg.is_sorted();
  out.uses_ledger_commit_ts = msg.uses_ledger_commit_ts();

  out.row_groups.reserve(static_cast<size_t>(msg.row_groups_size()));
  for (const auto& rg_pb : msg.row_groups()) {
    RowGroupMeta rg;
    rg.row_group_id = rg_pb.row_group_id();
    rg.row_count = rg_pb.row_count();
    rg.base_row_id = rg_pb.base_row_id();
    rg.mini_block_rows = rg_pb.mini_block_rows();
    if (rg.row_count > 0 && rg.mini_block_rows == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PAX footer: mini_block_rows cannot be 0");
    }

    rg.columns.reserve(static_cast<size_t>(rg_pb.columns_size()));
    for (const auto& col_pb : rg_pb.columns()) {
      if (!IsValidPaxTypeId(col_pb.type_id())) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "PAX footer: invalid TypeId {} for col_id {}",
                              col_pb.type_id(), col_pb.col_id());
      }

      ColumnChunkMeta col;
      col.col_id = col_pb.col_id();
      col.type_id = static_cast<TypeId>(col_pb.type_id());

      const auto& zm_pb = col_pb.zone_map();
      col.zone_map.has_zone_map = zm_pb.has_zone_map();
      col.zone_map.has_non_null = zm_pb.has_non_null();
      col.zone_map.null_count = zm_pb.null_count();
      if (col.zone_map.has_zone_map) {
        col.zone_map.min_encoded_key = zm_pb.min_encoded_key();
        col.zone_map.max_encoded_key = zm_pb.max_encoded_key();
      }
      if (Status st = DecodeSpatialZoneMapFields(
              zm_pb.has_spatial_zone_map(), zm_pb.spatial_zone_map(),
              "RowGroup ColumnZoneMap", &col.zone_map.has_spatial_zone_map,
              &col.zone_map.spatial_zone_map);
          !st.ok()) {
        return st;
      }

      col.mini_blocks.reserve(static_cast<size_t>(col_pb.mini_blocks_size()));
      for (const auto& mb_pb : col_pb.mini_blocks()) {
        auto enc = FromPbEncoding(mb_pb.encoding());
        if (!enc.ok()) {
          return enc.status();
        }
        auto comp = FromPbCompression(mb_pb.compression());
        if (!comp.ok()) {
          return comp.status();
        }

        MiniBlockMeta mb;
        mb.offset = mb_pb.offset();
        mb.compressed_size = mb_pb.compressed_size();
        mb.uncompressed_size = mb_pb.uncompressed_size();
        mb.row_count = mb_pb.row_count();
        mb.null_count = mb_pb.null_count();
        mb.encoding = enc.value();
        mb.compression = comp.value();
        mb.checksum_xxh3 = mb_pb.checksum_xxh3();
        if (Status st = DecodeSpatialZoneMapFields(
                mb_pb.has_spatial_zone_map(), mb_pb.spatial_zone_map(),
                "MiniBlockMeta", &mb.has_spatial_zone_map,
                &mb.spatial_zone_map);
            !st.ok()) {
          return st;
        }
        col.mini_blocks.push_back(mb);
      }

      rg.columns.push_back(std::move(col));
    }

    out.row_groups.push_back(std::move(rg));
  }

  return out;
}

// =============================================================================
// Exact RowGroup ZoneMap & RuntimeFilter Pruning
// =============================================================================

ZoneMapPruneResult EvaluateZoneMapPruning(
    const RowGroupMeta& rg,
    std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs,
    const TableCatalogEntry* table,
    std::span<const PushedSpatialPredicate> pushed_spatial_predicates) {
  // 1. Evaluate pushed single-column predicates against RowGroup ZoneMaps.
  for (const PushedColumnPredicate& pred : pushed_predicates) {
    const ColumnChunkMeta* col = rg.FindColumn(pred.col_id);
    if (col != nullptr) {
      if (PredicatePrunesZoneMap(pred, col->zone_map)) {
        return ZoneMapPruneResult::PRUNED_BY_PREDICATE;
      }
      continue;
    }

    // Column absent from this historical `.pax` segment (O(1) `ADD COLUMN`).
    // Never falsely prune unless we have the table schema to synthesize its
    // exact frozen `missing_default_value` ZoneMap.
    if (table != nullptr) {
      for (const ColumnDef& col_def : table->columns) {
        if (col_def.col_id == pred.col_id) {
          const ColumnZoneMap synth_zm =
              SynthesizeMissingColumnZoneMap(col_def, rg.row_count);
          if (PredicatePrunesZoneMap(pred, synth_zm)) {
            return ZoneMapPruneResult::PRUNED_BY_PREDICATE;
          }
          break;
        }
      }
    }
  }

  // 2. Evaluate pushed HashJoin Runtime Filters.
  for (const PushedRuntimeFilter& rf : pushed_rfs) {
    if (rf.always_false) {
      return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
    }

    if (rf.col_id == PushedRuntimeFilter::kCompositeColSentinel) {
      continue;
    }

    const ColumnZoneMap* zm_ptr = nullptr;
    ColumnZoneMap synth_zm;

    const ColumnChunkMeta* col = rg.FindColumn(rf.col_id);
    if (col != nullptr) {
      zm_ptr = &col->zone_map;
    } else if (table != nullptr) {
      for (const ColumnDef& col_def : table->columns) {
        if (col_def.col_id == rf.col_id) {
          synth_zm = SynthesizeMissingColumnZoneMap(col_def, rg.row_count);
          zm_ptr = &synth_zm;
          break;
        }
      }
    }

    if (zm_ptr == nullptr) {
      continue;
    }

    // Inner/semi Runtime Filters only match non-NULL keys, so an all-NULL
    // RowGroup can always be pruned regardless of min/max key bounds.
    if (!zm_ptr->has_non_null) {
      return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
    }

    if (!rf.encoded_min_key.has_value() && !rf.encoded_max_key.has_value()) {
      continue;
    }

    if (zm_ptr->has_zone_map) {
      if (rf.encoded_min_key.has_value() &&
          zm_ptr->max_encoded_key < *rf.encoded_min_key) {
        return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
      }
      if (rf.encoded_max_key.has_value() &&
          zm_ptr->min_encoded_key > *rf.encoded_max_key) {
        return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
      }
    }
  }

  // 3. Two-phase evaluation of pushed spatial ZoneMap predicates.
  if (TwoPhaseSpatialPrune(pushed_spatial_predicates,
                           [&](uint32_t col_id, SpatialZoneMap* out_zm,
                               bool* out_has_zm, uint32_t* out_null_count) {
                             ResolveRowGroupSpatialZoneMap(rg, col_id, table,
                                                           out_zm, out_has_zm,
                                                           out_null_count);
                           })) {
    return ZoneMapPruneResult::PRUNED_BY_PREDICATE;
  }

  return ZoneMapPruneResult::KEEP;
}

bool EvaluateMiniBlockSpatialPruning(
    const RowGroupMeta& rg, uint32_t mb_idx,
    std::span<const PushedSpatialPredicate> pushed_spatial_predicates,
    const TableCatalogEntry* table) {
  if (pushed_spatial_predicates.empty() || mb_idx >= rg.MiniBlockCount()) {
    return false;
  }

  return TwoPhaseSpatialPrune(pushed_spatial_predicates,
                              [&](uint32_t col_id, SpatialZoneMap* out_zm,
                                  bool* out_has_zm, uint32_t* out_null_count) {
                                ResolveMiniBlockSpatialZoneMap(
                                    rg, mb_idx, col_id, table, out_zm,
                                    out_has_zm, out_null_count);
                              });
}

ZoneMapPruneResult EvaluateSegmentZoneMapPruning(
    const PaxSegmentFooter& footer,
    std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs,
    const TableCatalogEntry* table) {
  // Check unconditional always-false Runtime Filters first.
  for (const PushedRuntimeFilter& rf : pushed_rfs) {
    if (rf.always_false) {
      return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
    }
  }

  if (!footer.is_sorted || footer.order_by_col_ids.empty() ||
      footer.row_groups.empty()) {
    return ZoneMapPruneResult::KEEP;
  }

  const uint32_t lead_col_id = footer.order_by_col_ids[0];

  // Quick exit if no predicate or Runtime Filter targets `lead_col_id`.
  bool any_relevant = false;
  for (const PushedColumnPredicate& pred : pushed_predicates) {
    if (pred.col_id == lead_col_id) {
      any_relevant = true;
      break;
    }
  }
  if (!any_relevant) {
    for (const PushedRuntimeFilter& rf : pushed_rfs) {
      if (rf.col_id == lead_col_id) {
        any_relevant = true;
        break;
      }
    }
  }
  if (!any_relevant) {
    return ZoneMapPruneResult::KEEP;
  }

  // Synthesize exact segment-wide ZoneMap across all non-empty RowGroups for
  // `lead_col_id`. An all-NULL RowGroup has `has_non_null == false` and does
  // not widen non-NULL `[min, max]`, whereas any RowGroup with non-NULL values
  // whose ZoneMap was dropped (key > 128B) disables min/max pruning while
  // keeping exact `has_non_null` and `null_count`.
  uint64_t total_nulls = 0;
  bool any_non_null = false;
  bool all_non_null_rgs_have_zm = true;
  bool saw_non_empty_rg = false;
  std::string seg_min;
  std::string seg_max;

  const ColumnDef* missing_col_def = nullptr;
  if (table != nullptr) {
    for (const ColumnDef& col_def : table->columns) {
      if (col_def.col_id == lead_col_id) {
        missing_col_def = &col_def;
        break;
      }
    }
  }

  for (const RowGroupMeta& rg : footer.row_groups) {
    if (rg.row_count == 0) {
      continue;
    }
    saw_non_empty_rg = true;

    ColumnZoneMap synth_zm;
    const ColumnZoneMap* zm = nullptr;
    if (const ColumnChunkMeta* col = rg.FindColumn(lead_col_id);
        col != nullptr) {
      zm = &col->zone_map;
    } else if (missing_col_def != nullptr) {
      synth_zm = SynthesizeMissingColumnZoneMap(*missing_col_def, rg.row_count);
      zm = &synth_zm;
    } else {
      // Cannot safely bound an absent column without catalog default metadata.
      return ZoneMapPruneResult::KEEP;
    }

    total_nulls += zm->null_count;
    if (zm->has_non_null) {
      if (!zm->has_zone_map) {
        all_non_null_rgs_have_zm = false;
      } else if (!any_non_null) {
        seg_min = zm->min_encoded_key;
        seg_max = zm->max_encoded_key;
      } else {
        if (zm->min_encoded_key < seg_min) {
          seg_min = zm->min_encoded_key;
        }
        if (zm->max_encoded_key > seg_max) {
          seg_max = zm->max_encoded_key;
        }
      }
      any_non_null = true;
    }
  }

  if (!saw_non_empty_rg) {
    return ZoneMapPruneResult::KEEP;
  }

  ColumnZoneMap seg_zm;
  seg_zm.has_non_null = any_non_null;
  seg_zm.null_count = static_cast<uint32_t>(
      std::min<uint64_t>(total_nulls, std::numeric_limits<uint32_t>::max()));
  seg_zm.has_zone_map = (any_non_null && all_non_null_rgs_have_zm);
  if (seg_zm.has_zone_map) {
    seg_zm.min_encoded_key = std::move(seg_min);
    seg_zm.max_encoded_key = std::move(seg_max);
  }

  for (const PushedColumnPredicate& pred : pushed_predicates) {
    if (pred.col_id != lead_col_id) {
      continue;
    }
    if (PredicatePrunesZoneMap(pred, seg_zm)) {
      return ZoneMapPruneResult::PRUNED_BY_PREDICATE;
    }
  }

  for (const PushedRuntimeFilter& rf : pushed_rfs) {
    if (rf.col_id != lead_col_id) {
      continue;
    }
    if (!seg_zm.has_non_null) {
      return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
    }
    if (seg_zm.has_zone_map) {
      if (rf.encoded_min_key.has_value() &&
          seg_zm.max_encoded_key < *rf.encoded_min_key) {
        return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
      }
      if (rf.encoded_max_key.has_value() &&
          seg_zm.min_encoded_key > *rf.encoded_max_key) {
        return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
      }
    }
  }

  return ZoneMapPruneResult::KEEP;
}

ZoneMapPruneResult EvaluateLedgerBoundsPruning(
    bool is_sorted, uint32_t order_by_col_id, std::string_view min_order_key,
    std::string_view max_order_key,
    std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs) {
  for (const PushedRuntimeFilter& rf : pushed_rfs) {
    if (rf.always_false) {
      return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
    }
  }

  if (!is_sorted || order_by_col_id == 0 || min_order_key.empty() ||
      max_order_key.empty() || min_order_key > max_order_key) {
    return ZoneMapPruneResult::KEEP;
  }

  // Construct a conservative ZoneMap representing the segment's non-NULL range
  // while assuming SQL NULLs may exist (`null_count = 1`), so `IS NULL` is
  // never falsely pruned before opening the segment.
  ColumnZoneMap seg_zm;
  seg_zm.has_zone_map = true;
  seg_zm.has_non_null = true;
  seg_zm.null_count = 1;
  seg_zm.min_encoded_key.assign(min_order_key.data(), min_order_key.size());
  seg_zm.max_encoded_key.assign(max_order_key.data(), max_order_key.size());

  for (const PushedColumnPredicate& pred : pushed_predicates) {
    if (pred.col_id != order_by_col_id) {
      continue;
    }
    // Pre-open ledger metadata does not track `null_count`; strictly skip
    // nullability predicates and only evaluate comparisons that yield falsy
    // UNKNOWN on SQL NULL.
    if (pred.op == ScanPredOp::IS_NULL || pred.op == ScanPredOp::IS_NOT_NULL) {
      continue;
    }
    if (PredicatePrunesZoneMap(pred, seg_zm)) {
      return ZoneMapPruneResult::PRUNED_BY_PREDICATE;
    }
  }

  for (const PushedRuntimeFilter& rf : pushed_rfs) {
    if (rf.col_id != order_by_col_id) {
      continue;
    }
    if (rf.encoded_min_key.has_value() &&
        seg_zm.max_encoded_key < *rf.encoded_min_key) {
      return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
    }
    if (rf.encoded_max_key.has_value() &&
        seg_zm.min_encoded_key > *rf.encoded_max_key) {
      return ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER;
    }
  }

  return ZoneMapPruneResult::KEEP;
}

}  // namespace rocksql
