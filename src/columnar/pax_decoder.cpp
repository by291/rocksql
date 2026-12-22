// =============================================================================
// columnar/pax_decoder.cpp — Hoisted PAX Mini-Block Decoders
// =============================================================================
//
// Implements dense-index mapping for validity bitmaps and pushdown
// selections, hoisted fixed-width/bit-packed decoders, and public PAX
// Mini-Block decode entrypoints (zero LZ4/ZSTD/Protobuf header dependencies).
// =============================================================================

#include "columnar/pax_codec.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "columnar/pax_codec_internal.hpp"
#include "columnar/pax_ts_codecs.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/composite_codec.hpp"
#include "common/vector/type_traits.hpp"

namespace rocksql {
namespace {

// Decodes a single fixed-width element from little-endian bytes `p` into
// `TypeTraits<Tid>::VectorStorageType` for hoisted typed decode loops.
template <TypeId Tid>
[[nodiscard]] inline typename TypeTraits<Tid>::VectorStorageType DecodeFixedAt(
    const uint8_t* p) noexcept {
  if constexpr (Tid == TypeId::BOOLEAN) {
    return (p[0] != 0) ? uint8_t{1} : uint8_t{0};
  } else if constexpr (Tid == TypeId::INT4 || Tid == TypeId::DATE) {
    return static_cast<int32_t>(pax_detail::LoadU32Le(p));
  } else if constexpr (Tid == TypeId::INT8 || Tid == TypeId::TIMESTAMP ||
                       Tid == TypeId::TIMESTAMPTZ) {
    return static_cast<int64_t>(pax_detail::LoadU64Le(p));
  } else if constexpr (Tid == TypeId::FLOAT8) {
    return std::bit_cast<double>(pax_detail::LoadU64Le(p));
  } else if constexpr (Tid == TypeId::NUMERIC) {
    if constexpr (pax_detail::kIsLittleEndian) {
      Int128 v = 0;
      std::memcpy(&v, p, sizeof(v));
      return v;
    } else {
      return static_cast<Int128>(pax_detail::DecodeU128Le(p));
    }
  } else if constexpr (Tid == TypeId::INTERVAL) {
    // Explicit field decode ensures PgInterval never relies on struct padding
    // or host endianness.
    PgInterval iv;
    iv.months = static_cast<int32_t>(pax_detail::LoadU32Le(p));
    iv.days = static_cast<int32_t>(pax_detail::LoadU32Le(p + 4));
    iv.usecs = static_cast<int64_t>(pax_detail::LoadU64Le(p + 8));
    return iv;
  } else if constexpr (Tid == TypeId::UUID) {
    PgUuid u;
    std::memcpy(u.bytes.data(), p, 16);
    return u;
  } else {
    static_assert(TypeTraits<Tid>::kIsFixedWidth,
                  "DecodeFixedAt requires a fixed-width TypeId");
    return {};
  }
}

template <TypeId Tid>
[[nodiscard]] consteval bool CanBulkMemcpyPlainFixed() noexcept {
  if constexpr (Tid == TypeId::UUID) {
    return true;
  } else if constexpr (pax_detail::kIsLittleEndian) {
    return Tid == TypeId::INT4 || Tid == TypeId::DATE || Tid == TypeId::INT8 ||
           Tid == TypeId::TIMESTAMP || Tid == TypeId::TIMESTAMPTZ ||
           Tid == TypeId::FLOAT8 || Tid == TypeId::NUMERIC;
  } else {
    return false;
  }
}

// Writes one decoded variable-length cell (`TEXT`, `BYTEA`, `JSONB`, `ARRAY`,
// `STRUCT`) into `out_vec` at slot `out_slot`.
[[nodiscard]] Status WriteVarlenElementToVector(const LogicalType& col_type,
                                                std::string_view cell,
                                                Vector* out_vec,
                                                uint32_t out_slot) {
  if (col_type.IsVarLenBytes()) {
    out_vec->GetData<std::string_view>()[out_slot] = out_vec->AddString(cell);
    return Status::Ok();
  }

  if (col_type.IsComposite()) {
    auto decoded = DecodeCompositeCell(col_type, cell);
    if (!decoded.ok()) {
      return decoded.status();
    }
    out_vec->SetValue(out_slot, decoded.value());
    return Status::Ok();
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "PAX decode: unexpected varlen type {}",
                        col_type.Name());
}

// -----------------------------------------------------------------------------
// Mini-Block Dense-Index Mapping for Optional Null Bitmaps & Selections
// -----------------------------------------------------------------------------

struct RowMapping {
  uint32_t out_count = 0;
  // Points into `scratch->slot_to_dense` when `!is_identity`.
  // When `is_identity` is true (`null_count == 0` and selection is absent or
  // empty), slot `k` maps directly to dense index `k` and `slot_to_dense` is
  // untouched.
  const uint32_t* slot_to_dense = nullptr;
  bool is_identity = false;
  bool has_nulls = false;
};

[[nodiscard]] Status ValidateSelectionBounds(
    uint32_t row_count, const SelectionVector* optional_sel,
    uint32_t sel_count) {
  if (optional_sel == nullptr) {
    return Status::Ok();
  }

  if (!optional_sel->empty()) {
    if (sel_count > optional_sel->size()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "PAX decode: sel_count {} exceeds SelectionVector size {}", sel_count,
          optional_sel->size());
    }
    for (uint32_t k = 0; k < sel_count; ++k) {
      if (optional_sel->indices[k] >= row_count) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PAX decode: SelectionVector index out of Mini-Block bounds");
      }
    }
    return Status::Ok();
  }

  if (sel_count > row_count) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PAX decode: identity sel_count exceeds Mini-Block row_count");
  }
  return Status::Ok();
}

[[nodiscard]] Status BuildRowMapping(
    const MiniBlockMeta& meta, const uint8_t* raw_data, size_t raw_size,
    const SelectionVector* optional_sel, uint32_t sel_count,
    PaxDecodeScratch* scratch, RowMapping* out_map, size_t* payload_offset) {
  const uint32_t row_count = meta.row_count;
  const uint32_t null_count = meta.null_count;
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();

  if (null_count > row_count) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX decode: Mini-Block null_count > row_count");
  }

  if (Status st = ValidateSelectionBounds(row_count, optional_sel, sel_count);
      !st.ok()) {
    return st;
  }

  const uint32_t non_null_count = row_count - null_count;
  const bool has_bitmap = (null_count > 0 && null_count < row_count);
  const size_t bitmap_bytes =
      has_bitmap ? pax_detail::ValidityBitmapBytes(row_count) : 0u;

  if (raw_size < bitmap_bytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX decode: truncated Mini-Block validity bitmap");
  }

  *payload_offset = bitmap_bytes;

  // Determine which Mini-Block rows are requested.
  const bool use_sel = (optional_sel != nullptr);
  const uint32_t out_n = use_sel ? sel_count : row_count;
  out_map->out_count = out_n;
  out_map->slot_to_dense = nullptr;
  out_map->is_identity = false;
  out_map->has_nulls = false;

  if (!has_bitmap) {
    // Either all non-NULL (`null_count == 0`) or all NULL (`null_count ==
    // row_count`).
    if (null_count == row_count) {
      out_map->has_nulls = (out_n > 0);
      scratch->slot_to_dense.assign(out_n, kNull);
      out_map->slot_to_dense = scratch->slot_to_dense.data();
      return Status::Ok();
    }

    if (!use_sel || optional_sel->empty()) {
      out_map->is_identity = true;
      return Status::Ok();
    }

    scratch->slot_to_dense.resize(out_n);
    if (out_n > 0) {
      std::memcpy(scratch->slot_to_dense.data(), optional_sel->indices.data(),
                  static_cast<size_t>(out_n) * sizeof(uint32_t));
    }
    out_map->slot_to_dense = scratch->slot_to_dense.data();
    return Status::Ok();
  }

  // Decode the compact validity bitmap into a row -> dense non-NULL index
  // lookup table, verifying exact `non_null_count` consistency.
  scratch->row_to_dense.assign(row_count, kNull);
  uint32_t* row_to_dense = scratch->row_to_dense.data();
  uint32_t running_dense = 0;
  const uint32_t full_bytes = row_count >> 3u;
  for (uint32_t b = 0; b < full_bytes; ++b) {
    const uint8_t mask = raw_data[b];
    const uint32_t base = b << 3u;
    if (mask == 0xFFu) {
      for (uint32_t bit = 0; bit < 8u; ++bit) {
        row_to_dense[base + bit] = running_dense++;
      }
    } else if (mask != 0) {
      for (uint32_t bit = 0; bit < 8u; ++bit) {
        if ((mask & (1u << bit)) != 0) {
          row_to_dense[base + bit] = running_dense++;
        }
      }
    }
  }
  for (uint32_t r = full_bytes << 3u; r < row_count; ++r) {
    if (((raw_data[r >> 3u] >> (r & 7u)) & 1u) != 0) {
      row_to_dense[r] = running_dense++;
    }
  }

  if (running_dense != non_null_count) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX decode: validity bitmap valid count {} != expected {}",
        running_dense, non_null_count);
  }

  scratch->slot_to_dense.resize(out_n);
  uint32_t* dst = scratch->slot_to_dense.data();
  out_map->slot_to_dense = dst;
  if (!use_sel || optional_sel->empty()) {
    if (out_n > 0) {
      std::memcpy(dst, row_to_dense,
                  static_cast<size_t>(out_n) * sizeof(uint32_t));
      for (uint32_t k = 0; k < out_n; ++k) {
        if (dst[k] == kNull) {
          out_map->has_nulls = true;
          break;
        }
      }
    }
    return Status::Ok();
  }

  const uint32_t* sel_idx = optional_sel->indices.data();
  bool any_null = false;
  for (uint32_t k = 0; k < out_n; ++k) {
    const uint32_t d = row_to_dense[sel_idx[k]];
    dst[k] = d;
    if (d == kNull) {
      any_null = true;
    }
  }
  out_map->has_nulls = any_null;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Hoisted Fixed-Width & Bit-Packed Mini-Block Decoders
// -----------------------------------------------------------------------------

template <TypeId Tid>
void DecodePlainFixedTyped(const uint8_t* payload, const RowMapping& row_map,
                           Vector* out_vec) {
  using StorageT = typename TypeTraits<Tid>::VectorStorageType;
  constexpr size_t kElemBytes = TypeTraits<Tid>::kFixedByteSize;
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();
  const uint32_t out_n = row_map.out_count;

  StorageT* dst = out_vec->GetData<StorageT>();
  if (row_map.is_identity) {
    if constexpr (CanBulkMemcpyPlainFixed<Tid>()) {
      std::memcpy(dst, payload, static_cast<size_t>(out_n) * kElemBytes);
    } else {
      for (uint32_t k = 0; k < out_n; ++k) {
        dst[k] =
            DecodeFixedAt<Tid>(payload + static_cast<size_t>(k) * kElemBytes);
      }
    }
    return;
  }

  const uint32_t* s2d = row_map.slot_to_dense;
  if (!row_map.has_nulls) {
    for (uint32_t k = 0; k < out_n; ++k) {
      dst[k] = DecodeFixedAt<Tid>(payload +
                                  static_cast<size_t>(s2d[k]) * kElemBytes);
    }
    return;
  }

  ValidityMask& validity = out_vec->validity();
  for (uint32_t k = 0; k < out_n; ++k) {
    const uint32_t d = s2d[k];
    if (d == kNull) {
      validity.SetInvalid(k);
    } else {
      dst[k] =
          DecodeFixedAt<Tid>(payload + static_cast<size_t>(d) * kElemBytes);
    }
  }
}

template <TypeId Tid>
void DecodeRleFixedIdentityTyped(const uint8_t* run_lens_ptr, uint32_t num_runs,
                                 const uint8_t* val_ptr, uint32_t out_n,
                                 Vector* out_vec) {
  using StorageT = typename TypeTraits<Tid>::VectorStorageType;
  constexpr size_t kElemBytes = TypeTraits<Tid>::kFixedByteSize;
  StorageT* dst = out_vec->GetData<StorageT>();

  uint32_t pos = 0;
  for (uint32_t r = 0; r < num_runs && pos < out_n; ++r) {
    const uint32_t run_len =
        pax_detail::LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
    const uint32_t take = std::min(run_len, out_n - pos);
    const StorageT val =
        DecodeFixedAt<Tid>(val_ptr + static_cast<size_t>(r) * kElemBytes);
    std::fill_n(dst + pos, take, val);
    pos += take;
  }
}

template <TypeId Tid>
void DecodeRleFixedMappedTyped(const uint8_t* val_ptr,
                               const uint32_t* dense_to_run,
                               const RowMapping& row_map, Vector* out_vec) {
  using StorageT = typename TypeTraits<Tid>::VectorStorageType;
  constexpr size_t kElemBytes = TypeTraits<Tid>::kFixedByteSize;
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();
  const uint32_t out_n = row_map.out_count;

  StorageT* dst = out_vec->GetData<StorageT>();
  const uint32_t* s2d = row_map.slot_to_dense;
  if (!row_map.has_nulls) {
    for (uint32_t k = 0; k < out_n; ++k) {
      const uint32_t run_idx = dense_to_run[s2d[k]];
      dst[k] = DecodeFixedAt<Tid>(val_ptr +
                                  static_cast<size_t>(run_idx) * kElemBytes);
    }
    return;
  }

  ValidityMask& validity = out_vec->validity();
  for (uint32_t k = 0; k < out_n; ++k) {
    const uint32_t d = s2d[k];
    if (d == kNull) {
      validity.SetInvalid(k);
    } else {
      const uint32_t run_idx = dense_to_run[d];
      dst[k] = DecodeFixedAt<Tid>(val_ptr +
                                  static_cast<size_t>(run_idx) * kElemBytes);
    }
  }
}

template <TypeId Tid, bool CheckBounds>
[[nodiscard]] Status DecodeDictFixedTyped(const uint8_t* dict_ptr,
                                          uint32_t dict_size,
                                          const uint64_t* codes,
                                          const RowMapping& row_map,
                                          Vector* out_vec) {
  using StorageT = typename TypeTraits<Tid>::VectorStorageType;
  constexpr size_t kElemBytes = TypeTraits<Tid>::kFixedByteSize;
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();
  const uint32_t out_n = row_map.out_count;

  StorageT* dst = out_vec->GetData<StorageT>();
  if (row_map.is_identity) {
    for (uint32_t k = 0; k < out_n; ++k) {
      const uint64_t code = codes[k];
      if constexpr (CheckBounds) {
        if (code >= dict_size) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: DICTIONARY code out of range");
        }
      }
      dst[k] =
          DecodeFixedAt<Tid>(dict_ptr + static_cast<size_t>(code) * kElemBytes);
    }
    return Status::Ok();
  }

  const uint32_t* s2d = row_map.slot_to_dense;
  if (!row_map.has_nulls) {
    for (uint32_t k = 0; k < out_n; ++k) {
      const uint64_t code = codes[s2d[k]];
      if constexpr (CheckBounds) {
        if (code >= dict_size) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: DICTIONARY code out of range");
        }
      }
      dst[k] =
          DecodeFixedAt<Tid>(dict_ptr + static_cast<size_t>(code) * kElemBytes);
    }
    return Status::Ok();
  }

  ValidityMask& validity = out_vec->validity();
  for (uint32_t k = 0; k < out_n; ++k) {
    const uint32_t d = s2d[k];
    if (d == kNull) {
      validity.SetInvalid(k);
    } else {
      const uint64_t code = codes[d];
      if constexpr (CheckBounds) {
        if (code >= dict_size) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: DICTIONARY code out of range");
        }
      }
      dst[k] =
          DecodeFixedAt<Tid>(dict_ptr + static_cast<size_t>(code) * kElemBytes);
    }
  }
  return Status::Ok();
}

// Decodes `PLAIN` byte-slice varlen values (`TEXT`/`BYTEA`/`JSONB`) directly
// into `out_vec`'s `StringHeap`, using a single bulk `AllocateBytes` +
// `std::memcpy` on the identity path.
void DecodePlainVarlenBytes(const pax_detail::ParsedVarlenPlain& parsed,
                            const RowMapping& row_map, Vector* out_vec) {
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();
  const uint32_t out_n = row_map.out_count;
  std::string_view* str_dst = out_vec->GetData<std::string_view>();
  StringHeap& heap = out_vec->GetStringHeapMutable();

  if (row_map.is_identity) {
    const uint32_t copy_bytes =
        (out_n == parsed.count)
            ? parsed.total_bytes
            : pax_detail::LoadU32Le(parsed.offsets_ptr +
                                    static_cast<size_t>(out_n) * 4u);
    if (copy_bytes == 0) {
      std::fill_n(str_dst, out_n, std::string_view{""});
      return;
    }

    char* bulk = heap.AllocateBytes(copy_bytes);
    std::memcpy(bulk, parsed.flat_bytes, copy_bytes);

    uint32_t prev = 0;
    const uint8_t* offsets = parsed.offsets_ptr;
    for (uint32_t k = 0; k < out_n; ++k) {
      const uint32_t cur =
          pax_detail::LoadU32Le(offsets + static_cast<size_t>(k + 1u) * 4u);
      str_dst[k] = std::string_view(bulk + prev, cur - prev);
      prev = cur;
    }
    return;
  }

  const uint32_t* s2d = row_map.slot_to_dense;
  if (!row_map.has_nulls) {
    for (uint32_t k = 0; k < out_n; ++k) {
      str_dst[k] = heap.AddString(parsed.At(s2d[k]));
    }
    return;
  }

  ValidityMask& validity = out_vec->validity();
  for (uint32_t k = 0; k < out_n; ++k) {
    const uint32_t d = s2d[k];
    if (d == kNull) {
      validity.SetInvalid(k);
    } else {
      str_dst[k] = heap.AddString(parsed.At(d));
    }
  }
}

// Decodes `DICTIONARY` byte-slice varlen values (`TEXT`/`BYTEA`/`JSONB`),
// interning dictionary strings into `out_vec`'s `StringHeap` once per distinct
// entry via `ws->dict_views_buf` instead of copying once per row.
template <bool CheckBounds>
[[nodiscard]] Status DecodeDictVarlenBytesTyped(
    const pax_detail::ParsedVarlenPlain& parsed_dict, uint32_t dict_size,
    const uint64_t* codes, const RowMapping& row_map, PaxDecodeScratch* ws,
    Vector* out_vec) {
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();
  const uint32_t out_n = row_map.out_count;
  std::string_view* str_dst = out_vec->GetData<std::string_view>();
  StringHeap& heap = out_vec->GetStringHeapMutable();

  if (row_map.is_identity || dict_size <= out_n) {
    ws->dict_views_buf.resize(dict_size);
    std::string_view* dict_views = ws->dict_views_buf.data();
    for (uint32_t i = 0; i < dict_size; ++i) {
      dict_views[i] = heap.AddString(parsed_dict.At(i));
    }

    if (row_map.is_identity) {
      for (uint32_t k = 0; k < out_n; ++k) {
        const uint64_t code = codes[k];
        if constexpr (CheckBounds) {
          if (code >= dict_size) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "PAX decode: DICTIONARY code out of range");
          }
        }
        str_dst[k] = dict_views[code];
      }
      return Status::Ok();
    }

    const uint32_t* s2d = row_map.slot_to_dense;
    if (!row_map.has_nulls) {
      for (uint32_t k = 0; k < out_n; ++k) {
        const uint64_t code = codes[s2d[k]];
        if constexpr (CheckBounds) {
          if (code >= dict_size) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "PAX decode: DICTIONARY code out of range");
          }
        }
        str_dst[k] = dict_views[code];
      }
      return Status::Ok();
    }

    ValidityMask& validity = out_vec->validity();
    for (uint32_t k = 0; k < out_n; ++k) {
      const uint32_t d = s2d[k];
      if (d == kNull) {
        validity.SetInvalid(k);
      } else {
        const uint64_t code = codes[d];
        if constexpr (CheckBounds) {
          if (code >= dict_size) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "PAX decode: DICTIONARY code out of range");
          }
        }
        str_dst[k] = dict_views[code];
      }
    }
    return Status::Ok();
  }

  // Sparse selection (`out_n < dict_size`): intern only referenced dictionary
  // entries lazily (`data() == nullptr` sentinel, because
  // `StringHeap::AddString` always returns a non-null `.data()` pointer).
  ws->dict_views_buf.assign(dict_size, std::string_view{});
  std::string_view* dict_views = ws->dict_views_buf.data();
  const uint32_t* s2d = row_map.slot_to_dense;
  ValidityMask* validity = row_map.has_nulls ? &out_vec->validity() : nullptr;
  for (uint32_t k = 0; k < out_n; ++k) {
    const uint32_t d = s2d[k];
    if (d == kNull) {
      validity->SetInvalid(k);
      continue;
    }
    const uint64_t code = codes[d];
    if constexpr (CheckBounds) {
      if (code >= dict_size) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: DICTIONARY code out of range");
      }
    }
    std::string_view& cached = dict_views[code];
    if (cached.data() == nullptr) {
      cached = heap.AddString(parsed_dict.At(static_cast<uint32_t>(code)));
    }
    str_dst[k] = cached;
  }
  return Status::Ok();
}

struct BitpackedHeader {
  uint64_t base_val = 0;
  uint8_t bit_width = 0;
  const uint8_t* stream = nullptr;
  size_t stream_avail = 0;
};

[[nodiscard]] Status ParseAndValidateBitpacked(PaxEncoding encoding,
                                               const uint8_t* payload,
                                               size_t avail,
                                               uint32_t non_null_count,
                                               BitpackedHeader* out_hdr) {
  if (non_null_count == 0) {
    return Status::Ok();
  }
  if (avail < 9u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX decode: truncated bit-packed header");
  }

  const uint64_t base_val = pax_detail::LoadU64Le(payload);
  const uint8_t bit_width = payload[8];
  if (bit_width > 64u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX decode: invalid bit_width {} > 64", bit_width);
  }

  const size_t packed_count = (encoding == PaxEncoding::FOR_BITPACK)
                                  ? static_cast<size_t>(non_null_count)
                                  : static_cast<size_t>(non_null_count - 1u);
  const size_t needed = pax_detail::BitPackedBytes(packed_count, bit_width);
  if (avail - 9u < needed) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX decode: truncated bit-packed stream (need {} bytes, got {})",
        needed, avail - 9u);
  }

  out_hdr->base_val = base_val;
  out_hdr->bit_width = bit_width;
  out_hdr->stream = payload + 9u;
  out_hdr->stream_avail = avail - 9u;
  return Status::Ok();
}

template <typename DstT>
[[nodiscard]] inline DstT CastU64ToDst(uint64_t v) noexcept {
  if constexpr (std::is_same_v<DstT, uint64_t>) {
    return v;
  } else if constexpr (std::is_same_v<DstT, int64_t>) {
    return static_cast<int64_t>(v);
  } else if constexpr (std::is_same_v<DstT, int32_t>) {
    return static_cast<int32_t>(static_cast<int64_t>(v));
  } else {
    static_assert(sizeof(DstT) == 0, "Unsupported CastU64ToDst type");
    return DstT{};
  }
}

// Fuses `FOR_BITPACK` (`base + offset`) or `DELTA_BITPACK` (prefix sum)
// directly into `dst[0 .. out_count - 1]` with zero intermediate vector.
template <typename DstT>
void UnpackBitpackedToPtr(PaxEncoding encoding, const BitpackedHeader& hdr,
                          uint32_t out_count, DstT* dst) {
  if (out_count == 0) {
    return;
  }

  const uint64_t base_val = hdr.base_val;
  const DstT base_dst = CastU64ToDst<DstT>(base_val);

  if (hdr.bit_width == 0) {
    std::fill_n(dst, out_count, base_dst);
    return;
  }

  if (encoding == PaxEncoding::FOR_BITPACK) {
    pax_detail::BitUnpackStream(
        hdr.stream, hdr.stream_avail, out_count, hdr.bit_width,
        [dst, base_val](size_t i, uint64_t offset) {
          dst[i] = CastU64ToDst<DstT>(base_val + offset);
        });
    return;
  }

  // `DELTA_BITPACK`: `base_val` is `vals[0]`, followed by `out_count - 1`
  // non-negative deltas.
  dst[0] = base_dst;
  if (out_count > 1u) {
    uint64_t cur = base_val;
    pax_detail::BitUnpackStream(hdr.stream, hdr.stream_avail, out_count - 1u,
                                hdr.bit_width,
                                [dst, &cur](size_t i, uint64_t delta) {
                                  cur += delta;
                                  dst[i + 1u] = CastU64ToDst<DstT>(cur);
                                });
  }
}

// Scatters dense `uint64_t` integer values into `out_vec` according to
// non-identity `row_map` (used by `FOR_BITPACK` and `DELTA_BITPACK`).
template <typename DstT>
void ScatterBitpackedTyped(const uint64_t* dense_vals,
                           const RowMapping& row_map, Vector* out_vec) {
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();
  const uint32_t out_n = row_map.out_count;
  const uint32_t* s2d = row_map.slot_to_dense;
  DstT* dst = out_vec->GetData<DstT>();

  if (!row_map.has_nulls) {
    for (uint32_t k = 0; k < out_n; ++k) {
      dst[k] = CastU64ToDst<DstT>(dense_vals[s2d[k]]);
    }
    return;
  }

  ValidityMask& validity = out_vec->validity();
  for (uint32_t k = 0; k < out_n; ++k) {
    const uint32_t d = s2d[k];
    if (d == kNull) {
      validity.SetInvalid(k);
    } else {
      dst[k] = CastU64ToDst<DstT>(dense_vals[d]);
    }
  }
}

[[nodiscard]] Status ScatterBitpackedIntsToVector(
    const LogicalType& col_type, std::span<const uint64_t> dense_vals,
    const RowMapping& row_map, Vector* out_vec) {
  out_vec->Reset(row_map.out_count);

  if (col_type.id == TypeId::INT4 || col_type.id == TypeId::DATE) {
    ScatterBitpackedTyped<int32_t>(dense_vals.data(), row_map, out_vec);
    return Status::Ok();
  }

  if (col_type.id == TypeId::INT8 || col_type.id == TypeId::TIMESTAMP ||
      col_type.id == TypeId::TIMESTAMPTZ) {
    ScatterBitpackedTyped<int64_t>(dense_vals.data(), row_map, out_vec);
    return Status::Ok();
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "PAX decode: bit-packed integer encoding invalid for "
                        "column type {}",
                        col_type.Name());
}

// Scatters dense `double` values into `out_vec` according to non-identity
// `row_map` (used by `ALP` and `CHIMP128`).
void ScatterDoublesToVector(std::span<const double> dense_vals,
                            const RowMapping& row_map, Vector* out_vec) {
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();
  const uint32_t out_n = row_map.out_count;
  const uint32_t* s2d = row_map.slot_to_dense;
  out_vec->Reset(out_n);
  double* dst = out_vec->GetData<double>();

  if (!row_map.has_nulls) {
    for (uint32_t k = 0; k < out_n; ++k) {
      dst[k] = dense_vals[s2d[k]];
    }
    return;
  }

  ValidityMask& validity = out_vec->validity();
  for (uint32_t k = 0; k < out_n; ++k) {
    const uint32_t d = s2d[k];
    if (d == kNull) {
      validity.SetInvalid(k);
    } else {
      dst[k] = dense_vals[d];
    }
  }
}

// Computes the minimum dense prefix length needed to satisfy `row_map` on a
// non-identity (`NULL` or `SelectionVector`) scan (`0` if all requested rows
// are `NULL` or `out_count == 0`).
[[nodiscard]] uint32_t RequiredDenseEmitCount(
    const RowMapping& row_map) noexcept {
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();
  uint32_t max_dense = 0;
  bool any_non_null = false;
  for (uint32_t k = 0; k < row_map.out_count; ++k) {
    const uint32_t d = row_map.slot_to_dense[k];
    if (d != kNull) {
      if (!any_non_null || d > max_dense) {
        max_dense = d;
        any_non_null = true;
      }
    }
  }
  return any_non_null ? (max_dense + 1u) : 0u;
}

}  // namespace

// =============================================================================
// Mini-Block Decoders
// =============================================================================

// Writes one decoded varlen cell (`TEXT`/`BYTEA`/`JSONB` via hoisted `str_dst`
// + `str_heap`, or `ARRAY`/`STRUCT` via `DecodeCompositeCell`) into `out_vec`
// at `out_slot`.
[[nodiscard]] inline Status WriteVarlenCell(
    const LogicalType& col_type, std::string_view cell, Vector* out_vec,
    std::string_view* str_dst, StringHeap* str_heap, uint32_t out_slot) {
  if (str_dst != nullptr) {
    str_dst[out_slot] = str_heap->AddString(cell);
    return Status::Ok();
  }
  return WriteVarlenElementToVector(col_type, cell, out_vec, out_slot);
}

Status DecodePaxMiniBlockToVector(const MiniBlockMeta& meta,
                                  const LogicalType& col_type,
                                  std::string_view stored_bytes,
                                  Vector* out_vec,
                                  const SelectionVector* optional_sel,
                                  uint32_t sel_count,
                                  PaxDecodeScratch* scratch) {
  if (out_vec == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DecodePaxMiniBlockToVector: null output vector");
  }
  if (out_vec->type() != col_type) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "DecodePaxMiniBlockToVector: output vector type {} != column type {}",
        out_vec->type().Name(), col_type.Name());
  }

  if (Status st =
          ValidateSelectionBounds(meta.row_count, optional_sel, sel_count);
      !st.ok()) {
    return st;
  }

  const uint32_t out_n = (optional_sel != nullptr) ? sel_count : meta.row_count;
  if (out_n == 0) {
    out_vec->Reset(0);
    return Status::Ok();
  }

  // All-NULL fast path (0 bytes stored on disk).
  if (meta.null_count == meta.row_count) {
    if (stored_bytes.size() != meta.compressed_size) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PAX decode: all-NULL Mini-Block byte length mismatch");
    }
    const uint64_t actual_xxh3 = HashBytes64(stored_bytes);
    if (actual_xxh3 != meta.checksum_xxh3) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PAX decode: all-NULL Mini-Block checksum mismatch");
    }

    out_vec->Reset(out_n);
    ValidityMask& validity = out_vec->validity();
    for (uint32_t k = 0; k < out_n; ++k) {
      validity.SetInvalid(k);
    }
    return Status::Ok();
  }

  PaxDecodeScratch local_scratch;
  PaxDecodeScratch* ws = (scratch != nullptr) ? scratch : &local_scratch;
  std::unique_ptr<void, ZstdDCtxDeleter>* zstd_dctx =
      (scratch != nullptr) ? &scratch->zstd_dctx : nullptr;

  std::string_view raw_view;
  if (Status st = pax_detail::VerifyAndDecompressMiniBlock(
          meta, stored_bytes, &ws->decompressed_buf, zstd_dctx, &raw_view);
      !st.ok()) {
    return st;
  }

  const auto* raw_ptr = reinterpret_cast<const uint8_t*>(raw_view.data());
  RowMapping row_map;
  size_t payload_off = 0;
  if (Status st = BuildRowMapping(meta, raw_ptr, raw_view.size(), optional_sel,
                                  sel_count, ws, &row_map, &payload_off);
      !st.ok()) {
    return st;
  }

  const uint8_t* payload = raw_ptr + payload_off;
  const size_t avail = raw_view.size() - payload_off;
  const uint32_t non_null_count = meta.row_count - meta.null_count;
  const bool is_varlen = pax_detail::IsVarLenPaxType(col_type.id);
  const bool is_varlen_bytes = col_type.IsVarLenBytes();
  const size_t elem_bytes = pax_detail::FixedElementBytes(col_type.id);
  const uint32_t kNull = std::numeric_limits<uint32_t>::max();

  switch (meta.encoding) {
    case PaxEncoding::PLAIN: {
      if (!is_varlen) {
        if (elem_bytes == 0 ||
            avail < static_cast<size_t>(non_null_count) * elem_bytes) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PAX decode: truncated PLAIN fixed-width Mini-Block");
        }
        out_vec->Reset(row_map.out_count);
        const bool handled =
            VisitFixedType(col_type.id, [&]<TypeId Tid>(TypeTag<Tid>) {
              DecodePlainFixedTyped<Tid>(payload, row_map, out_vec);
            });
        if (!handled) {
          return Status::Errorf(SqlState::INTERNAL_ERROR,
                                "PAX decode: unexpected fixed type {}",
                                col_type.Name());
        }
        return Status::Ok();
      }

      pax_detail::ParsedVarlenPlain parsed;
      size_t consumed = 0;
      if (Status st = pax_detail::ParseVarlenPlain(
              payload, avail, non_null_count, &parsed, &consumed);
          !st.ok()) {
        return st;
      }

      out_vec->Reset(row_map.out_count);
      if (is_varlen_bytes) {
        DecodePlainVarlenBytes(parsed, row_map, out_vec);
        return Status::Ok();
      }
      if (row_map.is_identity) {
        for (uint32_t k = 0; k < row_map.out_count; ++k) {
          if (Status st = WriteVarlenElementToVector(col_type, parsed.At(k),
                                                     out_vec, k);
              !st.ok()) {
            return st;
          }
        }
        return Status::Ok();
      }

      ValidityMask& validity = out_vec->validity();
      for (uint32_t k = 0; k < row_map.out_count; ++k) {
        const uint32_t d = row_map.slot_to_dense[k];
        if (d == kNull) {
          validity.SetInvalid(k);
        } else {
          if (Status st = WriteVarlenElementToVector(col_type, parsed.At(d),
                                                     out_vec, k);
              !st.ok()) {
            return st;
          }
        }
      }
      return Status::Ok();
    }

    case PaxEncoding::RLE: {
      if (avail < 4u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: truncated RLE run count");
      }
      const uint32_t num_runs = pax_detail::LoadU32Le(payload);
      const size_t lens_bytes = static_cast<size_t>(num_runs) * 4u;
      if (num_runs == 0 || num_runs > non_null_count ||
          avail < 4u + lens_bytes) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PAX decode: invalid or truncated RLE run lengths");
      }

      const uint8_t* run_lens_ptr = payload + 4u;
      const uint8_t* val_ptr = run_lens_ptr + lens_bytes;
      const size_t val_avail = avail - 4u - lens_bytes;

      // Identity fixed-width fast path: validate run lengths without building a
      // 4K `dense_to_run` lookup array, then `std::fill_n` each run directly.
      if (!is_varlen && row_map.is_identity) {
        if (elem_bytes == 0 ||
            val_avail < static_cast<size_t>(num_runs) * elem_bytes) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: truncated RLE fixed-width values");
        }
        uint64_t total_len = 0;
        for (uint32_t r = 0; r < num_runs; ++r) {
          const uint32_t run_len =
              pax_detail::LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
          if (run_len == 0 || total_len + run_len > non_null_count) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "PAX decode: corrupt RLE run length sum");
          }
          total_len += run_len;
        }
        if (total_len != non_null_count) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PAX decode: RLE run lengths do not cover block");
        }

        out_vec->Reset(row_map.out_count);
        const bool handled =
            VisitFixedType(col_type.id, [&]<TypeId Tid>(TypeTag<Tid>) {
              DecodeRleFixedIdentityTyped<Tid>(run_lens_ptr, num_runs, val_ptr,
                                               row_map.out_count, out_vec);
            });
        if (!handled) {
          return Status::Errorf(SqlState::INTERNAL_ERROR,
                                "PAX decode: unexpected fixed type {}",
                                col_type.Name());
        }
        return Status::Ok();
      }

      // Build dense non-NULL index -> run index mapping while verifying that
      // the run lengths sum to exact `non_null_count`.
      ws->dense_to_run.resize(non_null_count);
      uint32_t* dense_to_run = ws->dense_to_run.data();
      uint64_t total_len = 0;
      for (uint32_t r = 0; r < num_runs; ++r) {
        const uint32_t run_len =
            pax_detail::LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
        if (run_len == 0 || total_len + run_len > non_null_count) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: corrupt RLE run length sum");
        }
        std::fill_n(dense_to_run + total_len, run_len, r);
        total_len += run_len;
      }
      if (total_len != non_null_count) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: RLE run lengths do not cover block");
      }

      if (!is_varlen) {
        if (elem_bytes == 0 ||
            val_avail < static_cast<size_t>(num_runs) * elem_bytes) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: truncated RLE fixed-width values");
        }
        out_vec->Reset(row_map.out_count);
        const bool handled =
            VisitFixedType(col_type.id, [&]<TypeId Tid>(TypeTag<Tid>) {
              DecodeRleFixedMappedTyped<Tid>(val_ptr, dense_to_run, row_map,
                                             out_vec);
            });
        if (!handled) {
          return Status::Errorf(SqlState::INTERNAL_ERROR,
                                "PAX decode: unexpected fixed type {}",
                                col_type.Name());
        }
        return Status::Ok();
      }

      pax_detail::ParsedVarlenPlain parsed_vals;
      size_t consumed = 0;
      if (Status st = pax_detail::ParseVarlenPlain(val_ptr, val_avail, num_runs,
                                                   &parsed_vals, &consumed);
          !st.ok()) {
        return st;
      }

      out_vec->Reset(row_map.out_count);
      std::string_view* str_dst =
          is_varlen_bytes ? out_vec->GetData<std::string_view>() : nullptr;
      StringHeap* str_heap =
          is_varlen_bytes ? &out_vec->GetStringHeapMutable() : nullptr;
      if (row_map.is_identity) {
        for (uint32_t k = 0; k < row_map.out_count; ++k) {
          const uint32_t run_idx = dense_to_run[k];
          if (Status st = WriteVarlenCell(col_type, parsed_vals.At(run_idx),
                                          out_vec, str_dst, str_heap, k);
              !st.ok()) {
            return st;
          }
        }
        return Status::Ok();
      }

      ValidityMask& validity = out_vec->validity();
      for (uint32_t k = 0; k < row_map.out_count; ++k) {
        const uint32_t d = row_map.slot_to_dense[k];
        if (d == kNull) {
          validity.SetInvalid(k);
        } else {
          const uint32_t run_idx = dense_to_run[d];
          if (Status st = WriteVarlenCell(col_type, parsed_vals.At(run_idx),
                                          out_vec, str_dst, str_heap, k);
              !st.ok()) {
            return st;
          }
        }
      }
      return Status::Ok();
    }

    case PaxEncoding::DICTIONARY: {
      if (avail < 4u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: truncated DICTIONARY header");
      }
      const uint32_t dict_size = pax_detail::LoadU32Le(payload);
      if (dict_size == 0 || dict_size > non_null_count) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: invalid DICTIONARY size");
      }

      const uint8_t* dict_ptr = payload + 4u;
      const size_t dict_avail = avail - 4u;
      size_t dict_bytes = 0;
      pax_detail::ParsedVarlenPlain parsed_dict;

      if (!is_varlen) {
        if (elem_bytes == 0 ||
            dict_avail < static_cast<size_t>(dict_size) * elem_bytes) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PAX decode: truncated DICTIONARY fixed entries");
        }
        dict_bytes = static_cast<size_t>(dict_size) * elem_bytes;
      } else {
        if (Status st = pax_detail::ParseVarlenPlain(
                dict_ptr, dict_avail, dict_size, &parsed_dict, &dict_bytes);
            !st.ok()) {
          return st;
        }
      }

      if (dict_avail < dict_bytes + 1u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: truncated DICTIONARY code width");
      }
      const uint8_t code_bw = dict_ptr[dict_bytes];
      if (Status st = pax_detail::BitUnpackU64(
              dict_ptr + dict_bytes + 1u, dict_avail - dict_bytes - 1u,
              non_null_count, code_bw, &ws->u64_buf);
          !st.ok()) {
        return st;
      }
      const uint64_t* codes = ws->u64_buf.data();

      out_vec->Reset(row_map.out_count);
      const bool codes_in_range =
          (code_bw < 64u) && ((uint64_t{1} << code_bw) <= dict_size);

      if (!is_varlen) {
        Status decode_st = Status::Ok();
        const bool handled =
            VisitFixedType(col_type.id, [&]<TypeId Tid>(TypeTag<Tid>) {
              if (codes_in_range) {
                decode_st = DecodeDictFixedTyped<Tid, false>(
                    dict_ptr, dict_size, codes, row_map, out_vec);
              } else {
                decode_st = DecodeDictFixedTyped<Tid, true>(
                    dict_ptr, dict_size, codes, row_map, out_vec);
              }
            });
        if (!handled) {
          return Status::Errorf(SqlState::INTERNAL_ERROR,
                                "PAX decode: unexpected fixed type {}",
                                col_type.Name());
        }
        return decode_st;
      }

      if (is_varlen_bytes) {
        return codes_in_range
                   ? DecodeDictVarlenBytesTyped<false>(
                         parsed_dict, dict_size, codes, row_map, ws, out_vec)
                   : DecodeDictVarlenBytesTyped<true>(
                         parsed_dict, dict_size, codes, row_map, ws, out_vec);
      }

      ValidityMask* validity = (!row_map.is_identity && row_map.has_nulls)
                                   ? &out_vec->validity()
                                   : nullptr;
      for (uint32_t k = 0; k < row_map.out_count; ++k) {
        uint32_t d = k;
        if (!row_map.is_identity) {
          d = row_map.slot_to_dense[k];
          if (d == kNull) {
            validity->SetInvalid(k);
            continue;
          }
        }

        const uint64_t code = codes[d];
        if (!codes_in_range && code >= dict_size) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: DICTIONARY code out of range");
        }
        if (Status st = WriteVarlenElementToVector(
                col_type, parsed_dict.At(static_cast<uint32_t>(code)), out_vec,
                k);
            !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }

    case PaxEncoding::FOR_BITPACK:
    case PaxEncoding::DELTA_BITPACK: {
      if (!pax_detail::IsBitpackableIntType(col_type.id)) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "PAX decode: bit-packed integer encoding invalid "
                              "for column type {}",
                              col_type.Name());
      }

      BitpackedHeader hdr;
      if (Status st = ParseAndValidateBitpacked(meta.encoding, payload, avail,
                                                non_null_count, &hdr);
          !st.ok()) {
        return st;
      }

      if (row_map.is_identity) {
        out_vec->Reset(row_map.out_count);
        if (col_type.id == TypeId::INT4 || col_type.id == TypeId::DATE) {
          UnpackBitpackedToPtr<int32_t>(meta.encoding, hdr, row_map.out_count,
                                        out_vec->GetData<int32_t>());
        } else {
          UnpackBitpackedToPtr<int64_t>(meta.encoding, hdr, row_map.out_count,
                                        out_vec->GetData<int64_t>());
        }
        return Status::Ok();
      }

      ws->u64_buf.resize(non_null_count);
      UnpackBitpackedToPtr<uint64_t>(meta.encoding, hdr, non_null_count,
                                     ws->u64_buf.data());
      return ScatterBitpackedIntsToVector(col_type, ws->u64_buf, row_map,
                                          out_vec);
    }

    case PaxEncoding::DELTA_OF_DELTA: {
      if (!pax_detail::IsBitpackableIntType(col_type.id)) {
        return Status::Errorf(
            SqlState::DATA_CORRUPTED,
            "PAX decode: DELTA_OF_DELTA invalid for column type {}",
            col_type.Name());
      }

      if (row_map.is_identity) {
        out_vec->Reset(row_map.out_count);
        if (col_type.id == TypeId::INT4 || col_type.id == TypeId::DATE) {
          return pax_ts::DecodeDeltaOfDeltaI32(payload, avail, non_null_count,
                                               row_map.out_count,
                                               out_vec->GetData<int32_t>());
        }
        return pax_ts::DecodeDeltaOfDeltaI64(payload, avail, non_null_count,
                                             row_map.out_count,
                                             out_vec->GetData<int64_t>());
      }

      const uint32_t emit_n = RequiredDenseEmitCount(row_map);
      ws->u64_buf.resize(emit_n);
      if (Status st = pax_ts::DecodeDeltaOfDeltaU64(
              payload, avail, non_null_count, emit_n, ws->u64_buf.data());
          !st.ok()) {
        return st;
      }
      return ScatterBitpackedIntsToVector(col_type, ws->u64_buf, row_map,
                                          out_vec);
    }

    case PaxEncoding::ALP:
    case PaxEncoding::CHIMP128: {
      if (col_type.id != TypeId::FLOAT8) {
        return Status::Errorf(
            SqlState::DATA_CORRUPTED,
            "PAX decode: {} invalid for non-FLOAT8 column type {}",
            PaxEncodingName(meta.encoding), col_type.Name());
      }

      auto decode_f64 = [&](uint32_t emit_n, double* dst) -> Status {
        if (meta.encoding == PaxEncoding::ALP) {
          return pax_ts::DecodeAlp(payload, avail, non_null_count, emit_n, dst);
        }
        return pax_ts::DecodeChimp128(payload, avail, non_null_count, emit_n,
                                      dst);
      };

      if (row_map.is_identity) {
        out_vec->Reset(row_map.out_count);
        return decode_f64(row_map.out_count, out_vec->GetData<double>());
      }

      const uint32_t emit_n = RequiredDenseEmitCount(row_map);
      ws->f64_buf.resize(emit_n);
      if (Status st = decode_f64(emit_n, ws->f64_buf.data()); !st.ok()) {
        return st;
      }
      ScatterDoublesToVector(ws->f64_buf, row_map, out_vec);
      return Status::Ok();
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PAX decode: unknown PaxEncoding tag");
}

Status DecodePaxMiniBlockCommitTs(const MiniBlockMeta& meta,
                                  std::string_view stored_bytes,
                                  std::vector<uint64_t>* out_ts,
                                  PaxDecodeScratch* scratch) {
  if (out_ts == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DecodePaxMiniBlockCommitTs: null output vector");
  }

  if (meta.null_count != 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX decode: _commit_ts column cannot contain NULLs");
  }

  const uint32_t n = meta.row_count;
  if (n == 0) {
    out_ts->clear();
    return Status::Ok();
  }

  PaxDecodeScratch local_scratch;
  PaxDecodeScratch* ws = (scratch != nullptr) ? scratch : &local_scratch;
  std::unique_ptr<void, ZstdDCtxDeleter>* zstd_dctx =
      (scratch != nullptr) ? &scratch->zstd_dctx : nullptr;

  std::string_view raw_view;
  if (Status st = pax_detail::VerifyAndDecompressMiniBlock(
          meta, stored_bytes, &ws->decompressed_buf, zstd_dctx, &raw_view);
      !st.ok()) {
    return st;
  }

  const auto* payload = reinterpret_cast<const uint8_t*>(raw_view.data());
  const size_t avail = raw_view.size();

  switch (meta.encoding) {
    case PaxEncoding::PLAIN: {
      if (avail < static_cast<size_t>(n) * 8u) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PAX decode: truncated PLAIN _commit_ts Mini-Block");
      }
      out_ts->resize(n);
      uint64_t* dst = out_ts->data();
      if constexpr (pax_detail::kIsLittleEndian) {
        std::memcpy(dst, payload, static_cast<size_t>(n) * sizeof(uint64_t));
      } else {
        for (uint32_t i = 0; i < n; ++i) {
          dst[i] = pax_detail::LoadU64Le(payload + static_cast<size_t>(i) * 8u);
        }
      }
      return Status::Ok();
    }

    case PaxEncoding::RLE: {
      if (avail < 4u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: truncated RLE run count");
      }
      const uint32_t num_runs = pax_detail::LoadU32Le(payload);
      const size_t lens_bytes = static_cast<size_t>(num_runs) * 4u;
      if (num_runs == 0 || num_runs > n || avail < 4u + lens_bytes) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PAX decode: invalid or truncated RLE run lengths");
      }
      const uint8_t* run_lens_ptr = payload + 4u;
      const uint8_t* val_ptr = run_lens_ptr + lens_bytes;
      const size_t val_avail = avail - 4u - lens_bytes;
      if (val_avail < static_cast<size_t>(num_runs) * 8u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: truncated RLE _commit_ts values");
      }
      uint64_t total_len = 0;
      for (uint32_t r = 0; r < num_runs; ++r) {
        const uint32_t run_len =
            pax_detail::LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
        if (run_len == 0 || total_len + run_len > n) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: corrupt RLE run length sum");
        }
        total_len += run_len;
      }
      if (total_len != n) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: RLE run lengths do not cover block");
      }

      out_ts->resize(n);
      uint64_t* dst = out_ts->data();
      uint32_t pos = 0;
      for (uint32_t r = 0; r < num_runs; ++r) {
        const uint32_t run_len =
            pax_detail::LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
        const uint64_t val =
            pax_detail::LoadU64Le(val_ptr + static_cast<size_t>(r) * 8u);
        std::fill_n(dst + pos, run_len, val);
        pos += run_len;
      }
      return Status::Ok();
    }

    case PaxEncoding::DICTIONARY: {
      if (avail < 4u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: truncated DICTIONARY header");
      }
      const uint32_t dict_size = pax_detail::LoadU32Le(payload);
      if (dict_size == 0 || dict_size > n) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: invalid DICTIONARY size");
      }
      const uint8_t* dict_ptr = payload + 4u;
      const size_t dict_avail = avail - 4u;
      const size_t dict_bytes = static_cast<size_t>(dict_size) * 8u;
      if (dict_avail < dict_bytes + 1u) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PAX decode: truncated DICTIONARY _commit_ts entries");
      }
      const uint8_t code_bw = dict_ptr[dict_bytes];
      if (Status st = pax_detail::BitUnpackU64(dict_ptr + dict_bytes + 1u,
                                               dict_avail - dict_bytes - 1u, n,
                                               code_bw, &ws->u64_buf);
          !st.ok()) {
        return st;
      }
      const uint64_t* codes = ws->u64_buf.data();
      const bool codes_in_range =
          (code_bw < 64u) && ((uint64_t{1} << code_bw) <= dict_size);
      out_ts->resize(n);
      uint64_t* dst = out_ts->data();
      for (uint32_t i = 0; i < n; ++i) {
        const uint64_t code = codes[i];
        if (!codes_in_range && code >= dict_size) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: DICTIONARY code out of range");
        }
        dst[i] =
            pax_detail::LoadU64Le(dict_ptr + static_cast<size_t>(code) * 8u);
      }
      return Status::Ok();
    }

    case PaxEncoding::FOR_BITPACK:
    case PaxEncoding::DELTA_BITPACK: {
      BitpackedHeader hdr;
      if (Status st =
              ParseAndValidateBitpacked(meta.encoding, payload, avail, n, &hdr);
          !st.ok()) {
        return st;
      }
      out_ts->resize(n);
      UnpackBitpackedToPtr<uint64_t>(meta.encoding, hdr, n, out_ts->data());
      return Status::Ok();
    }

    case PaxEncoding::DELTA_OF_DELTA: {
      out_ts->resize(n);
      return pax_ts::DecodeDeltaOfDeltaU64(payload, avail, n, n,
                                           out_ts->data());
    }

    case PaxEncoding::ALP:
    case PaxEncoding::CHIMP128:
      return Status::Errorf(
          SqlState::DATA_CORRUPTED,
          "PAX decode: floating-point encoding {} invalid for _commit_ts",
          PaxEncodingName(meta.encoding));
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PAX decode: unknown PaxEncoding tag");
}
}  // namespace rocksql
