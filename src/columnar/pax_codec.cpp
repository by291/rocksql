// =============================================================================
// columnar/pax_codec.cpp — PAX Adaptive Mini-Block Codec, Protobuf Footer
//                          Serialization & Exact RowGroup ZoneMap Pruning
// =============================================================================
//
// Implements all pure-C++20 PAX Mini-Block encodings (`PLAIN`, `RLE`,
// `DICTIONARY`, `FOR_BITPACK`, `DELTA_BITPACK`), validity bitmap packing,
// conditional outer compression (`ZSTD`/`LZ4`/`NONE` with 95% threshold),
// `XXH3-64` integrity verification, Protobuf footer serialization (confining
// `columnar/proto/columnar.pb.h` strictly to this TU), and exact ZoneMap
// RowGroup pruning.
// =============================================================================

#include "columnar/pax_codec.hpp"

#include <lz4.h>
#include <zstd.h>

#include <algorithm>
#include <bit>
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

#include <ankerl/unordered_dense.h>

#include "columnar/proto/columnar.pb.h"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/composite_codec.hpp"
#include "runtime/vector/type_traits.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

namespace pb = ::rocksql::columnar::pb;

constexpr bool kIsLittleEndian = (std::endian::native == std::endian::little);

static_assert(sizeof(Int128) == 16);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
static_assert(sizeof(PgInterval) == 16);
static_assert(sizeof(PgUuid) == 16);

// Hard safety cap (`256 MiB`) when validating untrusted on-disk uncompressed
// Mini-Block sizes before allocating a decompression buffer.
constexpr size_t kMaxMiniBlockUncompressedBytes = 256u * 1024u * 1024u;

// -----------------------------------------------------------------------------
// Type Width & Classification Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr size_t FixedElementBytes(TypeId id) noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
      return 1;
    case TypeId::INT4:
    case TypeId::DATE:
      return 4;
    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::FLOAT8:
      return 8;
    case TypeId::NUMERIC:
    case TypeId::INTERVAL:
    case TypeId::UUID:
      return 16;
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }
  return 0;
}

[[nodiscard]] constexpr bool IsVarLenPaxType(TypeId id) noexcept {
  return id == TypeId::TEXT || id == TypeId::BYTEA || id == TypeId::JSONB ||
         id == TypeId::ARRAY || id == TypeId::STRUCT;
}

[[nodiscard]] constexpr bool IsBitpackableIntType(TypeId id) noexcept {
  return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::DATE ||
         id == TypeId::TIMESTAMP || id == TypeId::TIMESTAMPTZ;
}

[[nodiscard]] constexpr size_t ValidityBitmapBytes(
    uint32_t row_count) noexcept {
  return (static_cast<size_t>(row_count) + 7u) / 8u;
}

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

// -----------------------------------------------------------------------------
// Portable Little-Endian Fixed-Width Element Serialization & Word Loaders
// -----------------------------------------------------------------------------

[[nodiscard]] inline uint16_t LoadU16Le(const uint8_t* p) noexcept {
  if constexpr (kIsLittleEndian) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
  } else {
    return binary_codec::DecodeU16Le(p);
  }
}

[[nodiscard]] inline uint32_t LoadU32Le(const uint8_t* p) noexcept {
  if constexpr (kIsLittleEndian) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
  } else {
    return binary_codec::DecodeU32Le(p);
  }
}

[[nodiscard]] inline uint64_t LoadU64Le(const uint8_t* p) noexcept {
  if constexpr (kIsLittleEndian) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
  } else {
    return binary_codec::DecodeU64Le(p);
  }
}

void AppendU128Le(std::string* out, UInt128 v) {
  binary_codec::AppendU64Le(out, static_cast<uint64_t>(v));
  binary_codec::AppendU64Le(out, static_cast<uint64_t>(v >> 64u));
}

[[maybe_unused]] [[nodiscard]] inline UInt128 DecodeU128Le(
    const uint8_t* p) noexcept {
  const uint64_t lo = LoadU64Le(p);
  const uint64_t hi = LoadU64Le(p + 8);
  return static_cast<UInt128>(lo) | (static_cast<UInt128>(hi) << 64u);
}

// Serializes a single non-NULL fixed-width element from `slice` at `local_idx`
// into canonical little-endian bytes appended onto `out`.
void AppendFixedElement(const PaxRawColumnSlice& slice, uint32_t local_idx,
                        std::string* out) {
  const uint32_t abs_idx = slice.start_row + local_idx;

  switch (slice.type.id) {
    case TypeId::BOOLEAN:
      out->push_back(slice.bools[abs_idx] != 0 ? '\x01' : '\x00');
      return;

    case TypeId::INT4:
    case TypeId::DATE:
      binary_codec::AppendU32Le(out, static_cast<uint32_t>(slice.i32s[abs_idx]));
      return;

    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      if (slice.is_unsigned_u64) {
        binary_codec::AppendU64Le(out, slice.u64s[abs_idx]);
      } else {
        binary_codec::AppendI64Le(out, slice.i64s[abs_idx]);
      }
      return;

    case TypeId::FLOAT8:
      // Stored as raw `std::bit_cast<uint64_t>(double)` so `-0.0`, `+0.0`,
      // and NaN bit patterns survive bit-exact.
      binary_codec::AppendU64Le(out, slice.u64s[abs_idx]);
      return;

    case TypeId::NUMERIC:
      AppendU128Le(out, static_cast<UInt128>(slice.i128s[abs_idx]));
      return;

    case TypeId::INTERVAL: {
      const PgInterval& iv = slice.intervals[abs_idx];
      binary_codec::AppendU32Le(out, static_cast<uint32_t>(iv.months));
      binary_codec::AppendU32Le(out, static_cast<uint32_t>(iv.days));
      binary_codec::AppendI64Le(out, iv.usecs);
      return;
    }

    case TypeId::UUID: {
      const PgUuid& u = slice.uuids[abs_idx];
      out->append(reinterpret_cast<const char*>(u.bytes.data()), 16);
      return;
    }

    default:
      assert(false && "AppendFixedElement called on non-fixed type");
      return;
  }
}

// Decodes a single fixed-width element from little-endian bytes `p` into
// `TypeTraits<Tid>::VectorStorageType` for hoisted typed decode loops.
template <TypeId Tid>
[[nodiscard]] inline typename TypeTraits<Tid>::VectorStorageType DecodeFixedAt(
    const uint8_t* p) noexcept {
  if constexpr (Tid == TypeId::BOOLEAN) {
    return (p[0] != 0) ? uint8_t{1} : uint8_t{0};
  } else if constexpr (Tid == TypeId::INT4 || Tid == TypeId::DATE) {
    return static_cast<int32_t>(LoadU32Le(p));
  } else if constexpr (Tid == TypeId::INT8 || Tid == TypeId::TIMESTAMP ||
                       Tid == TypeId::TIMESTAMPTZ) {
    return static_cast<int64_t>(LoadU64Le(p));
  } else if constexpr (Tid == TypeId::FLOAT8) {
    return std::bit_cast<double>(LoadU64Le(p));
  } else if constexpr (Tid == TypeId::NUMERIC) {
    if constexpr (kIsLittleEndian) {
      Int128 v = 0;
      std::memcpy(&v, p, sizeof(v));
      return v;
    } else {
      return static_cast<Int128>(DecodeU128Le(p));
    }
  } else if constexpr (Tid == TypeId::INTERVAL) {
    // Explicit field decode ensures PgInterval never relies on struct padding
    // or host endianness.
    PgInterval iv;
    iv.months = static_cast<int32_t>(LoadU32Le(p));
    iv.days = static_cast<int32_t>(LoadU32Le(p + 4));
    iv.usecs = static_cast<int64_t>(LoadU64Le(p + 8));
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
  } else if constexpr (kIsLittleEndian) {
    return Tid == TypeId::INT4 || Tid == TypeId::DATE ||
           Tid == TypeId::INT8 || Tid == TypeId::TIMESTAMP ||
           Tid == TypeId::TIMESTAMPTZ || Tid == TypeId::FLOAT8 ||
           Tid == TypeId::NUMERIC;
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
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return SliceVarlenAt(slice, local_a) == SliceVarlenAt(slice, local_b);
    default:
      return false;
  }
}

// -----------------------------------------------------------------------------
// Tight Bit-Packing Primitives (`0..64` bits via `UInt128` Accumulator)
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr size_t BitPackedBytes(size_t count,
                                              uint8_t bit_width) noexcept {
  return (count * static_cast<size_t>(bit_width) + 7u) / 8u;
}

void BitPackU64(std::span<const uint64_t> values, uint8_t bit_width,
                std::string* out) {
  assert(bit_width <= 64u);
  if (values.empty() || bit_width == 0) {
    return;
  }

  if (bit_width == 64u) {
    for (uint64_t v : values) {
      binary_codec::AppendU64Le(out, v);
    }
    return;
  }

  const uint64_t mask = (uint64_t{1} << bit_width) - 1u;
  UInt128 acc = 0;
  unsigned acc_bits = 0;

  for (uint64_t v : values) {
    acc |= (static_cast<UInt128>(v & mask) << acc_bits);
    acc_bits += bit_width;
    while (acc_bits >= 8u) {
      out->push_back(static_cast<char>(acc & 0xFFu));
      acc >>= 8u;
      acc_bits -= 8u;
    }
  }

  if (acc_bits > 0) {
    out->push_back(static_cast<char>(acc & 0xFFu));
  }
}

// Unpacks `count` `bit_width`-bit unsigned integers from `src[0..avail_bytes)`
// and emits `(index, val)` to `sink`.
//
// Safety Invariants:
//   - Caller MUST have validated `bit_width <= 64` and
//     `avail_bytes >= BitPackedBytes(count, bit_width)`.
//   - For `bit_width <= 57`, `bit_off + bit_width <= 64`, so every element lies
//     within a single 8-byte little-endian load (`pos + 8 <= avail_bytes`).
//   - For `58 <= bit_width <= 63`, `bit_off + bit_width <= 70`, so an element
//     can span 9 bytes; the bulk loop requires `pos + 9 <= avail_bytes`.
//   - The tail loop processes the remaining `< 8` (or `< 9`) bytes using a
//     byte-at-a-time `UInt128` accumulator, where `pos < avail_bytes` strictly
//     holds because `pos * 8 == i * bit_width + acc_bits < (i + 1) * bit_width
//     <= count * bit_width <= avail_bytes * 8`.
template <typename SinkFn>
void BitUnpackStream(const uint8_t* src, size_t avail_bytes, size_t count,
                     uint8_t bit_width, SinkFn&& sink) {
  if (count == 0) {
    return;
  }

  switch (bit_width) {
    case 0:
      for (size_t i = 0; i < count; ++i) {
        sink(i, uint64_t{0});
      }
      return;

    case 1: {
      size_t i = 0;
      for (; i + 64u <= count; i += 64u) {
        uint64_t w = LoadU64Le(src + (i >> 3u));
        for (size_t j = 0; j < 64u; ++j) {
          sink(i + j, w & uint64_t{1});
          w >>= 1u;
        }
      }
      for (; i + 8u <= count; i += 8u) {
        const uint8_t b = src[i >> 3u];
        for (unsigned bit = 0; bit < 8u; ++bit) {
          sink(i + bit, static_cast<uint64_t>((b >> bit) & 1u));
        }
      }
      if (i < count) {
        const uint8_t b = src[i >> 3u];
        for (unsigned bit = 0; i < count; ++i, ++bit) {
          sink(i, static_cast<uint64_t>((b >> bit) & 1u));
        }
      }
      return;
    }

    case 2: {
      size_t i = 0;
      for (; i + 32u <= count; i += 32u) {
        uint64_t w = LoadU64Le(src + (i >> 2u));
        for (size_t j = 0; j < 32u; ++j) {
          sink(i + j, w & uint64_t{0x3});
          w >>= 2u;
        }
      }
      for (; i + 4u <= count; i += 4u) {
        const uint8_t b = src[i >> 2u];
        sink(i + 0u, static_cast<uint64_t>(b & 0x3u));
        sink(i + 1u, static_cast<uint64_t>((b >> 2u) & 0x3u));
        sink(i + 2u, static_cast<uint64_t>((b >> 4u) & 0x3u));
        sink(i + 3u, static_cast<uint64_t>((b >> 6u) & 0x3u));
      }
      if (i < count) {
        uint8_t b = src[i >> 2u];
        for (; i < count; ++i) {
          sink(i, static_cast<uint64_t>(b & 0x3u));
          b >>= 2u;
        }
      }
      return;
    }

    case 4: {
      size_t i = 0;
      for (; i + 16u <= count; i += 16u) {
        uint64_t w = LoadU64Le(src + (i >> 1u));
        for (size_t j = 0; j < 16u; ++j) {
          sink(i + j, w & uint64_t{0xF});
          w >>= 4u;
        }
      }
      for (; i + 2u <= count; i += 2u) {
        const uint8_t b = src[i >> 1u];
        sink(i + 0u, static_cast<uint64_t>(b & 0xFu));
        sink(i + 1u, static_cast<uint64_t>(b >> 4u));
      }
      if (i < count) {
        sink(i, static_cast<uint64_t>(src[i >> 1u] & 0xFu));
      }
      return;
    }

    case 8:
      for (size_t i = 0; i < count; ++i) {
        sink(i, static_cast<uint64_t>(src[i]));
      }
      return;

    case 16:
      for (size_t i = 0; i < count; ++i) {
        sink(i, static_cast<uint64_t>(LoadU16Le(src + i * 2u)));
      }
      return;

    case 32:
      for (size_t i = 0; i < count; ++i) {
        sink(i, static_cast<uint64_t>(LoadU32Le(src + i * 4u)));
      }
      return;

    case 64:
      for (size_t i = 0; i < count; ++i) {
        sink(i, LoadU64Le(src + i * 8u));
      }
      return;

    default:
      break;
  }

  const uint64_t mask = (uint64_t{1} << bit_width) - 1u;
  size_t i = 0;
  size_t bit_pos = 0;

  if (bit_width <= 57u) {
    const size_t safe_count =
        (avail_bytes >= 8u)
            ? std::min(count, ((avail_bytes - 8u) * 8u + 7u) / bit_width + 1u)
            : size_t{0};
    const size_t bw = bit_width;
    const size_t bw2 = bw * 2u;
    const size_t bw3 = bw * 3u;
    const size_t bw4 = bw * 4u;
    for (; i + 4u <= safe_count; i += 4u) {
      const size_t bp0 = bit_pos;
      const size_t bp1 = bp0 + bw;
      const size_t bp2 = bp0 + bw2;
      const size_t bp3 = bp0 + bw3;
      bit_pos = bp0 + bw4;
      sink(i + 0u, (LoadU64Le(src + (bp0 >> 3u)) >> (bp0 & 7u)) & mask);
      sink(i + 1u, (LoadU64Le(src + (bp1 >> 3u)) >> (bp1 & 7u)) & mask);
      sink(i + 2u, (LoadU64Le(src + (bp2 >> 3u)) >> (bp2 & 7u)) & mask);
      sink(i + 3u, (LoadU64Le(src + (bp3 >> 3u)) >> (bp3 & 7u)) & mask);
    }
    for (; i < safe_count; ++i) {
      sink(i, (LoadU64Le(src + (bit_pos >> 3u)) >> (bit_pos & 7u)) & mask);
      bit_pos += bw;
    }
  } else {
    const size_t safe_count =
        (avail_bytes >= 9u)
            ? std::min(count, ((avail_bytes - 9u) * 8u + 7u) / bit_width + 1u)
            : size_t{0};
    const size_t bw = bit_width;
    for (; i < safe_count; ++i) {
      const size_t byte_pos = bit_pos >> 3u;
      const unsigned bit_off = static_cast<unsigned>(bit_pos & 7u);
      const uint64_t lo = LoadU64Le(src + byte_pos) >> bit_off;
      const uint64_t hi =
          (static_cast<uint64_t>(src[byte_pos + 8u]) << (63u - bit_off)) << 1u;
      sink(i, (lo | hi) & mask);
      bit_pos += bw;
    }
  }

  if (i < count) {
    size_t pos = bit_pos >> 3u;
    const unsigned skip_bits = static_cast<unsigned>(bit_pos & 7u);
    UInt128 acc = static_cast<UInt128>(src[pos++]) >> skip_bits;
    unsigned acc_bits = 8u - skip_bits;
    for (; i < count; ++i) {
      while (acc_bits < bit_width) {
        acc |= (static_cast<UInt128>(src[pos++]) << acc_bits);
        acc_bits += 8u;
      }
      sink(i, static_cast<uint64_t>(acc) & mask);
      acc >>= bit_width;
      acc_bits -= bit_width;
    }
  }
}

[[nodiscard]] Status BitUnpackU64(const uint8_t* src, size_t avail_bytes,
                                  size_t count, uint8_t bit_width,
                                  std::vector<uint64_t>* out) {
  if (bit_width > 64u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX decode: invalid bit_width {} > 64", bit_width);
  }

  const size_t needed = BitPackedBytes(count, bit_width);
  if (avail_bytes < needed) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX decode: truncated bit-packed stream (need {} bytes, got {})",
        needed, avail_bytes);
  }

  out->resize(count);
  if (count == 0) {
    return Status::Ok();
  }

  uint64_t* dst = out->data();
  BitUnpackStream(src, avail_bytes, count, bit_width,
                  [dst](size_t i, uint64_t v) { dst[i] = v; });
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Plain Encoding Helpers (Used Directly and Inside RLE / Dictionary Payloads)
// -----------------------------------------------------------------------------

[[nodiscard]] Status EncodePlainValues(const PaxRawColumnSlice& slice,
                                       std::span<const uint32_t> local_indices,
                                       std::string* out) {
  if (!IsVarLenPaxType(slice.type.id)) {
    for (uint32_t idx : local_indices) {
      AppendFixedElement(slice, idx, out);
    }
    return Status::Ok();
  }

  const uint32_t n = static_cast<uint32_t>(local_indices.size());
  uint64_t running = 0;
  binary_codec::AppendU32Le(out, 0);

  for (uint32_t i = 0; i < n; ++i) {
    running += SliceVarlenAt(slice, local_indices[i]).size();
    if (running > kMaxMiniBlockUncompressedBytes ||
        running > std::numeric_limits<uint32_t>::max()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "PAX encode: varlen Mini-Block payload {} bytes exceeds ceiling {}",
          running, kMaxMiniBlockUncompressedBytes);
    }
    binary_codec::AppendU32Le(out, static_cast<uint32_t>(running));
  }

  for (uint32_t idx : local_indices) {
    const std::string_view sv = SliceVarlenAt(slice, idx);
    out->append(sv.data(), sv.size());
  }

  return Status::Ok();
}

struct ParsedVarlenPlain {
  const uint8_t* offsets_ptr = nullptr;
  const char* flat_bytes = nullptr;
  uint32_t count = 0;
  uint32_t total_bytes = 0;

  [[nodiscard]] std::string_view At(uint32_t idx) const noexcept {
    const size_t off_idx = static_cast<size_t>(idx) * 4u;
    const uint32_t start = LoadU32Le(offsets_ptr + off_idx);
    const uint32_t end = LoadU32Le(offsets_ptr + off_idx + 4u);
    return std::string_view(flat_bytes + start, end - start);
  }
};

// Validates a `PLAIN` varlen section `[offsets[count+1] | flat_bytes]` starting
// at `data[0..avail]` and sets `*consumed_bytes` to its exact byte span.
[[nodiscard]] Status ParseVarlenPlain(const uint8_t* data, size_t avail,
                                      uint32_t count, ParsedVarlenPlain* out,
                                      size_t* consumed_bytes) {
  const size_t offsets_bytes = (static_cast<size_t>(count) + 1u) * 4u;
  if (avail < offsets_bytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX decode: truncated varlen offset directory");
  }

  uint32_t prev = LoadU32Le(data);
  if (prev != 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX decode: varlen offset[0] must be 0");
  }

  for (uint32_t i = 1; i <= count; ++i) {
    const uint32_t cur = LoadU32Le(data + static_cast<size_t>(i) * 4u);
    if (cur < prev) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PAX decode: non-monotonic varlen offsets");
    }
    prev = cur;
  }

  if (avail - offsets_bytes < prev) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX decode: truncated varlen flat byte payload");
  }

  out->offsets_ptr = data;
  out->flat_bytes = reinterpret_cast<const char*>(data + offsets_bytes);
  out->count = count;
  out->total_bytes = prev;
  *consumed_bytes = offsets_bytes + prev;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Adaptive Dictionary Candidate Builder (Zero-Copy Keys, Bit-Exact FLOAT8)
// -----------------------------------------------------------------------------

struct DictionaryCandidate {
  bool eligible = false;
  std::vector<uint32_t> dict_local_indices;  // First occurrence per distinct val
  std::vector<uint64_t> codes;               // Dense code per non-NULL value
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

  if (IsVarLenPaxType(slice.type.id)) {
    ankerl::unordered_dense::map<std::string_view, uint32_t,
                                 TransparentStringHash, std::equal_to<>>
        seen;
    seen.reserve(std::min<size_t>(n, max_distinct + 1u));

    for (uint32_t row : non_null_rows) {
      const std::string_view sv = SliceVarlenAt(slice, row);
      auto [it, inserted] =
          seen.emplace(sv, static_cast<uint32_t>(cand.dict_local_indices.size()));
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
    const size_t elem_bytes = FixedElementBytes(slice.type.id);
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

  const uint32_t dict_size = static_cast<uint32_t>(cand.dict_local_indices.size());
  cand.code_bit_width =
      (dict_size <= 1u) ? 0u : static_cast<uint8_t>(std::bit_width(dict_size - 1u));
  cand.encoded_bytes =
      4u + dict_payload_bytes + 1u + BitPackedBytes(n, cand.code_bit_width);
  cand.eligible = true;
  return cand;
}

// -----------------------------------------------------------------------------
// Outer Block Compression & Decompression (`ZSTD`, `LZ4`, `NONE`)
// -----------------------------------------------------------------------------

void ApplyOuterCompression(const std::string& raw,
                           ColumnarCompression requested, int zstd_level,
                           std::string* out_stored,
                           ColumnarCompression* out_actual) {
  *out_actual = ColumnarCompression::NONE;

  if (requested == ColumnarCompression::NONE || raw.empty()) {
    *out_stored = raw;
    return;
  }

  if (requested == ColumnarCompression::ZSTD) {
    const size_t bound = ZSTD_compressBound(raw.size());
    std::string comp(bound, '\0');
    const size_t comp_size = ZSTD_compress(comp.data(), comp.size(), raw.data(),
                                           raw.size(), zstd_level);
    if (!ZSTD_isError(comp_size) && comp_size > 0 &&
        comp_size * 100u < raw.size() * 95u) {
      comp.resize(comp_size);
      *out_stored = std::move(comp);
      *out_actual = ColumnarCompression::ZSTD;
      return;
    }

    *out_stored = raw;
    return;
  }

  if (requested == ColumnarCompression::LZ4) {
    if (raw.size() <= static_cast<size_t>(LZ4_MAX_INPUT_SIZE)) {
      const int bound = LZ4_compressBound(static_cast<int>(raw.size()));
      if (bound > 0) {
        std::string comp(static_cast<size_t>(bound), '\0');
        const int comp_size = LZ4_compress_default(
            raw.data(), comp.data(), static_cast<int>(raw.size()), bound);
        if (comp_size > 0 &&
            static_cast<size_t>(comp_size) * 100u < raw.size() * 95u) {
          comp.resize(static_cast<size_t>(comp_size));
          *out_stored = std::move(comp);
          *out_actual = ColumnarCompression::LZ4;
          return;
        }
      }
    }

    *out_stored = raw;
    return;
  }

  *out_stored = raw;
}

[[nodiscard]] Status VerifyAndDecompressMiniBlock(
    const MiniBlockMeta& meta, std::string_view stored_bytes,
    std::string* decompressed_buf,
    std::unique_ptr<void, ZstdDCtxDeleter>* zstd_dctx,
    std::string_view* raw_view_out) {
  if (stored_bytes.size() != meta.compressed_size) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX decode: Mini-Block byte length {} != metadata compressed_size {}",
        stored_bytes.size(), meta.compressed_size);
  }

  const uint64_t actual_xxh3 = HashBytes64(stored_bytes);
  if (actual_xxh3 != meta.checksum_xxh3) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX decode: Mini-Block XXH3 checksum mismatch (expected {:#x}, "
        "got {:#x})",
        meta.checksum_xxh3, actual_xxh3);
  }

  if (meta.uncompressed_size > kMaxMiniBlockUncompressedBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX decode: Mini-Block uncompressed_size {} exceeds safety ceiling",
        meta.uncompressed_size);
  }

  if (meta.compression == ColumnarCompression::NONE) {
    if (stored_bytes.size() != meta.uncompressed_size) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "PAX decode: uncompressed Mini-Block size {} != uncompressed_size {}",
          stored_bytes.size(), meta.uncompressed_size);
    }
    *raw_view_out = stored_bytes;
    return Status::Ok();
  }

  decompressed_buf->resize(meta.uncompressed_size);

  if (meta.compression == ColumnarCompression::ZSTD) {
    size_t res = 0;
    if (zstd_dctx != nullptr) {
      if (*zstd_dctx == nullptr) {
        zstd_dctx->reset(ZSTD_createDCtx());
      }
      if (*zstd_dctx != nullptr) {
        auto* dctx = static_cast<ZSTD_DCtx*>(zstd_dctx->get());
        res = ZSTD_decompressDCtx(dctx, decompressed_buf->data(),
                                  decompressed_buf->size(),
                                  stored_bytes.data(), stored_bytes.size());
        if (ZSTD_isError(res) || res != meta.uncompressed_size) {
          // Reset session state defensively so subsequent frames on the same
          // `ZSTD_DCtx` start cleanly after an error.
          ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only);
        }
      } else {
        res = ZSTD_decompress(decompressed_buf->data(),
                              decompressed_buf->size(), stored_bytes.data(),
                              stored_bytes.size());
      }
    } else {
      res = ZSTD_decompress(decompressed_buf->data(), decompressed_buf->size(),
                            stored_bytes.data(), stored_bytes.size());
    }
    if (ZSTD_isError(res) || res != meta.uncompressed_size) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "PAX decode: Zstd decompression failed for Mini-Block: {}",
          ZSTD_isError(res) ? ZSTD_getErrorName(res) : "size mismatch");
    }
    *raw_view_out = *decompressed_buf;
    return Status::Ok();
  }

  if (meta.compression == ColumnarCompression::LZ4) {
    if (stored_bytes.size() >
            static_cast<size_t>(std::numeric_limits<int>::max()) ||
        decompressed_buf->size() >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PAX decode: LZ4 Mini-Block exceeds maximum int length");
    }
    const int res = LZ4_decompress_safe(
        stored_bytes.data(), decompressed_buf->data(),
        static_cast<int>(stored_bytes.size()),
        static_cast<int>(decompressed_buf->size()));
    if (res < 0 || static_cast<uint32_t>(res) != meta.uncompressed_size) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PAX decode: LZ4 decompression failed for Mini-Block");
    }
    *raw_view_out = *decompressed_buf;
    return Status::Ok();
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PAX decode: unknown Mini-Block compression tag");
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

[[nodiscard]] Status BuildRowMapping(const MiniBlockMeta& meta,
                                     const uint8_t* raw_data, size_t raw_size,
                                     const SelectionVector* optional_sel,
                                     uint32_t sel_count,
                                     PaxDecodeScratch* scratch,
                                     RowMapping* out_map,
                                     size_t* payload_offset) {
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
  const size_t bitmap_bytes = has_bitmap ? ValidityBitmapBytes(row_count) : 0u;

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
        dst[k] = DecodeFixedAt<Tid>(payload + static_cast<size_t>(k) * kElemBytes);
      }
    }
    return;
  }

  const uint32_t* s2d = row_map.slot_to_dense;
  if (!row_map.has_nulls) {
    for (uint32_t k = 0; k < out_n; ++k) {
      dst[k] =
          DecodeFixedAt<Tid>(payload + static_cast<size_t>(s2d[k]) * kElemBytes);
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
    const uint32_t run_len = LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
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
      dst[k] = DecodeFixedAt<Tid>(dict_ptr + static_cast<size_t>(code) * kElemBytes);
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
      dst[k] = DecodeFixedAt<Tid>(dict_ptr + static_cast<size_t>(code) * kElemBytes);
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
      dst[k] = DecodeFixedAt<Tid>(dict_ptr + static_cast<size_t>(code) * kElemBytes);
    }
  }
  return Status::Ok();
}

// Decodes `PLAIN` byte-slice varlen values (`TEXT`/`BYTEA`/`JSONB`) directly
// into `out_vec`'s `StringHeap`, using a single bulk `AllocateBytes` +
// `std::memcpy` on the identity path.
void DecodePlainVarlenBytes(const ParsedVarlenPlain& parsed,
                            const RowMapping& row_map, Vector* out_vec) {
  constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();
  const uint32_t out_n = row_map.out_count;
  std::string_view* str_dst = out_vec->GetData<std::string_view>();
  StringHeap& heap = out_vec->GetStringHeapMutable();

  if (row_map.is_identity) {
    const uint32_t copy_bytes =
        (out_n == parsed.count)
            ? parsed.total_bytes
            : LoadU32Le(parsed.offsets_ptr + static_cast<size_t>(out_n) * 4u);
    if (copy_bytes == 0) {
      std::fill_n(str_dst, out_n, std::string_view("", 0));
      return;
    }

    char* bulk = heap.AllocateBytes(copy_bytes);
    std::memcpy(bulk, parsed.flat_bytes, copy_bytes);

    uint32_t prev = 0;
    const uint8_t* offsets = parsed.offsets_ptr;
    for (uint32_t k = 0; k < out_n; ++k) {
      const uint32_t cur =
          LoadU32Le(offsets + static_cast<size_t>(k + 1u) * 4u);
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
    const ParsedVarlenPlain& parsed_dict, uint32_t dict_size,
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

  const uint64_t base_val = LoadU64Le(payload);
  const uint8_t bit_width = payload[8];
  if (bit_width > 64u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX decode: invalid bit_width {} > 64", bit_width);
  }

  const size_t packed_count = (encoding == PaxEncoding::FOR_BITPACK)
                                  ? static_cast<size_t>(non_null_count)
                                  : static_cast<size_t>(non_null_count - 1u);
  const size_t needed = BitPackedBytes(packed_count, bit_width);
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
    BitUnpackStream(hdr.stream, hdr.stream_avail, out_count, hdr.bit_width,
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
    BitUnpackStream(hdr.stream, hdr.stream_avail, out_count - 1u, hdr.bit_width,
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

// -----------------------------------------------------------------------------
// Protobuf Enum Mapping Helpers (Confined to `pax_codec.cpp`)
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
    default:
      return Status::Errorf(SqlState::INTERNAL_ERROR,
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

}  // namespace

void ZstdDCtxDeleter::operator()(void* ptr) const noexcept {
  if (ptr != nullptr) {
    ZSTD_freeDCtx(static_cast<ZSTD_DCtx*>(ptr));
  }
}

// =============================================================================
// Mini-Block Encoder
// =============================================================================

Result<EncodedMiniBlock> EncodePaxMiniBlock(
    const PaxRawColumnSlice& slice, ColumnarCompression compression,
    int zstd_level, std::optional<PaxEncoding> forced_encoding) {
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
  const bool is_varlen = IsVarLenPaxType(slice.type.id);
  const size_t elem_bytes = FixedElementBytes(slice.type.id);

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
  const size_t rle_val_bytes =
      is_varlen ? ((num_runs + 1u) * 4u + rle_varlen_bytes)
                : (num_runs * elem_bytes);
  const size_t rle_size = 4u + num_runs * 4u + rle_val_bytes;

  // Step 3: Analyze `DELTA_BITPACK` & `FOR_BITPACK` for integer-like types.
  const bool int_bitpackable =
      IsBitpackableIntType(slice.type.id) || slice.is_unsigned_u64;
  bool is_monotonic = false;
  uint8_t delta_bw = 64;
  size_t delta_size = std::numeric_limits<size_t>::max();
  uint64_t for_min_u64 = 0;
  uint8_t for_bw = 64;
  size_t for_size = std::numeric_limits<size_t>::max();

  if (int_bitpackable && n >= 2u) {
    is_monotonic = true;
    uint64_t max_delta = 0;

    if (slice.is_unsigned_u64) {
      uint64_t prev = ReadIntAsU64(slice, non_null_rows[0]);
      uint64_t min_v = prev;
      uint64_t max_v = prev;
      for (size_t i = 1; i < n; ++i) {
        const uint64_t cur = ReadIntAsU64(slice, non_null_rows[i]);
        if (cur < min_v) min_v = cur;
        if (cur > max_v) max_v = cur;
        if (is_monotonic) {
          if (cur < prev) {
            is_monotonic = false;
          } else {
            const uint64_t d = cur - prev;
            if (d > max_delta) max_delta = d;
          }
        }
        prev = cur;
      }
      for_min_u64 = min_v;
      const uint64_t range = max_v - min_v;
      for_bw = (range == 0) ? 0u : static_cast<uint8_t>(std::bit_width(range));
    } else {
      int64_t prev = static_cast<int64_t>(ReadIntAsU64(slice, non_null_rows[0]));
      int64_t min_v = prev;
      int64_t max_v = prev;
      for (size_t i = 1; i < n; ++i) {
        const int64_t cur =
            static_cast<int64_t>(ReadIntAsU64(slice, non_null_rows[i]));
        if (cur < min_v) min_v = cur;
        if (cur > max_v) max_v = cur;
        if (is_monotonic) {
          if (cur < prev) {
            is_monotonic = false;
          } else {
            const uint64_t d =
                static_cast<uint64_t>(cur) - static_cast<uint64_t>(prev);
            if (d > max_delta) max_delta = d;
          }
        }
        prev = cur;
      }
      for_min_u64 = static_cast<uint64_t>(min_v);
      const uint64_t range =
          static_cast<uint64_t>(max_v) - static_cast<uint64_t>(min_v);
      for_bw = (range == 0) ? 0u : static_cast<uint8_t>(std::bit_width(range));
    }

    for_size = 9u + BitPackedBytes(n, for_bw);
    if (is_monotonic) {
      delta_bw =
          (max_delta == 0) ? 0u : static_cast<uint8_t>(std::bit_width(max_delta));
      delta_size = 9u + BitPackedBytes(n - 1u, delta_bw);
    }
  }

  // Step 4: Choose encoding (either forced for testing or adaptive priority:
  //   1. RLE when `num_runs <= row_count / 4`
  //   2. DICTIONARY when `distinct <= min(4096, row_count / 2)`
  //   3. DELTA_BITPACK / FOR_BITPACK for integer-like types
  //   4. PLAIN fallback).
  PaxEncoding chosen = PaxEncoding::PLAIN;
  DictionaryCandidate dict_cand;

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
        chosen = dict_cand.eligible ? PaxEncoding::DICTIONARY
                                    : PaxEncoding::PLAIN;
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
    }
  } else {
    const bool rle_eligible =
        (n >= 4u) && (num_runs <= n / 4u) && (rle_size < plain_size);
    if (rle_eligible) {
      chosen = PaxEncoding::RLE;
    } else {
      const size_t dict_cap = std::min<size_t>(4096u, n / 2u);
      if (n >= 4u && dict_cap >= 1u) {
        dict_cand = BuildDictionaryCandidate(slice, non_null_rows, dict_cap);
      }

      if (dict_cand.eligible && dict_cand.encoded_bytes < plain_size) {
        chosen = PaxEncoding::DICTIONARY;
      } else if (int_bitpackable && n >= 2u) {
        if (is_monotonic && delta_size <= for_size && delta_size < plain_size) {
          chosen = PaxEncoding::DELTA_BITPACK;
        } else if (for_size < plain_size) {
          chosen = PaxEncoding::FOR_BITPACK;
        } else {
          chosen = PaxEncoding::PLAIN;
        }
      } else {
        chosen = PaxEncoding::PLAIN;
      }
    }
  }

  // Step 5: Assemble uncompressed Mini-Block payload `[optional validity bitmap
  // | encoded non-NULL values]`.
  std::string raw;
  const bool emit_bitmap = (null_count > 0 && null_count < slice.row_count);
  const size_t bitmap_bytes =
      emit_bitmap ? ValidityBitmapBytes(slice.row_count) : 0u;
  raw.reserve(bitmap_bytes + std::min(plain_size, size_t{65536}));

  if (emit_bitmap) {
    raw.resize(bitmap_bytes, '\0');
    for (uint32_t i = 0; i < slice.row_count; ++i) {
      if (IsRowValid(slice, i)) {
        raw[i >> 3u] = static_cast<char>(
            static_cast<uint8_t>(raw[i >> 3u]) | static_cast<uint8_t>(1u << (i & 7u)));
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
      if (Status st = EncodePlainValues(slice, dict_cand.dict_local_indices,
                                        &raw);
          !st.ok()) {
        return st;
      }
      raw.push_back(static_cast<char>(dict_cand.code_bit_width));
      BitPackU64(dict_cand.codes, dict_cand.code_bit_width, &raw);
      break;
    }

    case PaxEncoding::FOR_BITPACK: {
      binary_codec::AppendU64Le(&raw, for_min_u64);
      raw.push_back(static_cast<char>(for_bw));
      std::vector<uint64_t> offsets(n);
      for (size_t i = 0; i < n; ++i) {
        offsets[i] = ReadIntAsU64(slice, non_null_rows[i]) - for_min_u64;
      }
      BitPackU64(offsets, for_bw, &raw);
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
      BitPackU64(deltas, delta_bw, &raw);
      break;
    }
  }

  if (raw.size() > kMaxMiniBlockUncompressedBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX encode: Mini-Block uncompressed payload {} bytes exceeds limit {}",
        raw.size(), kMaxMiniBlockUncompressedBytes);
  }

  // Step 6: Conditional outer compression (< 95% threshold) and XXH3 checksum.
  ColumnarCompression actual_comp = ColumnarCompression::NONE;
  ApplyOuterCompression(raw, compression, zstd_level, &result.payload,
                        &actual_comp);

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
// Mini-Block Decoders
// =============================================================================

// Writes one decoded varlen cell (`TEXT`/`BYTEA`/`JSONB` via hoisted `str_dst`
// + `str_heap`, or `ARRAY`/`STRUCT` via `DecodeCompositeCell`) into `out_vec`
// at `out_slot`.
[[nodiscard]] inline Status WriteVarlenCell(const LogicalType& col_type,
                                            std::string_view cell,
                                            Vector* out_vec,
                                            std::string_view* str_dst,
                                            StringHeap* str_heap,
                                            uint32_t out_slot) {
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
  if (Status st = VerifyAndDecompressMiniBlock(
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
  const bool is_varlen = IsVarLenPaxType(col_type.id);
  const bool is_varlen_bytes = col_type.IsVarLenBytes();
  const size_t elem_bytes = FixedElementBytes(col_type.id);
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

      ParsedVarlenPlain parsed;
      size_t consumed = 0;
      if (Status st =
              ParseVarlenPlain(payload, avail, non_null_count, &parsed, &consumed);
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
      const uint32_t num_runs = LoadU32Le(payload);
      const size_t lens_bytes = static_cast<size_t>(num_runs) * 4u;
      if (num_runs == 0 || num_runs > non_null_count ||
          avail < 4u + lens_bytes) {
        return Status::Error(SqlState::INTERNAL_ERROR,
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
              LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
          if (run_len == 0 || total_len + run_len > non_null_count) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "PAX decode: corrupt RLE run length sum");
          }
          total_len += run_len;
        }
        if (total_len != non_null_count) {
          return Status::Error(SqlState::INTERNAL_ERROR,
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
            LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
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

      ParsedVarlenPlain parsed_vals;
      size_t consumed = 0;
      if (Status st = ParseVarlenPlain(val_ptr, val_avail, num_runs,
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
      const uint32_t dict_size = LoadU32Le(payload);
      if (dict_size == 0 || dict_size > non_null_count) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: invalid DICTIONARY size");
      }

      const uint8_t* dict_ptr = payload + 4u;
      const size_t dict_avail = avail - 4u;
      size_t dict_bytes = 0;
      ParsedVarlenPlain parsed_dict;

      if (!is_varlen) {
        if (elem_bytes == 0 ||
            dict_avail < static_cast<size_t>(dict_size) * elem_bytes) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PAX decode: truncated DICTIONARY fixed entries");
        }
        dict_bytes = static_cast<size_t>(dict_size) * elem_bytes;
      } else {
        if (Status st = ParseVarlenPlain(dict_ptr, dict_avail, dict_size,
                                         &parsed_dict, &dict_bytes);
            !st.ok()) {
          return st;
        }
      }

      if (dict_avail < dict_bytes + 1u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: truncated DICTIONARY code width");
      }
      const uint8_t code_bw = dict_ptr[dict_bytes];
      if (Status st = BitUnpackU64(dict_ptr + dict_bytes + 1u,
                                   dict_avail - dict_bytes - 1u, non_null_count,
                                   code_bw, &ws->u64_buf);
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
                   ? DecodeDictVarlenBytesTyped<false>(parsed_dict, dict_size,
                                                       codes, row_map, ws,
                                                       out_vec)
                   : DecodeDictVarlenBytesTyped<true>(parsed_dict, dict_size,
                                                      codes, row_map, ws,
                                                      out_vec);
      }

      ValidityMask* validity =
          (!row_map.is_identity && row_map.has_nulls) ? &out_vec->validity()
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
      if (!IsBitpackableIntType(col_type.id)) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "PAX decode: bit-packed integer encoding invalid for column type {}",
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
  if (Status st = VerifyAndDecompressMiniBlock(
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
      if constexpr (kIsLittleEndian) {
        std::memcpy(dst, payload, static_cast<size_t>(n) * sizeof(uint64_t));
      } else {
        for (uint32_t i = 0; i < n; ++i) {
          dst[i] = LoadU64Le(payload + static_cast<size_t>(i) * 8u);
        }
      }
      return Status::Ok();
    }

    case PaxEncoding::RLE: {
      if (avail < 4u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PAX decode: truncated RLE run count");
      }
      const uint32_t num_runs = LoadU32Le(payload);
      const size_t lens_bytes = static_cast<size_t>(num_runs) * 4u;
      if (num_runs == 0 || num_runs > n || avail < 4u + lens_bytes) {
        return Status::Error(SqlState::INTERNAL_ERROR,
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
            LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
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
            LoadU32Le(run_lens_ptr + static_cast<size_t>(r) * 4u);
        const uint64_t val = LoadU64Le(val_ptr + static_cast<size_t>(r) * 8u);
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
      const uint32_t dict_size = LoadU32Le(payload);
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
      if (Status st = BitUnpackU64(dict_ptr + dict_bytes + 1u,
                                   dict_avail - dict_bytes - 1u, n, code_bw,
                                   &ws->u64_buf);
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
        dst[i] = LoadU64Le(dict_ptr + static_cast<size_t>(code) * 8u);
      }
      return Status::Ok();
    }

    case PaxEncoding::FOR_BITPACK:
    case PaxEncoding::DELTA_BITPACK: {
      BitpackedHeader hdr;
      if (Status st = ParseAndValidateBitpacked(meta.encoding, payload, avail,
                                                n, &hdr);
          !st.ok()) {
        return st;
      }
      out_ts->resize(n);
      UnpackBitpackedToPtr<uint64_t>(meta.encoding, hdr, n, out_ts->data());
      return Status::Ok();
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PAX decode: unknown PaxEncoding tag");
}

// =============================================================================
// Protobuf Footer Serialization (`columnar/proto/columnar.pb.h`)
// =============================================================================

Result<std::string> EncodePaxFooter(const PaxSegmentFooter& footer) {
  pb::PaxSegmentFooterPb msg;
  msg.set_format_version(footer.format_version);
  msg.set_segment_id(footer.segment_id);
  msg.set_table_id(footer.table_id);
  msg.set_storage_id(footer.storage_id);
  msg.set_schema_version(footer.schema_version);
  msg.set_total_rows(footer.total_rows);
  msg.set_min_commit_ts(footer.min_commit_ts);
  msg.set_max_commit_ts(footer.max_commit_ts);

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

  PaxSegmentFooter out;
  out.format_version = msg.format_version();
  out.segment_id = msg.segment_id();
  out.table_id = msg.table_id();
  out.storage_id = msg.storage_id();
  out.schema_version = static_cast<uint16_t>(msg.schema_version());
  out.total_rows = msg.total_rows();
  out.min_commit_ts = msg.min_commit_ts();
  out.max_commit_ts = msg.max_commit_ts();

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
    const TableCatalogEntry* table) {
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

  return ZoneMapPruneResult::KEEP;
}

}  // namespace rocksql
