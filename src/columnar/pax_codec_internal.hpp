// =============================================================================
// columnar/pax_codec_internal.hpp — Private PAX Bit-Packing & Codec Primitives
// =============================================================================
//
// Strictly private to `src/columnar/pax_{bitpack,encoder,decoder,ts_codecs}.cpp`
// (enforced by `scripts/check_layer_deps.py` Rule 2ac). Never included by
// `pax_codec.hpp`, upper layers, or tests.
//
// Contains zero `<lz4.h>`, `<zstd.h>`, or `.pb.h` includes so compression
// stays strictly confined to `pax_bitpack.cpp` and Protobuf footer
// serialization stays strictly confined to `pax_encoder.cpp`.
// =============================================================================

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "columnar/pax_codec.hpp"

namespace rocksql::pax_detail {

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
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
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
         id == TypeId::JSONPATH || id == TypeId::VECTOR ||
         id == TypeId::GEOMETRY || id == TypeId::ARRAY || id == TypeId::STRUCT;
}

[[nodiscard]] constexpr bool IsBitpackableIntType(TypeId id) noexcept {
  return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::DATE ||
         id == TypeId::TIMESTAMP || id == TypeId::TIMESTAMPTZ;
}

[[nodiscard]] constexpr size_t ValidityBitmapBytes(
    uint32_t row_count) noexcept {
  return (static_cast<size_t>(row_count) + 7u) / 8u;
}

// -----------------------------------------------------------------------------
// Portable Little-Endian Word Loaders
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

[[maybe_unused]] [[nodiscard]] inline UInt128 DecodeU128Le(
    const uint8_t* p) noexcept {
  const uint64_t lo = LoadU64Le(p);
  const uint64_t hi = LoadU64Le(p + 8);
  return static_cast<UInt128>(lo) | (static_cast<UInt128>(hi) << 64u);
}

// -----------------------------------------------------------------------------
// Tight Bit-Packing Primitives (`0..64` bits via `UInt128` Accumulator)
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr size_t BitPackedBytes(size_t count,
                                              uint8_t bit_width) noexcept {
  return (count * static_cast<size_t>(bit_width) + 7u) / 8u;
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

// -----------------------------------------------------------------------------
// Out-of-Line Primitives Implemented in `pax_bitpack.cpp`
// -----------------------------------------------------------------------------

void AppendU128Le(std::string* out, UInt128 v);

// Serializes a single non-NULL fixed-width element from `slice` at `local_idx`
// into canonical little-endian bytes appended onto `out`.
void AppendFixedElement(const PaxRawColumnSlice& slice, uint32_t local_idx,
                        std::string* out);

void BitPackU64(std::span<const uint64_t> values, uint8_t bit_width,
                std::string* out);

[[nodiscard]] Status BitUnpackU64(const uint8_t* src, size_t avail_bytes,
                                  size_t count, uint8_t bit_width,
                                  std::vector<uint64_t>* out);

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
                                      size_t* consumed_bytes);

void ApplyOuterCompression(const std::string& raw,
                           ColumnarCompression requested, int zstd_level,
                           std::string* out_stored,
                           ColumnarCompression* out_actual);

[[nodiscard]] Status VerifyAndDecompressMiniBlock(
    const MiniBlockMeta& meta, std::string_view stored_bytes,
    std::string* decompressed_buf,
    std::unique_ptr<void, ZstdDCtxDeleter>* zstd_dctx,
    std::string_view* raw_view_out);

}  // namespace rocksql::pax_detail
