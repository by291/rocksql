// =============================================================================
// columnar/pax_bitpack.cpp — PAX Bit-Packing, Endian & LZ4/ZSTD Block Codec
// =============================================================================
//
// Confines `<lz4.h>` and `<zstd.h>` strictly to this translation unit inside
// `rocksql_columnar` (enforced by `scripts/check_layer_deps.py` Rule 2ab).
// Implements portable little-endian fixed-element writers, tight `0..64`-bit
// packing/unpacking, varlen plain frame parsing, and outer block compression/
// decompression with XXH3-64 integrity verification.
// =============================================================================

#include "columnar/pax_codec_internal.hpp"

#include <lz4.h>
#include <zstd.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"

namespace rocksql {

void ZstdDCtxDeleter::operator()(void* ptr) const noexcept {
  if (ptr != nullptr) {
    ZSTD_freeDCtx(static_cast<ZSTD_DCtx*>(ptr));
  }
}

namespace pax_detail {

void AppendU128Le(std::string* out, UInt128 v) {
  binary_codec::AppendU64Le(out, static_cast<uint64_t>(v));
  binary_codec::AppendU64Le(out, static_cast<uint64_t>(v >> 64u));
}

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

}  // namespace pax_detail
}  // namespace rocksql
