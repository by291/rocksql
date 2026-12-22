// =============================================================================
// columnar/pax_ts_codecs.cpp — Lossless PAX Time-Series Mini-Block Codecs
//                              (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`)
// =============================================================================
//
// Self-contained implementation of Stage 3B bit-exact lossless time-series
// encodings inside `src/columnar/`. Uses strictly unsigned modular arithmetic
// and guarded bit-shifts so ASan + UBSan report zero undefined behavior across
// arbitrary IEEE-754 bit patterns and extreme 64-bit integer boundaries.
// =============================================================================

#include "columnar/pax_ts_codecs.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "columnar/pax_codec_internal.hpp"
#include "common/base/binary_codec.hpp"

namespace rocksql::pax_ts {
namespace {

// -----------------------------------------------------------------------------
// Shared Typed Narrowing Helper (`DELTA_OF_DELTA` Decode)
// -----------------------------------------------------------------------------

template <typename DstT>
[[nodiscard]] inline DstT CastU64ToDst(uint64_t v) noexcept {
  if constexpr (std::is_same_v<DstT, uint64_t>) {
    return v;
  } else if constexpr (std::is_same_v<DstT, int64_t>) {
    return static_cast<int64_t>(v);
  } else if constexpr (std::is_same_v<DstT, int32_t>) {
    return static_cast<int32_t>(static_cast<int64_t>(v));
  } else {
    static_assert(sizeof(DstT) == 0, "Unsupported DELTA_OF_DELTA target type");
    return DstT{};
  }
}

template <typename DstT>
[[nodiscard]] Status DecodeDeltaOfDeltaImpl(const uint8_t* payload,
                                            size_t avail,
                                            uint32_t non_null_count,
                                            uint32_t emit_count, DstT* dst) {
  if (non_null_count < kDeltaOfDeltaMinRows) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "PAX DELTA_OF_DELTA decode: invalid non_null_count {} < 3",
        non_null_count);
  }
  if (emit_count > non_null_count) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "PAX DELTA_OF_DELTA decode: emit_count {} > non_null_count {}",
        emit_count, non_null_count);
  }
  if (avail < 17u) {
    return Status::Error(SqlState::DATA_CORRUPTED,
                         "PAX DELTA_OF_DELTA decode: truncated 17-byte header");
  }

  const uint64_t v0 = pax_detail::LoadU64Le(payload);
  const uint64_t d1_init = pax_detail::LoadU64Le(payload + 8u);
  const uint8_t bit_width = payload[16];
  if (bit_width > 64u) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "PAX DELTA_OF_DELTA decode: invalid bit_width {} > 64", bit_width);
  }

  const size_t total_packed = static_cast<size_t>(non_null_count) - 2u;
  const size_t needed_bytes =
      pax_detail::BitPackedBytes(total_packed, bit_width);
  if (avail - 17u < needed_bytes) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "PAX DELTA_OF_DELTA decode: truncated stream (need {} bytes, got {})",
        needed_bytes, avail - 17u);
  }

  if (emit_count == 0) {
    return Status::Ok();
  }

  dst[0] = CastU64ToDst<DstT>(v0);
  if (emit_count == 1u) {
    return Status::Ok();
  }

  uint64_t cur_d1 = d1_init;
  uint64_t cur_v = v0 + cur_d1;
  dst[1] = CastU64ToDst<DstT>(cur_v);
  if (emit_count == 2u) {
    return Status::Ok();
  }

  const size_t unpack_count = static_cast<size_t>(emit_count) - 2u;
  pax_detail::BitUnpackStream(payload + 17u, avail - 17u, unpack_count,
                              bit_width, [&](size_t idx, uint64_t zz) noexcept {
                                cur_d1 += ZigZagDecode64(zz);
                                cur_v += cur_d1;
                                dst[idx + 2u] = CastU64ToDst<DstT>(cur_v);
                              });

  return Status::Ok();
}

// -----------------------------------------------------------------------------
// VLDB 2022 Chimp128 Constants & UB-Free MSB-First Bitstream
// -----------------------------------------------------------------------------

constexpr size_t kChimpRingSize = 128;
constexpr size_t kChimpRingMask = kChimpRingSize - 1u;
constexpr unsigned kChimpRingBits = 7;

// Chimp128 threshold `6 + log2(N) = 6 + 7 = 13` (VLDB 2022 §3.2).
constexpr unsigned kChimpTrailingThreshold = 13;

// 14-bit LSB hash table indexing the most recent occurrence of each trailing
// 14-bit pattern in the active Mini-Block.
constexpr size_t kChimpHashSize = 16384;
constexpr uint64_t kChimpHashMask = kChimpHashSize - 1u;

// Sentinel indicating no prior leading-zero window is active (`stored_leading`).
constexpr uint8_t kChimpNoLeading = 65;

// 8-entry quantized leading-zero table (3-bit code `0..7`).
constexpr std::array<uint8_t, 8> kChimpLeadingDecode = {
    0, 8, 12, 16, 18, 20, 22, 24,
};

// O(1) mapping from `std::countl_zero(x)` (`0..64`) to the largest 3-bit code
// `c` satisfying `kChimpLeadingDecode[c] <= lz`.
constexpr std::array<uint8_t, 65> BuildChimpLeadingEncodeTable() noexcept {
  std::array<uint8_t, 65> tbl{};
  for (size_t lz = 0; lz <= 64u; ++lz) {
    uint8_t code = 0;
    for (uint8_t c = 0; c < 8u; ++c) {
      if (kChimpLeadingDecode[c] <= lz) {
        code = c;
      }
    }
    tbl[lz] = code;
  }
  return tbl;
}

constexpr std::array<uint8_t, 65> kChimpLeadingEncode =
    BuildChimpLeadingEncodeTable();

// MSB-first bit writer guaranteed never to shift by `>= 64`.
class MsbBitWriter {
 public:
  explicit MsbBitWriter(std::string* out) noexcept : out_(out) {}

  void WriteBits(uint64_t val, unsigned nbits) {
    if (nbits == 0) {
      return;
    }
    if (nbits == 64u) {
      WriteBitsSmall(val >> 32u, 32u);
      WriteBitsSmall(val & 0xFFFFFFFFULL, 32u);
      return;
    }
    WriteBitsSmall(val, nbits);
  }

  void Finish() {
    if (bits_in_buf_ == 0) {
      return;
    }
    // Shift remaining bits to MSB of `buf_` (`1 <= 64 - bits_in_buf_ <= 63`).
    const uint64_t aligned = buf_ << (64u - bits_in_buf_);
    const unsigned full_bytes = (bits_in_buf_ + 7u) >> 3u;
    for (unsigned i = 0; i < full_bytes; ++i) {
      const unsigned shift = 56u - i * 8u;
      out_->push_back(static_cast<char>((aligned >> shift) & 0xFFu));
    }
    buf_ = 0;
    bits_in_buf_ = 0;
  }

 private:
  void FlushFullWord(uint64_t word) {
    char bytes[8];
    bytes[0] = static_cast<char>((word >> 56u) & 0xFFu);
    bytes[1] = static_cast<char>((word >> 48u) & 0xFFu);
    bytes[2] = static_cast<char>((word >> 40u) & 0xFFu);
    bytes[3] = static_cast<char>((word >> 32u) & 0xFFu);
    bytes[4] = static_cast<char>((word >> 24u) & 0xFFu);
    bytes[5] = static_cast<char>((word >> 16u) & 0xFFu);
    bytes[6] = static_cast<char>((word >> 8u) & 0xFFu);
    bytes[7] = static_cast<char>(word & 0xFFu);
    out_->append(bytes, 8u);
  }

  // Requires `1 <= nbits <= 63`.
  void WriteBitsSmall(uint64_t val, unsigned nbits) {
    val &= (uint64_t{1} << nbits) - 1u;
    const unsigned space = 64u - bits_in_buf_;

    if (nbits < space) {
      buf_ = (buf_ << nbits) | val;
      bits_in_buf_ += nbits;
      return;
    }

    const unsigned rem = nbits - space;
    const uint64_t top = (rem == 0) ? val : (val >> rem);
    const uint64_t full = (space == 64u) ? top : ((buf_ << space) | top);
    FlushFullWord(full);

    if (rem == 0) {
      buf_ = 0;
      bits_in_buf_ = 0;
    } else {
      buf_ = val & ((uint64_t{1} << rem) - 1u);
      bits_in_buf_ = rem;
    }
  }

  std::string* out_ = nullptr;
  uint64_t buf_ = 0;
  unsigned bits_in_buf_ = 0;
};

// MSB-first bit reader with strict bounds checking and zero shifts `>= 64`.
class MsbBitReader {
 public:
  MsbBitReader(const uint8_t* data, size_t byte_len) noexcept
      : data_(data), byte_len_(byte_len) {}

  [[nodiscard]] bool ReadBits(unsigned nbits, uint64_t* out) noexcept {
    if (nbits == 0) {
      *out = 0;
      return true;
    }
    if (nbits > 56u) {
      uint64_t hi = 0;
      uint64_t lo = 0;
      const unsigned lo_bits = nbits - 32u;
      if (!ReadBitsLe56(32u, &hi) || !ReadBitsLe56(lo_bits, &lo)) {
        return false;
      }
      *out = (hi << lo_bits) | lo;
      return true;
    }
    return ReadBitsLe56(nbits, out);
  }

 private:
  // Requires `1 <= nbits <= 56`. Because we refill bytes only while
  // `acc_bits_ < nbits <= 56`, `acc_bits_` never exceeds `63` after adding `8`.
  [[nodiscard]] bool ReadBitsLe56(unsigned nbits, uint64_t* out) noexcept {
    const size_t avail_bits =
        (byte_len_ - byte_pos_) * 8u + static_cast<size_t>(acc_bits_);
    if (nbits > avail_bits) {
      return false;
    }

    while (acc_bits_ < nbits) {
      acc_ = (acc_ << 8u) | static_cast<uint64_t>(data_[byte_pos_++]);
      acc_bits_ += 8u;
    }

    acc_bits_ -= nbits;
    *out = (acc_ >> acc_bits_) & ((uint64_t{1} << nbits) - 1u);
    return true;
  }

  const uint8_t* data_ = nullptr;
  size_t byte_len_ = 0;
  size_t byte_pos_ = 0;
  uint64_t acc_ = 0;
  unsigned acc_bits_ = 0;
};

}  // namespace

// =============================================================================
// 1. `PAX_ENCODING_DELTA_OF_DELTA (5)`
// =============================================================================

DeltaOfDeltaAnalysis AnalyzeDeltaOfDelta(
    std::span<const uint64_t> vals) noexcept {
  DeltaOfDeltaAnalysis res;
  const size_t n = vals.size();
  if (n < kDeltaOfDeltaMinRows) {
    return res;
  }

  uint64_t prev_v = vals[1];
  uint64_t prev_d1 = vals[1] - vals[0];
  uint64_t max_zz = 0;

  for (size_t i = 2; i < n; ++i) {
    const uint64_t cur_v = vals[i];
    const uint64_t cur_d1 = cur_v - prev_v;
    const uint64_t d2 = cur_d1 - prev_d1;
    const uint64_t zz = ZigZagEncode64(d2);
    if (zz > max_zz) {
      max_zz = zz;
    }
    prev_v = cur_v;
    prev_d1 = cur_d1;
  }

  res.eligible = true;
  res.bit_width =
      (max_zz == 0) ? 0u : static_cast<uint8_t>(std::bit_width(max_zz));
  res.encoded_bytes = 17u + pax_detail::BitPackedBytes(n - 2u, res.bit_width);
  return res;
}

void EncodeDeltaOfDelta(std::span<const uint64_t> vals, uint8_t bit_width,
                        std::string* out) {
  const size_t n = vals.size();
  const uint64_t v0 = vals[0];
  const uint64_t d1_init = vals[1] - v0;

  binary_codec::AppendU64Le(out, v0);
  binary_codec::AppendU64Le(out, d1_init);
  out->push_back(static_cast<char>(bit_width));

  if (bit_width == 0 || n <= 2u) {
    return;
  }

  std::vector<uint64_t> zz_deltas(n - 2u);
  uint64_t prev_v = vals[1];
  uint64_t prev_d1 = d1_init;

  for (size_t i = 2; i < n; ++i) {
    const uint64_t cur_v = vals[i];
    const uint64_t cur_d1 = cur_v - prev_v;
    const uint64_t d2 = cur_d1 - prev_d1;
    zz_deltas[i - 2u] = ZigZagEncode64(d2);
    prev_v = cur_v;
    prev_d1 = cur_d1;
  }

  pax_detail::BitPackU64(zz_deltas, bit_width, out);
}

Status DecodeDeltaOfDeltaI32(const uint8_t* payload, size_t avail,
                             uint32_t non_null_count, uint32_t emit_count,
                             int32_t* dst) {
  return DecodeDeltaOfDeltaImpl<int32_t>(payload, avail, non_null_count,
                                         emit_count, dst);
}

Status DecodeDeltaOfDeltaI64(const uint8_t* payload, size_t avail,
                             uint32_t non_null_count, uint32_t emit_count,
                             int64_t* dst) {
  return DecodeDeltaOfDeltaImpl<int64_t>(payload, avail, non_null_count,
                                         emit_count, dst);
}

Status DecodeDeltaOfDeltaU64(const uint8_t* payload, size_t avail,
                             uint32_t non_null_count, uint32_t emit_count,
                             uint64_t* dst) {
  return DecodeDeltaOfDeltaImpl<uint64_t>(payload, avail, non_null_count,
                                          emit_count, dst);
}

// =============================================================================
// 2. `PAX_ENCODING_ALP (6)` (SIGMOD 2024)
// =============================================================================

bool TryEncodeAlp(std::span<const uint64_t> raw_bits, bool allow_all_exceptions,
                  std::string* out_payload) {
  const size_t n = raw_bits.size();
  if (n < kAlpMinRows || n > kAlpMaxRows) {
    return false;
  }

  // --- Stage 1: Cache-Friendly Windowed Sampling (<= 32 samples) ------------
  // Collect 4 contiguous 8-element micro-windows spaced evenly across `[0, n)`
  // (or all `n` elements when `n <= 32`). Using contiguous 8-row windows avoids
  // power-of-2 stride aliasing on interleaved multi-device time-series blocks
  // (`n = 4096`) while touching at most 4 cache lines.
  constexpr size_t kMaxSamples = 32;
  constexpr size_t kWindowCount = 4;
  constexpr size_t kWindowSize = kMaxSamples / kWindowCount;
  const size_t sample_count = std::min(n, kMaxSamples);
  std::array<double, kMaxSamples> samples{};
  size_t finite_samples = 0;

  if (n <= kMaxSamples) {
    for (size_t s = 0; s < n; ++s) {
      const double v = std::bit_cast<double>(raw_bits[s]);
      samples[s] = v;
      if (std::isfinite(v)) {
        ++finite_samples;
      }
    }
  } else {
    size_t out_s = 0;
    for (size_t w = 0; w < kWindowCount; ++w) {
      const size_t base = (w * (n - kWindowSize)) / (kWindowCount - 1u);
      for (size_t j = 0; j < kWindowSize; ++j) {
        const double v = std::bit_cast<double>(raw_bits[base + j]);
        samples[out_s++] = v;
        if (std::isfinite(v)) {
          ++finite_samples;
        }
      }
    }
  }

  uint8_t best_e = 0;
  uint8_t best_f = 0;
  size_t best_est_bytes = std::numeric_limits<size_t>::max();
  size_t best_sample_exc = sample_count + 1u;

  if (finite_samples > 0) {
    for (uint8_t e = 0; e <= 18u; ++e) {
      // Break outer `e` ONLY if multiplying by `10^e` overflows IEEE-754 double
      // to `±Inf` for every finite sample. Never break outer `e` on
      // `kAlpMaxScaledAbs`: high-precision decimal values with `|v| >= 23`
      // require reaching `e = 14` (where `kAlpInvPow10[14]` has minimal ULP
      // error) together with large `f` (`f = 12..13`).
      bool any_e_finite = false;
      for (size_t s = 0; s < sample_count; ++s) {
        if (std::isfinite(samples[s]) &&
            std::isfinite(samples[s] * kAlpPow10[e])) {
          any_e_finite = true;
          break;
        }
      }
      if (!any_e_finite) {
        break;
      }

      // Iterate `f` downward from `e` to `0`: as `f` decreases, `|scaled|`
      // grows monotonically, so once every finite sample exceeds
      // `kAlpMaxScaledAbs` no smaller `f` can succeed.
      for (int fi = static_cast<int>(e); fi >= 0; --fi) {
        const uint8_t f = static_cast<uint8_t>(fi);
        size_t sample_exc = 0;
        size_t overflow_count = 0;
        bool has_int = false;
        int64_t min_int = 0;
        int64_t max_int = 0;

        for (size_t s = 0; s < sample_count; ++s) {
          const double v = samples[s];
          if (!std::isfinite(v)) {
            ++sample_exc;
            continue;
          }
          const double scaled = (v * kAlpPow10[e]) * kAlpInvPow10[f];
          if (!std::isfinite(scaled) || std::abs(scaled) > kAlpMaxScaledAbs) {
            ++sample_exc;
            ++overflow_count;
            continue;
          }

          int64_t iv = 0;
          if (!TryEncodeAlpDouble(v, e, f, &iv)) {
            ++sample_exc;
          } else {
            if (!has_int) {
              min_int = max_int = iv;
              has_int = true;
            } else {
              if (iv < min_int) {
                min_int = iv;
              }
              if (iv > max_int) {
                max_int = iv;
              }
            }
          }
        }

        if (overflow_count == finite_samples) {
          break;
        }

        const uint64_t range = has_int ? (static_cast<uint64_t>(max_int) -
                                          static_cast<uint64_t>(min_int))
                                       : 0u;
        const uint8_t sample_bw =
            (range == 0) ? 0u : static_cast<uint8_t>(std::bit_width(range));
        const size_t est_exc = (sample_exc * n) / sample_count;
        const size_t est_bytes =
            13u + pax_detail::BitPackedBytes(n, sample_bw) + est_exc * 10u;

        const bool better =
            (est_bytes < best_est_bytes) ||
            (est_bytes == best_est_bytes && sample_exc < best_sample_exc) ||
            (est_bytes == best_est_bytes && sample_exc == best_sample_exc &&
             (e < best_e || (e == best_e && f > best_f)));
        if (better) {
          best_est_bytes = est_bytes;
          best_sample_exc = sample_exc;
          best_e = e;
          best_f = f;
        }
      }
    }

    // Fast bailout on noisy/non-decimal floats before scanning the full block.
    if (!allow_all_exceptions && best_sample_exc * 100u > sample_count * 25u) {
      return false;
    }
  } else if (!allow_all_exceptions) {
    // All sampled values are `NaN`/`±Inf`: let `CHIMP128`/`RLE`/`PLAIN` win.
    return false;
  }

  // --- Stage 2: Full Mini-Block Encoding under `(best_e, best_f)` -----------
  std::vector<int64_t> int_vals(n, 0);
  std::vector<uint16_t> exc_positions;
  std::vector<uint64_t> exc_raw_bits;
  const size_t max_allowed_exc =
      allow_all_exceptions ? n : (n * kAlpMaxExceptionPct) / 100u;

  bool has_valid = false;
  int64_t first_valid_int = 0;
  int64_t min_int = 0;
  int64_t max_int = 0;

  for (size_t i = 0; i < n; ++i) {
    const uint64_t bits = raw_bits[i];
    const double v = std::bit_cast<double>(bits);
    int64_t iv = 0;
    if (TryEncodeAlpDouble(v, best_e, best_f, &iv)) {
      int_vals[i] = iv;
      if (!has_valid) {
        first_valid_int = min_int = max_int = iv;
        has_valid = true;
      } else {
        if (iv < min_int) {
          min_int = iv;
        }
        if (iv > max_int) {
          max_int = iv;
        }
      }
    } else {
      if (exc_positions.size() >= max_allowed_exc) {
        return false;
      }
      exc_positions.push_back(static_cast<uint16_t>(i));
      exc_raw_bits.push_back(bits);
    }
  }

  // Patch exception slots with `first_valid_int` (or `0` when all exceptions)
  // so outliers never widen the unsigned FOR range `[min_int, max_int]`.
  for (uint16_t pos : exc_positions) {
    int_vals[pos] = first_valid_int;
  }

  const uint64_t base_u64 = static_cast<uint64_t>(min_int);
  const uint64_t range =
      has_valid ? (static_cast<uint64_t>(max_int) - base_u64) : 0u;
  const uint8_t bit_width =
      (range == 0) ? 0u : static_cast<uint8_t>(std::bit_width(range));

  std::vector<uint64_t> offsets(n);
  for (size_t i = 0; i < n; ++i) {
    offsets[i] = static_cast<uint64_t>(int_vals[i]) - base_u64;
  }

  const size_t packed_bytes = pax_detail::BitPackedBytes(n, bit_width);
  const size_t exc_count = exc_positions.size();
  out_payload->clear();
  out_payload->reserve(13u + packed_bytes + exc_count * 10u);

  out_payload->push_back(static_cast<char>(best_e));
  out_payload->push_back(static_cast<char>(best_f));
  binary_codec::AppendU64Le(out_payload, base_u64);
  out_payload->push_back(static_cast<char>(bit_width));
  binary_codec::AppendU16Le(out_payload, static_cast<uint16_t>(exc_count));
  pax_detail::BitPackU64(offsets, bit_width, out_payload);

  for (uint16_t pos : exc_positions) {
    binary_codec::AppendU16Le(out_payload, pos);
  }
  for (uint64_t bits : exc_raw_bits) {
    binary_codec::AppendU64Le(out_payload, bits);
  }

  return true;
}

Status DecodeAlp(const uint8_t* payload, size_t avail, uint32_t non_null_count,
                 uint32_t emit_count, double* dst) {
  if (non_null_count == 0 || non_null_count > kAlpMaxRows) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "PAX ALP decode: invalid non_null_count {} (allowed 1..{})",
        non_null_count, kAlpMaxRows);
  }
  if (emit_count > non_null_count) {
    return Status::Errorf(SqlState::DATA_CORRUPTED,
                          "PAX ALP decode: emit_count {} > non_null_count {}",
                          emit_count, non_null_count);
  }
  if (avail < 13u) {
    return Status::Error(SqlState::DATA_CORRUPTED,
                         "PAX ALP decode: truncated 13-byte header");
  }

  const uint8_t e = payload[0];
  const uint8_t f = payload[1];
  const uint64_t base_u64 = pax_detail::LoadU64Le(payload + 2u);
  const uint8_t bit_width = payload[10];
  const uint16_t exc_count = pax_detail::LoadU16Le(payload + 11u);

  if (e > 18u || f > e) {
    return Status::Errorf(SqlState::DATA_CORRUPTED,
                          "PAX ALP decode: invalid (e={}, f={})", e, f);
  }
  if (bit_width > 64u) {
    return Status::Errorf(SqlState::DATA_CORRUPTED,
                          "PAX ALP decode: invalid bit_width {} > 64",
                          bit_width);
  }
  if (exc_count > non_null_count) {
    return Status::Errorf(SqlState::DATA_CORRUPTED,
                          "PAX ALP decode: exc_count {} > non_null_count {}",
                          exc_count, non_null_count);
  }

  const size_t packed_bytes =
      pax_detail::BitPackedBytes(non_null_count, bit_width);
  const size_t exc_pos_bytes = static_cast<size_t>(exc_count) * 2u;
  const size_t exc_val_bytes = static_cast<size_t>(exc_count) * 8u;
  if (avail - 13u < packed_bytes + exc_pos_bytes + exc_val_bytes) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "PAX ALP decode: truncated payload (need {} bytes, got {})",
        13u + packed_bytes + exc_pos_bytes + exc_val_bytes, avail);
  }

  const uint8_t* packed_ptr = payload + 13u;
  const uint8_t* exc_pos_ptr = packed_ptr + packed_bytes;
  const uint8_t* exc_val_ptr = exc_pos_ptr + exc_pos_bytes;

  // Validate ALL exception indices strictly before any writes so corrupt
  // trailing indices never go unnoticed even on prefix `SelectionVector` scans.
  for (uint16_t j = 0; j < exc_count; ++j) {
    const uint16_t pos =
        pax_detail::LoadU16Le(exc_pos_ptr + static_cast<size_t>(j) * 2u);
    if (pos >= non_null_count) {
      return Status::Errorf(
          SqlState::DATA_CORRUPTED,
          "PAX ALP decode: exception position {} >= non_null_count {}", pos,
          non_null_count);
    }
  }

  if (emit_count == 0) {
    return Status::Ok();
  }

  // Tight vectorized unpack + shared `DecodeAlpDouble` two-multiply
  // reconstruction strictly bounded to `emit_count` slots.
  pax_detail::BitUnpackStream(packed_ptr, packed_bytes, emit_count, bit_width,
                              [&](size_t idx, uint64_t offset) noexcept {
                                const int64_t iv =
                                    static_cast<int64_t>(base_u64 + offset);
                                dst[idx] = DecodeAlpDouble(iv, e, f);
                              });

  // Patch bit-exact exceptions that fall within `[0, emit_count)`.
  for (uint16_t j = 0; j < exc_count; ++j) {
    const uint16_t pos =
        pax_detail::LoadU16Le(exc_pos_ptr + static_cast<size_t>(j) * 2u);
    if (pos < emit_count) {
      const uint64_t raw_bits =
          pax_detail::LoadU64Le(exc_val_ptr + static_cast<size_t>(j) * 8u);
      dst[pos] = std::bit_cast<double>(raw_bits);
    }
  }

  return Status::Ok();
}

// =============================================================================
// 3. `PAX_ENCODING_CHIMP128 (7)` (VLDB 2022)
// =============================================================================

bool EncodeChimp128(std::span<const uint64_t> raw_bits,
                    std::string* out_payload) {
  const size_t n = raw_bits.size();
  if (n < kChimp128MinRows ||
      n > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }

  std::array<uint64_t, kChimpRingSize> ring{};
  std::vector<int32_t> indices(kChimpHashSize, -1);

  std::string bitstream;
  bitstream.reserve(n * 4u);
  MsbBitWriter writer(&bitstream);

  const uint64_t v0 = raw_bits[0];
  ring[0] = v0;
  indices[v0 & kChimpHashMask] = 0;
  uint8_t stored_leading = kChimpNoLeading;

  for (size_t i = 1; i < n; ++i) {
    const uint64_t cur = raw_bits[i];
    const int32_t cand_seq = indices[cur & kChimpHashMask];
    const bool cand_valid =
        (cand_seq >= 0) &&
        ((static_cast<int64_t>(i) - static_cast<int64_t>(cand_seq)) <=
         static_cast<int64_t>(kChimpRingSize));

    const size_t prev_seq = i - 1u;
    const uint64_t xor_prev = cur ^ ring[prev_seq & kChimpRingMask];

    size_t ref_seq = prev_seq;
    uint64_t x = xor_prev;
    bool use_ring_slot = false;

    if (cand_valid) {
      const size_t cand_u = static_cast<size_t>(cand_seq);
      const uint64_t xor_cand = cur ^ ring[cand_u & kChimpRingMask];
      if (xor_cand == 0) {
        ref_seq = cand_u;
        x = 0;
        use_ring_slot = true;
      } else if (static_cast<unsigned>(std::countr_zero(xor_cand)) >
                 kChimpTrailingThreshold) {
        ref_seq = cand_u;
        x = xor_cand;
        use_ring_slot = true;
      }
    }

    if (x == 0) {
      // Tag `00`: exact match in ring buffer (`2 + 7 = 9` bits).
      writer.WriteBits(0b00u, 2u);
      writer.WriteBits(static_cast<uint64_t>(ref_seq & kChimpRingMask),
                       kChimpRingBits);
      stored_leading = kChimpNoLeading;
    } else {
      const unsigned tz = static_cast<unsigned>(std::countr_zero(x));
      const unsigned lz_actual = static_cast<unsigned>(std::countl_zero(x));

      if (use_ring_slot || tz > kChimpTrailingThreshold) {
        // Tag `01`: strong trailing-zero match against `ref_seq` (`2 + 7 + 3 +
        // 6 + sig_bits`). Encodes `sig_bits - 1` in 6 bits (`1..64` lossless).
        const uint8_t lz_code = kChimpLeadingEncode[lz_actual];
        const unsigned lz = kChimpLeadingDecode[lz_code];
        const unsigned sig_bits = 64u - lz - tz;
        writer.WriteBits(0b01u, 2u);
        writer.WriteBits(static_cast<uint64_t>(ref_seq & kChimpRingMask),
                         kChimpRingBits);
        writer.WriteBits(lz_code, 3u);
        writer.WriteBits(static_cast<uint64_t>(sig_bits - 1u), 6u);
        writer.WriteBits(x >> tz, sig_bits);
        stored_leading = kChimpNoLeading;
      } else if (stored_leading <= 24u && lz_actual >= stored_leading) {
        // Tag `10`: reuse `stored_leading` against `prev_seq` (`2 + 64 - lz`).
        const unsigned rem_bits = 64u - static_cast<unsigned>(stored_leading);
        writer.WriteBits(0b10u, 2u);
        writer.WriteBits(x, rem_bits);
      } else {
        // Tag `11`: update `stored_leading` against `prev_seq` (`2 + 3 + 64 -
        // lz`).
        const uint8_t lz_code = kChimpLeadingEncode[lz_actual];
        stored_leading = kChimpLeadingDecode[lz_code];
        const unsigned rem_bits = 64u - static_cast<unsigned>(stored_leading);
        writer.WriteBits(0b11u, 2u);
        writer.WriteBits(lz_code, 3u);
        writer.WriteBits(x, rem_bits);
      }
    }

    ring[i & kChimpRingMask] = cur;
    indices[cur & kChimpHashMask] = static_cast<int32_t>(i);
  }

  writer.Finish();

  if (bitstream.size() > std::numeric_limits<uint32_t>::max()) {
    return false;
  }

  out_payload->clear();
  out_payload->reserve(12u + bitstream.size());
  binary_codec::AppendU64Le(out_payload, v0);
  binary_codec::AppendU32Le(out_payload,
                            static_cast<uint32_t>(bitstream.size()));
  out_payload->append(bitstream);
  return true;
}

Status DecodeChimp128(const uint8_t* payload, size_t avail,
                      uint32_t non_null_count, uint32_t emit_count,
                      double* dst) {
  if (non_null_count == 0) {
    return Status::Error(SqlState::DATA_CORRUPTED,
                         "PAX CHIMP128 decode: non_null_count cannot be 0");
  }
  if (emit_count > non_null_count) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "PAX CHIMP128 decode: emit_count {} > non_null_count {}", emit_count,
        non_null_count);
  }
  if (avail < 12u) {
    return Status::Error(SqlState::DATA_CORRUPTED,
                         "PAX CHIMP128 decode: truncated 12-byte header");
  }

  const uint64_t v0 = pax_detail::LoadU64Le(payload);
  const uint32_t bitstream_len = pax_detail::LoadU32Le(payload + 8u);
  if (avail - 12u < bitstream_len) {
    return Status::Errorf(
        SqlState::DATA_CORRUPTED,
        "PAX CHIMP128 decode: truncated bitstream (need {} bytes, got {})",
        bitstream_len, avail - 12u);
  }

  if (emit_count == 0) {
    return Status::Ok();
  }

  std::array<uint64_t, kChimpRingSize> ring{};
  ring[0] = v0;
  dst[0] = std::bit_cast<double>(v0);

  MsbBitReader reader(payload + 12u, bitstream_len);
  uint8_t stored_leading = kChimpNoLeading;

  for (uint32_t i = 1; i < emit_count; ++i) {
    uint64_t tag = 0;
    if (!reader.ReadBits(2u, &tag)) {
      return Status::Error(SqlState::DATA_CORRUPTED,
                           "PAX CHIMP128 decode: truncated control tag");
    }

    uint64_t cur = 0;
    switch (tag) {
      case 0b00u: {
        uint64_t slot = 0;
        if (!reader.ReadBits(kChimpRingBits, &slot)) {
          return Status::Error(SqlState::DATA_CORRUPTED,
                               "PAX CHIMP128 decode: truncated ring slot");
        }
        if (i < kChimpRingSize && slot >= i) {
          return Status::Errorf(
              SqlState::DATA_CORRUPTED,
              "PAX CHIMP128 decode: out-of-history ring slot {} at row {}",
              slot, i);
        }
        cur = ring[slot];
        stored_leading = kChimpNoLeading;
        break;
      }

      case 0b01u: {
        uint64_t slot = 0;
        uint64_t lz_code = 0;
        uint64_t sig_m1 = 0;
        if (!reader.ReadBits(kChimpRingBits, &slot) ||
            !reader.ReadBits(3u, &lz_code) || !reader.ReadBits(6u, &sig_m1)) {
          return Status::Error(SqlState::DATA_CORRUPTED,
                               "PAX CHIMP128 decode: truncated XOR header");
        }
        if (i < kChimpRingSize && slot >= i) {
          return Status::Errorf(
              SqlState::DATA_CORRUPTED,
              "PAX CHIMP128 decode: out-of-history ring slot {} at row {}",
              slot, i);
        }

        const unsigned lz = kChimpLeadingDecode[lz_code];
        const unsigned sig_bits = static_cast<unsigned>(sig_m1) + 1u;
        if (lz + sig_bits > 64u) {
          return Status::Errorf(
              SqlState::DATA_CORRUPTED,
              "PAX CHIMP128 decode: invalid lz ({}) + sig_bits ({}) > 64", lz,
              sig_bits);
        }

        uint64_t center = 0;
        if (!reader.ReadBits(sig_bits, &center)) {
          return Status::Error(SqlState::DATA_CORRUPTED,
                               "PAX CHIMP128 decode: truncated center bits");
        }

        // Safe shift: `sig_bits >= 1` guarantees `tz = 64 - lz - sig_bits < 64`.
        const unsigned tz = 64u - lz - sig_bits;
        cur = ring[slot] ^ (center << tz);
        stored_leading = kChimpNoLeading;
        break;
      }

      case 0b10u: {
        if (stored_leading > 24u) {
          return Status::Error(
              SqlState::DATA_CORRUPTED,
              "PAX CHIMP128 decode: tag 10 without active leading-zero window");
        }
        const unsigned rem_bits = 64u - static_cast<unsigned>(stored_leading);
        uint64_t x = 0;
        if (!reader.ReadBits(rem_bits, &x)) {
          return Status::Error(SqlState::DATA_CORRUPTED,
                               "PAX CHIMP128 decode: truncated tag-10 bits");
        }
        cur = ring[(i - 1u) & kChimpRingMask] ^ x;
        break;
      }

      case 0b11u: {
        uint64_t lz_code = 0;
        if (!reader.ReadBits(3u, &lz_code)) {
          return Status::Error(SqlState::DATA_CORRUPTED,
                               "PAX CHIMP128 decode: truncated tag-11 lz_code");
        }
        stored_leading = kChimpLeadingDecode[lz_code];
        const unsigned rem_bits = 64u - static_cast<unsigned>(stored_leading);
        uint64_t x = 0;
        if (!reader.ReadBits(rem_bits, &x)) {
          return Status::Error(SqlState::DATA_CORRUPTED,
                               "PAX CHIMP128 decode: truncated tag-11 bits");
        }
        cur = ring[(i - 1u) & kChimpRingMask] ^ x;
        break;
      }

      default:
        return Status::Error(SqlState::DATA_CORRUPTED,
                             "PAX CHIMP128 decode: unreachable control tag");
    }

    ring[i & kChimpRingMask] = cur;
    dst[i] = std::bit_cast<double>(cur);
  }

  return Status::Ok();
}

}  // namespace rocksql::pax_ts
