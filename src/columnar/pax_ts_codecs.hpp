#pragma once

// =============================================================================
// columnar/pax_ts_codecs.hpp — Lossless PAX Time-Series Mini-Block Codecs
//                              (`DELTA_OF_DELTA`, `ALP`, `CHIMP128`)
// =============================================================================
//
// Private to `src/columnar/` (consumed by `pax_encoder.cpp` and
// `pax_decoder.cpp`). Implements three bit-exact lossless encodings tailored
// for time-series telemetry and monotonic timestamps:
//
//   1. `PAX_ENCODING_DELTA_OF_DELTA (5)`:
//      Unsigned modular 2nd-order delta + portable ZigZag64 + tight BitPack
//      for `INT4`, `DATE`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, and
//      `kSystemCommitTsColId`.
//   2. `PAX_ENCODING_ALP (6)` (SIGMOD 2024):
//      Adaptive Lossless Floating-Point encoding for `FLOAT8` decimal metrics
//      using a single shared inline `DecodeAlpDouble` formula across encoder
//      verification and decoder loops + raw-bit exception patches.
//   3. `PAX_ENCODING_CHIMP128 (7)` (VLDB 2022):
//      128-slot ring-buffer + 14-bit LSB hash XOR bitstream for high-precision
//      or non-decimal `FLOAT8` streams.
//
// Dependency Invariant:
//   Zero Protobuf, LZ4, ZSTD, RocksDB, `server/`, or `pax_codec_internal.hpp`
//   includes in this header.
// =============================================================================

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "common/base/status.hpp"

namespace rocksql::pax_ts {

// -----------------------------------------------------------------------------
// Portable, UB-Free ZigZag64 Primitives (`DELTA_OF_DELTA`)
// -----------------------------------------------------------------------------

// Maps a signed 64-bit two's-complement integer (carried as `uint64_t`) into an
// unsigned ZigZag64 value (`0 -> 0, -1 -> 1, +1 -> 2, -2 -> 3, ...`) using pure
// unsigned arithmetic (zero signed left/right shifts).
[[nodiscard]] constexpr uint64_t ZigZagEncode64(
    uint64_t signed_as_u64) noexcept {
  const uint64_t sign_mask = uint64_t{0} - (signed_as_u64 >> 63u);
  return (signed_as_u64 << 1u) ^ sign_mask;
}

// Exact inverse of `ZigZagEncode64`, returning the two's-complement 64-bit
// signed delta carried as `uint64_t`.
[[nodiscard]] constexpr uint64_t ZigZagDecode64(uint64_t zz) noexcept {
  return (zz >> 1u) ^ (uint64_t{0} - (zz & uint64_t{1}));
}

// -----------------------------------------------------------------------------
// Shared Exact `ALP` Constants & Inline Conversion Helpers
// -----------------------------------------------------------------------------

// Exact powers of 10 from 10^0 to 10^18 (all exactly representable in IEEE-754
// binary64).
inline constexpr std::array<double, 19> kAlpPow10 = {
    1.0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,
    1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18,
};

// Reciprocal powers of 10 from 10^0 to 10^-18 (SIGMOD 2024 ALP `FACT_ARR`),
// allowing fast two-multiply decoding with zero floating-point division.
inline constexpr std::array<double, 19> kAlpInvPow10 = {
    1.0,   1e-1,  1e-2,  1e-3,  1e-4,  1e-5,  1e-6,  1e-7,  1e-8,  1e-9,
    1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18,
};

// Maximum safe `|scaled|` magnitude for ALP's IEEE-754 sweet-number rounding
// trick (`(x + SWEET) - SWEET`) and strictly within signed `int64_t` bounds.
inline constexpr double kAlpMaxScaledAbs = static_cast<double>((1LL << 51) - 1);
inline constexpr double kAlpSweet =
    static_cast<double>((1ULL << 51) + (1ULL << 52));

// Minimum and maximum non-NULL row counts supported by `PAX_ENCODING_ALP`
// (`uint16_t` exception positions cap at `65535`).
inline constexpr size_t kAlpMinRows = 16;
inline constexpr size_t kAlpMaxRows = 65535;
inline constexpr size_t kAlpMaxExceptionPct = 15;

// Minimum non-NULL row count for `PAX_ENCODING_CHIMP128`.
inline constexpr size_t kChimp128MinRows = 16;

// Minimum non-NULL row count for `PAX_ENCODING_DELTA_OF_DELTA`.
inline constexpr size_t kDeltaOfDeltaMinRows = 3;

// Single shared inline reconstruction formula used by BOTH `TryEncodeAlpDouble`
// (bit-exactness verification) and `DecodeAlp` so rounding/contraction can
// never diverge between encode and decode.
[[nodiscard]] inline double DecodeAlpDouble(int64_t int_val, uint8_t e,
                                            uint8_t f) noexcept {
  return (static_cast<double>(int_val) * kAlpPow10[f]) * kAlpInvPow10[e];
}

// Attempts bit-exact ALP encoding of one IEEE-754 double `v` under `(e, f)`.
// UBSan-safe: checks `std::isfinite` and `std::abs(scaled) <= kAlpMaxScaledAbs`
// strictly BEFORE casting to `int64_t`. Automatically routes `-0.0`, `±Inf`,
// `NaN` (preserving arbitrary payloads), subnormals, and precision outliers to
// the exception list.
[[nodiscard]] inline bool TryEncodeAlpDouble(double v, uint8_t e, uint8_t f,
                                             int64_t* out_int) noexcept {
  if (!std::isfinite(v)) {
    return false;
  }

  const double scaled = (v * kAlpPow10[e]) * kAlpInvPow10[f];
  if (!std::isfinite(scaled) || std::abs(scaled) > kAlpMaxScaledAbs) {
    return false;
  }

  const double rounded = (scaled + kAlpSweet) - kAlpSweet;
  const int64_t int_val = static_cast<int64_t>(rounded);
  if (std::bit_cast<uint64_t>(DecodeAlpDouble(int_val, e, f)) !=
      std::bit_cast<uint64_t>(v)) {
    return false;
  }

  *out_int = int_val;
  return true;
}

// -----------------------------------------------------------------------------
// 1. `PAX_ENCODING_DELTA_OF_DELTA (5)`
// -----------------------------------------------------------------------------

struct DeltaOfDeltaAnalysis {
  bool eligible = false;
  uint8_t bit_width = 64;
  size_t encoded_bytes = 0;
};

// Scans `vals` (`vals.size() >= 3`) in one pass to determine the exact
// ZigZag64 second-order delta `bit_width` and serialized byte length without
// allocating the bit-packed payload buffer.
[[nodiscard]] DeltaOfDeltaAnalysis AnalyzeDeltaOfDelta(
    std::span<const uint64_t> vals) noexcept;

// Appends the `DELTA_OF_DELTA` wire payload for `vals` (`vals.size() >= 3`)
// onto `out` using the precomputed `bit_width`.
void EncodeDeltaOfDelta(std::span<const uint64_t> vals, uint8_t bit_width,
                        std::string* out);

// Validates and decodes `DELTA_OF_DELTA` into `dst[0 .. emit_count - 1]`
// (`emit_count <= non_null_count`, supporting prefix `SelectionVector` scans
// without writing past `emit_count`).
[[nodiscard]] Status DecodeDeltaOfDeltaI32(const uint8_t* payload, size_t avail,
                                           uint32_t non_null_count,
                                           uint32_t emit_count, int32_t* dst);

[[nodiscard]] Status DecodeDeltaOfDeltaI64(const uint8_t* payload, size_t avail,
                                           uint32_t non_null_count,
                                           uint32_t emit_count, int64_t* dst);

[[nodiscard]] Status DecodeDeltaOfDeltaU64(const uint8_t* payload, size_t avail,
                                           uint32_t non_null_count,
                                           uint32_t emit_count, uint64_t* dst);

// -----------------------------------------------------------------------------
// 2. `PAX_ENCODING_ALP (6)`
// -----------------------------------------------------------------------------

// Attempts to encode `raw_bits` (`std::bit_cast<uint64_t>(double)`) via ALP.
// Returns `true` and populates `*out_payload` (replacing any existing content)
// iff `16 <= raw_bits.size() <= 65535` and exception count is within budget
// (`<= 15%`, or up to `100%` when `allow_all_exceptions` is true for forced
// encoding tests).
[[nodiscard]] bool TryEncodeAlp(std::span<const uint64_t> raw_bits,
                                bool allow_all_exceptions,
                                std::string* out_payload);

// Validates and decodes an `ALP` Mini-Block payload into
// `dst[0 .. emit_count - 1]` (`emit_count <= non_null_count`). Always validates
// header bounds and every exception position `< non_null_count` before writing.
[[nodiscard]] Status DecodeAlp(const uint8_t* payload, size_t avail,
                               uint32_t non_null_count, uint32_t emit_count,
                               double* dst);

// -----------------------------------------------------------------------------
// 3. `PAX_ENCODING_CHIMP128 (7)`
// -----------------------------------------------------------------------------

// Encodes `raw_bits` (`std::bit_cast<uint64_t>(double)`) via VLDB 2022
// Chimp128. Returns `true` and populates `*out_payload` iff
// `raw_bits.size() >= 16`.
[[nodiscard]] bool EncodeChimp128(std::span<const uint64_t> raw_bits,
                                  std::string* out_payload);

// Validates and decodes a `CHIMP128` Mini-Block payload into
// `dst[0 .. emit_count - 1]` (`emit_count <= non_null_count`).
[[nodiscard]] Status DecodeChimp128(const uint8_t* payload, size_t avail,
                                    uint32_t non_null_count,
                                    uint32_t emit_count, double* dst);

}  // namespace rocksql::pax_ts
