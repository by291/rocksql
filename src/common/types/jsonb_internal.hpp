// =============================================================================
// common/types/jsonb_internal.hpp — Private Zero-Copy Binary JSONB View Helpers
// =============================================================================
//
// Strictly private to `src/common/types/jsonb_{codec,gin,key_codec,ops,patch}.cpp`
// (enforced by `scripts/check_layer_deps.py` Rule 2ac). Never included by
// `jsonb_utils.hpp`, upper layers, or tests.
//
// Contains zero `<simdjson.h>` and zero `thread_local` declarations so
// `simdjson` ingestion stays strictly confined to `jsonb_codec.cpp`.
// =============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "common/base/binary_codec.hpp"
#include "common/types/jsonb_utils.hpp"

namespace rocksql::jsonb::detail {

// Maximum exponent magnitude accepted for exact `int32_t` MemComparable keys.
constexpr int64_t kMaxAbsJsonbExponent = 1'000'000'000LL;

// Number payload flag bits stored right after `BinaryTag::kNumber`.
constexpr uint8_t kNumFlagNeg = 0x01;
constexpr uint8_t kNumFlagRawMatchesSig = 0x02;

// Formats a normalized scientific-notation JSONB number (`neg`, `exp10`,
// `sig_digits`) back to canonical decimal text (defined in `jsonb_codec.cpp`).
[[nodiscard]] std::string FormatDecimalFromNormalized(
    bool neg, int32_t exp10, std::string_view sig_digits);

struct BinaryNumberView {
  bool neg = false;
  int32_t exp10 = 0;
  std::string_view sig_digits;
  std::string_view raw;
};

// Appends TiDB-style prefix-free 8-byte chunked encoding of `s` onto `*out`
// (defined in `jsonb_key_codec.cpp`, shared with `jsonb_gin.cpp`).
void EncodeBytesChunked(std::string_view s, std::string* out);

// Appends the canonical prefix-free MemComparable encoding of `nv` (mapping
// `0`/`-0.0` to `0x02` and `1`/`1.0`/`1e0` to identical bytes) onto `*out`
// (defined in `jsonb_key_codec.cpp`, shared with `jsonb_gin.cpp`).
void EncodeJsonbNumberCanonical(const BinaryNumberView& nv, std::string* out);

[[nodiscard]] inline bool ReadBinaryStringView(std::string_view bin,
                                               std::string_view* out) noexcept {
  if (bin.size() < 5u || static_cast<BinaryTag>(static_cast<uint8_t>(bin[0])) !=
                             BinaryTag::kString) {
    return false;
  }

  const uint32_t len = binary_codec::DecodeU32Le(bin.data() + 1);
  if (5u + static_cast<size_t>(len) != bin.size()) {
    return false;
  }

  *out = bin.substr(5u, len);
  return true;
}

[[nodiscard]] inline bool ReadBinaryNumberView(std::string_view bin,
                                               BinaryNumberView* out) noexcept {
  // Minimum header: tag(1) + flags(1) + exp10(4) + sig_len(4) = 10 bytes.
  if (bin.size() < 10u || static_cast<BinaryTag>(static_cast<uint8_t>(
                              bin[0])) != BinaryTag::kNumber) {
    return false;
  }

  const uint8_t flags = static_cast<uint8_t>(bin[1]);
  const int32_t exp10 =
      static_cast<int32_t>(binary_codec::DecodeU32Le(bin.data() + 2));
  const uint32_t sig_len = binary_codec::DecodeU32Le(bin.data() + 6);
  if (10u + static_cast<size_t>(sig_len) > bin.size()) {
    return false;
  }

  const std::string_view sig = bin.substr(10u, sig_len);
  std::string_view raw = sig;

  if ((flags & kNumFlagRawMatchesSig) == 0) {
    const size_t raw_len_pos = 10u + static_cast<size_t>(sig_len);
    if (raw_len_pos + 4u > bin.size()) {
      return false;
    }

    const uint32_t raw_len =
        binary_codec::DecodeU32Le(bin.data() + raw_len_pos);
    if (raw_len_pos + 4u + static_cast<size_t>(raw_len) != bin.size()) {
      return false;
    }

    raw = bin.substr(raw_len_pos + 4u, raw_len);
  } else if (10u + static_cast<size_t>(sig_len) != bin.size()) {
    return false;
  }

  out->neg = (flags & kNumFlagNeg) != 0;
  out->exp10 = exp10;
  out->sig_digits = sig;
  out->raw = raw;
  return true;
}

struct BinaryArrayView {
  std::string_view bin;
  uint32_t count = 0;
  size_t payload_start = 0;

  // Bounds-checked element slice extraction; returns `false` on corrupt or
  // non-monotonic end offsets rather than throwing inside `noexcept` code.
  [[nodiscard]] bool TryElem(uint32_t i, std::string_view* out) const noexcept {
    if (i >= count) {
      return false;
    }
    const size_t start =
        (i == 0) ? 0u
                 : static_cast<size_t>(binary_codec::DecodeU32Le(
                       bin.data() + 5u + static_cast<size_t>(i - 1u) * 4u));
    const size_t end = static_cast<size_t>(binary_codec::DecodeU32Le(
        bin.data() + 5u + static_cast<size_t>(i) * 4u));
    if (start > end || end > bin.size() - payload_start) {
      return false;
    }
    *out = bin.substr(payload_start + start, end - start);
    return true;
  }
};

[[nodiscard]] inline bool ReadBinaryArrayView(std::string_view bin,
                                              BinaryArrayView* out) noexcept {
  if (bin.size() < 5u || static_cast<BinaryTag>(static_cast<uint8_t>(bin[0])) !=
                             BinaryTag::kArray) {
    return false;
  }

  const uint32_t count = binary_codec::DecodeU32Le(bin.data() + 1);
  if (static_cast<size_t>(count) > (bin.size() - 5u) / 4u) {
    return false;
  }

  const size_t payload_start = 5u + static_cast<size_t>(count) * 4u;
  const size_t total_payload_bytes =
      (count == 0)
          ? 0u
          : static_cast<size_t>(binary_codec::DecodeU32Le(
                bin.data() + 5u + static_cast<size_t>(count - 1u) * 4u));
  if (total_payload_bytes != bin.size() - payload_start) {
    return false;
  }

  out->bin = bin;
  out->count = count;
  out->payload_start = payload_start;
  return true;
}

struct BinaryObjectView {
  std::string_view bin;
  uint32_t count = 0;
  size_t val_offs_pos = 0;
  size_t keys_start = 0;
  size_t vals_start = 0;

  // Bounds-checked key slice extraction constrained strictly to `[keys_start,
  // vals_start)` so corrupt offsets can never throw or bleed into values.
  [[nodiscard]] bool TryKey(uint32_t i, std::string_view* out) const noexcept {
    if (i >= count) {
      return false;
    }
    const size_t start =
        (i == 0) ? 0u
                 : static_cast<size_t>(binary_codec::DecodeU32Le(
                       bin.data() + 5u + static_cast<size_t>(i - 1u) * 4u));
    const size_t end = static_cast<size_t>(binary_codec::DecodeU32Le(
        bin.data() + 5u + static_cast<size_t>(i) * 4u));
    if (start > end || end > vals_start - keys_start) {
      return false;
    }
    *out = bin.substr(keys_start + start, end - start);
    return true;
  }

  // Bounds-checked value slice extraction constrained strictly to `[vals_start,
  // bin.size())`.
  [[nodiscard]] bool TryVal(uint32_t i, std::string_view* out) const noexcept {
    if (i >= count) {
      return false;
    }
    const size_t start = (i == 0)
                             ? 0u
                             : static_cast<size_t>(binary_codec::DecodeU32Le(
                                   bin.data() + val_offs_pos +
                                   static_cast<size_t>(i - 1u) * 4u));
    const size_t end = static_cast<size_t>(binary_codec::DecodeU32Le(
        bin.data() + val_offs_pos + static_cast<size_t>(i) * 4u));
    if (start > end || end > bin.size() - vals_start) {
      return false;
    }
    *out = bin.substr(vals_start + start, end - start);
    return true;
  }
};

[[nodiscard]] inline bool ReadBinaryObjectView(std::string_view bin,
                                               BinaryObjectView* out) noexcept {
  if (bin.size() < 5u || static_cast<BinaryTag>(static_cast<uint8_t>(bin[0])) !=
                             BinaryTag::kObject) {
    return false;
  }

  const uint32_t count = binary_codec::DecodeU32Le(bin.data() + 1);
  if (static_cast<size_t>(count) > (bin.size() - 5u) / 8u) {
    return false;
  }

  const size_t val_offs_pos = 5u + static_cast<size_t>(count) * 4u;
  const size_t keys_start = val_offs_pos + static_cast<size_t>(count) * 4u;

  const size_t total_key_bytes =
      (count == 0)
          ? 0u
          : static_cast<size_t>(binary_codec::DecodeU32Le(
                bin.data() + 5u + static_cast<size_t>(count - 1u) * 4u));
  if (total_key_bytes > bin.size() - keys_start) {
    return false;
  }

  const size_t vals_start = keys_start + total_key_bytes;
  const size_t total_val_bytes =
      (count == 0) ? 0u
                   : static_cast<size_t>(binary_codec::DecodeU32Le(
                         bin.data() + val_offs_pos +
                         static_cast<size_t>(count - 1u) * 4u));
  if (total_val_bytes != bin.size() - vals_start) {
    return false;
  }

  out->bin = bin;
  out->count = count;
  out->val_offs_pos = val_offs_pos;
  out->keys_start = keys_start;
  out->vals_start = vals_start;
  return true;
}

inline int CompareBinaryNumberViews(const BinaryNumberView& a,
                                    const BinaryNumberView& b) noexcept {
  const bool a_zero = a.sig_digits.empty();
  const bool b_zero = b.sig_digits.empty();
  if (a_zero && b_zero) {
    return 0;
  }
  if (a_zero) {
    return b.neg ? 1 : -1;
  }
  if (b_zero) {
    return a.neg ? -1 : 1;
  }
  if (a.neg != b.neg) {
    return a.neg ? -1 : 1;
  }

  int mag_cmp = 0;
  if (a.exp10 != b.exp10) {
    mag_cmp = (a.exp10 < b.exp10) ? -1 : 1;
  } else {
    mag_cmp = (a.sig_digits < b.sig_digits)
                  ? -1
                  : ((a.sig_digits > b.sig_digits) ? 1 : 0);
  }

  return a.neg ? -mag_cmp : mag_cmp;
}

}  // namespace rocksql::jsonb::detail
