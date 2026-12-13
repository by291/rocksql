// =============================================================================
// common/types/jsonb_utils.cpp — PostgreSQL-Compatible Binary JSONB Codec & Operators
// =============================================================================
//
// Implements:
//   1. `simdjson` On-Demand RFC 8259 ingestion (`ParseTextToBinary`) with
//      strict PostgreSQL parity: `\u0000` rejection (`22P05`), nesting depth
//      cap 256 (`54000`), `raw_json_token()` arbitrary-precision decimals
//      (`1e500`, `-0.0`), last-key deduplication, and PG `(len, lex)` sorting.
//   2. Self-contained offset-indexed Binary JSONB encoding, formatting
//      (`FormatBinaryToText`, `FormatBinaryPretty`), and zero-DOM operators
//      (`BinaryTypeOf`, `BinaryArrayLength`, `BinaryGetField`,
//      `BinaryGetIndex`, `BinaryExtractPath`, `BinaryToText`, `BinaryExists`,
//      `BinaryContains`, `CompareBinary`, `BinaryReadScalarBool`,
//      `BinaryReadScalarNumberRaw`).
//   3. Direct Binary JSONB -> MemComparable `KeyCodec` encoding
//      (`EncodeJsonbAsc`, `DecodeJsonbAsc`, `ScanInvertedJsonbPayloadSpan`).
//   4. Tree-based mutating operators (`JsonbConcat`, `JsonbDeleteKey`,
//      `JsonbDeleteIndex`, `JsonbDeletePath`, `JsonbSet`, `JsonbStripNulls`,
//      `ValueToJsonbNode`).
// =============================================================================

#include "common/types/jsonb_utils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/types/value.hpp"

namespace rocksql::jsonb {
namespace {

// Maximum exponent magnitude accepted for exact `int32_t` MemComparable keys.
constexpr int64_t kMaxAbsJsonbExponent = 1'000'000'000LL;

// Number payload flag bits stored right after `BinaryTag::kNumber`.
constexpr uint8_t kNumFlagNeg = 0x01;
constexpr uint8_t kNumFlagRawMatchesSig = 0x02;

// -----------------------------------------------------------------------------
// Endian & TiDB-Style 8-Byte Chunk Helpers (Matches `storage/key_codec.cpp`)
// -----------------------------------------------------------------------------

constexpr uint8_t kChunkGroupSize = 8;
constexpr uint8_t kChunkMarkerFull = 0xFF;

bool ReadBe32(std::string_view* cursor, uint32_t* out) noexcept {
  if (cursor->size() < 4) {
    return false;
  }

  *out = binary_codec::DecodeU32Be(cursor->data());
  cursor->remove_prefix(4);
  return true;
}

void AppendSignFlippedI32Be(int32_t v, std::string* out) {
  const uint32_t u = static_cast<uint32_t>(v) ^ 0x80000000u;
  binary_codec::AppendU32Be(out, u);
}

bool ReadSignFlippedI32Be(std::string_view* cursor, int32_t* out) noexcept {
  uint32_t u = 0;
  if (!ReadBe32(cursor, &u)) {
    return false;
  }

  *out = static_cast<int32_t>(u ^ 0x80000000u);
  return true;
}

void EncodeBytesChunked(std::string_view s, std::string* out) {
  size_t i = 0;
  while (i + kChunkGroupSize <= s.size()) {
    out->append(s.data() + i, kChunkGroupSize);
    out->push_back(static_cast<char>(kChunkMarkerFull));
    i += kChunkGroupSize;
  }

  const size_t rem = s.size() - i;
  const uint8_t pad = static_cast<uint8_t>(kChunkGroupSize - rem);
  if (rem > 0) {
    out->append(s.data() + i, rem);
  }
  out->append(pad, '\0');
  out->push_back(static_cast<char>(kChunkMarkerFull - pad));
}

Result<std::string> DecodeBytesChunked(std::string_view* cursor) {
  std::string out;

  while (true) {
    if (cursor->size() < kChunkGroupSize + 1) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt JSONB chunked key bytes: truncated chunk");
    }

    const uint8_t marker = static_cast<uint8_t>((*cursor)[kChunkGroupSize]);
    if (marker == kChunkMarkerFull) {
      out.append(cursor->data(), kChunkGroupSize);
      cursor->remove_prefix(kChunkGroupSize + 1);
      continue;
    }

    const uint8_t pad = static_cast<uint8_t>(kChunkMarkerFull - marker);
    if (pad == 0 || pad > kChunkGroupSize) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt JSONB chunked key bytes: invalid marker");
    }

    const size_t valid = kChunkGroupSize - pad;
    out.append(cursor->data(), valid);
    cursor->remove_prefix(kChunkGroupSize + 1);
    return out;
  }
}

// Scans one 8-byte chunked sequence in `buf` starting at `*off`. When
// `chunks_inverted` is true, each marker byte is bitwise-inverted (`~marker`)
// before testing against `kChunkMarkerFull`.
Status ScanChunkedSpan(std::string_view buf, size_t* off,
                       bool chunks_inverted) {
  while (true) {
    if (*off + kChunkGroupSize + 1 > buf.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt DESC JSONB key: truncated chunk");
    }

    const uint8_t raw_marker =
        static_cast<uint8_t>(buf[*off + kChunkGroupSize]);
    const uint8_t asc_marker =
        chunks_inverted ? static_cast<uint8_t>(~raw_marker) : raw_marker;
    *off += kChunkGroupSize + 1;

    if (asc_marker == kChunkMarkerFull) {
      continue;
    }

    const uint8_t pad = static_cast<uint8_t>(kChunkMarkerFull - asc_marker);
    if (pad == 0 || pad > kChunkGroupSize) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt DESC JSONB key: invalid chunk marker");
    }
    return Status::Ok();
  }
}

// -----------------------------------------------------------------------------
// ASCII Whitespace, JSON String Escaping & Decimal Formatting Helpers
// -----------------------------------------------------------------------------

constexpr bool IsJsonWs(char ch) noexcept {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

std::string_view TrimTrailingJsonWs(std::string_view sv) noexcept {
  while (!sv.empty() && IsJsonWs(sv.back())) {
    sv.remove_suffix(1);
  }
  return sv;
}

void AppendEscapedJsonString(std::string_view s, std::string* out) {
  out->push_back('"');

  for (unsigned char ch : s) {
    switch (ch) {
      case '"':
        out->append("\\\"");
        break;
      case '\\':
        out->append("\\\\");
        break;
      case '\b':
        out->append("\\b");
        break;
      case '\f':
        out->append("\\f");
        break;
      case '\n':
        out->append("\\n");
        break;
      case '\r':
        out->append("\\r");
        break;
      case '\t':
        out->append("\\t");
        break;
      default:
        if (ch < 0x20u) {
          static constexpr char kHex[] = "0123456789abcdef";
          out->append("\\u00");
          out->push_back(kHex[(ch >> 4u) & 0x0Fu]);
          out->push_back(kHex[ch & 0x0Fu]);
        } else {
          out->push_back(static_cast<char>(ch));
        }
        break;
    }
  }

  out->push_back('"');
}

// Reconstructs a clean decimal JSON string from `(neg, exp10, sig_digits)`
// when decoding a `JsonbNumber` back from MemComparable `KeyCodec` bytes.
std::string FormatDecimalFromNormalized(bool neg, int32_t exp10,
                                        std::string_view sig) {
  if (sig.empty()) {
    return "0";
  }

  std::string out;
  if (neg) {
    out.push_back('-');
  }

  const int64_t len = static_cast<int64_t>(sig.size());
  if (exp10 >= 0 && exp10 <= 20) {
    if (exp10 + 1 >= len) {
      out.append(sig);
      out.append(static_cast<size_t>(exp10 + 1 - len), '0');
    } else {
      const size_t split = static_cast<size_t>(exp10 + 1);
      out.append(sig.substr(0, split));
      out.push_back('.');
      out.append(sig.substr(split));
    }
    return out;
  }

  if (exp10 < 0 && exp10 >= -6) {
    out.append("0.");
    out.append(static_cast<size_t>(-exp10 - 1), '0');
    out.append(sig);
    return out;
  }

  out.push_back(sig[0]);
  if (sig.size() > 1) {
    out.push_back('.');
    out.append(sig.substr(1));
  }
  out.push_back('e');
  out.append(std::to_string(exp10));
  return out;
}

bool ParseSignedIndex(std::string_view sv, int64_t* out) noexcept {
  if (sv.empty()) {
    return false;
  }

  int64_t val = 0;
  auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
  if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
    return false;
  }

  *out = val;
  return true;
}

// -----------------------------------------------------------------------------
// Binary JSONB Primitive Writers & Zero-Allocation Views
// -----------------------------------------------------------------------------

void AppendBinaryString(std::string_view s, std::string* out) {
  out->push_back(static_cast<char>(BinaryTag::kString));
  binary_codec::AppendU32Le(out, static_cast<uint32_t>(s.size()));
  out->append(s.data(), s.size());
}

void AppendBinaryNumber(const JsonbNumber& num, std::string* out) {
  out->push_back(static_cast<char>(BinaryTag::kNumber));

  const bool raw_matches_sig =
      (!num.neg && !num.sig_digits.empty() && num.raw == num.sig_digits);
  uint8_t flags = 0;
  if (num.neg) {
    flags |= kNumFlagNeg;
  }
  if (raw_matches_sig) {
    flags |= kNumFlagRawMatchesSig;
  }

  out->push_back(static_cast<char>(flags));
  binary_codec::AppendU32Le(out, static_cast<uint32_t>(num.exp10));
  binary_codec::AppendU32Le(out, static_cast<uint32_t>(num.sig_digits.size()));
  out->append(num.sig_digits);

  if (!raw_matches_sig) {
    binary_codec::AppendU32Le(out, static_cast<uint32_t>(num.raw.size()));
    out->append(num.raw);
  }
}

void AppendBinaryObjectFromEntries(
    std::vector<std::pair<std::string, std::string>>&& entries,
    std::string* out) {
  // Deduplicate keeping the LAST occurrence per key and sort in PG `(len, lex)`
  // order so binary search on the resulting flat offset table is exact.
  if (entries.size() > 1) {
    std::vector<size_t> order(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
      order[i] = i;
    }

    std::sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
      const std::string& ka = entries[ia].first;
      const std::string& kb = entries[ib].first;
      if (PgJsonbKeyLess(ka, kb)) {
        return true;
      }
      if (PgJsonbKeyLess(kb, ka)) {
        return false;
      }
      // Put later insertion index FIRST so deduplication retains the last value.
      return ia > ib;
    });

    std::vector<std::pair<std::string, std::string>> deduped;
    deduped.reserve(entries.size());
    for (size_t idx : order) {
      if (!deduped.empty() && deduped.back().first == entries[idx].first) {
        continue;
      }
      deduped.push_back(std::move(entries[idx]));
    }
    entries = std::move(deduped);
  }

  const uint32_t count = static_cast<uint32_t>(entries.size());
  out->push_back(static_cast<char>(BinaryTag::kObject));
  binary_codec::AppendU32Le(out, count);

  const size_t key_offs_pos = out->size();
  out->append(static_cast<size_t>(count) * 4u, '\0');
  const size_t val_offs_pos = out->size();
  out->append(static_cast<size_t>(count) * 4u, '\0');

  const size_t keys_start = out->size();
  for (uint32_t i = 0; i < count; ++i) {
    out->append(entries[i].first);
    const uint32_t key_end = static_cast<uint32_t>(out->size() - keys_start);
    binary_codec::EncodeU32Le(key_end,
                              &(*out)[key_offs_pos + static_cast<size_t>(i) * 4u]);
  }

  const size_t vals_start = out->size();
  for (uint32_t i = 0; i < count; ++i) {
    out->append(entries[i].second);
    const uint32_t val_end = static_cast<uint32_t>(out->size() - vals_start);
    binary_codec::EncodeU32Le(val_end,
                              &(*out)[val_offs_pos + static_cast<size_t>(i) * 4u]);
  }
}

struct BinaryNumberView {
  bool neg = false;
  int32_t exp10 = 0;
  std::string_view sig_digits;
  std::string_view raw;
};

[[nodiscard]] bool ReadBinaryStringView(std::string_view bin,
                                        std::string_view* out) noexcept {
  if (bin.size() < 5u ||
      static_cast<BinaryTag>(static_cast<uint8_t>(bin[0])) !=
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

[[nodiscard]] bool ReadBinaryNumberView(std::string_view bin,
                                        BinaryNumberView* out) noexcept {
  // Minimum header: tag(1) + flags(1) + exp10(4) + sig_len(4) = 10 bytes.
  if (bin.size() < 10u ||
      static_cast<BinaryTag>(static_cast<uint8_t>(bin[0])) !=
          BinaryTag::kNumber) {
    return false;
  }

  const uint8_t flags = static_cast<uint8_t>(bin[1]);
  const int32_t exp10 = static_cast<int32_t>(binary_codec::DecodeU32Le(bin.data() + 2));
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
  [[nodiscard]] bool TryElem(uint32_t i,
                             std::string_view* out) const noexcept {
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

[[nodiscard]] bool ReadBinaryArrayView(std::string_view bin,
                                       BinaryArrayView* out) noexcept {
  if (bin.size() < 5u ||
      static_cast<BinaryTag>(static_cast<uint8_t>(bin[0])) !=
          BinaryTag::kArray) {
    return false;
  }

  const uint32_t count = binary_codec::DecodeU32Le(bin.data() + 1);
  if (static_cast<size_t>(count) > (bin.size() - 5u) / 4u) {
    return false;
  }

  const size_t payload_start = 5u + static_cast<size_t>(count) * 4u;
  const size_t total_payload_bytes =
      (count == 0) ? 0u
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
  [[nodiscard]] bool TryKey(uint32_t i,
                            std::string_view* out) const noexcept {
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
  [[nodiscard]] bool TryVal(uint32_t i,
                            std::string_view* out) const noexcept {
    if (i >= count) {
      return false;
    }
    const size_t start =
        (i == 0) ? 0u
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

[[nodiscard]] bool ReadBinaryObjectView(std::string_view bin,
                                        BinaryObjectView* out) noexcept {
  if (bin.size() < 5u ||
      static_cast<BinaryTag>(static_cast<uint8_t>(bin[0])) !=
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
      (count == 0) ? 0u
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

int CompareBinaryNumberViews(const BinaryNumberView& a,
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

// -----------------------------------------------------------------------------
// `simdjson` On-Demand Streaming Ingestion -> Binary JSONB
// -----------------------------------------------------------------------------

Status MapSimdjsonError(simdjson::error_code ec) {
  if (ec == simdjson::DEPTH_ERROR) {
    return Status::Error(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "invalid input syntax for type jsonb: maximum nesting depth exceeded");
  }

  return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                        "invalid input syntax for type jsonb: {}",
                        simdjson::error_message(ec));
}

Status EncodeOnDemandValue(simdjson::ondemand::value& val, size_t depth,
                           std::string* out);

Status EncodeOnDemandArray(simdjson::ondemand::array& arr, size_t depth,
                           std::string* out) {
  if (depth >= kMaxNestingDepth) {
    return Status::Error(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "invalid input syntax for type jsonb: maximum nesting depth exceeded");
  }

  std::string elems_buf;
  std::vector<uint32_t> elem_ends;

  for (auto elem_res : arr) {
    simdjson::ondemand::value elem;
    if (const auto ec = elem_res.get(elem); ec != simdjson::SUCCESS) {
      return MapSimdjsonError(ec);
    }

    if (Status st = EncodeOnDemandValue(elem, depth + 1, &elems_buf);
        !st.ok()) {
      return st;
    }

    elem_ends.push_back(static_cast<uint32_t>(elems_buf.size()));
  }

  const uint32_t count = static_cast<uint32_t>(elem_ends.size());
  out->push_back(static_cast<char>(BinaryTag::kArray));
  binary_codec::AppendU32Le(out, count);
  for (uint32_t end_off : elem_ends) {
    binary_codec::AppendU32Le(out, end_off);
  }
  out->append(elems_buf);
  return Status::Ok();
}

Status EncodeOnDemandObject(simdjson::ondemand::object& obj, size_t depth,
                            std::string* out) {
  if (depth >= kMaxNestingDepth) {
    return Status::Error(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "invalid input syntax for type jsonb: maximum nesting depth exceeded");
  }

  std::vector<std::pair<std::string, std::string>> entries;

  for (auto field_res : obj) {
    simdjson::ondemand::field field;
    if (const auto ec = std::move(field_res).get(field);
        ec != simdjson::SUCCESS) {
      return MapSimdjsonError(ec);
    }

    std::string_view key_sv;
    if (const auto ec = field.unescaped_key().get(key_sv);
        ec != simdjson::SUCCESS) {
      return MapSimdjsonError(ec);
    }

    if (key_sv.find('\0') != std::string_view::npos) {
      return Status::Error(
          SqlState::UNTRANSLATABLE_CHARACTER,
          "unsupported Unicode escape sequence: \\u0000 cannot be converted "
          "to text");
    }

    // Copy the key before descending into `field.value()` because nested
    // string unescaping advances `simdjson`'s internal string buffer.
    std::string key(key_sv);

    simdjson::ondemand::value val = field.value();

    std::string val_bin;
    if (Status st = EncodeOnDemandValue(val, depth + 1, &val_bin); !st.ok()) {
      return st;
    }

    entries.emplace_back(std::move(key), std::move(val_bin));
  }

  AppendBinaryObjectFromEntries(std::move(entries), out);
  return Status::Ok();
}

Status EncodeOnDemandValue(simdjson::ondemand::value& val, size_t depth,
                           std::string* out) {
  simdjson::ondemand::json_type jtype;
  if (const auto ec = val.type().get(jtype); ec != simdjson::SUCCESS) {
    return MapSimdjsonError(ec);
  }

  switch (jtype) {
    case simdjson::ondemand::json_type::null: {
      bool is_null = false;
      if (const auto ec = val.is_null().get(is_null);
          ec != simdjson::SUCCESS || !is_null) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: expected null");
      }
      out->push_back(static_cast<char>(BinaryTag::kNull));
      return Status::Ok();
    }

    case simdjson::ondemand::json_type::boolean: {
      bool b = false;
      if (const auto ec = val.get_bool().get(b); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      out->push_back(
          static_cast<char>(b ? BinaryTag::kBoolTrue : BinaryTag::kBoolFalse));
      return Status::Ok();
    }

    case simdjson::ondemand::json_type::string: {
      std::string_view sv;
      if (const auto ec = val.get_string().get(sv); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      if (sv.find('\0') != std::string_view::npos) {
        return Status::Error(
            SqlState::UNTRANSLATABLE_CHARACTER,
            "unsupported Unicode escape sequence: \\u0000 cannot be converted "
            "to text");
      }
      AppendBinaryString(sv, out);
      return Status::Ok();
    }

    case simdjson::ondemand::json_type::number: {
      // Use `raw_json_token()` rather than `get_double()` / `get_int64()` so
      // arbitrary-precision PostgreSQL decimals (e.g. `1e500`, `1.00`, `-0.0`)
      // never lose precision or overflow IEEE-754 double.
      const std::string_view tok = TrimTrailingJsonWs(val.raw_json_token());
      auto num_res = ParseJsonbNumber(tok);
      if (!num_res.ok()) {
        return num_res.status();
      }
      AppendBinaryNumber(num_res.value(), out);
      return Status::Ok();
    }

    case simdjson::ondemand::json_type::array: {
      simdjson::ondemand::array arr;
      if (const auto ec = val.get_array().get(arr); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      return EncodeOnDemandArray(arr, depth, out);
    }

    case simdjson::ondemand::json_type::object: {
      simdjson::ondemand::object obj;
      if (const auto ec = val.get_object().get(obj); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      return EncodeOnDemandObject(obj, depth, out);
    }

    default:
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type jsonb: unexpected token");
  }
}

// -----------------------------------------------------------------------------
// Direct Binary JSONB -> PG Text / Pretty / Node / KeyCodec Helpers
// -----------------------------------------------------------------------------

void FormatBinaryToTextRec(std::string_view bin, std::string* out) {
  if (bin.empty()) {
    out->append("null");
    return;
  }

  switch (static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]))) {
    case BinaryTag::kNull:
      out->append("null");
      return;

    case BinaryTag::kBoolFalse:
      out->append("false");
      return;

    case BinaryTag::kBoolTrue:
      out->append("true");
      return;

    case BinaryTag::kString: {
      std::string_view s;
      if (ReadBinaryStringView(bin, &s)) {
        AppendEscapedJsonString(s, out);
      }
      return;
    }

    case BinaryTag::kNumber: {
      BinaryNumberView nv;
      if (ReadBinaryNumberView(bin, &nv)) {
        out->append(nv.raw);
      }
      return;
    }

    case BinaryTag::kArray: {
      BinaryArrayView av;
      if (!ReadBinaryArrayView(bin, &av)) {
        out->append("[]");
        return;
      }
      out->push_back('[');
      for (uint32_t i = 0; i < av.count; ++i) {
        if (i > 0) {
          out->append(", ");
        }
        std::string_view elem;
        if (av.TryElem(i, &elem)) {
          FormatBinaryToTextRec(elem, out);
        } else {
          out->append("null");
        }
      }
      out->push_back(']');
      return;
    }

    case BinaryTag::kObject: {
      BinaryObjectView ov;
      if (!ReadBinaryObjectView(bin, &ov)) {
        out->append("{}");
        return;
      }
      out->push_back('{');
      for (uint32_t i = 0; i < ov.count; ++i) {
        if (i > 0) {
          out->append(", ");
        }
        std::string_view k;
        std::string_view v;
        if (!ov.TryKey(i, &k) || !ov.TryVal(i, &v)) {
          break;
        }
        AppendEscapedJsonString(k, out);
        out->append(": ");
        FormatBinaryToTextRec(v, out);
      }
      out->push_back('}');
      return;
    }
  }
}

void FormatBinaryPrettyRec(std::string_view bin, int indent, std::string* out) {
  if (bin.empty()) {
    out->append("null");
    return;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag != BinaryTag::kArray && tag != BinaryTag::kObject) {
    FormatBinaryToTextRec(bin, out);
    return;
  }

  if (tag == BinaryTag::kArray) {
    BinaryArrayView av;
    if (!ReadBinaryArrayView(bin, &av) || av.count == 0) {
      out->append("[]");
      return;
    }

    out->append("[\n");
    for (uint32_t i = 0; i < av.count; ++i) {
      out->append(static_cast<size_t>(indent + 4), ' ');
      std::string_view elem;
      if (av.TryElem(i, &elem)) {
        FormatBinaryPrettyRec(elem, indent + 4, out);
      } else {
        out->append("null");
      }
      if (i + 1 < av.count) {
        out->push_back(',');
      }
      out->push_back('\n');
    }
    out->append(static_cast<size_t>(indent), ' ');
    out->push_back(']');
    return;
  }

  BinaryObjectView ov;
  if (!ReadBinaryObjectView(bin, &ov) || ov.count == 0) {
    out->append("{}");
    return;
  }

  out->append("{\n");
  for (uint32_t i = 0; i < ov.count; ++i) {
    std::string_view k;
    std::string_view v;
    if (!ov.TryKey(i, &k) || !ov.TryVal(i, &v)) {
      break;
    }
    out->append(static_cast<size_t>(indent + 4), ' ');
    AppendEscapedJsonString(k, out);
    out->append(": ");
    FormatBinaryPrettyRec(v, indent + 4, out);
    if (i + 1 < ov.count) {
      out->push_back(',');
    }
    out->push_back('\n');
  }
  out->append(static_cast<size_t>(indent), ' ');
  out->push_back('}');
}

void EncodeNodeToBinaryRec(const JsonbNode& node, std::string* out) {
  switch (node.kind) {
    case JsonbKind::NULL_VAL:
      out->push_back(static_cast<char>(BinaryTag::kNull));
      return;

    case JsonbKind::BOOL:
      out->push_back(static_cast<char>(node.bool_val ? BinaryTag::kBoolTrue
                                                     : BinaryTag::kBoolFalse));
      return;

    case JsonbKind::STRING:
      AppendBinaryString(node.str_val, out);
      return;

    case JsonbKind::NUMBER:
      AppendBinaryNumber(node.num_val, out);
      return;

    case JsonbKind::ARRAY: {
      std::string elems_buf;
      std::vector<uint32_t> elem_ends;
      elem_ends.reserve(node.array_elems.size());

      for (const JsonbNode& elem : node.array_elems) {
        EncodeNodeToBinaryRec(elem, &elems_buf);
        elem_ends.push_back(static_cast<uint32_t>(elems_buf.size()));
      }

      out->push_back(static_cast<char>(BinaryTag::kArray));
      binary_codec::AppendU32Le(out, static_cast<uint32_t>(elem_ends.size()));
      for (uint32_t end_off : elem_ends) {
        binary_codec::AppendU32Le(out, end_off);
      }
      out->append(elems_buf);
      return;
    }

    case JsonbKind::OBJECT: {
      // `JsonbNode::object_entries` is already deduplicated & PG-sorted.
      const uint32_t count = static_cast<uint32_t>(node.object_entries.size());
      out->push_back(static_cast<char>(BinaryTag::kObject));
      binary_codec::AppendU32Le(out, count);

      const size_t key_offs_pos = out->size();
      out->append(static_cast<size_t>(count) * 4u, '\0');
      const size_t val_offs_pos = out->size();
      out->append(static_cast<size_t>(count) * 4u, '\0');

      const size_t keys_start = out->size();
      for (uint32_t i = 0; i < count; ++i) {
        out->append(node.object_entries[i].first);
        const uint32_t key_end =
            static_cast<uint32_t>(out->size() - keys_start);
        binary_codec::EncodeU32Le(
            key_end, &(*out)[key_offs_pos + static_cast<size_t>(i) * 4u]);
      }

      const size_t vals_start = out->size();
      for (uint32_t i = 0; i < count; ++i) {
        EncodeNodeToBinaryRec(node.object_entries[i].second, out);
        const uint32_t val_end =
            static_cast<uint32_t>(out->size() - vals_start);
        binary_codec::EncodeU32Le(
            val_end, &(*out)[val_offs_pos + static_cast<size_t>(i) * 4u]);
      }
      return;
    }
  }
}

Result<JsonbNode> DecodeBinaryToNodeRec(std::string_view bin, size_t depth) {
  if (depth > kMaxNestingDepth + 2) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "Corrupt binary JSONB: excessive nesting depth");
  }
  if (bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt binary JSONB: empty payload");
  }

  switch (static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]))) {
    case BinaryTag::kNull:
      if (bin.size() != 1u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid null length");
      }
      return JsonbNode::MakeNull();

    case BinaryTag::kBoolFalse:
      if (bin.size() != 1u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid boolean length");
      }
      return JsonbNode::MakeBool(false);

    case BinaryTag::kBoolTrue:
      if (bin.size() != 1u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid boolean length");
      }
      return JsonbNode::MakeBool(true);

    case BinaryTag::kString: {
      std::string_view s;
      if (!ReadBinaryStringView(bin, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid string payload");
      }
      return JsonbNode::MakeString(std::string(s));
    }

    case BinaryTag::kNumber: {
      BinaryNumberView nv;
      if (!ReadBinaryNumberView(bin, &nv)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid number payload");
      }
      JsonbNumber num;
      num.raw = std::string(nv.raw);
      num.neg = nv.neg;
      num.exp10 = nv.exp10;
      num.sig_digits = std::string(nv.sig_digits);
      return JsonbNode::MakeNumber(std::move(num));
    }

    case BinaryTag::kArray: {
      BinaryArrayView av;
      if (!ReadBinaryArrayView(bin, &av)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid array header");
      }
      std::vector<JsonbNode> elems;
      elems.reserve(av.count);
      for (uint32_t i = 0; i < av.count; ++i) {
        std::string_view elem;
        if (!av.TryElem(i, &elem)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt binary JSONB: invalid array element "
                               "offset");
        }
        auto child = DecodeBinaryToNodeRec(elem, depth + 1);
        if (!child.ok()) {
          return child.status();
        }
        elems.push_back(std::move(child).value());
      }
      return JsonbNode::MakeArray(std::move(elems));
    }

    case BinaryTag::kObject: {
      BinaryObjectView ov;
      if (!ReadBinaryObjectView(bin, &ov)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid object header");
      }
      std::vector<JsonbNode::ObjectEntry> entries;
      entries.reserve(ov.count);
      for (uint32_t i = 0; i < ov.count; ++i) {
        std::string_view k;
        std::string_view v;
        if (!ov.TryKey(i, &k) || !ov.TryVal(i, &v)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt binary JSONB: invalid object entry "
                               "offset");
        }
        auto child = DecodeBinaryToNodeRec(v, depth + 1);
        if (!child.ok()) {
          return child.status();
        }
        entries.emplace_back(std::string(k), std::move(child).value());
      }
      // Entries in binary `kObject` are already deduplicated and PG-sorted.
      JsonbNode n;
      n.kind = JsonbKind::OBJECT;
      n.object_entries = std::move(entries);
      return n;
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Corrupt binary JSONB: unknown tag");
}

// Encodes a Binary JSONB slice directly into MemComparable ascending bytes
// with zero DOM allocation.
void EncodeBinaryAscRec(std::string_view bin, std::string* out) {
  if (bin.empty()) {
    out->push_back(static_cast<char>(JsonbKind::NULL_VAL));
    return;
  }

  switch (static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]))) {
    case BinaryTag::kNull:
      out->push_back(static_cast<char>(JsonbKind::NULL_VAL));
      return;

    case BinaryTag::kString: {
      out->push_back(static_cast<char>(JsonbKind::STRING));
      std::string_view s;
      if (ReadBinaryStringView(bin, &s)) {
        EncodeBytesChunked(s, out);
      } else {
        EncodeBytesChunked({}, out);
      }
      return;
    }

    case BinaryTag::kNumber: {
      out->push_back(static_cast<char>(JsonbKind::NUMBER));
      BinaryNumberView nv;
      if (!ReadBinaryNumberView(bin, &nv) || nv.sig_digits.empty()) {
        out->push_back(static_cast<char>(0x02));  // Zero
        return;
      }

      if (!nv.neg) {
        out->push_back(static_cast<char>(0x03));  // Positive
        AppendSignFlippedI32Be(nv.exp10, out);
        EncodeBytesChunked(nv.sig_digits, out);
      } else {
        out->push_back(static_cast<char>(0x01));  // Negative
        // Invert both sign-flipped exponent AND chunked mantissa digits so
        // larger magnitudes sort strictly EARLIER (`-10 < -2 < -1.5 < -1.2`).
        std::string tmp;
        AppendSignFlippedI32Be(nv.exp10, &tmp);
        EncodeBytesChunked(nv.sig_digits, &tmp);
        for (char& ch : tmp) {
          ch = static_cast<char>(~static_cast<uint8_t>(ch));
        }
        out->append(tmp);
      }
      return;
    }

    case BinaryTag::kBoolFalse:
      out->push_back(static_cast<char>(JsonbKind::BOOL));
      out->push_back(static_cast<char>(0x00));
      return;

    case BinaryTag::kBoolTrue:
      out->push_back(static_cast<char>(JsonbKind::BOOL));
      out->push_back(static_cast<char>(0x01));
      return;

    case BinaryTag::kArray: {
      out->push_back(static_cast<char>(JsonbKind::ARRAY));
      BinaryArrayView av;
      if (!ReadBinaryArrayView(bin, &av)) {
        binary_codec::AppendU32Be(out, 0u);
        return;
      }
      binary_codec::AppendU32Be(out, av.count);
      for (uint32_t i = 0; i < av.count; ++i) {
        std::string_view elem;
        EncodeBinaryAscRec(av.TryElem(i, &elem) ? elem : std::string_view{},
                           out);
      }
      return;
    }

    case BinaryTag::kObject: {
      out->push_back(static_cast<char>(JsonbKind::OBJECT));
      BinaryObjectView ov;
      if (!ReadBinaryObjectView(bin, &ov)) {
        binary_codec::AppendU32Be(out, 0u);
        return;
      }
      binary_codec::AppendU32Be(out, ov.count);
      for (uint32_t i = 0; i < ov.count; ++i) {
        // Length-prefixed key matches PostgreSQL `(key.size(), memcmp(key))`
        // object key ordering directly in MemComparable bytes.
        std::string_view k;
        std::string_view v;
        const bool ok = ov.TryKey(i, &k) && ov.TryVal(i, &v);
        binary_codec::AppendU32Be(out, static_cast<uint32_t>(ok ? k.size() : 0u));
        if (ok) {
          out->append(k);
        }
        EncodeBinaryAscRec(ok ? v : std::string_view{}, out);
      }
      return;
    }
  }
}

Result<JsonbNode> DecodeNodeAsc(std::string_view* cursor, size_t depth) {
  if (depth > kMaxNestingDepth + 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt JSONB key: excessive nesting depth");
  }
  if (cursor->empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt JSONB key: truncated kind tag");
  }

  const uint8_t tag = static_cast<uint8_t>((*cursor)[0]);
  cursor->remove_prefix(1);

  switch (static_cast<JsonbKind>(tag)) {
    case JsonbKind::NULL_VAL:
      return JsonbNode::MakeNull();

    case JsonbKind::STRING: {
      auto s = DecodeBytesChunked(cursor);
      if (!s.ok()) {
        return s.status();
      }
      return JsonbNode::MakeString(std::move(s).value());
    }

    case JsonbKind::NUMBER: {
      if (cursor->empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated number sign");
      }
      const uint8_t sign = static_cast<uint8_t>((*cursor)[0]);
      cursor->remove_prefix(1);

      if (sign == 0x02) {
        return JsonbNode::MakeNumber(JsonbNumber{"0", false, 0, ""});
      }
      if (sign != 0x01 && sign != 0x03) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: invalid number sign tag");
      }

      if (sign == 0x03) {
        int32_t exp10 = 0;
        if (!ReadSignFlippedI32Be(cursor, &exp10)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt JSONB key: truncated number exponent");
        }
        auto sig = DecodeBytesChunked(cursor);
        if (!sig.ok()) {
          return sig.status();
        }
        JsonbNumber num;
        num.neg = false;
        num.exp10 = exp10;
        num.sig_digits = std::move(sig).value();
        num.raw = FormatDecimalFromNormalized(false, num.exp10, num.sig_digits);
        return JsonbNode::MakeNumber(std::move(num));
      }

      if (cursor->size() < 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated negative exponent");
      }

      std::string uninv;
      uninv.reserve(32);
      for (size_t i = 0; i < 4; ++i) {
        uninv.push_back(
            static_cast<char>(~static_cast<uint8_t>((*cursor)[i])));
      }
      cursor->remove_prefix(4);

      size_t off = 0;
      if (Status st = ScanChunkedSpan(*cursor, &off, /*chunks_inverted=*/true);
          !st.ok()) {
        return st;
      }
      for (size_t i = 0; i < off; ++i) {
        uninv.push_back(
            static_cast<char>(~static_cast<uint8_t>((*cursor)[i])));
      }
      cursor->remove_prefix(off);

      std::string_view tmp_view(uninv);
      int32_t exp10 = 0;
      if (!ReadSignFlippedI32Be(&tmp_view, &exp10)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: bad negative exponent");
      }
      auto sig = DecodeBytesChunked(&tmp_view);
      if (!sig.ok()) {
        return sig.status();
      }
      JsonbNumber num;
      num.neg = true;
      num.exp10 = exp10;
      num.sig_digits = std::move(sig).value();
      num.raw = FormatDecimalFromNormalized(true, num.exp10, num.sig_digits);
      return JsonbNode::MakeNumber(std::move(num));
    }

    case JsonbKind::BOOL: {
      if (cursor->empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated boolean");
      }
      const uint8_t b = static_cast<uint8_t>((*cursor)[0]);
      cursor->remove_prefix(1);
      return JsonbNode::MakeBool(b != 0);
    }

    case JsonbKind::ARRAY: {
      uint32_t count = 0;
      if (!ReadBe32(cursor, &count)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated array count");
      }
      std::vector<JsonbNode> elems;
      // Each encoded array element consumes at least 1 byte; cap preallocation
      // to avoid `std::bad_alloc` on corrupt key counts.
      elems.reserve(std::min<size_t>(count, cursor->size()));
      for (uint32_t i = 0; i < count; ++i) {
        auto elem = DecodeNodeAsc(cursor, depth + 1);
        if (!elem.ok()) {
          return elem.status();
        }
        elems.push_back(std::move(elem).value());
      }
      return JsonbNode::MakeArray(std::move(elems));
    }

    case JsonbKind::OBJECT: {
      uint32_t count = 0;
      if (!ReadBe32(cursor, &count)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated object count");
      }
      std::vector<JsonbNode::ObjectEntry> entries;
      // Each object entry consumes at least 5 bytes (4B key length + 1B value
      // tag); cap preallocation to avoid `std::bad_alloc` on corrupt keys.
      entries.reserve(std::min<size_t>(count, cursor->size() / 5u));
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t klen = 0;
        if (!ReadBe32(cursor, &klen) || cursor->size() < klen) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt JSONB key: truncated object key");
        }
        std::string key(cursor->data(), klen);
        cursor->remove_prefix(klen);
        auto val = DecodeNodeAsc(cursor, depth + 1);
        if (!val.ok()) {
          return val.status();
        }
        entries.emplace_back(std::move(key), std::move(val).value());
      }
      return JsonbNode::MakeObject(std::move(entries));
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Corrupt JSONB key: unknown kind tag");
}

// Recursively scans the byte span of a bitwise-inverted (`DESC`) JSONB node
// starting at `buf[*off]`.
Status ScanInvertedNodeSpan(std::string_view buf, size_t* off, size_t depth) {
  if (depth > kMaxNestingDepth + 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt DESC JSONB key: excessive nesting depth");
  }
  if (*off >= buf.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt DESC JSONB key: truncated kind tag");
  }

  const uint8_t asc_tag = static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off]));
  ++(*off);

  auto read_inverted_be32 = [&](uint32_t* out) -> Status {
    if (*off + 4 > buf.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt DESC JSONB key: truncated length header");
    }
    const uint8_t b0 = static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off]));
    const uint8_t b1 =
        static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off + 1]));
    const uint8_t b2 =
        static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off + 2]));
    const uint8_t b3 =
        static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off + 3]));
    *off += 4;
    *out = (static_cast<uint32_t>(b0) << 24u) |
           (static_cast<uint32_t>(b1) << 16u) |
           (static_cast<uint32_t>(b2) << 8u) | static_cast<uint32_t>(b3);
    return Status::Ok();
  };

  switch (static_cast<JsonbKind>(asc_tag)) {
    case JsonbKind::NULL_VAL:
      return Status::Ok();

    case JsonbKind::STRING:
      return ScanChunkedSpan(buf, off, /*chunks_inverted=*/true);

    case JsonbKind::NUMBER: {
      if (*off >= buf.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: truncated number sign");
      }
      const uint8_t asc_sign =
          static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off]));
      ++(*off);
      if (asc_sign == 0x02) {
        return Status::Ok();
      }
      if (asc_sign != 0x01 && asc_sign != 0x03) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: invalid number sign");
      }
      if (*off + 4 > buf.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: truncated exponent");
      }
      *off += 4;
      // Positive numbers (`asc_sign == 0x03`) were inverted ONCE by `DESC`
      // (`chunks_inverted = true`); negative numbers (`asc_sign == 0x01`) were
      // inverted ONCE in `ASC` and a SECOND time in `DESC`, yielding raw
      // un-inverted chunk markers (`chunks_inverted = false`).
      return ScanChunkedSpan(buf, off, /*chunks_inverted=*/(asc_sign == 0x03));
    }

    case JsonbKind::BOOL:
      if (*off >= buf.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: truncated boolean");
      }
      ++(*off);
      return Status::Ok();

    case JsonbKind::ARRAY: {
      uint32_t count = 0;
      if (Status st = read_inverted_be32(&count); !st.ok()) {
        return st;
      }
      for (uint32_t i = 0; i < count; ++i) {
        if (Status st = ScanInvertedNodeSpan(buf, off, depth + 1); !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }

    case JsonbKind::OBJECT: {
      uint32_t count = 0;
      if (Status st = read_inverted_be32(&count); !st.ok()) {
        return st;
      }
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t klen = 0;
        if (Status st = read_inverted_be32(&klen); !st.ok()) {
          return st;
        }
        if (*off + klen > buf.size()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt DESC JSONB key: truncated object key");
        }
        *off += klen;
        if (Status st = ScanInvertedNodeSpan(buf, off, depth + 1); !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Corrupt DESC JSONB key: unknown kind tag");
}

// Zero-DOM PostgreSQL `jsonb_contains` distinguishing top-level vs nested
// context (`'[1, "a"]' @> '1'` is true at top level, while `'{"a":[1]}' @>
// '{"a":1}'` and `'[[1]]' @> '1'` are false).
bool BinaryContainsImpl(std::string_view lhs, std::string_view rhs,
                        bool top_level) noexcept {
  if (lhs.empty() || rhs.empty()) {
    return false;
  }

  const auto ltag = static_cast<BinaryTag>(static_cast<uint8_t>(lhs[0]));
  const auto rtag = static_cast<BinaryTag>(static_cast<uint8_t>(rhs[0]));

  if (ltag == BinaryTag::kArray && rtag != BinaryTag::kArray) {
    if (!top_level || rtag == BinaryTag::kObject) {
      return false;
    }

    BinaryArrayView lav;
    if (!ReadBinaryArrayView(lhs, &lav)) {
      return false;
    }

    for (uint32_t i = 0; i < lav.count; ++i) {
      std::string_view elem;
      if (lav.TryElem(i, &elem) && CompareBinary(elem, rhs) == 0) {
        return true;
      }
    }
    return false;
  }

  if (ltag != rtag) {
    return false;
  }

  switch (ltag) {
    case BinaryTag::kNull:
    case BinaryTag::kBoolFalse:
    case BinaryTag::kBoolTrue:
      return true;

    case BinaryTag::kString:
      return lhs == rhs;

    case BinaryTag::kNumber: {
      BinaryNumberView la;
      BinaryNumberView lb;
      if (!ReadBinaryNumberView(lhs, &la) || !ReadBinaryNumberView(rhs, &lb)) {
        return false;
      }
      return CompareBinaryNumberViews(la, lb) == 0;
    }

    case BinaryTag::kArray: {
      BinaryArrayView lav;
      BinaryArrayView rav;
      if (!ReadBinaryArrayView(lhs, &lav) || !ReadBinaryArrayView(rhs, &rav)) {
        return false;
      }
      for (uint32_t ri = 0; ri < rav.count; ++ri) {
        std::string_view re;
        if (!rav.TryElem(ri, &re)) {
          return false;
        }
        bool matched = false;
        for (uint32_t li = 0; li < lav.count; ++li) {
          std::string_view le;
          if (lav.TryElem(li, &le) &&
              BinaryContainsImpl(le, re, /*top_level=*/false)) {
            matched = true;
            break;
          }
        }
        if (!matched) {
          return false;
        }
      }
      return true;
    }

    case BinaryTag::kObject: {
      BinaryObjectView lov;
      BinaryObjectView rov;
      if (!ReadBinaryObjectView(lhs, &lov) ||
          !ReadBinaryObjectView(rhs, &rov)) {
        return false;
      }
      if (rov.count > lov.count) {
        return false;
      }
      for (uint32_t ri = 0; ri < rov.count; ++ri) {
        std::string_view rk;
        std::string_view rv;
        if (!rov.TryKey(ri, &rk) || !rov.TryVal(ri, &rv)) {
          return false;
        }
        auto lv = BinaryGetField(lhs, rk);
        if (!lv.has_value() ||
            !BinaryContainsImpl(*lv, rv, /*top_level=*/false)) {
          return false;
        }
      }
      return true;
    }
  }

  return false;
}

// -----------------------------------------------------------------------------
// Recursive Tree Mutation Helpers (`JsonbDeletePath`, `JsonbSet`)
// -----------------------------------------------------------------------------

JsonbNode DeletePathRecursive(const JsonbNode& cur,
                              const std::vector<std::string>& path,
                              size_t depth) {
  if (depth >= path.size()) {
    return cur;
  }

  const std::string& step = path[depth];
  const bool is_leaf = (depth + 1 == path.size());

  if (cur.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> entries;
    entries.reserve(cur.object_entries.size());
    for (const auto& [k, v] : cur.object_entries) {
      if (k == step) {
        if (!is_leaf) {
          entries.emplace_back(k, DeletePathRecursive(v, path, depth + 1));
        }
      } else {
        entries.emplace_back(k, v);
      }
    }
    return JsonbNode::MakeObject(std::move(entries));
  }

  if (cur.kind == JsonbKind::ARRAY) {
    int64_t idx = 0;
    if (!ParseSignedIndex(step, &idx)) {
      return cur;
    }
    const int64_t n = static_cast<int64_t>(cur.array_elems.size());
    if (idx < 0) {
      idx += n;
    }
    if (idx < 0 || idx >= n) {
      return cur;
    }

    std::vector<JsonbNode> elems;
    elems.reserve(cur.array_elems.size());
    for (int64_t i = 0; i < n; ++i) {
      if (i == idx) {
        if (!is_leaf) {
          elems.push_back(
              DeletePathRecursive(cur.array_elems[static_cast<size_t>(i)], path,
                                  depth + 1));
        }
      } else {
        elems.push_back(cur.array_elems[static_cast<size_t>(i)]);
      }
    }
    return JsonbNode::MakeArray(std::move(elems));
  }

  return cur;
}

JsonbNode SetPathRecursive(const JsonbNode& cur,
                           const std::vector<std::string>& path, size_t depth,
                           const JsonbNode& new_val, bool create_if_missing) {
  if (depth >= path.size()) {
    return new_val;
  }

  const std::string& step = path[depth];
  const bool is_leaf = (depth + 1 == path.size());

  if (cur.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> entries;
    entries.reserve(cur.object_entries.size() + 1);
    bool found = false;
    for (const auto& [k, v] : cur.object_entries) {
      if (k == step) {
        found = true;
        if (is_leaf) {
          entries.emplace_back(k, new_val);
        } else {
          entries.emplace_back(
              k, SetPathRecursive(v, path, depth + 1, new_val,
                                  create_if_missing));
        }
      } else {
        entries.emplace_back(k, v);
      }
    }
    if (!found && is_leaf && create_if_missing) {
      entries.emplace_back(step, new_val);
    }
    return JsonbNode::MakeObject(std::move(entries));
  }

  if (cur.kind == JsonbKind::ARRAY) {
    int64_t idx = 0;
    if (!ParseSignedIndex(step, &idx)) {
      return cur;
    }
    const int64_t n = static_cast<int64_t>(cur.array_elems.size());
    int64_t target_idx = idx;
    if (target_idx < 0) {
      target_idx += n;
    }

    if (target_idx >= 0 && target_idx < n) {
      std::vector<JsonbNode> elems = cur.array_elems;
      if (is_leaf) {
        elems[static_cast<size_t>(target_idx)] = new_val;
      } else {
        elems[static_cast<size_t>(target_idx)] = SetPathRecursive(
            elems[static_cast<size_t>(target_idx)], path, depth + 1, new_val,
            create_if_missing);
      }
      return JsonbNode::MakeArray(std::move(elems));
    }

    if (is_leaf && create_if_missing) {
      std::vector<JsonbNode> elems = cur.array_elems;
      if (idx >= n) {
        elems.push_back(new_val);
      } else if (target_idx < 0) {
        elems.insert(elems.begin(), new_val);
      }
      return JsonbNode::MakeArray(std::move(elems));
    }
    return cur;
  }

  return cur;
}

}  // namespace

// =============================================================================
// Public API Implementations
// =============================================================================

JsonbNode JsonbNode::MakeNull() {
  JsonbNode n;
  n.kind = JsonbKind::NULL_VAL;
  return n;
}

JsonbNode JsonbNode::MakeBool(bool v) {
  JsonbNode n;
  n.kind = JsonbKind::BOOL;
  n.bool_val = v;
  return n;
}

JsonbNode JsonbNode::MakeString(std::string s) {
  JsonbNode n;
  n.kind = JsonbKind::STRING;
  n.str_val = std::move(s);
  return n;
}

JsonbNode JsonbNode::MakeNumber(JsonbNumber num) {
  JsonbNode n;
  n.kind = JsonbKind::NUMBER;
  n.num_val = std::move(num);
  return n;
}

JsonbNode JsonbNode::MakeArray(std::vector<JsonbNode> elems) {
  JsonbNode n;
  n.kind = JsonbKind::ARRAY;
  n.array_elems = std::move(elems);
  return n;
}

JsonbNode JsonbNode::MakeObject(std::vector<ObjectEntry> entries) {
  // PostgreSQL JSONB deduplication (last key wins) + PG `(len, lex)` ordering.
  if (entries.size() > 1) {
    std::vector<size_t> order(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
      order[i] = i;
    }

    std::sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
      const std::string& ka = entries[ia].first;
      const std::string& kb = entries[ib].first;
      if (PgJsonbKeyLess(ka, kb)) {
        return true;
      }
      if (PgJsonbKeyLess(kb, ka)) {
        return false;
      }
      return ia > ib;
    });

    std::vector<ObjectEntry> deduped;
    deduped.reserve(entries.size());
    for (size_t idx : order) {
      if (!deduped.empty() && deduped.back().first == entries[idx].first) {
        continue;
      }
      deduped.push_back(std::move(entries[idx]));
    }
    entries = std::move(deduped);
  }

  JsonbNode n;
  n.kind = JsonbKind::OBJECT;
  n.object_entries = std::move(entries);
  return n;
}

bool PgJsonbKeyLess(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return a.size() < b.size();
  }
  return a < b;
}

Result<JsonbNumber> ParseJsonbNumber(std::string_view raw) {
  if (raw.empty()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type jsonb: empty number");
  }

  size_t pos = 0;
  bool neg = false;
  if (raw[pos] == '-') {
    neg = true;
    ++pos;
  }

  // Integer digits (RFC 8259 forbids leading zeros like `01` or `-00`).
  const size_t int_start = pos;
  while (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
    ++pos;
  }
  const std::string_view int_part = raw.substr(int_start, pos - int_start);
  if (int_part.empty() || (int_part.size() > 1 && int_part[0] == '0')) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type jsonb: bad number");
  }

  // Optional fractional digits (RFC 8259 requires at least one digit after `.`).
  std::string_view frac_part;
  if (pos < raw.size() && raw[pos] == '.') {
    ++pos;
    const size_t frac_start = pos;
    while (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
      ++pos;
    }
    frac_part = raw.substr(frac_start, pos - frac_start);
    if (frac_part.empty()) {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type jsonb: missing fractional digits");
    }
  }

  // Optional base-10 exponent.
  int64_t exp_val = 0;
  if (pos < raw.size() && (raw[pos] == 'e' || raw[pos] == 'E')) {
    ++pos;
    bool exp_neg = false;
    if (pos < raw.size() && (raw[pos] == '+' || raw[pos] == '-')) {
      exp_neg = (raw[pos] == '-');
      ++pos;
    }
    const std::string_view exp_digits = raw.substr(pos);
    if (exp_digits.empty()) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type jsonb: bad exponent");
    }
    for (char ch : exp_digits) {
      if (ch < '0' || ch > '9') {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: bad exponent");
      }
      if (exp_val <= kMaxAbsJsonbExponent) {
        exp_val = exp_val * 10 + (ch - '0');
      }
    }
    if (exp_neg) {
      exp_val = -exp_val;
    }
    pos = raw.size();
  }

  if (pos != raw.size()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type jsonb: bad number");
  }

  // Collect all digits and strip leading/trailing zeros to form canonical
  // normalized `(exp10, sig_digits)`.
  std::string digits;
  digits.reserve(int_part.size() + frac_part.size());
  digits.append(int_part);
  digits.append(frac_part);

  size_t first_nz = 0;
  while (first_nz < digits.size() && digits[first_nz] == '0') {
    ++first_nz;
  }

  JsonbNumber out;
  if (first_nz == digits.size()) {
    // Normalize `0`, `-0`, `-0.0` to positive zero (`sig_digits = ""`).
    out.neg = false;
    out.exp10 = 0;
    out.sig_digits.clear();
    out.raw = (neg && frac_part.empty())
                  ? "0"
                  : (neg ? std::string(raw.substr(1)) : std::string(raw));
    return out;
  }

  size_t last_nz = digits.size();
  while (last_nz > first_nz && digits[last_nz - 1] == '0') {
    --last_nz;
  }

  const int64_t shift = static_cast<int64_t>(int_part.size()) -
                        static_cast<int64_t>(first_nz) - 1;
  const int64_t norm_exp = exp_val + shift;
  if (norm_exp > kMaxAbsJsonbExponent || norm_exp < -kMaxAbsJsonbExponent) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "jsonb numeric exponent out of range");
  }

  out.raw = std::string(raw);
  out.neg = neg;
  out.exp10 = static_cast<int32_t>(norm_exp);
  out.sig_digits = digits.substr(first_nz, last_nz - first_nz);
  return out;
}

// -----------------------------------------------------------------------------
// Ingestion (`simdjson` On-Demand), Binary Encoding & PG Text Formatting
// -----------------------------------------------------------------------------

Result<std::string> ParseTextToBinary(std::string_view text) {
  // Fast check for empty / whitespace-only input before touching `simdjson`.
  size_t first_non_ws = 0;
  while (first_non_ws < text.size() && IsJsonWs(text[first_non_ws])) {
    ++first_non_ws;
  }
  if (first_non_ws == text.size()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type jsonb: empty input");
  }

  // Thread-local reusable `simdjson` parser and bounded padded scratch buffer
  // avoid per-row allocations on hot OLTP/OLAP ingestion paths without
  // permanently retaining multi-MB buffers on worker threads after a single
  // oversized document.
  constexpr size_t kMaxTlsPaddedBytes = 1u << 20;  // 1 MiB
  thread_local simdjson::ondemand::parser tls_parser;
  thread_local std::string tls_padded;

  std::string local_padded;
  const size_t total_len = text.size() + simdjson::SIMDJSON_PADDING;
  std::string& padded_buf =
      (total_len <= kMaxTlsPaddedBytes) ? tls_padded : local_padded;
  padded_buf.resize(total_len);
  std::memcpy(padded_buf.data(), text.data(), text.size());
  std::memset(padded_buf.data() + text.size(), '\0',
              simdjson::SIMDJSON_PADDING);

  const simdjson::padded_string_view padded_view(padded_buf.data(), text.size(),
                                                 padded_buf.size());

  simdjson::ondemand::document doc;
  if (const auto ec = tls_parser.iterate(padded_view).get(doc);
      ec != simdjson::SUCCESS) {
    return MapSimdjsonError(ec);
  }

  simdjson::ondemand::json_type root_type;
  if (const auto ec = doc.type().get(root_type); ec != simdjson::SUCCESS) {
    return MapSimdjsonError(ec);
  }

  std::string out;
  out.reserve(text.size() + 16u);

  switch (root_type) {
    case simdjson::ondemand::json_type::null: {
      bool is_null = false;
      if (const auto ec = doc.is_null().get(is_null);
          ec != simdjson::SUCCESS || !is_null) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: expected null");
      }
      out.push_back(static_cast<char>(BinaryTag::kNull));
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    case simdjson::ondemand::json_type::boolean: {
      bool b = false;
      if (const auto ec = doc.get_bool().get(b); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      out.push_back(
          static_cast<char>(b ? BinaryTag::kBoolTrue : BinaryTag::kBoolFalse));
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    case simdjson::ondemand::json_type::string: {
      std::string_view sv;
      if (const auto ec = doc.get_string().get(sv); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      if (sv.find('\0') != std::string_view::npos) {
        return Status::Error(
            SqlState::UNTRANSLATABLE_CHARACTER,
            "unsupported Unicode escape sequence: \\u0000 cannot be converted "
            "to text");
      }
      AppendBinaryString(sv, &out);
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    case simdjson::ondemand::json_type::number: {
      // `document::raw_json_token()` peeks without advancing `doc` to `at_end()`,
      // so we explicitly verify that only ASCII whitespace follows the trimmed
      // numeric token through `text.size()`.
      std::string_view raw_tok;
      if (const auto ec = doc.raw_json_token().get(raw_tok);
          ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }

      const std::string_view trimmed = TrimTrailingJsonWs(raw_tok);
      const size_t tok_end_off =
          static_cast<size_t>(trimmed.data() - tls_padded.data()) +
          trimmed.size();
      for (size_t i = tok_end_off; i < text.size(); ++i) {
        if (!IsJsonWs(tls_padded[i])) {
          return Status::Error(
              SqlState::INVALID_TEXT_REPRESENTATION,
              "invalid input syntax for type jsonb: unexpected trailing token");
        }
      }

      auto num_res = ParseJsonbNumber(trimmed);
      if (!num_res.ok()) {
        return num_res.status();
      }
      AppendBinaryNumber(num_res.value(), &out);
      return out;
    }

    case simdjson::ondemand::json_type::array: {
      simdjson::ondemand::array arr;
      if (const auto ec = doc.get_array().get(arr); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      if (Status st = EncodeOnDemandArray(arr, /*depth=*/0, &out); !st.ok()) {
        return st;
      }
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    case simdjson::ondemand::json_type::object: {
      simdjson::ondemand::object obj;
      if (const auto ec = doc.get_object().get(obj); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      if (Status st = EncodeOnDemandObject(obj, /*depth=*/0, &out); !st.ok()) {
        return st;
      }
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    default:
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type jsonb: unexpected token");
  }
}

std::string FormatBinaryToText(std::string_view bin) {
  std::string out;
  out.reserve(bin.size() + 8u);
  FormatBinaryToTextRec(bin, &out);
  return out;
}

std::string FormatBinaryPretty(std::string_view bin) {
  std::string out;
  out.reserve(bin.size() * 2u);
  FormatBinaryPrettyRec(bin, /*indent=*/0, &out);
  return out;
}

std::string EncodeNodeToBinary(const JsonbNode& node) {
  std::string out;
  EncodeNodeToBinaryRec(node, &out);
  return out;
}

Result<JsonbNode> DecodeBinaryToNode(std::string_view bin) {
  return DecodeBinaryToNodeRec(bin, /*depth=*/0);
}

// -----------------------------------------------------------------------------
// Zero-DOM Read-Only Binary JSONB Operators
// -----------------------------------------------------------------------------

std::string_view BinaryTypeOf(std::string_view bin) noexcept {
  if (bin.empty()) {
    return "null";
  }

  switch (static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]))) {
    case BinaryTag::kNull:
      return "null";
    case BinaryTag::kString:
      return "string";
    case BinaryTag::kNumber:
      return "number";
    case BinaryTag::kBoolFalse:
    case BinaryTag::kBoolTrue:
      return "boolean";
    case BinaryTag::kArray:
      return "array";
    case BinaryTag::kObject:
      return "object";
  }

  return "null";
}

Result<int32_t> BinaryArrayLength(std::string_view bin) {
  BinaryArrayView av;
  if (!ReadBinaryArrayView(bin, &av)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot get array length of a non-array");
  }

  if (av.count > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "jsonb array length exceeds int32 range");
  }

  return static_cast<int32_t>(av.count);
}

std::optional<std::string_view> BinaryGetField(std::string_view bin,
                                               std::string_view key) noexcept {
  BinaryObjectView ov;
  if (!ReadBinaryObjectView(bin, &ov) || ov.count == 0) {
    return std::nullopt;
  }

  // Object keys are sorted strictly in PostgreSQL `(len, lex)` order -> O(log N)
  // zero-allocation binary search directly on the flat offset table.
  uint32_t lo = 0;
  uint32_t hi = ov.count;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2u;
    std::string_view mk;
    if (!ov.TryKey(mid, &mk)) {
      return std::nullopt;
    }
    if (PgJsonbKeyLess(mk, key)) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }

  std::string_view matched_key;
  std::string_view matched_val;
  if (lo < ov.count && ov.TryKey(lo, &matched_key) && matched_key == key &&
      ov.TryVal(lo, &matched_val)) {
    return matched_val;
  }

  return std::nullopt;
}

std::optional<std::string_view> BinaryGetIndex(std::string_view bin,
                                               int64_t idx) noexcept {
  BinaryArrayView av;
  if (!ReadBinaryArrayView(bin, &av)) {
    return std::nullopt;
  }

  const int64_t n = static_cast<int64_t>(av.count);
  if (idx < 0) {
    idx += n;
  }
  if (idx < 0 || idx >= n) {
    return std::nullopt;
  }

  std::string_view elem;
  if (!av.TryElem(static_cast<uint32_t>(idx), &elem)) {
    return std::nullopt;
  }
  return elem;
}

std::optional<std::string_view> BinaryExtractPath(
    std::string_view bin, std::span<const std::string> path) noexcept {
  std::string_view cur = bin;

  for (const std::string& step : path) {
    if (cur.empty()) {
      return std::nullopt;
    }

    const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(cur[0]));
    std::optional<std::string_view> next;
    if (tag == BinaryTag::kObject) {
      next = BinaryGetField(cur, step);
    } else if (tag == BinaryTag::kArray) {
      int64_t idx = 0;
      if (!ParseSignedIndex(step, &idx)) {
        return std::nullopt;
      }
      next = BinaryGetIndex(cur, idx);
    } else {
      return std::nullopt;
    }

    if (!next.has_value()) {
      return std::nullopt;
    }
    cur = *next;
  }

  return cur;
}

std::optional<std::string> BinaryToText(std::string_view bin) {
  if (bin.empty()) {
    return std::nullopt;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag == BinaryTag::kNull) {
    return std::nullopt;
  }

  if (tag == BinaryTag::kString) {
    std::string_view s;
    if (ReadBinaryStringView(bin, &s)) {
      return std::string(s);
    }
  }

  return FormatBinaryToText(bin);
}

bool BinaryExists(std::string_view bin, std::string_view key) noexcept {
  if (bin.empty()) {
    return false;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag == BinaryTag::kObject) {
    return BinaryGetField(bin, key).has_value();
  }

  if (tag == BinaryTag::kArray) {
    BinaryArrayView av;
    if (!ReadBinaryArrayView(bin, &av)) {
      return false;
    }
    for (uint32_t i = 0; i < av.count; ++i) {
      std::string_view elem;
      std::string_view s;
      if (av.TryElem(i, &elem) && ReadBinaryStringView(elem, &s) && s == key) {
        return true;
      }
    }
    return false;
  }

  if (tag == BinaryTag::kString) {
    std::string_view s;
    return ReadBinaryStringView(bin, &s) && s == key;
  }

  return false;
}

bool BinaryContains(std::string_view lhs, std::string_view rhs) noexcept {
  return BinaryContainsImpl(lhs, rhs, /*top_level=*/true);
}

int CompareBinary(std::string_view a, std::string_view b) noexcept {
  if (a.empty() || b.empty()) {
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
  }

  const uint8_t ta = static_cast<uint8_t>(a[0]);
  const uint8_t tb = static_cast<uint8_t>(b[0]);
  // `BinaryTag` values are ordered strictly in PostgreSQL
  // `compareJsonbContainers` rank (`null < string < number < false < true <
  // array < object`), so differing tags resolve in 1 byte comparison.
  if (ta != tb) {
    return (ta < tb) ? -1 : 1;
  }

  switch (static_cast<BinaryTag>(ta)) {
    case BinaryTag::kNull:
    case BinaryTag::kBoolFalse:
    case BinaryTag::kBoolTrue:
      return 0;

    case BinaryTag::kString: {
      std::string_view sa;
      std::string_view sb;
      if (!ReadBinaryStringView(a, &sa) || !ReadBinaryStringView(b, &sb)) {
        return (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
    }

    case BinaryTag::kNumber: {
      BinaryNumberView na;
      BinaryNumberView nb;
      if (!ReadBinaryNumberView(a, &na) || !ReadBinaryNumberView(b, &nb)) {
        return (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      return CompareBinaryNumberViews(na, nb);
    }

    case BinaryTag::kArray: {
      BinaryArrayView aa;
      BinaryArrayView ab;
      if (!ReadBinaryArrayView(a, &aa) || !ReadBinaryArrayView(b, &ab)) {
        return (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      if (aa.count != ab.count) {
        return (aa.count < ab.count) ? -1 : 1;
      }
      for (uint32_t i = 0; i < aa.count; ++i) {
        std::string_view ea;
        std::string_view eb;
        if (!aa.TryElem(i, &ea) || !ab.TryElem(i, &eb)) {
          return (a < b) ? -1 : ((a > b) ? 1 : 0);
        }
        const int cmp = CompareBinary(ea, eb);
        if (cmp != 0) {
          return cmp;
        }
      }
      return 0;
    }

    case BinaryTag::kObject: {
      BinaryObjectView oa;
      BinaryObjectView ob;
      if (!ReadBinaryObjectView(a, &oa) || !ReadBinaryObjectView(b, &ob)) {
        return (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      if (oa.count != ob.count) {
        return (oa.count < ob.count) ? -1 : 1;
      }
      for (uint32_t i = 0; i < oa.count; ++i) {
        std::string_view ka;
        std::string_view kb;
        std::string_view va;
        std::string_view vb;
        if (!oa.TryKey(i, &ka) || !ob.TryKey(i, &kb) || !oa.TryVal(i, &va) ||
            !ob.TryVal(i, &vb)) {
          return (a < b) ? -1 : ((a > b) ? 1 : 0);
        }
        if (PgJsonbKeyLess(ka, kb)) {
          return -1;
        }
        if (PgJsonbKeyLess(kb, ka)) {
          return 1;
        }
        const int vcmp = CompareBinary(va, vb);
        if (vcmp != 0) {
          return vcmp;
        }
      }
      return 0;
    }
  }

  return 0;
}

std::optional<bool> BinaryReadScalarBool(std::string_view bin) noexcept {
  if (bin.size() != 1u) {
    return std::nullopt;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag == BinaryTag::kBoolFalse) {
    return false;
  }
  if (tag == BinaryTag::kBoolTrue) {
    return true;
  }

  return std::nullopt;
}

std::optional<std::string_view> BinaryReadScalarNumberRaw(
    std::string_view bin) noexcept {
  BinaryNumberView nv;
  if (!ReadBinaryNumberView(bin, &nv)) {
    return std::nullopt;
  }
  return nv.raw;
}

// -----------------------------------------------------------------------------
// MemComparable `KeyCodec` Encoding, Decoding & Inverted-DESC Span Scanner
// -----------------------------------------------------------------------------

void EncodeJsonbAsc(std::string_view binary_jsonb, std::string* out) {
  EncodeBinaryAscRec(binary_jsonb, out);
}

Result<std::string> DecodeJsonbAsc(std::string_view* cursor) {
  auto node = DecodeNodeAsc(cursor, /*depth=*/0);
  if (!node.ok()) {
    return node.status();
  }
  return EncodeNodeToBinary(node.value());
}

Result<size_t> ScanInvertedJsonbPayloadSpan(
    std::string_view inverted_payload) {
  size_t off = 0;
  if (Status st = ScanInvertedNodeSpan(inverted_payload, &off, /*depth=*/0);
      !st.ok()) {
    return st;
  }
  return off;
}

// -----------------------------------------------------------------------------
// PostgreSQL JSONB Mutating Operators & Builders
// -----------------------------------------------------------------------------

JsonbNode JsonbConcat(const JsonbNode& lhs, const JsonbNode& rhs) {
  // 1. Object || Object: shallow merge (RHS overwrites matching keys in LHS).
  if (lhs.kind == JsonbKind::OBJECT && rhs.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> merged;
    merged.reserve(lhs.object_entries.size() + rhs.object_entries.size());
    for (const auto& e : lhs.object_entries) {
      merged.push_back(e);
    }
    for (const auto& e : rhs.object_entries) {
      merged.push_back(e);
    }
    return JsonbNode::MakeObject(std::move(merged));
  }

  // 2. Array || Array: concatenate elements.
  if (lhs.kind == JsonbKind::ARRAY && rhs.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems;
    elems.reserve(lhs.array_elems.size() + rhs.array_elems.size());
    elems.insert(elems.end(), lhs.array_elems.begin(), lhs.array_elems.end());
    elems.insert(elems.end(), rhs.array_elems.begin(), rhs.array_elems.end());
    return JsonbNode::MakeArray(std::move(elems));
  }

  // 3. Array || non-Array: append element to array.
  if (lhs.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems = lhs.array_elems;
    elems.push_back(rhs);
    return JsonbNode::MakeArray(std::move(elems));
  }

  // 4. non-Array || Array: prepend element to array.
  if (rhs.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems;
    elems.reserve(rhs.array_elems.size() + 1);
    elems.push_back(lhs);
    elems.insert(elems.end(), rhs.array_elems.begin(), rhs.array_elems.end());
    return JsonbNode::MakeArray(std::move(elems));
  }

  // 5. Two non-container scalars (or object + scalar): 2-element array per PG.
  std::vector<JsonbNode> elems;
  elems.reserve(2);
  elems.push_back(lhs);
  elems.push_back(rhs);
  return JsonbNode::MakeArray(std::move(elems));
}

JsonbNode JsonbDeleteKey(const JsonbNode& node, std::string_view key) {
  if (node.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> entries;
    entries.reserve(node.object_entries.size());
    for (const auto& [k, v] : node.object_entries) {
      if (k != key) {
        entries.emplace_back(k, v);
      }
    }
    return JsonbNode::MakeObject(std::move(entries));
  }

  if (node.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems;
    elems.reserve(node.array_elems.size());
    for (const JsonbNode& e : node.array_elems) {
      if (!(e.kind == JsonbKind::STRING && e.str_val == key)) {
        elems.push_back(e);
      }
    }
    return JsonbNode::MakeArray(std::move(elems));
  }

  return node;
}

Result<JsonbNode> JsonbDeleteIndex(const JsonbNode& node, int64_t idx) {
  if (node.kind != JsonbKind::ARRAY) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot delete from non-array jsonb by integer index");
  }

  const int64_t n = static_cast<int64_t>(node.array_elems.size());
  if (idx < 0) {
    idx += n;
  }
  if (idx < 0 || idx >= n) {
    return node;
  }

  std::vector<JsonbNode> elems;
  elems.reserve(node.array_elems.size() - 1);
  for (int64_t i = 0; i < n; ++i) {
    if (i != idx) {
      elems.push_back(node.array_elems[static_cast<size_t>(i)]);
    }
  }
  return JsonbNode::MakeArray(std::move(elems));
}

JsonbNode JsonbDeletePath(const JsonbNode& node,
                          const std::vector<std::string>& path) {
  if (path.empty()) {
    return node;
  }
  return DeletePathRecursive(node, path, /*depth=*/0);
}

JsonbNode JsonbSet(const JsonbNode& target,
                   const std::vector<std::string>& path,
                   const JsonbNode& new_val, bool create_if_missing) {
  if (path.empty()) {
    return target;
  }
  return SetPathRecursive(target, path, /*depth=*/0, new_val,
                          create_if_missing);
}

JsonbNode JsonbStripNulls(const JsonbNode& node) {
  if (node.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> entries;
    entries.reserve(node.object_entries.size());
    for (const auto& [k, v] : node.object_entries) {
      if (v.kind != JsonbKind::NULL_VAL) {
        entries.emplace_back(k, JsonbStripNulls(v));
      }
    }
    return JsonbNode::MakeObject(std::move(entries));
  }

  if (node.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems;
    elems.reserve(node.array_elems.size());
    for (const JsonbNode& e : node.array_elems) {
      elems.push_back(JsonbStripNulls(e));
    }
    return JsonbNode::MakeArray(std::move(elems));
  }

  return node;
}

Result<JsonbNode> ValueToJsonbNode(const Value& val, const TimeZoneSpec* tz) {
  if (val.IsNull()) {
    return JsonbNode::MakeNull();
  }

  switch (val.Type().id) {
    case TypeId::BOOLEAN:
      return JsonbNode::MakeBool(val.GetBool());

    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::NUMERIC: {
      auto num = ParseJsonbNumber(val.ToPgText());
      if (!num.ok()) {
        return num.status();
      }
      return JsonbNode::MakeNumber(std::move(num).value());
    }

    case TypeId::FLOAT8: {
      const double d = val.GetFloat8();
      if (!std::isfinite(d)) {
        // PostgreSQL `to_jsonb('NaN'::float8)` returns JSON string `"NaN"` /
        // `"Infinity"` / `"-Infinity"` because RFC 8259 has no NaN/Inf number.
        return JsonbNode::MakeString(val.ToPgText());
      }
      auto num = ParseJsonbNumber(val.ToPgText());
      if (!num.ok()) {
        return num.status();
      }
      return JsonbNode::MakeNumber(std::move(num).value());
    }

    case TypeId::TEXT: {
      const std::string& s = val.GetText();
      if (s.find('\0') != std::string::npos) {
        return Status::Error(
            SqlState::UNTRANSLATABLE_CHARACTER,
            "unsupported Unicode escape sequence: \\u0000 cannot be converted "
            "to jsonb");
      }
      return JsonbNode::MakeString(s);
    }

    case TypeId::JSONB:
      return DecodeBinaryToNode(val.GetJsonb());

    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
      return JsonbNode::MakeString(val.ToPgText(tz));

    case TypeId::ARRAY: {
      const auto& elems = val.GetArray();
      std::vector<JsonbNode> items;
      items.reserve(elems.size());
      for (const Value& e : elems) {
        auto child = ValueToJsonbNode(e, tz);
        if (!child.ok()) {
          return child.status();
        }
        items.push_back(std::move(child).value());
      }
      return JsonbNode::MakeArray(std::move(items));
    }

    case TypeId::STRUCT: {
      const auto& fields = val.GetStruct();
      const auto& defs = val.Type().StructFields();
      std::vector<std::pair<std::string, JsonbNode>> members;
      members.reserve(fields.size());
      for (size_t i = 0; i < fields.size(); ++i) {
        std::string key =
            (i < defs.size() && !defs[i].name.empty())
                ? defs[i].name
                : ("f" + std::to_string(i + 1));
        auto child = ValueToJsonbNode(fields[i], tz);
        if (!child.ok()) {
          return child.status();
        }
        members.emplace_back(std::move(key), std::move(child).value());
      }
      return JsonbNode::MakeObject(std::move(members));
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return JsonbNode::MakeNull();
  }

  return JsonbNode::MakeNull();
}

}  // namespace rocksql::jsonb
