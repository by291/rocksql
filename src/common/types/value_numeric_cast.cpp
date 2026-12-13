// =============================================================================
// common/types/value_numeric_cast.cpp — Numeric, Scalar, UUID & BYTEA Casts / Text I/O
// =============================================================================
//
// Implements unboxed scalar parsing, formatting, and checked numeric
// rescaling/narrowing (`scalar_cast::*`), plus PostgreSQL `UUID` and `BYTEA`
// text encoders/decoders consumed by `Value::ToPgText`, `Value::ParseFromText`,
// and `Value::CastTo`.
// =============================================================================

#include "common/types/value_internal.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace rocksql {
namespace {

using value_detail::EqualsIgnoreCaseAscii;
using value_detail::IsAsciiDigit;
using value_detail::IsAsciiWhitespace;
using value_detail::kMaxInt64AsU128;
using value_detail::kMaxUInt128;
using value_detail::kMinInt64MagAsU128;
using value_detail::kPow10;
using value_detail::NormalizeNumericType;
using value_detail::TrimAsciiWhitespace;

// -----------------------------------------------------------------------------
// Integer, Float8 & Numeric Rounding Helpers
// -----------------------------------------------------------------------------

// Parses a signed integer literal using PostgreSQL syntax rules:
//   - Optional surrounding whitespace is ignored.
//   - Optional leading '+' or '-' is accepted (unlike raw std::from_chars,
//     which rejects '+').
//   - Every character after the optional sign must be an ASCII digit; trailing
//     garbage (even after overflowing digits like "999999999999abc") yields
//     22P02 INVALID_TEXT_REPRESENTATION rather than 22003 NUMERIC_OUT_OF_RANGE.
template <typename IntT>
Result<IntT> ParseIntegerText(std::string_view raw,
                              std::string_view type_name) {
  std::string_view s = TrimAsciiWhitespace(raw);
  if (s.empty()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type " +
                             std::string(type_name) + ": \"" +
                             std::string(raw) + "\"");
  }

  // Track sign offset separately because std::from_chars handles '-' natively
  // (including INT_MIN without UB) but rejects a leading '+'.
  std::string_view digits = s;
  std::string_view parse_slice = s;
  if (s.front() == '+') {
    digits.remove_prefix(1);
    parse_slice.remove_prefix(1);
  } else if (s.front() == '-') {
    digits.remove_prefix(1);
  }

  if (digits.empty()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type " +
                             std::string(type_name) + ": \"" +
                             std::string(raw) + "\"");
  }

  for (char ch : digits) {
    if (!IsAsciiDigit(ch)) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type " +
                               std::string(type_name) + ": \"" +
                               std::string(raw) + "\"");
    }
  }

  IntT value = 0;
  const char* begin = parse_slice.data();
  const char* end = begin + parse_slice.size();
  auto [ptr, ec] = std::from_chars(begin, end, value);

  if (ec == std::errc::result_out_of_range) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "value \"" + std::string(s) +
                             "\" is out of range for type " +
                             std::string(type_name));
  }
  if (ec != std::errc{} || ptr != end) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type " +
                             std::string(type_name) + ": \"" +
                             std::string(raw) + "\"");
  }

  return value;
}

Result<double> ParseFloat8Text(std::string_view raw) {
  std::string_view s = TrimAsciiWhitespace(raw);
  if (s.empty()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type double precision: \"" +
                             std::string(raw) + "\"");
  }

  // PostgreSQL recognizes NaN and Infinity/-Infinity case-insensitively.
  if (EqualsIgnoreCaseAscii(s, "nan") || EqualsIgnoreCaseAscii(s, "+nan") ||
      EqualsIgnoreCaseAscii(s, "-nan")) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (EqualsIgnoreCaseAscii(s, "inf") || EqualsIgnoreCaseAscii(s, "+inf") ||
      EqualsIgnoreCaseAscii(s, "infinity") ||
      EqualsIgnoreCaseAscii(s, "+infinity")) {
    return std::numeric_limits<double>::infinity();
  }
  if (EqualsIgnoreCaseAscii(s, "-inf") ||
      EqualsIgnoreCaseAscii(s, "-infinity")) {
    return -std::numeric_limits<double>::infinity();
  }

  // std::from_chars for floating-point rejects leading '+'. Strip '+' only when
  // followed by a numeric body (digit or '.') so malformed tokens like "+-1"
  // or "+infx" still fail with 22P02.
  if (s.front() == '+') {
    if (s.size() < 2 || (!IsAsciiDigit(s[1]) && s[1] != '.')) {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type double precision: \"" +
              std::string(raw) + "\"");
    }
    s.remove_prefix(1);
  }

  double value = 0.0;
  const char* begin = s.data();
  const char* end = begin + s.size();
  auto [ptr, ec] =
      std::from_chars(begin, end, value, std::chars_format::general);

  // Check full token consumption before range errors so inputs with trailing
  // non-numeric characters report 22P02 rather than 22003.
  if (ptr != end) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type double precision: \"" +
                             std::string(raw) + "\"");
  }
  if (ec == std::errc::result_out_of_range) {
    return Status::Error(
        SqlState::NUMERIC_OUT_OF_RANGE,
        "\"" + std::string(s) + "\" is out of range for type double precision");
  }
  if (ec != std::errc{}) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type double precision: \"" +
                             std::string(raw) + "\"");
  }

  return value;
}

// Rounds a fixed-point `NUMERIC` value to scale 0 (half away from zero) and
// returns its unsigned 128-bit magnitude plus canonicalized sign.
Result<UInt128> RoundNumericToIntegerMagnitude(Int128 scaled, uint8_t scale,
                                               bool* out_negative) {
  const bool negative = (scaled < 0);
  UInt128 mag = negative ? (UInt128{0} - static_cast<UInt128>(scaled))
                         : static_cast<UInt128>(scaled);

  if (scale > 0) {
    if (scale > LogicalType::kMaxNumericPrecision) {
      mag = 0;
    } else {
      const UInt128 factor = kPow10[scale];
      const UInt128 q = mag / factor;
      const UInt128 r = mag % factor;
      mag = q + ((r * UInt128{2} >= factor) ? UInt128{1} : UInt128{0});
    }
  }

  *out_negative = negative && (mag != 0);
  return mag;
}

int HexNibble(char ch) noexcept {
  if (ch >= '0' && ch <= '9') {
    return ch - '0';
  }
  if (ch >= 'a' && ch <= 'f') {
    return ch - 'a' + 10;
  }
  if (ch >= 'A' && ch <= 'F') {
    return ch - 'A' + 10;
  }
  return -1;
}

}  // namespace

// =============================================================================
// PostgreSQL `UUID` & `BYTEA` Formatting / Parsing (`value_detail`)
// =============================================================================

namespace value_detail {

std::string FormatPgUuid(const PgUuid& uuid) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(36);
  for (size_t i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) {
      out.push_back('-');
    }
    out.push_back(kHex[(uuid.bytes[i] >> 4) & 0x0Fu]);
    out.push_back(kHex[uuid.bytes[i] & 0x0Fu]);
  }
  return out;
}

Result<Value> ParseUuidText(std::string_view raw) {
  std::string_view s = TrimAsciiWhitespace(raw);
  if (s.size() >= 2 && s.front() == '{' && s.back() == '}') {
    s.remove_prefix(1);
    s.remove_suffix(1);
  }

  // Extract 32 hex digits, allowing canonical hyphen positions or unhyphenated.
  std::string hex;
  hex.reserve(32);
  bool saw_hyphen = false;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '-') {
      saw_hyphen = true;
      // Validate standard hyphen positions (8, 13, 18, 23) when present.
      if (s.size() != 36 || (i != 8 && i != 13 && i != 18 && i != 23)) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type uuid: \"" + std::string(raw) + "\"");
      }
      continue;
    }
    if (HexNibble(s[i]) < 0) {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type uuid: \"" + std::string(raw) + "\"");
    }
    hex.push_back(s[i]);
  }

  if (hex.size() != 32 || (saw_hyphen && s.size() != 36)) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type uuid: \"" + std::string(raw) + "\"");
  }

  PgUuid uuid;
  for (size_t i = 0; i < 16; ++i) {
    const int hi = HexNibble(hex[i * 2]);
    const int lo = HexNibble(hex[i * 2 + 1]);
    uuid.bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  return Value::MakeUuid(uuid);
}

std::string FormatPgBytea(std::string_view bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(2 + bytes.size() * 2);
  out.append("\\x");
  for (unsigned char b : bytes) {
    out.push_back(kHex[(b >> 4) & 0x0Fu]);
    out.push_back(kHex[b & 0x0Fu]);
  }
  return out;
}

Result<Value> ParseByteaText(std::string_view raw) {
  // 1. PostgreSQL hex format: starts with `\x` or `\X`.
  if (raw.size() >= 2 && raw[0] == '\\' && (raw[1] == 'x' || raw[1] == 'X')) {
    std::string out;
    out.reserve((raw.size() - 2) / 2);
    int hi = -1;

    for (size_t i = 2; i < raw.size(); ++i) {
      const char ch = raw[i];
      if (IsAsciiWhitespace(ch)) {
        if (hi != -1) {
          return Status::Error(
              SqlState::INVALID_TEXT_REPRESENTATION,
              "invalid hexadecimal data: odd number of digits");
        }
        continue;
      }

      const int nib = HexNibble(ch);
      if (nib < 0) {
        return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                              "invalid hexadecimal digit: \"{}\"", ch);
      }

      if (hi == -1) {
        hi = nib;
      } else {
        out.push_back(static_cast<char>((hi << 4) | nib));
        hi = -1;
      }
    }

    if (hi != -1) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid hexadecimal data: odd number of digits");
    }
    return Value::MakeBytea(std::move(out));
  }

  // 2. PostgreSQL escape format: `\\` -> `\`, `\NNN` (3 octal digits 000..377).
  std::string out;
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] != '\\') {
      out.push_back(raw[i]);
      continue;
    }
    if (i + 1 >= raw.size()) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type bytea");
    }
    if (raw[i + 1] == '\\') {
      out.push_back('\\');
      ++i;
      continue;
    }
    if (i + 3 < raw.size() && raw[i + 1] >= '0' && raw[i + 1] <= '3' &&
        raw[i + 2] >= '0' && raw[i + 2] <= '7' && raw[i + 3] >= '0' &&
        raw[i + 3] <= '7') {
      const uint8_t b =
          static_cast<uint8_t>(((raw[i + 1] - '0') << 6) |
                               ((raw[i + 2] - '0') << 3) | (raw[i + 3] - '0'));
      out.push_back(static_cast<char>(b));
      i += 3;
      continue;
    }
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type bytea");
  }
  return Value::MakeBytea(std::move(out));
}

}  // namespace value_detail

// =============================================================================
// Unboxed Scalar Casting, Parsing & Formatting Helpers (`scalar_cast`)
// =============================================================================

namespace scalar_cast {

Result<Int128> RescaleNumericRaw(Int128 scaled, uint8_t src_scale,
                                 LogicalType target) {
  target = NormalizeNumericType(target);
  if (!LogicalType::IsValidNumericSpec(target.precision, target.scale)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "invalid NUMERIC precision/scale specification");
  }

  // Compute two's-complement magnitude in unsigned 128-bit arithmetic to avoid
  // UB on extreme signed values.
  const bool negative = (scaled < 0);
  UInt128 mag = negative ? (UInt128{0} - static_cast<UInt128>(scaled))
                         : static_cast<UInt128>(scaled);

  if (target.scale > src_scale) {
    const uint8_t diff = static_cast<uint8_t>(target.scale - src_scale);
    if (diff > LogicalType::kMaxNumericPrecision) {
      if (mag != 0) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
    } else {
      const UInt128 factor = kPow10[diff];
      if (mag > kMaxUInt128 / factor) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "numeric field overflow");
      }
      mag *= factor;
    }
  } else if (target.scale < src_scale) {
    const uint8_t diff = static_cast<uint8_t>(src_scale - target.scale);
    if (diff > LogicalType::kMaxNumericPrecision) {
      mag = 0;
    } else {
      // Round half away from zero on truncated fractional digits.
      const UInt128 factor = kPow10[diff];
      const UInt128 q = mag / factor;
      const UInt128 r = mag % factor;
      mag = q + ((r * UInt128{2} >= factor) ? UInt128{1} : UInt128{0});
    }
  }

  if (mag >= kPow10[target.precision]) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  // Canonicalize signed zero (`-0.00`) to `0` so representations stay unique.
  const Int128 out = (negative && mag != 0) ? -static_cast<Int128>(mag)
                                            : static_cast<Int128>(mag);
  return out;
}

Result<int32_t> NumericToInt4(Int128 raw, uint8_t scale) {
  bool negative = false;
  auto mag_res = RoundNumericToIntegerMagnitude(raw, scale, &negative);
  if (!mag_res.ok()) {
    return mag_res.status();
  }

  const UInt128 mag = mag_res.value();
  constexpr UInt128 kMaxI32 =
      static_cast<UInt128>(std::numeric_limits<int32_t>::max());
  constexpr UInt128 kMinI32Mag = kMaxI32 + UInt128{1};

  if (negative) {
    if (mag > kMinI32Mag) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "integer out of range");
    }
    if (mag == kMinI32Mag) {
      return std::numeric_limits<int32_t>::min();
    }
    return -static_cast<int32_t>(mag);
  }

  if (mag > kMaxI32) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "integer out of range");
  }
  return static_cast<int32_t>(mag);
}

Result<int64_t> NumericToInt8(Int128 raw, uint8_t scale) {
  bool negative = false;
  auto mag_res = RoundNumericToIntegerMagnitude(raw, scale, &negative);
  if (!mag_res.ok()) {
    return mag_res.status();
  }

  const UInt128 mag = mag_res.value();
  if (negative) {
    if (mag > kMinInt64MagAsU128) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "bigint out of range");
    }
    if (mag == kMinInt64MagAsU128) {
      return std::numeric_limits<int64_t>::min();
    }
    return -static_cast<int64_t>(mag);
  }

  if (mag > kMaxInt64AsU128) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bigint out of range");
  }
  return static_cast<int64_t>(mag);
}

Result<double> NumericToFloat8(Int128 raw, uint8_t scale) {
  // Format exact fixed-point decimal into stack buffer and parse via
  // `std::from_chars` so every `NUMERIC(38, s)` rounds within 0.5 ULP to
  // IEEE-754 double with zero heap allocation.
  char buf[64];
  return ParseFloat8Text(FormatNumericToBuf(raw, scale, buf));
}

Result<int32_t> Float8ToInt4(double d) {
  if (std::isnan(d) || std::isinf(d)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "integer out of range");
  }

  // IEEE-754 double represents all int32_t values exactly (53-bit significand
  // > 32 bits), so comparing rounded values against double endpoints is exact.
  const double rounded = std::round(d);
  if (rounded < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
      rounded > static_cast<double>(std::numeric_limits<int32_t>::max())) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "integer out of range");
  }

  return static_cast<int32_t>(rounded);
}

Result<int64_t> Float8ToInt8(double d) {
  if (std::isnan(d) || std::isinf(d)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bigint out of range");
  }

  const double rounded = std::round(d);

  // Subtlety: INT64_MAX (2^63 - 1) is NOT exactly representable in IEEE-754
  // double and rounds UP to 2^63 (`std::ldexp(1.0, 63)`). Checking `< 2^63`
  // strictly guarantees every accepted double is <= 2^63 - 1024 <= INT64_MAX,
  // avoiding UB on cast while `-2^63` (`INT64_MIN`) is exact and inclusive.
  const double two_pow_63 = std::ldexp(1.0, 63);
  if (rounded < -two_pow_63 || rounded >= two_pow_63) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bigint out of range");
  }

  return static_cast<int64_t>(rounded);
}

Result<Int128> Float8ToNumericRaw(double d, LogicalType target) {
  if (std::isnan(d) || std::isinf(d)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "cannot convert NaN or Infinity to numeric");
  }

  target = NormalizeNumericType(target);
  if (!LogicalType::IsValidNumericSpec(target.precision, target.scale)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "invalid NUMERIC precision/scale specification");
  }

  if (std::abs(d) >= 1e39) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  char buf[128];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), d,
                                 std::chars_format::fixed, target.scale);
  if (ec != std::errc{}) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  return ParseNumericRaw(target, std::string_view(buf, ptr));
}

Result<bool> ParseBoolRaw(std::string_view text) {
  const std::string_view s = TrimAsciiWhitespace(text);
  if (EqualsIgnoreCaseAscii(s, "true") || EqualsIgnoreCaseAscii(s, "t") ||
      s == "1" || EqualsIgnoreCaseAscii(s, "yes") ||
      EqualsIgnoreCaseAscii(s, "y") || EqualsIgnoreCaseAscii(s, "on")) {
    return true;
  }
  if (EqualsIgnoreCaseAscii(s, "false") || EqualsIgnoreCaseAscii(s, "f") ||
      s == "0" || EqualsIgnoreCaseAscii(s, "no") ||
      EqualsIgnoreCaseAscii(s, "n") || EqualsIgnoreCaseAscii(s, "off")) {
    return false;
  }

  return Status::Error(
      SqlState::INVALID_TEXT_REPRESENTATION,
      "invalid input syntax for type boolean: \"" + std::string(text) + "\"");
}

Result<int32_t> ParseInt4Raw(std::string_view text) {
  return ParseIntegerText<int32_t>(text, "integer");
}

Result<int64_t> ParseInt8Raw(std::string_view text) {
  return ParseIntegerText<int64_t>(text, "bigint");
}

Result<double> ParseFloat8Raw(std::string_view text) {
  return ParseFloat8Text(text);
}

Result<Int128> ParseNumericRaw(LogicalType target, std::string_view raw) {
  target = NormalizeNumericType(target);
  if (!LogicalType::IsValidNumericSpec(target.precision, target.scale)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "invalid NUMERIC precision/scale specification");
  }

  std::string_view s = TrimAsciiWhitespace(raw);
  if (s.empty()) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type numeric: \"" + std::string(raw) + "\"");
  }

  bool negative = false;
  if (s.front() == '-') {
    negative = true;
    s.remove_prefix(1);
  } else if (s.front() == '+') {
    s.remove_prefix(1);
  }

  if (s.empty()) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type numeric: \"" + std::string(raw) + "\"");
  }

  const size_t dot_pos = s.find('.');
  std::string_view int_part =
      (dot_pos == std::string_view::npos) ? s : s.substr(0, dot_pos);
  std::string_view frac_part = (dot_pos == std::string_view::npos)
                                   ? std::string_view{}
                                   : s.substr(dot_pos + 1);

  if (int_part.empty() && frac_part.empty()) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type numeric: \"" + std::string(raw) + "\"");
  }

  // Validate syntax across ALL characters first (catching extra dots or letters
  // even when leading digits exceed target precision).
  for (char ch : int_part) {
    if (!IsAsciiDigit(ch)) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type numeric: \"" +
                               std::string(raw) + "\"");
    }
  }
  for (char ch : frac_part) {
    if (!IsAsciiDigit(ch)) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type numeric: \"" +
                               std::string(raw) + "\"");
    }
  }

  // Strip leading zeros so inputs like "0000...0001.25" never fail falsely.
  while (!int_part.empty() && int_part.front() == '0') {
    int_part.remove_prefix(1);
  }

  // Fast overflow guard: if the non-zero integer part already contains more
  // than `precision - scale` digits, `abs(value) >= 10^(p-s)` cannot fit.
  // Because `p - s <= 38`, this also guarantees subsequent UInt128 scaling
  // across at most 38 decimal digits never overflows 128-bit arithmetic.
  const size_t max_int_digits =
      static_cast<size_t>(target.precision - target.scale);
  if (int_part.size() > max_int_digits) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  UInt128 mag = 0;
  for (char ch : int_part) {
    mag = mag * UInt128{10} + static_cast<UInt128>(ch - '0');
  }
  for (uint8_t i = 0; i < target.scale; ++i) {
    const UInt128 digit = (i < frac_part.size())
                              ? static_cast<UInt128>(frac_part[i] - '0')
                              : UInt128{0};
    mag = mag * UInt128{10} + digit;
  }

  // Round half away from zero on the first truncated fractional digit.
  if (frac_part.size() > static_cast<size_t>(target.scale) &&
      frac_part[target.scale] >= '5') {
    mag += UInt128{1};
  }

  if (mag >= kPow10[target.precision]) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "numeric field overflow");
  }

  // Canonicalize signed zero (`-0.00`) to `0` so representations stay unique.
  const Int128 scaled = (negative && mag != 0) ? -static_cast<Int128>(mag)
                                               : static_cast<Int128>(mag);
  return scaled;
}

std::string_view FormatFloat8ToBuf(double d, char (&buf)[64]) noexcept {
  if (std::isnan(d)) {
    return "NaN";
  }
  if (std::isinf(d)) {
    return d > 0.0 ? "Infinity" : "-Infinity";
  }

  // std::to_chars with general format yields the shortest decimal string that
  // round-trips identically to the IEEE-754 bit pattern.
  auto [ptr, ec] =
      std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::general);
  if (ec == std::errc{}) {
    return std::string_view(buf, static_cast<size_t>(ptr - buf));
  }

  const int n = std::snprintf(buf, sizeof(buf), "%.17g", d);
  if (n > 0) {
    return std::string_view(buf,
                            std::min(static_cast<size_t>(n), sizeof(buf) - 1));
  }
  return "0";
}

std::string FormatFloat8Raw(double d) {
  char buf[64];
  return std::string(FormatFloat8ToBuf(d, buf));
}

std::string_view FormatNumericToBuf(Int128 raw, uint8_t scale,
                                    char (&buf)[64]) noexcept {
  const bool negative = (raw < 0);
  UInt128 mag = negative ? (UInt128{0} - static_cast<UInt128>(raw))
                         : static_cast<UInt128>(raw);

  // Extract base-10 digits into a stack scratch buffer in reverse order.
  char digits[48];
  size_t dpos = sizeof(digits);
  if (mag == 0) {
    digits[--dpos] = '0';
  } else {
    while (mag > 0) {
      const uint8_t digit = static_cast<uint8_t>(mag % UInt128{10});
      digits[--dpos] = static_cast<char>('0' + digit);
      mag /= UInt128{10};
    }
  }

  const size_t num_digits = sizeof(digits) - dpos;
  size_t out_pos = 0;
  if (negative) {
    buf[out_pos++] = '-';
  }

  if (scale == 0) {
    std::memcpy(buf + out_pos, digits + dpos, num_digits);
    out_pos += num_digits;
    return std::string_view(buf, out_pos);
  }

  // Clamp scale to `kMaxNumericPrecision` defensively so stack writes never
  // exceed `buf[64]` (max possible output: 1 sign + 39 digits + 1 dot = 41).
  const size_t clamped_scale =
      std::min<size_t>(scale, LogicalType::kMaxNumericPrecision);
  const size_t min_digits = clamped_scale + 1u;

  if (num_digits < min_digits) {
    // Pad leading zeros so at least `scale + 1` digits exist before placing
    // the decimal point (e.g. scaled 5 at scale 2 -> "0.05").
    const size_t pad_zeros = min_digits - num_digits;
    buf[out_pos++] = '0';
    buf[out_pos++] = '.';
    for (size_t z = 1; z < pad_zeros; ++z) {
      buf[out_pos++] = '0';
    }
    std::memcpy(buf + out_pos, digits + dpos, num_digits);
    out_pos += num_digits;
  } else {
    const size_t int_len = num_digits - clamped_scale;
    std::memcpy(buf + out_pos, digits + dpos, int_len);
    out_pos += int_len;
    buf[out_pos++] = '.';
    std::memcpy(buf + out_pos, digits + dpos + int_len, clamped_scale);
    out_pos += clamped_scale;
  }

  return std::string_view(buf, out_pos);
}

std::string FormatNumericRaw(Int128 raw, uint8_t scale) {
  char buf[64];
  return std::string(FormatNumericToBuf(raw, scale, buf));
}

}  // namespace scalar_cast

}  // namespace rocksql
