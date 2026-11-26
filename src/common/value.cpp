// =============================================================================
// common/value.cpp — Value PG Text Formatting, Parsing & Checked Casting
// =============================================================================

#include "common/value.hpp"

#include <charconv>
#include <cmath>
#include <limits>
#include <system_error>

namespace rocksql {
namespace {

constexpr bool IsAsciiWhitespace(char ch) noexcept {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' ||
         ch == '\v';
}

constexpr bool IsAsciiDigit(char ch) noexcept {
  return ch >= '0' && ch <= '9';
}

constexpr char ToLowerAscii(char ch) noexcept {
  return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

std::string_view TrimAsciiWhitespace(std::string_view sv) noexcept {
  while (!sv.empty() && IsAsciiWhitespace(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && IsAsciiWhitespace(sv.back())) {
    sv.remove_suffix(1);
  }
  return sv;
}

bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (ToLowerAscii(a[i]) != ToLowerAscii(b[i])) {
      return false;
    }
  }
  return true;
}

// Parses a signed integer literal using PostgreSQL syntax rules:
//   - Optional surrounding whitespace is ignored.
//   - Optional leading '+' or '-' is accepted (unlike raw std::from_chars,
//     which rejects '+').
//   - Every character after the optional sign must be an ASCII digit; trailing
//     garbage (even after overflowing digits like "999999999999abc") yields
//     22P02 INVALID_TEXT_REPRESENTATION rather than 22003 NUMERIC_OUT_OF_RANGE.
template <typename IntT>
Result<IntT> ParseIntegerText(std::string_view raw, std::string_view type_name) {
  std::string_view s = TrimAsciiWhitespace(raw);
  if (s.empty()) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type " + std::string(type_name) + ": \"" +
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
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type " + std::string(type_name) + ": \"" +
            std::string(raw) + "\"");
  }

  for (char ch : digits) {
    if (!IsAsciiDigit(ch)) {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type " + std::string(type_name) + ": \"" +
              std::string(raw) + "\"");
    }
  }

  IntT value = 0;
  const char* begin = parse_slice.data();
  const char* end = begin + parse_slice.size();
  auto [ptr, ec] = std::from_chars(begin, end, value);

  if (ec == std::errc::result_out_of_range) {
    return Status::Error(
        SqlState::NUMERIC_OUT_OF_RANGE,
        "value \"" + std::string(s) + "\" is out of range for type " +
            std::string(type_name));
  }
  if (ec != std::errc{} || ptr != end) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type " + std::string(type_name) + ": \"" +
            std::string(raw) + "\"");
  }

  return value;
}

Result<double> ParseFloat8Text(std::string_view raw) {
  std::string_view s = TrimAsciiWhitespace(raw);
  if (s.empty()) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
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
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type double precision: \"" +
            std::string(raw) + "\"");
  }
  if (ec == std::errc::result_out_of_range) {
    return Status::Error(
        SqlState::NUMERIC_OUT_OF_RANGE,
        "\"" + std::string(s) + "\" is out of range for type double precision");
  }
  if (ec != std::errc{}) {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type double precision: \"" +
            std::string(raw) + "\"");
  }

  return value;
}

}  // namespace

std::string Value::ToPgText() const {
  if (IsNull()) {
    return "NULL";
  }

  switch (type_.id) {
    case TypeId::BOOLEAN:
      // PostgreSQL wire text format encodes booleans as "t" and "f".
      return GetBool() ? "t" : "f";

    case TypeId::INT4:
      return std::to_string(GetInt4());

    case TypeId::INT8:
      return std::to_string(GetInt8());

    case TypeId::FLOAT8: {
      double d = GetFloat8();
      if (std::isnan(d)) {
        return "NaN";
      }
      if (std::isinf(d)) {
        return d > 0.0 ? "Infinity" : "-Infinity";
      }
      // std::to_chars with general format yields the shortest decimal string
      // that round-trips identically to the IEEE-754 bit pattern.
      char buf[64];
      auto [ptr, ec] =
          std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::general);
      if (ec == std::errc{}) {
        return std::string(buf, ptr);
      }
      return std::to_string(d);
    }

    case TypeId::TEXT:
      return GetText();

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return "NULL";
  }

  return "NULL";
}

Result<Value> Value::ParseFromText(TypeId type_id, std::string_view text) {
  switch (type_id) {
    case TypeId::BOOLEAN: {
      std::string_view s = TrimAsciiWhitespace(text);
      if (EqualsIgnoreCaseAscii(s, "true") || EqualsIgnoreCaseAscii(s, "t") ||
          s == "1" || EqualsIgnoreCaseAscii(s, "yes") ||
          EqualsIgnoreCaseAscii(s, "y") || EqualsIgnoreCaseAscii(s, "on")) {
        return Value::MakeBool(true);
      }
      if (EqualsIgnoreCaseAscii(s, "false") || EqualsIgnoreCaseAscii(s, "f") ||
          s == "0" || EqualsIgnoreCaseAscii(s, "no") ||
          EqualsIgnoreCaseAscii(s, "n") || EqualsIgnoreCaseAscii(s, "off")) {
        return Value::MakeBool(false);
      }
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type boolean: \"" + std::string(text) +
              "\"");
    }

    case TypeId::INT4: {
      auto parsed = ParseIntegerText<int32_t>(text, "integer");
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeInt4(parsed.value());
    }

    case TypeId::INT8: {
      auto parsed = ParseIntegerText<int64_t>(text, "bigint");
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeInt8(parsed.value());
    }

    case TypeId::FLOAT8: {
      auto parsed = ParseFloat8Text(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeFloat8(parsed.value());
    }

    case TypeId::TEXT:
      // TEXT accepts arbitrary bytes verbatim without trimming whitespace.
      return Value::MakeText(std::string(text));

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "cannot parse text literal into " + LogicalType{type_id}.Name());
  }

  return Status::Error(SqlState::INTERNAL_ERROR, "Unknown TypeId in ParseFromText");
}

Result<Value> Value::CastTo(LogicalType target) const {
  if (target.id == TypeId::INVALID) {
    return Status::Error(SqlState::INTERNAL_ERROR, "Cannot cast to INVALID type");
  }

  if (IsNull()) {
    return Value::Null(target.id);
  }

  if (target.id == TypeId::SQL_NULL) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "Cannot cast non-null value to untyped NULL");
  }

  if (type_.id == target.id) {
    return *this;
  }

  if (target.id == TypeId::TEXT) {
    return Value::MakeText(ToPgText());
  }

  if (type_.id == TypeId::TEXT) {
    return ParseFromText(target.id, GetText());
  }

  switch (type_.id) {
    case TypeId::BOOLEAN: {
      bool b = GetBool();
      if (target.id == TypeId::INT4) {
        return Value::MakeInt4(b ? 1 : 0);
      }
      if (target.id == TypeId::INT8) {
        return Value::MakeInt8(b ? 1 : 0);
      }
      break;
    }

    case TypeId::INT4: {
      int32_t v = GetInt4();
      if (target.id == TypeId::INT8) {
        return Value::MakeInt8(static_cast<int64_t>(v));
      }
      if (target.id == TypeId::FLOAT8) {
        return Value::MakeFloat8(static_cast<double>(v));
      }
      if (target.id == TypeId::BOOLEAN) {
        return Value::MakeBool(v != 0);
      }
      break;
    }

    case TypeId::INT8: {
      int64_t v = GetInt8();
      if (target.id == TypeId::INT4) {
        if (v < std::numeric_limits<int32_t>::min() ||
            v > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(static_cast<int32_t>(v));
      }
      if (target.id == TypeId::FLOAT8) {
        return Value::MakeFloat8(static_cast<double>(v));
      }
      if (target.id == TypeId::BOOLEAN) {
        return Value::MakeBool(v != 0);
      }
      break;
    }

    case TypeId::FLOAT8: {
      double d = GetFloat8();
      if (target.id == TypeId::INT4) {
        if (std::isnan(d) || std::isinf(d)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        // IEEE-754 double represents all int32_t values exactly (53-bit
        // significand > 32 bits), so comparing rounded values against the
        // exact double endpoints is lossless.
        double rounded = std::round(d);
        if (rounded < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
            rounded > static_cast<double>(std::numeric_limits<int32_t>::max())) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(static_cast<int32_t>(rounded));
      }
      if (target.id == TypeId::INT8) {
        if (std::isnan(d) || std::isinf(d)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        double rounded = std::round(d);
        // Subtlety: INT64_MAX (2^63 - 1) is NOT exactly representable in
        // IEEE-754 double and rounds UP to 2^63 (`std::ldexp(1.0, 63)`).
        // Checking `< 2^63` strictly ensures every accepted double is
        // <= 2^63 - 1024 <= INT64_MAX, preventing undefined behavior on cast,
        // while `-2^63` (`INT64_MIN`) is exact and inclusive.
        const double two_pow_63 = std::ldexp(1.0, 63);
        if (rounded < -two_pow_63 || rounded >= two_pow_63) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        return Value::MakeInt8(static_cast<int64_t>(rounded));
      }
      break;
    }

    case TypeId::TEXT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      break;
  }

  return Status::Error(
      SqlState::FEATURE_NOT_SUPPORTED,
      "cannot cast type " + type_.Name() + " to " + target.Name());
}

}  // namespace rocksql
