// =============================================================================
// common/value.cpp — Value PG Text Formatting, Parsing & Checked Casting
// =============================================================================

#include "common/value.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <system_error>

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Compile-Time Fixed-Point Powers of 10 & Epoch Constants
// -----------------------------------------------------------------------------

// Builds `10^0 .. 10^38` in unsigned 128-bit arithmetic. Because 2^127 - 1 ≈
// 1.7014e38, every value up to `10^38` itself fits inside both signed `Int128`
// and unsigned `UInt128`, permitting exact overflow comparisons `mag >= 10^p`
// for all valid precisions `1 <= p <= 38` without 128-bit overflow.
constexpr std::array<UInt128, 39> BuildPow10Table() noexcept {
  std::array<UInt128, 39> table{};
  table[0] = UInt128{1};
  for (size_t i = 1; i < table.size(); ++i) {
    table[i] = table[i - 1] * UInt128{10};
  }
  return table;
}

inline constexpr std::array<UInt128, 39> kPow10 = BuildPow10Table();
inline constexpr UInt128 kMaxUInt128 = ~UInt128{0};
inline constexpr UInt128 kMaxInt64AsU128 =
    static_cast<UInt128>(std::numeric_limits<int64_t>::max());
inline constexpr UInt128 kMinInt64MagAsU128 = kMaxInt64AsU128 + UInt128{1};

// PostgreSQL DATE/TIMESTAMP epoch is `2000-01-01 00:00:00`, which lies exactly
// 10957 days (30 years * 365 + 7 leap years: 1972..1996) after Unix epoch
// `1970-01-01`.
inline constexpr int64_t kPgUnixEpochDayOffset = 10957;
inline constexpr int64_t kUsecsPerSec = 1'000'000LL;
inline constexpr int64_t kSecsPerDay = 86'400LL;
inline constexpr int64_t kUsecsPerDay = kSecsPerDay * kUsecsPerSec;

// -----------------------------------------------------------------------------
// ASCII Character & String Utilities
// -----------------------------------------------------------------------------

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

// -----------------------------------------------------------------------------
// Howard Hinnant Civil Calendar Conversions (O(1), Proleptic Gregorian)
// -----------------------------------------------------------------------------
//
// Reference: Howard Hinnant, "chrono-Compatible Low-Level Date Algorithms"
// (`days_from_civil` and `civil_from_days` relative to Unix epoch `1970-01-01`).
// Shifting the civil year start to March 1 places leap day (Feb 29) at the end
// of the computational year so month lengths repeat linearly every 5 months via
// `(153 * mp + 2) / 5`, eliminating loops and lookup tables.

constexpr bool IsLeapYear(int64_t year) noexcept {
  return (year % 4 == 0) && ((year % 100 != 0) || (year % 400 == 0));
}

constexpr int DaysInMonth(int64_t year, int month) noexcept {
  switch (month) {
    case 1:
    case 3:
    case 5:
    case 7:
    case 8:
    case 10:
    case 12:
      return 31;
    case 4:
    case 6:
    case 9:
    case 11:
      return 30;
    case 2:
      return IsLeapYear(year) ? 29 : 28;
    default:
      return 0;
  }
}

// Returns days since Unix epoch `1970-01-01` for validated civil `(y, m, d)`.
constexpr int64_t UnixDaysFromCivil(int64_t y, unsigned m, unsigned d) noexcept {
  y -= (m <= 2) ? 1 : 0;
  const int64_t era = (y >= 0 ? y : y - 399) / 400;
  const unsigned yoe = static_cast<unsigned>(y - era * 400);
  const unsigned doy =
      (153u * (m + (m > 2u ? static_cast<unsigned>(-3) : 9u)) + 2u) / 5u + d -
      1u;
  const unsigned doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
  return era * 146097LL + static_cast<int64_t>(doe) - 719468LL;
}

struct CivilDate {
  int64_t year = 2000;
  unsigned month = 1;
  unsigned day = 1;
};

// Converts days since PostgreSQL epoch `2000-01-01` back into Gregorian Y-M-D.
constexpr CivilDate CivilFromPgDays(int64_t pg_days) noexcept {
  const int64_t unix_days = pg_days + kPgUnixEpochDayOffset;
  const int64_t z = unix_days + 719468LL;
  const int64_t era = (z >= 0 ? z : z - 146096LL) / 146097LL;
  const unsigned doe = static_cast<unsigned>(z - era * 146097LL);
  const unsigned yoe =
      (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
  int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
  const unsigned doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
  const unsigned mp = (5u * doy + 2u) / 153u;
  const unsigned d = doy - (153u * mp + 2u) / 5u + 1u;
  const unsigned m = mp + (mp < 10u ? 3u : static_cast<unsigned>(-9));
  y += (m <= 2u) ? 1 : 0;
  return CivilDate{y, m, d};
}

// Formats a PG date as ISO `YYYY-MM-DD` (4-digit zero-padded year for CE dates).
std::string FormatIsoDate(int64_t pg_days) {
  const CivilDate c = CivilFromPgDays(pg_days);
  char buf[32];
  if (c.year >= 0 && c.year <= 9999) {
    std::snprintf(buf, sizeof(buf), "%04lld-%02u-%02u",
                  static_cast<long long>(c.year), c.month, c.day);
  } else {
    std::snprintf(buf, sizeof(buf), "%lld-%02u-%02u",
                  static_cast<long long>(c.year), c.month, c.day);
  }
  return std::string(buf);
}

// Parses an exact-width non-negative ASCII digit slice (e.g. 4-digit year or
// 2-digit month/day/hour/minute/second).
bool ParseFixedDigits(std::string_view sv, int* out) noexcept {
  if (sv.empty()) {
    return false;
  }
  int acc = 0;
  for (char ch : sv) {
    if (!IsAsciiDigit(ch)) {
      return false;
    }
    acc = acc * 10 + (ch - '0');
  }
  *out = acc;
  return true;
}

// Validates and parses a strict 10-character ISO `YYYY-MM-DD` date prefix into
// days relative to PostgreSQL epoch `2000-01-01`.
Result<int32_t> ParseIsoDateSlice(std::string_view date_sv,
                                  std::string_view raw_input,
                                  std::string_view type_name) {
  if (date_sv.size() != 10 || date_sv[4] != '-' || date_sv[7] != '-') {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type " + std::string(type_name) + ": \"" +
            std::string(raw_input) + "\"");
  }

  int year = 0;
  int month = 0;
  int day = 0;
  if (!ParseFixedDigits(date_sv.substr(0, 4), &year) ||
      !ParseFixedDigits(date_sv.substr(5, 2), &month) ||
      !ParseFixedDigits(date_sv.substr(8, 2), &day)) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type " + std::string(type_name) + ": \"" +
            std::string(raw_input) + "\"");
  }

  // Require valid ISO CE years `0001..9999` and exact leap-year calendar day.
  if (year < 1 || year > 9999 || month < 1 || month > 12 || day < 1 ||
      day > DaysInMonth(year, month)) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "date/time field value out of range: \"" + std::string(raw_input) +
            "\"");
  }

  const int64_t pg_days =
      UnixDaysFromCivil(year, static_cast<unsigned>(month),
                        static_cast<unsigned>(day)) -
      kPgUnixEpochDayOffset;
  return static_cast<int32_t>(pg_days);
}

// -----------------------------------------------------------------------------
// Integer, Float8, Numeric & Temporal Text Parsers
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

// Normalizes unparameterized `LogicalType{TypeId::NUMERIC}` (precision == 0)
// to the default `NUMERIC(18, 6)` specification.
constexpr LogicalType NormalizeNumericType(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

// Formats an unsigned 128-bit integer magnitude into base-10 ASCII digits.
std::string UInt128ToDecimalString(UInt128 mag) {
  if (mag == 0) {
    return "0";
  }
  char buf[48];
  size_t pos = sizeof(buf);
  while (mag > 0) {
    const uint8_t digit = static_cast<uint8_t>(mag % UInt128{10});
    buf[--pos] = static_cast<char>('0' + digit);
    mag /= UInt128{10};
  }
  return std::string(buf + pos, sizeof(buf) - pos);
}

// Parses a decimal literal into fixed-point `Int128` scaled by `10^type.scale`:
//   - Accepts optional leading whitespace and optional '+' / '-'.
//   - Accepts `123`, `-0.50`, `.5`, `10.`, checking all characters before range
//     bounds so invalid digits report `22P02` rather than `22003`.
//   - Pads missing fractional digits with trailing zeros up to `scale`, and
//     rounds half away from zero when input provides more than `scale` digits.
//   - Enforces `abs(scaled) < 10^precision` (`22003` on overflow).
Result<Value> ParseNumericText(LogicalType target, std::string_view raw) {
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
  return Value::MakeNumeric(scaled, target.precision, target.scale);
}

// Parses strict ISO `YYYY-MM-DD` DATE text -> PG days since `2000-01-01`.
Result<Value> ParseDateText(std::string_view raw) {
  const std::string_view s = TrimAsciiWhitespace(raw);
  auto days = ParseIsoDateSlice(s, raw, "date");
  if (!days.ok()) {
    return days.status();
  }
  return Value::MakeDate(days.value());
}

// Parses ISO `YYYY-MM-DD` or `YYYY-MM-DD[ |T]HH:MM:SS[.f...]` TIMESTAMP text
// into microseconds since PostgreSQL epoch `2000-01-01 00:00:00`.
Result<Value> ParseTimestampText(std::string_view raw) {
  const std::string_view s = TrimAsciiWhitespace(raw);
  if (s.size() < 10) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type timestamp: \"" + std::string(raw) +
            "\"");
  }

  auto pg_days = ParseIsoDateSlice(s.substr(0, 10), raw, "timestamp");
  if (!pg_days.ok()) {
    return pg_days.status();
  }

  if (s.size() == 10) {
    return Value::MakeTimestamp(static_cast<int64_t>(pg_days.value()) *
                                kUsecsPerDay);
  }

  // Time portion must begin with ' ', 'T', or 't' followed by `HH:MM:SS`.
  const char sep = s[10];
  if (s.size() < 19 || (sep != ' ' && sep != 'T' && sep != 't') ||
      s[13] != ':' || s[16] != ':') {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type timestamp: \"" + std::string(raw) +
            "\"");
  }

  int hh = 0;
  int mm = 0;
  int ss = 0;
  if (!ParseFixedDigits(s.substr(11, 2), &hh) ||
      !ParseFixedDigits(s.substr(14, 2), &mm) ||
      !ParseFixedDigits(s.substr(17, 2), &ss)) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type timestamp: \"" + std::string(raw) +
            "\"");
  }

  if (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "date/time field value out of range: \"" + std::string(raw) + "\"");
  }

  int64_t frac_usec = 0;
  if (s.size() > 19) {
    if (s[19] != '.' || s.size() == 20) {
      return Status::Error(
          SqlState::INVALID_DATETIME_FORMAT,
          "invalid input syntax for type timestamp: \"" + std::string(raw) +
              "\"");
    }

    const std::string_view frac = s.substr(20);
    int64_t weight = 100'000LL;
    for (char ch : frac) {
      if (!IsAsciiDigit(ch)) {
        return Status::Error(
            SqlState::INVALID_DATETIME_FORMAT,
            "invalid input syntax for type timestamp: \"" + std::string(raw) +
                "\"");
      }
      // Pad shorter fractional strings on the right and truncate beyond 6
      // microsecond digits.
      if (weight > 0) {
        frac_usec += static_cast<int64_t>(ch - '0') * weight;
        weight /= 10;
      }
    }
  }

  const int64_t time_usecs =
      (static_cast<int64_t>(hh) * 3600LL + static_cast<int64_t>(mm) * 60LL +
       static_cast<int64_t>(ss)) *
          kUsecsPerSec +
      frac_usec;
  const int64_t pg_usecs =
      static_cast<int64_t>(pg_days.value()) * kUsecsPerDay + time_usecs;
  return Value::MakeTimestamp(pg_usecs);
}

// Rescales an exact fixed-point `Int128` from `src_scale` to `target`,
// rounding half away from zero when decreasing scale and verifying `22003`.
Result<Value> RescaleNumeric(Int128 scaled, uint8_t src_scale,
                             LogicalType target) {
  target = NormalizeNumericType(target);
  if (!LogicalType::IsValidNumericSpec(target.precision, target.scale)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "invalid NUMERIC precision/scale specification");
  }

  const bool negative = (scaled < 0);
  // Compute two's-complement magnitude in unsigned 128-bit arithmetic to avoid
  // UB on extreme signed values.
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

  const Int128 out = (negative && mag != 0) ? -static_cast<Int128>(mag)
                                            : static_cast<Int128>(mag);
  return Value::MakeNumeric(out, target.precision, target.scale);
}

// Rounds a fixed-point `NUMERIC` value to scale 0 (half away from zero) and
// converts it to a checked 32-bit or 64-bit signed integer.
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

// Euclidean (floor) division for splitting signed `pg_usecs` into `(pg_days,
// time_of_day_usecs)` so pre-2000 timestamps such as `1999-12-31 23:59:59.25`
// map to `pg_days = -1` and non-negative `time_usecs` in `[0, kUsecsPerDay)`.
constexpr std::pair<int64_t, int64_t> FloorDivTimestamp(
    int64_t pg_usecs) noexcept {
  int64_t days = pg_usecs / kUsecsPerDay;
  int64_t rem = pg_usecs % kUsecsPerDay;
  if (rem < 0) {
    rem += kUsecsPerDay;
    days -= 1;
  }
  return {days, rem};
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

    case TypeId::NUMERIC: {
      const Int128 raw = GetNumeric();
      const bool negative = (raw < 0);
      const UInt128 mag = negative ? (UInt128{0} - static_cast<UInt128>(raw))
                                   : static_cast<UInt128>(raw);
      std::string digits = UInt128ToDecimalString(mag);

      if (type_.scale == 0) {
        return negative ? ("-" + digits) : digits;
      }

      // Pad leading zeros so at least `scale + 1` digits exist before placing
      // the decimal point (e.g. scaled 5 at scale 2 -> "005" -> "0.05").
      const size_t min_digits = static_cast<size_t>(type_.scale) + 1u;
      if (digits.size() < min_digits) {
        digits.insert(0, min_digits - digits.size(), '0');
      }
      const size_t split = digits.size() - static_cast<size_t>(type_.scale);
      std::string out;
      out.reserve((negative ? 1u : 0u) + digits.size() + 1u);
      if (negative) {
        out.push_back('-');
      }
      out.append(digits, 0, split);
      out.push_back('.');
      out.append(digits, split, static_cast<size_t>(type_.scale));
      return out;
    }

    case TypeId::DATE:
      return FormatIsoDate(static_cast<int64_t>(GetDate()));

    case TypeId::TIMESTAMP: {
      const auto [pg_days, rem_usecs] = FloorDivTimestamp(GetTimestamp());
      const int64_t total_secs = rem_usecs / kUsecsPerSec;
      const int64_t usec = rem_usecs % kUsecsPerSec;
      const int hh = static_cast<int>(total_secs / 3600LL);
      const int mm = static_cast<int>((total_secs % 3600LL) / 60LL);
      const int ss = static_cast<int>(total_secs % 60LL);

      std::string out = FormatIsoDate(pg_days);
      char time_buf[16];
      std::snprintf(time_buf, sizeof(time_buf), " %02d:%02d:%02d", hh, mm, ss);
      out.append(time_buf);

      if (usec > 0) {
        char frac_buf[8];
        std::snprintf(frac_buf, sizeof(frac_buf), ".%06lld",
                      static_cast<long long>(usec));
        std::string_view frac_sv(frac_buf, 7);
        while (frac_sv.size() > 2 && frac_sv.back() == '0') {
          frac_sv.remove_suffix(1);
        }
        out.append(frac_sv);
      }
      return out;
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return "NULL";
  }

  return "NULL";
}

Result<Value> Value::ParseFromText(LogicalType type, std::string_view text) {
  switch (type.id) {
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

    case TypeId::NUMERIC:
      return ParseNumericText(type, text);

    case TypeId::DATE:
      return ParseDateText(text);

    case TypeId::TIMESTAMP:
      return ParseTimestampText(text);

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "cannot parse text literal into " + type.Name());
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Unknown TypeId in ParseFromText");
}

Result<Value> Value::CastTo(LogicalType target) const {
  if (target.id == TypeId::INVALID) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Cannot cast to INVALID type");
  }

  if (target.id == TypeId::NUMERIC) {
    target = NormalizeNumericType(target);
  }

  if (IsNull()) {
    return Value::Null(target);
  }

  if (target.id == TypeId::SQL_NULL) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "Cannot cast non-null value to untyped NULL");
  }

  if (type_ == target) {
    return *this;
  }

  if (type_.id == TypeId::NUMERIC && target.id == TypeId::NUMERIC) {
    return RescaleNumeric(GetNumeric(), type_.scale, target);
  }

  if (target.id == TypeId::TEXT) {
    return Value::MakeText(ToPgText());
  }

  if (type_.id == TypeId::TEXT) {
    return ParseFromText(target, GetText());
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
      if (target.id == TypeId::NUMERIC) {
        return RescaleNumeric(static_cast<Int128>(v), /*src_scale=*/0, target);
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
      if (target.id == TypeId::NUMERIC) {
        return RescaleNumeric(static_cast<Int128>(v), /*src_scale=*/0, target);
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
      if (target.id == TypeId::NUMERIC) {
        if (std::isnan(d) || std::isinf(d)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "cannot convert NaN or Infinity to numeric");
        }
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
        return ParseNumericText(target, std::string_view(buf, ptr));
      }
      break;
    }

    case TypeId::NUMERIC: {
      const Int128 raw = GetNumeric();
      if (target.id == TypeId::INT4) {
        bool negative = false;
        auto mag_res =
            RoundNumericToIntegerMagnitude(raw, type_.scale, &negative);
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
            return Value::MakeInt4(std::numeric_limits<int32_t>::min());
          }
          return Value::MakeInt4(-static_cast<int32_t>(mag));
        }
        if (mag > kMaxI32) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(static_cast<int32_t>(mag));
      }
      if (target.id == TypeId::INT8) {
        bool negative = false;
        auto mag_res =
            RoundNumericToIntegerMagnitude(raw, type_.scale, &negative);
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
            return Value::MakeInt8(std::numeric_limits<int64_t>::min());
          }
          return Value::MakeInt8(-static_cast<int64_t>(mag));
        }
        if (mag > kMaxInt64AsU128) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        return Value::MakeInt8(static_cast<int64_t>(mag));
      }
      if (target.id == TypeId::FLOAT8) {
        // Parse the exact decimal text through `std::from_chars` so every
        // `NUMERIC(38, s)` rounds within 0.5 ULP to IEEE-754 double.
        auto f = ParseFloat8Text(ToPgText());
        if (!f.ok()) {
          return f.status();
        }
        return Value::MakeFloat8(f.value());
      }
      break;
    }

    case TypeId::DATE: {
      if (target.id == TypeId::TIMESTAMP) {
        int64_t usecs = 0;
        if (__builtin_mul_overflow(static_cast<int64_t>(GetDate()),
                                   kUsecsPerDay, &usecs)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "timestamp out of range");
        }
        return Value::MakeTimestamp(usecs);
      }
      break;
    }

    case TypeId::TIMESTAMP: {
      if (target.id == TypeId::DATE) {
        const auto [pg_days, rem_usecs] = FloorDivTimestamp(GetTimestamp());
        (void)rem_usecs;
        if (pg_days < std::numeric_limits<int32_t>::min() ||
            pg_days > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "date out of range");
        }
        return Value::MakeDate(static_cast<int32_t>(pg_days));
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
