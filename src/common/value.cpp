// =============================================================================
// common/value.cpp — Value PG Text Formatting, Parsing & Checked Casting
// =============================================================================

#include "common/value.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <system_error>

#include "common/jsonb_utils.hpp"
#include "common/timezone.hpp"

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
LogicalType NormalizeNumericType(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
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

// Formats a PG timestamp (without timezone offset) as
// `YYYY-MM-DD HH:MM:SS[.ffffff]` with trailing fractional zeros trimmed.
std::string FormatLocalTimestamp(int64_t pg_usecs) {
  const auto [pg_days, rem_usecs] = FloorDivTimestamp(pg_usecs);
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

// -----------------------------------------------------------------------------
// PostgreSQL `INTERVAL` Formatting & Parsing
// -----------------------------------------------------------------------------

std::string FormatPgInterval(const PgInterval& iv) {
  std::string out;

  const int32_t years = iv.months / 12;
  const int32_t mons = iv.months % 12;

  auto append_sep = [&]() {
    if (!out.empty()) {
      out.push_back(' ');
    }
  };

  if (years != 0) {
    append_sep();
    out.append(std::to_string(years));
    out.append((years == 1 || years == -1) ? " year" : " years");
  }
  if (mons != 0) {
    append_sep();
    out.append(std::to_string(mons));
    out.append((mons == 1 || mons == -1) ? " mon" : " mons");
  }
  if (iv.days != 0) {
    append_sep();
    out.append(std::to_string(iv.days));
    out.append((iv.days == 1 || iv.days == -1) ? " day" : " days");
  }

  if (iv.usecs != 0 || out.empty()) {
    append_sep();
    const bool neg = (iv.usecs < 0);
    // Use unsigned 64-bit magnitude to avoid UB on `INT64_MIN`.
    const uint64_t mag =
        neg ? (uint64_t{0} - static_cast<uint64_t>(iv.usecs))
            : static_cast<uint64_t>(iv.usecs);
    const uint64_t total_secs = mag / static_cast<uint64_t>(kUsecsPerSec);
    const uint64_t frac_usec = mag % static_cast<uint64_t>(kUsecsPerSec);
    const uint64_t hh = total_secs / 3600ULL;
    const uint64_t mm = (total_secs % 3600ULL) / 60ULL;
    const uint64_t ss = total_secs % 60ULL;

    if (neg) {
      out.push_back('-');
    }
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%02llu:%02llu:%02llu",
                  static_cast<unsigned long long>(hh),
                  static_cast<unsigned long long>(mm),
                  static_cast<unsigned long long>(ss));
    out.append(buf);

    if (frac_usec != 0) {
      char fbuf[8];
      std::snprintf(fbuf, sizeof(fbuf), ".%06llu",
                    static_cast<unsigned long long>(frac_usec));
      std::string_view fsv(fbuf, 7);
      while (fsv.size() > 2 && fsv.back() == '0') {
        fsv.remove_suffix(1);
      }
      out.append(fsv);
    }
  }

  return out;
}

// Parses a signed `[+|-]HH:MM[:SS[.ffffff]]` time component into microseconds.
bool ParseHmsUsecs(std::string_view tok, int64_t* out_usecs) noexcept {
  if (tok.empty()) {
    return false;
  }
  bool neg = false;
  if (tok.front() == '-') {
    neg = true;
    tok.remove_prefix(1);
  } else if (tok.front() == '+') {
    tok.remove_prefix(1);
  }

  const size_t c1 = tok.find(':');
  if (c1 == std::string_view::npos || c1 == 0) {
    return false;
  }

  int64_t hh = 0;
  auto [p1, ec1] = std::from_chars(tok.data(), tok.data() + c1, hh);
  if (ec1 != std::errc{} || p1 != tok.data() + c1 || hh < 0) {
    return false;
  }

  std::string_view rest = tok.substr(c1 + 1);
  const size_t c2 = rest.find(':');
  std::string_view mm_sv =
      (c2 == std::string_view::npos) ? rest : rest.substr(0, c2);
  if (mm_sv.empty() || mm_sv.size() > 2) {
    return false;
  }
  int64_t mm = 0;
  auto [p2, ec2] = std::from_chars(mm_sv.data(), mm_sv.data() + mm_sv.size(), mm);
  if (ec2 != std::errc{} || p2 != mm_sv.data() + mm_sv.size() || mm < 0 ||
      mm > 59) {
    return false;
  }

  int64_t ss = 0;
  int64_t frac_usec = 0;
  if (c2 != std::string_view::npos) {
    std::string_view ss_part = rest.substr(c2 + 1);
    const size_t dot = ss_part.find('.');
    std::string_view ss_int =
        (dot == std::string_view::npos) ? ss_part : ss_part.substr(0, dot);
    if (ss_int.empty() || ss_int.size() > 2) {
      return false;
    }
    auto [p3, ec3] =
        std::from_chars(ss_int.data(), ss_int.data() + ss_int.size(), ss);
    if (ec3 != std::errc{} || p3 != ss_int.data() + ss_int.size() || ss < 0 ||
        ss > 59) {
      return false;
    }
    if (dot != std::string_view::npos) {
      std::string_view frac = ss_part.substr(dot + 1);
      if (frac.empty()) {
        return false;
      }
      int64_t weight = 100'000LL;
      for (char ch : frac) {
        if (!IsAsciiDigit(ch)) {
          return false;
        }
        if (weight > 0) {
          frac_usec += static_cast<int64_t>(ch - '0') * weight;
          weight /= 10;
        }
      }
    }
  }

  int64_t total_secs = 0;
  if (__builtin_mul_overflow(hh, 3600LL, &total_secs) ||
      __builtin_add_overflow(total_secs, mm * 60LL + ss, &total_secs)) {
    return false;
  }
  int64_t total_us = 0;
  if (__builtin_mul_overflow(total_secs, kUsecsPerSec, &total_us) ||
      __builtin_add_overflow(total_us, frac_usec, &total_us)) {
    return false;
  }

  *out_usecs = neg ? -total_us : total_us;
  return true;
}

// Bounds-checked double -> int64_t rounding and checked int64_t accumulation
// helpers protecting `INTERVAL` parsers against `std::llround` domain UB and
// signed 64-bit overflow.
bool CheckedRoundDoubleToInt64(double val, int64_t* out) noexcept {
  constexpr double kSafeMax = 9.223372036854774e18;
  if (!std::isfinite(val) || val < -kSafeMax || val > kSafeMax) {
    return false;
  }
  *out = static_cast<int64_t>(std::llround(val));
  return true;
}

bool CheckedTruncDoubleToInt64(double val, int64_t* out) noexcept {
  constexpr double kSafeMax = 9.223372036854774e18;
  if (!std::isfinite(val) || val < -kSafeMax || val > kSafeMax) {
    return false;
  }
  *out = static_cast<int64_t>(std::trunc(val));
  return true;
}

bool CheckedAddScaledDouble(int64_t* acc, double val, double scale) noexcept {
  int64_t delta = 0;
  if (!CheckedRoundDoubleToInt64(val * scale, &delta)) {
    return false;
  }
  return !__builtin_add_overflow(*acc, delta, acc);
}

bool CheckedAddWholeAndFrac(int64_t* whole_acc, int64_t* frac_acc, double val,
                            double frac_scale) noexcept {
  int64_t whole = 0;
  if (!CheckedTruncDoubleToInt64(val, &whole)) {
    return false;
  }
  if (__builtin_add_overflow(*whole_acc, whole, whole_acc)) {
    return false;
  }
  const double frac = val - std::trunc(val);
  return CheckedAddScaledDouble(frac_acc, frac, frac_scale);
}

bool CheckedNegateI64(int64_t* v) noexcept {
  return !__builtin_sub_overflow(int64_t{0}, *v, v);
}

// Parses ISO-8601 duration strings (`P[n]Y[n]M[n]W[n]D[T[n]H[n]M[n]S]`).
Result<Value> ParseIso8601Interval(std::string_view raw, std::string_view s) {
  bool global_neg = false;
  if (!s.empty() && s.front() == '-') {
    global_neg = true;
    s.remove_prefix(1);
  }
  if (s.empty() || (s.front() != 'P' && s.front() != 'p')) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type interval: \"" +
                             std::string(raw) + "\"");
  }
  s.remove_prefix(1);
  if (s.empty()) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type interval: \"" +
                             std::string(raw) + "\"");
  }

  int64_t months = 0;
  int64_t days = 0;
  int64_t usecs = 0;
  bool in_time = false;
  bool parsed_any = false;
  size_t pos = 0;

  while (pos < s.size()) {
    if (s[pos] == 'T' || s[pos] == 't') {
      if (in_time) {
        return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                             "invalid input syntax for type interval: \"" +
                                 std::string(raw) + "\"");
      }
      in_time = true;
      ++pos;
      continue;
    }

    const size_t num_start = pos;
    if (s[pos] == '+' || s[pos] == '-') {
      ++pos;
    }
    bool seen_digit = false;
    bool seen_dot = false;
    while (pos < s.size() && (IsAsciiDigit(s[pos]) || s[pos] == '.')) {
      if (s[pos] == '.') {
        if (seen_dot) {
          break;
        }
        seen_dot = true;
      } else {
        seen_digit = true;
      }
      ++pos;
    }
    if (!seen_digit || pos >= s.size()) {
      return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                           "invalid input syntax for type interval: \"" +
                               std::string(raw) + "\"");
    }

    double val = 0.0;
    std::string_view nsv = s.substr(num_start, pos - num_start);
    if (!nsv.empty() && nsv.front() == '+') {
      nsv.remove_prefix(1);
    }
    auto [ptr, ec] = std::from_chars(nsv.data(), nsv.data() + nsv.size(), val);
    if (ec != std::errc{} || ptr != nsv.data() + nsv.size() ||
        !std::isfinite(val)) {
      return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                           "invalid input syntax for type interval: \"" +
                               std::string(raw) + "\"");
    }

    const char unit = ToLowerAscii(s[pos++]);
    parsed_any = true;
    bool ok_arith = true;
    if (!in_time) {
      if (unit == 'y') {
        ok_arith = CheckedAddScaledDouble(&months, val, 12.0);
      } else if (unit == 'm') {
        ok_arith = CheckedAddWholeAndFrac(&months, &days, val, 30.0);
      } else if (unit == 'w') {
        ok_arith = CheckedAddWholeAndFrac(&days, &usecs, val * 7.0,
                                          static_cast<double>(kUsecsPerDay));
      } else if (unit == 'd') {
        ok_arith = CheckedAddWholeAndFrac(&days, &usecs, val,
                                          static_cast<double>(kUsecsPerDay));
      } else {
        return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                             "invalid input syntax for type interval: \"" +
                                 std::string(raw) + "\"");
      }
    } else {
      if (unit == 'h') {
        ok_arith = CheckedAddScaledDouble(
            &usecs, val, 3600.0 * static_cast<double>(kUsecsPerSec));
      } else if (unit == 'm') {
        ok_arith = CheckedAddScaledDouble(
            &usecs, val, 60.0 * static_cast<double>(kUsecsPerSec));
      } else if (unit == 's') {
        ok_arith = CheckedAddScaledDouble(&usecs, val,
                                          static_cast<double>(kUsecsPerSec));
      } else {
        return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                             "invalid input syntax for type interval: \"" +
                                 std::string(raw) + "\"");
      }
    }
    if (!ok_arith) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "interval out of range");
    }
  }

  if (!parsed_any) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type interval: \"" +
                             std::string(raw) + "\"");
  }

  if (global_neg) {
    if (!CheckedNegateI64(&months) || !CheckedNegateI64(&days) ||
        !CheckedNegateI64(&usecs)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "interval out of range");
    }
  }

  if (months < std::numeric_limits<int32_t>::min() ||
      months > std::numeric_limits<int32_t>::max() ||
      days < std::numeric_limits<int32_t>::min() ||
      days > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }

  return Value::MakeInterval(
      PgInterval{static_cast<int32_t>(months), static_cast<int32_t>(days),
                 usecs});
}

// Parses PostgreSQL `INTERVAL` text literals (both PostgreSQL human format
// `'1 year 2 mons 3 days 04:05:06.5'`, `'1d 2h'`, `'-01:30:00'`, `'500 ms'`,
// `'2 weeks'`, `'10 seconds ago'`, and ISO-8601 `'P1Y2M3DT4H5M6S'`).
Result<Value> ParseIntervalText(std::string_view raw) {
  const std::string_view s = TrimAsciiWhitespace(raw);
  if (s.empty()) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type interval: \"" +
                             std::string(raw) + "\"");
  }

  if (s.front() == 'P' || s.front() == 'p' ||
      (s.size() >= 2 && s[0] == '-' && (s[1] == 'P' || s[1] == 'p'))) {
    return ParseIso8601Interval(raw, s);
  }

  // Split whitespace-separated tokens, also allowing glued `<num><unit>` tokens
  // like `1d`, `2h`, `30m`, `500ms`.
  std::vector<std::string_view> tokens;
  size_t pos = 0;
  while (pos < s.size()) {
    while (pos < s.size() && IsAsciiWhitespace(s[pos])) {
      ++pos;
    }
    if (pos >= s.size()) {
      break;
    }
    const size_t start = pos;
    while (pos < s.size() && !IsAsciiWhitespace(s[pos])) {
      ++pos;
    }
    std::string_view tok = s.substr(start, pos - start);
    if (!tok.empty() && tok.back() == ',') {
      tok.remove_suffix(1);
    }
    if (!tok.empty()) {
      tokens.push_back(tok);
    }
  }

  if (tokens.empty()) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type interval: \"" +
                             std::string(raw) + "\"");
  }

  bool has_ago = false;
  if (EqualsIgnoreCaseAscii(tokens.back(), "ago")) {
    has_ago = true;
    tokens.pop_back();
    if (tokens.empty()) {
      return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                           "invalid input syntax for type interval: \"" +
                               std::string(raw) + "\"");
    }
  }

  int64_t months = 0;
  int64_t days = 0;
  int64_t usecs = 0;

  // Returns Status::Ok() on match, INVALID_DATETIME_FORMAT on unrecognized
  // unit, or NUMERIC_OUT_OF_RANGE on 64-bit/double overflow.
  auto apply_unit = [&](double val, std::string_view raw_unit) -> Status {
    std::string u;
    u.reserve(raw_unit.size());
    for (char ch : raw_unit) {
      u.push_back(ToLowerAscii(ch));
    }

    bool recognized = true;
    bool ok_arith = true;

    if (u == "millennium" || u == "millennia" || u == "mil" || u == "mils") {
      ok_arith = CheckedAddScaledDouble(&months, val, 12000.0);
    } else if (u == "century" || u == "centuries" || u == "cent" ||
               u == "cents" || u == "c") {
      ok_arith = CheckedAddScaledDouble(&months, val, 1200.0);
    } else if (u == "decade" || u == "decades" || u == "dec" || u == "decs") {
      ok_arith = CheckedAddScaledDouble(&months, val, 120.0);
    } else if (u == "y" || u == "yr" || u == "yrs" || u == "year" ||
               u == "years") {
      ok_arith = CheckedAddWholeAndFrac(&months, &days, val * 12.0, 30.0);
    } else if (u == "mon" || u == "mons" || u == "month" || u == "months") {
      ok_arith = CheckedAddWholeAndFrac(&months, &days, val, 30.0);
    } else if (u == "w" || u == "week" || u == "weeks") {
      ok_arith = CheckedAddWholeAndFrac(&days, &usecs, val * 7.0,
                                        static_cast<double>(kUsecsPerDay));
    } else if (u == "d" || u == "day" || u == "days") {
      ok_arith = CheckedAddWholeAndFrac(&days, &usecs, val,
                                        static_cast<double>(kUsecsPerDay));
    } else if (u == "h" || u == "hr" || u == "hrs" || u == "hour" ||
               u == "hours") {
      ok_arith = CheckedAddScaledDouble(
          &usecs, val, 3600.0 * static_cast<double>(kUsecsPerSec));
    } else if (u == "m" || u == "min" || u == "mins" || u == "minute" ||
               u == "minutes") {
      ok_arith = CheckedAddScaledDouble(
          &usecs, val, 60.0 * static_cast<double>(kUsecsPerSec));
    } else if (u == "s" || u == "sec" || u == "secs" || u == "second" ||
               u == "seconds") {
      ok_arith = CheckedAddScaledDouble(&usecs, val,
                                        static_cast<double>(kUsecsPerSec));
    } else if (u == "ms" || u == "msec" || u == "msecs" ||
               u == "millisecond" || u == "milliseconds") {
      ok_arith = CheckedAddScaledDouble(&usecs, val, 1000.0);
    } else if (u == "us" || u == "usec" || u == "usecs" ||
               u == "microsecond" || u == "microseconds") {
      ok_arith = CheckedAddScaledDouble(&usecs, val, 1.0);
    } else {
      recognized = false;
    }

    if (!recognized) {
      return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                           "invalid input syntax for type interval: \"" +
                               std::string(raw) + "\"");
    }
    if (!ok_arith) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "interval out of range");
    }
    return Status::Ok();
  };

  for (size_t i = 0; i < tokens.size(); ++i) {
    std::string_view tok = tokens[i];

    // Check `HH:MM[:SS[.f]]` time component.
    if (tok.find(':') != std::string_view::npos) {
      int64_t hms_us = 0;
      if (!ParseHmsUsecs(tok, &hms_us)) {
        return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                             "invalid input syntax for type interval: \"" +
                                 std::string(raw) + "\"");
      }
      if (__builtin_add_overflow(usecs, hms_us, &usecs)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "interval out of range");
      }
      continue;
    }

    // Parse leading numeric prefix (possibly glued directly to unit like `2h`).
    size_t nend = 0;
    if (nend < tok.size() && (tok[nend] == '+' || tok[nend] == '-')) {
      ++nend;
    }
    bool seen_digit = false;
    bool seen_dot = false;
    while (nend < tok.size() && (IsAsciiDigit(tok[nend]) || tok[nend] == '.')) {
      if (tok[nend] == '.') {
        if (seen_dot) {
          break;
        }
        seen_dot = true;
      } else {
        seen_digit = true;
      }
      ++nend;
    }
    if (!seen_digit) {
      return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                           "invalid input syntax for type interval: \"" +
                               std::string(raw) + "\"");
    }

    std::string_view num_sv = tok.substr(0, nend);
    if (!num_sv.empty() && num_sv.front() == '+') {
      num_sv.remove_prefix(1);
    }
    double val = 0.0;
    auto [ptr, ec] =
        std::from_chars(num_sv.data(), num_sv.data() + num_sv.size(), val);
    if (ec != std::errc{} || ptr != num_sv.data() + num_sv.size() ||
        !std::isfinite(val)) {
      return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                           "invalid input syntax for type interval: \"" +
                               std::string(raw) + "\"");
    }

    std::string_view unit_sv = tok.substr(nend);
    if (unit_sv.empty()) {
      if (i + 1 < tokens.size() &&
          tokens[i + 1].find(':') == std::string_view::npos &&
          !IsAsciiDigit(tokens[i + 1].front()) &&
          tokens[i + 1].front() != '+' && tokens[i + 1].front() != '-') {
        unit_sv = tokens[++i];
      } else if (i + 1 < tokens.size() &&
                 tokens[i + 1].find(':') != std::string_view::npos) {
        // SQL standard `'D HH:MM:SS'` format (e.g. `'3 04:05:06'`).
        unit_sv = "days";
      } else {
        // Bare number defaults to seconds per PostgreSQL `INTERVAL '10'`.
        unit_sv = "seconds";
      }
    }

    if (Status st = apply_unit(val, unit_sv); !st.ok()) {
      return st;
    }
  }

  if (has_ago) {
    if (!CheckedNegateI64(&months) || !CheckedNegateI64(&days) ||
        !CheckedNegateI64(&usecs)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "interval out of range");
    }
  }

  if (months < std::numeric_limits<int32_t>::min() ||
      months > std::numeric_limits<int32_t>::max() ||
      days < std::numeric_limits<int32_t>::min() ||
      days > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }

  return Value::MakeInterval(
      PgInterval{static_cast<int32_t>(months), static_cast<int32_t>(days),
                 usecs});
}

// -----------------------------------------------------------------------------
// PostgreSQL `UUID` & `BYTEA` Formatting / Parsing
// -----------------------------------------------------------------------------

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
        return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                             "invalid input syntax for type uuid: \"" +
                                 std::string(raw) + "\"");
      }
      continue;
    }
    if (HexNibble(s[i]) < 0) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type uuid: \"" +
                               std::string(raw) + "\"");
    }
    hex.push_back(s[i]);
  }

  if (hex.size() != 32 || (saw_hyphen && s.size() != 36)) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type uuid: \"" +
                             std::string(raw) + "\"");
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
          return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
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
      const uint8_t b = static_cast<uint8_t>(
          ((raw[i + 1] - '0') << 6) | ((raw[i + 2] - '0') << 3) |
          (raw[i + 3] - '0'));
      out.push_back(static_cast<char>(b));
      i += 3;
      continue;
    }
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type bytea");
  }
  return Value::MakeBytea(std::move(out));
}

// Formats a non-null `ARRAY<T>` value in PostgreSQL `{...}` wire text syntax.
std::string FormatArrayPgText(const std::vector<Value>& elems,
                              const TimeZoneSpec* tz) {
  std::string out;
  out.push_back('{');
  for (size_t i = 0; i < elems.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    const Value& elem = elems[i];
    if (elem.IsNull()) {
      out.append("NULL");
      continue;
    }
    if (elem.Type().id == TypeId::ARRAY) {
      // Nested sub-arrays emit unquoted `{...}` per PostgreSQL `array_out`.
      out.append(elem.ToPgText(tz));
      continue;
    }

    const std::string raw = elem.ToPgText(tz);
    bool needs_quote = raw.empty() || EqualsIgnoreCaseAscii(raw, "null");
    if (!needs_quote) {
      for (unsigned char ch : raw) {
        if (ch <= ' ' || ch == '{' || ch == '}' || ch == ',' || ch == '"' ||
            ch == '\\' || ch == '(' || ch == ')') {
          needs_quote = true;
          break;
        }
      }
    }

    if (!needs_quote) {
      out.append(raw);
    } else {
      out.push_back('"');
      for (char ch : raw) {
        if (ch == '"' || ch == '\\') {
          out.push_back('\\');
        }
        out.push_back(ch);
      }
      out.push_back('"');
    }
  }
  out.push_back('}');
  return out;
}

// Formats a non-null `STRUCT` (`RECORD`) value in PostgreSQL `(...)` syntax.
std::string FormatStructPgText(const std::vector<Value>& fields,
                               const TimeZoneSpec* tz) {
  std::string out;
  out.push_back('(');
  for (size_t i = 0; i < fields.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    const Value& f = fields[i];
    if (f.IsNull()) {
      // PostgreSQL `record_out` represents NULL fields as empty between commas.
      continue;
    }

    const std::string raw = f.ToPgText(tz);
    bool needs_quote = raw.empty();
    if (!needs_quote) {
      for (unsigned char ch : raw) {
        if (ch <= ' ' || ch == '(' || ch == ')' || ch == ',' || ch == '"' ||
            ch == '\\') {
          needs_quote = true;
          break;
        }
      }
    }

    if (!needs_quote) {
      out.append(raw);
    } else {
      out.push_back('"');
      for (char ch : raw) {
        if (ch == '"') {
          out.append("\"\"");
        } else if (ch == '\\') {
          out.append("\\\\");
        } else {
          out.push_back(ch);
        }
      }
      out.push_back('"');
    }
  }
  out.push_back(')');
  return out;
}

// Forward declaration for mutual recursion between array and struct parsers.
Result<Value> ParseCompositeTextRec(const LogicalType& type,
                                    std::string_view text, uint8_t depth,
                                    const TimeZoneSpec* tz);

Result<Value> ParseArrayTextRec(const LogicalType& array_type,
                                std::string_view raw, uint8_t depth,
                                const TimeZoneSpec* tz) {
  if (depth > LogicalType::kMaxNestingDepth) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "array literal exceeds maximum nesting depth");
  }
  std::string_view s = TrimAsciiWhitespace(raw);

  // Skip optional PostgreSQL explicit dimension header `[lo:hi]...=`.
  if (!s.empty() && s.front() == '[') {
    size_t pos = 0;
    while (pos < s.size() && s[pos] == '[') {
      const size_t close = s.find(']', pos + 1);
      if (close == std::string_view::npos) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: \"" + std::string(raw) + "\"");
      }
      pos = close + 1;
    }
    if (pos >= s.size() || s[pos] != '=') {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "malformed array literal: \"" + std::string(raw) + "\"");
    }
    s = TrimAsciiWhitespace(s.substr(pos + 1));
  }

  if (s.size() < 2 || s.front() != '{' || s.back() != '}') {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "malformed array literal: \"" + std::string(raw) + "\"");
  }

  const LogicalType& elem_type = array_type.ArrayElemType();
  const std::string_view inner = s.substr(1, s.size() - 2);
  size_t pos = 0;
  auto skip_ws = [&]() {
    while (pos < inner.size() &&
           (inner[pos] == ' ' || inner[pos] == '\t' || inner[pos] == '\n' ||
            inner[pos] == '\r' || inner[pos] == '\v' || inner[pos] == '\f')) {
      ++pos;
    }
  };

  skip_ws();
  std::vector<Value> elems;
  if (pos == inner.size()) {
    return Value::MakeArray(array_type, std::move(elems));
  }

  while (true) {
    skip_ws();
    if (pos >= inner.size() || inner[pos] == ',') {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "malformed array literal: \"" + std::string(raw) + "\"");
    }

    if (inner[pos] == '{') {
      if (elem_type.id != TypeId::ARRAY) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: unexpected nested '{' for " +
                array_type.Name());
      }
      const size_t start = pos;
      int brace_depth = 0;
      bool in_quotes = false;
      bool escaped = false;
      while (pos < inner.size()) {
        const char ch = inner[pos++];
        if (in_quotes) {
          if (escaped) {
            escaped = false;
          } else if (ch == '\\') {
            escaped = true;
          } else if (ch == '"') {
            in_quotes = false;
          }
          continue;
        }
        if (ch == '\\') {
          if (pos < inner.size()) {
            ++pos;
          }
          continue;
        }
        if (ch == '"') {
          in_quotes = true;
        } else if (ch == '{') {
          ++brace_depth;
        } else if (ch == '}') {
          --brace_depth;
          if (brace_depth == 0) {
            break;
          }
        }
      }
      if (brace_depth != 0 || in_quotes) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: \"" + std::string(raw) + "\"");
      }
      auto sub = ParseArrayTextRec(elem_type, inner.substr(start, pos - start),
                                   static_cast<uint8_t>(depth + 1), tz);
      if (!sub.ok()) {
        return sub.status();
      }
      elems.push_back(std::move(sub).value());
    } else if (inner[pos] == '"') {
      ++pos;
      std::string unescaped;
      bool closed = false;
      while (pos < inner.size()) {
        const char ch = inner[pos++];
        if (ch == '\\') {
          if (pos >= inner.size()) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "malformed array literal: \"" + std::string(raw) + "\"");
          }
          unescaped.push_back(inner[pos++]);
        } else if (ch == '"') {
          closed = true;
          break;
        } else {
          unescaped.push_back(ch);
        }
      }
      if (!closed) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: \"" + std::string(raw) + "\"");
      }
      auto parsed = ParseCompositeTextRec(elem_type, unescaped,
                                          static_cast<uint8_t>(depth + 1), tz);
      if (!parsed.ok()) {
        return parsed.status();
      }
      elems.push_back(std::move(parsed).value());
    } else {
      std::string token;
      size_t trimmed_len = 0;
      bool saw_escape = false;
      while (pos < inner.size() && inner[pos] != ',') {
        const char ch = inner[pos++];
        if (ch == '{' || ch == '}' || ch == '"') {
          return Status::Error(
              SqlState::INVALID_TEXT_REPRESENTATION,
              "malformed array literal: \"" + std::string(raw) + "\"");
        }
        if (ch == '\\') {
          if (pos >= inner.size()) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "malformed array literal: \"" + std::string(raw) + "\"");
          }
          token.push_back(inner[pos++]);
          trimmed_len = token.size();
          saw_escape = true;
        } else {
          token.push_back(ch);
          if (!(ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' ||
                ch == '\v' || ch == '\f')) {
            trimmed_len = token.size();
          }
        }
      }
      // Trim only trailing UNESCAPED ASCII whitespace so `'{a\ }'` preserves
      // its escaped space while `'{a  , b}'` strips delimiter padding.
      token.resize(trimmed_len);
      if (token.empty()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed array literal: \"" + std::string(raw) + "\"");
      }
      if (!saw_escape && EqualsIgnoreCaseAscii(token, "null")) {
        elems.push_back(Value::Null(elem_type));
      } else {
        auto parsed = ParseCompositeTextRec(elem_type, token,
                                            static_cast<uint8_t>(depth + 1),
                                            tz);
        if (!parsed.ok()) {
          return parsed.status();
        }
        elems.push_back(std::move(parsed).value());
      }
    }

    skip_ws();
    if (pos == inner.size()) {
      break;
    }
    if (inner[pos] != ',') {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "malformed array literal: \"" + std::string(raw) + "\"");
    }
    ++pos;
  }

  return Value::MakeArray(array_type, std::move(elems));
}

Result<Value> ParseStructTextRec(const LogicalType& struct_type,
                                 std::string_view raw, uint8_t depth,
                                 const TimeZoneSpec* tz) {
  if (depth > LogicalType::kMaxNestingDepth) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "composite literal exceeds maximum nesting depth");
  }
  const std::string_view s = TrimAsciiWhitespace(raw);
  if (s.size() < 2 || s.front() != '(' || s.back() != ')') {
    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "malformed record literal: \"" + std::string(raw) + "\"");
  }

  const auto& field_defs = struct_type.StructFields();
  const std::string_view inner = s.substr(1, s.size() - 2);
  if (field_defs.empty()) {
    if (!inner.empty()) {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "malformed record literal: too many columns in \"" +
              std::string(raw) + "\"");
    }
    return Value::MakeStruct(struct_type, {});
  }

  std::vector<Value> values;
  values.reserve(field_defs.size());
  size_t pos = 0;

  for (size_t idx = 0; idx < field_defs.size(); ++idx) {
    const LogicalType& ftype = field_defs[idx].type;

    if (pos == inner.size()) {
      // Trailing empty field after final comma, e.g. `(1,)` -> field 1 is NULL.
      values.push_back(Value::Null(ftype));
      if (idx + 1 != field_defs.size()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed record literal: too few columns in \"" +
                std::string(raw) + "\"");
      }
      break;
    }

    if (inner[pos] == ',') {
      // Unquoted empty token -> SQL NULL.
      values.push_back(Value::Null(ftype));
      if (idx + 1 == field_defs.size()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed record literal: too many columns in \"" +
                std::string(raw) + "\"");
      }
      ++pos;
      continue;
    }

    bool was_quoted = false;
    std::string token;
    if (inner[pos] == '"') {
      was_quoted = true;
      ++pos;
      bool closed = false;
      while (pos < inner.size()) {
        const char ch = inner[pos++];
        if (ch == '"') {
          if (pos < inner.size() && inner[pos] == '"') {
            token.push_back('"');
            ++pos;
          } else {
            closed = true;
            break;
          }
        } else if (ch == '\\') {
          if (pos >= inner.size()) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "malformed record literal: \"" + std::string(raw) + "\"");
          }
          token.push_back(inner[pos++]);
        } else {
          token.push_back(ch);
        }
      }
      if (!closed) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed record literal: \"" + std::string(raw) + "\"");
      }
    } else {
      while (pos < inner.size() && inner[pos] != ',') {
        const char ch = inner[pos++];
        if (ch == '\\') {
          if (pos >= inner.size()) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "malformed record literal: \"" + std::string(raw) + "\"");
          }
          token.push_back(inner[pos++]);
        } else {
          token.push_back(ch);
        }
      }
    }

    if (!was_quoted && token.empty()) {
      values.push_back(Value::Null(ftype));
    } else {
      auto parsed = ParseCompositeTextRec(
          ftype, token, static_cast<uint8_t>(depth + 1), tz);
      if (!parsed.ok()) {
        return parsed.status();
      }
      values.push_back(std::move(parsed).value());
    }

    if (idx + 1 < field_defs.size()) {
      if (pos >= inner.size() || inner[pos] != ',') {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed record literal: too few columns in \"" +
                std::string(raw) + "\"");
      }
      ++pos;
    } else {
      if (pos != inner.size()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "malformed record literal: too many columns in \"" +
                std::string(raw) + "\"");
      }
    }
  }

  return Value::MakeStruct(struct_type, std::move(values));
}

Result<Value> ParseCompositeTextRec(const LogicalType& type,
                                    std::string_view text, uint8_t depth,
                                    const TimeZoneSpec* tz) {
  if (type.id == TypeId::ARRAY) {
    return ParseArrayTextRec(type, text, depth, tz);
  }
  if (type.id == TypeId::STRUCT) {
    return ParseStructTextRec(type, text, depth, tz);
  }
  return Value::ParseFromText(type, text, tz);
}

}  // namespace

bool Value::CompositeValues::operator==(
    const CompositeValues& other) const noexcept {
  if (elements == other.elements) {
    return true;
  }
  if (elements == nullptr || other.elements == nullptr) {
    return false;
  }
  return *elements == *other.elements;
}

Value Value::MakeArray(LogicalType array_type, std::vector<Value> elems) {
  assert(array_type.id == TypeId::ARRAY &&
         "Value::MakeArray requires TypeId::ARRAY");
  const LogicalType& elem_type = array_type.ArrayElemType();
  for (Value& e : elems) {
    if (e.IsNull()) {
      if (!(e.Type() == elem_type)) {
        e = Value::Null(elem_type);
      }
    }
  }
  auto ptr = std::make_shared<std::vector<Value>>(std::move(elems));
  return Value(std::move(array_type), CompositeValues{std::move(ptr)});
}

Value Value::MakeStruct(LogicalType struct_type, std::vector<Value> fields) {
  assert(struct_type.id == TypeId::STRUCT &&
         "Value::MakeStruct requires TypeId::STRUCT");
  const auto& defs = struct_type.StructFields();
  assert(fields.size() == defs.size() &&
         "Value::MakeStruct field count mismatch");
  for (size_t i = 0; i < fields.size(); ++i) {
    if (fields[i].IsNull() && !(fields[i].Type() == defs[i].type)) {
      fields[i] = Value::Null(defs[i].type);
    }
  }
  auto ptr = std::make_shared<std::vector<Value>>(std::move(fields));
  return Value(std::move(struct_type), CompositeValues{std::move(ptr)});
}

const std::vector<Value>& Value::GetArray() const {
  static const std::vector<Value> kEmpty;
  const CompositeValues& cv = Expect<CompositeValues>(TypeId::ARRAY);
  return (cv.elements != nullptr) ? *cv.elements : kEmpty;
}

const std::vector<Value>& Value::GetStruct() const {
  static const std::vector<Value> kEmpty;
  const CompositeValues& cv = Expect<CompositeValues>(TypeId::STRUCT);
  return (cv.elements != nullptr) ? *cv.elements : kEmpty;
}

std::string Value::ToPgText(const TimeZoneSpec* tz) const {
  if (IsNull()) {
    return "NULL";
  }

  switch (type_.id) {
    case TypeId::BOOLEAN:
      // PostgreSQL wire text format encodes booleans as "t" and "f".
      return GetBool() ? "t" : "f";

    case TypeId::INT4: {
      char buf[16];
      return std::string(scalar_cast::FormatInt4ToBuf(GetInt4(), buf));
    }

    case TypeId::INT8: {
      char buf[32];
      return std::string(scalar_cast::FormatInt8ToBuf(GetInt8(), buf));
    }

    case TypeId::FLOAT8:
      return scalar_cast::FormatFloat8Raw(GetFloat8());

    case TypeId::TEXT:
      return GetText();

    case TypeId::NUMERIC:
      return scalar_cast::FormatNumericRaw(GetNumeric(), type_.scale);

    case TypeId::DATE:
      return FormatIsoDate(static_cast<int64_t>(GetDate()));

    case TypeId::TIMESTAMP:
      return scalar_cast::FormatTimestampRaw(GetTimestamp());

    case TypeId::TIMESTAMPTZ:
      return scalar_cast::FormatTimestampTzRaw(GetTimestampTz(), tz);

    case TypeId::INTERVAL:
      return FormatPgInterval(GetInterval());

    case TypeId::UUID:
      return FormatPgUuid(GetUuid());

    case TypeId::BYTEA:
      return FormatPgBytea(GetBytea());

    case TypeId::JSONB:
      return jsonb::FormatBinaryToText(GetJsonb());

    case TypeId::ARRAY:
      return FormatArrayPgText(GetArray(), tz);

    case TypeId::STRUCT:
      return FormatStructPgText(GetStruct(), tz);

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return "NULL";
  }

  return "NULL";
}

Result<Value> Value::ParseFromText(LogicalType type, std::string_view text,
                                   const TimeZoneSpec* tz) {
  switch (type.id) {
    case TypeId::BOOLEAN: {
      auto parsed = scalar_cast::ParseBoolRaw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeBool(parsed.value());
    }

    case TypeId::INT4: {
      auto parsed = scalar_cast::ParseInt4Raw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeInt4(parsed.value());
    }

    case TypeId::INT8: {
      auto parsed = scalar_cast::ParseInt8Raw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeInt8(parsed.value());
    }

    case TypeId::FLOAT8: {
      auto parsed = scalar_cast::ParseFloat8Raw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeFloat8(parsed.value());
    }

    case TypeId::TEXT:
      // TEXT accepts arbitrary bytes verbatim without trimming whitespace.
      return Value::MakeText(std::string(text));

    case TypeId::NUMERIC: {
      const LogicalType norm = NormalizeNumericType(type);
      auto parsed = scalar_cast::ParseNumericRaw(norm, text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeNumeric(parsed.value(), norm.precision, norm.scale);
    }

    case TypeId::DATE: {
      auto parsed = scalar_cast::ParseDateRaw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeDate(parsed.value());
    }

    case TypeId::TIMESTAMP: {
      auto parsed = scalar_cast::ParseTimestampRaw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeTimestamp(parsed.value());
    }

    case TypeId::TIMESTAMPTZ: {
      auto parsed = scalar_cast::ParseTimestampTzRaw(text, tz);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeTimestampTz(parsed.value());
    }

    case TypeId::INTERVAL:
      return ParseIntervalText(text);

    case TypeId::UUID:
      return ParseUuidText(text);

    case TypeId::BYTEA:
      return ParseByteaText(text);

    case TypeId::JSONB: {
      auto bin = jsonb::ParseTextToBinary(text);
      if (!bin.ok()) {
        return bin.status();
      }
      return Value::MakeJsonb(std::move(bin).value());
    }

    case TypeId::ARRAY:
      return ParseArrayTextRec(type, text, /*depth=*/0, tz);

    case TypeId::STRUCT:
      return ParseStructTextRec(type, text, /*depth=*/0, tz);

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "cannot parse text literal into " + type.Name());
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Unknown TypeId in ParseFromText");
}

Result<Value> Value::CastTo(LogicalType target, const TimeZoneSpec* tz) const {
  const TimeZoneSpec* active_tz = (tz != nullptr) ? tz : UtcTimeZone().get();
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
    auto rescaled =
        scalar_cast::RescaleNumericRaw(GetNumeric(), type_.scale, target);
    if (!rescaled.ok()) {
      return rescaled.status();
    }
    return Value::MakeNumeric(rescaled.value(), target.precision, target.scale);
  }

  if (target.id == TypeId::TEXT) {
    return Value::MakeText(ToPgText(active_tz));
  }

  if (type_.id == TypeId::TEXT) {
    return ParseFromText(target, GetText(), active_tz);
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
        auto rescaled = scalar_cast::RescaleNumericRaw(
            static_cast<Int128>(v), /*src_scale=*/0, target);
        if (!rescaled.ok()) {
          return rescaled.status();
        }
        return Value::MakeNumeric(rescaled.value(), target.precision,
                                  target.scale);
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
        auto rescaled = scalar_cast::RescaleNumericRaw(
            static_cast<Int128>(v), /*src_scale=*/0, target);
        if (!rescaled.ok()) {
          return rescaled.status();
        }
        return Value::MakeNumeric(rescaled.value(), target.precision,
                                  target.scale);
      }
      break;
    }

    case TypeId::FLOAT8: {
      double d = GetFloat8();
      if (target.id == TypeId::INT4) {
        auto res = scalar_cast::Float8ToInt4(d);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeInt4(res.value());
      }
      if (target.id == TypeId::INT8) {
        auto res = scalar_cast::Float8ToInt8(d);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeInt8(res.value());
      }
      if (target.id == TypeId::NUMERIC) {
        auto res = scalar_cast::Float8ToNumericRaw(d, target);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeNumeric(res.value(), target.precision, target.scale);
      }
      break;
    }

    case TypeId::NUMERIC: {
      const Int128 raw = GetNumeric();
      if (target.id == TypeId::INT4) {
        auto res = scalar_cast::NumericToInt4(raw, type_.scale);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeInt4(res.value());
      }
      if (target.id == TypeId::INT8) {
        auto res = scalar_cast::NumericToInt8(raw, type_.scale);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeInt8(res.value());
      }
      if (target.id == TypeId::FLOAT8) {
        auto res = scalar_cast::NumericToFloat8(raw, type_.scale);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeFloat8(res.value());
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
      if (target.id == TypeId::TIMESTAMPTZ) {
        int64_t local_usecs = 0;
        if (__builtin_mul_overflow(static_cast<int64_t>(GetDate()),
                                   kUsecsPerDay, &local_usecs)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "timestamp out of range");
        }
        return Value::MakeTimestampTz(
            active_tz->LocalToUtc(local_usecs));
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
      if (target.id == TypeId::TIMESTAMPTZ) {
        return Value::MakeTimestampTz(
            active_tz->LocalToUtc(GetTimestamp()));
      }
      break;
    }

    case TypeId::TIMESTAMPTZ: {
      if (target.id == TypeId::TIMESTAMP) {
        const LocalTimeInfo local =
            active_tz->UtcToLocal(GetTimestampTz());
        return Value::MakeTimestamp(local.local_pg_usecs);
      }
      if (target.id == TypeId::DATE) {
        const LocalTimeInfo local =
            active_tz->UtcToLocal(GetTimestampTz());
        const auto [pg_days, rem_usecs] =
            FloorDivTimestamp(local.local_pg_usecs);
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

    case TypeId::JSONB: {
      // PostgreSQL supports casting scalar JSONB booleans and numbers directly
      // to `BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, and `NUMERIC`. Read scalar
      // binary payloads directly with zero DOM allocation.
      const std::string_view bin = GetJsonb();
      if (target.id == TypeId::BOOLEAN) {
        const auto b = jsonb::BinaryReadScalarBool(bin);
        if (!b.has_value()) {
          return Status::Error(SqlState::DATATYPE_MISMATCH,
                               "cannot cast jsonb value to type boolean");
        }
        return Value::MakeBool(*b);
      }
      if (target.IsNumeric()) {
        const auto raw_num = jsonb::BinaryReadScalarNumberRaw(bin);
        if (!raw_num.has_value()) {
          return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                                "cannot cast jsonb value to type {}",
                                target.Name());
        }
        return ParseFromText(target, *raw_num);
      }
      break;
    }

    case TypeId::ARRAY: {
      if (target.id == TypeId::ARRAY) {
        const LogicalType& dst_elem = target.ArrayElemType();
        const auto& src_elems = GetArray();
        std::vector<Value> out_elems;
        out_elems.reserve(src_elems.size());
        for (const Value& e : src_elems) {
          auto casted = e.CastTo(dst_elem, active_tz);
          if (!casted.ok()) {
            return casted.status();
          }
          out_elems.push_back(std::move(casted).value());
        }
        return Value::MakeArray(target, std::move(out_elems));
      }
      if (target.id == TypeId::JSONB) {
        auto node = jsonb::ValueToJsonbNode(*this, active_tz);
        if (!node.ok()) {
          return node.status();
        }
        return Value::MakeJsonb(jsonb::EncodeNodeToBinary(node.value()));
      }
      break;
    }

    case TypeId::STRUCT: {
      if (target.id == TypeId::STRUCT) {
        const auto& src_fields = GetStruct();
        const auto& dst_defs = target.StructFields();
        if (src_fields.size() != dst_defs.size()) {
          return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                                "cannot cast type {} to {}", type_.Name(),
                                target.Name());
        }
        std::vector<Value> out_fields;
        out_fields.reserve(dst_defs.size());
        for (size_t i = 0; i < dst_defs.size(); ++i) {
          auto casted = src_fields[i].CastTo(dst_defs[i].type, active_tz);
          if (!casted.ok()) {
            return casted.status();
          }
          out_fields.push_back(std::move(casted).value());
        }
        return Value::MakeStruct(target, std::move(out_fields));
      }
      if (target.id == TypeId::JSONB) {
        auto node = jsonb::ValueToJsonbNode(*this, active_tz);
        if (!node.ok()) {
          return node.status();
        }
        return Value::MakeJsonb(jsonb::EncodeNodeToBinary(node.value()));
      }
      break;
    }

    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::TEXT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      break;
  }

  return Status::Error(
      SqlState::FEATURE_NOT_SUPPORTED,
      "cannot cast type " + type_.Name() + " to " + target.Name());
}

// =============================================================================
// Shared Civil-Calendar & Temporal Arithmetic Helpers (`datetime_utils`)
// =============================================================================

namespace datetime_utils {

int64_t PgDaysFromCivil(int64_t year, unsigned month, unsigned day) noexcept {
  return UnixDaysFromCivil(year, month, day) - kPgUnixEpochDayOffset;
}

void CivilFromPgDays(int64_t pg_days, int64_t* year, unsigned* month,
                     unsigned* day) noexcept {
  const CivilDate c = rocksql::CivilFromPgDays(pg_days);
  if (year != nullptr) {
    *year = c.year;
  }
  if (month != nullptr) {
    *month = c.month;
  }
  if (day != nullptr) {
    *day = c.day;
  }
}

unsigned DaysInMonth(int64_t year, unsigned month) noexcept {
  return static_cast<unsigned>(
      rocksql::DaysInMonth(year, static_cast<int>(month)));
}

std::pair<int64_t, int64_t> FloorDivTimestamp(int64_t pg_usecs) noexcept {
  return rocksql::FloorDivTimestamp(pg_usecs);
}

std::string FormatIsoDate(int64_t pg_days) {
  return rocksql::FormatIsoDate(pg_days);
}

int64_t CurrentUtcPgUsecs() noexcept {
  const auto now = std::chrono::system_clock::now();
  const int64_t unix_usecs =
      std::chrono::duration_cast<std::chrono::microseconds>(
          now.time_since_epoch())
          .count();
  return unix_usecs - kPgEpochUnixSec * kUsecsPerSec;
}

Result<int64_t> AddIntervalToTimestamp(int64_t ts_usecs, const PgInterval& iv) {
  int64_t result = ts_usecs;

  // 1. Add calendar months with PostgreSQL end-of-month clamping (e.g.
  //    `2026-01-31 + 1 mon = 2026-02-28`).
  if (iv.months != 0) {
    const auto [pg_days, rem_usecs] = rocksql::FloorDivTimestamp(result);
    const CivilDate c = rocksql::CivilFromPgDays(pg_days);

    const int64_t total_months =
        (c.year * 12LL + static_cast<int64_t>(c.month - 1)) +
        static_cast<int64_t>(iv.months);
    int64_t new_year = total_months / 12LL;
    int64_t new_month0 = total_months % 12LL;
    if (new_month0 < 0) {
      new_month0 += 12LL;
      --new_year;
    }
    const unsigned new_month = static_cast<unsigned>(new_month0 + 1);
    const unsigned max_day = DaysInMonth(new_year, new_month);
    const unsigned new_day = std::min(c.day, max_day);

    const int64_t new_pg_days = PgDaysFromCivil(new_year, new_month, new_day);
    int64_t base_usecs = 0;
    if (__builtin_mul_overflow(new_pg_days, kUsecsPerDay, &base_usecs) ||
        __builtin_add_overflow(base_usecs, rem_usecs, &result)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "timestamp out of range");
    }
  }

  // 2. Add calendar days.
  if (iv.days != 0) {
    int64_t day_usecs = 0;
    if (__builtin_mul_overflow(static_cast<int64_t>(iv.days), kUsecsPerDay,
                               &day_usecs) ||
        __builtin_add_overflow(result, day_usecs, &result)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "timestamp out of range");
    }
  }

  // 3. Add exact microseconds.
  if (iv.usecs != 0) {
    if (__builtin_add_overflow(result, iv.usecs, &result)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "timestamp out of range");
    }
  }

  return result;
}

Result<int64_t> AddIntervalToTimestampTz(int64_t tz_usecs, const PgInterval& iv,
                                         const TimeZoneSpec* tz) {
  int64_t cur_utc = tz_usecs;

  // PostgreSQL DST-aware semantics: calendar `months` and `days` shift local
  // wall-clock time in the active session timezone (so `+ 1 day` across a DST
  // boundary stays at the same wall-clock hour), whereas `usecs` (`hours` /
  // `minutes` / `seconds`) shift exact elapsed UTC time.
  if (iv.months != 0 || iv.days != 0) {
    const TimeZoneSpec* active_tz = (tz != nullptr) ? tz : UtcTimeZone().get();
    const LocalTimeInfo local = active_tz->UtcToLocal(cur_utc);
    const PgInterval cal_only{iv.months, iv.days, 0};
    auto shifted_local = AddIntervalToTimestamp(local.local_pg_usecs, cal_only);
    if (!shifted_local.ok()) {
      return shifted_local.status();
    }
    cur_utc = active_tz->LocalToUtc(shifted_local.value());
  }

  if (iv.usecs != 0) {
    if (__builtin_add_overflow(cur_utc, iv.usecs, &cur_utc)) {
      return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                           "timestamp out of range");
    }
  }

  return cur_utc;
}

Result<PgInterval> SubTimestampsToInterval(int64_t a_usecs, int64_t b_usecs) {
  int64_t diff = 0;
  if (__builtin_sub_overflow(a_usecs, b_usecs, &diff)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }
  // Match PostgreSQL `timestamp_mi` (`interval_justify_hours`): split full
  // 24-hour chunks into `days` while keeping the remainder in `usecs`.
  const int64_t days = diff / kUsecsPerDay;
  const int64_t rem = diff % kUsecsPerDay;
  if (days < std::numeric_limits<int32_t>::min() ||
      days > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }
  return PgInterval{0, static_cast<int32_t>(days), rem};
}

Result<PgInterval> NegateInterval(const PgInterval& iv) {
  if (iv.months == std::numeric_limits<int32_t>::min() ||
      iv.days == std::numeric_limits<int32_t>::min() ||
      iv.usecs == std::numeric_limits<int64_t>::min()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }
  return PgInterval{-iv.months, -iv.days, -iv.usecs};
}

Result<PgInterval> AddIntervals(const PgInterval& a, const PgInterval& b) {
  int32_t months = 0;
  int32_t days = 0;
  int64_t usecs = 0;
  if (__builtin_add_overflow(a.months, b.months, &months) ||
      __builtin_add_overflow(a.days, b.days, &days) ||
      __builtin_add_overflow(a.usecs, b.usecs, &usecs)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }
  return PgInterval{months, days, usecs};
}

Result<PgInterval> SubIntervals(const PgInterval& a, const PgInterval& b) {
  int32_t months = 0;
  int32_t days = 0;
  int64_t usecs = 0;
  if (__builtin_sub_overflow(a.months, b.months, &months) ||
      __builtin_sub_overflow(a.days, b.days, &days) ||
      __builtin_sub_overflow(a.usecs, b.usecs, &usecs)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }
  return PgInterval{months, days, usecs};
}

Result<PgInterval> ScaleInterval(const PgInterval& iv, double factor) {
  if (std::isnan(factor) || std::isinf(factor)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }

  // Match PostgreSQL `interval_mul`: cascade fractional months -> days (30d/mo)
  // and fractional days -> usecs (24h/day).
  const double month_d = static_cast<double>(iv.months) * factor;
  const double whole_months = std::trunc(month_d);
  const double frac_months = month_d - whole_months;

  const double day_d =
      static_cast<double>(iv.days) * factor + frac_months * 30.0;
  const double whole_days = std::trunc(day_d);
  const double frac_days = day_d - whole_days;

  const double usec_d = static_cast<double>(iv.usecs) * factor +
                        frac_days * static_cast<double>(kUsecsPerDay);

  if (!std::isfinite(whole_months) || !std::isfinite(whole_days) ||
      !std::isfinite(usec_d) ||
      whole_months < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
      whole_months > static_cast<double>(std::numeric_limits<int32_t>::max()) ||
      whole_days < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
      whole_days > static_cast<double>(std::numeric_limits<int32_t>::max()) ||
      usec_d < -std::ldexp(1.0, 63) || usec_d >= std::ldexp(1.0, 63)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "interval out of range");
  }

  return PgInterval{static_cast<int32_t>(whole_months),
                    static_cast<int32_t>(whole_days),
                    static_cast<int64_t>(std::llround(usec_d))};
}

Result<PgInterval> DivideInterval(const PgInterval& iv, double divisor) {
  if (divisor == 0.0) {
    return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
  }
  return ScaleInterval(iv, 1.0 / divisor);
}

}  // namespace datetime_utils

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

  return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                       "invalid input syntax for type boolean: \"" +
                           std::string(text) + "\"");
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

Result<int32_t> ParseDateRaw(std::string_view raw) {
  const std::string_view s = TrimAsciiWhitespace(raw);
  return ParseIsoDateSlice(s, raw, "date");
}

Result<int64_t> ParseTimestampRaw(std::string_view raw) {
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
    return static_cast<int64_t>(pg_days.value()) * kUsecsPerDay;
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
  return static_cast<int64_t>(pg_days.value()) * kUsecsPerDay + time_usecs;
}

Result<int64_t> ParseTimestampTzRaw(std::string_view raw,
                                    const TimeZoneSpec* tz) {
  const std::string_view s = TrimAsciiWhitespace(raw);
  if (s.size() < 10) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type timestamp with time zone: \"" +
            std::string(raw) + "\"");
  }

  auto pg_days = ParseIsoDateSlice(s.substr(0, 10), raw,
                                   "timestamp with time zone");
  if (!pg_days.ok()) {
    return pg_days.status();
  }

  const TimeZoneSpec* active_tz = (tz != nullptr) ? tz : UtcTimeZone().get();

  if (s.size() == 10) {
    const int64_t local_usecs =
        static_cast<int64_t>(pg_days.value()) * kUsecsPerDay;
    return active_tz->LocalToUtc(local_usecs);
  }

  const char sep = s[10];
  if (s.size() < 19 || (sep != ' ' && sep != 'T' && sep != 't') ||
      s[13] != ':' || s[16] != ':') {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type timestamp with time zone: \"" +
            std::string(raw) + "\"");
  }

  int hh = 0;
  int mm = 0;
  int ss = 0;
  if (!ParseFixedDigits(s.substr(11, 2), &hh) ||
      !ParseFixedDigits(s.substr(14, 2), &mm) ||
      !ParseFixedDigits(s.substr(17, 2), &ss)) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type timestamp with time zone: \"" +
            std::string(raw) + "\"");
  }

  if (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "date/time field value out of range: \"" + std::string(raw) + "\"");
  }

  size_t pos = 19;
  int64_t frac_usec = 0;
  if (pos < s.size() && s[pos] == '.') {
    ++pos;
    const size_t fstart = pos;
    int64_t weight = 100'000LL;
    while (pos < s.size() && IsAsciiDigit(s[pos])) {
      if (weight > 0) {
        frac_usec += static_cast<int64_t>(s[pos] - '0') * weight;
        weight /= 10;
      }
      ++pos;
    }
    if (pos == fstart) {
      return Status::Error(
          SqlState::INVALID_DATETIME_FORMAT,
          "invalid input syntax for type timestamp with time zone: \"" +
              std::string(raw) + "\"");
    }
  }

  const int64_t time_usecs =
      (static_cast<int64_t>(hh) * 3600LL + static_cast<int64_t>(mm) * 60LL +
       static_cast<int64_t>(ss)) *
          kUsecsPerSec +
      frac_usec;
  const int64_t wall_usecs =
      static_cast<int64_t>(pg_days.value()) * kUsecsPerDay + time_usecs;

  const std::string_view suffix = TrimAsciiWhitespace(s.substr(pos));
  if (suffix.empty()) {
    // No explicit offset: interpret in active session `TimeZone`.
    return active_tz->LocalToUtc(wall_usecs);
  }

  int32_t offset_sec = 0;
  if (ParseInlineTzSuffix(suffix, &offset_sec)) {
    return wall_usecs - static_cast<int64_t>(offset_sec) * kUsecsPerSec;
  }

  // Also support full IANA zone suffix (e.g. `2026-06-01 12:00:00 Asia/Shanghai`).
  auto tz_res = ResolveTimeZone(suffix);
  if (tz_res.ok()) {
    return tz_res.value()->LocalToUtc(wall_usecs);
  }

  return Status::Error(
      SqlState::INVALID_DATETIME_FORMAT,
      "invalid input syntax for type timestamp with time zone: \"" +
          std::string(raw) + "\"");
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
    return std::string_view(
        buf, std::min(static_cast<size_t>(n), sizeof(buf) - 1));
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

std::string FormatTimestampRaw(int64_t pg_usecs) {
  return FormatLocalTimestamp(pg_usecs);
}

std::string FormatTimestampTzRaw(int64_t utc_pg_usecs, const TimeZoneSpec* tz) {
  const TimeZoneSpec* active_tz = (tz != nullptr) ? tz : UtcTimeZone().get();
  const LocalTimeInfo local = active_tz->UtcToLocal(utc_pg_usecs);

  // Always append numeric UTC offset (`+00`, `+08`, `-05:30`, ...) so
  // serialized `TIMESTAMPTZ` values round-trip unambiguously regardless of
  // session `TimeZone`.
  return FormatLocalTimestamp(local.local_pg_usecs) +
         FormatPgUtcOffset(local.utc_offset_sec);
}

}  // namespace scalar_cast

}  // namespace rocksql
