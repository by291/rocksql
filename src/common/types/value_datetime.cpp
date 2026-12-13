// =============================================================================
// common/types/value_datetime.cpp — Civil Calendar, Temporal & Interval Value I/O
// =============================================================================
//
// Implements proleptic Gregorian calendar conversions (Howard Hinnant O(1)
// algorithms), ISO-8601 / PostgreSQL date, timestamp, timestamptz, and
// interval text formatting/parsing, plus the `datetime_utils` temporal
// arithmetic APIs and temporal `scalar_cast` entry points.
// =============================================================================

#include "common/types/value_internal.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "common/types/timezone.hpp"

namespace rocksql {
namespace {

using value_detail::EqualsIgnoreCaseAscii;
using value_detail::FloorDivTimestamp;
using value_detail::IsAsciiDigit;
using value_detail::IsAsciiWhitespace;
using value_detail::kPgUnixEpochDayOffset;
using value_detail::ToLowerAscii;
using value_detail::TrimAsciiWhitespace;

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

constexpr int DaysInMonthImpl(int64_t year, int month) noexcept {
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
constexpr int64_t UnixDaysFromCivil(int64_t y, unsigned m,
                                    unsigned d) noexcept {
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
constexpr CivilDate CivilFromPgDaysImpl(int64_t pg_days) noexcept {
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
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type " +
                             std::string(type_name) + ": \"" +
                             std::string(raw_input) + "\"");
  }

  int year = 0;
  int month = 0;
  int day = 0;
  if (!ParseFixedDigits(date_sv.substr(0, 4), &year) ||
      !ParseFixedDigits(date_sv.substr(5, 2), &month) ||
      !ParseFixedDigits(date_sv.substr(8, 2), &day)) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type " +
                             std::string(type_name) + ": \"" +
                             std::string(raw_input) + "\"");
  }

  // Require valid ISO CE years `0001..9999` and exact leap-year calendar day.
  if (year < 1 || year > 9999 || month < 1 || month > 12 || day < 1 ||
      day > DaysInMonthImpl(year, month)) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "date/time field value out of range: \"" +
                             std::string(raw_input) + "\"");
  }

  const int64_t pg_days = UnixDaysFromCivil(year, static_cast<unsigned>(month),
                                            static_cast<unsigned>(day)) -
                          kPgUnixEpochDayOffset;
  return static_cast<int32_t>(pg_days);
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

  std::string out = value_detail::FormatIsoDate(pg_days);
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
// PostgreSQL `INTERVAL` Parsing Helpers
// -----------------------------------------------------------------------------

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
  auto [p2, ec2] =
      std::from_chars(mm_sv.data(), mm_sv.data() + mm_sv.size(), mm);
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
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type interval: \"" + std::string(raw) + "\"");
  }
  s.remove_prefix(1);
  if (s.empty()) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type interval: \"" + std::string(raw) + "\"");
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
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type interval: \"" + std::string(raw) + "\"");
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

  return Value::MakeInterval(PgInterval{static_cast<int32_t>(months),
                                        static_cast<int32_t>(days), usecs});
}

}  // namespace

// =============================================================================
// Private Cross-TU Entry Points (`value_detail`)
// =============================================================================

namespace value_detail {

std::string FormatIsoDate(int64_t pg_days) {
  const CivilDate c = CivilFromPgDaysImpl(pg_days);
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
    const uint64_t mag = neg ? (uint64_t{0} - static_cast<uint64_t>(iv.usecs))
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

Result<Value> ParseIntervalText(std::string_view raw) {
  const std::string_view s = TrimAsciiWhitespace(raw);
  if (s.empty()) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type interval: \"" + std::string(raw) + "\"");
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
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "invalid input syntax for type interval: \"" + std::string(raw) + "\"");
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
    } else if (u == "ms" || u == "msec" || u == "msecs" || u == "millisecond" ||
               u == "milliseconds") {
      ok_arith = CheckedAddScaledDouble(&usecs, val, 1000.0);
    } else if (u == "us" || u == "usec" || u == "usecs" || u == "microsecond" ||
               u == "microseconds") {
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

  return Value::MakeInterval(PgInterval{static_cast<int32_t>(months),
                                        static_cast<int32_t>(days), usecs});
}

}  // namespace value_detail

// =============================================================================
// Shared Civil-Calendar & Temporal Arithmetic Helpers (`datetime_utils`)
// =============================================================================

namespace datetime_utils {

int64_t PgDaysFromCivil(int64_t year, unsigned month, unsigned day) noexcept {
  return UnixDaysFromCivil(year, month, day) - kPgUnixEpochDayOffset;
}

void CivilFromPgDays(int64_t pg_days, int64_t* year, unsigned* month,
                     unsigned* day) noexcept {
  const CivilDate c = CivilFromPgDaysImpl(pg_days);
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
  return static_cast<unsigned>(DaysInMonthImpl(year, static_cast<int>(month)));
}

std::pair<int64_t, int64_t> FloorDivTimestamp(int64_t pg_usecs) noexcept {
  return value_detail::FloorDivTimestamp(pg_usecs);
}

std::string FormatIsoDate(int64_t pg_days) {
  return value_detail::FormatIsoDate(pg_days);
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
    const auto [pg_days, rem_usecs] = value_detail::FloorDivTimestamp(result);
    const CivilDate c = CivilFromPgDaysImpl(pg_days);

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
// Temporal `scalar_cast` Entry Points
// =============================================================================

namespace scalar_cast {

Result<int32_t> ParseDateRaw(std::string_view raw) {
  const std::string_view s = TrimAsciiWhitespace(raw);
  return ParseIsoDateSlice(s, raw, "date");
}

Result<int64_t> ParseTimestampRaw(std::string_view raw) {
  const std::string_view s = TrimAsciiWhitespace(raw);
  if (s.size() < 10) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type timestamp: \"" +
                             std::string(raw) + "\"");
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
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type timestamp: \"" +
                             std::string(raw) + "\"");
  }

  int hh = 0;
  int mm = 0;
  int ss = 0;
  if (!ParseFixedDigits(s.substr(11, 2), &hh) ||
      !ParseFixedDigits(s.substr(14, 2), &mm) ||
      !ParseFixedDigits(s.substr(17, 2), &ss)) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "invalid input syntax for type timestamp: \"" +
                             std::string(raw) + "\"");
  }

  if (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59) {
    return Status::Error(
        SqlState::INVALID_DATETIME_FORMAT,
        "date/time field value out of range: \"" + std::string(raw) + "\"");
  }

  int64_t frac_usec = 0;
  if (s.size() > 19) {
    if (s[19] != '.' || s.size() == 20) {
      return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                           "invalid input syntax for type timestamp: \"" +
                               std::string(raw) + "\"");
    }

    const std::string_view frac = s.substr(20);
    int64_t weight = 100'000LL;
    for (char ch : frac) {
      if (!IsAsciiDigit(ch)) {
        return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                             "invalid input syntax for type timestamp: \"" +
                                 std::string(raw) + "\"");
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

  auto pg_days =
      ParseIsoDateSlice(s.substr(0, 10), raw, "timestamp with time zone");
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
