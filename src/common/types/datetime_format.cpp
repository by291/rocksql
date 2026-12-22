// =============================================================================
// common/types/datetime_format.cpp — SQL/JSON & PG Datetime Template Parser
// =============================================================================
//
// Implements PostgreSQL datetime format-template compilation/parsing and
// ISO-8601 auto-recognition for SQL/JSON `.datetime([template])`.
// Reuses `datetime_utils` (`PgDaysFromCivil`, `CivilFromPgDays`, `DaysInMonth`,
// `FloorDivTimestamp`, `FormatIsoDate`), `scalar_cast` ISO parsers, and
// `TimeZoneSpec` from Tier 2 (`src/common/types/`).
// =============================================================================

#include "common/types/datetime_format.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

#include "common/base/text_utils.hpp"
#include "common/types/timezone.hpp"
#include "common/types/value.hpp"

namespace rocksql::datetime_fmt {
namespace {

constexpr int64_t kUsecsPerSec = 1000000LL;
constexpr int64_t kUsecsPerMin = 60LL * kUsecsPerSec;
constexpr int64_t kUsecsPerHour = 60LL * kUsecsPerMin;
constexpr int64_t kUsecsPerDay = 24LL * kUsecsPerHour;

constexpr std::array<std::string_view, 12> kMonthAbbr = {
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
};

constexpr std::array<std::string_view, 12> kMonthFull = {
    "january", "february", "march",     "april",   "may",      "june",
    "july",    "august",   "september", "october", "november", "december",
};

bool IsAsciiSpace(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
         c == '\v';
}

bool IsAsciiDigit(char c) noexcept {
  return c >= '0' && c <= '9';
}

char ToAsciiLower(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool StartsWithCaseInsensitive(std::string_view s,
                               std::string_view prefix) noexcept {
  if (s.size() < prefix.size()) {
    return false;
  }
  for (size_t i = 0; i < prefix.size(); ++i) {
    if (ToAsciiLower(s[i]) != ToAsciiLower(prefix[i])) {
      return false;
    }
  }
  return true;
}

bool IsLeapYear(int64_t year) noexcept {
  return (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
}

// Parses 1..`max_digits` ASCII digits at `input[*pos]`. When `exact_width` is
// true, requires exactly `max_digits` digits unless `fill_mode` is set.
bool ReadDigits(std::string_view input, size_t* pos, size_t min_digits,
                size_t max_digits, int64_t* out_val,
                size_t* out_digits_read = nullptr) noexcept {
  const size_t start = *pos;
  size_t end = start;
  while (end < input.size() && (end - start) < max_digits &&
         IsAsciiDigit(input[end])) {
    ++end;
  }
  const size_t n = end - start;
  if (n < min_digits) {
    return false;
  }
  int64_t val = 0;
  for (size_t i = start; i < end; ++i) {
    val = val * 10 + (input[i] - '0');
  }
  *pos = end;
  *out_val = val;
  if (out_digits_read != nullptr) {
    *out_digits_read = n;
  }
  return true;
}

// Parses a timezone offset `[+-]HH[:MM[:SS]]` or `Z`/`z` starting at `*pos`.
bool ParseTzOffset(std::string_view input, size_t* pos,
                   int32_t* out_offset_sec) noexcept {
  if (*pos >= input.size()) {
    return false;
  }
  const char c = input[*pos];
  if (c == 'Z' || c == 'z') {
    ++(*pos);
    *out_offset_sec = 0;
    return true;
  }
  if (c != '+' && c != '-') {
    return false;
  }
  const int32_t sign = (c == '-') ? -1 : 1;
  size_t p = *pos + 1;

  int64_t hh = 0;
  if (!ReadDigits(input, &p, 2, 2, &hh) || hh > 15) {
    return false;
  }
  int64_t mm = 0;
  int64_t ss = 0;
  if (p < input.size() && input[p] == ':') {
    ++p;
    if (!ReadDigits(input, &p, 2, 2, &mm) || mm > 59) {
      return false;
    }
    if (p < input.size() && input[p] == ':') {
      ++p;
      if (!ReadDigits(input, &p, 2, 2, &ss) || ss > 59) {
        return false;
      }
    }
  } else if (p + 2 <= input.size() && IsAsciiDigit(input[p]) &&
             IsAsciiDigit(input[p + 1])) {
    if (!ReadDigits(input, &p, 2, 2, &mm) || mm > 59) {
      return false;
    }
  }

  *pos = p;
  *out_offset_sec = sign * static_cast<int32_t>(hh * 3600 + mm * 60 + ss);
  return true;
}

// Parses ISO `HH:MM[:SS[.ffffff]][Z|±HH[:MM[:SS]]]` for `TIME` / `TIMETZ`.
bool TryParseIsoTimeOrTimeTz(std::string_view s, ParsedDatetime* out) noexcept {
  size_t p = 0;
  int64_t hh = 0;
  int64_t mm = 0;
  int64_t ss = 0;
  int64_t frac_usecs = 0;

  if (!ReadDigits(s, &p, 2, 2, &hh)) {
    return false;
  }
  if (p >= s.size() || s[p] != ':') {
    return false;
  }
  ++p;
  if (!ReadDigits(s, &p, 2, 2, &mm)) {
    return false;
  }
  if (p < s.size() && s[p] == ':') {
    ++p;
    if (!ReadDigits(s, &p, 2, 2, &ss)) {
      return false;
    }
    if (p < s.size() && s[p] == '.') {
      ++p;
      const size_t frac_start = p;
      int64_t raw = 0;
      size_t ndigits = 0;
      while (p < s.size() && IsAsciiDigit(s[p])) {
        if (ndigits < 6) {
          raw = raw * 10 + (s[p] - '0');
          ++ndigits;
        }
        ++p;
      }
      if (p == frac_start) {
        return false;
      }
      while (ndigits < 6) {
        raw *= 10;
        ++ndigits;
      }
      frac_usecs = raw;
    }
  }

  // Validate time-of-day bounds (`24:00:00.000000` is valid in PG).
  const bool is_24 = (hh == 24 && mm == 0 && ss == 0 && frac_usecs == 0);
  if (!is_24 && (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59)) {
    return false;
  }
  const int64_t tod_usecs =
      hh * kUsecsPerHour + mm * kUsecsPerMin + ss * kUsecsPerSec + frac_usecs;

  // Optional trailing timezone suffix distinguishes `TIMETZ` vs `TIME`.
  while (p < s.size() && IsAsciiSpace(s[p])) {
    ++p;
  }
  if (p == s.size()) {
    out->kind = JsonPathDatetimeKind::TIME;
    out->value = tod_usecs;
    out->tz_offset_sec = 0;
    return true;
  }

  int32_t offset_sec = 0;
  if (!ParseTzOffset(s, &p, &offset_sec)) {
    return false;
  }
  if (p != s.size()) {
    return false;
  }

  out->kind = JsonPathDatetimeKind::TIMETZ;
  out->value = tod_usecs;
  out->tz_offset_sec = offset_sec;
  return true;
}

// Formats microseconds-of-day (`0..86400*1e6`) as `HH:MM:SS[.ffffff]`.
std::string FormatTimeOfDay(int64_t tod_usecs) {
  const int64_t hh = tod_usecs / kUsecsPerHour;
  int64_t rem = tod_usecs % kUsecsPerHour;
  const int64_t mm = rem / kUsecsPerMin;
  rem %= kUsecsPerMin;
  const int64_t ss = rem / kUsecsPerSec;
  const int64_t us = rem % kUsecsPerSec;

  char buf[32];
  std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld",
                static_cast<long long>(hh), static_cast<long long>(mm),
                static_cast<long long>(ss));
  std::string out(buf);
  if (us > 0) {
    char fbuf[16];
    std::snprintf(fbuf, sizeof(fbuf), ".%06lld", static_cast<long long>(us));
    std::string frac(fbuf);
    while (frac.size() > 2 && frac.back() == '0') {
      frac.pop_back();
    }
    out += frac;
  }
  return out;
}

std::string FormatTzOffsetSuffix(int32_t offset_sec) {
  const char sign = (offset_sec < 0) ? '-' : '+';
  const int32_t abs_sec = (offset_sec < 0) ? -offset_sec : offset_sec;
  const int32_t hh = abs_sec / 3600;
  const int32_t mm = (abs_sec % 3600) / 60;
  const int32_t ss = abs_sec % 60;

  char buf[16];
  if (ss != 0) {
    std::snprintf(buf, sizeof(buf), "%c%02d:%02d:%02d", sign, hh, mm, ss);
  } else {
    std::snprintf(buf, sizeof(buf), "%c%02d:%02d", sign, hh, mm);
  }
  return std::string(buf);
}

// Converts a civil `DATE` or naive `TIMESTAMP` (PG microseconds in session
// local wall-clock time) to UTC PG microseconds via `TimeZoneSpec`.
int64_t NaiveTimestampToUtc(int64_t local_usecs,
                            const TimeZoneSpec* tz) noexcept {
  if (tz == nullptr) {
    return local_usecs;
  }
  return tz->LocalToUtc(local_usecs);
}

}  // namespace

Result<CompiledDatetimeTemplate> ParseDatetimeTemplate(std::string_view fmt) {
  if (fmt.empty()) {
    return Status::Error(
        SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION,
        "datetime format is not recognized: empty format");
  }

  CompiledDatetimeTemplate out;
  size_t i = 0;
  bool next_fm = false;

  auto push_tok = [&](FormatTokenKind kind, bool is_date, bool is_time,
                      bool is_tz) {
    out.tokens.push_back(FormatToken{kind, next_fm, {}});
    next_fm = false;
    out.has_date = out.has_date || is_date;
    out.has_time = out.has_time || is_time;
    out.has_tz = out.has_tz || is_tz;
  };

  while (i < fmt.size()) {
    const std::string_view rem = fmt.substr(i);

    if (rem[0] == '"') {
      ++i;
      std::string lit;
      bool closed = false;
      while (i < fmt.size()) {
        if (fmt[i] == '\\' && i + 1 < fmt.size()) {
          lit.push_back(fmt[++i]);
          ++i;
          continue;
        }
        if (fmt[i] == '"') {
          closed = true;
          ++i;
          break;
        }
        lit.push_back(fmt[i++]);
      }
      if (!closed) {
        return Status::Error(
            SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION,
            "unterminated quoted literal in datetime template");
      }
      if (!lit.empty()) {
        out.tokens.push_back(
            FormatToken{FormatTokenKind::LITERAL, next_fm, std::move(lit)});
      }
      next_fm = false;
      continue;
    }

    if (rem[0] == '\\' && i + 1 < fmt.size()) {
      std::string lit(1, fmt[i + 1]);
      out.tokens.push_back(
          FormatToken{FormatTokenKind::LITERAL, next_fm, std::move(lit)});
      next_fm = false;
      i += 2;
      continue;
    }

    if (StartsWithCaseInsensitive(rem, "FM")) {
      next_fm = true;
      i += 2;
      continue;
    }

    // Match longest format specifiers first.
    if (StartsWithCaseInsensitive(rem, "MONTH")) {
      push_tok(FormatTokenKind::MONTH, true, false, false);
      i += 5;
    } else if (StartsWithCaseInsensitive(rem, "YYYY")) {
      push_tok(FormatTokenKind::YYYY, true, false, false);
      i += 4;
    } else if (StartsWithCaseInsensitive(rem, "HH24")) {
      push_tok(FormatTokenKind::HH24, false, true, false);
      i += 4;
    } else if (StartsWithCaseInsensitive(rem, "HH12")) {
      push_tok(FormatTokenKind::HH12, false, true, false);
      i += 4;
    } else if (StartsWithCaseInsensitive(rem, "A.M.") ||
               StartsWithCaseInsensitive(rem, "P.M.")) {
      push_tok(FormatTokenKind::AMPM, false, true, false);
      i += 4;
    } else if (StartsWithCaseInsensitive(rem, "MON")) {
      push_tok(FormatTokenKind::MON, true, false, false);
      i += 3;
    } else if (StartsWithCaseInsensitive(rem, "DDD")) {
      push_tok(FormatTokenKind::DDD, true, false, false);
      i += 3;
    } else if (StartsWithCaseInsensitive(rem, "TZH")) {
      push_tok(FormatTokenKind::TZH, false, false, true);
      i += 3;
    } else if (StartsWithCaseInsensitive(rem, "TZM")) {
      push_tok(FormatTokenKind::TZM, false, false, true);
      i += 3;
    } else if (StartsWithCaseInsensitive(rem, "YY")) {
      push_tok(FormatTokenKind::YY, true, false, false);
      i += 2;
    } else if (StartsWithCaseInsensitive(rem, "MM")) {
      push_tok(FormatTokenKind::MM, true, false, false);
      i += 2;
    } else if (StartsWithCaseInsensitive(rem, "DD")) {
      push_tok(FormatTokenKind::DD, true, false, false);
      i += 2;
    } else if (StartsWithCaseInsensitive(rem, "HH")) {
      push_tok(FormatTokenKind::HH12, false, true, false);
      i += 2;
    } else if (StartsWithCaseInsensitive(rem, "MI")) {
      push_tok(FormatTokenKind::MI, false, true, false);
      i += 2;
    } else if (StartsWithCaseInsensitive(rem, "SS")) {
      push_tok(FormatTokenKind::SS, false, true, false);
      i += 2;
    } else if (StartsWithCaseInsensitive(rem, "MS")) {
      push_tok(FormatTokenKind::MS, false, true, false);
      i += 2;
    } else if (StartsWithCaseInsensitive(rem, "US")) {
      push_tok(FormatTokenKind::US, false, true, false);
      i += 2;
    } else if (StartsWithCaseInsensitive(rem, "AM") ||
               StartsWithCaseInsensitive(rem, "PM")) {
      push_tok(FormatTokenKind::AMPM, false, true, false);
      i += 2;
    } else if (StartsWithCaseInsensitive(rem, "OF")) {
      push_tok(FormatTokenKind::OF, false, false, true);
      i += 2;
    } else {
      // Unquoted literal separator character (whitespace, `-`, `:`, `/`, `T`, etc.).
      if (!out.tokens.empty() &&
          out.tokens.back().kind == FormatTokenKind::LITERAL && !next_fm) {
        out.tokens.back().literal.push_back(fmt[i]);
      } else {
        out.tokens.push_back(FormatToken{FormatTokenKind::LITERAL, next_fm,
                                         std::string(1, fmt[i])});
        next_fm = false;
      }
      ++i;
    }
  }

  if (!out.has_date && !out.has_time) {
    return Status::Error(
        SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION,
        "datetime format has no date or time fields");
  }
  if (out.has_date && out.has_tz) {
    out.result_kind = JsonPathDatetimeKind::TIMESTAMPTZ;
  } else if (out.has_date && out.has_time) {
    out.result_kind = JsonPathDatetimeKind::TIMESTAMP;
  } else if (out.has_date) {
    out.result_kind = JsonPathDatetimeKind::DATE;
  } else if (out.has_tz) {
    out.result_kind = JsonPathDatetimeKind::TIMETZ;
  } else {
    out.result_kind = JsonPathDatetimeKind::TIME;
  }
  return out;
}

Result<ParsedDatetime> ParseDatetimeWithTemplate(
    std::string_view input, const CompiledDatetimeTemplate& tmpl) {
  size_t pos = 0;
  int64_t year = 1;
  bool has_year = false;
  int64_t month = 1;
  bool has_month = false;
  int64_t day = 1;
  bool has_day = false;
  int64_t doy = 0;
  bool has_doy = false;

  int64_t hour = 0;
  bool has_hh12 = false;
  bool has_hh24 = false;
  bool is_pm = false;
  bool has_ampm = false;
  int64_t minute = 0;
  int64_t second = 0;
  int64_t usec = 0;

  int32_t tz_sign = 1;
  int64_t tz_hour = 0;
  int64_t tz_min = 0;
  int32_t tz_offset_sec = 0;
  bool has_of = false;

  auto skip_spaces = [&]() {
    while (pos < input.size() && IsAsciiSpace(input[pos])) {
      ++pos;
    }
  };

  for (const FormatToken& tok : tmpl.tokens) {
    switch (tok.kind) {
      case FormatTokenKind::LITERAL: {
        for (char lc : tok.literal) {
          if (IsAsciiSpace(lc)) {
            skip_spaces();
          } else {
            if (pos >= input.size() ||
                ToAsciiLower(input[pos]) != ToAsciiLower(lc)) {
              return Status::Error(
                  SqlState::INVALID_DATETIME_FORMAT,
                  "datetime string does not match template literal");
            }
            ++pos;
          }
        }
        break;
      }

      case FormatTokenKind::YYYY: {
        skip_spaces();
        if (!ReadDigits(input, &pos, 1, 4, &year)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid YYYY value in datetime");
        }
        has_year = true;
        break;
      }

      case FormatTokenKind::YY: {
        skip_spaces();
        int64_t yy = 0;
        if (!ReadDigits(input, &pos, 1, 2, &yy)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid YY value in datetime");
        }
        year = (yy >= 70) ? (1900 + yy) : (2000 + yy);
        has_year = true;
        break;
      }

      case FormatTokenKind::MM: {
        skip_spaces();
        if (!ReadDigits(input, &pos, 1, 2, &month)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid MM value in datetime");
        }
        has_month = true;
        break;
      }

      case FormatTokenKind::MON: {
        skip_spaces();
        const std::string_view rem = input.substr(pos);
        bool matched = false;
        for (size_t m = 0; m < 12; ++m) {
          if (StartsWithCaseInsensitive(rem, kMonthAbbr[m])) {
            month = static_cast<int64_t>(m + 1);
            pos += kMonthAbbr[m].size();
            has_month = true;
            matched = true;
            break;
          }
        }
        if (!matched) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid MON value in datetime");
        }
        break;
      }

      case FormatTokenKind::MONTH: {
        skip_spaces();
        const std::string_view rem = input.substr(pos);
        bool matched = false;
        for (size_t m = 0; m < 12; ++m) {
          if (StartsWithCaseInsensitive(rem, kMonthFull[m])) {
            month = static_cast<int64_t>(m + 1);
            pos += kMonthFull[m].size();
            has_month = true;
            matched = true;
            break;
          }
        }
        if (!matched) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid MONTH value in datetime");
        }
        break;
      }

      case FormatTokenKind::DD: {
        skip_spaces();
        if (!ReadDigits(input, &pos, 1, 2, &day)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid DD value in datetime");
        }
        has_day = true;
        break;
      }

      case FormatTokenKind::DDD: {
        skip_spaces();
        if (!ReadDigits(input, &pos, 1, 3, &doy)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid DDD value in datetime");
        }
        has_doy = true;
        break;
      }

      case FormatTokenKind::HH24: {
        skip_spaces();
        if (!ReadDigits(input, &pos, 1, 2, &hour)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid HH24 value in datetime");
        }
        has_hh24 = true;
        break;
      }

      case FormatTokenKind::HH12: {
        skip_spaces();
        if (!ReadDigits(input, &pos, 1, 2, &hour)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid HH12 value in datetime");
        }
        has_hh12 = true;
        break;
      }

      case FormatTokenKind::MI: {
        skip_spaces();
        if (!ReadDigits(input, &pos, 1, 2, &minute)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid MI value in datetime");
        }
        break;
      }

      case FormatTokenKind::SS: {
        skip_spaces();
        if (!ReadDigits(input, &pos, 1, 2, &second)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid SS value in datetime");
        }
        break;
      }

      case FormatTokenKind::MS: {
        skip_spaces();
        int64_t ms = 0;
        size_t nd = 0;
        if (!ReadDigits(input, &pos, 1, 3, &ms, &nd)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid MS value in datetime");
        }
        while (nd < 3) {
          ms *= 10;
          ++nd;
        }
        usec = ms * 1000LL;
        break;
      }

      case FormatTokenKind::US: {
        skip_spaces();
        int64_t us = 0;
        size_t nd = 0;
        if (!ReadDigits(input, &pos, 1, 6, &us, &nd)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid US value in datetime");
        }
        while (nd < 6) {
          us *= 10;
          ++nd;
        }
        usec = us;
        break;
      }

      case FormatTokenKind::AMPM: {
        skip_spaces();
        const std::string_view rem = input.substr(pos);
        if (StartsWithCaseInsensitive(rem, "A.M.")) {
          is_pm = false;
          has_ampm = true;
          pos += 4;
        } else if (StartsWithCaseInsensitive(rem, "P.M.")) {
          is_pm = true;
          has_ampm = true;
          pos += 4;
        } else if (StartsWithCaseInsensitive(rem, "AM")) {
          is_pm = false;
          has_ampm = true;
          pos += 2;
        } else if (StartsWithCaseInsensitive(rem, "PM")) {
          is_pm = true;
          has_ampm = true;
          pos += 2;
        } else {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid AM/PM meridiem in datetime");
        }
        break;
      }

      case FormatTokenKind::TZH: {
        skip_spaces();
        if (pos >= input.size() || (input[pos] != '+' && input[pos] != '-')) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "expected +/- sign for TZH in datetime");
        }
        tz_sign = (input[pos++] == '-') ? -1 : 1;
        if (!ReadDigits(input, &pos, 1, 2, &tz_hour) || tz_hour > 15) {
          return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                               "TZH out of range in datetime");
        }
        break;
      }

      case FormatTokenKind::TZM: {
        if (!ReadDigits(input, &pos, 1, 2, &tz_min) || tz_min > 59) {
          return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                               "TZM out of range in datetime");
        }
        break;
      }

      case FormatTokenKind::OF: {
        skip_spaces();
        if (!ParseTzOffset(input, &pos, &tz_offset_sec)) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "invalid timezone offset for OF in datetime");
        }
        has_of = true;
        break;
      }
    }
  }

  skip_spaces();
  if (pos != input.size()) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "trailing characters in datetime string");
  }

  // Reconcile 12-hour vs 24-hour clock.
  if (has_hh12 && has_hh24) {
    return Status::Error(
        SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION,
        "conflicting HH12 and HH24 fields in datetime template");
  }
  if (has_hh24 && has_ampm) {
    return Status::Error(
        SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION,
        "conflicting HH24 and AM/PM fields in datetime template");
  }
  if (has_hh12) {
    if (hour < 1 || hour > 12) {
      return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                           "hour out of range for 12-hour clock");
    }
    if (has_ampm) {
      if (is_pm && hour < 12) {
        hour += 12;
      } else if (!is_pm && hour == 12) {
        hour = 0;
      }
    }
  } else if (has_hh24 && (hour < 0 || hour > 23)) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "hour out of range for 24-hour clock");
  }

  if (minute < 0 || minute > 59 || second < 0 || second > 59) {
    return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                         "minute or second out of range in datetime");
  }

  // Resolve calendar date when date fields were present.
  int64_t pg_days = 0;
  if (tmpl.has_date) {
    if (!has_year) {
      year = 1;
    } else if (year == 0) {
      return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                           "year 0 does not exist in Gregorian calendar");
    }
    if (has_doy) {
      const int64_t max_doy = IsLeapYear(year) ? 366 : 365;
      if (doy < 1 || doy > max_doy) {
        return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                             "day of year out of range in datetime");
      }
      pg_days = datetime_utils::PgDaysFromCivil(year, 1, 1) + (doy - 1);
    } else {
      if (!has_month) {
        month = 1;
      }
      if (!has_day) {
        day = 1;
      }
      if (month < 1 || month > 12) {
        return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                             "month out of range in datetime");
      }
      const unsigned max_day =
          datetime_utils::DaysInMonth(year, static_cast<unsigned>(month));
      if (day < 1 || day > static_cast<int64_t>(max_day)) {
        return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                             "day out of range in datetime");
      }
      pg_days = datetime_utils::PgDaysFromCivil(
          year, static_cast<unsigned>(month), static_cast<unsigned>(day));
    }
  }

  const int64_t tod_usecs = hour * kUsecsPerHour + minute * kUsecsPerMin +
                            second * kUsecsPerSec + usec;
  const int32_t eff_tz_offset =
      has_of ? tz_offset_sec
             : tz_sign * static_cast<int32_t>(tz_hour * 3600 + tz_min * 60);

  ParsedDatetime res;
  res.kind = tmpl.result_kind;
  switch (res.kind) {
    case JsonPathDatetimeKind::DATE:
      res.value = pg_days;
      break;
    case JsonPathDatetimeKind::TIME:
      res.value = tod_usecs;
      break;
    case JsonPathDatetimeKind::TIMETZ:
      res.value = tod_usecs;
      res.tz_offset_sec = eff_tz_offset;
      break;
    case JsonPathDatetimeKind::TIMESTAMP:
      res.value = pg_days * kUsecsPerDay + tod_usecs;
      break;
    case JsonPathDatetimeKind::TIMESTAMPTZ:
      res.value = pg_days * kUsecsPerDay + tod_usecs -
                  static_cast<int64_t>(eff_tz_offset) * kUsecsPerSec;
      break;
  }
  return res;
}

Result<ParsedDatetime> ParseAutoIsoDatetime(std::string_view input) {
  const std::string_view s = text_utils::TrimAscii(input);
  if (s.empty()) {
    return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                         "datetime format is not recognized: empty string");
  }

  // 1. Strict `YYYY-MM-DD` -> `DATE` (no time component).
  if (s.size() == 10 && s[4] == '-' && s[7] == '-') {
    auto d_res = scalar_cast::ParseDateRaw(s);
    if (d_res.ok()) {
      return ParsedDatetime{JsonPathDatetimeKind::DATE, d_res.value(), 0};
    }
  }

  // 2. Date + time (contains `-` date separator and `T`/` ` time separator):
  //    distinguish `TIMESTAMPTZ` (trailing `Z`/`±HH`) vs `TIMESTAMP` (no tz).
  const size_t sep = s.find_first_of("Tt ");
  if (sep != std::string_view::npos && sep >= 8 && s.find('-') < sep) {
    const std::string_view time_part = s.substr(sep + 1);
    const bool has_tz_marker =
        (time_part.find_first_of("Zz+-") != std::string_view::npos);
    if (has_tz_marker) {
      auto tz_res = scalar_cast::ParseTimestampTzRaw(s, nullptr);
      if (tz_res.ok()) {
        return ParsedDatetime{JsonPathDatetimeKind::TIMESTAMPTZ, tz_res.value(),
                              0};
      }
    } else {
      auto ts_res = scalar_cast::ParseTimestampRaw(s);
      if (ts_res.ok()) {
        return ParsedDatetime{JsonPathDatetimeKind::TIMESTAMP, ts_res.value(),
                              0};
      }
    }
  }

  // 3. Standalone `TIME` / `TIMETZ` (`HH:MM[:SS[.ffffff]][Z|±HH[:MM]]`).
  ParsedDatetime time_dt;
  if (TryParseIsoTimeOrTimeTz(s, &time_dt)) {
    return time_dt;
  }

  return Status::Error(
      SqlState::INVALID_DATETIME_FORMAT,
      "datetime format is not recognized: \"" + std::string(s) + "\"");
}

std::string FormatJsonPathDatetimeIso(const ParsedDatetime& dt, bool use_tz,
                                      const TimeZoneSpec* tz) {
  switch (dt.kind) {
    case JsonPathDatetimeKind::DATE:
      return datetime_utils::FormatIsoDate(dt.value);

    case JsonPathDatetimeKind::TIME:
      return FormatTimeOfDay(dt.value);

    case JsonPathDatetimeKind::TIMETZ:
      return FormatTimeOfDay(dt.value) + FormatTzOffsetSuffix(dt.tz_offset_sec);

    case JsonPathDatetimeKind::TIMESTAMP: {
      const auto [days, tod] = datetime_utils::FloorDivTimestamp(dt.value);
      return datetime_utils::FormatIsoDate(days) + "T" + FormatTimeOfDay(tod);
    }

    case JsonPathDatetimeKind::TIMESTAMPTZ: {
      if (use_tz && tz != nullptr) {
        const LocalTimeInfo local = tz->UtcToLocal(dt.value);
        const auto [days, tod] =
            datetime_utils::FloorDivTimestamp(local.local_pg_usecs);
        return datetime_utils::FormatIsoDate(days) + "T" +
               FormatTimeOfDay(tod) +
               FormatTzOffsetSuffix(local.utc_offset_sec);
      }
      const auto [days, tod] = datetime_utils::FloorDivTimestamp(dt.value);
      return datetime_utils::FormatIsoDate(days) + "T" + FormatTimeOfDay(tod) +
             "+00:00";
    }
  }
  return {};
}

Result<std::optional<int>> CompareJsonPathDatetimes(const ParsedDatetime& lhs,
                                                    const ParsedDatetime& rhs,
                                                    bool use_tz,
                                                    const TimeZoneSpec* tz) {
  auto cmp_i64 = [](int64_t a, int64_t b) -> int {
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
  };

  // Exact same temporal domain: always TZ-independent!
  if (lhs.kind == rhs.kind) {
    if (lhs.kind == JsonPathDatetimeKind::TIMETZ) {
      // PostgreSQL compares `timetz` in UTC first, breaking ties by tz offset.
      const int64_t l_utc =
          lhs.value - static_cast<int64_t>(lhs.tz_offset_sec) * kUsecsPerSec;
      const int64_t r_utc =
          rhs.value - static_cast<int64_t>(rhs.tz_offset_sec) * kUsecsPerSec;
      // PostgreSQL `timetz_cmp` compares UTC instants first, then breaks ties
      // by `zone` (seconds WEST of UTC), which is `-tz_offset_sec`.
      if (l_utc != r_utc) {
        return std::optional<int>(cmp_i64(l_utc, r_utc));
      }
      return std::optional<int>(cmp_i64(rhs.tz_offset_sec, lhs.tz_offset_sec));
    }
    return std::optional<int>(cmp_i64(lhs.value, rhs.value));
  }

  // `DATE` <-> `TIMESTAMP`: TZ-independent (midnight `00:00:00` of the date).
  if ((lhs.kind == JsonPathDatetimeKind::DATE &&
       rhs.kind == JsonPathDatetimeKind::TIMESTAMP) ||
      (lhs.kind == JsonPathDatetimeKind::TIMESTAMP &&
       rhs.kind == JsonPathDatetimeKind::DATE)) {
    const int64_t l_us = (lhs.kind == JsonPathDatetimeKind::DATE)
                             ? (lhs.value * kUsecsPerDay)
                             : lhs.value;
    const int64_t r_us = (rhs.kind == JsonPathDatetimeKind::DATE)
                             ? (rhs.value * kUsecsPerDay)
                             : rhs.value;
    return std::optional<int>(cmp_i64(l_us, r_us));
  }

  // `DATE`/`TIMESTAMP` <-> `TIMESTAMPTZ`: requires session timezone (`*_tz`).
  const bool l_date_or_ts = (lhs.kind == JsonPathDatetimeKind::DATE ||
                             lhs.kind == JsonPathDatetimeKind::TIMESTAMP);
  const bool r_date_or_ts = (rhs.kind == JsonPathDatetimeKind::DATE ||
                             rhs.kind == JsonPathDatetimeKind::TIMESTAMP);
  if ((l_date_or_ts && rhs.kind == JsonPathDatetimeKind::TIMESTAMPTZ) ||
      (r_date_or_ts && lhs.kind == JsonPathDatetimeKind::TIMESTAMPTZ)) {
    if (!use_tz) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "cannot convert value from date/timestamp to timestamptz without "
          "time zone usage; use *_tz function");
    }
    const int64_t l_utc =
        (lhs.kind == JsonPathDatetimeKind::TIMESTAMPTZ)
            ? lhs.value
            : NaiveTimestampToUtc(lhs.kind == JsonPathDatetimeKind::DATE
                                      ? (lhs.value * kUsecsPerDay)
                                      : lhs.value,
                                  tz);
    const int64_t r_utc =
        (rhs.kind == JsonPathDatetimeKind::TIMESTAMPTZ)
            ? rhs.value
            : NaiveTimestampToUtc(rhs.kind == JsonPathDatetimeKind::DATE
                                      ? (rhs.value * kUsecsPerDay)
                                      : rhs.value,
                                  tz);
    return std::optional<int>(cmp_i64(l_utc, r_utc));
  }

  // `TIME` <-> `TIMETZ`: requires session timezone (`*_tz`).
  if ((lhs.kind == JsonPathDatetimeKind::TIME &&
       rhs.kind == JsonPathDatetimeKind::TIMETZ) ||
      (lhs.kind == JsonPathDatetimeKind::TIMETZ &&
       rhs.kind == JsonPathDatetimeKind::TIME)) {
    if (!use_tz) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "cannot convert value from time to timetz without time zone usage; "
          "use *_tz function");
    }
    const int32_t sess_offset =
        (tz != nullptr)
            ? (tz->is_fixed()
                   ? tz->fixed_offset_sec()
                   : tz->UtcToLocal(datetime_utils::CurrentUtcPgUsecs())
                         .utc_offset_sec)
            : 0;
    const ParsedDatetime l_eff =
        (lhs.kind == JsonPathDatetimeKind::TIMETZ)
            ? lhs
            : ParsedDatetime{JsonPathDatetimeKind::TIMETZ, lhs.value,
                             sess_offset};
    const ParsedDatetime r_eff =
        (rhs.kind == JsonPathDatetimeKind::TIMETZ)
            ? rhs
            : ParsedDatetime{JsonPathDatetimeKind::TIMETZ, rhs.value,
                             sess_offset};
    return CompareJsonPathDatetimes(l_eff, r_eff, true, tz);
  }

  // Fundamentally incomparable domains (e.g., `DATE` vs `TIME`) -> `UNKNOWN`.
  return std::optional<int>{std::nullopt};
}

}  // namespace rocksql::datetime_fmt
