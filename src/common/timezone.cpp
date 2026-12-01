// =============================================================================
// common/timezone.cpp — Thread-Safe Offset & RFC 8536 IANA TZif Timezone Engine
// =============================================================================
//
// Implements PostgreSQL-compatible timezone resolution without external
// third-party timezone libraries:
//   1. Civil-calendar helpers (Howard Hinnant's proleptic Gregorian algorithms)
//      used to evaluate trailing POSIX TZ DST rules for future years.
//   2. RFC 8536 `TZif` v1/v2/v3 binary file parser reading OS zoneinfo files
//      (`/var/db/timezone/zoneinfo` on macOS, `/usr/share/zoneinfo` on Linux,
//      or `$TZDIR`), cached process-wide behind a `std::shared_mutex`.
//   3. Fixed-offset, PostgreSQL numeric-hour, POSIX `UTC+/-N`, and standard
//      abbreviation parsers matching PostgreSQL conventions.
//   4. Bidirectional `UtcToLocal` and DST-aware `LocalToUtc` conversions.
// =============================================================================

#include "common/timezone.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocksql {
namespace {

// Maximum PostgreSQL UTC offset magnitude: `15:59:59` (`57599` seconds).
constexpr int32_t kMaxUtcOffsetSec = 15 * 3600 + 59 * 60 + 59;

// Thread-local active timezone pointer (`nullptr` resolves to UTC).
thread_local const TimeZoneSpec* g_thread_timezone = nullptr;

// -----------------------------------------------------------------------------
// ASCII & Endian Helpers
// -----------------------------------------------------------------------------

std::string_view TrimWs(std::string_view sv) noexcept {
  while (!sv.empty() &&
         (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' ||
          sv.front() == '\r')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() &&
         (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' ||
          sv.back() == '\r')) {
    sv.remove_suffix(1);
  }
  return sv;
}

std::string ToUpperAscii(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char ch : sv) {
    out.push_back((ch >= 'a' && ch <= 'z')
                      ? static_cast<char>(ch - 'a' + 'A')
                      : ch);
  }
  return out;
}

bool IsAsciiDigit(char ch) noexcept {
  return ch >= '0' && ch <= '9';
}

uint32_t ReadBe32(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24) |
         (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

int32_t ReadBeI32(const uint8_t* p) noexcept {
  return static_cast<int32_t>(ReadBe32(p));
}

int64_t ReadBeI64(const uint8_t* p) noexcept {
  const uint64_t hi = ReadBe32(p);
  const uint64_t lo = ReadBe32(p + 4);
  return static_cast<int64_t>((hi << 32) | lo);
}

// -----------------------------------------------------------------------------
// Proleptic Gregorian Calendar Helpers (for POSIX TZ Footer DST Evaluation)
// -----------------------------------------------------------------------------

constexpr bool IsLeapYear(int64_t year) noexcept {
  return (year % 4 == 0) && (year % 100 != 0 || year % 400 == 0);
}

// Days since Unix epoch `1970-01-01` for civil date `(year, month 1..12, day)`.
constexpr int64_t UnixDaysFromCivil(int64_t y, unsigned m,
                                    unsigned d) noexcept {
  y -= (m <= 2) ? 1 : 0;
  const int64_t era = (y >= 0 ? y : y - 399) / 400;
  const unsigned yoe = static_cast<unsigned>(y - era * 400);
  const unsigned doy = (153 * (m + (m > 2 ? -3u : 9u)) + 2) / 5 + d - 1;
  const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + static_cast<int64_t>(doe) - 719468;
}

// Civil year corresponding to Unix day number `z` (days since `1970-01-01`).
constexpr int64_t CivilYearFromUnixDays(int64_t z) noexcept {
  z += 719468;
  const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const unsigned doe = static_cast<unsigned>(z - era * 146097);
  const unsigned yoe =
      (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  int64_t y = static_cast<int64_t>(yoe) + era * 400;
  const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const unsigned mp = (5 * doy + 2) / 153;
  const unsigned m = mp + (mp < 10 ? 3 : -9);
  y += (m <= 2) ? 1 : 0;
  return y;
}

// Day of week (`0 = Sunday .. 6 = Saturday`) for Unix day number `z`.
// `1970-01-01` was Thursday (`4`).
constexpr int WeekdayFromUnixDays(int64_t z) noexcept {
  int w = static_cast<int>((z + 4) % 7);
  if (w < 0) {
    w += 7;
  }
  return w;
}

constexpr int DaysInMonth(int64_t year, int month) noexcept {
  constexpr int kDays[12] = {31, 28, 31, 30, 31, 30,
                             31, 31, 30, 31, 30, 31};
  if (month == 2 && IsLeapYear(year)) {
    return 29;
  }
  return kDays[month - 1];
}

// Computes the local Unix seconds of a POSIX `ChangeRule` inside `year`.
int64_t EvalPosixChangeLocalUnixSec(
    const TimeZoneSpec::PosixRule::ChangeRule& rule, int64_t year) noexcept {
  int64_t day_num = 0;

  switch (rule.kind) {
    case TimeZoneSpec::PosixRule::ChangeRule::Kind::MONTH_WEEK_DAY: {
      const int64_t first_of_month =
          UnixDaysFromCivil(year, static_cast<unsigned>(rule.month), 1);
      const int first_dow = WeekdayFromUnixDays(first_of_month);
      int day_offset = (rule.dow - first_dow + 7) % 7;
      day_offset += (rule.week - 1) * 7;

      // Week `5` means the LAST occurrence of `dow` in the month.
      const int dim = DaysInMonth(year, rule.month);
      while (day_offset + 1 > dim) {
        day_offset -= 7;
      }
      day_num = first_of_month + day_offset;
      break;
    }

    case TimeZoneSpec::PosixRule::ChangeRule::Kind::JULIAN_NO_LEAP: {
      // 1..365 excluding Feb 29 (day 60 is always March 1).
      int zero_based = rule.julian_day - 1;
      if (IsLeapYear(year) && rule.julian_day >= 60) {
        ++zero_based;
      }
      day_num = UnixDaysFromCivil(year, 1, 1) + zero_based;
      break;
    }

    case TimeZoneSpec::PosixRule::ChangeRule::Kind::JULIAN_ZERO: {
      // 0..365 including Feb 29.
      day_num = UnixDaysFromCivil(year, 1, 1) + rule.julian_day;
      break;
    }

    case TimeZoneSpec::PosixRule::ChangeRule::Kind::NONE:
      return 0;
  }

  return day_num * 86400LL + static_cast<int64_t>(rule.time_sec);
}

// -----------------------------------------------------------------------------
// POSIX TZ String Parser (RFC 8536 Trailing Footer)
// -----------------------------------------------------------------------------

bool ParseUnsignedInt(std::string_view sv, size_t* pos, int* out,
                      size_t max_digits = 4) noexcept {
  size_t start = *pos;
  size_t end = start;
  while (end < sv.size() && (end - start) < max_digits &&
         IsAsciiDigit(sv[end])) {
    ++end;
  }
  if (end == start) {
    return false;
  }
  int val = 0;
  auto [ptr, ec] = std::from_chars(sv.data() + start, sv.data() + end, val);
  if (ec != std::errc{} || ptr != sv.data() + end) {
    return false;
  }
  *pos = end;
  *out = val;
  return true;
}

bool ParsePosixAbbr(std::string_view sv, size_t* pos, std::string* out) {
  if (*pos >= sv.size()) {
    return false;
  }
  if (sv[*pos] == '<') {
    ++(*pos);
    const size_t start = *pos;
    while (*pos < sv.size() && sv[*pos] != '>') {
      ++(*pos);
    }
    if (*pos >= sv.size() || *pos == start) {
      return false;
    }
    *out = std::string(sv.substr(start, *pos - start));
    ++(*pos);  // consume '>'
    return true;
  }

  const size_t start = *pos;
  while (*pos < sv.size() &&
         ((sv[*pos] >= 'A' && sv[*pos] <= 'Z') ||
          (sv[*pos] >= 'a' && sv[*pos] <= 'z'))) {
    ++(*pos);
  }
  if (*pos - start < 3) {
    return false;
  }
  *out = std::string(sv.substr(start, *pos - start));
  return true;
}

// Parses a POSIX offset `[+|-]hh[:mm[:ss]]` (note: in POSIX TZ syntax, `+5`
// means 5 hours WEST of UTC, i.e. `-18000` seconds east of UTC).
bool ParsePosixOffset(std::string_view sv, size_t* pos,
                      int32_t* out_east_sec) noexcept {
  if (*pos >= sv.size()) {
    return false;
  }
  bool posix_negative = false;
  if (sv[*pos] == '+') {
    ++(*pos);
  } else if (sv[*pos] == '-') {
    posix_negative = true;
    ++(*pos);
  }

  int hh = 0;
  int mm = 0;
  int ss = 0;
  if (!ParseUnsignedInt(sv, pos, &hh, 3)) {
    return false;
  }
  if (*pos < sv.size() && sv[*pos] == ':') {
    ++(*pos);
    if (!ParseUnsignedInt(sv, pos, &mm, 2) || mm > 59) {
      return false;
    }
    if (*pos < sv.size() && sv[*pos] == ':') {
      ++(*pos);
      if (!ParseUnsignedInt(sv, pos, &ss, 2) || ss > 59) {
        return false;
      }
    }
  }

  const int64_t mag =
      static_cast<int64_t>(hh) * 3600 + static_cast<int64_t>(mm) * 60 + ss;
  if (mag > 167 * 3600) {
    return false;
  }
  // POSIX sign is inverted relative to ISO UTC+east.
  *out_east_sec =
      posix_negative ? static_cast<int32_t>(mag) : -static_cast<int32_t>(mag);
  return true;
}

bool ParsePosixChangeRule(std::string_view sv, size_t* pos,
                          TimeZoneSpec::PosixRule::ChangeRule* out) noexcept {
  if (*pos >= sv.size()) {
    return false;
  }

  if (sv[*pos] == 'M' || sv[*pos] == 'm') {
    ++(*pos);
    int m = 0;
    int w = 0;
    int d = 0;
    if (!ParseUnsignedInt(sv, pos, &m, 2) || m < 1 || m > 12) {
      return false;
    }
    if (*pos >= sv.size() || sv[*pos] != '.') {
      return false;
    }
    ++(*pos);
    if (!ParseUnsignedInt(sv, pos, &w, 1) || w < 1 || w > 5) {
      return false;
    }
    if (*pos >= sv.size() || sv[*pos] != '.') {
      return false;
    }
    ++(*pos);
    if (!ParseUnsignedInt(sv, pos, &d, 1) || d < 0 || d > 6) {
      return false;
    }
    out->kind = TimeZoneSpec::PosixRule::ChangeRule::Kind::MONTH_WEEK_DAY;
    out->month = m;
    out->week = w;
    out->dow = d;
  } else if (sv[*pos] == 'J' || sv[*pos] == 'j') {
    ++(*pos);
    int j = 0;
    if (!ParseUnsignedInt(sv, pos, &j, 3) || j < 1 || j > 365) {
      return false;
    }
    out->kind = TimeZoneSpec::PosixRule::ChangeRule::Kind::JULIAN_NO_LEAP;
    out->julian_day = j;
  } else if (IsAsciiDigit(sv[*pos])) {
    int j = 0;
    if (!ParseUnsignedInt(sv, pos, &j, 3) || j < 0 || j > 365) {
      return false;
    }
    out->kind = TimeZoneSpec::PosixRule::ChangeRule::Kind::JULIAN_ZERO;
    out->julian_day = j;
  } else {
    return false;
  }

  out->time_sec = 7200;  // Default 02:00:00
  if (*pos < sv.size() && sv[*pos] == '/') {
    ++(*pos);
    bool neg = false;
    if (*pos < sv.size() && (sv[*pos] == '-' || sv[*pos] == '+')) {
      neg = (sv[*pos] == '-');
      ++(*pos);
    }
    int hh = 0;
    int mm = 0;
    int ss = 0;
    if (!ParseUnsignedInt(sv, pos, &hh, 3)) {
      return false;
    }
    if (*pos < sv.size() && sv[*pos] == ':') {
      ++(*pos);
      if (!ParseUnsignedInt(sv, pos, &mm, 2) || mm > 59) {
        return false;
      }
      if (*pos < sv.size() && sv[*pos] == ':') {
        ++(*pos);
        if (!ParseUnsignedInt(sv, pos, &ss, 2) || ss > 59) {
          return false;
        }
      }
    }
    const int32_t mag = hh * 3600 + mm * 60 + ss;
    out->time_sec = neg ? -mag : mag;
  }

  return true;
}

TimeZoneSpec::PosixRule ParsePosixTzFooter(std::string_view raw) {
  TimeZoneSpec::PosixRule rule;
  raw = TrimWs(raw);
  if (raw.empty()) {
    return rule;
  }

  size_t pos = 0;
  if (!ParsePosixAbbr(raw, &pos, &rule.std_abbr)) {
    return rule;
  }
  if (!ParsePosixOffset(raw, &pos, &rule.std_offset_sec)) {
    return rule;
  }

  if (pos == raw.size()) {
    rule.valid = true;
    rule.has_dst = false;
    return rule;
  }

  if (!ParsePosixAbbr(raw, &pos, &rule.dst_abbr)) {
    return rule;
  }
  rule.has_dst = true;

  // Optional DST offset defaults to 1 hour ahead of standard time.
  if (pos < raw.size() && raw[pos] != ',') {
    if (!ParsePosixOffset(raw, &pos, &rule.dst_offset_sec)) {
      return TimeZoneSpec::PosixRule{};
    }
  } else {
    rule.dst_offset_sec = rule.std_offset_sec + 3600;
  }

  if (pos >= raw.size() || raw[pos] != ',') {
    return TimeZoneSpec::PosixRule{};
  }
  ++pos;
  if (!ParsePosixChangeRule(raw, &pos, &rule.dst_start)) {
    return TimeZoneSpec::PosixRule{};
  }
  if (pos >= raw.size() || raw[pos] != ',') {
    return TimeZoneSpec::PosixRule{};
  }
  ++pos;
  if (!ParsePosixChangeRule(raw, &pos, &rule.dst_end)) {
    return TimeZoneSpec::PosixRule{};
  }

  if (pos != raw.size()) {
    return TimeZoneSpec::PosixRule{};
  }

  rule.valid = true;
  return rule;
}

// Evaluates a parsed POSIX TZ footer rule at UTC Unix second `utc_unix_sec`.
bool EvalPosixRuleAtUtc(const TimeZoneSpec::PosixRule& rule,
                        int64_t utc_unix_sec, int32_t* out_offset_sec,
                        bool* out_is_dst, std::string* out_abbr) noexcept {
  if (!rule.valid) {
    return false;
  }
  if (!rule.has_dst) {
    *out_offset_sec = rule.std_offset_sec;
    *out_is_dst = false;
    if (out_abbr != nullptr) {
      *out_abbr = rule.std_abbr;
    }
    return true;
  }

  // Approximate local year using standard offset, then evaluate DST transition
  // instants across `{year - 1, year, year + 1}` so southern-hemisphere or
  // extended-hour (`/-1`, `/25`) rules crossing Dec 31 / Jan 1 never pick the
  // wrong calendar year's transition.
  const int64_t approx_local = utc_unix_sec + rule.std_offset_sec;
  int64_t approx_days = approx_local / 86400LL;
  if (approx_local % 86400LL < 0) {
    --approx_days;
  }
  const int64_t year = CivilYearFromUnixDays(approx_days);

  struct PosixTransition {
    int64_t utc_sec = 0;
    bool enters_dst = false;
  };
  std::array<PosixTransition, 6> events{};
  size_t idx = 0;
  for (int64_t y = year - 1; y <= year + 1; ++y) {
    // `dst_start` is specified in standard local time; `dst_end` is specified
    // in daylight local time.
    events[idx++] = PosixTransition{
        EvalPosixChangeLocalUnixSec(rule.dst_start, y) - rule.std_offset_sec,
        true};
    events[idx++] = PosixTransition{
        EvalPosixChangeLocalUnixSec(rule.dst_end, y) - rule.dst_offset_sec,
        false};
  }
  std::sort(events.begin(), events.end(),
            [](const PosixTransition& a, const PosixTransition& b) noexcept {
              return a.utc_sec < b.utc_sec;
            });

  bool in_dst = !events.front().enters_dst;
  for (const PosixTransition& ev : events) {
    if (utc_unix_sec >= ev.utc_sec) {
      in_dst = ev.enters_dst;
    } else {
      break;
    }
  }

  *out_offset_sec = in_dst ? rule.dst_offset_sec : rule.std_offset_sec;
  *out_is_dst = in_dst;
  if (out_abbr != nullptr) {
    *out_abbr = in_dst ? rule.dst_abbr : rule.std_abbr;
  }
  return true;
}

// -----------------------------------------------------------------------------
// RFC 8536 TZif Binary File Parser
// -----------------------------------------------------------------------------

// Parses one TZif block (32-bit v1 block if `is_64bit == false`, or 64-bit
// v2/v3 block if `is_64bit == true`) starting at `data + offset`.
bool ParseTzifBlock(const std::vector<uint8_t>& buf, size_t offset,
                    bool is_64bit, std::vector<TimeZoneSpec::Transition>* trans,
                    std::vector<TimeZoneSpec::LocalType>* types,
                    size_t* out_end_offset) {
  if (offset + 44 > buf.size()) {
    return false;
  }
  if (std::memcmp(buf.data() + offset, "TZif", 4) != 0) {
    return false;
  }

  const uint8_t* hdr = buf.data() + offset;
  const uint32_t isutcnt = ReadBe32(hdr + 20);
  const uint32_t isstdcnt = ReadBe32(hdr + 24);
  const uint32_t leapcnt = ReadBe32(hdr + 28);
  const uint32_t timecnt = ReadBe32(hdr + 32);
  const uint32_t typecnt = ReadBe32(hdr + 36);
  const uint32_t charcnt = ReadBe32(hdr + 40);

  if (typecnt == 0 || timecnt > 100'000 || typecnt > 1024 ||
      charcnt > 65536 || leapcnt > 10'000) {
    return false;
  }

  const size_t time_size = is_64bit ? 8u : 4u;
  const size_t leap_entry_size = is_64bit ? 12u : 8u;

  size_t pos = offset + 44;
  const size_t need = static_cast<size_t>(timecnt) * (time_size + 1u) +
                      static_cast<size_t>(typecnt) * 6u +
                      static_cast<size_t>(charcnt) +
                      static_cast<size_t>(leapcnt) * leap_entry_size +
                      static_cast<size_t>(isstdcnt) +
                      static_cast<size_t>(isutcnt);
  if (pos + need > buf.size()) {
    return false;
  }

  const size_t times_off = pos;
  pos += static_cast<size_t>(timecnt) * time_size;
  const size_t type_idx_off = pos;
  pos += static_cast<size_t>(timecnt);
  const size_t ttinfo_off = pos;
  pos += static_cast<size_t>(typecnt) * 6u;
  const size_t abbr_off = pos;
  pos += static_cast<size_t>(charcnt);
  pos += static_cast<size_t>(leapcnt) * leap_entry_size;
  pos += static_cast<size_t>(isstdcnt);
  pos += static_cast<size_t>(isutcnt);

  *out_end_offset = pos;

  if (trans == nullptr || types == nullptr) {
    return true;
  }

  trans->clear();
  trans->reserve(timecnt);
  for (uint32_t i = 0; i < timecnt; ++i) {
    const uint8_t idx = buf[type_idx_off + i];
    if (idx >= typecnt) {
      return false;
    }
    const int64_t t =
        is_64bit ? ReadBeI64(buf.data() + times_off + i * 8u)
                 : static_cast<int64_t>(
                       ReadBeI32(buf.data() + times_off + i * 4u));
    trans->push_back(TimeZoneSpec::Transition{t, idx});
  }

  types->clear();
  types->reserve(typecnt);
  for (uint32_t i = 0; i < typecnt; ++i) {
    const uint8_t* rec = buf.data() + ttinfo_off + i * 6u;
    const int32_t utoff = ReadBeI32(rec);
    if (utoff == std::numeric_limits<int32_t>::min()) {
      return false;
    }
    const bool isdst = (rec[4] != 0);
    const uint8_t desig = rec[5];

    std::string abbr;
    if (desig < charcnt) {
      const char* s = reinterpret_cast<const char*>(buf.data() + abbr_off + desig);
      const size_t max_len = charcnt - desig;
      const void* nul = std::memchr(s, '\0', max_len);
      const size_t len =
          nul ? static_cast<size_t>(static_cast<const char*>(nul) - s)
              : max_len;
      abbr.assign(s, len);
    }

    types->push_back(TimeZoneSpec::LocalType{utoff, isdst, std::move(abbr)});
  }

  return true;
}

bool IsSafeZoneName(std::string_view name) noexcept {
  if (name.empty() || name.size() > 128 || name.front() == '/' ||
      name.front() == '\\' || name.find('\0') != std::string_view::npos ||
      name.find("..") != std::string_view::npos ||
      name.find('\\') != std::string_view::npos) {
    return false;
  }
  return true;
}

std::shared_ptr<const TimeZoneSpec> TryLoadSystemTzif(
    std::string_view zone_name) {
  if (!IsSafeZoneName(zone_name)) {
    return nullptr;
  }

  std::vector<std::string> roots;
  if (const char* tzdir = std::getenv("TZDIR"); tzdir != nullptr && *tzdir) {
    roots.emplace_back(tzdir);
  }
  roots.emplace_back("/var/db/timezone/zoneinfo");
  roots.emplace_back("/usr/share/zoneinfo");

  std::vector<uint8_t> bytes;
  for (const std::string& root : roots) {
    std::string path = root + "/" + std::string(zone_name);
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
      continue;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 44 || sz > 2 * 1024 * 1024) {
      continue;
    }
    ifs.seekg(0, std::ios::beg);
    bytes.resize(static_cast<size_t>(sz));
    if (ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
      break;
    }
    bytes.clear();
  }

  if (bytes.size() < 44 || std::memcmp(bytes.data(), "TZif", 4) != 0) {
    return nullptr;
  }

  const char version = static_cast<char>(bytes[4]);
  std::vector<TimeZoneSpec::Transition> transitions;
  std::vector<TimeZoneSpec::LocalType> types;
  TimeZoneSpec::PosixRule footer;

  if (version == '2' || version == '3' || version == '4') {
    // Skip the v1 32-bit compatibility block and parse the v2/v3 64-bit block.
    size_t v1_end = 0;
    if (!ParseTzifBlock(bytes, 0, /*is_64bit=*/false, nullptr, nullptr,
                        &v1_end)) {
      return nullptr;
    }
    size_t v2_end = 0;
    if (!ParseTzifBlock(bytes, v1_end, /*is_64bit=*/true, &transitions, &types,
                        &v2_end)) {
      return nullptr;
    }

    // Parse trailing `\n<POSIX-TZ-string>\n` footer if present.
    if (v2_end + 2 <= bytes.size() && bytes[v2_end] == '\n') {
      const char* fstart = reinterpret_cast<const char*>(bytes.data() + v2_end + 1);
      const size_t rem = bytes.size() - (v2_end + 1);
      const void* nl = std::memchr(fstart, '\n', rem);
      const size_t flen =
          nl ? static_cast<size_t>(static_cast<const char*>(nl) - fstart) : rem;
      footer = ParsePosixTzFooter(std::string_view(fstart, flen));
    }
  } else {
    size_t v1_end = 0;
    if (!ParseTzifBlock(bytes, 0, /*is_64bit=*/false, &transitions, &types,
                        &v1_end)) {
      return nullptr;
    }
  }

  return TimeZoneSpec::MakeTzif(std::string(zone_name), std::move(transitions),
                                std::move(types), std::move(footer));
}

// -----------------------------------------------------------------------------
// Fixed Offset & Abbreviation Parsing
// -----------------------------------------------------------------------------

// Parses an ISO-8601 signed offset: `(+|-)HH`, `(+|-)HH:MM`, `(+|-)HH:MM:SS`,
// `(+|-)HHMM`, or `(+|-)HHMMSS`. Returns seconds east of UTC.
bool ParseIsoOffset(std::string_view s, int32_t* out_offset_sec) noexcept {
  if (s.size() < 2 || (s.front() != '+' && s.front() != '-')) {
    return false;
  }
  const bool neg = (s.front() == '-');
  s.remove_prefix(1);

  int hh = 0;
  int mm = 0;
  int ss = 0;

  if (s.find(':') != std::string_view::npos) {
    size_t pos = 0;
    if (!ParseUnsignedInt(s, &pos, &hh, 2) || pos >= s.size() ||
        s[pos] != ':') {
      return false;
    }
    ++pos;
    if (!ParseUnsignedInt(s, &pos, &mm, 2) || mm > 59) {
      return false;
    }
    if (pos < s.size()) {
      if (s[pos] != ':') {
        return false;
      }
      ++pos;
      if (!ParseUnsignedInt(s, &pos, &ss, 2) || ss > 59) {
        return false;
      }
    }
    if (pos != s.size()) {
      return false;
    }
  } else {
    for (char ch : s) {
      if (!IsAsciiDigit(ch)) {
        return false;
      }
    }
    if (s.size() == 1 || s.size() == 2) {
      size_t pos = 0;
      if (!ParseUnsignedInt(s, &pos, &hh, 2) || pos != s.size()) {
        return false;
      }
    } else if (s.size() == 4) {
      size_t p1 = 0;
      size_t p2 = 2;
      if (!ParseUnsignedInt(s, &p1, &hh, 2) ||
          !ParseUnsignedInt(s, &p2, &mm, 2) || mm > 59) {
        return false;
      }
    } else if (s.size() == 6) {
      size_t p1 = 0;
      size_t p2 = 2;
      size_t p3 = 4;
      if (!ParseUnsignedInt(s, &p1, &hh, 2) ||
          !ParseUnsignedInt(s, &p2, &mm, 2) ||
          !ParseUnsignedInt(s, &p3, &ss, 2) || mm > 59 || ss > 59) {
        return false;
      }
    } else {
      return false;
    }
  }

  const int32_t mag = hh * 3600 + mm * 60 + ss;
  if (mag > kMaxUtcOffsetSec) {
    return false;
  }
  *out_offset_sec = neg ? -mag : mag;
  return true;
}

// Looks up common PostgreSQL fixed timezone abbreviations (case-insensitive).
bool LookupStandardAbbr(std::string_view upper,
                        int32_t* out_offset_sec) noexcept {
  static const std::unordered_map<std::string_view, int32_t> kAbbrs = {
      {"UTC", 0},
      {"GMT", 0},
      {"Z", 0},
      {"UCT", 0},
      {"WET", 0},
      {"WEST", 3600},
      {"BST", 3600},
      {"CET", 3600},
      {"CEST", 7200},
      {"EET", 7200},
      {"EEST", 10800},
      {"MSK", 10800},
      {"IST", 5 * 3600 + 30 * 60},
      {"SGT", 8 * 3600},
      {"HKT", 8 * 3600},
      {"CST8", 8 * 3600},
      {"JST", 9 * 3600},
      {"KST", 9 * 3600},
      {"AEST", 10 * 3600},
      {"AEDT", 11 * 3600},
      {"NZST", 12 * 3600},
      {"NZDT", 13 * 3600},
      {"AST", -4 * 3600},
      {"ADT", -3 * 3600},
      {"EST", -5 * 3600},
      {"EDT", -4 * 3600},
      {"CST", -6 * 3600},
      {"CDT", -5 * 3600},
      {"MST", -7 * 3600},
      {"MDT", -6 * 3600},
      {"PST", -8 * 3600},
      {"PDT", -7 * 3600},
      {"AKST", -9 * 3600},
      {"AKDT", -8 * 3600},
      {"HST", -10 * 3600},
  };

  if (const auto it = kAbbrs.find(upper); it != kAbbrs.end()) {
    *out_offset_sec = it->second;
    return true;
  }
  return false;
}

// Process-wide cache of resolved `TimeZoneSpec`s protected by a shared mutex.
struct TimeZoneCache {
  std::shared_mutex mu;
  std::unordered_map<std::string, std::shared_ptr<const TimeZoneSpec>> entries;
};

TimeZoneCache& GlobalTzCache() {
  static TimeZoneCache cache;
  return cache;
}

}  // namespace

// =============================================================================
// TimeZoneSpec Implementation
// =============================================================================

std::shared_ptr<const TimeZoneSpec> TimeZoneSpec::MakeFixed(
    std::string canonical_name, int32_t offset_sec, std::string abbr) {
  auto spec = std::make_shared<TimeZoneSpec>();
  spec->name_ = std::move(canonical_name);
  spec->is_fixed_ = true;
  spec->fixed_offset_sec_ = offset_sec;
  spec->fixed_abbr_ = std::move(abbr);
  return spec;
}

std::shared_ptr<const TimeZoneSpec> TimeZoneSpec::MakeTzif(
    std::string canonical_name, std::vector<Transition> transitions,
    std::vector<LocalType> types, PosixRule posix_footer) {
  auto spec = std::make_shared<TimeZoneSpec>();
  spec->name_ = std::move(canonical_name);
  spec->is_fixed_ = false;
  spec->transitions_ = std::move(transitions);
  spec->types_ = std::move(types);
  spec->posix_footer_ = std::move(posix_footer);
  return spec;
}

void TimeZoneSpec::LookupUtcUnixSec(int64_t utc_unix_sec,
                                    int32_t* out_offset_sec, bool* out_is_dst,
                                    std::string* out_abbr) const noexcept {
  if (is_fixed_) {
    *out_offset_sec = fixed_offset_sec_;
    *out_is_dst = false;
    if (out_abbr != nullptr) {
      *out_abbr = fixed_abbr_;
    }
    return;
  }

  if (types_.empty()) {
    *out_offset_sec = 0;
    *out_is_dst = false;
    if (out_abbr != nullptr) {
      *out_abbr = "UTC";
    }
    return;
  }

  // If `utc_unix_sec` lies at or past the last explicit transition and a valid
  // POSIX TZ footer exists, evaluate the POSIX rule for accurate future DST.
  if (posix_footer_.valid &&
      (transitions_.empty() ||
       utc_unix_sec >= transitions_.back().utc_unix_sec)) {
    if (EvalPosixRuleAtUtc(posix_footer_, utc_unix_sec, out_offset_sec,
                           out_is_dst, out_abbr)) {
      return;
    }
  }

  if (transitions_.empty() ||
      utc_unix_sec < transitions_.front().utc_unix_sec) {
    // Before the first recorded transition: RFC 8536 specifies the first
    // non-DST `ttinfo` entry (or `types_[0]` if none).
    const LocalType* chosen = &types_[0];
    for (const LocalType& lt : types_) {
      if (!lt.is_dst) {
        chosen = &lt;
        break;
      }
    }
    *out_offset_sec = chosen->utc_offset_sec;
    *out_is_dst = chosen->is_dst;
    if (out_abbr != nullptr) {
      *out_abbr = chosen->abbr;
    }
    return;
  }

  // Binary search for the last transition `t <= utc_unix_sec`.
  auto it = std::upper_bound(
      transitions_.begin(), transitions_.end(), utc_unix_sec,
      [](int64_t val, const Transition& tr) { return val < tr.utc_unix_sec; });
  --it;

  const LocalType& lt = types_[it->type_idx];
  *out_offset_sec = lt.utc_offset_sec;
  *out_is_dst = lt.is_dst;
  if (out_abbr != nullptr) {
    *out_abbr = lt.abbr;
  }
}

LocalTimeInfo TimeZoneSpec::UtcToLocal(int64_t utc_pg_usecs) const noexcept {
  // Floor-divide to Unix seconds so negative sub-second timestamps round toward
  // -infinity consistently with wall-clock seconds.
  int64_t pg_sec = utc_pg_usecs / kUsecsPerSec;
  if (utc_pg_usecs % kUsecsPerSec < 0) {
    --pg_sec;
  }
  const int64_t utc_unix_sec = pg_sec + kPgEpochUnixSec;

  int32_t offset_sec = 0;
  bool is_dst = false;
  std::string abbr;
  LookupUtcUnixSec(utc_unix_sec, &offset_sec, &is_dst, &abbr);

  LocalTimeInfo info;
  const int64_t off_usecs = static_cast<int64_t>(offset_sec) * kUsecsPerSec;
  int64_t local_usecs = 0;
  if (__builtin_add_overflow(utc_pg_usecs, off_usecs, &local_usecs)) {
    local_usecs = (off_usecs >= 0) ? std::numeric_limits<int64_t>::max()
                                   : std::numeric_limits<int64_t>::min();
  }
  info.local_pg_usecs = local_usecs;
  info.utc_offset_sec = offset_sec;
  info.is_dst = is_dst;
  info.abbr = std::move(abbr);
  return info;
}

int64_t TimeZoneSpec::LocalToUtc(int64_t local_pg_usecs) const noexcept {
  if (is_fixed_) {
    const int64_t off_usecs =
        static_cast<int64_t>(fixed_offset_sec_) * kUsecsPerSec;
    int64_t utc_usecs = 0;
    if (__builtin_sub_overflow(local_pg_usecs, off_usecs, &utc_usecs)) {
      return (off_usecs >= 0) ? std::numeric_limits<int64_t>::min()
                              : std::numeric_limits<int64_t>::max();
    }
    return utc_usecs;
  }

  int64_t local_pg_sec = local_pg_usecs / kUsecsPerSec;
  int64_t sub_usec = local_pg_usecs % kUsecsPerSec;
  if (sub_usec < 0) {
    sub_usec += kUsecsPerSec;
    --local_pg_sec;
  }
  const int64_t local_unix_sec = local_pg_sec + kPgEpochUnixSec;

  // Probe the zone's active offset 1 day before and 1 day after the nominal
  // timestamp to discover the two offsets bracketing any nearby DST transition.
  int32_t off_before = 0;
  int32_t off_after = 0;
  bool dst_before = false;
  bool dst_after = false;
  LookupUtcUnixSec(local_unix_sec - 86400LL, &off_before, &dst_before, nullptr);
  LookupUtcUnixSec(local_unix_sec + 86400LL, &off_after, &dst_after, nullptr);

  // Check whether the candidate UTC instants map back to `local_unix_sec`.
  auto verifies = [&](int32_t off) noexcept {
    const int64_t cand_utc = local_unix_sec - off;
    int32_t actual_off = 0;
    bool actual_dst = false;
    LookupUtcUnixSec(cand_utc, &actual_off, &actual_dst, nullptr);
    return actual_off == off;
  };

  const bool ok_before = verifies(off_before);
  const bool ok_after = (off_after != off_before) && verifies(off_after);

  int32_t chosen_off = off_before;
  if (ok_before && ok_after) {
    // Fall-back ambiguous fold (e.g. 01:30 occurs twice): PostgreSQL selects
    // the post-transition (standard / smaller) offset (`off_after`).
    chosen_off = off_after;
  } else if (ok_after) {
    chosen_off = off_after;
  } else if (ok_before) {
    chosen_off = off_before;
  } else {
    // Spring-forward nonexistent gap (e.g. 02:30 skipped when clocks jump
    // 02:00 -> 03:00): advance using pre-transition offset (`off_before`),
    // matching PostgreSQL (`2026-03-08 02:30` -> `03:30-04`).
    chosen_off = off_before;
  }

  const int64_t utc_unix_sec = local_unix_sec - chosen_off;
  int64_t scaled_sec = 0;
  int64_t out_usecs = 0;
  if (__builtin_mul_overflow(utc_unix_sec - kPgEpochUnixSec, kUsecsPerSec,
                             &scaled_sec) ||
      __builtin_add_overflow(scaled_sec, sub_usec, &out_usecs)) {
    return (utc_unix_sec >= kPgEpochUnixSec)
               ? std::numeric_limits<int64_t>::max()
               : std::numeric_limits<int64_t>::min();
  }
  return out_usecs;
}

// =============================================================================
// Public Resolution, Formatting & ScopedTimeZone APIs
// =============================================================================

const std::shared_ptr<const TimeZoneSpec>& UtcTimeZone() {
  static const std::shared_ptr<const TimeZoneSpec> kUtc =
      TimeZoneSpec::MakeFixed("UTC", 0, "UTC");
  return kUtc;
}

bool ParseInlineTzSuffix(std::string_view suffix,
                         int32_t* out_offset_sec) noexcept {
  suffix = TrimWs(suffix);
  if (suffix.empty()) {
    return false;
  }

  if (suffix == "Z" || suffix == "z") {
    *out_offset_sec = 0;
    return true;
  }

  if (suffix.front() == '+' || suffix.front() == '-') {
    return ParseIsoOffset(suffix, out_offset_sec);
  }

  const std::string upper = ToUpperAscii(suffix);
  return LookupStandardAbbr(upper, out_offset_sec);
}

Result<std::shared_ptr<const TimeZoneSpec>> ResolveTimeZone(
    std::string_view raw_spec) {
  const std::string_view spec = TrimWs(raw_spec);
  if (spec.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "invalid value for parameter \"TimeZone\": \"\"");
  }

  // Fast-path lookup in process-wide cache.
  {
    TimeZoneCache& cache = GlobalTzCache();
    std::shared_lock<std::shared_mutex> lock(cache.mu);
    if (const auto it = cache.entries.find(std::string(spec));
        it != cache.entries.end()) {
      return it->second;
    }
  }

  std::shared_ptr<const TimeZoneSpec> resolved;
  const std::string upper = ToUpperAscii(spec);

  // 1. Canonical UTC / GMT aliases.
  if (upper == "UTC" || upper == "GMT" || upper == "Z" || upper == "ETC/UTC" ||
      upper == "ETC/GMT") {
    resolved = UtcTimeZone();
  }

  // 2. ISO signed numeric offset (`+08:00`, `-05:30`, `+08`, `-0400`).
  if (!resolved && (spec.front() == '+' || spec.front() == '-')) {
    int32_t offset_sec = 0;
    if (ParseIsoOffset(spec, &offset_sec)) {
      resolved = TimeZoneSpec::MakeFixed(std::string(spec), offset_sec, "");
    }
  }

  // 3. Bare numeric hours (`SET TIME ZONE 8`, `SET TIME ZONE -5.5`).
  if (!resolved) {
    bool looks_numeric = true;
    size_t start = (spec.front() == '+' || spec.front() == '-') ? 1u : 0u;
    bool seen_digit = false;
    bool seen_dot = false;
    for (size_t i = start; i < spec.size(); ++i) {
      if (IsAsciiDigit(spec[i])) {
        seen_digit = true;
      } else if (spec[i] == '.' && !seen_dot) {
        seen_dot = true;
      } else {
        looks_numeric = false;
        break;
      }
    }
    if (looks_numeric && seen_digit) {
      double hours = 0.0;
      std::string_view num_sv = (spec.front() == '+') ? spec.substr(1) : spec;
      auto [ptr, ec] = std::from_chars(num_sv.data(),
                                       num_sv.data() + num_sv.size(), hours);
      if (ec == std::errc{} && ptr == num_sv.data() + num_sv.size() &&
          std::isfinite(hours) && std::abs(hours) <= 24.0) {
        const int64_t secs = std::llround(hours * 3600.0);
        if (secs >= -kMaxUtcOffsetSec && secs <= kMaxUtcOffsetSec) {
          resolved = TimeZoneSpec::MakeFixed(
              FormatPgUtcOffset(static_cast<int32_t>(secs)),
              static_cast<int32_t>(secs), "");
        }
      }
    }
  }

  // 4. POSIX `UTC+N` / `GMT+N` / `UTC-N` / `GMT-N` (note: POSIX sign is
  //    inverted relative to ISO: `UTC+8` = 8h west = `-08:00`).
  if (!resolved && (upper.starts_with("UTC+") || upper.starts_with("UTC-") ||
                    upper.starts_with("GMT+") || upper.starts_with("GMT-"))) {
    int32_t iso_sec = 0;
    if (ParseIsoOffset(spec.substr(3), &iso_sec)) {
      const int32_t posix_east = -iso_sec;
      resolved = TimeZoneSpec::MakeFixed(std::string(spec), posix_east,
                                         std::string(upper.substr(0, 3)));
    }
  }

  // 5. Try IANA `TZif` database first for named zones (e.g. `Asia/Shanghai`,
  //    `America/New_York`, `Europe/London`, `Etc/GMT-8`, `EST5EDT`).
  if (!resolved) {
    resolved = TryLoadSystemTzif(spec);
  }

  // 6. Standard PostgreSQL fixed abbreviations (`PST`, `EST`, `CET`, `JST`...).
  if (!resolved) {
    int32_t offset_sec = 0;
    if (LookupStandardAbbr(upper, &offset_sec)) {
      resolved =
          TimeZoneSpec::MakeFixed(std::string(spec), offset_sec, upper);
    }
  }

  // 7. Generic POSIX TZ string fallback (e.g. `EST5EDT,M3.2.0,M11.1.0`).
  //    Enforce `kMaxUtcOffsetSec` on user-supplied POSIX offsets (whereas TZif
  //    footers may legitimately carry wider historical offsets).
  if (!resolved) {
    TimeZoneSpec::PosixRule posix = ParsePosixTzFooter(spec);
    const bool offsets_in_range =
        posix.valid &&
        std::abs(static_cast<int64_t>(posix.std_offset_sec)) <=
            kMaxUtcOffsetSec &&
        (!posix.has_dst ||
         std::abs(static_cast<int64_t>(posix.dst_offset_sec)) <=
             kMaxUtcOffsetSec);
    if (offsets_in_range) {
      if (!posix.has_dst) {
        resolved = TimeZoneSpec::MakeFixed(
            std::string(spec), posix.std_offset_sec, posix.std_abbr);
      } else {
        std::vector<TimeZoneSpec::LocalType> types;
        types.push_back(TimeZoneSpec::LocalType{posix.std_offset_sec, false,
                                                posix.std_abbr});
        types.push_back(TimeZoneSpec::LocalType{posix.dst_offset_sec, true,
                                                posix.dst_abbr});
        resolved = TimeZoneSpec::MakeTzif(std::string(spec), {},
                                          std::move(types), std::move(posix));
      }
    }
  }

  if (!resolved) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "time zone \"{}\" not recognized", spec);
  }

  {
    TimeZoneCache& cache = GlobalTzCache();
    std::unique_lock<std::shared_mutex> lock(cache.mu);
    cache.entries.emplace(std::string(spec), resolved);
  }

  return resolved;
}

std::string FormatPgUtcOffset(int32_t offset_sec) {
  const bool neg = (offset_sec < 0);
  const int64_t mag = neg ? -static_cast<int64_t>(offset_sec)
                          : static_cast<int64_t>(offset_sec);
  const int64_t hh = mag / 3600;
  const int64_t mm = (mag % 3600) / 60;
  const int64_t ss = mag % 60;

  char buf[32];
  int len = 0;
  if (ss != 0) {
    len = std::snprintf(buf, sizeof(buf), "%c%02lld:%02lld:%02lld",
                        neg ? '-' : '+', static_cast<long long>(hh),
                        static_cast<long long>(mm), static_cast<long long>(ss));
  } else if (mm != 0) {
    len = std::snprintf(buf, sizeof(buf), "%c%02lld:%02lld", neg ? '-' : '+',
                        static_cast<long long>(hh), static_cast<long long>(mm));
  } else {
    len = std::snprintf(buf, sizeof(buf), "%c%02lld", neg ? '-' : '+',
                        static_cast<long long>(hh));
  }
  return std::string(buf, static_cast<size_t>(len));
}

const TimeZoneSpec* CurrentTimeZone() noexcept {
  return (g_thread_timezone != nullptr) ? g_thread_timezone
                                        : UtcTimeZone().get();
}

ScopedTimeZone::ScopedTimeZone(const TimeZoneSpec* tz) noexcept
    : prev_(g_thread_timezone) {
  g_thread_timezone = (tz != nullptr) ? tz : UtcTimeZone().get();
}

ScopedTimeZone::~ScopedTimeZone() noexcept {
  g_thread_timezone = prev_;
}

}  // namespace rocksql
