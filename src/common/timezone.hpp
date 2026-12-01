#pragma once

// =============================================================================
// common/timezone.hpp — Thread-Safe Offset & RFC 8536 IANA TZif Timezone Engine
// =============================================================================
//
// Zero-dependency PostgreSQL-compatible timezone resolution and conversion:
//   - Fixed numeric offsets (`+08`, `+08:00`, `-05:30`, `+05:45:15`, `-0400`,
//     numeric hours `8` / `-5`, `UTC+8`, `GMT-5`)
//   - Standard abbreviations (`UTC`, `GMT`, `Z`, `PST`, `PDT`, `EST`, `EDT`,
//     `CST`, `CDT`, `MST`, `MDT`, `CET`, `CEST`, `JST`, `IST`, `AEST`, `AEDT`)
//   - Full IANA Timezone Database (`RFC 8536` `TZif` v1/v2/v3 binary files read
//     from `$TZDIR`, `/var/db/timezone/zoneinfo` on macOS, or
//     `/usr/share/zoneinfo` on Linux), including trailing POSIX TZ footer rules
//     for future years beyond the last explicit transition timestamp.
//
// Concurrency & Async Safety:
//   - Resolved `TimeZoneSpec` instances are immutable and cached process-wide
//     behind a `std::shared_mutex`.
//   - `ScopedTimeZone` installs an active `const TimeZoneSpec*` in thread-local
//     storage for worker-thread execution (defaulting to UTC when unset).
//   - Callers on shared Asio `io_context` threads MUST pass `const TimeZoneSpec*`
//     explicitly rather than holding `ScopedTimeZone` across `co_await`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/status.hpp"

namespace rocksql {

// Constants bridging PostgreSQL's `2000-01-01 00:00:00` epoch and Unix's
// `1970-01-01 00:00:00` epoch (`10957` days = `946684800` seconds).
inline constexpr int64_t kPgEpochUnixSec = 946'684'800LL;
inline constexpr int64_t kUsecsPerSec = 1'000'000LL;
inline constexpr int64_t kUsecsPerDay = 86'400LL * kUsecsPerSec;

// Resolved local wall-clock instant plus active UTC offset & abbreviation.
struct LocalTimeInfo {
  int64_t local_pg_usecs = 0;
  int32_t utc_offset_sec = 0;  // Seconds east of UTC (e.g. +28800 for +08:00)
  bool is_dst = false;
  std::string abbr;
};

// Immutable resolved timezone specification (fixed offset or IANA `TZif`).
class TimeZoneSpec {
 public:
  // Single transition entry parsed from an RFC 8536 `TZif` table.
  struct Transition {
    int64_t utc_unix_sec = 0;
    uint8_t type_idx = 0;
  };

  // Local time type record (`ttinfo`) from an RFC 8536 `TZif` table.
  struct LocalType {
    int32_t utc_offset_sec = 0;
    bool is_dst = false;
    std::string abbr;
  };

  // Optional trailing POSIX TZ rule (e.g. `EST5EDT,M3.2.0,M11.1.0`) used for
  // timestamps beyond the last explicit `TZif` transition.
  struct PosixRule {
    struct ChangeRule {
      enum class Kind { NONE, MONTH_WEEK_DAY, JULIAN_NO_LEAP, JULIAN_ZERO };
      Kind kind = Kind::NONE;
      int month = 0;       // 1..12 (MONTH_WEEK_DAY)
      int week = 0;        // 1..5, where 5 = last weekday of month
      int dow = 0;         // 0=Sun..6=Sat
      int julian_day = 0;  // 1..365 or 0..365
      int32_t time_sec = 7200;  // Default 02:00:00 local time
    };

    bool valid = false;
    std::string std_abbr;
    int32_t std_offset_sec = 0;  // Seconds EAST of UTC (sign already inverted!)
    bool has_dst = false;
    std::string dst_abbr;
    int32_t dst_offset_sec = 0;
    ChangeRule dst_start;
    ChangeRule dst_end;
  };

  // Constructs a fixed-offset timezone specification.
  static std::shared_ptr<const TimeZoneSpec> MakeFixed(
      std::string canonical_name, int32_t offset_sec, std::string abbr = "");

  // Constructs an IANA `TZif`-backed timezone specification.
  static std::shared_ptr<const TimeZoneSpec> MakeTzif(
      std::string canonical_name, std::vector<Transition> transitions,
      std::vector<LocalType> types, PosixRule posix_footer);

  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] bool is_fixed() const noexcept { return is_fixed_; }
  [[nodiscard]] int32_t fixed_offset_sec() const noexcept {
    return fixed_offset_sec_;
  }

  // Returns the active `(utc_offset_sec, is_dst, abbr)` and local wall-clock
  // PG microseconds corresponding to the UTC instant `utc_pg_usecs`.
  [[nodiscard]] LocalTimeInfo UtcToLocal(int64_t utc_pg_usecs) const noexcept;

  // Converts a local wall-clock PG timestamp `local_pg_usecs` in this timezone
  // into a UTC PG timestamp (`TIMESTAMPTZ`), handling normal times, DST
  // spring-forward gaps (advances by pre-transition offset per PG), and DST
  // fall-back ambiguous folds (selects post-transition standard offset per PG).
  [[nodiscard]] int64_t LocalToUtc(int64_t local_pg_usecs) const noexcept;

 private:
  void LookupUtcUnixSec(int64_t utc_unix_sec, int32_t* out_offset_sec,
                        bool* out_is_dst, std::string* out_abbr) const noexcept;

  std::string name_;
  bool is_fixed_ = true;
  int32_t fixed_offset_sec_ = 0;
  std::string fixed_abbr_;
  std::vector<Transition> transitions_;
  std::vector<LocalType> types_;
  PosixRule posix_footer_;
};

// Returns the singleton UTC `TimeZoneSpec` (`offset_sec = 0`, `name = "UTC"`).
[[nodiscard]] const std::shared_ptr<const TimeZoneSpec>& UtcTimeZone();

// Resolves a PostgreSQL timezone specification string (IANA name like
// `'Asia/Shanghai'` / `'America/New_York'`, numeric offset like `'+08:00'` /
// `'-05:30'` / `'+08'` / `'8'`, abbreviation like `'EST'` / `'PST'` / `'UTC'`,
// or POSIX `'UTC+8'`) into an immutable cached `TimeZoneSpec`.
// Rejects unknown zones or path-traversal attempts with `22023`
// (`INVALID_PARAMETER_VALUE`).
[[nodiscard]] Result<std::shared_ptr<const TimeZoneSpec>> ResolveTimeZone(
    std::string_view spec);

// Parses an inline timezone offset or abbreviation suffix at the end of a
// `TIMESTAMPTZ` text literal (`Z`, `+08`, `+08:00`, `-05:30:15`, `+0800`,
// `UTC`, `GMT`, `EST`, `PST`, etc.) into seconds east of UTC.
// Returns `false` if `suffix` is not a valid inline timezone suffix.
[[nodiscard]] bool ParseInlineTzSuffix(std::string_view suffix,
                                       int32_t* out_offset_sec) noexcept;

// Formats a UTC offset in seconds east of UTC using PostgreSQL's canonical ISO
// offset format (`+00`, `+08`, `-05`, `+05:30`, `+05:30:15`).
[[nodiscard]] std::string FormatPgUtcOffset(int32_t offset_sec);

// Returns the currently active thread-local `TimeZoneSpec` (defaults to UTC
// when no `ScopedTimeZone` guard is active on this thread).
[[nodiscard]] const TimeZoneSpec* CurrentTimeZone() noexcept;

// RAII guard binding `tz` (falling back to UTC if `nullptr`) as the active
// thread-local timezone for the current execution scope, restoring the
// previous timezone upon destruction.
class ScopedTimeZone {
 public:
  explicit ScopedTimeZone(const TimeZoneSpec* tz) noexcept;
  explicit ScopedTimeZone(const std::shared_ptr<const TimeZoneSpec>& tz) noexcept
      : ScopedTimeZone(tz.get()) {}
  ~ScopedTimeZone() noexcept;

  ScopedTimeZone(const ScopedTimeZone&) = delete;
  ScopedTimeZone& operator=(const ScopedTimeZone&) = delete;
  ScopedTimeZone(ScopedTimeZone&&) = delete;
  ScopedTimeZone& operator=(ScopedTimeZone&&) = delete;

 private:
  const TimeZoneSpec* prev_ = nullptr;
};

}  // namespace rocksql
