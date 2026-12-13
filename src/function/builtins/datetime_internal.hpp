#pragma once

// =============================================================================
// function/builtins/datetime_internal.hpp — Private Date/Time Helpers
// =============================================================================
//
// Shared calendar decomposition and ISO-8601 week/day utilities private to
// `src/function/builtins/datetime*.cpp`.
// =============================================================================

#include <cstdint>
#include <utility>

#include "common/types/value.hpp"

namespace rocksql::function_detail::dt_internal {

struct DecomposedTimestamp {
  int64_t year = 2000;
  unsigned month = 1;
  unsigned day = 1;
  int hour = 0;
  int minute = 0;
  int second = 0;
  int usec = 0;
  int64_t pg_days = 0;
};

[[nodiscard]] inline DecomposedTimestamp DecomposePgTimestamp(
    int64_t pg_usecs) noexcept {
  const auto [days, tod] = datetime_utils::FloorDivTimestamp(pg_usecs);
  DecomposedTimestamp d;
  d.pg_days = days;
  datetime_utils::CivilFromPgDays(days, &d.year, &d.month, &d.day);

  int64_t rem = tod;
  d.hour = static_cast<int>(rem / (3600LL * kUsecsPerSec));
  rem %= (3600LL * kUsecsPerSec);
  d.minute = static_cast<int>(rem / (60LL * kUsecsPerSec));
  rem %= (60LL * kUsecsPerSec);
  d.second = static_cast<int>(rem / kUsecsPerSec);
  d.usec = static_cast<int>(rem % kUsecsPerSec);
  return d;
}

[[nodiscard]] inline DecomposedTimestamp DecomposePgDate(
    int64_t pg_days) noexcept {
  DecomposedTimestamp d;
  d.pg_days = pg_days;
  datetime_utils::CivilFromPgDays(pg_days, &d.year, &d.month, &d.day);
  return d;
}

// Returns PostgreSQL day-of-week (`0 = Sunday .. 6 = Saturday`), using the
// anchor fact that PostgreSQL epoch `2000-01-01` (`pg_days == 0`) was Saturday.
[[nodiscard]] inline int DayOfWeekSun0(int64_t pg_days) noexcept {
  const int64_t r = (pg_days % 7 + 7 + 6) % 7;
  return static_cast<int>(r);
}

// Returns ISO-8601 day-of-week (`1 = Monday .. 7 = Sunday`).
[[nodiscard]] inline int IsoDayOfWeekMon1(int64_t pg_days) noexcept {
  const int dow = DayOfWeekSun0(pg_days);
  return (dow == 0) ? 7 : dow;
}

// Returns 1-based day-of-year (`1..366`).
[[nodiscard]] inline int DayOfYear(int64_t year, int64_t pg_days) noexcept {
  const int64_t jan1 = datetime_utils::PgDaysFromCivil(year, 1, 1);
  return static_cast<int>(pg_days - jan1 + 1);
}

// Computes exact ISO-8601 `(iso_year, iso_week)` via the Thursday-anchor rule:
// every ISO week belongs to the calendar year containing its Thursday.
[[nodiscard]] inline std::pair<int64_t, int> IsoYearAndWeek(
    int64_t pg_days) noexcept {
  const int isodow = IsoDayOfWeekMon1(pg_days);
  const int64_t thu_days = pg_days + (4 - isodow);
  int64_t iso_year = 0;
  unsigned iso_m = 0;
  unsigned iso_d = 0;
  datetime_utils::CivilFromPgDays(thu_days, &iso_year, &iso_m, &iso_d);
  const int64_t iso_jan1 = datetime_utils::PgDaysFromCivil(iso_year, 1, 1);
  const int iso_week = static_cast<int>(1 + (thu_days - iso_jan1) / 7);
  return {iso_year, iso_week};
}

}  // namespace rocksql::function_detail::dt_internal
