#pragma once

// =============================================================================
// common/types/datetime_format.hpp — SQL/JSON & PG Datetime Template Parser
// =============================================================================
//
// Provides shared ISO-8601 auto-recognition and PostgreSQL format-template
// compilation/parsing (`YYYY`, `YY`, `MM`, `MON`/`MONTH`, `DD`, `DDD`,
// `HH24`/`HH12`/`HH`, `MI`, `SS`, `MS`, `US`, `AM`/`PM`, `TZH`, `TZM`, `OF`,
// `FM`, quoted literals) for SQL/JSON `.datetime([template])` and future
// `to_timestamp`/`to_date` builtins.
//
// Lives strictly in Tier 2 (`src/common/types/`) with zero upward dependencies.
// =============================================================================

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"

namespace rocksql {

class TimeZoneSpec;

namespace datetime_fmt {

// Distinguishes the 5 PostgreSQL SQL/JSON `jbvDatetime` temporal domains so
// `.datetime()` preserves exact PG comparison & TZ-immutability rules even
// though RockSQL's SQL type system omits standalone `TIME`/`TIMETZ` columns.
enum class JsonPathDatetimeKind : uint8_t {
  DATE = 0,         // `pg_days` (days since 2000-01-01)
  TIME = 1,         // `usecs` in `[0, 86400 * 1e6]`
  TIMETZ = 2,       // `usecs` in `[0, 86400 * 1e6]` + `tz_offset_sec` (east of UTC)
  TIMESTAMP = 3,    // `usecs` since 2000-01-01 00:00:00 (no timezone)
  TIMESTAMPTZ = 4,  // `usecs` since 2000-01-01 00:00:00 UTC
};

// Compact value payload for a parsed SQL/JSON datetime item.
struct ParsedDatetime {
  JsonPathDatetimeKind kind = JsonPathDatetimeKind::DATE;
  // For `DATE`: `pg_days`; for `TIME`/`TIMETZ`: microseconds of day;
  // for `TIMESTAMP`/`TIMESTAMPTZ`: PG microseconds since 2000-01-01.
  int64_t value = 0;
  // For `TIMETZ` only: timezone offset in seconds east of UTC (e.g. +08:00 ->
  // +28800). Zero for all other kinds.
  int32_t tz_offset_sec = 0;
};

// One compiled token in a PostgreSQL datetime format template.
enum class FormatTokenKind : uint8_t {
  LITERAL = 0,
  YYYY,
  YY,
  MM,
  MON,
  MONTH,
  DD,
  DDD,
  HH24,
  HH12,
  MI,
  SS,
  MS,
  US,
  AMPM,
  TZH,
  TZM,
  OF,
};

struct FormatToken {
  FormatTokenKind kind = FormatTokenKind::LITERAL;
  bool fill_mode = false;  // Preceded by `FM` modifier
  std::string literal;     // Non-empty only for `LITERAL`
};

// Precompiled PostgreSQL datetime format template stored inside
// `CompiledJsonPath::datetime_templates` so invalid templates fail at
// `::jsonpath` parse time and runtime evaluation never re-parses the format.
struct CompiledDatetimeTemplate {
  std::vector<FormatToken> tokens;
  bool has_date = false;
  bool has_time = false;
  bool has_tz = false;
  JsonPathDatetimeKind result_kind = JsonPathDatetimeKind::DATE;
};

// Compiles a PostgreSQL datetime format template (for `.datetime("fmt")`).
// Rejects empty or field-less templates with
// `INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION` (`22031`).
[[nodiscard]] Result<CompiledDatetimeTemplate> ParseDatetimeTemplate(
    std::string_view fmt);

// Parses `input` against precompiled `tmpl`, enforcing calendar validity and
// returning `INVALID_DATETIME_FORMAT` (`22007`) / `DATETIME_FIELD_OVERFLOW`
// (`22008`) on mismatch or out-of-range fields.
[[nodiscard]] Result<ParsedDatetime> ParseDatetimeWithTemplate(
    std::string_view input, const CompiledDatetimeTemplate& tmpl);

// Auto-detects and parses an ISO-8601 date/time/timestamp/timestamptz string
// (for `.datetime()` with no template argument) in PostgreSQL's priority order:
//   DATE -> TIMESTAMPTZ -> TIMESTAMP -> TIMETZ -> TIME.
[[nodiscard]] Result<ParsedDatetime> ParseAutoIsoDatetime(
    std::string_view input);

// Formats a `ParsedDatetime` back to canonical ISO-8601 text (used when a
// `.datetime()` item is returned directly by `jsonb_path_query` or `.string()`).
// When `use_tz` is true and `tz != nullptr`, `TIMESTAMPTZ` values are rendered
// in the session timezone rather than UTC (`+00:00`).
[[nodiscard]] std::string FormatJsonPathDatetimeIso(
    const ParsedDatetime& dt, bool use_tz = false,
    const TimeZoneSpec* tz = nullptr);

// Compares two SQL/JSON datetime items. Returns:
//   - `std::optional<int>` (`<0`, `0`, `>0`) when comparable,
//   - `std::nullopt` when the two temporal domains are fundamentally
//     incomparable (e.g., `DATE` vs `TIME`, or `TIME` vs `TIMESTAMP`),
//   - `Status` error (`22023`) when comparison requires a session timezone
//     (`DATE`/`TIMESTAMP` vs `TIMESTAMPTZ`, or `TIME` vs `TIMETZ`) and
//     `use_tz == false` (immutable non-`_tz` function).
[[nodiscard]] Result<std::optional<int>> CompareJsonPathDatetimes(
    const ParsedDatetime& lhs, const ParsedDatetime& rhs, bool use_tz,
    const TimeZoneSpec* tz);

}  // namespace datetime_fmt
}  // namespace rocksql
