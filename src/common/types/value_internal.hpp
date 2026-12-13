#pragma once

// =============================================================================
// common/types/value_internal.hpp — Private Cross-TU Helpers for `common/types/value*.cpp`
// =============================================================================
//
// Declares internal constants, ASCII utilities, and cross-domain parser /
// formatter entry points shared strictly among the four split `Value`
// translation units:
//   - `src/common/types/value.cpp`              (core `Value` methods & `CastTo`)
//   - `src/common/types/value_datetime.cpp`     (civil calendar, temporal & interval)
//   - `src/common/types/value_numeric_cast.cpp` (numeric/float/int/uuid/bytea casts)
//   - `src/common/types/value_composite.cpp`    (`ARRAY` / `STRUCT` text I/O)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/common/types/value.hpp` or any file
//   outside `src/common/types/value*.cpp`. External consumers depend strictly on
//   `common/types/value.hpp`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql::value_detail {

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
// ASCII Character, String & Numeric-Type Normalization Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr bool IsAsciiWhitespace(char ch) noexcept {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' ||
         ch == '\v';
}

[[nodiscard]] constexpr bool IsAsciiDigit(char ch) noexcept {
  return ch >= '0' && ch <= '9';
}

[[nodiscard]] constexpr char ToLowerAscii(char ch) noexcept {
  return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

[[nodiscard]] inline std::string_view TrimAsciiWhitespace(
    std::string_view sv) noexcept {
  while (!sv.empty() && IsAsciiWhitespace(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && IsAsciiWhitespace(sv.back())) {
    sv.remove_suffix(1);
  }
  return sv;
}

[[nodiscard]] inline bool EqualsIgnoreCaseAscii(std::string_view a,
                                                std::string_view b) noexcept {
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

// Normalizes unparameterized `LogicalType{TypeId::NUMERIC}` (precision == 0)
// to the default `NUMERIC(18, 6)` specification.
[[nodiscard]] inline LogicalType NormalizeNumericType(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

// Euclidean (floor) division splitting signed `pg_usecs` into `(pg_days,
// time_of_day_usecs)` so pre-2000 timestamps such as `1999-12-31 23:59:59.25`
// map to `pg_days = -1` and non-negative `time_usecs` in `[0, kUsecsPerDay)`.
[[nodiscard]] constexpr std::pair<int64_t, int64_t> FloorDivTimestamp(
    int64_t pg_usecs) noexcept {
  int64_t days = pg_usecs / kUsecsPerDay;
  int64_t rem = pg_usecs % kUsecsPerDay;
  if (rem < 0) {
    rem += kUsecsPerDay;
    days -= 1;
  }
  return {days, rem};
}

// -----------------------------------------------------------------------------
// Cross-TU Entry Points (Datetime, Numeric/UUID/Bytea, Composite)
// -----------------------------------------------------------------------------

// Implemented in `value_datetime.cpp`.
[[nodiscard]] std::string FormatIsoDate(int64_t pg_days);
[[nodiscard]] std::string FormatPgInterval(const PgInterval& iv);
[[nodiscard]] Result<Value> ParseIntervalText(std::string_view raw);

// Implemented in `value_numeric_cast.cpp`.
[[nodiscard]] std::string FormatPgUuid(const PgUuid& uuid);
[[nodiscard]] Result<Value> ParseUuidText(std::string_view raw);
[[nodiscard]] std::string FormatPgBytea(std::string_view bytes);
[[nodiscard]] Result<Value> ParseByteaText(std::string_view raw);

// Implemented in `value_composite.cpp`.
[[nodiscard]] std::string FormatArrayPgText(const std::vector<Value>& elems,
                                            const TimeZoneSpec* tz);
[[nodiscard]] std::string FormatStructPgText(const std::vector<Value>& fields,
                                             const TimeZoneSpec* tz);
[[nodiscard]] Result<Value> ParseArrayTextRec(const LogicalType& array_type,
                                              std::string_view raw,
                                              uint8_t depth,
                                              const TimeZoneSpec* tz);
[[nodiscard]] Result<Value> ParseStructTextRec(const LogicalType& struct_type,
                                               std::string_view raw,
                                               uint8_t depth,
                                               const TimeZoneSpec* tz);

}  // namespace rocksql::value_detail
