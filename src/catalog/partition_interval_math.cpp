// =============================================================================
// catalog/partition_interval_math.cpp — Canonical RANGE Bucket Math & Naming
// =============================================================================
//
// Implements UTC-canonical temporal alignment, Euclidean 128-bit integer bucket
// alignment, retention cutoff checks, and 63-byte collision-resistant naming
// using strictly public `datetime_utils`, `KeyCodec`, and `HashBytes64` APIs.
// =============================================================================

#include "catalog/partition_interval_math.hpp"

#include <charconv>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "common/base/hash_utils.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

constexpr int64_t kUsecsPerSecond = 1'000'000LL;
constexpr int64_t kUsecsPerMinute = 60LL * kUsecsPerSecond;
constexpr int64_t kUsecsPerHour = 60LL * kUsecsPerMinute;
constexpr int64_t kUsecsPerDay = 24LL * kUsecsPerHour;

// PostgreSQL's documented `NAMEDATALEN - 1` identifier byte limit.
constexpr size_t kMaxPgIdentifierBytes = 63;

// PostgreSQL `DATE` civil year bounds (`4713 BC` through `5874897 AD`).
constexpr int64_t kMinPgDateYear = -4712;
constexpr int64_t kMaxPgDateYear = 5874897;

// PostgreSQL `TIMESTAMP` / `TIMESTAMPTZ` civil year bounds (`4713 BC` through
// `294276 AD`).
constexpr int64_t kMinPgTimestampYear = -4712;
constexpr int64_t kMaxPgTimestampYear = 294276;

std::string_view TrimAscii(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                         sv.front() == '\n' || sv.front() == '\r')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                         sv.back() == '\n' || sv.back() == '\r')) {
    sv.remove_suffix(1);
  }
  return sv;
}

bool IsTemporalPartitionKey(TypeId id) noexcept {
  return id == TypeId::DATE || id == TypeId::TIMESTAMP ||
         id == TypeId::TIMESTAMPTZ;
}

bool IsIntegerPartitionKey(TypeId id) noexcept {
  return id == TypeId::INT4 || id == TypeId::INT8;
}

// Euclidean floor division `floor(a / step)` for strictly positive `step > 0`.
// Unlike C++ truncated division (`a / step`), Euclidean floor division keeps
// negative values inside `[lo, lo + step)` without shrinking the bucket around
// zero (e.g., `FloorDivI128(-1, 10) == -1`, yielding `[-10, 0)`).
Int128 FloorDivI128(Int128 a, Int128 step) noexcept {
  Int128 q = a / step;
  const Int128 r = a % step;
  if (r < 0) {
    --q;
  }
  return q;
}

// Formats a proleptic Gregorian year into an identifier-safe ASCII segment:
//   - Positive years (`year >= 1`): zero-padded at least 4 digits (`"2026"`).
//   - Zero/negative years (`year <= 0`, i.e., `1 BC` = `0`, `2 BC` = `-1`):
//     prefixed with `"bc"` followed by astronomical-to-BC year `1 - year`
//     (`"bc0001"` for 1 BC), avoiding hyphens inside SQL identifiers.
std::string FormatIdentifierYear(int64_t year) {
  if (year > 0) {
    return fmt::format("{:04d}", year);
  }
  const uint64_t bc_year =
      uint64_t{1} + (uint64_t{0} - static_cast<uint64_t>(year));
  return fmt::format("bc{:04d}", bc_year);
}

// Formats a signed 64-bit integer lower bound into an identifier-safe tag
// (`"0"`, `"1000"`, or `"m1000"` for negative values). Computes unsigned
// two's-complement negation so `INT64_MIN` never invokes signed UB.
std::string FormatIdentifierInt64(int64_t lo) {
  if (lo < 0) {
    const uint64_t mag = uint64_t{0} - static_cast<uint64_t>(lo);
    return "m" + std::to_string(mag);
  }
  return std::to_string(lo);
}

// Encodes `[lower_val, upper_val)` into a `PartitionBoundSpec` with canonical
// `KeyCodec::EncodeValueAsc` bytes and attaches `canonical_tag`.
ComputedPartitionBucket BuildBucketResult(Value lower_val, Value upper_val,
                                          std::string canonical_tag) {
  ComputedPartitionBucket out;
  out.lower_val = std::move(lower_val);
  out.upper_val = std::move(upper_val);

  PartitionBoundDatum lower_datum;
  lower_datum.kind = PartitionBoundKind::VALUE;
  KeyCodec::EncodeValueAsc(out.lower_val, &lower_datum.encoded_asc_key);
  lower_datum.typed_value = out.lower_val;

  PartitionBoundDatum upper_datum;
  upper_datum.kind = PartitionBoundKind::VALUE;
  KeyCodec::EncodeValueAsc(out.upper_val, &upper_datum.encoded_asc_key);
  upper_datum.typed_value = out.upper_val;

  out.bound_spec.is_default = false;
  out.bound_spec.range_lower.push_back(std::move(lower_datum));
  out.bound_spec.range_upper.push_back(std::move(upper_datum));
  out.canonical_tag = std::move(canonical_tag);
  return out;
}

// Converts an aligned month count since `2000-01-01` (`0` = Jan 2000) into
// civil `(year, month)` and PostgreSQL days since `2000-01-01`, checking year
// bounds to guard against arithmetic overflow.
Result<std::pair<int64_t, std::pair<int64_t, unsigned>>> PgDaysFromMonthIndex(
    Int128 month_index, int64_t min_year, int64_t max_year) {
  const Int128 year_offset = FloorDivI128(month_index, 12);
  const Int128 month_zero_based = month_index - year_offset * 12;
  const Int128 year_i128 = Int128{2000} + year_offset;

  if (year_i128 < min_year || year_i128 > max_year) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "partition bucket date out of supported range");
  }

  const int64_t year = static_cast<int64_t>(year_i128);
  const unsigned month = static_cast<unsigned>(month_zero_based) + 1U;
  const int64_t pg_days = datetime_utils::PgDaysFromCivil(year, month, 1U);
  return std::make_pair(pg_days, std::make_pair(year, month));
}

// Formats a temporal bucket tag according to the interval granularity so tags
// stay compact (`2026`, `202603`, `20260315`, `20260315_14`, etc.) while
// uniquely identifying every distinct bucket boundary.
std::string FormatTemporalBucketTag(int64_t pg_days, int64_t tod_usecs,
                                    const PgInterval& iv, Int128 step_usecs) {
  int64_t year = 0;
  unsigned month = 0;
  unsigned day = 0;
  datetime_utils::CivilFromPgDays(pg_days, &year, &month, &day);

  const std::string y_str = FormatIdentifierYear(year);
  if (iv.months > 0) {
    if (iv.months % 12 == 0 && month == 1 && day == 1 && tod_usecs == 0) {
      return y_str;
    }
    return fmt::format("{}{:02}", y_str, month);
  }

  if (step_usecs % kUsecsPerDay == 0 && tod_usecs == 0) {
    return fmt::format("{}{:02}{:02}", y_str, month, day);
  }

  const int64_t hour = tod_usecs / kUsecsPerHour;
  const int64_t rem_hour = tod_usecs % kUsecsPerHour;
  const int64_t minute = rem_hour / kUsecsPerMinute;
  const int64_t rem_min = rem_hour % kUsecsPerMinute;
  const int64_t second = rem_min / kUsecsPerSecond;
  const int64_t usec = rem_min % kUsecsPerSecond;

  if (step_usecs % kUsecsPerHour == 0 && minute == 0 && second == 0 &&
      usec == 0) {
    return fmt::format("{}{:02}{:02}_{:02}", y_str, month, day, hour);
  }
  if (step_usecs % kUsecsPerMinute == 0 && second == 0 && usec == 0) {
    return fmt::format("{}{:02}{:02}_{:02}{:02}", y_str, month, day, hour,
                       minute);
  }
  if (step_usecs % kUsecsPerSecond == 0 && usec == 0) {
    return fmt::format("{}{:02}{:02}_{:02}{:02}{:02}", y_str, month, day,
                       hour, minute, second);
  }
  return fmt::format("{}{:02}{:02}_{:02}{:02}{:02}_{:06}", y_str, month, day,
                     hour, minute, second, usec);
}

// Validates that `pg_days` falls inside PostgreSQL's `DATE` range and fits in
// `int32_t`.
Status CheckDateDaysRange(Int128 pg_days) {
  static const int64_t kMinPgDays =
      datetime_utils::PgDaysFromCivil(kMinPgDateYear, 1U, 1U);
  static const int64_t kMaxPgDays =
      datetime_utils::PgDaysFromCivil(kMaxPgDateYear, 12U, 31U);

  if (pg_days < Int128{kMinPgDays} || pg_days > Int128{kMaxPgDays} ||
      pg_days < Int128{std::numeric_limits<int32_t>::min()} ||
      pg_days > Int128{std::numeric_limits<int32_t>::max()}) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "partition bucket DATE bound out of range");
  }
  return Status::Ok();
}

// Validates that `pg_usecs` falls inside PostgreSQL's `TIMESTAMP` range and
// fits in `int64_t`.
Status CheckTimestampUsecsRange(Int128 pg_usecs) {
  static const Int128 kMinTsUsecs =
      Int128{datetime_utils::PgDaysFromCivil(kMinPgTimestampYear, 1U, 1U)} *
      Int128{kUsecsPerDay};
  static const Int128 kMaxTsUsecs =
      (Int128{datetime_utils::PgDaysFromCivil(kMaxPgTimestampYear, 12U, 31U)} +
       Int128{1}) *
          Int128{kUsecsPerDay} -
      Int128{1};

  if (pg_usecs < kMinTsUsecs || pg_usecs > kMaxTsUsecs ||
      pg_usecs < Int128{std::numeric_limits<int64_t>::min()} ||
      pg_usecs > Int128{std::numeric_limits<int64_t>::max()}) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "partition bucket TIMESTAMP bound out of range");
  }
  return Status::Ok();
}

// Computes the `(lo_days, hi_days)` bucket for a `DATE` key with an optional
// forward bucket offset (`0` for the key's own bucket).
Result<ComputedPartitionBucket> ComputeDateBucketWithOffset(
    int64_t pg_days, const PartitionIntervalValue& interval,
    uint32_t bucket_offset) {
  const PgInterval& iv = interval.time_interval;
  Int128 lo_days = 0;
  Int128 hi_days = 0;
  Int128 step_usecs = 0;

  if (iv.months > 0) {
    if (iv.days != 0 || iv.usecs != 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "partition_interval cannot mix months with days or "
                           "time components");
    }

    int64_t year = 0;
    unsigned month = 0;
    unsigned day = 0;
    datetime_utils::CivilFromPgDays(pg_days, &year, &month, &day);

    const Int128 total_months =
        (Int128{year} - Int128{2000}) * Int128{12} + Int128{month - 1U};
    const Int128 step_months = Int128{iv.months};
    const Int128 base_bucket = FloorDivI128(total_months, step_months);
    const Int128 lo_months =
        (base_bucket + Int128{bucket_offset}) * step_months;
    const Int128 hi_months = lo_months + step_months;

    auto lo_res =
        PgDaysFromMonthIndex(lo_months, kMinPgDateYear, kMaxPgDateYear);
    if (!lo_res.ok()) {
      return lo_res.status();
    }
    auto hi_res =
        PgDaysFromMonthIndex(hi_months, kMinPgDateYear, kMaxPgDateYear);
    if (!hi_res.ok()) {
      return hi_res.status();
    }

    lo_days = lo_res.value().first;
    hi_days = hi_res.value().first;
  } else {
    if (iv.usecs != 0 || iv.days <= 0) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "DATE partition_interval must be a positive whole number of days "
          "or months");
    }

    const Int128 step_days = Int128{iv.days};
    const Int128 base_bucket = FloorDivI128(Int128{pg_days}, step_days);
    lo_days = (base_bucket + Int128{bucket_offset}) * step_days;
    hi_days = lo_days + step_days;
    step_usecs = step_days * Int128{kUsecsPerDay};
  }

  if (const Status st = CheckDateDaysRange(lo_days); !st.ok()) {
    return st;
  }
  if (const Status st = CheckDateDaysRange(hi_days); !st.ok()) {
    return st;
  }

  const int32_t lo_i32 = static_cast<int32_t>(lo_days);
  const int32_t hi_i32 = static_cast<int32_t>(hi_days);
  std::string tag = FormatTemporalBucketTag(lo_i32, 0, iv, step_usecs);
  return BuildBucketResult(Value::MakeDate(lo_i32), Value::MakeDate(hi_i32),
                           std::move(tag));
}

// Computes the `(lo_usecs, hi_usecs)` bucket for a `TIMESTAMP` or `TIMESTAMPTZ`
// key with an optional forward bucket offset (`0` for the key's own bucket).
Result<ComputedPartitionBucket> ComputeTimestampBucketWithOffset(
    int64_t pg_usecs, LogicalType key_type,
    const PartitionIntervalValue& interval, uint32_t bucket_offset) {
  const PgInterval& iv = interval.time_interval;
  Int128 lo_usecs = 0;
  Int128 hi_usecs = 0;
  Int128 step_usecs = 0;

  if (iv.months > 0) {
    if (iv.days != 0 || iv.usecs != 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "partition_interval cannot mix months with days or "
                           "time components");
    }

    const auto [pg_days, tod_usecs] =
        datetime_utils::FloorDivTimestamp(pg_usecs);
    (void)tod_usecs;

    int64_t year = 0;
    unsigned month = 0;
    unsigned day = 0;
    datetime_utils::CivilFromPgDays(pg_days, &year, &month, &day);

    const Int128 total_months =
        (Int128{year} - Int128{2000}) * Int128{12} + Int128{month - 1U};
    const Int128 step_months = Int128{iv.months};
    const Int128 base_bucket = FloorDivI128(total_months, step_months);
    const Int128 lo_months =
        (base_bucket + Int128{bucket_offset}) * step_months;
    const Int128 hi_months = lo_months + step_months;

    auto lo_res = PgDaysFromMonthIndex(lo_months, kMinPgTimestampYear,
                                       kMaxPgTimestampYear);
    if (!lo_res.ok()) {
      return lo_res.status();
    }
    auto hi_res = PgDaysFromMonthIndex(hi_months, kMinPgTimestampYear,
                                       kMaxPgTimestampYear);
    if (!hi_res.ok()) {
      return hi_res.status();
    }

    lo_usecs = Int128{lo_res.value().first} * Int128{kUsecsPerDay};
    hi_usecs = Int128{hi_res.value().first} * Int128{kUsecsPerDay};
  } else {
    step_usecs = Int128{iv.days} * Int128{kUsecsPerDay} + Int128{iv.usecs};
    if (step_usecs <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "partition_interval must be strictly positive");
    }

    const Int128 base_bucket = FloorDivI128(Int128{pg_usecs}, step_usecs);
    lo_usecs = (base_bucket + Int128{bucket_offset}) * step_usecs;
    hi_usecs = lo_usecs + step_usecs;
  }

  if (const Status st = CheckTimestampUsecsRange(lo_usecs); !st.ok()) {
    return st;
  }
  if (const Status st = CheckTimestampUsecsRange(hi_usecs); !st.ok()) {
    return st;
  }

  const int64_t lo_i64 = static_cast<int64_t>(lo_usecs);
  const int64_t hi_i64 = static_cast<int64_t>(hi_usecs);
  const auto [lo_days, lo_tod] = datetime_utils::FloorDivTimestamp(lo_i64);
  std::string tag = FormatTemporalBucketTag(lo_days, lo_tod, iv, step_usecs);

  if (key_type.id == TypeId::TIMESTAMPTZ) {
    return BuildBucketResult(Value::MakeTimestampTz(lo_i64),
                             Value::MakeTimestampTz(hi_i64), std::move(tag));
  }
  return BuildBucketResult(Value::MakeTimestamp(lo_i64),
                           Value::MakeTimestamp(hi_i64), std::move(tag));
}

}  // namespace

Result<PartitionIntervalValue> ParsePartitionIntervalOption(
    std::string_view raw, LogicalType key_type) {
  const std::string_view trimmed = TrimAscii(raw);
  if (trimmed.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "partition_interval must not be empty");
  }

  if (IsIntegerPartitionKey(key_type.id)) {
    int64_t step = 0;
    const char* begin = trimmed.data();
    const char* end = begin + trimmed.size();
    const auto [ptr, ec] = std::from_chars(begin, end, step, 10);
    if (ec != std::errc{} || ptr != end) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "partition_interval for integer range key must be a positive base-10 "
          "integer");
    }
    if (step <= 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "partition_interval must be strictly positive");
    }
    if (key_type.id == TypeId::INT4 &&
        step > std::numeric_limits<int32_t>::max()) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "partition_interval for INT4 range key exceeds INT32_MAX");
    }

    PartitionIntervalValue out;
    out.is_set = true;
    out.is_time_interval = false;
    out.int64_step = step;
    return out;
  }

  if (IsTemporalPartitionKey(key_type.id)) {
    auto parsed = Value::ParseFromText(LogicalType{TypeId::INTERVAL}, trimmed);
    if (!parsed.ok()) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "invalid partition_interval value: " + parsed.status().message());
    }

    const PgInterval iv = parsed.value().GetInterval();
    if (iv.months < 0 || iv.days < 0 || iv.usecs < 0) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "partition_interval components must be non-negative");
    }
    if (iv.months == 0 && iv.days == 0 && iv.usecs == 0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "partition_interval must be strictly positive");
    }
    if (iv.months > 0 && (iv.days != 0 || iv.usecs != 0)) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "partition_interval cannot mix calendar months/years with days or "
          "time-of-day components");
    }
    if (key_type.id == TypeId::DATE && iv.usecs != 0) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "DATE partition_interval cannot include sub-day time components");
    }

    PartitionIntervalValue out;
    out.is_set = true;
    out.is_time_interval = true;
    out.time_interval = iv;
    return out;
  }

  return Status::Error(
      SqlState::INVALID_PARAMETER_VALUE,
      "partition_interval is only supported for DATE, TIMESTAMP, TIMESTAMPTZ, "
      "INT4, and INT8 range partition keys");
}

Result<PartitionIntervalValue> ParseTemporalPolicyIntervalOption(
    std::string_view raw, LogicalType key_type, std::string_view option_name) {
  if (!IsTemporalPartitionKey(key_type.id)) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        fmt::format("{} is only supported for temporal (DATE, TIMESTAMP, "
                    "TIMESTAMPTZ) range partition keys",
                    option_name));
  }

  const std::string_view trimmed = TrimAscii(raw);
  if (trimmed.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         fmt::format("{} must not be empty", option_name));
  }

  auto parsed = Value::ParseFromText(LogicalType{TypeId::INTERVAL}, trimmed);
  if (!parsed.ok()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        fmt::format("invalid {} value: {}", option_name,
                    parsed.status().message()));
  }

  const PgInterval iv = parsed.value().GetInterval();
  if (iv.months < 0 || iv.days < 0 || iv.usecs < 0 ||
      IntervalTotalUsecs(iv) <= 0) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        fmt::format("{} must be a strictly positive interval", option_name));
  }
  if (key_type.id == TypeId::DATE && iv.usecs != 0) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        fmt::format("DATE {} cannot include sub-day time components",
                    option_name));
  }

  PartitionIntervalValue out;
  out.is_set = true;
  out.is_time_interval = true;
  out.time_interval = iv;
  return out;
}

std::string FormatPartitionIntervalValue(const PartitionIntervalValue& iv) {
  if (!iv.is_set) {
    return {};
  }
  if (!iv.is_time_interval) {
    return std::to_string(iv.int64_step);
  }
  return Value::MakeInterval(iv.time_interval).ToPgText();
}

Result<ComputedPartitionBucket> ComputePartitionBucket(
    const Value& key_val, LogicalType key_type,
    const PartitionIntervalValue& interval) {
  if (!interval.is_set) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "partition_interval is not configured");
  }
  if (key_val.IsNull()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "cannot compute automatic RANGE partition bucket for NULL key");
  }
  if (key_val.Type().id != key_type.id) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "partition key value type does not match parent partition key type");
  }

  switch (key_type.id) {
    case TypeId::INT4: {
      if (interval.is_time_interval || interval.int64_step <= 0 ||
          interval.int64_step > std::numeric_limits<int32_t>::max()) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "invalid integer partition_interval for INT4");
      }

      const Int128 val = Int128{key_val.GetInt4()};
      const Int128 step = Int128{interval.int64_step};
      const Int128 lo = FloorDivI128(val, step) * step;
      const Int128 hi = lo + step;

      if (lo < Int128{std::numeric_limits<int32_t>::min()} ||
          hi > Int128{std::numeric_limits<int32_t>::max()}) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "partition bucket INT4 bound out of range");
      }

      const int32_t lo_i32 = static_cast<int32_t>(lo);
      const int32_t hi_i32 = static_cast<int32_t>(hi);
      return BuildBucketResult(Value::MakeInt4(lo_i32), Value::MakeInt4(hi_i32),
                               FormatIdentifierInt64(lo_i32));
    }

    case TypeId::INT8: {
      if (interval.is_time_interval || interval.int64_step <= 0) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "invalid integer partition_interval for INT8");
      }

      const Int128 val = Int128{key_val.GetInt8()};
      const Int128 step = Int128{interval.int64_step};
      const Int128 lo = FloorDivI128(val, step) * step;
      const Int128 hi = lo + step;

      if (lo < Int128{std::numeric_limits<int64_t>::min()} ||
          hi > Int128{std::numeric_limits<int64_t>::max()}) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "partition bucket INT8 bound out of range");
      }

      const int64_t lo_i64 = static_cast<int64_t>(lo);
      const int64_t hi_i64 = static_cast<int64_t>(hi);
      return BuildBucketResult(Value::MakeInt8(lo_i64), Value::MakeInt8(hi_i64),
                               FormatIdentifierInt64(lo_i64));
    }

    case TypeId::DATE: {
      if (!interval.is_time_interval) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "DATE partition_interval must be a time interval");
      }
      return ComputeDateBucketWithOffset(key_val.GetDate(), interval,
                                         /*bucket_offset=*/0);
    }

    case TypeId::TIMESTAMP: {
      if (!interval.is_time_interval) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "TIMESTAMP partition_interval must be a time interval");
      }
      return ComputeTimestampBucketWithOffset(key_val.GetTimestamp(), key_type,
                                              interval, /*bucket_offset=*/0);
    }

    case TypeId::TIMESTAMPTZ: {
      if (!interval.is_time_interval) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "TIMESTAMPTZ partition_interval must be a time interval");
      }
      return ComputeTimestampBucketWithOffset(
          key_val.GetTimestampTz(), key_type, interval, /*bucket_offset=*/0);
    }

    default:
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "unsupported key type for automatic RANGE partition_interval");
  }
}

Result<ComputedPartitionBucket> ComputeLookaheadBucket(
    int64_t now_pg_usecs_utc, LogicalType key_type,
    const PartitionIntervalValue& interval, uint32_t bucket_offset) {
  if (!interval.is_set || !interval.is_time_interval) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "lookahead pre-creation requires a temporal partition_interval");
  }

  switch (key_type.id) {
    case TypeId::DATE: {
      const auto [now_days, tod_usecs] =
          datetime_utils::FloorDivTimestamp(now_pg_usecs_utc);
      (void)tod_usecs;
      return ComputeDateBucketWithOffset(now_days, interval, bucket_offset);
    }

    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return ComputeTimestampBucketWithOffset(now_pg_usecs_utc, key_type,
                                              interval, bucket_offset);

    default:
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "lookahead pre-creation is only supported for temporal RANGE keys");
  }
}

Result<bool> IsPartitionExpiredByRetention(
    const PartitionBoundSpec& bound, LogicalType key_type,
    const PartitionIntervalValue& retention, int64_t now_pg_usecs_utc) {
  if (!retention.is_set || !retention.is_time_interval) {
    return false;
  }

  // `DEFAULT` partitions and partitions with an unbounded `MAXVALUE` upper
  // endpoint are never automatically expired by TTL retention.
  if (bound.is_default || bound.range_upper.size() != 1) {
    return false;
  }

  const PartitionBoundDatum& upper = bound.range_upper[0];
  if (upper.kind != PartitionBoundKind::VALUE ||
      !upper.typed_value.has_value() || upper.typed_value->IsNull()) {
    return false;
  }

  if (!IsTemporalPartitionKey(key_type.id)) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "retention evaluation requires a temporal RANGE partition key");
  }

  auto neg_res = datetime_utils::NegateInterval(retention.time_interval);
  if (!neg_res.ok()) {
    return neg_res.status();
  }

  auto cutoff_res =
      datetime_utils::AddIntervalToTimestamp(now_pg_usecs_utc, neg_res.value());
  if (!cutoff_res.ok()) {
    return cutoff_res.status();
  }
  const int64_t cutoff_usecs = cutoff_res.value();

  switch (key_type.id) {
    case TypeId::DATE: {
      if (upper.typed_value->Type().id != TypeId::DATE) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "partition upper bound type mismatch for DATE");
      }
      const auto [cutoff_days, tod] =
          datetime_utils::FloorDivTimestamp(cutoff_usecs);
      (void)tod;
      return static_cast<int64_t>(upper.typed_value->GetDate()) <= cutoff_days;
    }

    case TypeId::TIMESTAMP: {
      if (upper.typed_value->Type().id != TypeId::TIMESTAMP) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "partition upper bound type mismatch for TIMESTAMP");
      }
      return upper.typed_value->GetTimestamp() <= cutoff_usecs;
    }

    case TypeId::TIMESTAMPTZ: {
      if (upper.typed_value->Type().id != TypeId::TIMESTAMPTZ) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "partition upper bound type mismatch for TIMESTAMPTZ");
      }
      return upper.typed_value->GetTimestampTz() <= cutoff_usecs;
    }

    default:
      return false;
  }
}

std::string BuildAutoPartitionTableName(std::string_view parent_name,
                                        std::string_view canonical_tag,
                                        uint32_t collision_suffix) {
  std::string suffix = "__p_";
  suffix.append(canonical_tag);
  if (collision_suffix > 0) {
    suffix.push_back('_');
    suffix.append(std::to_string(collision_suffix));
  }

  if (parent_name.size() + suffix.size() <= kMaxPgIdentifierBytes) {
    std::string full;
    full.reserve(parent_name.size() + suffix.size());
    full.append(parent_name);
    full.append(suffix);
    return full;
  }

  // Embed an 8-hex-char XXH3 digest of the full `parent_name` so two distinct
  // long parent names sharing the same leading prefix never collide.
  const uint32_t digest32 =
      static_cast<uint32_t>(HashBytes64(parent_name) & 0xFFFFFFFFULL);
  const std::string hash_part = fmt::format("_{:08x}", digest32);

  if (hash_part.size() + suffix.size() <= kMaxPgIdentifierBytes) {
    const size_t prefix_len =
        kMaxPgIdentifierBytes - hash_part.size() - suffix.size();
    std::string truncated;
    truncated.reserve(kMaxPgIdentifierBytes);
    truncated.append(parent_name.substr(0, prefix_len));
    truncated.append(hash_part);
    truncated.append(suffix);
    return truncated;
  }

  // Degenerate fallback if `canonical_tag` + `collision_suffix` alone exceeds
  // 54 bytes: hash the combined `(parent_name, canonical_tag)` so the output
  // still obeys PostgreSQL's strict 63-byte identifier cap.
  std::string combined;
  combined.reserve(parent_name.size() + 1 + canonical_tag.size());
  combined.append(parent_name);
  combined.push_back('\0');
  combined.append(canonical_tag);
  const uint64_t digest64 = HashBytes64(combined);
  std::string fallback = fmt::format("p_{:016x}", digest64);
  if (collision_suffix > 0) {
    fallback.push_back('_');
    fallback.append(std::to_string(collision_suffix));
  }
  if (fallback.size() > kMaxPgIdentifierBytes) {
    fallback.resize(kMaxPgIdentifierBytes);
  }
  return fallback;
}

}  // namespace rocksql
