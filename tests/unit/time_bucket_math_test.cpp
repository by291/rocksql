// =============================================================================
// tests/unit/time_bucket_math_test.cpp — Time-Bucket Math & Named-Arg Tests
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "common/types/time_bucket_math.hpp"
#include "common/types/timezone.hpp"
#include "common/types/value.hpp"
#include "parser/parser.hpp"

namespace rocksql {
namespace {

int64_t ParseTs(std::string_view s) {
  auto res = Value::ParseFromText(LogicalType{TypeId::TIMESTAMP}, s);
  EXPECT_TRUE(res.ok()) << "Failed to parse TIMESTAMP '" << s
                        << "': " << res.status().message();
  return res.ok() ? res.value().GetTimestamp() : 0;
}

int64_t ParseTz(std::string_view s) {
  auto res = Value::ParseFromText(LogicalType{TypeId::TIMESTAMPTZ}, s);
  EXPECT_TRUE(res.ok()) << "Failed to parse TIMESTAMPTZ '" << s
                        << "': " << res.status().message();
  return res.ok() ? res.value().GetTimestampTz() : 0;
}

std::string FormatTs(int64_t usecs) {
  return Value::MakeTimestamp(usecs).ToPgText();
}

std::string FormatTzUtc(int64_t usecs) {
  return Value::MakeTimestampTz(usecs).ToPgText(UtcTimeZone().get());
}

TEST(TimeBucketMathTest, ValidateIntervalAndOffsetRules) {
  using namespace time_bucket_math;

  // Fixed stride accepted.
  PgInterval five_min{0, 0, 5LL * 60LL * kUsecsPerSec};
  auto s1 = ValidateBucketInterval(five_min, /*allow_months=*/false);
  ASSERT_TRUE(s1.ok());
  EXPECT_FALSE(s1.value().is_calendar_months);
  EXPECT_EQ(s1.value().fixed_usecs, 5LL * 60LL * kUsecsPerSec);

  // Zero / negative rejected with 22023.
  auto s_zero = ValidateBucketInterval(PgInterval{0, 0, 0}, true);
  ASSERT_FALSE(s_zero.ok());
  EXPECT_EQ(s_zero.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto s_neg = ValidateBucketInterval(PgInterval{0, -1, 0}, true);
  ASSERT_FALSE(s_neg.ok());
  EXPECT_EQ(s_neg.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Months rejected for date_bin (`allow_months = false`), accepted for
  // time_bucket (`allow_months = true`).
  PgInterval one_month{1, 0, 0};
  auto s_disallowed = ValidateBucketInterval(one_month, /*allow_months=*/false);
  ASSERT_FALSE(s_disallowed.ok());
  EXPECT_EQ(s_disallowed.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  auto s_month = ValidateBucketInterval(one_month, /*allow_months=*/true);
  ASSERT_TRUE(s_month.ok());
  EXPECT_TRUE(s_month.value().is_calendar_months);
  EXPECT_EQ(s_month.value().months, 1);

  // Mixed months + days rejected.
  auto s_mixed = ValidateBucketInterval(PgInterval{1, 2, 0}, true);
  ASSERT_FALSE(s_mixed.ok());
  EXPECT_EQ(s_mixed.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Sub-day with timezone rejected; >= 1 day and months with timezone accepted.
  auto s_tz_subday = ValidateBucketInterval(five_min, true,
                                            /*has_timezone=*/true);
  ASSERT_FALSE(s_tz_subday.ok());
  EXPECT_EQ(s_tz_subday.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  auto s_tz_day =
      ValidateBucketInterval(PgInterval{0, 1, 0}, true, /*has_timezone=*/true);
  ASSERT_TRUE(s_tz_day.ok());

  auto s_tz_month =
      ValidateBucketInterval(one_month, true, /*has_timezone=*/true);
  ASSERT_TRUE(s_tz_month.ok());

  // Offset rejects months, allows negative/positive days+usecs.
  auto o_bad = ValidateBucketOffset(PgInterval{1, 0, 0});
  ASSERT_FALSE(o_bad.ok());
  EXPECT_EQ(o_bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto o_neg = ValidateBucketOffset(PgInterval{0, -1, -30LL * kUsecsPerSec});
  ASSERT_TRUE(o_neg.ok());
  EXPECT_EQ(o_neg.value(), -kUsecsPerDay - 30LL * kUsecsPerSec);
}

TEST(TimeBucketMathTest, FixedStrideNegativePreOriginAndCeil) {
  using namespace time_bucket_math;

  auto stride = ValidateBucketInterval(PgInterval{0, 0, 15LL * 60LL * kUsecsPerSec},
                                       true)
                    .value();
  BucketGridSpec grid{
      .stride = stride,
      .origin_usecs = DefaultBucketOrigin(stride),
      .offset_usecs = 0,
      .tz = nullptr,
  };

  // Pre-origin negative PG timestamp (1999-12-31 23:50:00 -> 23:45:00).
  const int64_t ts_neg = ParseTs("1999-12-31 23:50:00");
  auto floored = FloorBucket(ts_neg, grid);
  ASSERT_TRUE(floored.ok());
  EXPECT_EQ(FormatTs(floored.value()), "1999-12-31 23:45:00");

  auto ceiled = CeilToBucketGrid(ts_neg, grid);
  ASSERT_TRUE(ceiled.ok());
  EXPECT_EQ(FormatTs(ceiled.value()), "2000-01-01 00:00:00");

  // Exact grid boundary: Ceil == Floor == val.
  const int64_t exact = ParseTs("2000-01-01 00:00:00");
  EXPECT_EQ(FloorBucket(exact, grid).value(), exact);
  EXPECT_EQ(CeilToBucketGrid(exact, grid).value(), exact);

  // Overflow guard near INT64_MIN.
  auto ov = FloorBucket(std::numeric_limits<int64_t>::min(), grid);
  ASSERT_FALSE(ov.ok());
  EXPECT_EQ(ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
}

TEST(TimeBucketMathTest, CalendarMonthsDay31OriginAndOffsetConsistency) {
  using namespace time_bucket_math;

  auto one_month = ValidateBucketInterval(PgInterval{1, 0, 0}, true).value();

  // Default origin (2000-01-01) aligns to 1st of month.
  BucketGridSpec default_grid{
      .stride = one_month,
      .origin_usecs = DefaultBucketOrigin(one_month),
      .offset_usecs = 0,
      .tz = nullptr,
  };
  EXPECT_EQ(FormatTs(FloorBucket(ParseTs("2026-03-19 14:22:00"), default_grid)
                         .value()),
            "2026-03-01 00:00:00");

  // Day-31 origin: Jan 31 -> Feb 28 -> Mar 31 (zero cumulative Feb-28 drift!).
  BucketGridSpec day31_grid{
      .stride = one_month,
      .origin_usecs = ParseTs("2026-01-31 00:00:00"),
      .offset_usecs = 0,
      .tz = nullptr,
  };
  EXPECT_EQ(FormatTs(BucketStartAtIndex(0, day31_grid).value()),
            "2026-01-31 00:00:00");
  EXPECT_EQ(FormatTs(BucketStartAtIndex(1, day31_grid).value()),
            "2026-02-28 00:00:00");
  EXPECT_EQ(FormatTs(BucketStartAtIndex(2, day31_grid).value()),
            "2026-03-31 00:00:00");

  // Leap year Feb 29.
  BucketGridSpec leap_grid{
      .stride = one_month,
      .origin_usecs = ParseTs("2024-01-31 00:00:00"),
      .offset_usecs = 0,
      .tz = nullptr,
  };
  EXPECT_EQ(FormatTs(BucketStartAtIndex(1, leap_grid).value()),
            "2024-02-29 00:00:00");

  // Calendar month + 30-day offset:
  // k=0 -> 2026-01-01 + 30d = 2026-01-31
  // k=1 -> 2026-02-01 + 30d = 2026-03-03
  BucketGridSpec offset_grid{
      .stride = one_month,
      .origin_usecs = ParseTs("2026-01-01 00:00:00"),
      .offset_usecs = 30LL * kUsecsPerDay,
      .tz = nullptr,
  };
  const int64_t b0 = BucketStartAtIndex(0, offset_grid).value();
  const int64_t b1 = BucketStartAtIndex(1, offset_grid).value();
  EXPECT_EQ(FormatTs(b0), "2026-01-31 00:00:00");
  EXPECT_EQ(FormatTs(b1), "2026-03-03 00:00:00");

  // Row on 2026-03-01 MUST land in bucket 0 (`2026-01-31`), and AdvanceBucket
  // from b0 MUST land on `2026-03-03` (not `2026-02-28`!).
  const int64_t mar1 = ParseTs("2026-03-01 12:00:00");
  EXPECT_EQ(FloorBucket(mar1, offset_grid).value(), b0);
  EXPECT_EQ(AdvanceBucket(b0, offset_grid, 1).value(), b1);
}

TEST(TimeBucketMathTest, TimezoneHalfHourAndDstTransitions) {
  using namespace time_bucket_math;

  auto one_day = ValidateBucketInterval(PgInterval{0, 1, 0}, true,
                                        /*has_timezone=*/true)
                     .value();

  // Half-hour fixed zone: Asia/Kolkata (+05:30).
  auto kolkata = ResolveTimeZone("Asia/Kolkata");
  ASSERT_TRUE(kolkata.ok());
  BucketGridSpec kolkata_grid{
      .stride = one_day,
      .origin_usecs = DefaultBucketOrigin(one_day),
      .offset_usecs = 0,
      .tz = kolkata.value().get(),
  };
  // 2026-06-01 19:00:00+00 is 2026-06-02 00:30:00+05:30 -> local day 2026-06-02
  // 00:00+05:30 = 2026-06-01 18:30:00+00.
  const int64_t kol_ts = ParseTz("2026-06-01 19:00:00+00");
  EXPECT_EQ(FormatTzUtc(FloorBucket(kol_ts, kolkata_grid).value()),
            "2026-06-01 18:30:00+00");

  // DST zone: America/New_York across spring-forward (2026-03-08, EST->EDT).
  auto ny = ResolveTimeZone("America/New_York");
  ASSERT_TRUE(ny.ok());
  BucketGridSpec ny_grid{
      .stride = one_day,
      .origin_usecs = DefaultBucketOrigin(one_day),
      .offset_usecs = 0,
      .tz = ny.value().get(),
  };
  const int64_t spring_day_start =
      FloorBucket(ParseTz("2026-03-08 15:00:00+00"), ny_grid).value();
  // 2026-03-08 00:00 EST = 05:00 UTC.
  EXPECT_EQ(FormatTzUtc(spring_day_start), "2026-03-08 05:00:00+00");
  // Next day is 2026-03-09 00:00 EDT = 04:00 UTC (23 hours later!).
  const int64_t next_day_start =
      AdvanceBucket(spring_day_start, ny_grid, 1).value();
  EXPECT_EQ(FormatTzUtc(next_day_start), "2026-03-09 04:00:00+00");
}

TEST(TimeBucketMathTest, IntegerBucketFloorAndOffset) {
  using namespace time_bucket_math;

  EXPECT_EQ(FloorIntBucket(17, 5, 0).value(), 15);
  EXPECT_EQ(FloorIntBucket(-1, 5, 0).value(), -5);
  EXPECT_EQ(FloorIntBucket(17, 5, 2).value(), 17);
  EXPECT_EQ(FloorIntBucket(16, 5, 2).value(), 12);

  auto bad = FloorIntBucket(10, 0, 0);
  ASSERT_FALSE(bad.ok());
  EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
}

TEST(NamedArgParserTest, PositionalThenNamedAllowedAndReverseRejected) {
  auto ok_res =
      Parser::Parse("SELECT time_bucket('5 min', ts, origin => '2026-01-01')");
  ASSERT_TRUE(ok_res.ok()) << ok_res.status().message();

  auto bad_res =
      Parser::Parse("SELECT time_bucket(origin => '2026-01-01', ts)");
  ASSERT_FALSE(bad_res.ok());
  EXPECT_EQ(bad_res.status().sql_state(), SqlState::SYNTAX_ERROR);
}

}  // namespace
}  // namespace rocksql
