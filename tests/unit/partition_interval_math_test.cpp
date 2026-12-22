// =============================================================================
// tests/unit/partition_interval_math_test.cpp — Canonical RANGE Bucket Math Tests
// =============================================================================

#include "catalog/partition_interval_math.hpp"

#include <cstdint>
#include <limits>
#include <string>

#include <gtest/gtest.h>

#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {
namespace {

Value MustParse(LogicalType type, std::string_view text) {
  auto res = Value::ParseFromText(type, text);
  EXPECT_TRUE(res.ok()) << "Parse failed for '" << text
                        << "': " << res.status().message();
  return res.value();
}

TEST(PartitionIntervalMathTest, ParsePartitionIntervalValidationMatrix) {
  // Valid temporal intervals (fixed duration and pure calendar months/years).
  auto day_iv =
      ParsePartitionIntervalOption("1 day", LogicalType{TypeId::DATE});
  ASSERT_TRUE(day_iv.ok()) << day_iv.status().message();
  EXPECT_TRUE(day_iv.value().is_set);
  EXPECT_TRUE(day_iv.value().is_time_interval);
  EXPECT_EQ(day_iv.value().time_interval.days, 1);

  auto month_iv =
      ParsePartitionIntervalOption("1 month", LogicalType{TypeId::TIMESTAMP});
  ASSERT_TRUE(month_iv.ok());
  EXPECT_EQ(month_iv.value().time_interval.months, 1);

  auto hour_iv =
      ParsePartitionIntervalOption("6 hours", LogicalType{TypeId::TIMESTAMPTZ});
  ASSERT_TRUE(hour_iv.ok());
  EXPECT_EQ(hour_iv.value().time_interval.usecs, 6LL * 3600LL * 1'000'000LL);

  // Valid integer intervals (INT4 / INT8).
  auto i4_iv = ParsePartitionIntervalOption("1000", LogicalType{TypeId::INT4});
  ASSERT_TRUE(i4_iv.ok());
  EXPECT_FALSE(i4_iv.value().is_time_interval);
  EXPECT_EQ(i4_iv.value().int64_step, 1000);
  EXPECT_EQ(FormatPartitionIntervalValue(i4_iv.value()), "1000");

  auto i8_iv =
      ParsePartitionIntervalOption("10000000000", LogicalType{TypeId::INT8});
  ASSERT_TRUE(i8_iv.ok());
  EXPECT_EQ(i8_iv.value().int64_step, 10'000'000'000LL);

  // Reject mixed calendar + fixed intervals (`22023`).
  auto mixed = ParsePartitionIntervalOption("1 month 3 days",
                                            LogicalType{TypeId::TIMESTAMPTZ});
  EXPECT_FALSE(mixed.ok());
  EXPECT_EQ(mixed.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Reject sub-day interval on DATE (`22023`).
  auto subday_date =
      ParsePartitionIntervalOption("12 hours", LogicalType{TypeId::DATE});
  EXPECT_FALSE(subday_date.ok());
  EXPECT_EQ(subday_date.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Reject zero / negative intervals (`22023`).
  EXPECT_EQ(ParsePartitionIntervalOption("0 days", LogicalType{TypeId::DATE})
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ParsePartitionIntervalOption("-1 day", LogicalType{TypeId::DATE})
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ParsePartitionIntervalOption("0", LogicalType{TypeId::INT4})
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ParsePartitionIntervalOption("-50", LogicalType{TypeId::INT8})
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Reject INT4 step exceeding INT32_MAX (`22023`).
  EXPECT_EQ(
      ParsePartitionIntervalOption("3000000000", LogicalType{TypeId::INT4})
          .status()
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  // Reject unsupported partition key types (`22023`).
  EXPECT_EQ(ParsePartitionIntervalOption("1 day", LogicalType{TypeId::TEXT})
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ParsePartitionIntervalOption("10", LogicalType{TypeId::FLOAT8})
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ParsePartitionIntervalOption("10", LogicalType{TypeId::UUID})
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
}

TEST(PartitionIntervalMathTest, TemporalFixedAndCalendarBucketAlignment) {
  // DATE with 1-day interval.
  auto day_iv =
      ParsePartitionIntervalOption("1 day", LogicalType{TypeId::DATE}).value();
  auto b_day =
      ComputePartitionBucket(MustParse(LogicalType{TypeId::DATE}, "2026-03-15"),
                             LogicalType{TypeId::DATE}, day_iv);
  ASSERT_TRUE(b_day.ok()) << b_day.status().message();
  EXPECT_EQ(b_day.value().lower_val.ToPgText(), "2026-03-15");
  EXPECT_EQ(b_day.value().upper_val.ToPgText(), "2026-03-16");
  EXPECT_EQ(b_day.value().canonical_tag, "20260315");

  // DATE with 1-month calendar interval across leap-year February 2024.
  auto mon_iv =
      ParsePartitionIntervalOption("1 month", LogicalType{TypeId::DATE})
          .value();
  auto b_leap =
      ComputePartitionBucket(MustParse(LogicalType{TypeId::DATE}, "2024-02-29"),
                             LogicalType{TypeId::DATE}, mon_iv);
  ASSERT_TRUE(b_leap.ok());
  EXPECT_EQ(b_leap.value().lower_val.ToPgText(), "2024-02-01");
  EXPECT_EQ(b_leap.value().upper_val.ToPgText(), "2024-03-01");
  EXPECT_EQ(b_leap.value().canonical_tag, "202402");

  // DATE with 1-year calendar interval before PG epoch (1999).
  auto yr_iv =
      ParsePartitionIntervalOption("1 year", LogicalType{TypeId::DATE}).value();
  auto b_1999 =
      ComputePartitionBucket(MustParse(LogicalType{TypeId::DATE}, "1999-11-30"),
                             LogicalType{TypeId::DATE}, yr_iv);
  ASSERT_TRUE(b_1999.ok());
  EXPECT_EQ(b_1999.value().lower_val.ToPgText(), "1999-01-01");
  EXPECT_EQ(b_1999.value().upper_val.ToPgText(), "2000-01-01");
  EXPECT_EQ(b_1999.value().canonical_tag, "1999");

  // BC date (`year <= 0`) produces identifier-safe `bcYYYY...` tag without `-`.
  const int32_t bc_day =
      static_cast<int32_t>(datetime_utils::PgDaysFromCivil(0, 6U, 15U));
  auto b_bc = ComputePartitionBucket(Value::MakeDate(bc_day),
                                     LogicalType{TypeId::DATE}, day_iv);
  ASSERT_TRUE(b_bc.ok());
  EXPECT_EQ(b_bc.value().canonical_tag, "bc00010615");

  // TIMESTAMPTZ with 6-hour interval is always UTC-canonical.
  auto hr6_iv =
      ParsePartitionIntervalOption("6 hours", LogicalType{TypeId::TIMESTAMPTZ})
          .value();
  auto b_tz = ComputePartitionBucket(
      MustParse(LogicalType{TypeId::TIMESTAMPTZ}, "2026-07-04 17:45:12+00"),
      LogicalType{TypeId::TIMESTAMPTZ}, hr6_iv);
  ASSERT_TRUE(b_tz.ok());
  EXPECT_EQ(b_tz.value().lower_val.ToPgText(), "2026-07-04 12:00:00+00");
  EXPECT_EQ(b_tz.value().upper_val.ToPgText(), "2026-07-04 18:00:00+00");
  EXPECT_EQ(b_tz.value().canonical_tag, "20260704_12");

  // Lookahead bucket stepping matches consecutive monthly boundaries.
  const int64_t now_utc =
      MustParse(LogicalType{TypeId::TIMESTAMPTZ}, "2026-11-18 09:30:00+00")
          .GetTimestampTz();
  auto tz_mon_iv =
      ParsePartitionIntervalOption("1 month", LogicalType{TypeId::TIMESTAMPTZ})
          .value();
  auto look2 = ComputeLookaheadBucket(now_utc, LogicalType{TypeId::TIMESTAMPTZ},
                                      tz_mon_iv, /*bucket_offset=*/2);
  ASSERT_TRUE(look2.ok());
  EXPECT_EQ(look2.value().lower_val.ToPgText(), "2027-01-01 00:00:00+00");
  EXPECT_EQ(look2.value().upper_val.ToPgText(), "2027-02-01 00:00:00+00");
  EXPECT_EQ(look2.value().canonical_tag, "202701");
}

TEST(PartitionIntervalMathTest, IntegerEuclideanAndOverflowSafety) {
  auto i4_iv =
      ParsePartitionIntervalOption("100", LogicalType{TypeId::INT4}).value();

  // Positive, zero, and negative Euclidean alignment (`-1` -> `[-100, 0)`).
  auto b_pos = ComputePartitionBucket(Value::MakeInt4(250),
                                      LogicalType{TypeId::INT4}, i4_iv);
  ASSERT_TRUE(b_pos.ok());
  EXPECT_EQ(b_pos.value().lower_val.GetInt4(), 200);
  EXPECT_EQ(b_pos.value().upper_val.GetInt4(), 300);
  EXPECT_EQ(b_pos.value().canonical_tag, "200");

  auto b_neg = ComputePartitionBucket(Value::MakeInt4(-1),
                                      LogicalType{TypeId::INT4}, i4_iv);
  ASSERT_TRUE(b_neg.ok());
  EXPECT_EQ(b_neg.value().lower_val.GetInt4(), -100);
  EXPECT_EQ(b_neg.value().upper_val.GetInt4(), 0);
  EXPECT_EQ(b_neg.value().canonical_tag, "m100");

  // Exact INT4 overflow at `INT32_MAX` returns `22003`.
  auto b_i4_ovf = ComputePartitionBucket(
      Value::MakeInt4(std::numeric_limits<int32_t>::max()),
      LogicalType{TypeId::INT4}, i4_iv);
  EXPECT_FALSE(b_i4_ovf.ok());
  EXPECT_EQ(b_i4_ovf.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // `INT64_MIN` with power-of-two step (exact multiple) is UBSan-clean!
  auto i8_pow2 =
      ParsePartitionIntervalOption("1024", LogicalType{TypeId::INT8}).value();
  auto b_min = ComputePartitionBucket(
      Value::MakeInt8(std::numeric_limits<int64_t>::min()),
      LogicalType{TypeId::INT8}, i8_pow2);
  ASSERT_TRUE(b_min.ok()) << b_min.status().message();
  EXPECT_EQ(b_min.value().lower_val.GetInt8(),
            std::numeric_limits<int64_t>::min());
  EXPECT_EQ(b_min.value().upper_val.GetInt8(),
            std::numeric_limits<int64_t>::min() + 1024);
  EXPECT_EQ(b_min.value().canonical_tag, "m9223372036854775808");

  // `INT64_MIN` with non-divisor step (`1000`) underflows `int64_t` -> `22003`.
  auto i8_1000 =
      ParsePartitionIntervalOption("1000", LogicalType{TypeId::INT8}).value();
  auto b_min_ovf = ComputePartitionBucket(
      Value::MakeInt8(std::numeric_limits<int64_t>::min()),
      LogicalType{TypeId::INT8}, i8_1000);
  EXPECT_FALSE(b_min_ovf.ok());
  EXPECT_EQ(b_min_ovf.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
}

TEST(PartitionIntervalMathTest, RetentionExpirationExactBoundaries) {
  auto ret_7d = ParseTemporalPolicyIntervalOption(
                    "7 days", LogicalType{TypeId::TIMESTAMPTZ}, "retention")
                    .value();
  const int64_t now_utc =
      MustParse(LogicalType{TypeId::TIMESTAMPTZ}, "2026-03-15 00:00:00+00")
          .GetTimestampTz();

  auto day_iv =
      ParsePartitionIntervalOption("1 day", LogicalType{TypeId::TIMESTAMPTZ})
          .value();

  // Bucket `[2026-03-07, 2026-03-08)` has `upper == now - 7d` -> expired!
  auto b_exact =
      ComputePartitionBucket(
          MustParse(LogicalType{TypeId::TIMESTAMPTZ}, "2026-03-07 12:00:00+00"),
          LogicalType{TypeId::TIMESTAMPTZ}, day_iv)
          .value();
  auto exp_exact = IsPartitionExpiredByRetention(
      b_exact.bound_spec, LogicalType{TypeId::TIMESTAMPTZ}, ret_7d, now_utc);
  ASSERT_TRUE(exp_exact.ok());
  EXPECT_TRUE(exp_exact.value());

  // Bucket `[2026-03-08, 2026-03-09)` has `upper > now - 7d` -> retained!
  auto b_keep =
      ComputePartitionBucket(
          MustParse(LogicalType{TypeId::TIMESTAMPTZ}, "2026-03-08 00:00:00+00"),
          LogicalType{TypeId::TIMESTAMPTZ}, day_iv)
          .value();
  auto exp_keep = IsPartitionExpiredByRetention(
      b_keep.bound_spec, LogicalType{TypeId::TIMESTAMPTZ}, ret_7d, now_utc);
  ASSERT_TRUE(exp_keep.ok());
  EXPECT_FALSE(exp_keep.value());

  // DEFAULT partition never expires.
  PartitionBoundSpec def_bound;
  def_bound.is_default = true;
  EXPECT_FALSE(IsPartitionExpiredByRetention(
                   def_bound, LogicalType{TypeId::TIMESTAMPTZ}, ret_7d, now_utc)
                   .value());

  // MAXVALUE upper bound never expires.
  PartitionBoundSpec max_bound = b_exact.bound_spec;
  max_bound.range_upper[0].kind = PartitionBoundKind::MAXVALUE;
  max_bound.range_upper[0].typed_value.reset();
  EXPECT_FALSE(IsPartitionExpiredByRetention(
                   max_bound, LogicalType{TypeId::TIMESTAMPTZ}, ret_7d, now_utc)
                   .value());
}

TEST(PartitionIntervalMathTest, NamingCapAndCollisionSafety) {
  EXPECT_EQ(BuildAutoPartitionTableName("events", "20260315"),
            "events__p_20260315");
  EXPECT_EQ(BuildAutoPartitionTableName("events", "20260315", 2),
            "events__p_20260315_2");

  // Two distinct 58-byte parent names sharing a 57-byte prefix must produce
  // distinct names strictly capped at 63 bytes.
  const std::string p1(57, 'a');
  const std::string parent_a = p1 + "1";
  const std::string parent_b = p1 + "2";

  const std::string name_a = BuildAutoPartitionTableName(parent_a, "20260315");
  const std::string name_b = BuildAutoPartitionTableName(parent_b, "20260315");

  EXPECT_LE(name_a.size(), 63U);
  EXPECT_LE(name_b.size(), 63U);
  EXPECT_NE(name_a, name_b);
  EXPECT_EQ(name_a, BuildAutoPartitionTableName(parent_a, "20260315"));
}

}  // namespace
}  // namespace rocksql
