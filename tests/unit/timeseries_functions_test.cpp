// =============================================================================
// tests/unit/timeseries_functions_test.cpp — Time-Series SQL Function Tests
// =============================================================================

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

struct TimeSeriesFuncEnv {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit TimeSeriesFuncEnv(const std::string& name) {
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_ts_func_" + name + "_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    DbConfig cfg;
    cfg.data_dir = dir.string();
    auto db_res = Database::Open(cfg);
    EXPECT_TRUE(db_res.ok()) << db_res.status().message();
    db = std::move(db_res).value();
    session = db->CreateSession();
    EXPECT_TRUE(session->Execute("SET TimeZone = 'UTC'").ok());
  }

  ~TimeSeriesFuncEnv() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

std::vector<std::string> SingleColText(const QueryResult& qr) {
  std::vector<std::string> out;
  out.reserve(qr.rows.size());
  for (const auto& row : qr.rows) {
    out.push_back(row[0].IsNull() ? "NULL" : row[0].ToPgText());
  }
  return out;
}

TEST(TimeSeriesFunctionsTest, TemporalGenerateSeriesPositiveNegativeAndMonths) {
  TimeSeriesFuncEnv env("gen_series");

  // 1. Positive fixed-step TIMESTAMP series (with untyped literals via
  //    HintGenerateSeries).
  auto r1 = env.session->Execute(
      "SELECT ts FROM generate_series("
      "'2026-06-01 00:00:00'::timestamp, '2026-06-01 01:00:00', '30 minutes') "
      "AS g(ts) ORDER BY ts");
  ASSERT_TRUE(r1.ok()) << r1.status().message();
  EXPECT_EQ(SingleColText(r1.value()[0]),
            (std::vector<std::string>{
                "2026-06-01 00:00:00",
                "2026-06-01 00:30:00",
                "2026-06-01 01:00:00",
            }));

  // 2. Negative step descending TIMESTAMPTZ series.
  auto r2 = env.session->Execute(
      "SELECT ts FROM generate_series("
      "'2026-06-03 00:00:00+00'::timestamptz, "
      "'2026-06-01 00:00:00+00'::timestamptz, '-1 day'::interval) AS g(ts)");
  ASSERT_TRUE(r2.ok()) << r2.status().message();
  EXPECT_EQ(SingleColText(r2.value()[0]),
            (std::vector<std::string>{
                "2026-06-03 00:00:00+00",
                "2026-06-02 00:00:00+00",
                "2026-06-01 00:00:00+00",
            }));

  // 3. Calendar-month stepping preserves Jan 31 -> Feb 28 -> Mar 31 (zero
  //    day-31 drift!).
  auto r3 = env.session->Execute(
      "SELECT ts FROM generate_series("
      "'2026-01-31 00:00:00'::timestamp, "
      "'2026-03-31 00:00:00'::timestamp, '1 month'::interval) AS g(ts)");
  ASSERT_TRUE(r3.ok()) << r3.status().message();
  EXPECT_EQ(SingleColText(r3.value()[0]),
            (std::vector<std::string>{
                "2026-01-31 00:00:00",
                "2026-02-28 00:00:00",
                "2026-03-31 00:00:00",
            }));

  // 4. Zero temporal step -> 22023; 2-arg temporal -> 42883; NULL -> empty.
  auto r_zero = env.session->Execute(
      "SELECT * FROM generate_series('2026-01-01'::timestamp, "
      "'2026-01-02'::timestamp, '0 seconds'::interval)");
  ASSERT_FALSE(r_zero.ok());
  EXPECT_EQ(r_zero.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto r_two = env.session->Execute(
      "SELECT * FROM generate_series('2026-01-01'::timestamp, "
      "'2026-01-02'::timestamp)");
  ASSERT_FALSE(r_two.ok());
  EXPECT_EQ(r_two.status().sql_state(), SqlState::UNDEFINED_FUNCTION);

  auto r_null = env.session->Execute(
      "SELECT * FROM generate_series('2026-01-01'::timestamp, NULL, "
      "'1 hour'::interval)");
  ASSERT_TRUE(r_null.ok()) << r_null.status().message();
  EXPECT_TRUE(r_null.value()[0].rows.empty());
}

TEST(TimeSeriesFunctionsTest, DateBinAndTimeBucketAllOverloadsAndNamedArgs) {
  TimeSeriesFuncEnv env("bucket_funcs");

  // 1. date_bin positional and named (reordered via arg_permutation).
  auto db1 = env.session->Execute(
      "SELECT date_bin('15 minutes', TIMESTAMP '2026-06-01 10:37:45', "
      "TIMESTAMP '2026-06-01 00:05:00'), "
      "date_bin(origin => TIMESTAMP '2026-06-01 00:05:00', "
      "source => TIMESTAMP '2026-06-01 10:37:45', stride => '15 minutes')");
  ASSERT_TRUE(db1.ok()) << db1.status().message();
  EXPECT_EQ(db1.value()[0].rows[0][0].ToPgText(), "2026-06-01 10:35:00");
  EXPECT_EQ(db1.value()[0].rows[0][1].ToPgText(), "2026-06-01 10:35:00");

  // date_bin rejects months with 22023.
  auto db_mon = env.session->Execute(
      "SELECT date_bin('1 month', TIMESTAMP '2026-06-01 10:00:00', "
      "TIMESTAMP '2026-01-01 00:00:00')");
  ASSERT_FALSE(db_mon.ok());
  EXPECT_EQ(db_mon.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // 2. time_bucket 2-arg, 3-arg (origin, offset, timezone), 4-arg (named
  //    out-of-order), calendar months, and integer overload.
  auto tb1 = env.session->Execute(
      "SELECT "
      "time_bucket('15 minutes', TIMESTAMP '2026-06-01 10:37:45'), "
      "time_bucket('15 minutes', TIMESTAMP '2026-06-01 10:37:45', "
      "INTERVAL '5 minutes'), "
      "time_bucket('15 minutes', TIMESTAMP '2026-06-01 10:37:45', "
      "origin => TIMESTAMP '2026-06-01 00:05:00'), "
      "time_bucket('15 minutes', TIMESTAMP '2026-06-01 10:37:45', "
      "\"offset\" => INTERVAL '2 minutes', "
      "origin => TIMESTAMP '2026-06-01 00:05:00'), "
      "time_bucket('15 minutes', TIMESTAMP '2026-06-01 10:37:45', "
      "bucket_offset => INTERVAL '2 minutes', "
      "origin => TIMESTAMP '2026-06-01 00:05:00'), "
      "time_bucket('1 day', TIMESTAMPTZ '2026-06-01 19:00:00+00', "
      "'Asia/Kolkata'), "
      "time_bucket('1 month', TIMESTAMP '2026-06-19 12:34:56'), "
      "time_bucket(10, 27), "
      "time_bucket(10, 27, 3)");
  ASSERT_TRUE(tb1.ok()) << tb1.status().message();
  const auto& row = tb1.value()[0].rows[0];
  EXPECT_EQ(row[0].ToPgText(), "2026-06-01 10:30:00");
  EXPECT_EQ(row[1].ToPgText(), "2026-06-01 10:35:00");
  EXPECT_EQ(row[2].ToPgText(), "2026-06-01 10:35:00");
  EXPECT_EQ(row[3].ToPgText(), "2026-06-01 10:37:00");
  EXPECT_EQ(row[4].ToPgText(), "2026-06-01 10:37:00");
  EXPECT_EQ(row[5].ToPgText(), "2026-06-01 18:30:00+00");
  EXPECT_EQ(row[6].ToPgText(), "2026-06-01 00:00:00");
  EXPECT_EQ(row[7].GetInt8(), 20);
  EXPECT_EQ(row[8].GetInt8(), 23);

  // 3. Error diagnostics: timezone + origin rejected, sub-day timezone
  //    rejected, named args on non-opt-in function rejected with 0A000,
  //    unknown named arg rejected with 42883.
  auto err_combo = env.session->Execute(
      "SELECT time_bucket('1 day', TIMESTAMPTZ '2026-06-01 00:00:00+00', "
      "origin => TIMESTAMPTZ '2026-01-01 00:00:00+00', timezone => 'UTC')");
  ASSERT_FALSE(err_combo.ok());
  EXPECT_EQ(err_combo.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto err_subday_tz = env.session->Execute(
      "SELECT time_bucket('1 hour', TIMESTAMPTZ '2026-06-01 00:00:00+00', "
      "'America/New_York')");
  ASSERT_FALSE(err_subday_tz.ok());
  EXPECT_EQ(err_subday_tz.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  auto err_non_optin = env.session->Execute("SELECT abs(x => -5)");
  ASSERT_FALSE(err_non_optin.ok());
  EXPECT_EQ(err_non_optin.status().sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  auto err_unknown_name = env.session->Execute(
      "SELECT time_bucket('1 hour', TIMESTAMP '2026-06-01 00:00:00', "
      "bogus => INTERVAL '1 min')");
  ASSERT_FALSE(err_unknown_name.ok());
  EXPECT_EQ(err_unknown_name.status().sql_state(),
            SqlState::UNDEFINED_FUNCTION);

  // 4. Regression: struct_pack still accepts named args and rejects positional.
  auto sp_ok = env.session->Execute("SELECT struct_pack(a := 1, b := 'hi')");
  ASSERT_TRUE(sp_ok.ok()) << sp_ok.status().message();
  auto sp_bad = env.session->Execute("SELECT struct_pack(1, b := 'hi')");
  ASSERT_FALSE(sp_bad.ok());
  EXPECT_EQ(sp_bad.status().sql_state(), SqlState::SYNTAX_ERROR);
}

}  // namespace
}  // namespace rocksql
