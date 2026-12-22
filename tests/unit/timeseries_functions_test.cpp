// =============================================================================
// tests/unit/timeseries_functions_test.cpp — Time-Series SQL Function Tests
// =============================================================================

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "common/base/status.hpp"
#include "parser/parser.hpp"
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
  EXPECT_EQ(SingleColText(r1.value()[0]), (std::vector<std::string>{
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
  EXPECT_EQ(SingleColText(r2.value()[0]), (std::vector<std::string>{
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
  EXPECT_EQ(SingleColText(r3.value()[0]), (std::vector<std::string>{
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

TEST(TimeBucketPushdownTest, PartitionPruningJoinHavingCalendarOffsetAndDst) {
  TimeSeriesFuncEnv env("bucket_pushdown");

  ASSERT_TRUE(env.session
                  ->Execute("CREATE TABLE metrics ("
                            "  ts TIMESTAMPTZ NOT NULL,"
                            "  dev INT NOT NULL,"
                            "  val DOUBLE PRECISION"
                            ") PARTITION BY RANGE (ts)")
                  .ok());
  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE metrics_2026_01 PARTITION OF metrics "
              "FOR VALUES FROM ('2026-01-01 00:00:00+00') TO ('2026-02-01 "
              "00:00:00+00')")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE metrics_2026_02 PARTITION OF metrics "
              "FOR VALUES FROM ('2026-02-01 00:00:00+00') TO ('2026-03-01 "
              "00:00:00+00')")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE metrics_2026_03 PARTITION OF metrics "
              "FOR VALUES FROM ('2026-03-01 00:00:00+00') TO ('2026-04-01 "
              "00:00:00+00')")
          .ok());

  ASSERT_TRUE(env.session
                  ->Execute("INSERT INTO metrics VALUES "
                            "('2026-01-15 10:05:00+00', 1, 10.0),"
                            "('2026-02-15 10:05:00+00', 1, 20.0),"
                            "('2026-03-01 12:00:00+00', 1, 30.0),"
                            "('2026-03-08 15:00:00+00', 2, 40.0),"
                            "('2026-03-20 10:05:00+00', 2, 50.0)")
                  .ok());

  // 1. Single-table range query prunes 2/3 partitions via derived `ts >= ...`
  //    and `ts < ...` bounds!
  auto exp1 = env.session->Execute(
      "EXPLAIN SELECT count(*) FROM metrics "
      "WHERE time_bucket('15 minutes', ts) >= '2026-02-01 00:00:00+00' "
      "AND time_bucket('15 minutes', ts) < '2026-03-01 00:00:00+00'");
  ASSERT_TRUE(exp1.ok()) << exp1.status().message();
  std::string exp1_text;
  for (const auto& r : exp1.value()[0].rows) {
    exp1_text += r[0].GetText() + "\n";
  }
  EXPECT_NE(exp1_text.find("metrics_2026_02"), std::string::npos) << exp1_text;
  EXPECT_EQ(exp1_text.find("metrics_2026_01"), std::string::npos) << exp1_text;
  EXPECT_EQ(exp1_text.find("metrics_2026_03"), std::string::npos) << exp1_text;

  auto q1 = env.session->Execute(
      "SELECT count(*) FROM metrics "
      "WHERE time_bucket('15 minutes', ts) >= '2026-02-01 00:00:00+00' "
      "AND time_bucket('15 minutes', ts) < '2026-03-01 00:00:00+00'");
  ASSERT_TRUE(q1.ok()) << q1.status().message();
  EXPECT_EQ(q1.value()[0].rows[0][0].GetInt8(), 1);

  // 2. Unaligned exact `=` folds to empty result cleanly.
  auto q_unaligned = env.session->Execute(
      "SELECT count(*) FROM metrics "
      "WHERE time_bucket('1 hour', ts) = '2026-02-15 10:15:00+00'");
  ASSERT_TRUE(q_unaligned.ok()) << q_unaligned.status().message();
  EXPECT_EQ(q_unaligned.value()[0].rows[0][0].GetInt8(), 0);

  // 3. Calendar month + 30-day offset: bucket 0 is 2026-01-31..2026-03-03,
  //    so `2026-03-01 12:00:00+00` MUST NOT be falsely pruned!
  auto q_cal_off = env.session->Execute(
      "SELECT val FROM metrics "
      "WHERE time_bucket('1 month', ts, \"offset\" => '30 days') = "
      "'2026-01-31 00:00:00+00' ORDER BY val");
  ASSERT_TRUE(q_cal_off.ok()) << q_cal_off.status().message();
  ASSERT_EQ(q_cal_off.value()[0].rows.size(), 2u);
  EXPECT_DOUBLE_EQ(q_cal_off.value()[0].rows[0][0].GetFloat8(), 20.0);
  EXPECT_DOUBLE_EQ(q_cal_off.value()[0].rows[1][0].GetFloat8(), 30.0);

  // 4. DST named timezone (`America/New_York`) across spring-forward day
  //    (2026-03-08 00:00 EST = 2026-03-08 05:00 UTC) preserves matching rows.
  auto q_dst = env.session->Execute(
      "SELECT val FROM metrics "
      "WHERE time_bucket('1 day', ts, 'America/New_York') = "
      "'2026-03-08 05:00:00+00'");
  ASSERT_TRUE(q_dst.ok()) << q_dst.status().message();
  ASSERT_EQ(q_dst.value()[0].rows.size(), 1u);
  EXPECT_DOUBLE_EQ(q_dst.value()[0].rows[0][0].GetFloat8(), 40.0);

  // 5. JOIN + HAVING pushdown: derived bounds push past JOIN and HAVING.
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE devs (id INT PRIMARY KEY, name TEXT)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("INSERT INTO devs VALUES (1, 'd1'), (2, 'd2')")
          .ok());

  auto q_join = env.session->Execute(
      "SELECT d.name, count(*) FROM metrics m JOIN devs d ON m.dev = d.id "
      "WHERE date_bin('1 hour', m.ts, '2026-01-01 00:00:00+00') = "
      "'2026-03-20 10:00:00+00' GROUP BY d.name");
  ASSERT_TRUE(q_join.ok()) << q_join.status().message();
  ASSERT_EQ(q_join.value()[0].rows.size(), 1u);
  EXPECT_EQ(q_join.value()[0].rows[0][0].GetText(), "d2");
  EXPECT_EQ(q_join.value()[0].rows[0][1].GetInt8(), 1);

  auto exp_having = env.session->Execute(
      "EXPLAIN SELECT time_bucket('1 hour', ts) AS b, count(*) "
      "FROM metrics GROUP BY b "
      "HAVING time_bucket('1 hour', ts) >= '2026-03-01 00:00:00+00'");
  ASSERT_TRUE(exp_having.ok()) << exp_having.status().message();
  std::string exp_h_text;
  for (const auto& r : exp_having.value()[0].rows) {
    exp_h_text += r[0].GetText() + "\n";
  }
  EXPECT_NE(exp_h_text.find("metrics_2026_03"), std::string::npos)
      << exp_h_text;
  EXPECT_EQ(exp_h_text.find("metrics_2026_01"), std::string::npos)
      << exp_h_text;
}

TEST(TimeSeriesAggregatesTest, FirstLastArgMinArgMaxCounterDeltaRateAndLttb) {
  TimeSeriesFuncEnv env("ts_aggs");

  ASSERT_TRUE(env.session
                  ->Execute("CREATE TABLE telemetry ("
                            "  id INT PRIMARY KEY,"
                            "  dev INT,"
                            "  ts TIMESTAMPTZ,"
                            "  temp DOUBLE PRECISION,"
                            "  bytes BIGINT,"
                            "  label TEXT"
                            ")")
                  .ok());

  ASSERT_TRUE(
      env.session
          ->Execute(
              "INSERT INTO telemetry VALUES "
              "(1, 1, '2026-06-01 00:00:00+00', 20.0, 100, 'c'),"
              "(2, 1, '2026-06-01 00:00:10+00', 25.0, 250, 'a'),"
              "(3, 1, '2026-06-01 00:00:20+00', 22.0, 50,  'b'),"  // counter reset!
              "(4, 1, '2026-06-01 00:00:30+00', NULL, 200, 'd'),"  // NULL val at latest ts!
              "(5, 1, NULL,                     99.0, 999, NULL),"  // NULL ts skipped!
              "(6, 2, '2026-06-01 00:00:00+00', 10.0, 500, 'x')")  // single point group
          .ok());

  // 1. first/last/arg_min/arg_max: NULL ts skipped, NULL val preserved at
  //    winning latest ts, TEXT key works cleanly with dynamic bytes tracking.
  auto fl = env.session->Execute(
      "SELECT dev, first(temp, ts), last(temp, ts), "
      "       arg_min(id, label), arg_max(id, label) "
      "FROM telemetry GROUP BY dev ORDER BY dev");
  ASSERT_TRUE(fl.ok()) << fl.status().message();
  ASSERT_EQ(fl.value()[0].rows.size(), 2u);
  EXPECT_DOUBLE_EQ(fl.value()[0].rows[0][1].GetFloat8(), 20.0);
  EXPECT_TRUE(fl.value()[0].rows[0][2].IsNull());
  EXPECT_EQ(fl.value()[0].rows[0][3].GetInt4(), 2);  // 'a' -> id=2
  EXPECT_EQ(fl.value()[0].rows[0][4].GetInt4(), 4);  // 'd' -> id=4
  EXPECT_DOUBLE_EQ(fl.value()[0].rows[1][1].GetFloat8(), 10.0);
  EXPECT_DOUBLE_EQ(fl.value()[0].rows[1][2].GetFloat8(), 10.0);

  // 2. counter_delta & rate with counter reset:
  //    dev=1: 100 -> 250 (+150), reset -> 50 (+50), 50 -> 200 (+150) => 350
  //    over 30s => rate = 350 / 30.
  //    dev=2: single point => counter_delta = 0.0, rate = NULL.
  auto cr = env.session->Execute(
      "SELECT dev, counter_delta(bytes, ts), rate(bytes, ts) "
      "FROM telemetry GROUP BY dev ORDER BY dev");
  ASSERT_TRUE(cr.ok()) << cr.status().message();
  ASSERT_EQ(cr.value()[0].rows.size(), 2u);
  EXPECT_DOUBLE_EQ(cr.value()[0].rows[0][1].GetFloat8(), 350.0);
  EXPECT_NEAR(cr.value()[0].rows[0][2].GetFloat8(), 350.0 / 30.0, 1e-9);
  EXPECT_DOUBLE_EQ(cr.value()[0].rows[1][1].GetFloat8(), 0.0);
  EXPECT_TRUE(cr.value()[0].rows[1][2].IsNull());

  // 3. Rolling Window frame verifies `const`-safety of Finalize (no in-place
  //    state mutation!).
  auto win = env.session->Execute(
      "SELECT id, counter_delta(bytes, ts) OVER ("
      "  PARTITION BY dev ORDER BY id "
      "  ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
      ") FROM telemetry WHERE dev = 1 AND ts IS NOT NULL ORDER BY id");
  ASSERT_TRUE(win.ok()) << win.status().message();
  ASSERT_EQ(win.value()[0].rows.size(), 4u);
  EXPECT_DOUBLE_EQ(win.value()[0].rows[0][1].GetFloat8(), 0.0);
  EXPECT_DOUBLE_EQ(win.value()[0].rows[1][1].GetFloat8(), 150.0);
  EXPECT_DOUBLE_EQ(win.value()[0].rows[2][1].GetFloat8(), 200.0);
  EXPECT_DOUBLE_EQ(win.value()[0].rows[3][1].GetFloat8(), 350.0);

  // 4. LTTB downsampling (resolution = 3 on spike waveform preserves endpoints
  //    + peak spike; resolution = 2 returns [first, last]).
  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE wave (x BIGINT PRIMARY KEY, y DOUBLE PRECISION)")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute("INSERT INTO wave VALUES "
                    "(0, 0.0), (1, 0.1), (2, 100.0), (3, 0.2), (4, 0.0)")
          .ok());

  auto lttb3 = env.session->Execute("SELECT lttb(x, y, 3) FROM wave");
  ASSERT_TRUE(lttb3.ok()) << lttb3.status().message();
  EXPECT_EQ(lttb3.value()[0].rows[0][0].ToPgText(),
            "[[0, 0], [2, 100], [4, 0]]");

  auto lttb2 = env.session->Execute("SELECT lttb(x, y, 2) FROM wave");
  ASSERT_TRUE(lttb2.ok()) << lttb2.status().message();
  EXPECT_EQ(lttb2.value()[0].rows[0][0].ToPgText(), "[[0, 0], [4, 0]]");

  // LTTB TIMESTAMPTZ output uses ISO-8601 string keys.
  auto lttb_tz = env.session->Execute(
      "SELECT lttb(ts, bytes, 2) FROM telemetry WHERE dev = 1");
  ASSERT_TRUE(lttb_tz.ok()) << lttb_tz.status().message();
  EXPECT_EQ(lttb_tz.value()[0].rows[0][0].ToPgText(),
            "[[\"2026-06-01 00:00:00+00\", 100], "
            "[\"2026-06-01 00:00:30+00\", 200]]");

  // LTTB resolution < 2 rejected with 22023.
  auto lttb_bad = env.session->Execute("SELECT lttb(x, y, 1) FROM wave");
  ASSERT_FALSE(lttb_bad.ok());
  EXPECT_EQ(lttb_bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
}

TEST(GapfillBinderAndGucTest, GucLifecycleAndBinderValidationRules) {
  TimeSeriesFuncEnv env("gapfill_binder_guc");

  // 1. GUC SHOW / SET / SET LOCAL / ROLLBACK / RESET.
  auto show_def = env.session->Execute("SHOW rocksql.max_gapfill_buckets");
  ASSERT_TRUE(show_def.ok()) << show_def.status().message();
  EXPECT_EQ(show_def.value()[0].rows[0][0].GetText(), "1000000");

  ASSERT_TRUE(
      env.session->Execute("SET rocksql.max_gapfill_buckets = 5000").ok());
  EXPECT_EQ(env.session->Execute("SHOW rocksql.max_gapfill_buckets")
                .value()[0]
                .rows[0][0]
                .GetText(),
            "5000");

  ASSERT_TRUE(env.session->Execute("BEGIN").ok());
  ASSERT_TRUE(
      env.session->Execute("SET LOCAL rocksql.max_gapfill_buckets = 123").ok());
  EXPECT_EQ(env.session->Execute("SHOW rocksql.max_gapfill_buckets")
                .value()[0]
                .rows[0][0]
                .GetText(),
            "123");
  ASSERT_TRUE(env.session->Execute("ROLLBACK").ok());
  EXPECT_EQ(env.session->Execute("SHOW rocksql.max_gapfill_buckets")
                .value()[0]
                .rows[0][0]
                .GetText(),
            "5000");

  ASSERT_TRUE(env.session->Execute("RESET rocksql.max_gapfill_buckets").ok());
  EXPECT_EQ(env.session->Execute("SHOW rocksql.max_gapfill_buckets")
                .value()[0]
                .rows[0][0]
                .GetText(),
            "1000000");

  // 2. Binder validation rules for `time_bucket_gapfill`, `locf`, `interpolate`.
  ASSERT_TRUE(env.session
                  ->Execute("CREATE TABLE readings ("
                            "  ts TIMESTAMPTZ NOT NULL,"
                            "  dev INT NOT NULL,"
                            "  temp DOUBLE PRECISION,"
                            "  note TEXT"
                            ")")
                  .ok());

  auto bind_sql =
      [&](const std::string& sql) -> Result<std::unique_ptr<BoundStatement>> {
    auto parsed = Parser::Parse(sql);
    if (!parsed.ok()) {
      return parsed.status();
    }
    CatalogView cv(env.db->catalog());
    return Binder::Bind(*parsed.value()[0], cv);
  };

  // Valid query with `locf` BEFORE `time_bucket_gapfill` and WHERE-inferred
  // strict `>` / inclusive `<=` bounds!
  auto ok_bind = bind_sql(
      "SELECT locf(AVG(temp)), interpolate(AVG(temp)), "
      "       time_bucket_gapfill('5 minutes', ts) AS b, dev "
      "FROM readings "
      "WHERE ts > '2026-06-01 00:00:00+00' AND ts <= '2026-06-01 01:00:00+00' "
      "GROUP BY b, dev");
  ASSERT_TRUE(ok_bind.ok()) << ok_bind.status().message();
  const auto& sel = static_cast<const BoundSelect&>(*ok_bind.value());
  ASSERT_TRUE(sel.gapfill_spec.has_value());
  EXPECT_EQ(sel.gapfill_spec->bucket_group_by_idx, 0u);
  EXPECT_TRUE(sel.gapfill_spec->start_exclusive);
  EXPECT_TRUE(sel.gapfill_spec->finish_inclusive);
  EXPECT_EQ(sel.gapfill_exprs.size(), 2u);

  // `locf` without `time_bucket_gapfill` -> 0A000.
  auto err_no_gf =
      bind_sql("SELECT dev, locf(AVG(temp)) FROM readings GROUP BY dev");
  ASSERT_FALSE(err_no_gf.ok());
  EXPECT_EQ(err_no_gf.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  // `interpolate` on TEXT -> 42883.
  auto err_bad_interp = bind_sql(
      "SELECT time_bucket_gapfill('5 min', ts, '2026-06-01 00:00+00', "
      "'2026-06-01 01:00+00') AS b, interpolate(min(note)) "
      "FROM readings GROUP BY b");
  ASSERT_FALSE(err_bad_interp.ok());
  EXPECT_EQ(err_bad_interp.status().sql_state(), SqlState::UNDEFINED_FUNCTION);

  // Missing GROUP BY -> 0A000.
  auto err_no_gb = bind_sql(
      "SELECT time_bucket_gapfill('5 min', ts, '2026-06-01 00:00+00', "
      "'2026-06-01 01:00+00') FROM readings");
  ASSERT_FALSE(err_no_gb.ok());
  EXPECT_EQ(err_no_gb.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  // GROUPING SETS / ROLLUP -> 0A000.
  auto err_gsets = bind_sql(
      "SELECT time_bucket_gapfill('5 min', ts, '2026-06-01 00:00+00', "
      "'2026-06-01 01:00+00') AS b, dev, count(*) "
      "FROM readings GROUP BY ROLLUP(b, dev)");
  ASSERT_FALSE(err_gsets.ok());
  EXPECT_EQ(err_gsets.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  // Missing both explicit bounds and WHERE bounds -> 22023.
  auto err_no_bounds = bind_sql(
      "SELECT time_bucket_gapfill('5 min', ts) AS b, count(*) "
      "FROM readings GROUP BY b");
  ASSERT_FALSE(err_no_bounds.ok());
  EXPECT_EQ(err_no_bounds.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // 3. EXPLAIN verifies PhysicalGapfillNode formatting, redundant outer Sort
  //    elimination (nullable group key + ORDER BY dev, b), and preservation of
  //    `COALESCE(COUNT(*), 0)` against non-null folding!
  ASSERT_TRUE(env.session
                  ->Execute("CREATE TABLE nullable_readings ("
                            "  ts TIMESTAMPTZ NOT NULL,"
                            "  dev INT,"
                            "  temp DOUBLE PRECISION"
                            ")")
                  .ok());
  auto exp_gf = env.session->Execute(
      "EXPLAIN SELECT time_bucket_gapfill('5 minutes', ts, "
      "'2026-06-01 00:00:00+00', '2026-06-01 01:00:00+00') AS b, "
      "dev, locf(AVG(temp)), interpolate(AVG(temp)), COALESCE(COUNT(*), 0) "
      "FROM nullable_readings "
      "GROUP BY b, dev "
      "HAVING locf(AVG(temp)) > 0 "
      "ORDER BY dev, b");
  ASSERT_TRUE(exp_gf.ok()) << exp_gf.status().message();
  std::string exp_text;
  for (const auto& r : exp_gf.value()[0].rows) {
    exp_text += r[0].GetText() + "\n";
  }
  EXPECT_NE(exp_text.find("Gapfill ("), std::string::npos) << exp_text;
  EXPECT_NE(exp_text.find("locf=["), std::string::npos) << exp_text;
  EXPECT_NE(exp_text.find("interpolate=["), std::string::npos) << exp_text;
  EXPECT_NE(exp_text.find("COALESCE("), std::string::npos) << exp_text;
  // Redundant outer Sort above Gapfill MUST be eliminated (only 1 Sort total!).
  const size_t first_sort = exp_text.find("-> Sort");
  const size_t top_sort = exp_text.find("Sort (");
  EXPECT_EQ(top_sort, first_sort + 3) << exp_text;
  EXPECT_EQ(exp_text.find("Sort (", first_sort + 4), std::string::npos)
      << exp_text;
}

}  // namespace
}  // namespace rocksql
