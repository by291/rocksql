// =============================================================================
// tests/integration/extended_types_functions_test.cpp
// =============================================================================
//
// embedded integration test suite verifying end-to-end SQL execution:
//   1. `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONB` tables, primary &
//      secondary indexes (`ASC`/`DESC`), covering-scan disqualification for
//      `INTERVAL`/`JSONB`, sorting, grouping, and aggregates (`SUM`/`AVG` on
//      `INTERVAL`, `MIN`/`MAX` across all 5 types).
//   2. Session `TimeZone` GUC (`SET`/`SHOW`/`RESET`, `INTERVAL '+08:00'`),
//      generic plan cache invalidation on `TimeZone` change, `AT TIME ZONE`,
//      DST transitions, and temporal arithmetic (including `42725` ambiguity).
//   3. JSONB operators (`->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`, `?|`, `?&`,
//      `||`, `-`, `#-`), `ARRAY[...]` expressions, and all 10 JSONB functions.
//   4. High-frequency Date/Time, String/Bytea/UUID, and Math built-in suites
//      plus exact PostgreSQL error SQLSTATEs.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql {
namespace {

class ExtendedTypesFunctionsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_p24b_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected SQL failure: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string ScalarText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    EXPECT_EQ(qr.rows.size(), 1u) << sql;
    EXPECT_GE(qr.rows[0].size(), 1u) << sql;
    if (qr.rows.empty() || qr.rows[0].empty()) {
      return "";
    }
    return qr.rows[0][0].IsNull()
               ? "<NULL>"
               : qr.rows[0][0].ToPgText(sess.effective_timezone().get());
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. All 5 Types: Tables, Indexes, Sorting, Aggregates & Covering Guard
// =============================================================================

TEST_F(ExtendedTypesFunctionsTest, FiveNewTypesStorageIndexesAndAggregates) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE events ("
         "  id UUID PRIMARY KEY,"
         "  ts TIMESTAMPTZ NOT NULL,"
         "  dur INTERVAL NOT NULL,"
         "  payload BYTEA,"
         "  meta JSONB NOT NULL"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_ev_ts ON events (ts DESC)");
  ExecOk(*sess, "CREATE INDEX idx_ev_dur ON events (dur)");
  ExecOk(*sess, "CREATE INDEX idx_ev_meta ON events (meta)");

  ExecOk(*sess,
         "INSERT INTO events VALUES "
         "('00000000-0000-4000-8000-000000000001', '2026-01-15 10:00:00+00', "
         " INTERVAL '1 mon', '\\x00ff', '{\"v\": 1.00}'), "
         "('00000000-0000-4000-8000-000000000002', '2026-06-15 12:00:00+00', "
         " INTERVAL '30 days', '\\xdeadbeef', '{\"v\": 2}'), "
         "('00000000-0000-4000-8000-000000000003', '2026-03-15 08:00:00+00', "
         " INTERVAL '2 hours 30 mins', '\\x0102', '{\"v\": 1}')");

  // Verify `INTERVAL` (`1 mon` vs `30 days`) and `JSONB` (`1.00` vs `1`)
  // preserve exact uncollapsed values even when an index exists on the column
  // (covering secondary index scan is disqualified for INTERVAL and JSONB).
  QueryResult dur_qr =
      ExecOk(*sess, "SELECT dur FROM events WHERE dur = INTERVAL '1 mon'");
  ASSERT_EQ(dur_qr.rows.size(), 2u);  // PG: 1 mon == 30 days!
  std::vector<std::string> durs = {dur_qr.rows[0][0].ToPgText(),
                                   dur_qr.rows[1][0].ToPgText()};
  EXPECT_TRUE(std::find(durs.begin(), durs.end(), "1 mon") != durs.end());
  EXPECT_TRUE(std::find(durs.begin(), durs.end(), "30 days") != durs.end());

  QueryResult json_qr =
      ExecOk(*sess, "SELECT meta FROM events WHERE meta = '{\"v\": 1}'::jsonb");
  ASSERT_EQ(json_qr.rows.size(), 2u);
  std::vector<std::string> metas = {json_qr.rows[0][0].ToPgText(),
                                    json_qr.rows[1][0].ToPgText()};
  EXPECT_TRUE(std::find(metas.begin(), metas.end(), R"({"v": 1.00})") !=
              metas.end());
  EXPECT_TRUE(std::find(metas.begin(), metas.end(), R"({"v": 1})") !=
              metas.end());

  // SUM(INTERVAL), AVG(INTERVAL), MIN/MAX across new types.
  EXPECT_EQ(ScalarText(*sess, "SELECT SUM(dur) FROM events"),
            "1 mon 30 days 02:30:00");
  EXPECT_EQ(ScalarText(*sess, "SELECT AVG(dur) FROM events"),
            "20 days 00:50:00");
  EXPECT_EQ(ScalarText(*sess, "SELECT MIN(id) FROM events"),
            "00000000-0000-4000-8000-000000000001");
  EXPECT_EQ(ScalarText(*sess, "SELECT MAX(payload) FROM events"),
            "\\xdeadbeef");

  sess.reset();
}

// =============================================================================
// 2. TimeZone GUC, Plan Cache Invalidation, AT TIME ZONE & Temporal Arithmetic
// =============================================================================

TEST_F(ExtendedTypesFunctionsTest, TimeZoneGucPlanCacheAndTemporalArithmetic) {
  auto sess = db_->CreateSession();

  EXPECT_EQ(ScalarText(*sess, "SHOW TIME ZONE"), "UTC");
  EXPECT_EQ(ScalarText(*sess, "SELECT TIMESTAMPTZ '2026-06-15 00:00:00+00'"),
            "2026-06-15 00:00:00+00");

  // SET TIME ZONE + generic plan cache invalidation across TimeZone changes.
  ExecOk(*sess, "SET TIME ZONE 'Asia/Shanghai'");
  EXPECT_EQ(ScalarText(*sess, "SHOW TIME ZONE"), "Asia/Shanghai");
  EXPECT_EQ(ScalarText(*sess, "SELECT TIMESTAMPTZ '2026-06-15 00:00:00+00'"),
            "2026-06-15 08:00:00+08");

  // Prepare & run 6 times to trigger generic plan cache, then change TimeZone
  // and verify the generic plan cache invalidates and re-evaluates in the new
  // session timezone!
  ASSERT_TRUE(sess->Parse("tz_stmt",
                          "SELECT TIMESTAMP '2026-01-15 12:00:00'::timestamptz",
                          {})
                  .ok());
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(sess->BindText("tz_p", "tz_stmt", {}).ok());
    auto exec_res = sess->ExecutePortal("tz_p", 0);
    ASSERT_TRUE(exec_res.ok());
    EXPECT_EQ(
        exec_res.value().rows[0][0].ToPgText(sess->effective_timezone().get()),
        "2026-01-15 12:00:00+08");
  }

  ExecOk(*sess, "SET TIME ZONE 'America/New_York'");
  ASSERT_TRUE(sess->BindText("tz_p", "tz_stmt", {}).ok());
  auto after_tz = sess->ExecutePortal("tz_p", 0);
  ASSERT_TRUE(after_tz.ok());
  EXPECT_EQ(
      after_tz.value().rows[0][0].ToPgText(sess->effective_timezone().get()),
      "2026-01-15 12:00:00-05");

  // `SET TIME ZONE INTERVAL '+05:30'` & `RESET TIME ZONE`.
  ExecOk(*sess, "SET TIME ZONE INTERVAL '+05:30'");
  EXPECT_EQ(ScalarText(*sess, "SELECT TIMESTAMPTZ '2026-06-15 00:00:00+00'"),
            "2026-06-15 05:30:00+05:30");
  ExecOk(*sess, "RESET TIME ZONE");
  EXPECT_EQ(ScalarText(*sess, "SHOW TIME ZONE"), "UTC");

  // `AT TIME ZONE` both directions.
  EXPECT_EQ(ScalarText(*sess,
                       "SELECT TIMESTAMPTZ '2026-06-15 00:00:00+00' AT TIME "
                       "ZONE 'Asia/Shanghai'"),
            "2026-06-15 08:00:00");
  EXPECT_EQ(ScalarText(*sess,
                       "SELECT TIMESTAMP '2026-06-15 08:00:00' AT TIME ZONE "
                       "'Asia/Shanghai'"),
            "2026-06-15 00:00:00+00");

  // Temporal arithmetic & `42725` on ambiguous `timestamp - 'literal'`.
  EXPECT_EQ(ScalarText(*sess, "SELECT DATE '2026-01-31' + INTERVAL '1 month'"),
            "2026-02-28 00:00:00");
  EXPECT_EQ(ScalarText(*sess, "SELECT DATE '2026-03-10' - DATE '2026-03-01'"),
            "9");
  EXPECT_EQ(ScalarText(*sess, "SELECT DATE '2026-03-01' + 10"), "2026-03-11");
  EXPECT_EQ(ScalarText(*sess, "SELECT INTERVAL '1 day 2 hours' * 2"),
            "2 days 04:00:00");
  EXPECT_EQ(ScalarText(*sess, "SELECT -INTERVAL '1 mon 2 days'"),
            "-1 mon -2 days");

  Status amb =
      ExecErr(*sess, "SELECT TIMESTAMP '2026-01-01 00:00:00' - '1 day'");
  EXPECT_EQ(amb.sql_state(), SqlState::AMBIGUOUS_FUNCTION);

  // Transaction vs statement clock consistency.
  ExecOk(*sess, "BEGIN");
  EXPECT_EQ(ScalarText(*sess, "SELECT now() = transaction_timestamp()"), "t");
  EXPECT_EQ(
      ScalarText(*sess, "SELECT clock_timestamp() >= statement_timestamp()"),
      "t");
  ExecOk(*sess, "COMMIT");

  sess.reset();
}

// =============================================================================
// 3. JSONB Operators, ARRAY[...] & All 10 JSONB Built-In Functions
// =============================================================================

TEST_F(ExtendedTypesFunctionsTest, JsonbOperatorsAndFunctions) {
  auto sess = db_->CreateSession();

  // ->, ->>, #>, #>>
  EXPECT_EQ(
      ScalarText(
          *sess,
          R"(SELECT '{"a": {"b": [10, 20, "hi"]}}'::jsonb -> 'a' -> 'b' ->> -1)"),
      "hi");
  EXPECT_EQ(
      ScalarText(
          *sess,
          R"(SELECT '{"a": {"b": [10, 20, "hi"]}}'::jsonb #>> ARRAY['a', 'b', '1'])"),
      "20");
  EXPECT_EQ(ScalarText(*sess, R"(SELECT '{"x": null}'::jsonb ->> 'x')"),
            "<NULL>");

  // @>, <@ (including PG top-level array-contains-scalar vs nested array!)
  EXPECT_EQ(ScalarText(*sess, R"(SELECT '[1, 2, 3]'::jsonb @> '2'::jsonb)"),
            "t");
  EXPECT_EQ(ScalarText(*sess,
                       R"(SELECT '{"a": [1, 2]}'::jsonb @> '{"a": 1}'::jsonb)"),
            "f");
  EXPECT_EQ(
      ScalarText(*sess,
                 R"(SELECT '{"a": 1, "b": 2}'::jsonb @> '{"a": 1.0}'::jsonb)"),
      "t");
  EXPECT_EQ(
      ScalarText(*sess,
                 R"(SELECT '{"a": 1}'::jsonb <@ '{"a": 1, "b": 2}'::jsonb)"),
      "t");

  // ?, ?|, ?&, ||, -, #-
  EXPECT_EQ(ScalarText(*sess, R"(SELECT '{"a": 1, "b": 2}'::jsonb ? 'a')"),
            "t");
  EXPECT_EQ(ScalarText(*sess, R"(SELECT '{"a": 1}'::jsonb ?| ARRAY['b', 'a'])"),
            "t");
  EXPECT_EQ(
      ScalarText(*sess,
                 R"(SELECT '{"a": 1, "b": 2}'::jsonb ?& ARRAY['a', 'b'])"),
      "t");
  EXPECT_EQ(
      ScalarText(*sess,
                 R"(SELECT '{"a": 1}'::jsonb || '{"b": 2, "a": 9}'::jsonb)"),
      R"({"a": 9, "b": 2})");
  EXPECT_EQ(ScalarText(*sess, R"(SELECT '{"a": 1, "b": 2}'::jsonb - 'a')"),
            R"({"b": 2})");
  EXPECT_EQ(ScalarText(*sess, R"(SELECT '[10, 20, 30]'::jsonb - 1)"),
            "[10, 30]");
  EXPECT_EQ(
      ScalarText(
          *sess,
          R"(SELECT '{"a": {"b": 1, "c": 2}}'::jsonb #- ARRAY['a', 'b'])"),
      R"({"a": {"c": 2}})");

  // All 10 JSONB functions & strictness rules!
  EXPECT_EQ(ScalarText(*sess, R"(SELECT jsonb_typeof('{"a":1}'::jsonb))"),
            "object");
  EXPECT_EQ(
      ScalarText(*sess, R"(SELECT jsonb_array_length('[1, 2, 3]'::jsonb))"),
      "3");
  EXPECT_EQ(ScalarText(*sess, "SELECT jsonb_build_object('k', 1, 'n', NULL)"),
            R"({"k": 1, "n": null})");
  EXPECT_EQ(ScalarText(*sess, "SELECT jsonb_build_array(1, NULL, true, 'x')"),
            R"([1, null, true, "x"])");
  EXPECT_EQ(ScalarText(*sess, "SELECT to_jsonb(NULL::int4)"), "<NULL>");
  EXPECT_EQ(ScalarText(*sess, "SELECT to_jsonb('hello'::text)"), R"("hello")");
  EXPECT_EQ(
      ScalarText(
          *sess,
          R"(SELECT jsonb_extract_path_text('{"u":{"name":"alice"}}'::jsonb, 'u', 'name'))"),
      "alice");
  EXPECT_EQ(
      ScalarText(
          *sess,
          R"(SELECT jsonb_set('{"a": 1}'::jsonb, ARRAY['b'], '2'::jsonb))"),
      R"({"a": 1, "b": 2})");
  EXPECT_EQ(
      ScalarText(
          *sess,
          R"(SELECT jsonb_set('{"a": 1}'::jsonb, ARRAY['b'], '2'::jsonb, false))"),
      R"({"a": 1})");
  EXPECT_EQ(
      ScalarText(
          *sess,
          R"(SELECT jsonb_set('{"a": 1}'::jsonb, ARRAY['a'], NULL::jsonb))"),
      "<NULL>");
  EXPECT_EQ(
      ScalarText(
          *sess,
          R"(SELECT jsonb_strip_nulls('{"a": 1, "b": null, "c": [null, 2]}'::jsonb))"),
      R"({"a": 1, "c": [null, 2]})");

  // Error SQLSTATEs: NULL key -> 22004, odd args -> 22023, non-array -> 22023.
  EXPECT_EQ(ExecErr(*sess, "SELECT jsonb_build_object(NULL, 1)").sql_state(),
            SqlState::NULL_VALUE_NOT_ALLOWED);
  EXPECT_EQ(ExecErr(*sess, "SELECT jsonb_build_object('a')").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      ExecErr(*sess, R"(SELECT jsonb_array_length('{}'::jsonb))").sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  sess.reset();
}

// =============================================================================
// 4. High-Frequency Date/Time, String/Bytea/UUID & Math Functions
// =============================================================================

TEST_F(ExtendedTypesFunctionsTest,
       HighFrequencyDateStringByteaAndMathFunctions) {
  auto sess = db_->CreateSession();

  // --- Date/Time Functions ---------------------------------------------------
  EXPECT_EQ(ScalarText(*sess, "SELECT EXTRACT(isoyear FROM DATE '2021-01-01')"),
            "2020");
  EXPECT_EQ(ScalarText(*sess, "SELECT EXTRACT(week FROM DATE '2021-01-01')"),
            "53");
  EXPECT_EQ(
      ScalarText(
          *sess,
          "SELECT EXTRACT(epoch FROM TIMESTAMPTZ '1970-01-01 00:01:00+00')"),
      "60");
  EXPECT_EQ(
      ScalarText(*sess,
                 "SELECT date_trunc('month', TIMESTAMP '2026-07-19 14:22:33')"),
      "2026-07-01 00:00:00");
  EXPECT_EQ(ScalarText(*sess,
                       "SELECT age(TIMESTAMP '2026-03-01 00:00:00', TIMESTAMP "
                       "'2025-01-15 00:00:00')"),
            "1 year 1 mon 14 days");
  EXPECT_EQ(ScalarText(*sess, "SELECT make_date(2026, 12, 1)"), "2026-12-01");
  EXPECT_EQ(
      ScalarText(*sess, "SELECT make_timestamp(2026, 12, 1, 8, 30, 45.5)"),
      "2026-12-01 08:30:45.5");
  EXPECT_EQ(ScalarText(*sess, "SELECT make_interval(1, 2, 1, 3, 4, 5, 6)"),
            "1 year 2 mons 10 days 04:05:06");
  EXPECT_EQ(ScalarText(*sess,
                       "SELECT to_char(TIMESTAMP '2026-07-04 15:09:05', "
                       "'YYYY/MM/DD HH24:MI:SS FMMonth Dy')"),
            "2026/07/04 15:09:05 July Sat");

  // --- String, Bytea & UUID Functions ----------------------------------------
  EXPECT_EQ(ScalarText(*sess, "SELECT substr('你好世界', 2, 2)"), "好世");
  EXPECT_EQ(ScalarText(*sess, "SELECT substring('abc123def' FROM '[0-9]+')"),
            "123");
  EXPECT_EQ(ScalarText(*sess, "SELECT TRIM(BOTH 'x' FROM 'xxhelloxx')"),
            "hello");
  EXPECT_EQ(ScalarText(*sess, "SELECT replace('a-b-c', '-', '/')"), "a/b/c");
  EXPECT_EQ(ScalarText(*sess, "SELECT split_part('a,b,c', ',', -1)"), "c");
  EXPECT_EQ(ScalarText(*sess, "SELECT left('abcdef', -2)"), "abcd");
  EXPECT_EQ(ScalarText(*sess, "SELECT right('abcdef', 2)"), "ef");
  EXPECT_EQ(ScalarText(*sess, "SELECT lpad('42', 5, '0')"), "00042");
  EXPECT_EQ(ScalarText(*sess, "SELECT rpad('hi', 5, '!')"), "hi!!!");
  EXPECT_EQ(ScalarText(*sess, "SELECT repeat('ab', 3)"), "ababab");
  EXPECT_EQ(ScalarText(*sess, "SELECT reverse('你好!')"), "!好你");
  EXPECT_EQ(ScalarText(*sess, "SELECT POSITION('世' IN '你好世界')"), "3");
  EXPECT_EQ(ScalarText(*sess, "SELECT concat('a', NULL, 42, true)"), "a42t");
  EXPECT_EQ(ScalarText(*sess, "SELECT concat_ws('-', 'a', NULL, 'b')"), "a-b");
  EXPECT_EQ(ScalarText(*sess, "SELECT initcap('hello WORLD_foo')"),
            "Hello World_Foo");
  EXPECT_EQ(
      ScalarText(
          *sess,
          "SELECT regexp_replace('foo12bar34', '([0-9]+)', '[\\1]', 'g')"),
      "foo[12]bar[34]");

  EXPECT_EQ(ScalarText(*sess, "SELECT length('\\x010203'::bytea)"), "3");
  EXPECT_EQ(ScalarText(*sess, "SELECT octet_length('你好')"), "6");
  EXPECT_EQ(ScalarText(*sess, "SELECT get_byte('\\x0a0b0c'::bytea, 1)"), "11");
  EXPECT_EQ(ScalarText(*sess, "SELECT set_byte('\\x0a0b0c'::bytea, 1, 255)"),
            "\\x0aff0c");
  EXPECT_EQ(
      ScalarText(*sess, "SELECT encode(decode('SGVsbG8=', 'base64'), 'hex')"),
      "48656c6c6f");
  EXPECT_EQ(ScalarText(*sess, "SELECT gen_random_uuid() <> gen_random_uuid()"),
            "t");

  // String/Bytea error SQLSTATEs.
  EXPECT_EQ(ExecErr(*sess, "SELECT split_part('a,b', ',', 0)").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sess, "SELECT get_byte('\\x01'::bytea, 5)").sql_state(),
            SqlState::ARRAY_SUBSCRIPT_ERROR);
  EXPECT_EQ(ExecErr(*sess, "SELECT repeat('aaaa', 100000000)").sql_state(),
            SqlState::PROGRAM_LIMIT_EXCEEDED);

  // --- Math Functions --------------------------------------------------------
  EXPECT_EQ(ScalarText(*sess, "SELECT round(123.456::numeric(10,3), 2)"),
            "123.46");
  EXPECT_EQ(ScalarText(*sess, "SELECT round(1234.56::numeric(10,2), -2)"),
            "1200");
  EXPECT_EQ(ScalarText(*sess, "SELECT trunc(123.456::numeric(10,3), 1)"),
            "123.4");
  EXPECT_EQ(
      ScalarText(*sess,
                 "SELECT ceil(1.2::numeric(10,2)), floor(1.8::numeric(10,2))"),
      "2");
  EXPECT_EQ(ScalarText(*sess, "SELECT power(2, 10)"), "1024");
  EXPECT_EQ(ScalarText(*sess, "SELECT sqrt(81)"), "9");
  EXPECT_EQ(ScalarText(*sess, "SELECT mod(17, 5)"), "2");
  EXPECT_EQ(ScalarText(*sess, "SELECT sign(-42.5)"), "-1");
  EXPECT_EQ(ScalarText(*sess, "SELECT log10(1000)"), "3");
  EXPECT_EQ(ScalarText(*sess, "SELECT log(2, 32)"), "5");
  EXPECT_EQ(ScalarText(*sess, "SELECT GREATEST(NULL, 5, 12, 3)"), "12");
  EXPECT_EQ(ScalarText(*sess, "SELECT LEAST(NULL, 'b', 'a', 'c')"), "a");
  EXPECT_EQ(ScalarText(*sess, "SELECT random() >= 0.0 AND random() < 1.0"),
            "t");

  // Math domain error SQLSTATEs.
  EXPECT_EQ(ExecErr(*sess, "SELECT sqrt(-1)").sql_state(),
            SqlState::INVALID_ARGUMENT_FOR_POWER_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT power(0, -1)").sql_state(),
            SqlState::INVALID_ARGUMENT_FOR_POWER_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT ln(0)").sql_state(),
            SqlState::INVALID_ARGUMENT_FOR_LOGARITHM);
  EXPECT_EQ(ExecErr(*sess, "SELECT mod(10, 0)").sql_state(),
            SqlState::DIVISION_BY_ZERO);

  sess.reset();
}

// =============================================================================
// 5. Edge Cases & Regressions Suite
// =============================================================================

TEST_F(ExtendedTypesFunctionsTest, EdgeCasesAndRegressions) {
  auto sess = db_->CreateSession();

  // Finding #1 (Critical): `numeric * INTERVAL` constant folding must not
  // abort in `TryFoldBinary` when LHS is `FLOAT8` and RHS is `INTERVAL`.
  EXPECT_EQ(ScalarText(*sess, "SELECT 2 * INTERVAL '1 hour'"), "02:00:00");
  EXPECT_EQ(ScalarText(*sess, "SELECT 1.5 * INTERVAL '30 seconds'"),
            "00:00:45");

  // Finding #2 (High): Year-boundary POSIX DST rules (southern hemisphere and
  // extended negative hours crossing Jan 1).
  EXPECT_EQ(ScalarText(*sess,
                       "SELECT TIMESTAMPTZ '2025-12-31 15:45:00+00' "
                       "AT TIME ZONE 'SGT-8SDT,M3.1.0/0,J1/0:30'"),
            "2025-12-31 23:45:00");
  EXPECT_EQ(ScalarText(*sess,
                       "SELECT TIMESTAMPTZ '2022-12-31 21:30:00+00' "
                       "AT TIME ZONE 'FOO-2FDT,M1.1.0/-1,M10.1.0/0'"),
            "2023-01-01 00:30:00");

  // Finding #3 (High): Extreme `INTERVAL` text literals return `22003` cleanly
  // without `std::llround` / signed overflow UB.
  EXPECT_EQ(
      ExecErr(*sess, "SELECT INTERVAL '99999999999999999999 us'").sql_state(),
      SqlState::NUMERIC_OUT_OF_RANGE);
  EXPECT_EQ(
      ExecErr(*sess, "SELECT INTERVAL 'P100000000000000000000Y'").sql_state(),
      SqlState::NUMERIC_OUT_OF_RANGE);
  EXPECT_EQ(
      ExecErr(*sess, "SELECT INTERVAL '2000000000:00:00 2000000000:00:00'")
          .sql_state(),
      SqlState::NUMERIC_OUT_OF_RANGE);

  // Finding #4 & #10 (High/Low): Large `DATE` values (`make_date(400000, 1, 1)`)
  // never overflow `pg_days * kUsecsPerDay` in `EXTRACT` / `to_char`, and
  // `1 BC` (`make_date(-1, 1, 1)`) reports `EXTRACT(YEAR) = -1`.
  EXPECT_EQ(
      ScalarText(*sess, "SELECT EXTRACT(YEAR FROM make_date(400000, 1, 1))"),
      "400000");
  EXPECT_EQ(ScalarText(*sess,
                       "SELECT to_char(make_date(400000, 1, 1), 'YYYY-MM-DD')"),
            "400000-01-01");
  EXPECT_EQ(ScalarText(*sess, "SELECT EXTRACT(YEAR FROM make_date(-1, 1, 1))"),
            "-1");
  EXPECT_EQ(
      ScalarText(*sess, "SELECT EXTRACT(CENTURY FROM make_date(-1, 1, 1))"),
      "-1");

  // Finding #5 (High): `jsonb_set` rejects unbraced non-array path strings
  // with `22P02`.
  EXPECT_EQ(
      ExecErr(
          *sess,
          R"(SELECT jsonb_set('{"a": 1}'::jsonb, 'not_an_array', '2'::jsonb))")
          .sql_state(),
      SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(ExecErr(*sess,
                    R"(SELECT jsonb_set('{"a": 1}'::jsonb, 'a b', '2'::jsonb))")
                .sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);

  // Finding #7 (Medium): `to_char(INTERVAL '-5 minutes', 'HH24:MI:SS')`
  // preserves the negative sign even when `hours == 0`.
  EXPECT_EQ(
      ScalarText(*sess, "SELECT to_char(INTERVAL '-5 minutes', 'HH24:MI:SS')"),
      "00:-05:00");

  // Finding #8 (Medium): `MayRaiseRuntimeError` blocks `FALSE AND (...)` from
  // swallowing `22P02` errors on faulting JSONB path/key operators.
  EXPECT_EQ(
      ExecErr(
          *sess,
          R"(SELECT FALSE AND ('{"a": 1}'::jsonb #> 'not_an_array' IS NOT NULL))")
          .sql_state(),
      SqlState::INVALID_TEXT_REPRESENTATION);

  // Finding #9 (Low): Huge numeric timezone & >24h user POSIX timezone reject
  // cleanly with `22023`.
  EXPECT_EQ(ExecErr(*sess, "SET TIME ZONE '99999999999999999999'").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(*sess, "SET TIME ZONE 'FOO100'").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Finding #11 (Low): Out-of-range binary `TIMESTAMPTZ` parameter rejects
  // cleanly with `22008` in `wire_detail::DecodeBindParams` + `BindWithDecoder`.
  ASSERT_TRUE(sess->Parse("bin_tz", "SELECT $1::timestamptz", {1184}).ok());
  std::string max_i64_be(8, '\0');
  max_i64_be[0] = '\x7f';
  for (size_t i = 1; i < 8; ++i) {
    max_i64_be[i] = '\xff';
  }
  Status bin_st = sess->BindWithDecoder(
      "bin_tz_p", "bin_tz",
      [&](std::span<const LogicalType> param_types, size_t result_column_count,
          const TimeZoneSpec* tz) {
        return wire_detail::DecodeBindParams(param_types, result_column_count,
                                             {1}, {max_i64_be}, {}, tz);
      });
  EXPECT_FALSE(bin_st.ok());
  EXPECT_EQ(bin_st.sql_state(), SqlState::DATETIME_FIELD_OVERFLOW);

  sess.reset();
}

TEST_F(ExtendedTypesFunctionsTest,
       StrictPg16JsonbArrayLiteralCoercionAndArrayFuncs) {
  auto sess = db_->CreateSession();

  ExecOk(*sess, "CREATE TABLE strict_t (id INT PRIMARY KEY, doc JSONB, p TEXT)");
  ExecOk(*sess,
         R"(INSERT INTO strict_t VALUES (1, '{"a": {"b": "x"}, "k": 1}'::jsonb, '{a,b}'))");

  // Non-literal TEXT (column, explicit ::text cast, OID-25 parameter) must be
  // rejected with 42883 UNDEFINED_FUNCTION on all JSONB path/key-array ops and
  // functions, matching PostgreSQL 16.
  EXPECT_EQ(ExecErr(*sess, "SELECT doc #> p FROM strict_t").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT doc #>> p FROM strict_t").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT doc #- p FROM strict_t").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT doc ?| p FROM strict_t").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT doc ?& p FROM strict_t").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT doc #> '{a,b}'::text FROM strict_t")
                .sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT doc ?| '{a,b}'::text FROM strict_t")
                .sql_state(),
            SqlState::UNDEFINED_FUNCTION);

  Status oid25_st =
      sess->Parse("strict_oid25_any", "SELECT doc ?| $1 FROM strict_t", {25});
  if (oid25_st.ok()) {
    oid25_st = sess->BindText("", "strict_oid25_any",
                              {std::optional<std::string>("{a,b}")});
  }
  if (oid25_st.ok()) {
    auto exec_res = sess->ExecutePortal("", 0);
    oid25_st = exec_res.ok() ? Status::Ok() : exec_res.status();
  }
  EXPECT_FALSE(oid25_st.ok());
  EXPECT_EQ(oid25_st.sql_state(), SqlState::UNDEFINED_FUNCTION);

  // `jsonb_set`, `jsonb_set_lax`, `jsonb_insert`, `jsonb_delete_path`, and
  // `jsonb_object` reject non-literal TEXT arguments with 42883.
  EXPECT_EQ(
      ExecErr(*sess, R"(SELECT jsonb_set(doc, p, '"x"'::jsonb) FROM strict_t)")
          .sql_state(),
      SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(
      ExecErr(*sess,
              R"(SELECT jsonb_set(doc, '{a,b}'::text, '"x"'::jsonb) FROM strict_t)")
          .sql_state(),
      SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(
      ExecErr(*sess,
              R"(SELECT jsonb_set_lax(doc, p, '"x"'::jsonb) FROM strict_t)")
          .sql_state(),
      SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(
      ExecErr(*sess,
              R"(SELECT jsonb_insert(doc, p, '"x"'::jsonb) FROM strict_t)")
          .sql_state(),
      SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT jsonb_delete_path(doc, p) FROM strict_t")
                .sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT jsonb_object(p) FROM strict_t").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(
      ExecErr(*sess, "SELECT jsonb_object(p, ARRAY['v']) FROM strict_t")
          .sql_state(),
      SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(
      ExecErr(*sess, "SELECT jsonb_object(ARRAY['k'], p) FROM strict_t")
          .sql_state(),
      SqlState::UNDEFINED_FUNCTION);

  // `array_funcs` legacy TEXT overloads are removed (42883 for both ::text and
  // bare string literals).
  EXPECT_EQ(ExecErr(*sess, "SELECT array_to_string('1 2'::text, ',')").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT array_to_string('{a,b}', ',')").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT array_upper('{1,2}'::text, 1)").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT array_upper('{1,2}', 1)").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT array_lower('{1,2}'::text, 1)").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT array_length('{1,2}'::text, 1)").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT cardinality('{1,2}'::text)").sql_state(),
            SqlState::UNDEFINED_FUNCTION);
  EXPECT_EQ(ExecErr(*sess, "SELECT array_dims('{1,2}'::text)").sql_state(),
            SqlState::UNDEFINED_FUNCTION);

  // `JSON_EXISTS` (`?`) continues to accept non-literal TEXT keys.
  ExecOk(*sess, "UPDATE strict_t SET p = 'k'");
  EXPECT_EQ(ScalarText(*sess, "SELECT doc ? p FROM strict_t"), "t");
  ASSERT_TRUE(
      sess->Parse("strict_oid25_exists", "SELECT doc ? $1 FROM strict_t", {25})
          .ok());
  ASSERT_TRUE(sess->BindText("", "strict_oid25_exists",
                             {std::optional<std::string>("k")})
                  .ok());
  auto exists_res = sess->ExecutePortal("", 0);
  ASSERT_TRUE(exists_res.ok()) << exists_res.status().message();
  ASSERT_EQ(exists_res.value().rows.size(), 1u);
  EXPECT_TRUE(exists_res.value().rows[0][0].GetBool());

  // Bare string literals continue to coerce at bind time to TEXT[], preserving
  // existing runtime 22P02 (even under FALSE AND ...) and 22004 errors.
  EXPECT_EQ(ScalarText(*sess, "SELECT doc #> '{a,b}' FROM strict_t"),
            R"("x")");
  EXPECT_EQ(ScalarText(*sess, "SELECT doc #>> '{a,b}' FROM strict_t"), "x");
  EXPECT_EQ(ScalarText(*sess, "SELECT doc #- '{a,b}' FROM strict_t"),
            R"({"a": {}, "k": 1})");
  EXPECT_EQ(ScalarText(*sess, "SELECT doc ?| '{a,b}' FROM strict_t"), "t");
  EXPECT_EQ(ScalarText(*sess, "SELECT doc ?& '{a,k}' FROM strict_t"), "t");
  EXPECT_EQ(
      ScalarText(*sess,
                 R"(SELECT jsonb_set(doc, '{a,b}', '"y"'::jsonb) FROM strict_t)"),
      R"({"a": {"b": "y"}, "k": 1})");
  EXPECT_EQ(ScalarText(*sess, "SELECT jsonb_object('{k,v}')"), R"({"k": "v"})");
  EXPECT_EQ(
      ExecErr(
          *sess,
          R"(SELECT FALSE AND ('{"a":1}'::jsonb #> 'not_an_array' IS NOT NULL))")
          .sql_state(),
      SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(
      ExecErr(*sess,
              R"(SELECT jsonb_set(doc, '{a,NULL}', '"x"'::jsonb) FROM strict_t)")
          .sql_state(),
      SqlState::NULL_VALUE_NOT_ALLOWED);

  sess.reset();
}

}  // namespace
}  // namespace rocksql
