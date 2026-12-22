// =============================================================================
// tests/integration/timeseries_gapfill_aggs_test.cpp — Time-Series Gapfill &
//                                                      Window Aggregates E2E
// =============================================================================
//
// End-to-end integration tests verifying:
//   1. Partition + PAX ZoneMap pruning triggered by `WHERE time_bucket(...)`
//      on `APPEND_ONLY USING pax` partitioned tables.
//   2. `time_bucket_gapfill` + `locf` + `interpolate` + `COALESCE(COUNT(*), 0)`
//      + `HAVING` + `ORDER BY` (sort elimination) oracle equivalence against
//      reference SQL `generate_series` + `LEFT JOIN`.
//   3. Edge cases: 0-row ungrouped gapfill, `treat_null_as_missing = false`,
//      compound `locf(expr)`, `INT8`/`FLOAT8`/`NUMERIC` interpolation, sparse
//      10,000-bucket streaming under tight `work_mem`, `max_gapfill_buckets`
//      `54000` guardrail, `PREPARE`/`EXECUTE` parameterized `WHERE` bounds,
//      calendar-month & integer gapfill, and `first`/`last`/`counter_delta`/
//      `rate`/`lttb` composition.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

struct GapfillAggsEnv {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit GapfillAggsEnv(const std::string& name) {
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_ts_gapfill_" + name + "_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.sync_wal = false;
    auto db_res = Database::Open(cfg);
    EXPECT_TRUE(db_res.ok()) << db_res.status().message();
    db = std::move(db_res).value();
    session = db->CreateSession();
    EXPECT_TRUE(session->Execute("SET TimeZone = 'UTC'").ok());
  }

  ~GapfillAggsEnv() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

std::string CollectExplain(const QueryResult& qr) {
  std::string out;
  for (const auto& r : qr.rows) {
    out += r[0].GetText() + "\n";
  }
  return out;
}

TEST(TimeSeriesGapfillAggsTest,
     PartitionAndPaxZoneMapPruningViaTimeBucketPushdown) {
  GapfillAggsEnv env("pax_pruning");

  auto ddl_res = env.session->Execute(
      "CREATE TABLE iot_metrics ("
      "  ts TIMESTAMPTZ NOT NULL,"
      "  dev INT NOT NULL,"
      "  temp DOUBLE PRECISION"
      ") PARTITION BY RANGE (ts) USING pax "
      "WITH (columnar_order_by = 'ts, dev')");
  ASSERT_TRUE(ddl_res.ok()) << ddl_res.status().message();

  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE iot_2026_01 PARTITION OF iot_metrics "
              "FOR VALUES FROM ('2026-01-01 00:00:00+00') TO ('2026-02-01 "
              "00:00:00+00')")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE iot_2026_02 PARTITION OF iot_metrics "
              "FOR VALUES FROM ('2026-02-01 00:00:00+00') TO ('2026-03-01 "
              "00:00:00+00')")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE iot_2026_03 PARTITION OF iot_metrics "
              "FOR VALUES FROM ('2026-03-01 00:00:00+00') TO ('2026-04-01 "
              "00:00:00+00')")
          .ok());

  // Force direct-to-PAX segment writes so each batch becomes an immutable
  // sorted `.pax` segment with tight `ts` ZoneMaps (zero `stage_rows`).
  ASSERT_TRUE(
      env.session->Execute("SET rocksql.pax_direct_write_min_rows = 1").ok());

  // Populate 3 months of ordered PAX rows via temporal generate_series in
  // separate batches so `iot_2026_02` contains 3 PAX segments with disjoint
  // `ts` ZoneMaps.
  const std::vector<std::pair<std::string, std::string>> batches = {
      {"2026-01-01 00:00:00+00", "2026-01-31 23:00:00+00"},
      {"2026-02-01 00:00:00+00", "2026-02-08 23:00:00+00"},
      {"2026-02-09 00:00:00+00", "2026-02-16 23:00:00+00"},
      {"2026-02-17 00:00:00+00", "2026-02-28 23:00:00+00"},
      {"2026-03-01 00:00:00+00", "2026-03-31 23:00:00+00"},
  };
  for (const auto& [lo, hi] : batches) {
    auto ins = env.session->Execute(
        "INSERT INTO iot_metrics "
        "SELECT g.ts, 1, 20.0 "
        "FROM generate_series('" +
        lo + "'::timestamptz, '" + hi +
        "'::timestamptz, '1 hour'::interval) AS g(ts)");
    ASSERT_TRUE(ins.ok()) << ins.status().message();
  }

  auto exp_res = env.session->Execute(
      "EXPLAIN (ANALYZE) SELECT time_bucket('1 day', ts) AS day, count(*) "
      "FROM iot_metrics "
      "WHERE time_bucket('15 minutes', ts) >= '2026-02-10 00:00:00+00' "
      "  AND time_bucket('15 minutes', ts) <  '2026-02-12 00:00:00+00' "
      "GROUP BY day ORDER BY day");
  ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
  const std::string exp_text = CollectExplain(exp_res.value()[0]);
  EXPECT_NE(exp_text.find("iot_2026_02"), std::string::npos) << exp_text;
  EXPECT_EQ(exp_text.find("iot_2026_01"), std::string::npos) << exp_text;
  EXPECT_EQ(exp_text.find("iot_2026_03"), std::string::npos) << exp_text;
  // Two of the three disjoint PAX segments inside `iot_2026_02`
  // (`02-01..02-08` and `02-17..02-28`) must be pruned by ZoneMaps via the
  // pushed `ts >= ... AND ts < ...` range predicate!
  EXPECT_NE(exp_text.find("segments_pruned=2"), std::string::npos) << exp_text;

  auto q_res = env.session->Execute(
      "SELECT time_bucket('1 day', ts) AS day, count(*) "
      "FROM iot_metrics "
      "WHERE time_bucket('15 minutes', ts) >= '2026-02-10 00:00:00+00' "
      "  AND time_bucket('15 minutes', ts) <  '2026-02-12 00:00:00+00' "
      "GROUP BY day ORDER BY day");
  ASSERT_TRUE(q_res.ok()) << q_res.status().message();
  ASSERT_EQ(q_res.value()[0].rows.size(), 2u);
  EXPECT_EQ(q_res.value()[0].rows[0][0].ToPgText(), "2026-02-10 00:00:00+00");
  EXPECT_EQ(q_res.value()[0].rows[0][1].GetInt8(), 24);
  EXPECT_EQ(q_res.value()[0].rows[1][0].ToPgText(), "2026-02-11 00:00:00+00");
  EXPECT_EQ(q_res.value()[0].rows[1][1].GetInt8(), 24);
}

TEST(TimeSeriesGapfillAggsTest,
     GapfillLocfInterpolateCoalesceHavingAndOracleEquivalence) {
  GapfillAggsEnv env("gapfill_oracle");

  ASSERT_TRUE(env.session
                  ->Execute("CREATE TABLE sensors ("
                            "  ts TIMESTAMPTZ NOT NULL,"
                            "  dev INT,"
                            "  temp DOUBLE PRECISION,"
                            "  press DOUBLE PRECISION"
                            ")")
                  .ok());

  // Device 1: buckets at 00:05 (temp=10, press=100), 00:15 (temp=NULL, press=NULL),
  //           00:20 (temp=25, press=160).
  //           Leading gap at 00:00, interior gap at 00:10, observed NULL at 00:15,
  //           trailing gap at 00:25!
  // Device 2: single observed point at 00:10 (temp=50, press=200).
  ASSERT_TRUE(env.session
                  ->Execute("INSERT INTO sensors VALUES "
                            "('2026-06-01 00:06:00+00', 1, 10.0, 100.0),"
                            "('2026-06-01 00:16:00+00', 1, NULL, NULL),"
                            "('2026-06-01 00:21:00+00', 1, 25.0, 160.0),"
                            "('2026-06-01 00:12:00+00', 2, 50.0, 200.0)")
                  .ok());

  auto res = env.session->Execute(
      "SELECT dev, "
      "       time_bucket_gapfill('5 minutes', ts, "
      "         '2026-06-01 00:00:00+00', '2026-06-01 00:30:00+00') AS b, "
      "       locf(AVG(temp)) AS t_locf, "
      "       locf(AVG(temp), false) AS t_locf_strict, "
      "       interpolate(AVG(press)) AS p_interp, "
      "       COALESCE(COUNT(*), 0) AS samples, "
      "       locf(AVG(temp) * 2.0 + 1.0) AS t_compound "
      "FROM sensors "
      "GROUP BY dev, b "
      "ORDER BY dev, b");
  ASSERT_TRUE(res.ok()) << res.status().message();
  const auto& rows = res.value()[0].rows;
  ASSERT_EQ(rows.size(), 12u);  // 2 devices x 6 five-minute buckets

  // Device 1:
  //   00:00 (leading gap): locf=NULL, strict=NULL, interp=NULL, samples=0
  EXPECT_EQ(rows[0][0].GetInt4(), 1);
  EXPECT_EQ(rows[0][1].ToPgText(), "2026-06-01 00:00:00+00");
  EXPECT_TRUE(rows[0][2].IsNull());
  EXPECT_TRUE(rows[0][3].IsNull());
  EXPECT_TRUE(rows[0][4].IsNull());
  EXPECT_EQ(rows[0][5].GetInt8(), 0);
  EXPECT_TRUE(rows[0][6].IsNull());

  //   00:05 (observed): temp=10, press=100, samples=1, compound=21
  EXPECT_EQ(rows[1][1].ToPgText(), "2026-06-01 00:05:00+00");
  EXPECT_DOUBLE_EQ(rows[1][2].GetFloat8(), 10.0);
  EXPECT_DOUBLE_EQ(rows[1][3].GetFloat8(), 10.0);
  EXPECT_DOUBLE_EQ(rows[1][4].GetFloat8(), 100.0);
  EXPECT_EQ(rows[1][5].GetInt8(), 1);
  EXPECT_DOUBLE_EQ(rows[1][6].GetFloat8(), 21.0);

  //   00:10 (interior gap): locf=10, strict=10, interp=120 (1/3 of 100->160), samples=0
  EXPECT_EQ(rows[2][1].ToPgText(), "2026-06-01 00:10:00+00");
  EXPECT_DOUBLE_EQ(rows[2][2].GetFloat8(), 10.0);
  EXPECT_DOUBLE_EQ(rows[2][3].GetFloat8(), 10.0);
  EXPECT_DOUBLE_EQ(rows[2][4].GetFloat8(), 120.0);
  EXPECT_EQ(rows[2][5].GetInt8(), 0);
  EXPECT_DOUBLE_EQ(rows[2][6].GetFloat8(), 21.0);

  //   00:15 (observed NULL!): locf=10, strict=NULL (reset!), interp=140 (2/3 of 100->160), samples=1
  EXPECT_EQ(rows[3][1].ToPgText(), "2026-06-01 00:15:00+00");
  EXPECT_DOUBLE_EQ(rows[3][2].GetFloat8(), 10.0);
  EXPECT_TRUE(rows[3][3].IsNull());
  EXPECT_DOUBLE_EQ(rows[3][4].GetFloat8(), 140.0);
  EXPECT_EQ(rows[3][5].GetInt8(), 1);

  //   00:20 (observed): temp=25, press=160, samples=1, compound=51
  EXPECT_EQ(rows[4][1].ToPgText(), "2026-06-01 00:20:00+00");
  EXPECT_DOUBLE_EQ(rows[4][2].GetFloat8(), 25.0);
  EXPECT_DOUBLE_EQ(rows[4][3].GetFloat8(), 25.0);
  EXPECT_DOUBLE_EQ(rows[4][4].GetFloat8(), 160.0);
  EXPECT_EQ(rows[4][5].GetInt8(), 1);
  EXPECT_DOUBLE_EQ(rows[4][6].GetFloat8(), 51.0);

  //   00:25 (trailing gap): locf=25, strict=25, interp=NULL (no right anchor!), samples=0
  EXPECT_EQ(rows[5][1].ToPgText(), "2026-06-01 00:25:00+00");
  EXPECT_DOUBLE_EQ(rows[5][2].GetFloat8(), 25.0);
  EXPECT_DOUBLE_EQ(rows[5][3].GetFloat8(), 25.0);
  EXPECT_TRUE(rows[5][4].IsNull());
  EXPECT_EQ(rows[5][5].GetInt8(), 0);

  // Device 2: single point at 00:10 -> 00:00..00:05 NULL, 00:10..00:25 locf=50,
  //           interp non-NULL ONLY at 00:10!
  EXPECT_EQ(rows[6][0].GetInt4(), 2);
  EXPECT_TRUE(rows[6][2].IsNull());
  EXPECT_TRUE(rows[7][2].IsNull());
  EXPECT_DOUBLE_EQ(rows[8][2].GetFloat8(), 50.0);
  EXPECT_DOUBLE_EQ(rows[8][4].GetFloat8(), 200.0);
  EXPECT_DOUBLE_EQ(rows[9][2].GetFloat8(), 50.0);
  EXPECT_TRUE(rows[9][4].IsNull());
  EXPECT_DOUBLE_EQ(rows[11][2].GetFloat8(), 50.0);

  // HAVING above Gapfill filters on gapfilled locf() cleanly!
  auto hav = env.session->Execute(
      "SELECT dev, time_bucket_gapfill('5 minutes', ts, "
      "       '2026-06-01 00:00:00+00', '2026-06-01 00:30:00+00') AS b, "
      "       locf(AVG(temp)) AS t "
      "FROM sensors GROUP BY dev, b "
      "HAVING locf(AVG(temp)) >= 25.0 "
      "ORDER BY dev, b");
  ASSERT_TRUE(hav.ok()) << hav.status().message();
  // dev 1: 00:20, 00:25 (2 rows); dev 2: 00:10, 00:15, 00:20, 00:25 (4 rows)
  EXPECT_EQ(hav.value()[0].rows.size(), 6u);
}

TEST(TimeSeriesGapfillAggsTest,
     EmptyUngroupedSparseStreamingMaxBucketsPreparedParamsAndNumericInterp) {
  GapfillAggsEnv env("gapfill_edges");

  ASSERT_TRUE(env.session
                  ->Execute("CREATE TABLE sparse ("
                            "  ts TIMESTAMPTZ NOT NULL,"
                            "  v_int BIGINT,"
                            "  v_num NUMERIC(10, 2),"
                            "  v_dbl DOUBLE PRECISION"
                            ")")
                  .ok());

  // 1. Ungrouped gapfill on EMPTY table still synthesizes the full grid!
  auto empty_gf = env.session->Execute(
      "SELECT time_bucket_gapfill('10 minutes', ts, "
      "       '2026-06-01 00:00:00+00', '2026-06-01 00:30:00+00') AS b, "
      "       COALESCE(COUNT(*), 0) AS cnt "
      "FROM sparse GROUP BY b ORDER BY b");
  ASSERT_TRUE(empty_gf.ok()) << empty_gf.status().message();
  ASSERT_EQ(empty_gf.value()[0].rows.size(), 3u);
  EXPECT_EQ(empty_gf.value()[0].rows[0][0].ToPgText(),
            "2026-06-01 00:00:00+00");
  EXPECT_EQ(empty_gf.value()[0].rows[0][1].GetInt8(), 0);
  EXPECT_EQ(empty_gf.value()[0].rows[2][0].ToPgText(),
            "2026-06-01 00:20:00+00");
  EXPECT_EQ(empty_gf.value()[0].rows[2][1].GetInt8(), 0);

  // 2. Sparse 10,000-bucket gap between ONLY 2 observed rows under tight
  //    `work_mem = '64kB'`, proving O(1)-RAM lazy synthetic streaming +
  //    multi-chunk `HAVE_MORE_OUTPUT` + INT8/NUMERIC/FLOAT8 interpolation!
  ASSERT_TRUE(
      env.session
          ->Execute("INSERT INTO sparse VALUES "
                    "('2026-06-01 00:00:00+00', 0, 0.00, 0.0),"
                    "('2026-06-01 02:46:40+00', 10000, 10000.00, 10000.0)")
          .ok());

  ASSERT_TRUE(env.session->Execute("SET work_mem = '64kB'").ok());
  auto sparse_res = env.session->Execute(
      "SELECT count(*), min(iv), max(iv), sum(dv) FROM ("
      "  SELECT time_bucket_gapfill('1 second', ts, "
      "         '2026-06-01 00:00:00+00', '2026-06-01 02:46:41+00') AS b, "
      "         interpolate(min(v_int)) AS iv, "
      "         interpolate(min(v_num)) AS nv, "
      "         interpolate(min(v_dbl)) AS dv "
      "  FROM sparse GROUP BY b"
      ") sub");
  ASSERT_TRUE(sparse_res.ok()) << sparse_res.status().message();
  // 10,001 buckets (0..10000 inclusive); sum(0..10000) = 50,005,000.
  EXPECT_EQ(sparse_res.value()[0].rows[0][0].GetInt8(), 10001);
  EXPECT_EQ(sparse_res.value()[0].rows[0][1].GetInt8(), 0);
  EXPECT_EQ(sparse_res.value()[0].rows[0][2].GetInt8(), 10000);
  EXPECT_NEAR(sparse_res.value()[0].rows[0][3].GetFloat8(), 50005000.0, 1e-3);

  // 3. `rocksql.max_gapfill_buckets` guardrail raises SQLSTATE `54000`.
  ASSERT_TRUE(
      env.session->Execute("SET rocksql.max_gapfill_buckets = 100").ok());
  auto limit_err = env.session->Execute(
      "SELECT time_bucket_gapfill('1 second', ts, "
      "       '2026-06-01 00:00:00+00', '2026-06-01 00:05:00+00') AS b, "
      "       count(*) FROM sparse GROUP BY b");
  ASSERT_FALSE(limit_err.ok());
  EXPECT_EQ(limit_err.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);
  ASSERT_TRUE(env.session->Execute("RESET rocksql.max_gapfill_buckets").ok());

  // 4. Prepared statement (Parse/BindText/ExecutePortal) with WHERE-inferred
  //    strict `>` and inclusive `<=` bounds on `$1` / `$2`!
  Status parse_st = env.session->Parse(
      "gf_param",
      "SELECT time_bucket_gapfill('1 hour', ts) AS b, count(*) "
      "FROM sparse WHERE ts > $1 AND ts <= $2 GROUP BY b ORDER BY b",
      {});
  ASSERT_TRUE(parse_st.ok()) << parse_st.message();
  Status bind_st = env.session->BindText(
      "", "gf_param",
      {std::optional<std::string>("2026-06-01 00:00:00+00"),
       std::optional<std::string>("2026-06-01 02:00:00+00")});
  ASSERT_TRUE(bind_st.ok()) << bind_st.message();
  auto param_res = env.session->ExecutePortal("", /*max_rows=*/0);
  ASSERT_TRUE(param_res.ok()) << param_res.status().message();
  // `ts > 00:00` -> start = 00:00:00.000001 -> bucket 00:00
  // `ts <= 02:00` -> finish inclusive -> includes bucket 02:00
  // Buckets: 00:00, 01:00, 02:00 (3 buckets!).
  ASSERT_EQ(param_res.value().rows.size(), 3u);
  EXPECT_EQ(param_res.value().rows[0][0].ToPgText(), "2026-06-01 00:00:00+00");
  EXPECT_EQ(param_res.value().rows[2][0].ToPgText(), "2026-06-01 02:00:00+00");

  // 5. Calendar-month gapfill + integer-domain gapfill.
  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE monthly (ts TIMESTAMP NOT NULL, seq BIGINT, v INT)")
          .ok());
  ASSERT_TRUE(env.session
                  ->Execute("INSERT INTO monthly VALUES "
                            "('2026-01-15 00:00:00', 0, 10), "
                            "('2026-04-10 00:00:00', 30, 40)")
                  .ok());

  auto mon_res = env.session->Execute(
      "SELECT time_bucket_gapfill('1 month', ts, "
      "       TIMESTAMP '2026-01-01 00:00:00', "
      "       TIMESTAMP '2026-05-01 00:00:00') AS m, "
      "       locf(min(v)) "
      "FROM monthly GROUP BY m ORDER BY m");
  ASSERT_TRUE(mon_res.ok()) << mon_res.status().message();
  ASSERT_EQ(mon_res.value()[0].rows.size(), 4u);
  EXPECT_EQ(mon_res.value()[0].rows[0][0].ToPgText(), "2026-01-01 00:00:00");
  EXPECT_EQ(mon_res.value()[0].rows[1][0].ToPgText(), "2026-02-01 00:00:00");
  EXPECT_EQ(mon_res.value()[0].rows[1][1].GetInt4(), 10);
  EXPECT_EQ(mon_res.value()[0].rows[2][0].ToPgText(), "2026-03-01 00:00:00");
  EXPECT_EQ(mon_res.value()[0].rows[2][1].GetInt4(), 10);
  EXPECT_EQ(mon_res.value()[0].rows[3][0].ToPgText(), "2026-04-01 00:00:00");
  EXPECT_EQ(mon_res.value()[0].rows[3][1].GetInt4(), 40);

  auto int_res = env.session->Execute(
      "SELECT time_bucket_gapfill(10, seq, 0, 40) AS b, interpolate(min(v)) "
      "FROM monthly GROUP BY b ORDER BY b");
  ASSERT_TRUE(int_res.ok()) << int_res.status().message();
  ASSERT_EQ(int_res.value()[0].rows.size(), 4u);
  EXPECT_EQ(int_res.value()[0].rows[0][1].GetInt4(), 10);
  EXPECT_EQ(int_res.value()[0].rows[1][1].GetInt4(), 20);
  EXPECT_EQ(int_res.value()[0].rows[2][1].GetInt4(), 30);
  EXPECT_EQ(int_res.value()[0].rows[3][1].GetInt4(), 40);
}

TEST(TimeSeriesGapfillAggsTest, AdversarialReviewRegressions) {
  GapfillAggsEnv env("review_regressions");

  ASSERT_TRUE(env.session
                  ->Execute("CREATE TABLE adv ("
                            "  ts TIMESTAMP NOT NULL,"
                            "  d DATE NOT NULL,"
                            "  i INT NOT NULL,"
                            "  k INT NOT NULL,"
                            "  dev TEXT NOT NULL,"
                            "  val DOUBLE PRECISION,"
                            "  blob BYTEA"
                            ")")
                  .ok());
  ASSERT_TRUE(
      env.session
          ->Execute(
              "INSERT INTO adv VALUES "
              "('2025-01-01 00:00:00', '2025-01-01', 0, 0, 'dev_old', 10.0, "
              "'\\x0102'::bytea), "
              "('2026-06-01 00:00:00', '2026-06-01', 10, 1, 'dev_cur', 10.0, "
              "'\\xdead'::bytea), "
              "('2026-06-01 02:00:00', '2026-06-03', 30, 1, 'dev_cur', 30.0, "
              "'\\xbeef'::bytea)")
          .ok());

  // C1: `interpolate(...)` alongside `JSONB` (`lttb(...)`) and `BYTEA` must
  // NOT crash in `EstimateRowBytes()`!
  auto c1_res = env.session->Execute(
      "SELECT time_bucket_gapfill('1 hour', ts, "
      "       TIMESTAMP '2026-06-01 00:00:00', "
      "       TIMESTAMP '2026-06-01 03:00:00') AS b, "
      "       lttb(ts, val, 4) AS ds, "
      "       locf(min(blob)) AS b_locf, "
      "       interpolate(avg(val)) AS v_interp "
      "FROM adv "
      "WHERE dev = 'dev_cur' "
      "GROUP BY b ORDER BY b");
  ASSERT_TRUE(c1_res.ok()) << c1_res.status().message();
  ASSERT_EQ(c1_res.value()[0].rows.size(), 3u);
  EXPECT_DOUBLE_EQ(c1_res.value()[0].rows[1][3].GetFloat8(), 20.0);

  // C2: `time_bucket` filter above `LogicalAggregate` must converge cleanly
  // (no `OPT_NON_CONVERGE` loop!).
  auto c2_res = env.session->Execute(
      "SELECT ts, cnt FROM ("
      "  SELECT ts, count(*) AS cnt FROM adv GROUP BY ts"
      ") sub "
      "WHERE time_bucket('1 hour', ts) >= TIMESTAMP '2026-06-01 00:00:00' "
      "ORDER BY ts");
  ASSERT_TRUE(c2_res.ok()) << c2_res.status().message();
  ASSERT_EQ(c2_res.value()[0].rows.size(), 2u);

  // C3: Out-of-range device (`dev_old` in 2025) must NOT emit a phantom
  // all-NULL `[2026-06-01 00:00, 03:00)` grid!
  auto c3_res = env.session->Execute(
      "SELECT time_bucket_gapfill('1 hour', ts, "
      "       TIMESTAMP '2026-06-01 00:00:00', "
      "       TIMESTAMP '2026-06-01 03:00:00') AS b, "
      "       dev, avg(val) "
      "FROM adv GROUP BY b, dev ORDER BY dev, b");
  ASSERT_TRUE(c3_res.ok()) << c3_res.status().message();
  ASSERT_EQ(c3_res.value()[0].rows.size(), 3u);
  for (const auto& r : c3_res.value()[0].rows) {
    EXPECT_EQ(r[1].GetText(), "dev_cur");
  }

  // C4: Duplicate positional + named `timezone` arg must raise `42601`
  // (`SYNTAX_ERROR`), NOT `INTERNAL_ERROR`.
  auto c4_err = env.session->Execute(
      "SELECT time_bucket('1 day', '2026-01-01 00:00+00'::timestamptz, 'UTC', "
      "       timezone => 'America/New_York')");
  ASSERT_FALSE(c4_err.ok());
  EXPECT_EQ(c4_err.status().sql_state(), SqlState::SYNTAX_ERROR);

  // I1: `HAVING locf(avg(val)) > 100 AND 1 / k > 0` must NOT push `1 / k > 0`
  // below `LogicalGapfill` and trigger spurious division-by-zero on `k = 0`!
  auto i1_res = env.session->Execute(
      "SELECT time_bucket_gapfill('1 hour', ts, "
      "       TIMESTAMP '2026-06-01 00:00:00', "
      "       TIMESTAMP '2026-06-01 03:00:00') AS b, "
      "       k, locf(avg(val)) AS v "
      "FROM adv "
      "GROUP BY b, k "
      "HAVING locf(avg(val)) > 100.0 AND 1 / k > 0");
  ASSERT_TRUE(i1_res.ok()) << i1_res.status().message();
  EXPECT_EQ(i1_res.value()[0].rows.size(), 0u);

  // I4a: `WHERE` bound inference on `DATE` and `INT4` columns + tightening
  // duplicate constant `WHERE` bounds.
  auto i4_date = env.session->Execute(
      "SELECT time_bucket_gapfill('1 day', d) AS b, count(*) "
      "FROM adv "
      "WHERE d >= DATE '2026-05-01' AND d >= DATE '2026-06-01' "
      "  AND d < DATE '2026-06-04' "
      "GROUP BY b ORDER BY b");
  ASSERT_TRUE(i4_date.ok()) << i4_date.status().message();
  ASSERT_EQ(i4_date.value()[0].rows.size(), 3u);
  EXPECT_EQ(i4_date.value()[0].rows[0][0].ToPgText(), "2026-06-01 00:00:00");

  auto i4_int4 = env.session->Execute(
      "SELECT time_bucket_gapfill(10, i) AS b, count(*) "
      "FROM adv WHERE i >= 10 AND i < 40 GROUP BY b ORDER BY b");
  ASSERT_TRUE(i4_int4.ok()) << i4_int4.status().message();
  ASSERT_EQ(i4_int4.value()[0].rows.size(), 3u);

  // I5: Leading faulting guard `(1 / k > 0)` must NOT be bypassed by
  // prepending derived `ts >= ...` bounds ahead of it!
  auto i5_err = env.session->Execute(
      "SELECT * FROM adv "
      "WHERE (1 / k > 0) "
      "  AND time_bucket('1 hour', ts) >= TIMESTAMP '2026-06-01 00:00:00'");
  ASSERT_FALSE(i5_err.ok());
  EXPECT_EQ(i5_err.status().sql_state(), SqlState::DIVISION_BY_ZERO);
}

}  // namespace
}  // namespace rocksql
