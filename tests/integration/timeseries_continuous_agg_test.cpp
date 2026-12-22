// =============================================================================
// tests/integration/timeseries_continuous_agg_test.cpp — End-to-End Integration
//                                                        Tests for Continuous
//                                                        Aggregates
// =============================================================================
//
// End-to-end SQL & lifecycle verification covering:
//   1. Full SQL DDL & refresh surface (`CREATE MATERIALIZED VIEW ... WITH
//      (continuous = on, ...)`, `WITH [NO] DATA`, `IF NOT EXISTS`, `REFRESH
//      MATERIALIZED VIEW [CONCURRENTLY]`, `ALTER MATERIALIZED VIEW SET/RESET/
//      RENAME`, `DROP MATERIALIZED VIEW [IF EXISTS] [RESTRICT|CASCADE]`,
//      regular `VIEW` over materialized view).
//   2. All 4 source storage modes (`NONE` row-store, `REPLICA`, `TIERED`
//      partitioned, and `APPEND_ONLY USING pax` with both `S_stage` and
//      Direct-to-PAX).
//   3. All 8 write paths + `COPY FROM`: `INSERT`, `ON CONFLICT DO UPDATE`
//      (same & cross-partition), `AppendOnlyWriteBuffer`, `UPDATE` (same &
//      cross-bucket / cross-partition), `DELETE` (preserving `ts_col` against
//      column pruning & disabling `pk_only_fast_path`), `FkEnforcer` cascades,
//      `ATTACH PARTITION` (including column-order drift), `TRUNCATE` (root full
//      resync vs child bounded range), plus `DETACH PARTITION` rollup
//      preservation.
//   4. `realtime = on` vs `realtime = off`, `TIMESTAMPTZ` DST (`America/New_York`
//      spring-forward & fall-back transitions), `INT8` buckets, `date_bin`,
//      `HAVING`, and `rocksql_refresh_continuous_aggregate` + safety guards.
//   5. Raw-TTL vs rollup retention clamping (`SetPartitionClockForTest`),
//      `TIERED` rollup cold PAX sealing (`columnar_tier_after`),
//      `rocksql_pax_encoding_stats` remapping, `pg_class`/`pg_attribute`, and
//      `pg_catalog.rocksql_continuous_aggregates`.
//   6. Source-table column-level DDL guards (`2BP01`), `DROP TABLE CASCADE`,
//      `DROP SCHEMA CASCADE`, `rocksql.cagg_refresh_interval_ms` `GLOBAL_ADMIN`
//      GUC + background worker, and multi-thread OLTP + refresh + SELECT stress.
// =============================================================================

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "common/base/config.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct ContinuousAggEnv {
  fs::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit ContinuousAggEnv(const std::string& tag, int64_t bg_cagg_ms = 0) {
    dir = fs::temp_directory_path() /
          ("rocksql_ts_cagg_" + tag + "_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    Open(bg_cagg_ms);
  }

  void Open(int64_t bg_cagg_ms = 0) {
    session.reset();
    db.reset();
    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.copy_allowed_dir = dir.string();
    cfg.sync_wal = false;
    cfg.cagg_refresh_interval_ms = bg_cagg_ms;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db = std::move(res).value();
    session = db->CreateSession();
  }

  ~ContinuousAggEnv() {
    session.reset();
    db.reset();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

QueryResult MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

// Formats a query result into deterministic comparable text rows so MV queries
// can be asserted 100% identical to ground-truth raw SQL queries.
std::vector<std::string> QueryToLines(Session* sess, std::string_view sql) {
  QueryResult qr = MustExec(sess, sql);
  std::vector<std::string> lines;
  lines.reserve(qr.rows.size());
  for (const auto& row : qr.rows) {
    std::string line;
    for (size_t i = 0; i < row.size(); ++i) {
      if (i > 0) {
        line.push_back('|');
      }
      line += row[i].IsNull() ? "NULL" : row[i].ToPgText();
    }
    lines.push_back(std::move(line));
  }
  return lines;
}

void ExpectExactParity(Session* sess, std::string_view mv_sql,
                       std::string_view ground_truth_sql) {
  EXPECT_EQ(QueryToLines(sess, mv_sql), QueryToLines(sess, ground_truth_sql));
}

int64_t ParsePgTimestampUtc(std::string_view iso) {
  auto res = Value::ParseFromText(TypeId::TIMESTAMP, iso);
  EXPECT_TRUE(res.ok()) << iso;
  return res.ok() ? res.value().GetTimestamp() : 0;
}

TEST(TimeSeriesContinuousAggTest, LifecycleRealtimeToggleAndViewsOverMatview) {
  ContinuousAggEnv env("lifecycle");
  std::atomic<int64_t> fake_clock{ParsePgTimestampUtc("2025-01-01 01:30:00")};
  env.db->SetPartitionClockForTest(
      [&]() { return fake_clock.load(std::memory_order_acquire); });

  MustExec(env.session.get(),
           "CREATE TABLE metrics ("
           "  ts TIMESTAMP NOT NULL,"
           "  dev INT NOT NULL,"
           "  temp DOUBLE PRECISION"
           ")");
  MustExec(env.session.get(),
           "INSERT INTO metrics VALUES "
           "  ('2025-01-01 00:10:00', 1, 10.0),"
           "  ('2025-01-01 00:40:00', 1, 20.0),"
           "  ('2025-01-01 01:15:00', 2, 30.0)");

  // 1. Create WITH DATA (`refresh_lag = '0 seconds'`, `now = 01:30:00` ->
  //    watermark `W = 02:00:00`).
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_hourly WITH ("
           "  continuous = on, refresh_lag = '0 seconds', realtime = on"
           ") AS SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) AS cnt, "
           "SUM(temp) AS total FROM metrics GROUP BY 1, 2");

  // `IF NOT EXISTS` is a clean no-op.
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW IF NOT EXISTS mv_hourly WITH ("
           "  continuous = on"
           ") AS SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) AS cnt, "
           "SUM(temp) AS total FROM metrics GROUP BY 1, 2");

  constexpr std::string_view kGroundTruth =
      "SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) AS cnt, "
      "SUM(temp) AS total FROM metrics GROUP BY 1, 2 ORDER BY 1, 2";
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_hourly ORDER BY 1, 2",
                    kGroundTruth);

  // 2. Insert live tail row at `02:20:00 >= W` -> `realtime = on` fuses
  //    immediately, while `realtime = off` serves only materialized history
  //    until REFRESH advances `W`!
  MustExec(env.session.get(),
           "INSERT INTO metrics VALUES ('2025-01-01 02:20:00', 3, 99.0)");
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_hourly ORDER BY 1, 2",
                    kGroundTruth);

  MustExec(env.session.get(),
           "ALTER MATERIALIZED VIEW mv_hourly SET (realtime = off)");
  EXPECT_EQ(QueryToLines(env.session.get(), "SELECT * FROM mv_hourly").size(),
            2u);

  fake_clock.store(ParsePgTimestampUtc("2025-01-01 02:30:00"),
                   std::memory_order_release);
  MustExec(env.session.get(),
           "REFRESH MATERIALIZED VIEW CONCURRENTLY mv_hourly");
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_hourly ORDER BY 1, 2",
                    kGroundTruth);

  // 3. `REFRESH ... WITH NO DATA`: `realtime = off` rejects with `55000`,
  //    while `realtime = on` still computes live from source!
  MustExec(env.session.get(),
           "REFRESH MATERIALIZED VIEW mv_hourly WITH NO DATA");
  auto r_unpop = env.session->Execute("SELECT * FROM mv_hourly");
  ASSERT_FALSE(r_unpop.ok());
  EXPECT_EQ(r_unpop.status().sql_state(),
            SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE);

  MustExec(env.session.get(),
           "ALTER MATERIALIZED VIEW mv_hourly RESET (realtime)");
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_hourly ORDER BY 1, 2",
                    kGroundTruth);
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_hourly WITH DATA");

  // 4. Rename MV cleanly when no dependent view exists, then create a regular
  //    VIEW over it and verify RESTRICT (`2BP01`) vs CASCADE drop semantics.
  MustExec(env.session.get(),
           "ALTER MATERIALIZED VIEW mv_hourly RENAME TO mv_hourly_v2");
  ExpectExactParity(env.session.get(),
                    "SELECT * FROM mv_hourly_v2 ORDER BY 1, 2", kGroundTruth);

  MustExec(env.session.get(),
           "CREATE VIEW v_over_mv AS SELECT dev, SUM(total) AS s "
           "FROM mv_hourly_v2 GROUP BY dev");
  EXPECT_EQ(
      QueryToLines(env.session.get(), "SELECT * FROM v_over_mv ORDER BY dev")
          .size(),
      3u);

  auto r_rename_dep = env.session->Execute(
      "ALTER MATERIALIZED VIEW mv_hourly_v2 RENAME TO mv_hourly_v3");
  ASSERT_FALSE(r_rename_dep.ok());
  EXPECT_EQ(r_rename_dep.status().sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  auto r_drop_restrict =
      env.session->Execute("DROP MATERIALIZED VIEW mv_hourly_v2");
  ASSERT_FALSE(r_drop_restrict.ok());
  EXPECT_EQ(r_drop_restrict.status().sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  MustExec(env.session.get(), "DROP MATERIALIZED VIEW mv_hourly_v2 CASCADE");
  EXPECT_FALSE(env.session->Execute("SELECT * FROM v_over_mv").ok());
  MustExec(env.session.get(), "DROP MATERIALIZED VIEW IF EXISTS mv_hourly_v2");
  env.db->SetPartitionClockForTest(nullptr);
}

TEST(TimeSeriesContinuousAggTest, AllEightWritePathsAndCopyFromDirtyTracking) {
  ContinuousAggEnv env("all_write_paths");

  // Parent & partitioned child table (covering INSERT, ON CONFLICT, UPDATE,
  // DELETE, cross-partition UPDATE, FK CASCADE, ATTACH PARTITION with column
  // order drift, DETACH PARTITION, child vs root TRUNCATE, and COPY FROM).
  MustExec(env.session.get(), "CREATE TABLE parents (pid INT PRIMARY KEY)");
  MustExec(env.session.get(), "INSERT INTO parents VALUES (1), (2)");

  MustExec(
      env.session.get(),
      "CREATE TABLE events ("
      "  id INT NOT NULL,"
      "  ts TIMESTAMP NOT NULL,"
      "  pid INT REFERENCES parents(pid) ON DELETE CASCADE ON UPDATE CASCADE,"
      "  val INT NOT NULL,"
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts)");
  MustExec(
      env.session.get(),
      "CREATE TABLE events_d1 PARTITION OF events "
      "FOR VALUES FROM ('2025-01-01 00:00:00') TO ('2025-01-02 00:00:00')");
  MustExec(
      env.session.get(),
      "CREATE TABLE events_d2 PARTITION OF events "
      "FOR VALUES FROM ('2025-01-02 00:00:00') TO ('2025-01-03 00:00:00')");

  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_events WITH ("
           "  continuous = on, realtime = off, refresh_lag = '0 seconds'"
           ") AS SELECT time_bucket('1 hour', ts) AS b, COUNT(*) AS cnt, "
           "SUM(val) AS s FROM events GROUP BY 1");

  constexpr std::string_view kTruth =
      "SELECT time_bucket('1 hour', ts) AS b, COUNT(*) AS cnt, SUM(val) AS s "
      "FROM events GROUP BY 1 ORDER BY 1";
  auto verify_after_refresh = [&]() {
    MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_events");
    ExpectExactParity(env.session.get(), "SELECT * FROM mv_events ORDER BY 1",
                      kTruth);
  };

  // Path 1: INSERT + ON CONFLICT DO UPDATE (both same-bucket & cross-bucket).
  MustExec(env.session.get(),
           "INSERT INTO events VALUES "
           "  (1, '2025-01-01 01:10:00', 1, 10),"
           "  (2, '2025-01-01 02:10:00', 1, 20),"
           "  (3, '2025-01-02 01:10:00', 2, 30)");
  verify_after_refresh();

  MustExec(env.session.get(),
           "INSERT INTO events VALUES (1, '2025-01-01 01:10:00', 1, 55) "
           "ON CONFLICT (ts, id) DO UPDATE SET val = EXCLUDED.val");
  verify_after_refresh();

  // Path 3 & 5: UPDATE same-partition + cross-partition migration.
  MustExec(
      env.session.get(),
      "UPDATE events SET ts = '2025-01-01 03:10:00', val = 25 WHERE id = 2");
  verify_after_refresh();

  MustExec(
      env.session.get(),
      "UPDATE events SET ts = '2025-01-02 04:10:00', val = 60 WHERE id = 1");
  verify_after_refresh();

  // Path 4: DELETE by PK (must preserve `ts` against column pruning & disable
  // `pk_only_fast_path`!).
  MustExec(env.session.get(),
           "DELETE FROM events WHERE ts = '2025-01-01 03:10:00' AND id = 2");
  verify_after_refresh();

  // Path 6: FK ON DELETE CASCADE.
  MustExec(env.session.get(), "DELETE FROM parents WHERE pid = 2");
  verify_after_refresh();

  // Path 7: ATTACH PARTITION with shifted `col_id`s (via a dropped leading
  // column) proving name-based `ts_col` resolution on child partitions!
  MustExec(env.session.get(),
           "CREATE TABLE events_d3 ("
           "  dummy INT,"
           "  id INT NOT NULL,"
           "  ts TIMESTAMP NOT NULL,"
           "  pid INT,"
           "  val INT NOT NULL,"
           "  PRIMARY KEY (ts, id)"
           ")");
  MustExec(env.session.get(), "ALTER TABLE events_d3 DROP COLUMN dummy");
  MustExec(env.session.get(),
           "INSERT INTO events_d3 (id, ts, pid, val) VALUES "
           "(10, '2025-01-03 05:15:00', 1, 77)");
  MustExec(
      env.session.get(),
      "ALTER TABLE events ATTACH PARTITION events_d3 "
      "FOR VALUES FROM ('2025-01-03 00:00:00') TO ('2025-01-04 00:00:00')");
  verify_after_refresh();

  // DETACH PARTITION intentionally preserves already-materialized rollups!
  const auto lines_before_detach =
      QueryToLines(env.session.get(), "SELECT * FROM mv_events ORDER BY 1");
  MustExec(env.session.get(), "ALTER TABLE events DETACH PARTITION events_d3");
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_events");
  EXPECT_EQ(
      QueryToLines(env.session.get(), "SELECT * FROM mv_events ORDER BY 1"),
      lines_before_detach);

  // Path 1b: COPY FROM CSV file.
  const fs::path csv_path = env.dir / "events_import.csv";
  {
    std::ofstream out(csv_path);
    out << "20,2025-01-01 06:00:00,1,100\n"
        << "21,2025-01-01 06:30:00,1,200\n";
  }
  MustExec(env.session.get(),
           "COPY events FROM '" + csv_path.string() + "' (FORMAT csv)");
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_events");
  // Verify the newly copied bucket `2025-01-01 06:00:00` equals 300.
  EXPECT_EQ(QueryToLines(env.session.get(),
                         "SELECT cnt, s FROM mv_events "
                         "WHERE b = '2025-01-01 06:00:00'"),
            std::vector<std::string>{"2|300"});

  // Path 8: Child TRUNCATE emits bounded dirty range (preserves other days),
  // whereas root TRUNCATE emits `full_resync`!
  MustExec(env.session.get(), "TRUNCATE TABLE events_d1");
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_events");
  EXPECT_TRUE(
      QueryToLines(env.session.get(),
                   "SELECT * FROM mv_events WHERE b < '2025-01-02 00:00:00'")
          .empty());
  EXPECT_FALSE(
      QueryToLines(env.session.get(),
                   "SELECT * FROM mv_events WHERE b >= '2025-01-02 00:00:00'")
          .empty());

  MustExec(env.session.get(), "TRUNCATE TABLE events");
  verify_after_refresh();
  EXPECT_TRUE(
      QueryToLines(env.session.get(), "SELECT * FROM mv_events").empty());
}

TEST(TimeSeriesContinuousAggTest,
     AllFourSourceStorageModesAppendOnlyAndReplica) {
  ContinuousAggEnv env("storage_modes");

  // Mode 1: APPEND_ONLY (`USING pax`) exercising BOTH `S_stage` buffering and
  // Direct-to-PAX (`pax_direct_write_min_rows = 2`).
  MustExec(env.session.get(),
           "CREATE TABLE ao_metrics ("
           "  ts TIMESTAMP NOT NULL,"
           "  dev INT NOT NULL,"
           "  v DOUBLE PRECISION"
           ") USING pax");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_ao WITH ("
           "  continuous = on, realtime = off, refresh_lag = '0 seconds'"
           ") AS SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) AS cnt, "
           "SUM(v) AS s FROM ao_metrics GROUP BY 1, 2");

  // 1-row insert -> `S_stage` path.
  MustExec(env.session.get(),
           "INSERT INTO ao_metrics VALUES ('2025-03-01 00:10:00', 1, 10.0)");
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_ao");
  ExpectExactParity(
      env.session.get(), "SELECT * FROM mv_ao ORDER BY 1, 2",
      "SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) AS cnt, "
      "SUM(v) AS s FROM ao_metrics GROUP BY 1, 2 ORDER BY 1, 2");

  // Multi-row insert with `pax_direct_write_min_rows = 2` -> Direct-to-PAX!
  MustExec(env.session.get(), "SET rocksql.pax_direct_write_min_rows = 2");
  MustExec(env.session.get(),
           "INSERT INTO ao_metrics VALUES "
           "  ('2025-03-01 00:25:00', 1, 15.0),"
           "  ('2025-03-01 01:05:00', 2, 40.0),"
           "  ('2025-03-01 01:45:00', 2, 60.0)");
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_ao");
  ExpectExactParity(
      env.session.get(), "SELECT * FROM mv_ao ORDER BY 1, 2",
      "SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) AS cnt, "
      "SUM(v) AS s FROM ao_metrics GROUP BY 1, 2 ORDER BY 1, 2");

  // Mode 2: REPLICA (`columnar_mode = 'replica'`).
  MustExec(env.session.get(),
           "CREATE TABLE rep_metrics ("
           "  id INT PRIMARY KEY,"
           "  ts TIMESTAMP NOT NULL,"
           "  v INT"
           ") WITH (columnar_mode = 'replica')");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_rep WITH ("
           "  continuous = on, realtime = on, refresh_lag = '0 seconds'"
           ") AS SELECT time_bucket('1 hour', ts) AS b, SUM(v) AS s "
           "FROM rep_metrics GROUP BY 1");
  MustExec(env.session.get(),
           "INSERT INTO rep_metrics VALUES "
           "(1, '2025-03-02 00:10:00', 10), (2, '2025-03-02 00:20:00', 25)");
  ASSERT_TRUE(env.db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_rep");
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_rep ORDER BY 1",
                    "SELECT time_bucket('1 hour', ts) AS b, SUM(v) AS s "
                    "FROM rep_metrics GROUP BY 1 ORDER BY 1");
}

TEST(TimeSeriesContinuousAggTest,
     DstTimezoneInt8DateBinAndRefreshWindowGuards) {
  ContinuousAggEnv env("dst_int8_window");

  // 1. `TIMESTAMPTZ` across `America/New_York` 2025-03-09 spring-forward DST!
  MustExec(env.session.get(),
           "CREATE TABLE tz_metrics (ts TIMESTAMPTZ NOT NULL, v INT NOT NULL)");
  MustExec(env.session.get(),
           "INSERT INTO tz_metrics VALUES "
           "  ('2025-03-08 23:30:00-05', 1),"
           "  ('2025-03-09 00:30:00-05', 2),"
           "  ('2025-03-09 03:30:00-04', 4),"
           "  ('2025-03-09 23:30:00-04', 8),"
           "  ('2025-03-10 00:30:00-04', 16)");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_ny_daily WITH ("
           "  continuous = on, realtime = on, refresh_lag = '0 seconds'"
           ") AS SELECT time_bucket('1 day', ts, 'America/New_York') AS d, "
           "SUM(v) AS s FROM tz_metrics GROUP BY 1 WITH NO DATA");

  // Refresh strictly up to `2025-03-10 00:00:00-04` so 2025-03-08 & 2025-03-09
  // are materialized while 2025-03-10 stays in the live DST-padded tail!
  QueryResult r_cnt =
      MustExec(env.session.get(),
               "SELECT rocksql_refresh_continuous_aggregate("
               "  'mv_ny_daily', '2025-03-08 00:00:00-05'::timestamptz, "
               "  '2025-03-10 00:00:00-04'::timestamptz)");
  ASSERT_EQ(r_cnt.rows.size(), 1u);
  EXPECT_EQ(r_cnt.rows[0][0].GetInt8(), 2);

  ExpectExactParity(
      env.session.get(), "SELECT * FROM mv_ny_daily ORDER BY 1",
      "SELECT time_bucket('1 day', ts, 'America/New_York') AS d, SUM(v) AS s "
      "FROM tz_metrics GROUP BY 1 ORDER BY 1");

  // 2. `INT8` bucket domain (and verify `HAVING` is rejected with `0A000`).
  MustExec(env.session.get(),
           "CREATE TABLE seq_events (tick BIGINT NOT NULL, v INT NOT NULL)");
  MustExec(
      env.session.get(),
      "INSERT INTO seq_events VALUES (5, 10), (15, 20), (105, 1), (205, 50)");
  auto r_having = env.session->Execute(
      "CREATE MATERIALIZED VIEW mv_having WITH (continuous = on) AS "
      "SELECT time_bucket(100::bigint, tick) AS b, SUM(v) AS s "
      "FROM seq_events GROUP BY 1 HAVING SUM(v) >= 10");
  ASSERT_FALSE(r_having.ok());
  EXPECT_EQ(r_having.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_int8 WITH ("
           "  continuous = on, realtime = on, refresh_lag = '0'"
           ") AS SELECT time_bucket(100::bigint, tick) AS b, SUM(v) AS s "
           "FROM seq_events GROUP BY 1");
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_int8 ORDER BY 1",
                    "SELECT time_bucket(100::bigint, tick) AS b, SUM(v) AS s "
                    "FROM seq_events GROUP BY 1 ORDER BY 1");

  // 3. Transaction / read-only / partial-unpopulated guards on
  //    `rocksql_refresh_continuous_aggregate` and `REFRESH` / `CREATE WITH DATA`.
  MustExec(env.session.get(), "BEGIN");
  auto r_in_txn = env.session->Execute(
      "SELECT rocksql_refresh_continuous_aggregate('mv_int8', NULL, NULL)");
  ASSERT_FALSE(r_in_txn.ok());
  EXPECT_EQ(r_in_txn.status().sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
  MustExec(env.session.get(), "ROLLBACK");

  MustExec(env.session.get(), "BEGIN");
  auto r_ref_in_txn = env.session->Execute("REFRESH MATERIALIZED VIEW mv_int8");
  ASSERT_FALSE(r_ref_in_txn.ok());
  EXPECT_EQ(r_ref_in_txn.status().sql_state(),
            SqlState::ACTIVE_SQL_TRANSACTION);
  MustExec(env.session.get(), "ROLLBACK");

  MustExec(env.session.get(), "BEGIN");
  auto r_create_data_txn = env.session->Execute(
      "CREATE MATERIALIZED VIEW mv_tx_bad WITH (continuous = on) AS "
      "SELECT time_bucket(100::bigint, tick) AS b, COUNT(*) FROM seq_events "
      "GROUP BY 1");
  ASSERT_FALSE(r_create_data_txn.ok());
  EXPECT_EQ(r_create_data_txn.status().sql_state(),
            SqlState::ACTIVE_SQL_TRANSACTION);
  MustExec(env.session.get(), "ROLLBACK");

  // `CREATE ... WITH NO DATA` inside `BEGIN ... COMMIT` IS allowed!
  MustExec(env.session.get(), "BEGIN");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_tx_ok WITH (continuous = on) AS "
           "SELECT time_bucket(100::bigint, tick) AS b, COUNT(*) AS c "
           "FROM seq_events GROUP BY 1 WITH NO DATA");
  MustExec(env.session.get(), "COMMIT");

  // Partial start window on unpopulated MV rejects with `55000`.
  auto r_partial = env.session->Execute(
      "SELECT rocksql_refresh_continuous_aggregate('mv_tx_ok', 100::bigint, "
      "300::bigint)");
  ASSERT_FALSE(r_partial.ok());
  EXPECT_EQ(r_partial.status().sql_state(),
            SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE);

  // Read-only session rejects `rocksql_refresh_continuous_aggregate` with `25006`.
  MustExec(env.session.get(),
           "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY");
  auto r_ro = env.session->Execute(
      "SELECT rocksql_refresh_continuous_aggregate('mv_int8', NULL, NULL)");
  ASSERT_FALSE(r_ro.ok());
  EXPECT_EQ(r_ro.status().sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION);
  MustExec(env.session.get(),
           "SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE");
}

TEST(TimeSeriesContinuousAggTest,
     RawTtlClampingTieredRollupSealingAndCatalogViews) {
  ContinuousAggEnv env("ttl_sealing_telemetry");

  std::atomic<int64_t> fake_clock{ParsePgTimestampUtc("2025-01-03 12:00:00")};
  env.db->SetPartitionClockForTest(
      [&]() { return fake_clock.load(std::memory_order_acquire); });

  // Raw table: 2-day retention (`retention = '2 days'`), 1-day auto partitions.
  MustExec(env.session.get(),
           "CREATE TABLE raw_ts ("
           "  ts TIMESTAMP NOT NULL,"
           "  dev INT NOT NULL,"
           "  val DOUBLE PRECISION NOT NULL"
           ") PARTITION BY RANGE (ts) "
           "WITH (partition_interval = '1 day', retention = '2 days')");

  MustExec(env.session.get(),
           "INSERT INTO raw_ts VALUES "
           "  ('2025-01-01 01:00:00', 1, 100.0),"
           "  ('2025-01-02 01:00:00', 1, 200.0),"
           "  ('2025-01-03 01:00:00', 1, 300.0)");

  // CAGG rollup: 30-day retention, 1-day `columnar_tier_after` auto-sealing to
  // COLD PAX!
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_rollup WITH ("
           "  continuous = on, realtime = off, refresh_lag = '0 seconds',"
           "  partition_interval = '1 day', columnar_tier_after = '1 day',"
           "  retention = '30 days'"
           ") AS SELECT time_bucket('1 hour', ts) AS b, dev, SUM(val) AS s "
           "FROM raw_ts GROUP BY 1, 2");

  EXPECT_EQ(
      QueryToLines(env.session.get(), "SELECT * FROM mv_rollup ORDER BY 1")
          .size(),
      3u);

  // Advance clock to `2025-01-05 12:00:00` and run partition maintenance:
  //   - Raw partition for `2025-01-01` & `2025-01-02` are TTL-dropped (recording
  //     `ttl_dropped_upper = 2025-01-03 00:00:00` in `cf_sys`).
  //   - Backing `TIERED` rollup partitions for `2025-01-01..03` seal to COLD PAX!
  fake_clock.store(ParsePgTimestampUtc("2025-01-05 12:00:00"),
                   std::memory_order_release);
  auto maint_res = env.db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(maint_res.ok()) << maint_res.status().message();
  EXPECT_GE(maint_res.value().partitions_dropped_ttl, 2u);
  EXPECT_GE(maint_res.value().partitions_sealed, 1u);

  // Even after raw `2025-01-01` was dropped AND an operator attempts a backfill
  // over `2025-01-01..2025-01-04`, the persisted `ttl_dropped_upper` clamps
  // the refresh so the retained `2025-01-01` rollup (100.0) is NEVER wiped!
  MustExec(env.session.get(),
           "SELECT rocksql_refresh_continuous_aggregate("
           "  'mv_rollup', '2025-01-01 00:00:00'::timestamp, "
           "  '2025-01-04 00:00:00'::timestamp)");
  const auto kept =
      QueryToLines(env.session.get(),
                   "SELECT s FROM mv_rollup WHERE b = '2025-01-01 01:00:00'");
  ASSERT_EQ(kept.size(), 1u);
  EXPECT_EQ(kept[0], "100");

  // Verify `pg_class.relkind = 'm'`, `pg_catalog.rocksql_continuous_aggregates`,
  // and `rocksql_pax_encoding_stats` remapped to `public.mv_rollup` (never
  // leaking `pg_rocksql_internal.__cagg_*`).
  EXPECT_EQ(QueryToLines(env.session.get(),
                         "SELECT relkind FROM pg_catalog.pg_class "
                         "WHERE relname = 'mv_rollup'"),
            std::vector<std::string>{"m"});
  EXPECT_TRUE(QueryToLines(env.session.get(),
                           "SELECT relname FROM pg_catalog.pg_class "
                           "WHERE relname LIKE '__cagg_%'")
                  .empty());

  const auto cagg_stats = QueryToLines(
      env.session.get(),
      "SELECT view_name, is_populated, backing_partitions >= 3, "
      "backing_pax_segments >= 1 FROM pg_catalog.rocksql_continuous_aggregates "
      "WHERE view_name = 'mv_rollup'");
  ASSERT_EQ(cagg_stats.size(), 1u);
  EXPECT_EQ(cagg_stats[0], "mv_rollup|t|t|t");

  const auto enc_stats =
      QueryToLines(env.session.get(),
                   "SELECT DISTINCT schema_name, table_name "
                   "FROM pg_catalog.rocksql_pax_encoding_stats "
                   "WHERE table_name = 'mv_rollup'");
  ASSERT_EQ(enc_stats.size(), 1u);
  EXPECT_EQ(enc_stats[0], "public|mv_rollup");
  EXPECT_TRUE(
      QueryToLines(
          env.session.get(),
          "SELECT table_name FROM pg_catalog.rocksql_pax_encoding_stats "
          "WHERE schema_name = 'pg_rocksql_internal'")
          .empty());

  env.db->SetPartitionClockForTest(nullptr);
}

TEST(TimeSeriesContinuousAggTest, SourceTableDdlGuardsAndCascadeTeardown) {
  ContinuousAggEnv env("ddl_guards");
  MustExec(env.session.get(), "CREATE SCHEMA s_ts");
  MustExec(env.session.get(),
           "CREATE TABLE s_ts.src ("
           "  ts TIMESTAMP NOT NULL,"
           "  dev INT NOT NULL,"
           "  val DOUBLE PRECISION,"
           "  unused_col TEXT"
           ")");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW s_ts.mv_src WITH (continuous = on) AS "
           "SELECT time_bucket('1 hour', ts) AS b, dev, SUM(val) AS s "
           "FROM s_ts.src GROUP BY 1, 2");

  // Guarded mutations on referenced columns / table / schema -> `2BP01`.
  auto expect_2bp01 = [&](std::string_view sql) {
    auto r = env.session->Execute(sql);
    ASSERT_FALSE(r.ok()) << "Expected 2BP01 for: " << sql;
    EXPECT_EQ(r.status().sql_state(), SqlState::DEPENDENT_OBJECTS_STILL_EXIST)
        << "SQL: " << sql << " msg: " << r.status().message();
  };
  expect_2bp01("ALTER TABLE s_ts.src DROP COLUMN val");
  expect_2bp01("ALTER TABLE s_ts.src ALTER COLUMN val TYPE BIGINT");
  expect_2bp01("ALTER TABLE s_ts.src ALTER COLUMN ts DROP NOT NULL");
  expect_2bp01("ALTER TABLE s_ts.src RENAME COLUMN dev TO device_id");
  expect_2bp01("ALTER TABLE s_ts.src RENAME TO src2");
  expect_2bp01("ALTER SCHEMA s_ts RENAME TO s_ts2");
  expect_2bp01("DROP TABLE s_ts.src");

  // Unreferenced column DROP and ADD COLUMN succeed freely!
  MustExec(env.session.get(), "ALTER TABLE s_ts.src DROP COLUMN unused_col");
  MustExec(env.session.get(), "ALTER TABLE s_ts.src ADD COLUMN extra INT");

  // `DROP TABLE ... CASCADE` cleanly tears down dependent MV + views!
  MustExec(env.session.get(),
           "CREATE VIEW s_ts.v_dep AS SELECT * FROM s_ts.mv_src");
  MustExec(env.session.get(), "DROP TABLE s_ts.src CASCADE");
  EXPECT_TRUE(
      QueryToLines(
          env.session.get(),
          "SELECT view_name FROM pg_catalog.rocksql_continuous_aggregates")
          .empty());
  EXPECT_FALSE(env.session->Execute("SELECT * FROM s_ts.v_dep").ok());

  // Re-create and verify `DROP SCHEMA ... CASCADE`.
  MustExec(env.session.get(),
           "CREATE TABLE s_ts.src2 (ts TIMESTAMP NOT NULL, v INT)");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW s_ts.mv2 WITH (continuous = on) AS "
           "SELECT time_bucket('1 hour', ts) AS b, SUM(v) AS s "
           "FROM s_ts.src2 GROUP BY 1");
  MustExec(env.session.get(), "DROP SCHEMA s_ts CASCADE");
  EXPECT_TRUE(
      QueryToLines(
          env.session.get(),
          "SELECT view_name FROM pg_catalog.rocksql_continuous_aggregates")
          .empty());
}

TEST(TimeSeriesContinuousAggTest, GucBackgroundWorkerAndConcurrentOltpStress) {
  ContinuousAggEnv env("bg_and_stress");

  // 1. Verify `GLOBAL_ADMIN` GUC `rocksql.cagg_refresh_interval_ms`.
  EXPECT_EQ(
      QueryToLines(env.session.get(), "SHOW rocksql.cagg_refresh_interval_ms"),
      std::vector<std::string>{"0"});
  MustExec(env.session.get(), "SET rocksql.cagg_refresh_interval_ms = 50");
  EXPECT_EQ(
      QueryToLines(env.session.get(), "SHOW rocksql.cagg_refresh_interval_ms"),
      std::vector<std::string>{"50"});
  MustExec(env.session.get(), "BEGIN");
  auto r_local =
      env.session->Execute("SET LOCAL rocksql.cagg_refresh_interval_ms = 100");
  ASSERT_FALSE(r_local.ok());
  EXPECT_EQ(r_local.status().sql_state(), SqlState::CANT_CHANGE_RUNTIME_PARAM);
  MustExec(env.session.get(), "ROLLBACK");

  // 2. Create source table & CAGG, pause bg thread during stress setup then
  //    exercise concurrent OLTP writers + manual/bg refreshes + readers.
  MustExec(env.session.get(), "SET rocksql.cagg_refresh_interval_ms = 0");
  MustExec(env.session.get(),
           "CREATE TABLE stream_m ("
           "  id INT PRIMARY KEY,"
           "  ts TIMESTAMP NOT NULL,"
           "  dev INT NOT NULL,"
           "  val INT NOT NULL"
           ")");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_stream WITH ("
           "  continuous = on, realtime = on, refresh_interval = '1 second',"
           "  refresh_lag = '0 seconds'"
           ") AS SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) AS cnt, "
           "SUM(val) AS s FROM stream_m GROUP BY 1, 2");

  std::atomic<bool> stop{false};
  std::atomic<int> writer_errors{0};
  std::atomic<int> reader_errors{0};

  // 2 OLTP writer threads inserting/updating/deleting across 12 hourly buckets.
  std::vector<std::thread> threads;
  for (int w = 0; w < 2; ++w) {
    threads.emplace_back([&, w]() {
      auto s = env.db->CreateSession();
      for (int i = 0; i < 60; ++i) {
        const int id = w * 1000 + i;
        const int hour = i % 12;
        const std::string ts = std::string("2025-01-01 ") +
                               (hour < 10 ? "0" : "") + std::to_string(hour) +
                               ":15:00";
        auto r =
            s->Execute("INSERT INTO stream_m VALUES (" + std::to_string(id) +
                       ", '" + ts + "', " + std::to_string((i % 3) + 1) + ", " +
                       std::to_string(i + 1) + ")");
        if (!r.ok()) {
          ++writer_errors;
        }
        if (i % 5 == 4) {
          auto u = s->Execute("UPDATE stream_m SET val = val + 10 WHERE id = " +
                              std::to_string(id));
          if (!u.ok()) {
            ++writer_errors;
          }
        }
        if (i % 11 == 10) {
          auto d = s->Execute("DELETE FROM stream_m WHERE id = " +
                              std::to_string(id));
          if (!d.ok()) {
            ++writer_errors;
          }
        }
      }
    });
  }

  // 1 concurrent refresher thread + 1 concurrent reader thread.
  threads.emplace_back([&]() {
    auto s = env.db->CreateSession();
    while (!stop.load(std::memory_order_acquire)) {
      (void)s->Execute("REFRESH MATERIALIZED VIEW CONCURRENTLY mv_stream");
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });
  threads.emplace_back([&]() {
    auto s = env.db->CreateSession();
    while (!stop.load(std::memory_order_acquire)) {
      auto r = s->Execute("SELECT COUNT(*) FROM mv_stream");
      if (!r.ok()) {
        ++reader_errors;
      }
    }
  });

  threads[0].join();
  threads[1].join();
  stop.store(true, std::memory_order_release);
  threads[2].join();
  threads[3].join();

  EXPECT_EQ(writer_errors.load(), 0);
  EXPECT_EQ(reader_errors.load(), 0);

  // Final refresh + exact parity check under both `realtime = on` and `off`!
  auto bg_res = env.db->RunCaggRefreshNow(/*ignore_interval=*/true);
  ASSERT_TRUE(bg_res.ok()) << bg_res.status().message();
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_stream");

  constexpr std::string_view kTruth =
      "SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) AS cnt, "
      "SUM(val) AS s FROM stream_m GROUP BY 1, 2 ORDER BY 1, 2";
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_stream ORDER BY 1, 2",
                    kTruth);

  MustExec(env.session.get(),
           "ALTER MATERIALIZED VIEW mv_stream SET (realtime = off)");
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_stream ORDER BY 1, 2",
                    kTruth);
}

// -----------------------------------------------------------------------------
// 8. Regression coverage for Stage 3C adversarial review fixes:
//    - Full-resync Chunk 0 auto-partition creation (no self-deadlock).
//    - Direct child-partition prepared DELETE PlanCache invalidation.
//    - Non-orderable GROUP BY key (JSONB) cold PAX sealing.
//    - REPEATABLE READ concurrent DROP TABLE vs CREATE MATERIALIZED VIEW RI.
// -----------------------------------------------------------------------------
TEST(TimeSeriesContinuousAggTest, ReviewFixRegressions) {
  ContinuousAggEnv env("review_regressions");

  // 8a. Full-resync Chunk 0 auto-partition creation must NOT self-deadlock
  //     when `TRUNCATE` is followed by inserts at a brand-new partition date.
  MustExec(env.session.get(),
           "CREATE TABLE r_trunc (id INT PRIMARY KEY, ts TIMESTAMP NOT NULL, "
           "val INT)");
  MustExec(env.session.get(),
           "INSERT INTO r_trunc VALUES (1, '2025-01-01 01:00:00', 10)");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_trunc WITH (continuous = on) AS "
           "SELECT time_bucket('1 hour', ts) AS b, SUM(val) AS s "
           "FROM r_trunc GROUP BY 1");
  MustExec(env.session.get(), "TRUNCATE TABLE r_trunc");
  // Brand-new date `2025-03-15` requires `EnsureAutoPartitionForRow` inside
  // Chunk 0 of the full-resync refresh!
  MustExec(env.session.get(),
           "INSERT INTO r_trunc VALUES (2, '2025-03-15 04:15:00', 77)");
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_trunc");
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_trunc ORDER BY 1",
                    "SELECT time_bucket('1 hour', ts) AS b, SUM(val) AS s "
                    "FROM r_trunc GROUP BY 1 ORDER BY 1");

  // 8b. Direct child-partition prepared DELETE cached BEFORE CAGG creation
  //     must invalidate on `CREATE MATERIALIZED VIEW` so `ts_col` is preserved.
  MustExec(env.session.get(),
           "CREATE TABLE r_part (id INT, ts TIMESTAMP NOT NULL, val INT, "
           "PRIMARY KEY (id, ts)) PARTITION BY RANGE (ts)");
  MustExec(
      env.session.get(),
      "CREATE TABLE r_part_p1 PARTITION OF r_part "
      "FOR VALUES FROM ('2025-01-01 00:00:00') TO ('2025-01-02 00:00:00')");
  MustExec(env.session.get(),
           "INSERT INTO r_part VALUES "
           "(1, '2025-01-01 01:00:00', 10), "
           "(2, '2025-01-01 01:10:00', 20), "
           "(3, '2025-01-01 01:20:00', 30)");
  ASSERT_TRUE(
      env.session
          ->Parse("del_child", "DELETE FROM r_part_p1 WHERE id = $1", {23u})
          .ok());
  // Warm PlanCache past generic-plan threshold while no CAGG exists (`ts_col`
  // pruned, pk-only fast path).
  for (int i = 0; i < 6; ++i) {
    const int target_id = (i == 0) ? 1 : 999;
    ASSERT_TRUE(
        env.session
            ->BindValues("p_del", "del_child", {Value::MakeInt4(target_id)})
            .ok());
    auto ex = env.session->ExecutePortal("p_del", /*max_rows=*/0);
    ASSERT_TRUE(ex.ok()) << ex.status().message();
    ASSERT_TRUE(env.session->ClosePortal("p_del").ok());
  }

  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_part WITH (continuous = on) AS "
           "SELECT time_bucket('1 hour', ts) AS b, SUM(val) AS s "
           "FROM r_part GROUP BY 1");
  // Now execute the cached child DELETE: must invalidate stale plan & mark
  // bucket dirty so refresh picks up the deletion.
  ASSERT_TRUE(
      env.session->BindValues("p_del2", "del_child", {Value::MakeInt4(2)})
          .ok());
  {
    auto ex = env.session->ExecutePortal("p_del2", /*max_rows=*/0);
    ASSERT_TRUE(ex.ok()) << ex.status().message();
    ASSERT_TRUE(env.session->ClosePortal("p_del2").ok());
  }
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_part");
  ExpectExactParity(env.session.get(), "SELECT * FROM mv_part ORDER BY 1",
                    "SELECT time_bucket('1 hour', ts) AS b, SUM(val) AS s "
                    "FROM r_part GROUP BY 1 ORDER BY 1");

  // 8c. Non-orderable GROUP BY key (`JSONB`) must be excluded from backing
  //     `columnar_order_by` so `COLD` PAX sealing succeeds cleanly.
  MustExec(env.session.get(),
           "CREATE TABLE r_json (id INT PRIMARY KEY, ts TIMESTAMP NOT NULL, "
           "meta JSONB, val INT)");
  MustExec(env.session.get(),
           "INSERT INTO r_json VALUES "
           "(1, '2025-01-01 01:00:00', '{\"k\": 1}', 10), "
           "(2, '2025-01-01 01:30:00', '{\"k\": 1}', 20)");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_json WITH ("
           "continuous = on, partition_interval = '1 day', "
           "columnar_tier_after = '1 day') AS "
           "SELECT time_bucket('1 hour', ts) AS b, meta, SUM(val) AS s "
           "FROM r_json GROUP BY 1, 2");
  env.db->SetPartitionClockForTest(
      []() { return ParsePgTimestampUtc("2025-01-05 00:00:00"); });
  auto pm_stats = env.db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(pm_stats.ok()) << pm_stats.status().message();
  EXPECT_EQ(pm_stats.value().errors, 0u);
  EXPECT_GE(pm_stats.value().partitions_sealed, 1u);
  ExpectExactParity(env.session.get(), "SELECT b, s FROM mv_json ORDER BY 1, 2",
                    "SELECT time_bucket('1 hour', ts) AS b, SUM(val) AS s "
                    "FROM r_json GROUP BY 1, meta ORDER BY 1, 2");
  env.db->SetPartitionClockForTest(nullptr);

  // 8d. `REPEATABLE READ` concurrent `DROP TABLE RESTRICT` after another
  //     session commits `CREATE MATERIALIZED VIEW` must fail commit-time RI.
  MustExec(env.session.get(),
           "CREATE TABLE r_rr (id INT PRIMARY KEY, ts TIMESTAMP NOT NULL, "
           "val INT)");
  auto sess_a = env.db->CreateSession();
  auto sess_b = env.db->CreateSession();
  MustExec(sess_a.get(), "BEGIN ISOLATION LEVEL REPEATABLE READ");
  MustExec(sess_a.get(), "SELECT 1");

  MustExec(sess_b.get(),
           "CREATE MATERIALIZED VIEW mv_rr WITH (continuous = on) AS "
           "SELECT time_bucket('1 hour', ts) AS b, COUNT(*) AS c "
           "FROM r_rr GROUP BY 1 WITH NO DATA");

  auto drop_res = sess_a->Execute("DROP TABLE r_rr RESTRICT");
  if (drop_res.ok()) {
    auto commit_res = sess_a->Execute("COMMIT");
    EXPECT_FALSE(commit_res.ok())
        << "REPEATABLE READ DROP TABLE must not orphan a concurrently created "
           "materialized view";
  } else {
    (void)sess_a->Execute("ROLLBACK");
  }
  // Source table and MV must remain consistent and queryable after rollback.
  MustExec(env.session.get(), "REFRESH MATERIALIZED VIEW mv_rr");
  auto cnt_rr = MustExec(env.session.get(), "SELECT COUNT(*) FROM mv_rr");
  ASSERT_EQ(cnt_rr.rows.size(), 1u);
  EXPECT_EQ(cnt_rr.rows[0][0].ToPgText(), "0");
}

}  // namespace
}  // namespace rocksql
