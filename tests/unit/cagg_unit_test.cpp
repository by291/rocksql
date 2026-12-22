// =============================================================================
// tests/unit/cagg_unit_test.cpp — Unit Tests for Stage 3C Continuous Aggregates
// =============================================================================
//
// Focused unit coverage for:
//   1. `KeyCodec` `cagg_dirty:` and `ttl_dropped_upper:` binary codecs & order.
//   2. `TxnCaggDirtyTracker` savepoints, coalescing, and `full_resync` merging.
//   3. Parser / Binder reloption & defining-query validation guards.
//   4. `EXPLAIN` optimizer empty-branch folding (`Projection`/`Aggregate`/`Union`).
//   5. `PlanCacheManager` targeted `watermark_epoch` and `cagg_epoch`
//      invalidation (unrelated prepared plans remain 100% cache-hit).
// =============================================================================

#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/base/config.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn_cagg_dirty_tracker.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct CaggUnitEnv {
  fs::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit CaggUnitEnv(const std::string& tag) {
    dir = fs::temp_directory_path() /
          ("rocksql_cagg_unit_" + tag + "_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.sync_wal = false;
    auto res = Database::Open(cfg);
    EXPECT_TRUE(res.ok()) << res.status().message();
    if (res.ok()) {
      db = std::move(res).value();
      session = db->CreateSession();
    }
  }

  ~CaggUnitEnv() {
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

std::string ExplainText(Session* sess, std::string_view sql) {
  QueryResult qr = MustExec(sess, sql);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty()) {
      out += row[0].ToPgText();
      out.push_back('\n');
    }
  }
  return out;
}

TEST(CaggUnitTest, KeyCodecDirtyAndTtlUpperRoundTripAndOrdering) {
  const std::string k1 = KeyCodec::EncodeCaggDirtyKey(/*cagg_id=*/7, 100);
  const std::string k2 = KeyCodec::EncodeCaggDirtyKey(/*cagg_id=*/7, 250);
  const std::string k3 = KeyCodec::EncodeCaggDirtyKey(/*cagg_id=*/8, 1);
  const std::string prefix7 = KeyCodec::EncodeCaggDirtyPrefix(7);

  EXPECT_EQ(k1.size(), 23u);
  EXPECT_TRUE(k1.starts_with(prefix7));
  EXPECT_TRUE(k2.starts_with(prefix7));
  EXPECT_FALSE(k3.starts_with(prefix7));
  EXPECT_LT(k1, k2);
  EXPECT_LT(k2, k3);

  uint32_t out_id = 0;
  uint64_t out_ts = 0;
  ASSERT_TRUE(KeyCodec::DecodeCaggDirtyKey(k2, &out_id, &out_ts));
  EXPECT_EQ(out_id, 7u);
  EXPECT_EQ(out_ts, 250u);

  const std::string val_range =
      KeyCodec::EncodeCaggDirtyValue(-500, 900, false);
  int64_t min_ts = 0;
  int64_t max_ts = 0;
  bool full_resync = true;
  ASSERT_TRUE(KeyCodec::DecodeCaggDirtyValue(val_range, &min_ts, &max_ts,
                                             &full_resync));
  EXPECT_EQ(min_ts, -500);
  EXPECT_EQ(max_ts, 900);
  EXPECT_FALSE(full_resync);

  const std::string val_full = KeyCodec::EncodeCaggDirtyValue(0, 0, true);
  ASSERT_TRUE(
      KeyCodec::DecodeCaggDirtyValue(val_full, &min_ts, &max_ts, &full_resync));
  EXPECT_TRUE(full_resync);

  const std::string ttl_k = KeyCodec::EncodeTtlDroppedUpperKey(42);
  const std::string ttl_v =
      KeyCodec::EncodeTtlDroppedUpperValue(/*type_tag=*/1, 1234567890LL);
  uint8_t tag = 0;
  int64_t upper = 0;
  ASSERT_TRUE(KeyCodec::DecodeTtlDroppedUpperValue(ttl_v, &tag, &upper));
  EXPECT_EQ(tag, 1u);
  EXPECT_EQ(upper, 1234567890LL);
  EXPECT_FALSE(ttl_k.empty());
}

TEST(CaggUnitTest, TxnCaggDirtyTrackerSavepointsCoalescingAndFullResync) {
  TxnCaggDirtyTracker tracker;
  EXPECT_TRUE(tracker.Empty());

  // Statement 1 committed outside savepoint.
  tracker.RecordTimestamp(10, 100);
  tracker.RecordTimestamp(10, 50);
  tracker.RecordTimestamp(10, 200);
  tracker.CommitStatement();

  // Savepoint 0 -> statement 2 expands range + adds cagg 20.
  tracker.PushSavepoint();
  tracker.RecordRange(10, 10, 500);
  tracker.RecordTimestamp(20, 777);
  tracker.CommitStatement();

  // Savepoint 1 -> full_resync on cagg 10 + uncommitted stmt rolled back.
  tracker.PushSavepoint();
  tracker.RecordFullResync(10);
  tracker.CommitStatement();
  tracker.RecordTimestamp(30, 999);
  tracker.RollbackStatement();

  auto merged_all = tracker.BuildMergedEntries();
  ASSERT_EQ(merged_all.size(), 2u);
  EXPECT_EQ(merged_all[0].cagg_id, 10u);
  EXPECT_TRUE(merged_all[0].full_resync);
  EXPECT_EQ(merged_all[1].cagg_id, 20u);
  EXPECT_EQ(merged_all[1].min_ts, 777);
  EXPECT_EQ(merged_all[1].max_ts, 777);

  // Roll back to Savepoint 1 -> drops `full_resync` on cagg 10 while keeping
  // Savepoint 0's range expansion and cagg 20.
  tracker.RollbackToSavepoint(1);
  auto merged_sp1 = tracker.BuildMergedEntries();
  ASSERT_EQ(merged_sp1.size(), 2u);
  EXPECT_EQ(merged_sp1[0].cagg_id, 10u);
  EXPECT_FALSE(merged_sp1[0].full_resync);
  EXPECT_EQ(merged_sp1[0].min_ts, 10);
  EXPECT_EQ(merged_sp1[0].max_ts, 500);
  EXPECT_EQ(merged_sp1[1].cagg_id, 20u);

  // Roll back to Savepoint 0 -> restores original [50, 200] on cagg 10 only.
  tracker.RollbackToSavepoint(0);
  auto merged_sp0 = tracker.BuildMergedEntries();
  ASSERT_EQ(merged_sp0.size(), 1u);
  EXPECT_EQ(merged_sp0[0].cagg_id, 10u);
  EXPECT_FALSE(merged_sp0[0].full_resync);
  EXPECT_EQ(merged_sp0[0].min_ts, 50);
  EXPECT_EQ(merged_sp0[0].max_ts, 200);
}

TEST(CaggUnitTest, ReloptionAndDefiningQueryValidationGuards) {
  CaggUnitEnv env("validation");
  MustExec(env.session.get(),
           "CREATE TABLE m ("
           "  ts TIMESTAMP NOT NULL,"
           "  dev INT NOT NULL,"
           "  val DOUBLE PRECISION"
           ")");

  // 1. Omitted or `continuous = off` rejected with `0A000`.
  auto r_no_cont = env.session->Execute(
      "CREATE MATERIALIZED VIEW mv_bad1 AS "
      "SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) FROM m GROUP BY 1, "
      "2");
  ASSERT_FALSE(r_no_cont.ok());
  EXPECT_EQ(r_no_cont.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  auto r_off_cont = env.session->Execute(
      "CREATE MATERIALIZED VIEW mv_bad2 WITH (continuous = off) AS "
      "SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) FROM m GROUP BY 1, "
      "2");
  ASSERT_FALSE(r_off_cont.ok());
  EXPECT_EQ(r_off_cont.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  // 2. Non-multiple `partition_interval` rejected with `22023`.
  auto r_bad_part = env.session->Execute(
      "CREATE MATERIALIZED VIEW mv_bad3 WITH ("
      "  continuous = on, partition_interval = '90 minutes'"
      ") AS SELECT time_bucket('1 hour', ts) AS b, COUNT(*) FROM m GROUP BY 1");
  ASSERT_FALSE(r_bad_part.ok());
  EXPECT_EQ(r_bad_part.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // 3. `ORDER BY` / `LIMIT` / `DISTINCT` / missing `time_bucket` rejected.
  auto r_order = env.session->Execute(
      "CREATE MATERIALIZED VIEW mv_bad4 WITH (continuous = on) AS "
      "SELECT time_bucket('1 hour', ts) AS b, COUNT(*) FROM m GROUP BY 1 ORDER "
      "BY 1");
  ASSERT_FALSE(r_order.ok());

  auto r_nobucket = env.session->Execute(
      "CREATE MATERIALIZED VIEW mv_bad5 WITH (continuous = on) AS "
      "SELECT dev, COUNT(*) FROM m GROUP BY dev");
  ASSERT_FALSE(r_nobucket.ok());

  // 4. Create valid MV and verify direct DML/TRUNCATE & internal schema guards.
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_ok WITH (continuous = on) AS "
           "SELECT time_bucket('1 hour', ts) AS b, dev, COUNT(*) AS cnt "
           "FROM m GROUP BY 1, 2 WITH NO DATA");

  auto r_ins = env.session->Execute(
      "INSERT INTO mv_ok VALUES ('2025-01-01 00:00:00', 1, 1)");
  ASSERT_FALSE(r_ins.ok());
  EXPECT_EQ(r_ins.status().sql_state(), SqlState::WRONG_OBJECT_TYPE);

  auto r_trunc = env.session->Execute("TRUNCATE mv_ok");
  ASSERT_FALSE(r_trunc.ok());
  EXPECT_EQ(r_trunc.status().sql_state(), SqlState::WRONG_OBJECT_TYPE);

  auto r_internal =
      env.session->Execute("SELECT * FROM pg_rocksql_internal.__cagg_1");
  ASSERT_FALSE(r_internal.ok());
  EXPECT_EQ(r_internal.status().sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);
}

TEST(CaggUnitTest, OptimizerFoldsDeadFusionBranchesInExplain) {
  CaggUnitEnv env("explain_fold");
  MustExec(env.session.get(),
           "CREATE TABLE metrics ("
           "  ts TIMESTAMP NOT NULL,"
           "  dev INT NOT NULL,"
           "  v DOUBLE PRECISION"
           ")");
  MustExec(env.session.get(),
           "INSERT INTO metrics VALUES "
           "  ('2025-01-01 00:10:00', 1, 10.0),"
           "  ('2025-01-01 01:10:00', 1, 20.0),"
           "  ('2025-01-01 02:10:00', 1, 30.0)");

  // Refresh strictly up to `2025-01-01 02:00:00` so watermark W = 02:00:00.
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_h WITH ("
           "  continuous = on, realtime = on, refresh_lag = '0 seconds'"
           ") AS SELECT time_bucket('1 hour', ts) AS b, dev, SUM(v) AS total "
           "FROM metrics GROUP BY 1, 2 WITH NO DATA");
  MustExec(env.session.get(),
           "SELECT rocksql_refresh_continuous_aggregate("
           "  'mv_h', '2025-01-01 00:00:00'::timestamp, "
           "  '2025-01-01 02:00:00'::timestamp)");

  // 1. Pure historical predicate (`b < W`): live source scan & Union vanish!
  const std::string exp_hist =
      ExplainText(env.session.get(),
                  "EXPLAIN SELECT * FROM mv_h WHERE b < '2025-01-01 02:00:00'");
  EXPECT_EQ(exp_hist.find("Union"), std::string::npos) << exp_hist;
  EXPECT_EQ(exp_hist.find("metrics"), std::string::npos) << exp_hist;

  // 2. Pure live tail predicate (`b >= W`): backing scan & Union vanish!
  const std::string exp_tail = ExplainText(
      env.session.get(),
      "EXPLAIN SELECT * FROM mv_h WHERE b >= '2025-01-01 02:00:00'");
  EXPECT_EQ(exp_tail.find("Union"), std::string::npos) << exp_tail;
  EXPECT_EQ(exp_tail.find("__cagg_"), std::string::npos) << exp_tail;

  // 3. Ungrouped scalar COUNT(*) over empty slice must STILL return 1 row (0).
  QueryResult cnt_res =
      MustExec(env.session.get(),
               "SELECT COUNT(*) FROM mv_h WHERE b < '2024-01-01 00:00:00'");
  ASSERT_EQ(cnt_res.rows.size(), 1u);
  EXPECT_EQ(cnt_res.rows[0][0].GetInt8(), 0);
}

TEST(CaggUnitTest, PlanCacheTargetedWatermarkAndCaggEpochInvalidation) {
  CaggUnitEnv env("plan_cache");
  MustExec(
      env.session.get(),
      "CREATE TABLE metrics (ts TIMESTAMP NOT NULL, dev INT NOT NULL, v INT)");
  MustExec(env.session.get(),
           "CREATE TABLE unrelated (id INT PRIMARY KEY, v INT)");
  MustExec(env.session.get(),
           "INSERT INTO unrelated VALUES (1, 100), (2, 200)");
  MustExec(env.session.get(),
           "INSERT INTO metrics VALUES "
           "  ('2025-01-01 00:10:00', 1, 10),"
           "  ('2025-01-01 01:10:00', 1, 20)");
  MustExec(env.session.get(),
           "CREATE MATERIALIZED VIEW mv_c WITH ("
           "  continuous = on, realtime = on, refresh_lag = '0 seconds'"
           ") AS SELECT time_bucket('1 hour', ts) AS b, dev, SUM(v) AS total "
           "FROM metrics GROUP BY 1, 2 WITH NO DATA");

  // Prepare an unrelated query and warm it past the generic-plan threshold.
  ASSERT_TRUE(
      env.session
          ->Parse("st_unrel", "SELECT v FROM unrelated WHERE id = $1", {23u})
          .ok());
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(
        env.session->BindValues("p_u", "st_unrel", {Value::MakeInt4(1)}).ok());
    auto ex = env.session->ExecutePortal("p_u", /*max_rows=*/0);
    ASSERT_TRUE(ex.ok()) << ex.status().message();
    ASSERT_TRUE(env.session->ClosePortal("p_u").ok());
  }
  const auto before_stats = env.session->GetPreparedStatementStats("st_unrel");
  ASSERT_TRUE(before_stats.has_value());
  const uint64_t inv_before = before_stats->cache_invalidations;

  // Prepare a CAGG query too.
  ASSERT_TRUE(env.session
                  ->Parse("st_cagg",
                          "SELECT SUM(total) FROM mv_c WHERE dev = $1", {23u})
                  .ok());
  auto run_cagg = [&]() -> int64_t {
    EXPECT_TRUE(
        env.session->BindValues("p_c", "st_cagg", {Value::MakeInt4(1)}).ok());
    auto ex = env.session->ExecutePortal("p_c", /*max_rows=*/0);
    EXPECT_TRUE(ex.ok()) << ex.status().message();
    EXPECT_TRUE(env.session->ClosePortal("p_c").ok());
    return ex.value().rows[0][0].GetInt8();
  };
  EXPECT_EQ(run_cagg(), 30);

  // Advance MV watermark via refresh -> `st_unrel` must NOT invalidate, while
  // `st_cagg` sees fresh data after another insert!
  MustExec(env.session.get(),
           "SELECT rocksql_refresh_continuous_aggregate("
           "  'mv_c', '2025-01-01 00:00:00'::timestamp, "
           "  '2025-01-01 01:00:00'::timestamp)");
  ASSERT_TRUE(
      env.session->BindValues("p_u2", "st_unrel", {Value::MakeInt4(2)}).ok());
  auto ex_u2 = env.session->ExecutePortal("p_u2", /*max_rows=*/0);
  ASSERT_TRUE(ex_u2.ok()) << ex_u2.status().message();
  ASSERT_TRUE(env.session->ClosePortal("p_u2").ok());

  const auto after_stats = env.session->GetPreparedStatementStats("st_unrel");
  ASSERT_TRUE(after_stats.has_value());
  EXPECT_EQ(after_stats->cache_invalidations, inv_before)
      << "CAGG watermark refresh must NOT invalidate unrelated cached plans!";

  MustExec(env.session.get(),
           "INSERT INTO metrics VALUES ('2025-01-01 02:10:00', 1, 50)");
  EXPECT_EQ(run_cagg(), 80);
}

}  // namespace
}  // namespace rocksql
