// =============================================================================
// Integration tests for RockSQL
//   AUTO-ANALYZE Mutation Tracking, NOWAIT SHARE MDL, Background Thread &
//   Plan Cache Invalidation
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshAutoAnalyzeDir(const std::string& suffix) {
  auto dir = std::filesystem::temp_directory_path() /
             ("rocksql_p3_2a_auto_analyze_" + suffix);
  std::filesystem::remove_all(dir);
  return dir;
}

QueryResult ExecOk(Session& sess, const std::string& sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

// =============================================================================
// 1. Threshold, Scale Factor, Rollback/Savepoint, TRUNCATE, DROP & Persistence
// =============================================================================

TEST(AutoAnalyzeIntegrationTest,
     ThresholdScaleFactorRollbackTruncateDropAndRestart) {
  const auto dir = FreshAutoAnalyzeDir("threshold_lifecycle");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms =
      0;  // Drive synchronously via RunAutoAnalyzeOnce
  cfg.auto_analyze_threshold = 50;
  cfg.auto_analyze_scale_factor = 0.2;

  uint32_t items_tid = 0;

  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    ExecOk(*sess,
           "CREATE TABLE items ("
           "  id INT PRIMARY KEY,"
           "  status TEXT NOT NULL"
           ")");
    ExecOk(*sess, "CREATE TABLE temp_drop (id INT PRIMARY KEY, v INT)");

    items_tid = db->catalog()->GetTable("public", "items").value()->table_id;
    const uint32_t drop_tid =
        db->catalog()->GetTable("public", "temp_drop").value()->table_id;

    // 1. Rolled-back transaction MUST NOT increment mutation counters.
    ExecOk(*sess, "BEGIN");
    ExecOk(*sess,
           "INSERT INTO items "
           "SELECT g, 'hot' FROM generate_series(1, 80) AS g");
    ExecOk(*sess, "ROLLBACK");
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(items_tid), 0u);

    // 2. Rolled-back savepoint inside a committed transaction MUST NOT count
    //    aborted rows; only the 40 committed rows are counted.
    ExecOk(*sess, "BEGIN");
    ExecOk(*sess,
           "INSERT INTO items "
           "SELECT g, 'hot' FROM generate_series(1, 40) AS g");
    ExecOk(*sess, "SAVEPOINT sp1");
    ExecOk(*sess,
           "INSERT INTO items "
           "SELECT g, 'cold' FROM generate_series(41, 90) AS g");
    ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp1");
    ExecOk(*sess, "COMMIT");
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(items_tid), 40u);

    // 40 < threshold(50) -> RunAutoAnalyzeOnce skips `items`.
    auto st0 = db->RunAutoAnalyzeOnce().value();
    EXPECT_EQ(st0.tables_analyzed, 0u);
    EXPECT_EQ(db->catalog()->GetTableStats(items_tid), nullptr);

    // 3. Commit 20 more rows (total 60 >= 50) -> RunAutoAnalyzeOnce analyzes
    //    `items`, builds MCV/histograms, and clears pending mutations.
    ExecOk(*sess,
           "INSERT INTO items "
           "SELECT g, CASE WHEN g <= 50 THEN 'hot' ELSE 'cold_' || g::text END "
           "FROM generate_series(41, 60) AS g");
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(items_tid), 60u);

    auto st1 = db->RunAutoAnalyzeOnce().value();
    EXPECT_EQ(st1.tables_analyzed, 1u);
    EXPECT_EQ(st1.tables_skipped_locked, 0u);
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(items_tid), 0u);

    auto stats1 = db->catalog()->GetTableStats(items_tid);
    ASSERT_NE(stats1, nullptr);
    EXPECT_EQ(stats1->row_count, 60u);
    ASSERT_EQ(stats1->column_stats.size(), 2u);
    EXPECT_FALSE(stats1->column_stats[1].mcv.empty());
    EXPECT_EQ(stats1->column_stats[1].mcv[0].value.GetText(), "hot");

    // 4. Scale-factor check: now threshold = 50 + 0.2 * 60 = 62 modifications.
    //    55 updates (< 62) MUST NOT trigger; +10 deletes (65 >= 62) MUST.
    ExecOk(*sess, "UPDATE items SET status = 'warm' WHERE id <= 55");
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(items_tid), 55u);
    EXPECT_EQ(db->RunAutoAnalyzeOnce().value().tables_analyzed, 0u);

    ExecOk(*sess, "DELETE FROM items WHERE id <= 10");
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(items_tid), 65u);
    auto st2 = db->RunAutoAnalyzeOnce().value();
    EXPECT_EQ(st2.tables_analyzed, 1u);
    EXPECT_EQ(db->catalog()->GetTableStats(items_tid)->row_count, 50u);

    // 5. TRUNCATE resets mutation count & clears stale stats cleanly.
    //    (Rows 1..10 were deleted above, so `id <= 20` updates 10 live rows.)
    ExecOk(*sess, "UPDATE items SET status = 'x' WHERE id <= 20");
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(items_tid), 10u);
    ExecOk(*sess, "TRUNCATE TABLE items");
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(items_tid), 0u);
    EXPECT_EQ(db->catalog()->GetTableStats(items_tid), nullptr);

    // 6. DROP TABLE cleans up mutation tracker state.
    ExecOk(
        *sess,
        "INSERT INTO temp_drop SELECT g, g FROM generate_series(1, 60) AS g");
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(drop_tid), 60u);
    ExecOk(*sess, "DROP TABLE temp_drop");
    EXPECT_EQ(db->catalog()->GetTablePendingModifications(drop_tid), 0u);

    // Repopulate & auto-analyze `items` once more before restart durability test.
    ExecOk(*sess,
           "INSERT INTO items "
           "SELECT g, CASE WHEN g <= 90 THEN 'hot' ELSE 'rare_' || g::text END "
           "FROM generate_series(1, 100) AS g");
    EXPECT_EQ(db->RunAutoAnalyzeOnce().value().tables_analyzed, 1u);

    sess.reset();
  }

  // Reopen DB from disk and verify persisted MCV + histogram survived cleanly.
  {
    auto db = Database::Open(cfg).value();
    auto stats = db->catalog()->GetTableStats(items_tid);
    ASSERT_NE(stats, nullptr);
    EXPECT_EQ(stats->row_count, 100u);
    ASSERT_EQ(stats->column_stats.size(), 2u);
    ASSERT_FALSE(stats->column_stats[1].mcv.empty());
    EXPECT_EQ(stats->column_stats[1].mcv[0].value.GetText(), "hot");
    EXPECT_NEAR(stats->column_stats[1].mcv[0].freq, 0.90, 1e-6);
  }

  std::filesystem::remove_all(dir);
}

// =============================================================================
// 2. NOWAIT SHARE MDL Skips Locked Table Without Blocking DDL
// =============================================================================

TEST(AutoAnalyzeIntegrationTest,
     NowaitShareMdlSkipsLockedTableWithoutBlocking) {
  const auto dir = FreshAutoAnalyzeDir("nowait_mdl");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.auto_analyze_threshold = 20;
  cfg.auto_analyze_scale_factor = 0.0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  ExecOk(*s1, "CREATE TABLE locked_t (id INT PRIMARY KEY, v INT)");
  ExecOk(*s1, "CREATE TABLE free_t (id INT PRIMARY KEY, v INT)");
  ExecOk(*s1,
         "INSERT INTO locked_t SELECT g, g FROM generate_series(1, 30) AS g");
  ExecOk(*s1,
         "INSERT INTO free_t SELECT g, g FROM generate_series(1, 30) AS g");

  const uint32_t locked_tid =
      db->catalog()->GetTable("public", "locked_t").value()->table_id;
  const uint32_t free_tid =
      db->catalog()->GetTable("public", "free_t").value()->table_id;

  // Session 1 opens a transaction and acquires an EXCLUSIVE table MDL on
  // `locked_t` via transactional `ALTER TABLE`.
  ExecOk(*s1, "BEGIN");
  ExecOk(*s1, "ALTER TABLE locked_t ADD COLUMN extra INT");

  // `RunAutoAnalyzeOnce()` MUST NOT block: it skips `locked_t` via NOWAIT
  // SHARE MDL and still analyzes `free_t` immediately!
  const auto t0 = std::chrono::steady_clock::now();
  auto res = db->RunAutoAnalyzeOnce().value();
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();

  EXPECT_LT(elapsed_ms, 2000);
  EXPECT_EQ(res.tables_skipped_locked, 1u);
  EXPECT_EQ(res.tables_analyzed, 1u);
  EXPECT_EQ(db->catalog()->GetTableStats(locked_tid), nullptr);
  ASSERT_NE(db->catalog()->GetTableStats(free_tid), nullptr);
  EXPECT_EQ(db->catalog()->GetTableStats(free_tid)->row_count, 30u);

  // Pending mutations on `locked_t` remain intact so after `s1` commits, the
  // next pass analyzes `locked_t` cleanly.
  ExecOk(*s1, "COMMIT");
  auto res2 = db->RunAutoAnalyzeOnce().value();
  EXPECT_EQ(res2.tables_analyzed, 1u);
  EXPECT_EQ(res2.tables_skipped_locked, 0u);
  ASSERT_NE(db->catalog()->GetTableStats(locked_tid), nullptr);
  EXPECT_EQ(db->catalog()->GetTableStats(locked_tid)->row_count, 30u);

  s2.reset();
  s1.reset();
  db.reset();
  std::filesystem::remove_all(dir);
}

// =============================================================================
// 3. Background AUTO-ANALYZE Thread Populates Stats & Invalidates Plan Cache
// =============================================================================

TEST(AutoAnalyzeIntegrationTest,
     BackgroundThreadAutoAnalyzesAndInvalidatesPlanCache) {
  const auto dir = FreshAutoAnalyzeDir("bg_thread_cache");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 50;
  cfg.auto_analyze_threshold = 50;
  cfg.auto_analyze_scale_factor = 0.1;

  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    ExecOk(*sess,
           "CREATE TABLE events ("
           "  id INT PRIMARY KEY,"
           "  kind TEXT NOT NULL"
           ")");
    ExecOk(*sess, "CREATE INDEX idx_events_kind ON events (kind)");
    const uint32_t tid =
        db->catalog()->GetTable("public", "events").value()->table_id;

    // Prepare & cache a generic plan BEFORE AUTO-ANALYZE runs.
    ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
    ASSERT_TRUE(
        sess->Parse("q_events", "SELECT id FROM events WHERE kind = $1", {})
            .ok());
    ASSERT_TRUE(sess->BindText("", "q_events", {"cold_5"}).ok());
    ASSERT_TRUE(sess->ExecutePortal("", /*max_rows=*/0).ok());
    auto stats_before = sess->GetPreparedStatementStats("q_events");
    ASSERT_TRUE(stats_before.has_value());
    EXPECT_TRUE(stats_before->has_cached_generic_plan);

    // Insert 120 skewed rows (100 'hot', 20 distinct 'cold_i') and wait for
    // the background AUTO-ANALYZE thread to persist TableStats.
    ExecOk(
        *sess,
        "INSERT INTO events "
        "SELECT g, CASE WHEN g <= 100 THEN 'hot' ELSE 'cold_' || g::text END "
        "FROM generate_series(1, 120) AS g");

    bool analyzed = false;
    for (int attempt = 0; attempt < 100; ++attempt) {
      auto ts = db->catalog()->GetTableStats(tid);
      if (ts != nullptr && ts->row_count == 120u) {
        analyzed = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    ASSERT_TRUE(analyzed) << "Background AUTO-ANALYZE did not run within 2.5s";

    // `pg_class.reltuples` reflects the auto-analyzed row count.
    auto reltuples = ExecOk(*sess,
                            "SELECT reltuples::int FROM pg_catalog.pg_class "
                            "WHERE relname = 'events'");
    ASSERT_EQ(reltuples.rows.size(), 1u);
    EXPECT_EQ(reltuples.rows[0][0].GetInt4(), 120);

    // Re-executing the prepared statement detects the bumped catalog stats
    // version and invalidates/rebuilds the cached generic plan cleanly.
    ASSERT_TRUE(sess->BindText("", "q_events", {"cold_105"}).ok());
    auto exec_after = sess->ExecutePortal("", /*max_rows=*/0);
    ASSERT_TRUE(exec_after.ok()) << exec_after.status().message();
    ASSERT_EQ(exec_after.value().rows.size(), 1u);
    EXPECT_EQ(exec_after.value().rows[0][0].GetInt4(), 105);

    auto stats_after = sess->GetPreparedStatementStats("q_events");
    ASSERT_TRUE(stats_after.has_value());
    EXPECT_GE(stats_after->cache_invalidations, 1u);

    sess.reset();
    // `~Database()` MUST join the background auto-analyze thread promptly.
  }

  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace rocksql
