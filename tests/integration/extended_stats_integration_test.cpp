// =============================================================================
// tests/integration/extended_stats_integration_test.cpp
// =============================================================================
//
// End-to-end integration tests for Phase 4.3a (Extended Multi-Column
// Statistics):
//   1. `EndToEndPlanShiftJoinBuildFlipAndGroupBy`:
//      Correlated filter on `t_big (city, province)` joined with `t_mid`:
//      before `CREATE STATISTICS` (with independent multiplication), the
//      correlated filter under-estimates `t_big` below `t_mid` and picks the
//      wrong `HashJoin` build side; after `CREATE STATISTICS` + `ANALYZE`,
//      `EXPLAIN` row cardinality jumps accurately and flips the `HashJoin`
//      build side, while `GROUP BY city, province` drops to exact `ndistinct`.
//   2. `PgStatisticExtAndPgStatsExtIntrospectionAndRyow`:
//      Verifies SQL introspection of `pg_catalog.pg_statistic_ext` and
//      `pg_catalog.pg_stats_ext` before `ANALYZE`, after `ANALYZE`, and RYOW
//      inside uncommitted transactions / savepoints / rollbacks.
//   3. `AutoAnalyzeRefreshesExtendedStatsAndInvalidatesPlanCache`:
//      Verifies `Database::RunAutoAnalyzeOnce` automatically populates
//      `ExtendedStatData` after bulk inserts, and verifies Prepared Generic
//      Plan Cache invalidation on `CREATE STATISTICS`, `ANALYZE`,
//      `DROP STATISTICS`, `SET enable_extended_stats = off`, and
//      `SET enable_exponential_backoff = off`.
//   4. `ConcurrentMdlStressNoDeadlockAndCleanSerialization`:
//      Multi-threaded stress running concurrent `CREATE STATISTICS` (named and
//      anonymous), `DROP STATISTICS IF EXISTS`, `ANALYZE`, and `SELECT` /
//      `EXPLAIN` across independent sessions with zero deadlocks or crashes.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path MakeFreshDir(const std::string& name) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p43a_it_" + name + "_" + std::to_string(nonce));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  return dir;
}

QueryResult ExecOk(Session& sess, const std::string& sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainText(Session& sess, const std::string& sql) {
  auto res = ExecOk(sess, "EXPLAIN " + sql);
  std::string out;
  for (const auto& r : res.rows) {
    if (!r.empty() && !r[0].IsNull()) {
      out += r[0].GetText() + "\n";
    }
  }
  return out;
}

double ExtractOperatorRows(const std::string& explain,
                           const std::string& op_name) {
  std::regex re(op_name + R"([^\n]*rows=([0-9]+(?:\.[0-9]+)?))");
  std::smatch m;
  if (std::regex_search(explain, m, re)) {
    return std::stod(m[1].str());
  }
  ADD_FAILURE() << "Operator '" << op_name << "' not found in EXPLAIN:\n"
                << explain;
  return -1.0;
}

// Extracts the table name of the first (build-side) child under `HashJoin` in
// `EXPLAIN` output. In RockSQL's `EXPLAIN`, `HashJoin` prints its build child
// before its probe child.
std::string FirstSeqScanTableInExplain(const std::string& explain) {
  std::regex re(R"(SeqScan\s+on\s+([a-zA-Z0-9_]+))");
  std::smatch m;
  if (std::regex_search(explain, m, re)) {
    return m[1].str();
  }
  return "";
}

PortalExecuteResult RunPrepared(
    Session& sess, const std::string& stmt_name,
    const std::vector<std::optional<std::string>>& params = {},
    const std::string& portal_name = "") {
  Status bind_st = sess.BindText(portal_name, stmt_name, params);
  EXPECT_TRUE(bind_st.ok()) << "Bind failed for " << stmt_name << ": "
                            << bind_st.message();
  if (!bind_st.ok()) {
    return PortalExecuteResult{};
  }

  auto exec_res = sess.ExecutePortal(portal_name, /*max_rows=*/0);
  EXPECT_TRUE(exec_res.ok()) << "ExecutePortal failed for " << stmt_name << ": "
                             << exec_res.status().message();
  if (!exec_res.ok()) {
    return PortalExecuteResult{};
  }
  return std::move(exec_res).value();
}

// =============================================================================
// 1. End-to-End Plan Shift: Join Build Flip & GROUP BY Cardinality
// =============================================================================

TEST(ExtendedStatsIntegrationTest, EndToEndPlanShiftJoinBuildFlipAndGroupBy) {
  const auto dir = MakeFreshDir("plan_shift");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // `t_big`: 1,000 rows where 400 rows are ('Shanghai', 'Shanghai') and 600
  // rows span 20 correlated ('City_i', 'Prov_i') pairs (exact joint ndistinct
  // = 21, while ndv(city) * ndv(province) = 441).
  ExecOk(*sess,
         "CREATE TABLE t_big ("
         "  id INT PRIMARY KEY,"
         "  city TEXT NOT NULL,"
         "  province TEXT NOT NULL,"
         "  k INT NOT NULL"
         ")");
  ExecOk(*sess,
         "INSERT INTO t_big "
         "SELECT g, "
         "       CASE WHEN g <= 400 THEN 'Shanghai' "
         "            ELSE 'City_' || ((g % 20) + 1)::TEXT END, "
         "       CASE WHEN g <= 400 THEN 'Shanghai' "
         "            ELSE 'Prov_' || ((g % 20) + 1)::TEXT END, "
         "       g % 50 "
         "FROM generate_series(1, 1000) AS g");

  // `t_mid`: 250 rows (strictly between 160 independent estimate and 400 true
  // correlated row count).
  ExecOk(*sess, "CREATE TABLE t_mid (id INT PRIMARY KEY, k INT NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO t_mid SELECT g, g % 50 FROM generate_series(1, 250) AS g");

  ExecOk(*sess, "ANALYZE t_big");
  ExecOk(*sess, "ANALYZE t_mid");

  const std::string join_sql =
      "SELECT COUNT(*) FROM t_big b JOIN t_mid m ON b.k = m.k "
      "WHERE b.city = 'Shanghai' AND b.province = 'Shanghai'";

  const std::string gb_sql =
      "SELECT city, province, COUNT(*) FROM t_big GROUP BY city, province";

  // Baseline WITHOUT extended stats and with exponential backoff disabled:
  // independent selectivity estimates `t_big` filter at `1000 * 0.4 * 0.4 = 160`
  // rows (< `t_mid` = 250), so `HashJoin` builds on `t_big`!
  ExecOk(*sess, "SET enable_exponential_backoff = off");
  const std::string plan_before = ExplainText(*sess, join_sql);
  EXPECT_NE(plan_before.find("HashJoin"), std::string::npos) << plan_before;
  EXPECT_NEAR(ExtractOperatorRows(plan_before, "Filter"), 160.0, 15.0)
      << plan_before;
  EXPECT_EQ(FirstSeqScanTableInExplain(plan_before), "t_big") << plan_before;

  const double expected_join_count =
      static_cast<double>(ExecOk(*sess, join_sql).rows[0][0].GetInt8());
  EXPECT_GT(expected_join_count, 0.0);

  const std::string gb_before = ExplainText(*sess, gb_sql);
  EXPECT_NEAR(ExtractOperatorRows(gb_before, "HashAgg"), 441.0, 20.0)
      << gb_before;

  // Now create extended statistics on `(city, province)` and re-ANALYZE `t_big`.
  ExecOk(*sess, "RESET enable_exponential_backoff");
  ExecOk(*sess,
         "CREATE STATISTICS big_cp_stat (ndistinct, dependencies, mcv) "
         "ON city, province FROM t_big");
  ExecOk(*sess, "ANALYZE t_big");

  // Filter estimate jumps to exact ~400 (> 250), flipping `HashJoin` build
  // side to `t_mid`!
  const std::string plan_after = ExplainText(*sess, join_sql);
  EXPECT_NE(plan_after.find("HashJoin"), std::string::npos) << plan_after;
  EXPECT_NEAR(ExtractOperatorRows(plan_after, "Filter"), 400.0, 20.0)
      << plan_after;
  EXPECT_EQ(FirstSeqScanTableInExplain(plan_after), "t_mid") << plan_after;

  // Exact query result parity across plan shift.
  EXPECT_EQ(static_cast<double>(ExecOk(*sess, join_sql).rows[0][0].GetInt8()),
            expected_join_count);

  // `GROUP BY city, province` drops from 441 to exact 21.
  const std::string gb_after = ExplainText(*sess, gb_sql);
  EXPECT_NEAR(ExtractOperatorRows(gb_after, "HashAgg"), 21.0, 2.0) << gb_after;
}

// =============================================================================
// 2. `pg_statistic_ext` & `pg_stats_ext` SQL Introspection & RYOW
// =============================================================================

TEST(ExtendedStatsIntegrationTest, PgStatisticExtAndPgStatsExtIntrospectionAndRyow) {
  const auto dir = MakeFreshDir("pg_catalog_views");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE orders ("
         "  id INT PRIMARY KEY,"
         "  region TEXT NOT NULL,"
         "  country TEXT NOT NULL"
         ")");
  ExecOk(*sess,
         "INSERT INTO orders "
         "SELECT g, "
         "       CASE WHEN g <= 150 THEN 'APAC' ELSE 'EMEA' END, "
         "       CASE WHEN g <= 150 THEN 'CN' ELSE 'DE' END "
         "FROM generate_series(1, 200) AS g");

  // Create statistics WITHOUT running `ANALYZE` yet:
  // `pg_statistic_ext` has metadata; `pg_stats_ext` has NULL stats payloads.
  ExecOk(*sess,
         "CREATE STATISTICS ord_rc_stat ON region, country FROM orders");

  auto meta_res = ExecOk(
      *sess,
      "SELECT stxname, stxkind FROM pg_catalog.pg_statistic_ext "
      "WHERE stxname = 'ord_rc_stat'");
  ASSERT_EQ(meta_res.rows.size(), 1u);
  EXPECT_EQ(meta_res.rows[0][0].GetText(), "ord_rc_stat");
  EXPECT_NE(meta_res.rows[0][1].GetText().find("d"), std::string::npos);
  EXPECT_NE(meta_res.rows[0][1].GetText().find("f"), std::string::npos);
  EXPECT_NE(meta_res.rows[0][1].GetText().find("m"), std::string::npos);

  auto pre_stats = ExecOk(
      *sess,
      "SELECT statistics_name, attnames, n_distinct, dependencies, "
      "       most_common_vals, most_common_freqs, most_common_base_freqs "
      "FROM pg_catalog.pg_stats_ext WHERE statistics_name = 'ord_rc_stat'");
  ASSERT_EQ(pre_stats.rows.size(), 1u);
  EXPECT_EQ(pre_stats.rows[0][0].GetText(), "ord_rc_stat");
  EXPECT_NE(pre_stats.rows[0][1].GetText().find("region"), std::string::npos);
  EXPECT_NE(pre_stats.rows[0][1].GetText().find("country"), std::string::npos);
  EXPECT_TRUE(pre_stats.rows[0][2].IsNull());
  EXPECT_TRUE(pre_stats.rows[0][3].IsNull());
  EXPECT_TRUE(pre_stats.rows[0][4].IsNull());

  // After `ANALYZE`, all 3 payloads are populated.
  ExecOk(*sess, "ANALYZE orders");
  auto post_stats = ExecOk(
      *sess,
      "SELECT n_distinct, dependencies, most_common_vals, "
      "       most_common_freqs, most_common_base_freqs "
      "FROM pg_catalog.pg_stats_ext WHERE statistics_name = 'ord_rc_stat'");
  ASSERT_EQ(post_stats.rows.size(), 1u);
  EXPECT_FALSE(post_stats.rows[0][0].IsNull());
  EXPECT_FALSE(post_stats.rows[0][1].IsNull());
  EXPECT_FALSE(post_stats.rows[0][2].IsNull());
  EXPECT_FALSE(post_stats.rows[0][3].IsNull());
  EXPECT_FALSE(post_stats.rows[0][4].IsNull());
  EXPECT_NE(post_stats.rows[0][2].GetText().find("APAC"), std::string::npos);

  // Transactional RYOW + Savepoint + Rollback isolation across two sessions.
  auto sess2 = db->CreateSession();
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess,
         "CREATE STATISTICS tmp_stat (ndistinct) ON id, region FROM orders");
  EXPECT_EQ(ExecOk(*sess,
                   "SELECT COUNT(*) FROM pg_catalog.pg_statistic_ext "
                   "WHERE stxname = 'tmp_stat'")
                .rows[0][0]
                .GetInt8(),
            1);
  // Concurrent session MUST NOT see uncommitted `tmp_stat`.
  EXPECT_EQ(ExecOk(*sess2,
                   "SELECT COUNT(*) FROM pg_catalog.pg_statistic_ext "
                   "WHERE stxname = 'tmp_stat'")
                .rows[0][0]
                .GetInt8(),
            0);

  // Uncommitted `DROP STATISTICS` inside same txn hides `ord_rc_stat` for
  // RYOW while `sess2` still sees it; rolling back restores `ord_rc_stat`.
  ExecOk(*sess, "SAVEPOINT sp_drop");
  ExecOk(*sess, "DROP STATISTICS ord_rc_stat");
  EXPECT_EQ(ExecOk(*sess,
                   "SELECT COUNT(*) FROM pg_catalog.pg_stats_ext "
                   "WHERE statistics_name = 'ord_rc_stat'")
                .rows[0][0]
                .GetInt8(),
            0);
  EXPECT_EQ(ExecOk(*sess2,
                   "SELECT COUNT(*) FROM pg_catalog.pg_stats_ext "
                   "WHERE statistics_name = 'ord_rc_stat'")
                .rows[0][0]
                .GetInt8(),
            1);
  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp_drop");
  EXPECT_EQ(ExecOk(*sess,
                   "SELECT COUNT(*) FROM pg_catalog.pg_stats_ext "
                   "WHERE statistics_name = 'ord_rc_stat'")
                .rows[0][0]
                .GetInt8(),
            1);
  ExecOk(*sess, "ROLLBACK");
  EXPECT_EQ(ExecOk(*sess,
                   "SELECT COUNT(*) FROM pg_catalog.pg_statistic_ext "
                   "WHERE stxname = 'tmp_stat'")
                .rows[0][0]
                .GetInt8(),
            0);
}

// =============================================================================
// 3. AUTO-ANALYZE Refresh & Prepared Generic Plan Cache Invalidation
// =============================================================================

TEST(ExtendedStatsIntegrationTest,
     AutoAnalyzeRefreshesExtendedStatsAndInvalidatesPlanCache) {
  const auto dir = MakeFreshDir("auto_analyze_plan_cache");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;  // Drive synchronously via RunAutoAnalyzeOnce
  cfg.auto_analyze_threshold = 50;
  cfg.auto_analyze_scale_factor = 0.2;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE events ("
         "  id INT PRIMARY KEY,"
         "  city TEXT NOT NULL,"
         "  province TEXT NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE STATISTICS ev_cp_stat (ndistinct, dependencies, mcv) "
         "ON city, province FROM events");

  // Bulk insert past `auto_analyze_threshold = 50` WITHOUT manual `ANALYZE`.
  ExecOk(*sess,
         "INSERT INTO events "
         "SELECT g, "
         "       CASE WHEN g <= 60 THEN 'Shanghai' ELSE 'Beijing' END, "
         "       CASE WHEN g <= 60 THEN 'Shanghai' ELSE 'Beijing' END "
         "FROM generate_series(1, 100) AS g");

  auto aa_res = db->RunAutoAnalyzeOnce().value();
  EXPECT_EQ(aa_res.tables_analyzed, 1u);

  // Verify AUTO-ANALYZE populated `ExtendedStatData` & `pg_stats_ext`.
  const uint32_t ev_tid =
      db->catalog()->GetTable("public", "events").value()->table_id;
  auto tbl_stats = db->catalog()->GetTableStats(ev_tid);
  ASSERT_TRUE(tbl_stats.has_value());
  ASSERT_EQ(tbl_stats->extended_stats.size(), 1u);
  EXPECT_FALSE(tbl_stats->extended_stats[0].ndistinct.empty());
  EXPECT_FALSE(tbl_stats->extended_stats[0].dependencies.empty());
  EXPECT_FALSE(tbl_stats->extended_stats[0].mcv.empty());

  auto view_rows = ExecOk(
      *sess,
      "SELECT n_distinct, most_common_vals FROM pg_catalog.pg_stats_ext "
      "WHERE statistics_name = 'ev_cp_stat'");
  ASSERT_EQ(view_rows.rows.size(), 1u);
  EXPECT_FALSE(view_rows.rows[0][0].IsNull());
  EXPECT_FALSE(view_rows.rows[0][1].IsNull());

  // Prepared Generic Plan Cache invalidation across DDL, ANALYZE, and GUCs.
  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  ASSERT_TRUE(
      sess->Parse("q_ev",
                  "SELECT COUNT(*) FROM events "
                  "WHERE city = $1 AND province = $2",
                  {})
          .ok());

  // Initial execution caches Generic Plan (0 invalidations).
  auto r0 = RunPrepared(*sess, "q_ev", {"Shanghai", "Shanghai"});
  ASSERT_EQ(r0.rows.size(), 1u);
  EXPECT_EQ(r0.rows[0][0].GetInt8(), 60);
  auto st = sess->GetPreparedStatementStats("q_ev");
  ASSERT_TRUE(st.has_value());
  EXPECT_TRUE(st->has_cached_generic_plan);
  EXPECT_EQ(st->cache_invalidations, 0u);

  uint64_t expected_invs = 0;

  // (a) `CREATE STATISTICS` bumps `ddl_epoch_` -> invalidates cached plan.
  ExecOk(*sess,
         "CREATE STATISTICS ev_ic_stat (ndistinct) ON id, city FROM events");
  EXPECT_EQ(RunPrepared(*sess, "q_ev", {"Shanghai", "Shanghai"})
                .rows[0][0]
                .GetInt8(),
            60);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_ev")->cache_invalidations,
            ++expected_invs);

  // (b) `ANALYZE events` bumps `stats_versions_[ev_tid]` -> invalidates plan.
  ExecOk(*sess, "ANALYZE events");
  EXPECT_EQ(RunPrepared(*sess, "q_ev", {"Shanghai", "Shanghai"})
                .rows[0][0]
                .GetInt8(),
            60);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_ev")->cache_invalidations,
            ++expected_invs);

  // (c) `DROP STATISTICS` bumps `ddl_epoch_` -> invalidates plan.
  ExecOk(*sess, "DROP STATISTICS ev_ic_stat");
  EXPECT_EQ(RunPrepared(*sess, "q_ev", {"Shanghai", "Shanghai"})
                .rows[0][0]
                .GetInt8(),
            60);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_ev")->cache_invalidations,
            ++expected_invs);

  // (d) `SET enable_extended_stats = off` changes `OptimizerConfig` ->
  //     invalidates cached Generic Plan.
  ExecOk(*sess, "SET enable_extended_stats = off");
  EXPECT_EQ(RunPrepared(*sess, "q_ev", {"Shanghai", "Shanghai"})
                .rows[0][0]
                .GetInt8(),
            60);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_ev")->cache_invalidations,
            ++expected_invs);

  // (e) `SET enable_exponential_backoff = off` changes `OptimizerConfig` ->
  //     invalidates cached Generic Plan.
  ExecOk(*sess, "SET enable_exponential_backoff = off");
  EXPECT_EQ(RunPrepared(*sess, "q_ev", {"Shanghai", "Shanghai"})
                .rows[0][0]
                .GetInt8(),
            60);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_ev")->cache_invalidations,
            ++expected_invs);
}

// =============================================================================
// 4. Concurrent MDL Stress: CREATE/DROP STATISTICS + ANALYZE + SELECT
// =============================================================================

TEST(ExtendedStatsIntegrationTest, ConcurrentMdlStressNoDeadlockAndCleanSerialization) {
  const auto dir = MakeFreshDir("concurrent_mdl");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto setup = db->CreateSession();

  ExecOk(*setup,
         "CREATE TABLE stress_t ("
         "  id INT PRIMARY KEY,"
         "  a INT NOT NULL,"
         "  b INT NOT NULL,"
         "  c INT NOT NULL"
         ")");
  ExecOk(*setup,
         "INSERT INTO stress_t "
         "SELECT g, g % 10, (g % 10) / 2, g % 5 "
         "FROM generate_series(1, 200) AS g");
  ExecOk(*setup, "ANALYZE stress_t");

  constexpr int kIters = 15;
  std::atomic<int> unexpected_errors{0};

  // Thread 1: named `CREATE STATISTICS` / `DROP STATISTICS` cycle.
  std::thread t_named([&]() {
    auto s = db->CreateSession();
    for (int i = 0; i < kIters; ++i) {
      auto r1 = s->Execute(
          "CREATE STATISTICS IF NOT EXISTS s_ab ON a, b FROM stress_t");
      if (!r1.ok()) {
        ++unexpected_errors;
      }
      auto r2 = s->Execute("DROP STATISTICS IF EXISTS s_ab");
      if (!r2.ok()) {
        ++unexpected_errors;
      }
    }
  });

  // Thread 2: anonymous `CREATE STATISTICS` + cleanup cycle exercising closure
  // MDL (`AcquireClosureMdl` + `SynthesizeAnonymousStatName`).
  std::thread t_anon([&]() {
    auto s = db->CreateSession();
    for (int i = 0; i < kIters; ++i) {
      auto r1 = s->Execute("CREATE STATISTICS (ndistinct) ON b, c FROM stress_t");
      if (!r1.ok()) {
        ++unexpected_errors;
      }
      auto q = s->Execute(
          "SELECT stxname FROM pg_catalog.pg_statistic_ext "
          "WHERE stxname LIKE 'stress_t_b_c_stat%'");
      if (q.ok() && !q.value().empty()) {
        for (const auto& row : q.value().back().rows) {
          if (!row.empty() && !row[0].IsNull()) {
            (void)s->Execute("DROP STATISTICS IF EXISTS " + row[0].GetText());
          }
        }
      }
    }
  });

  // Thread 3: concurrent `ANALYZE stress_t`.
  std::thread t_analyze([&]() {
    auto s = db->CreateSession();
    for (int i = 0; i < kIters; ++i) {
      auto r = s->Execute("ANALYZE stress_t");
      if (!r.ok()) {
        ++unexpected_errors;
      }
    }
  });

  // Thread 4: concurrent `SELECT` + `EXPLAIN` + `pg_stats_ext` readers.
  std::thread t_reader([&]() {
    auto s = db->CreateSession();
    for (int i = 0; i < kIters * 2; ++i) {
      auto r1 = s->Execute(
          "SELECT COUNT(*) FROM stress_t WHERE a = 2 AND b = 1");
      if (!r1.ok() || r1.value().back().rows[0][0].GetInt8() != 20) {
        ++unexpected_errors;
      }
      auto r2 = s->Execute(
          "EXPLAIN SELECT a, b, COUNT(*) FROM stress_t GROUP BY a, b");
      if (!r2.ok()) {
        ++unexpected_errors;
      }
      auto r3 = s->Execute("SELECT COUNT(*) FROM pg_catalog.pg_stats_ext");
      if (!r3.ok()) {
        ++unexpected_errors;
      }
    }
  });

  t_named.join();
  t_anon.join();
  t_analyze.join();
  t_reader.join();

  EXPECT_EQ(unexpected_errors.load(), 0);
}

}  // namespace
}  // namespace rocksql
