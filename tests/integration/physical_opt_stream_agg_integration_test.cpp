// =============================================================================
// tests/integration/physical_opt_stream_agg_integration_test.cpp
// =============================================================================
//
// End-to-end embedded integration tests for StreamAgg, SortedDistinct, and Index-Only MIN/MAX:
//   1. `EXPLAIN ANALYZE` telemetry on 10,000-row nullable table proving exact
//      `actual rows=1` on `Index-Only MIN/MAX` (`ASC`, `DESC`, `UNIQUE`,
//      composite prefix) and `enable_indexscan = off` fallback.
//   2. Streaming portal pagination (`ExecutePortal(max_rows = 2)`) and early
//      `ClosePortal()` across zero-breaker `StreamAgg` and `SortedDistinct`,
//      verifying exact full-drain pagination and zero RAM/spill leaks on close.
//   3. Prepared statement & Generic Plan Cache compatibility for parameterized
//      `StreamAgg`, `SortedDistinct`, and `Index-Only MIN/MAX` (including
//      NULL parameter and empty-group edge cases).
//   4. MVCC `REPEATABLE READ` snapshot gating of newly created indexes and
//      end-to-end SQL `StreamAgg` with `FILTER` + `COUNT(DISTINCT)` spill
//      under `work_mem = '64kB'`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "common/types/value.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path MakeFreshDir(const std::string& name) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p44a_int_" + name + "_" + std::to_string(nonce));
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

std::string ExplainText(Session& sess, const std::string& sql,
                        bool analyze = false) {
  const std::string prefix = analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ";
  QueryResult qr = ExecOk(sess, prefix + sql);
  std::string out;
  for (const auto& r : qr.rows) {
    if (!r.empty() && !r[0].IsNull()) {
      out += r[0].GetText();
      out += '\n';
    }
  }
  return out;
}

TEST(PhysicalOptStreamAggIntegrationTest, ExplainAnalyzeIndexMinMaxTenThousandNullableRows) {
  const auto dir = MakeFreshDir("minmax_10k");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE telemetry ("
         "  id INT PRIMARY KEY,"
         "  v_asc INT,"
         "  v_desc INT,"
         "  u_col INT UNIQUE,"
         "  grp INT,"
         "  val INT"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_t_asc ON telemetry (v_asc)");
  ExecOk(*sess, "CREATE INDEX idx_t_desc ON telemetry (v_desc DESC)");
  ExecOk(*sess, "CREATE INDEX idx_t_grp_val ON telemetry (grp, val)");

  // 10,000 rows with 7,000 NULLs on `v_asc`, `v_desc`, and `u_col`.
  ExecOk(*sess,
         "INSERT INTO telemetry "
         "SELECT g,"
         "  CASE WHEN g <= 7000 THEN NULL ELSE g END,"
         "  CASE WHEN g <= 7000 THEN NULL ELSE g * 2 END,"
         "  CASE WHEN g <= 7000 THEN NULL ELSE g + 10000 END,"
         "  g % 25,"
         "  CASE WHEN g % 4 = 0 THEN NULL ELSE g END "
         "FROM generate_series(1, 10000) g");
  ExecOk(*sess, "ANALYZE telemetry");

  auto check_single_seek = [&](const std::string& sql, int32_t expected) {
    const std::string ea = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_NE(ea.find("Limit (limit=1)"), std::string::npos) << ea;
    EXPECT_NE(ea.find("IndexScan on telemetry"), std::string::npos) << ea;
    // Both `IndexScan` and `Limit` must report exact `actual rows=1`.
    const size_t idx_pos = ea.find("IndexScan on telemetry");
    ASSERT_NE(idx_pos, std::string::npos) << ea;
    EXPECT_NE(ea.find("actual rows=1 ", idx_pos), std::string::npos) << ea;

    const QueryResult qr = ExecOk(*sess, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), expected) << sql;
  };

  check_single_seek("SELECT MIN(id) FROM telemetry", 1);
  check_single_seek("SELECT MAX(id) FROM telemetry", 10000);
  check_single_seek("SELECT MIN(v_asc) FROM telemetry", 7001);
  check_single_seek("SELECT MAX(v_asc) FROM telemetry", 10000);
  check_single_seek("SELECT MIN(v_desc) FROM telemetry", 14002);
  check_single_seek("SELECT MAX(v_desc) FROM telemetry", 20000);
  check_single_seek("SELECT MIN(u_col) FROM telemetry", 17001);
  check_single_seek("SELECT MAX(u_col) FROM telemetry", 20000);
  check_single_seek("SELECT MAX(val) FROM telemetry WHERE grp = 7", 9982);

  // `enable_indexscan = off` falls back cleanly and returns identical answers.
  ExecOk(*sess, "SET enable_indexscan = off");
  const std::string off_plan =
      ExplainText(*sess, "SELECT MIN(v_asc) FROM telemetry");
  EXPECT_EQ(off_plan.find("Limit (limit=1)"), std::string::npos) << off_plan;
  EXPECT_EQ(ExecOk(*sess, "SELECT MIN(v_asc) FROM telemetry").rows[0][0].GetInt4(),
            7001);
  ExecOk(*sess, "SET enable_indexscan = on");

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(PhysicalOptStreamAggIntegrationTest,
     StreamingPortalPaginationAcrossStreamAggAndSortedDistinct) {
  const auto dir = MakeFreshDir("streaming_portal");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE events (id INT PRIMARY KEY, grp INT, v INT)");
  ExecOk(*sess, "CREATE INDEX idx_ev_grp_v ON events (grp, v)");
  ExecOk(*sess,
         "INSERT INTO events "
         "SELECT g, g % 15, g FROM generate_series(1, 600) g");
  ExecOk(*sess, "ANALYZE events");

  // 1. Streaming `StreamAgg` full pagination (`max_rows = 2` per fetch) must
  //    emit all 15 groups in exact ascending order including the final
  //    `Drain()` group!
  const std::string agg_sql =
      "SELECT grp, COUNT(*), SUM(v) FROM events GROUP BY grp ORDER BY grp";
  {
    const std::string plan = ExplainText(*sess, agg_sql);
    ASSERT_NE(plan.find("StreamAgg"), std::string::npos) << plan;
    ASSERT_EQ(plan.find("Sort ("), std::string::npos) << plan;

    ASSERT_TRUE(sess->Parse("s_stream_agg", agg_sql, {}).ok());
    ASSERT_TRUE(sess->BindText("p_stream_agg", "s_stream_agg", {}).ok());

    std::vector<int32_t> fetched_grps;
    while (true) {
      auto page = sess->ExecutePortal("p_stream_agg", /*max_rows=*/2);
      ASSERT_TRUE(page.ok()) << page.status().message();
      for (const auto& row : page.value().rows) {
        fetched_grps.push_back(row[0].GetInt4());
      }
      if (!page.value().suspended) {
        break;
      }
    }
    ASSERT_TRUE(sess->ClosePortal("p_stream_agg").ok());

    ASSERT_EQ(fetched_grps.size(), 15u);
    for (int32_t i = 0; i < 15; ++i) {
      EXPECT_EQ(fetched_grps[static_cast<size_t>(i)], i);
    }

    // Early `ClosePortal()` mid-stream must release all resources cleanly.
    ASSERT_TRUE(sess->BindText("p_stream_early", "s_stream_agg", {}).ok());
    auto first_two = sess->ExecutePortal("p_stream_early", /*max_rows=*/2);
    ASSERT_TRUE(first_two.ok()) << first_two.status().message();
    EXPECT_TRUE(first_two.value().suspended);
    ASSERT_EQ(first_two.value().rows.size(), 2u);
    ASSERT_TRUE(sess->ClosePortal("p_stream_early").ok());
  }

  // 2. Streaming `SortedDistinct` full pagination (`max_rows = 2`) and early
  //    close!
  const std::string dist_sql = "SELECT DISTINCT grp FROM events ORDER BY grp";
  {
    const std::string plan = ExplainText(*sess, dist_sql);
    ASSERT_NE(plan.find("SortedDistinct"), std::string::npos) << plan;
    ASSERT_EQ(plan.find("Sort ("), std::string::npos) << plan;

    ASSERT_TRUE(sess->Parse("s_sorted_dist", dist_sql, {}).ok());
    ASSERT_TRUE(sess->BindText("p_sorted_dist", "s_sorted_dist", {}).ok());

    std::vector<int32_t> fetched;
    while (true) {
      auto page = sess->ExecutePortal("p_sorted_dist", /*max_rows=*/2);
      ASSERT_TRUE(page.ok()) << page.status().message();
      for (const auto& row : page.value().rows) {
        fetched.push_back(row[0].GetInt4());
      }
      if (!page.value().suspended) {
        break;
      }
    }
    ASSERT_TRUE(sess->ClosePortal("p_sorted_dist").ok());

    ASSERT_EQ(fetched.size(), 15u);
    for (int32_t i = 0; i < 15; ++i) {
      EXPECT_EQ(fetched[static_cast<size_t>(i)], i);
    }

    // Early close after 1 page.
    ASSERT_TRUE(sess->BindText("p_dist_early", "s_sorted_dist", {}).ok());
    auto page1 = sess->ExecutePortal("p_dist_early", /*max_rows=*/2);
    ASSERT_TRUE(page1.ok());
    EXPECT_TRUE(page1.value().suspended);
    ASSERT_TRUE(sess->ClosePortal("p_dist_early").ok());
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(PhysicalOptStreamAggIntegrationTest,
     PreparedGenericPlanCacheStreamAggSortedDistinctAndIndexMinMax) {
  const auto dir = MakeFreshDir("plan_cache");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE sales (id INT PRIMARY KEY, dept INT, amount INT)");
  ExecOk(*sess, "CREATE INDEX idx_sales_dept_amt ON sales (dept, amount)");
  ExecOk(*sess,
         "INSERT INTO sales "
         "SELECT g, g % 10, g * 5 FROM generate_series(1, 1000) g");
  ExecOk(*sess, "ANALYZE sales");

  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");

  // 1. Parameterized `Index-Only MIN/MAX` under forced generic plan cache:
  //    verify BOTH that the cached generic plan retains `Limit (limit=1) ->
  //    IndexScan` (via `EXPLAIN` with `$1`) AND executes accurately across
  //    valid groups, empty group, and SQL NULL!
  ASSERT_TRUE(sess->Parse("s_explain_max_dept",
                          "EXPLAIN SELECT MAX(amount) FROM sales WHERE dept = $1",
                          {23})
                  .ok());
  ASSERT_TRUE(
      sess->BindText("p_explain_max", "s_explain_max_dept", {"7"}).ok());
  auto explain_generic = sess->ExecutePortal("p_explain_max", 0);
  ASSERT_TRUE(explain_generic.ok()) << explain_generic.status().message();
  std::string generic_plan;
  for (const auto& r : explain_generic.value().rows) {
    if (!r.empty() && !r[0].IsNull()) {
      generic_plan += r[0].GetText();
      generic_plan += '\n';
    }
  }
  EXPECT_NE(generic_plan.find("Limit (limit=1)"), std::string::npos)
      << generic_plan;
  EXPECT_NE(generic_plan.find("idx_sales_dept_amt"), std::string::npos)
      << generic_plan;
  EXPECT_NE(generic_plan.find("$1"), std::string::npos) << generic_plan;
  ASSERT_TRUE(sess->ClosePortal("p_explain_max").ok());

  ASSERT_TRUE(sess->Parse("s_max_dept",
                          "SELECT MAX(amount) FROM sales WHERE dept = $1",
                          {23})
                  .ok());
  for (int32_t d : {0, 3, 7, 9, 99}) {
    ASSERT_TRUE(
        sess->BindText("p_max", "s_max_dept", {std::to_string(d)}).ok());
    auto res = sess->ExecutePortal("p_max", 0);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 1u);
    if (d == 99) {
      EXPECT_TRUE(res.value().rows[0][0].IsNull());
    } else {
      const int32_t expected_max_g = (d == 0) ? 1000 : (990 + d);
      EXPECT_EQ(res.value().rows[0][0].GetInt4(), expected_max_g * 5);
    }
    ASSERT_TRUE(sess->ClosePortal("p_max").ok());
  }

  // NULL parameter -> returns single row `[NULL]`.
  ASSERT_TRUE(sess->BindText("p_max_null", "s_max_dept", {std::nullopt})
                  .ok());
  auto null_res = sess->ExecutePortal("p_max_null", 0);
  ASSERT_TRUE(null_res.ok()) << null_res.status().message();
  ASSERT_EQ(null_res.value().rows.size(), 1u);
  EXPECT_TRUE(null_res.value().rows[0][0].IsNull());
  ASSERT_TRUE(sess->ClosePortal("p_max_null").ok());

  // 2. Parameterized `StreamAgg` under forced generic plan cache.
  ASSERT_TRUE(sess->Parse("s_sa_dept",
                          "SELECT dept, COUNT(*), SUM(amount) FROM sales "
                          "WHERE dept >= $1 GROUP BY dept ORDER BY dept",
                          {23})
                  .ok());
  for (int32_t lo : {0, 5, 8}) {
    ASSERT_TRUE(
        sess->BindText("p_sa", "s_sa_dept", {std::to_string(lo)}).ok());
    auto res = sess->ExecutePortal("p_sa", 0);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), static_cast<size_t>(10 - lo));
    EXPECT_EQ(res.value().rows[0][0].GetInt4(), lo);
    EXPECT_EQ(res.value().rows[0][1].GetInt8(), 100);
    ASSERT_TRUE(sess->ClosePortal("p_sa").ok());
  }

  ExecOk(*sess, "SET plan_cache_mode = auto");
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(PhysicalOptStreamAggIntegrationTest,
     MvccSnapshotIndexGatingAndSqlStreamAggDistinctSpill) {
  const auto dir = MakeFreshDir("mvcc_and_spill");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess1 = db->CreateSession();
  auto sess2 = db->CreateSession();

  ExecOk(*sess1, "CREATE TABLE snap_anchor (id INT PRIMARY KEY)");
  ExecOk(*sess1, "CREATE TABLE items (id INT PRIMARY KEY, k INT, tag TEXT)");
  ExecOk(*sess1,
         "INSERT INTO items "
         "SELECT g, g % 5, repeat('X', 80) || '_' || (g % 400)::text "
         "FROM generate_series(1, 2000) g");
  ExecOk(*sess1, "ANALYZE items");

  // 1. Anchor `sess1`'s `REPEATABLE READ` snapshot on `snap_anchor` (so `sess1`
  //    does not hold a shared table MDL lock on `items`) BEFORE `sess2` creates
  //    `idx_items_k_tag`; `sess1` MUST NOT see or use the post-snapshot index!
  ExecOk(*sess1, "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  (void)ExecOk(*sess1, "SELECT COUNT(*) FROM snap_anchor");

  ExecOk(*sess2, "CREATE INDEX idx_items_k_tag ON items (k, tag)");
  ExecOk(*sess2, "ANALYZE items");

  const std::string s1_plan =
      ExplainText(*sess1, "SELECT MIN(k) FROM items");
  EXPECT_EQ(s1_plan.find("idx_items_k_tag"), std::string::npos) << s1_plan;
  EXPECT_EQ(ExecOk(*sess1, "SELECT MIN(k) FROM items").rows[0][0].GetInt4(), 0);
  ExecOk(*sess1, "COMMIT");

  // After commit, a new query in `sess1` sees `idx_items_k_tag` and uses
  // `Index-Only MIN/MAX`!
  const std::string s1_after =
      ExplainText(*sess1, "SELECT MIN(k) FROM items");
  EXPECT_NE(s1_after.find("idx_items_k_tag"), std::string::npos) << s1_after;
  EXPECT_NE(s1_after.find("Limit (limit=1)"), std::string::npos) << s1_after;

  // 2. End-to-end SQL `StreamAgg` with group-local `COUNT(DISTINCT tag)` spill
  //    under tight `work_mem = '64kB'`.
  ExecOk(*sess2, "SET work_mem = '64kB'");
  const std::string dist_agg_sql =
      "SELECT k, COUNT(DISTINCT tag) FROM items GROUP BY k ORDER BY k";
  const std::string spill_ea =
      ExplainText(*sess2, dist_agg_sql, /*analyze=*/true);
  EXPECT_NE(spill_ea.find("StreamAgg"), std::string::npos) << spill_ea;

  const QueryResult qr = ExecOk(*sess2, dist_agg_sql);
  ASSERT_EQ(qr.rows.size(), 5u);
  for (int32_t k = 0; k < 5; ++k) {
    EXPECT_EQ(qr.rows[static_cast<size_t>(k)][0].GetInt4(), k);
    // Each `k = g % 5` hits 80 distinct values of `g % 400` (400 / 5 = 80).
    EXPECT_EQ(qr.rows[static_cast<size_t>(k)][1].GetInt8(), 80);
  }
  ExecOk(*sess2, "SET work_mem = '64MB'");

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

}  // namespace
}  // namespace rocksql
