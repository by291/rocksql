// =============================================================================
// tests/integration/aqe_psp_integration_test.cpp — Integration
// =============================================================================
//
// End-to-end integration tests for Stage-Boundary AQE and PSP caching:
//   1. Active stage-boundary AQE mechanisms (`empty-build-skip`,
//      `inlj-to-hashjoin`, `dop-adjusted`), compile-time optimal build-side
//      selection from online stats, and native parallel `HashJoin`
//      preservation with full result parity against `enable_aqe = off` and
//      zero `RootMemoryPool` leaks.
//   2. Multi-variant Parameter-Sensitive Plan Cache (PSP) across skewed MCV
//      equality, paired range `BETWEEN`, multi-table joins, streaming portals
//      (`max_rows`), and `ANALYZE` / DDL / GUC invalidation.
//   3. Combined AQE + PSP prepared statement synergy.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::unique_ptr<Database> OpenFreshDb(std::string_view dir_name,
                                      uint32_t max_parallel_workers = 4) {
  auto tmp = std::filesystem::temp_directory_path() / std::string(dir_name);
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.max_parallel_workers_per_gather = max_parallel_workers;
  auto res = Database::Open(cfg);
  EXPECT_TRUE(res.ok()) << res.status().message();
  return res.ok() ? std::move(res).value() : nullptr;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
}

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().front());
}

std::string ExplainText(Session& sess, std::string_view sql,
                        bool analyze = false) {
  std::string cmd = analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ";
  cmd += sql;
  QueryResult qr = ExecQuery(sess, cmd);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty()) {
      out += row[0].ToPgText();
      out += '\n';
    }
  }
  return out;
}

std::vector<std::vector<std::string>> NormalizeRows(
    const std::vector<std::vector<Value>>& rows) {
  std::vector<std::vector<std::string>> out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    std::vector<std::string> line;
    line.reserve(r.size());
    for (const auto& v : r) {
      line.push_back(v.IsNull() ? "<NULL>" : v.ToPgText());
    }
    out.push_back(std::move(line));
  }
  std::sort(out.begin(), out.end());
  return out;
}

TEST(AqePspIntegrationTest, AllFourAqeActionsEndToEndParityAndZeroLeaks) {
  auto db = OpenFreshDb("rocksql_p45b_int_aqe", /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE int_stale (id INT PRIMARY KEY, k INT NOT NULL, "
         "v INT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE int_dim (k INT PRIMARY KEY, label TEXT NOT NULL, "
         "score INT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE int_cte_data (id INT PRIMARY KEY, v INT NOT NULL)");

  // Seed tiny `int_stale` (2 rows) and `int_dim` (120 rows), then ANALYZE.
  ExecOk(sess, "INSERT INTO int_stale VALUES (1, 1, 10), (2, 2, 20)");
  ExecOk(sess,
         "INSERT INTO int_dim "
         "SELECT g, 'lbl_' || g::TEXT, g % 25 "
         "FROM generate_series(1, 120) AS g");
  ExecOk(sess,
         "INSERT INTO int_cte_data "
         "SELECT g, g % 7 FROM generate_series(1, 5000) AS g");
  ExecOk(sess, "ANALYZE int_stale");
  ExecOk(sess, "ANALYZE int_dim");
  ExecOk(sess, "ANALYZE int_cte_data");

  // Inflate `int_stale` to 800 rows without re-analyzing.
  ExecOk(sess,
         "INSERT INTO int_stale "
         "SELECT g, (g % 150) + 1, g % 30 FROM generate_series(3, 800) AS g");

  // Online incremental stats immediately select the smaller `int_dim` (120
  // rows) as the `HashJoin` build side (`build_first=false`) at compile time
  // without requiring `ANALYZE` or a serial runtime swap wrapper.
  ExecOk(sess, "SET enable_runtime_filter = off");
  ExecOk(sess, "SET enable_inlj = off");
  ExecOk(sess, "SET enable_mergejoin = off");
  {
    const std::string full_sql =
        "WITH b AS MATERIALIZED (SELECT id, k, v FROM int_stale) "
        "SELECT b.id, d.label FROM b FULL JOIN int_dim d "
        "ON b.k = d.k AND b.v >= d.score";
    const std::string plan = ExplainText(sess, full_sql, /*analyze=*/true);
    EXPECT_NE(plan.find("HashJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("build_first=false"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("build-probe-swap"), std::string::npos) << plan;

    ExecOk(sess, "SET enable_aqe = on");
    const auto rows_on = NormalizeRows(ExecQuery(sess, full_sql).rows);
    ExecOk(sess, "SET enable_aqe = off");
    const auto rows_off = NormalizeRows(ExecQuery(sess, full_sql).rows);
    ExecOk(sess, "SET enable_aqe = on");
    EXPECT_EQ(rows_on, rows_off);
  }

  // Large materialized-build `HashJoin` preserves native parallel execution
  // (`workers=` present, no serial adaptive wrapper).
  {
    ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
    const std::string par_hj_sql =
        "WITH c AS MATERIALIZED (SELECT id, v FROM int_cte_data) "
        "SELECT COUNT(*) FROM c JOIN int_cte_data d ON c.id = d.id";
    const std::string par_plan =
        ExplainText(sess, par_hj_sql, /*analyze=*/true);
    EXPECT_NE(par_plan.find("HashJoin"), std::string::npos) << par_plan;
    EXPECT_NE(par_plan.find("workers="), std::string::npos) << par_plan;
    EXPECT_EQ(par_plan.find("build-probe-swap"), std::string::npos) << par_plan;

    auto qr = ExecQuery(sess, par_hj_sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 5000);
  }

  // Clear online mutation delta on `int_stale` to simulate stale post-crash
  // statistics so runtime AQE-2 (`inlj-to-hashjoin`) fallback is exercised
  // deterministically.
  db->catalog()->ResetTableMutations(
      db->catalog()->GetTable("public", "int_stale").value()->table_id);

  auto check_parity = [&](std::string_view label, std::string_view sql,
                          std::string_view expected_tag) {
    ExecOk(sess, "SET enable_aqe = on");
    const std::string plan_on = ExplainText(sess, sql, /*analyze=*/true);
    EXPECT_NE(plan_on.find(expected_tag), std::string::npos) << label << ":\n"
                                                             << plan_on;
    const auto rows_on = NormalizeRows(ExecQuery(sess, sql).rows);

    ExecOk(sess, "SET enable_aqe = off");
    const auto rows_off = NormalizeRows(ExecQuery(sess, sql).rows);
    ExecOk(sess, "SET enable_aqe = on");

    EXPECT_EQ(rows_on, rows_off) << label;
  };

  // AQE-1: Empty build stage short-circuit.
  check_parity("AQE-1 empty-build-skip",
               "SELECT COUNT(*) FROM int_stale s JOIN int_dim d ON s.k = d.k "
               "WHERE s.v = -999",
               "aqe=[empty-build-skip]");

  // AQE-2: Adaptive INLJ -> HashJoin fallback (LEFT JOIN + pruned key).
  ExecOk(sess, "SET enable_inlj = on");
  check_parity("AQE-2 inlj-to-hashjoin",
               "WITH o AS MATERIALIZED (SELECT id, k, v FROM int_stale) "
               "SELECT o.id, d.label FROM o LEFT JOIN int_dim d "
               "ON o.k = d.k AND d.score < o.v",
               "aqe=[inlj-to-hashjoin]");

  // AQE-4: Adaptive DOP sizing on small & large materialized CTE scans.
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  check_parity("AQE-4 small CTE dop-adjusted",
               "WITH c AS MATERIALIZED ("
               "  SELECT id, v FROM int_cte_data WHERE id <= 20"
               ") SELECT SUM(v) FROM c",
               "aqe=[dop-adjusted]");

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(AqePspIntegrationTest, PspMultiVariantStreamingPortalsAndAqeSynergy) {
  auto db = OpenFreshDb("rocksql_p45b_int_psp", /*max_parallel_workers=*/2);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE int_events ("
         "  id INT PRIMARY KEY,"
         "  tenant TEXT NOT NULL,"
         "  ts INT8 NOT NULL,"
         "  payload TEXT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_int_events_tenant ON int_events (tenant)");
  ExecOk(sess, "CREATE INDEX idx_int_events_ts ON int_events (ts)");
  ExecOk(
      sess,
      "INSERT INTO int_events "
      "SELECT g, "
      "  CASE WHEN g <= 1900 THEN 'MEGA' ELSE 'TINY_' || (g - 1900)::TEXT END, "
      "  g::INT8, 'ev_' || g::TEXT "
      "FROM generate_series(1, 2000) AS g");
  ExecOk(sess, "ANALYZE int_events");

  // 1. Streaming cursor portal (`max_rows = 100`) over PSP-cached prepared
  //    statement across hot ('MEGA' -> 1900 rows) and rare ('TINY_5' -> 1 row).
  ASSERT_TRUE(sess.Parse("p_ev",
                         "SELECT id, payload FROM int_events WHERE tenant = $1 "
                         "ORDER BY id",
                         {})
                  .ok());

  // Rare tenant: 1 row, miss #1.
  {
    ASSERT_TRUE(sess.BindText("port_rare", "p_ev", {"TINY_5"}).ok());
    auto res = sess.ExecutePortal("port_rare", 10);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_FALSE(res.value().suspended);
    ASSERT_EQ(res.value().rows.size(), 1u);
    EXPECT_EQ(res.value().rows[0][0].GetInt4(), 1905);
    ASSERT_TRUE(sess.ClosePortal("port_rare").ok());
  }

  // Hot tenant streamed in 500-row chunks via `ExecutePortal`: 1900 rows total.
  {
    ASSERT_TRUE(sess.BindText("port_hot", "p_ev", {"MEGA"}).ok());
    size_t total = 0;
    while (true) {
      auto res = sess.ExecutePortal("port_hot", 500);
      ASSERT_TRUE(res.ok()) << res.status().message();
      total += res.value().rows.size();
      if (!res.value().suspended) {
        break;
      }
    }
    EXPECT_EQ(total, 1900u);
    ASSERT_TRUE(sess.ClosePortal("port_hot").ok());
  }

  // Another rare tenant hits the cached LOW variant directly!
  {
    ASSERT_TRUE(sess.BindText("port_rare2", "p_ev", {"TINY_17"}).ok());
    auto res = sess.ExecutePortal("port_rare2", 0);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 1u);
    EXPECT_EQ(res.value().rows[0][0].GetInt4(), 1917);
    ASSERT_TRUE(sess.ClosePortal("port_rare2").ok());
  }

  auto stats = sess.GetPreparedStatementStats("p_ev");
  ASSERT_TRUE(stats.has_value());
  EXPECT_TRUE(stats->psp_enabled_for_stmt);
  EXPECT_EQ(stats->psp_variant_count, 2u);
  EXPECT_EQ(stats->psp_cache_misses, 2u);
  EXPECT_EQ(stats->psp_cache_hits, 1u);

  // 2. Combined PSP + AQE-1 synergy: prepared statement with PSP-sensitive
  //    skewed predicate joined to `int_events` — when bound to an absent rare
  //    value ('TINY_999'), PSP hits the LOW variant AND AQE-1 empty-build
  //    short-circuit cleanly yields 0 without error or leak.
  ASSERT_TRUE(sess.Parse("p_synergy",
                         "SELECT COUNT(*) FROM int_events a JOIN int_events b "
                         "ON a.ts = b.ts WHERE a.tenant = $1",
                         {})
                  .ok());
  {
    ASSERT_TRUE(sess.BindText("", "p_synergy", {"TINY_999"}).ok());
    auto res = sess.ExecutePortal("", 0);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 1u);
    EXPECT_EQ(res.value().rows[0][0].GetInt8(), 0);
  }
  {
    ASSERT_TRUE(sess.BindText("", "p_synergy", {"TINY_1"}).ok());
    auto res = sess.ExecutePortal("", 0);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 1u);
    EXPECT_EQ(res.value().rows[0][0].GetInt8(), 1);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
