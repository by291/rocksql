// =============================================================================
// tests/integration/radix_dag_gather_integration_test.cpp — Integration
// =============================================================================
//
// End-to-end embedded SQL integration tests for radix finalize, DAG scheduler, and fair pool:
// Radix-Partitioned Parallel Finalize, Dependency-Driven DAG Pipeline
// Scheduler, Yield-on-Full Bounded Parallel Streaming Gather & Fair Multi-Query
// Pool):
//   1. `RadixParallelFinalizeParityAcrossHashAggHashJoinAndSort`:
//      `workers=1` vs `workers=4` full SQL parity across large `HashAgg`
//      (in-memory > 2048 groups + spilled `work_mem='64KB'`), large `HashJoin`
//      (> 4096 build rows across all 8 join types + Runtime Filters + spilled),
//      large `ORDER BY` (`Sort` in-memory + skewed prefix + spilled + `Window`),
//      and `RootMemoryPool::QueryCurrentBytes() == 0`.
//   2. `DagConcurrentStarJoinSnowflakeUnionAndCtes`:
//      3-dimension star join (`enable_aqe=on`), snowflake RF join, AQE-1
//      `small_empty JOIN HashAgg(big_probe)`, 4-branch `UNION ALL`, and
//      independent + chained materialized CTEs with exact parity & zero leaks.
//   3. `StreamingPortalParallelGatherBackpressureAndSuspendedPortals`:
//      12 concurrently suspended `Session::ExecutePortal(max_rows=50)` portals
//      on a 2-core `CooperativeScheduler` + concurrent parallel session query +
//      early `ClosePortal` + `LEFT JOIN` post-gather `Drain()` + zero leaks.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class ScopedDbDir {
 public:
  explicit ScopedDbDir(std::string_view name) {
    path_ = std::filesystem::temp_directory_path() /
            (std::string(name) + "_" +
             std::to_string(
                 std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ~ScopedDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string str() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

std::unique_ptr<Database> OpenDb(const std::string& dir,
                                 uint32_t max_parallel_workers = 4) {
  DbConfig cfg;
  cfg.data_dir = dir;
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
  return std::move(res.value().back());
}

std::string ExplainText(Session& sess, std::string_view sql) {
  QueryResult qr = ExecQuery(sess, sql);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty() && !row[0].IsNull()) {
      out += row[0].ToPgText();
      out.push_back('\n');
    }
  }
  return out;
}

std::vector<std::string> RowsToText(const std::vector<std::vector<Value>>& rows,
                                    bool sort_rows = false) {
  std::vector<std::string> out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    std::string line;
    for (size_t i = 0; i < r.size(); ++i) {
      if (i > 0) {
        line.push_back('|');
      }
      line += r[i].IsNull() ? "NULL" : r[i].ToPgText();
    }
    out.push_back(std::move(line));
  }
  if (sort_rows) {
    std::sort(out.begin(), out.end());
  }
  return out;
}

void ExpectParallelEqualsSequential(Session& sess, std::string_view sql,
                                    bool ordered = false) {
  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  QueryResult seq = ExecQuery(sess, sql);
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  QueryResult par = ExecQuery(sess, sql);

  EXPECT_EQ(RowsToText(par.rows, !ordered), RowsToText(seq.rows, !ordered))
      << "SQL mismatch between DOP=1 and DOP=4:\n"
      << sql;
}

// =============================================================================
// 1. Radix-Partitioned Parallel Finalize Parity: HashAgg, HashJoin, Sort/Window
// =============================================================================

TEST(RadixDagGatherIntegrationTest,
     RadixParallelFinalizeParityAcrossHashAggHashJoinAndSort) {
  ScopedDbDir dir("rocksql_p54b_int_radix");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);

  Session sess(db.get());
  ExecOk(sess, "SET enable_mergejoin = off");
  ExecOk(sess, "SET enable_nestloop = off");

  // Populate 6,000-row main table (> 4,096 Radix Sort & HashJoin thresholds and
  // > 2,048 distinct groups for HashAgg Radix Finalize) + 5,000-row join table.
  ExecOk(sess,
         "CREATE TABLE r_main ("
         "  id INT PRIMARY KEY,"
         "  grp INT NOT NULL,"
         "  val INT NOT NULL,"
         "  skew_txt TEXT NOT NULL,"
         "  nullable_k INT"
         ")");
  ExecOk(sess,
         "INSERT INTO r_main "
         "SELECT g, g % 3200, (g % 97) - 30, "
         "       CASE WHEN g % 5 = 0 THEN 'B_' || (g % 200)::TEXT "
         "            ELSE 'AAAAAAAA_' || (6000 - g)::TEXT END, "
         "       CASE WHEN g % 50 = 0 THEN NULL ELSE g % 2500 END "
         "FROM generate_series(1, 6000) AS g");

  ExecOk(sess,
         "CREATE TABLE r_build ("
         "  id INT PRIMARY KEY,"
         "  k INT,"
         "  v INT NOT NULL"
         ")");
  ExecOk(sess,
         "INSERT INTO r_build "
         "SELECT g, CASE WHEN g % 60 = 0 THEN NULL ELSE g % 2600 END, g * 3 "
         "FROM generate_series(1, 5000) AS g");
  ExecOk(sess, "ANALYZE r_main; ANALYZE r_build;");

  // 1a. Large HashAgg (> 2048 groups): in-memory + spilled (`work_mem='64KB'`).
  const std::string agg_sql =
      "SELECT COUNT(*), SUM(cnt), SUM(sv), SUM(mn), SUM(mx) FROM ("
      "  SELECT grp, COUNT(*) AS cnt, SUM(val) AS sv, "
      "         MIN(val) AS mn, MAX(val) AS mx "
      "  FROM r_main GROUP BY grp"
      ") sub";
  ExpectParallelEqualsSequential(sess, agg_sql, /*ordered=*/false);

  ExecOk(sess, "SET work_mem = '64KB'");
  ExpectParallelEqualsSequential(sess, agg_sql, /*ordered=*/false);
  ExecOk(sess, "RESET work_mem");

  // 1b. Large HashJoin (> 4096 build rows): all 8 join types in-memory + spilled.
  const std::vector<std::string> join_queries = {
      // INNER + Runtime Filter + residual
      "SELECT COUNT(*), SUM(m.val + b.v) "
      "FROM r_main m INNER JOIN r_build b ON m.nullable_k = b.k AND m.id <> "
      "b.id",
      // LEFT
      "SELECT COUNT(*), SUM(COALESCE(b.v, -1)) "
      "FROM r_main m LEFT JOIN r_build b ON m.nullable_k = b.k",
      // RIGHT
      "SELECT COUNT(*), SUM(COALESCE(m.val, -1)) "
      "FROM r_main m RIGHT JOIN r_build b ON m.nullable_k = b.k",
      // FULL
      "SELECT COUNT(*), SUM(COALESCE(m.val, 0) + COALESCE(b.v, 0)) "
      "FROM r_main m FULL JOIN r_build b ON m.nullable_k = b.k",
      // SEMI (`EXISTS`)
      "SELECT COUNT(*), SUM(m.val) FROM r_main m "
      "WHERE EXISTS (SELECT 1 FROM r_build b WHERE b.k = m.nullable_k)",
      // ANTI (`NOT EXISTS`)
      "SELECT COUNT(*), SUM(m.val) FROM r_main m "
      "WHERE NOT EXISTS (SELECT 1 FROM r_build b WHERE b.k = m.nullable_k)",
      // MARK (disjunctive `IN`)
      "SELECT COUNT(*), SUM(m.val) FROM r_main m "
      "WHERE m.nullable_k IN (SELECT b.k FROM r_build b) OR m.id <= 20",
      // SINGLE (correlated scalar subquery)
      "SELECT COUNT(*), SUM(COALESCE(s, -1)) FROM ("
      "  SELECT (SELECT b.v FROM r_build b WHERE b.id = m.grp) AS s "
      "  FROM r_main m"
      ") sub",
  };

  for (const std::string& sql : join_queries) {
    ExpectParallelEqualsSequential(sess, sql, /*ordered=*/false);
  }

  ExecOk(sess, "SET work_mem = '64KB'");
  for (size_t i = 0; i < 6; ++i) {
    ExpectParallelEqualsSequential(sess, join_queries[i], /*ordered=*/false);
  }
  ExecOk(sess, "RESET work_mem");

  // 1c. Large Sort (> 4096 rows): skewed byte-0 prefix, multi-key NULLS,
  //     in-memory + spilled (`work_mem='64KB'`), and partition-aligned Window.
  const std::string sort_sql =
      "SELECT id, skew_txt, nullable_k FROM r_main "
      "ORDER BY skew_txt ASC, nullable_k DESC NULLS FIRST, id ASC LIMIT 250";
  ExpectParallelEqualsSequential(sess, sort_sql, /*ordered=*/true);

  const std::string full_sort_sql =
      "SELECT COUNT(*), SUM(id) FROM ("
      "  SELECT id, skew_txt FROM r_main ORDER BY skew_txt, id"
      ") s";
  ExpectParallelEqualsSequential(sess, full_sort_sql, /*ordered=*/false);

  ExecOk(sess, "SET work_mem = '64KB'");
  ExpectParallelEqualsSequential(sess, sort_sql, /*ordered=*/true);
  ExecOk(sess, "RESET work_mem");

  const std::string win_sql =
      "SELECT COUNT(*), SUM(rn), SUM(rs) FROM ("
      "  SELECT id, ROW_NUMBER() OVER (PARTITION BY grp % 64 ORDER BY val "
      "DESC, id ASC) AS rn, "
      "         SUM(val) OVER (PARTITION BY grp % 64) AS rs "
      "  FROM r_main"
      ") w";
  ExpectParallelEqualsSequential(sess, win_sql, /*ordered=*/false);

  ExecOk(sess, "RESET enable_mergejoin");
  ExecOk(sess, "RESET enable_nestloop");
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// 2. Concurrent DAG Execution: Star Join, Snowflake RF, UNION ALL & CTEs
// =============================================================================

TEST(RadixDagGatherIntegrationTest,
     DagConcurrentStarJoinSnowflakeUnionAndCtes) {
  ScopedDbDir dir("rocksql_p54b_int_dag");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);

  Session sess(db.get());
  ExecOk(sess, "CREATE TABLE d1 (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(sess, "CREATE TABLE d2 (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(sess, "CREATE TABLE d3 (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(sess, "CREATE TABLE d_empty (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(
      sess,
      "CREATE TABLE mid (id INT PRIMARY KEY, k3 INT NOT NULL, v INT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE fact ("
         "  id INT PRIMARY KEY, k1 INT NOT NULL, k2 INT NOT NULL, "
         "  k3 INT NOT NULL, amt INT NOT NULL)");

  ExecOk(sess,
         "INSERT INTO d1 SELECT g, g * 2 FROM generate_series(1, 500) AS g");
  ExecOk(sess,
         "INSERT INTO d2 SELECT g, g * 3 FROM generate_series(1, 500) AS g");
  ExecOk(sess,
         "INSERT INTO d3 SELECT g, g * 5 FROM generate_series(1, 250) AS g");
  ExecOk(sess,
         "INSERT INTO mid SELECT g, (g % 250) + 1, g * 7 "
         "FROM generate_series(1, 600) AS g");
  ExecOk(sess,
         "INSERT INTO fact SELECT g, (g % 500) + 1, (g % 500) + 1, "
         "(g % 250) + 1, g FROM generate_series(1, 5000) AS g");
  ExecOk(sess,
         "ANALYZE d1; ANALYZE d2; ANALYZE d3; ANALYZE d_empty; "
         "ANALYZE mid; ANALYZE fact;");

  ExecOk(sess, "SET enable_aqe = on");
  ExecOk(sess, "SET enable_runtime_filter = on");

  // 2a. 3-dimension star join under default `enable_aqe = on`.
  ExpectParallelEqualsSequential(
      sess,
      "SELECT COUNT(*), SUM(f.amt + d1.v + d2.v + d3.v) "
      "FROM fact f "
      "JOIN d1 ON f.k1 = d1.id "
      "JOIN d2 ON f.k2 = d2.id "
      "JOIN d3 ON f.k3 = d3.id",
      /*ordered=*/false);

  // 2b. Snowflake join with pushed RF from outer `d3` into `mid` -> `fact`.
  ExpectParallelEqualsSequential(sess,
                                 "SELECT COUNT(*), SUM(f.amt + m.v + d3.v) "
                                 "FROM fact f "
                                 "JOIN mid m ON f.k1 = m.id "
                                 "JOIN d3 ON m.k3 = d3.id "
                                 "WHERE d3.v <= 200",
                                 /*ordered=*/false);

  // 2c. `small_empty JOIN HashAgg(big_probe)` preserves AQE-1 empty-build skip.
  {
    const std::string aqe_sql =
        "SELECT COUNT(*) FROM d_empty e "
        "JOIN (SELECT k1, SUM(amt) AS s FROM fact GROUP BY k1) g "
        "ON e.id = g.k1";
    ExpectParallelEqualsSequential(sess, aqe_sql, /*ordered=*/false);
    ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
    const std::string ex = ExplainText(sess, "EXPLAIN ANALYZE " + aqe_sql);
    EXPECT_NE(ex.find("empty-build-skip"), std::string::npos) << ex;
  }

  // 2d. 4-branch `UNION ALL` lock-free concurrent branch materialization.
  ExpectParallelEqualsSequential(sess,
                                 "SELECT COUNT(*), SUM(x) FROM ("
                                 "  SELECT id AS x FROM d1 "
                                 "  UNION ALL SELECT id AS x FROM d2 "
                                 "  UNION ALL SELECT id AS x FROM d3 "
                                 "  UNION ALL SELECT id AS x FROM mid"
                                 ") u",
                                 /*ordered=*/false);

  // 2e. 2 independent + 1 chained materialized CTEs.
  ExpectParallelEqualsSequential(
      sess,
      "WITH a AS MATERIALIZED (SELECT id, v FROM d1 WHERE id <= 300), "
      "     b AS MATERIALIZED (SELECT id, v FROM d2 WHERE id <= 300), "
      "     c AS MATERIALIZED (SELECT id, v * 2 AS v2 FROM a WHERE id <= 150) "
      "SELECT COUNT(*), SUM(c.v2 + b.v) FROM c JOIN b ON c.id = b.id",
      /*ordered=*/false);

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// 3. Streaming Portals: Yield-on-Full Parallel Gather Backpressure & Early Close
// =============================================================================

TEST(RadixDagGatherIntegrationTest,
     StreamingPortalParallelGatherBackpressureAndSuspendedPortals) {
  ScopedDbDir dir("rocksql_p54b_int_gather");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/2);
  ASSERT_NE(db, nullptr);

  Session setup_sess(db.get());
  ExecOk(setup_sess,
         "CREATE TABLE g_items (id INT PRIMARY KEY, grp INT NOT NULL, val INT "
         "NOT NULL)");
  ExecOk(setup_sess,
         "INSERT INTO g_items SELECT g, g % 100, g * 2 "
         "FROM generate_series(1, 8192) AS g");
  ExecOk(setup_sess,
         "CREATE TABLE g_dim (id INT PRIMARY KEY, label INT NOT NULL)");
  ExecOk(
      setup_sess,
      "INSERT INTO g_dim SELECT g, g * 10 FROM generate_series(1, 200) AS g");
  ExecOk(setup_sess, "ANALYZE g_items; ANALYZE g_dim;");

  // Open 12 concurrently suspended streaming portals (`max_rows = 50`) across
  // independent sessions over a large filtered scan.
  constexpr size_t kNumPortals = 12;
  std::vector<std::unique_ptr<Session>> sessions;
  std::vector<size_t> portal_rows(kNumPortals, 0);
  sessions.reserve(kNumPortals);

  for (size_t i = 0; i < kNumPortals; ++i) {
    auto s = std::make_unique<Session>(db.get());
    ExecOk(*s, "SET max_parallel_workers_per_gather = 4");
    const std::string stmt_name = "p54b_stmt_" + std::to_string(i);
    const std::string portal_name = "p54b_portal_" + std::to_string(i);
    ASSERT_TRUE(
        s->Parse(stmt_name, "SELECT id, val FROM g_items WHERE grp < 50", {})
            .ok());
    ASSERT_TRUE(s->BindText(portal_name, stmt_name, {}).ok());
    auto first = s->ExecutePortal(portal_name, /*max_rows=*/50);
    ASSERT_TRUE(first.ok()) << first.status().message();
    EXPECT_EQ(first.value().rows.size(), 50u);
    EXPECT_TRUE(first.value().suspended);
    portal_rows[i] += first.value().rows.size();
    sessions.push_back(std::move(s));
  }

  // While ALL 12 portals are simultaneously suspended, run a concurrent
  // parallel query on an independent session: must complete promptly (proving
  // 0 pool threads are parked!).
  {
    Session probe_sess(db.get());
    ExecOk(probe_sess, "SET max_parallel_workers_per_gather = 4");
    const auto t0 = std::chrono::steady_clock::now();
    QueryResult qr = ExecQuery(
        probe_sess, "SELECT COUNT(*), SUM(val) FROM g_items WHERE grp < 50");
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    ASSERT_EQ(qr.rows.size(), 1u);
    const int64_t expected_rows = qr.rows[0][0].GetInt8();
    EXPECT_GT(expected_rows, 4000);
    EXPECT_LT(elapsed_ms, 5000);

    // Close first 6 portals early; drain remaining 6 to completion.
    for (size_t i = 0; i < 6; ++i) {
      const std::string portal_name = "p54b_portal_" + std::to_string(i);
      const std::string stmt_name = "p54b_stmt_" + std::to_string(i);
      ASSERT_TRUE(sessions[i]->ClosePortal(portal_name).ok());
      ASSERT_TRUE(sessions[i]->CloseStatement(stmt_name).ok());
    }
    for (size_t i = 6; i < kNumPortals; ++i) {
      const std::string portal_name = "p54b_portal_" + std::to_string(i);
      const std::string stmt_name = "p54b_stmt_" + std::to_string(i);
      while (true) {
        auto chunk = sessions[i]->ExecutePortal(portal_name, /*max_rows=*/500);
        ASSERT_TRUE(chunk.ok()) << chunk.status().message();
        portal_rows[i] += chunk.value().rows.size();
        if (!chunk.value().suspended) {
          break;
        }
      }
      EXPECT_EQ(static_cast<int64_t>(portal_rows[i]), expected_rows);
      ASSERT_TRUE(sessions[i]->ClosePortal(portal_name).ok());
      ASSERT_TRUE(sessions[i]->CloseStatement(stmt_name).ok());
    }
  }
  sessions.clear();

  // Streaming `LEFT JOIN` portal draining unmatched build rows cleanly.
  {
    Session left_sess(db.get());
    ExecOk(left_sess, "SET max_parallel_workers_per_gather = 4");
    ExecOk(left_sess, "SET enable_mergejoin = off");
    ExecOk(left_sess, "SET enable_nestloop = off");
    const std::string left_sql =
        "SELECT d.id, g.id FROM g_dim d LEFT JOIN g_items g ON d.id = g.grp";

    QueryResult expected = ExecQuery(left_sess, left_sql);

    ASSERT_TRUE(left_sess.Parse("left_s", left_sql, {}).ok());
    ASSERT_TRUE(left_sess.BindText("left_p", "left_s", {}).ok());
    std::vector<std::vector<Value>> streamed;
    while (true) {
      auto step = left_sess.ExecutePortal("left_p", /*max_rows=*/250);
      ASSERT_TRUE(step.ok()) << step.status().message();
      for (auto& r : step.value().rows) {
        streamed.push_back(std::move(r));
      }
      if (!step.value().suspended) {
        break;
      }
    }
    ASSERT_TRUE(left_sess.ClosePortal("left_p").ok());
    ASSERT_TRUE(left_sess.CloseStatement("left_s").ok());

    EXPECT_EQ(RowsToText(streamed, /*sort_rows=*/true),
              RowsToText(expected.rows, /*sort_rows=*/true));
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
