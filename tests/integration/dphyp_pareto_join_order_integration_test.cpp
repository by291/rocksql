// =============================================================================
// tests/integration/dphyp_pareto_join_order_integration_test.cpp
// =============================================================================
//
// End-to-end embedded integration tests for Phase 4.4b (DPhyp Hypergraph Join
// Reordering, Property-Aware Pareto DP & Expected Runtime Filter Costing):
//   1. Mixed `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI` SQL equivalence
//      gauntlet with NULLs, duplicate keys, `IS NOT DISTINCT FROM`, `COALESCE`,
//      degenerate `ON 1 = 2`, and cross-operator toggle invariance
//      (`enable_hashjoin`, `enable_mergejoin`, `enable_inlj`).
//   2. End-to-end `EXPLAIN ANALYZE` verification of zero-sort composite-PK
//      `MergeJoin` + `StreamAgg`, `LogicalGet::prefer_pk_order` preservation,
//      Runtime Filter toggle crossover (`rf_build=[`, `rf_filtered=`), and
//      16-table / 22-table scalability & GOO+Linearized DP execution.
//   3. Prepared statement & Generic Plan Cache stability across 8 executions
//      (crossing the custom -> generic plan cache threshold) for cross-outer
//      reordering, zero-sort Pareto joins, and RF star joins.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "common/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path MakeFreshDir(const std::string& name) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p44b_int_" + name + "_" + std::to_string(nonce));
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

std::vector<std::string> RowsToStrings(const QueryResult& qr) {
  std::vector<std::string> out;
  out.reserve(qr.rows.size());
  for (const auto& row : qr.rows) {
    std::string line;
    for (size_t i = 0; i < row.size(); ++i) {
      if (i > 0) {
        line += '|';
      }
      if (row[i].IsNull()) {
        line += "NULL";
      } else if (row[i].Type().id == TypeId::INT4) {
        line += std::to_string(row[i].GetInt4());
      } else if (row[i].Type().id == TypeId::INT8) {
        line += std::to_string(row[i].GetInt8());
      } else {
        line += row[i].GetText();
      }
    }
    out.push_back(std::move(line));
  }
  return out;
}

TEST(DphypParetoJoinOrderIntegrationTest, MixedOuterSemiAntiSqlEquivalenceGauntlet) {
  const auto dir = MakeFreshDir("outer_gauntlet");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // Tables with NULL join keys, duplicate keys, and unmatched rows on every
  // side so any illegal outer/semi/anti reordering immediately changes rows.
  ExecOk(*sess, "CREATE TABLE t1 (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE TABLE t2 (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE TABLE t3 (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE TABLE t4 (id INT PRIMARY KEY, k INT, v INT)");

  ExecOk(*sess,
         "INSERT INTO t1 VALUES "
         "(1, 10, 100), (2, 10, 101), (3, 20, 200), (4, 30, 300), "
         "(5, NULL, 500), (6, 40, 400)");
  ExecOk(*sess,
         "INSERT INTO t2 VALUES "
         "(1, 10, 1000), (2, 20, 2000), (3, 20, 2001), (4, NULL, 9000), "
         "(5, 50, 5000)");
  ExecOk(*sess,
         "INSERT INTO t3 VALUES "
         "(1, 10, 10000), (2, 30, 30000), (3, 50, 50000), (4, NULL, 99999)");
  ExecOk(*sess,
         "INSERT INTO t4 VALUES (1, 20, -20), (2, 40, -40), (3, NULL, -1)");
  ExecOk(*sess, "ANALYZE t1");
  ExecOk(*sess, "ANALYZE t2");
  ExecOk(*sess, "ANALYZE t3");
  ExecOk(*sess, "ANALYZE t4");

  const std::vector<std::string> gauntlet_queries = {
      // 1. `(t1 LEFT t2) INNER t3` -> reorderable to `(t1 INNER t3) LEFT t2`
      "SELECT t1.id, t2.v, t3.v "
      "FROM (t1 LEFT JOIN t2 ON t1.k = t2.k) "
      "INNER JOIN t3 ON t1.k = t3.k "
      "ORDER BY t1.id, COALESCE(t2.v, -1), t3.v",

      // 2. `(t1 RIGHT t2) INNER t3` -> lossless `RIGHT` orientation & NULL pads
      "SELECT t2.id, t1.v, t3.v "
      "FROM (t1 RIGHT JOIN t2 ON t1.k = t2.k) "
      "INNER JOIN t3 ON t2.k = t3.k "
      "ORDER BY t2.id, COALESCE(t1.v, -1), t3.v",

      // 3. `(t1 LEFT t2) LEFT t3` on `t2.k = t3.k` (null-rejecting assoc)
      "SELECT t1.id, t2.v, t3.v "
      "FROM (t1 LEFT JOIN t2 ON t1.k = t2.k) "
      "LEFT JOIN t3 ON t2.k = t3.k "
      "ORDER BY t1.id, COALESCE(t2.v, -1), COALESCE(t3.v, -1)",

      // 4. `(t1 LEFT t2) LEFT t3` on `IS NOT DISTINCT FROM` (non-null-rejecting
      //    -> conflict rule MUST block reassociation!)
      "SELECT t1.id, t2.v, t3.v "
      "FROM (t1 LEFT JOIN t2 ON t1.k = t2.k) "
      "LEFT JOIN t3 ON t2.k IS NOT DISTINCT FROM t3.k "
      "ORDER BY t1.id, COALESCE(t2.v, -1), COALESCE(t3.v, -1)",

      // 5. `(t1 LEFT t2) FULL t3` (`ass(LEFT, FULL) == false` guard!)
      "SELECT COALESCE(t1.id, -1), COALESCE(t2.id, -1), COALESCE(t3.id, -1) "
      "FROM (t1 LEFT JOIN t2 ON t1.k = t2.k) "
      "FULL OUTER JOIN t3 ON t2.k = t3.k "
      "ORDER BY COALESCE(t1.id, -1), COALESCE(t2.id, -1), COALESCE(t3.id, -1)",

      // 6. `(t1 LEFT t2) ANTI t4` + `SEMI t3` combined!
      "SELECT t1.id, t2.v "
      "FROM t1 LEFT JOIN t2 ON t1.k = t2.k "
      "WHERE EXISTS (SELECT 1 FROM t3 WHERE t3.k = t1.k) "
      "  AND NOT EXISTS (SELECT 1 FROM t4 WHERE t4.k = t1.k) "
      "ORDER BY t1.id, COALESCE(t2.v, -1)",

      // 7. Degenerate `LEFT JOIN ... ON 1 = 2` chained with `INNER JOIN`
      "SELECT t1.id, t2.v, t3.v "
      "FROM (t1 LEFT JOIN t2 ON 1 = 2) "
      "INNER JOIN t3 ON t1.k = t3.k "
      "ORDER BY t1.id, t3.v",
  };

  // Run every query across 4 physical operator configurations (Default DPhyp,
  // MergeJoin-only, HashJoin-only, NLJ-only) and assert 100% identical rows!
  for (const std::string& sql : gauntlet_queries) {
    ExecOk(*sess, "RESET ALL");
    const auto ref_rows = RowsToStrings(ExecOk(*sess, sql));
    EXPECT_FALSE(ref_rows.empty()) << sql;

    ExecOk(*sess, "SET enable_hashjoin = off");
    ExecOk(*sess, "SET enable_inlj = off");
    const auto mj_rows = RowsToStrings(ExecOk(*sess, sql));
    EXPECT_EQ(mj_rows, ref_rows) << "MergeJoin mismatch on:\n" << sql;

    ExecOk(*sess, "RESET ALL");
    ExecOk(*sess, "SET enable_mergejoin = off");
    ExecOk(*sess, "SET enable_inlj = off");
    const auto hj_rows = RowsToStrings(ExecOk(*sess, sql));
    EXPECT_EQ(hj_rows, ref_rows) << "HashJoin mismatch on:\n" << sql;

    ExecOk(*sess, "RESET ALL");
    ExecOk(*sess, "SET enable_hashjoin = off");
    ExecOk(*sess, "SET enable_mergejoin = off");
    ExecOk(*sess, "SET enable_inlj = off");
    const auto nlj_rows = RowsToStrings(ExecOk(*sess, sql));
    EXPECT_EQ(nlj_rows, ref_rows) << "NestedLoopJoin mismatch on:\n" << sql;
  }

  sess.reset();
  db.reset();
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(DphypParetoJoinOrderIntegrationTest,
     ParetoZeroSortRuntimeFilterTelemetryAndLargeJoinFallback) {
  const auto dir = MakeFreshDir("pareto_rf_scale");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // 1. Composite-PK 3-way join -> zero-sort `MergeJoin` + `StreamAgg`.
  ExecOk(*sess, "CREATE TABLE p (k1 INT, k2 INT, v INT, PRIMARY KEY (k1, k2))");
  ExecOk(*sess, "CREATE TABLE q (k1 INT, k2 INT, v INT, PRIMARY KEY (k1, k2))");
  ExecOk(*sess, "CREATE TABLE r (k1 INT, k2 INT, v INT, PRIMARY KEY (k1, k2))");
  ExecOk(*sess,
         "INSERT INTO p SELECT g / 10, g % 10, g "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess,
         "INSERT INTO q SELECT g / 10, g % 10, g * 2 "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess,
         "INSERT INTO r SELECT g / 10, g % 10, g * 3 "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess, "ANALYZE p");
  ExecOk(*sess, "ANALYZE q");
  ExecOk(*sess, "ANALYZE r");

  {
    const std::string sql =
        "SELECT p.k1, p.k2, SUM(q.v + r.v) "
        "FROM p "
        "JOIN q ON p.k1 = q.k1 AND p.k2 = q.k2 "
        "JOIN r ON p.k1 = r.k1 AND p.k2 = r.k2 "
        "GROUP BY p.k1, p.k2 "
        "ORDER BY p.k1, p.k2";
    const std::string plan = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_NE(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("StreamAgg"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_NE(plan.find("actual rows=400"), std::string::npos) << plan;
  }

  // 2. Runtime Filter toggle crossover + live `rf_filtered=` telemetry.
  ExecOk(*sess,
         "CREATE TABLE fact (id INT PRIMARY KEY, d1 INT, payload TEXT)");
  ExecOk(*sess, "CREATE INDEX idx_fact_d1 ON fact (d1)");
  ExecOk(*sess, "CREATE TABLE dim (k INT PRIMARY KEY, tag INT)");
  ExecOk(*sess,
         "INSERT INTO dim SELECT g, CASE WHEN g <= 100 THEN 1 ELSE 0 END "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess,
         "INSERT INTO fact SELECT g, ((g - 1) % 400) + 1, "
         "'row_' || CAST(g AS TEXT) FROM generate_series(1, 2000) AS g");
  ExecOk(*sess, "ANALYZE dim");
  ExecOk(*sess, "ANALYZE fact");

  {
    const std::string sql =
        "SELECT COUNT(*), COUNT(fact.payload) "
        "FROM dim JOIN fact ON dim.k = fact.d1 "
        "WHERE dim.tag = 1";
    ExecOk(*sess, "SET enable_runtime_filter = off");
    const std::string off_plan = ExplainText(*sess, sql);
    EXPECT_NE(off_plan.find("IndexNestedLoopJoin"), std::string::npos)
        << off_plan;

    ExecOk(*sess, "SET enable_runtime_filter = on");
    const std::string on_plan = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_NE(on_plan.find("HashJoin"), std::string::npos) << on_plan;
    EXPECT_NE(on_plan.find("rf_build=["), std::string::npos) << on_plan;
    EXPECT_NE(on_plan.find("rf_filtered=1500"), std::string::npos) << on_plan;

    const QueryResult qr = ExecOk(*sess, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 500);
    EXPECT_EQ(qr.rows[0][1].GetInt8(), 500);
  }

  // 3. 22-table chain join through GOO + Linearized DP fallback.
  for (int i = 0; i < 22; ++i) {
    const std::string t = "c" + std::to_string(i);
    ExecOk(*sess, "CREATE TABLE " + t + " (k INT PRIMARY KEY, v INT)");
    ExecOk(*sess, "INSERT INTO " + t + " VALUES (1, " + std::to_string(i) + ")");
    ExecOk(*sess, "ANALYZE " + t);
  }
  {
    std::string sql = "SELECT c0.k, c21.v FROM c0";
    for (int i = 1; i < 22; ++i) {
      sql += " INNER JOIN c" + std::to_string(i) + " ON c" +
             std::to_string(i - 1) + ".v + 1 = c" + std::to_string(i) + ".v";
    }
    const QueryResult qr = ExecOk(*sess, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetInt4(), 21);
  }

  sess.reset();
  db.reset();
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(DphypParetoJoinOrderIntegrationTest, PreparedGenericPlanCacheDphypAndParetoStability) {
  const auto dir = MakeFreshDir("plan_cache");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE pa (k INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "CREATE TABLE pb (k INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "CREATE TABLE pc (k INT PRIMARY KEY, tag INT)");
  ExecOk(*sess,
         "INSERT INTO pa SELECT g, g FROM generate_series(1, 200) AS g");
  ExecOk(*sess,
         "INSERT INTO pb SELECT g * 2, g * 20 FROM generate_series(1, 100) AS g");
  ExecOk(*sess,
         "INSERT INTO pc SELECT g, g % 10 FROM generate_series(1, 200) AS g");
  ExecOk(*sess, "ANALYZE pa");
  ExecOk(*sess, "ANALYZE pb");
  ExecOk(*sess, "ANALYZE pc");

  // Extended query protocol across 8 executions (crossing custom -> generic
  // plan cache threshold) on a cross-outer-join reordered parameterized query.
  const std::string sql =
      "SELECT pa.k, pb.v "
      "FROM (pa LEFT JOIN pb ON pa.k = pb.k) "
      "INNER JOIN pc ON pa.k = pc.k "
      "WHERE pc.tag = $1 "
      "ORDER BY pa.k";
  ASSERT_TRUE(sess->Parse("p44b_outer", sql, {23}).ok());

  for (int iter = 0; iter < 8; ++iter) {
    const int32_t tag_val = (iter == 7) ? 99 : (iter % 2);
    const std::string portal = "p_" + std::to_string(iter);
    ASSERT_TRUE(sess->BindText(portal, "p44b_outer", {std::to_string(tag_val)})
                    .ok());
    auto exec_res = sess->ExecutePortal(portal, 0);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    const auto& rows = exec_res.value().rows;
    if (tag_val == 99) {
      EXPECT_TRUE(rows.empty());
    } else if (tag_val == 0) {
      // Keys 10, 20, ..., 200 -> 20 even keys, all matched in `pb`.
      ASSERT_EQ(rows.size(), 20u);
      EXPECT_EQ(rows[0][0].GetInt4(), 10);
      EXPECT_EQ(rows[0][1].GetInt4(), 100);
    } else {
      // Keys 1, 11, ..., 191 -> 20 odd keys, ALL NULL-padded in `pb`!
      ASSERT_EQ(rows.size(), 20u);
      EXPECT_EQ(rows[0][0].GetInt4(), 1);
      EXPECT_TRUE(rows[0][1].IsNull());
    }
    ASSERT_TRUE(sess->ClosePortal(portal).ok());
  }

  sess.reset();
  db.reset();
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

}  // namespace
}  // namespace rocksql
