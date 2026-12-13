// =============================================================================
// tests/integration/cte_stats_propagation_test.cpp — End-to-End CTE Cardinality,
// Stats Propagation, HashJoin Build/Probe & INLJ Integration Tests
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

QueryResult ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainText(Session& sess, std::string_view sql) {
  QueryResult qr = ExecOk(sess, std::string("EXPLAIN ") + std::string(sql));
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty() && !row[0].IsNull()) {
      out += row[0].GetText();
      out.push_back('\n');
    }
  }
  return out;
}

std::vector<std::string> FormatSortedRows(const QueryResult& qr) {
  std::vector<std::string> lines;
  lines.reserve(qr.rows.size());
  for (const auto& row : qr.rows) {
    std::string line;
    for (size_t i = 0; i < row.size(); ++i) {
      if (i > 0)
        line += "|";
      line += row[i].IsNull() ? "NULL" : row[i].ToPgText();
    }
    lines.push_back(std::move(line));
  }
  std::sort(lines.begin(), lines.end());
  return lines;
}

TEST(CteStatsPropagationTest,
     LargeMaterializedCteFlipsHashJoinBuildToSmallTable) {
  auto dir = FreshTestDir("rocksql_cte_stats_build_probe");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE big (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*sess, "CREATE TABLE small (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*sess,
         "INSERT INTO big SELECT g, g % 100, 'b_' || g::TEXT "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(*sess,
         "INSERT INTO small SELECT g, g % 100, 's_' || g::TEXT "
         "FROM generate_series(1, 20) AS g");
  ExecOk(*sess, "ANALYZE big");
  ExecOk(*sess, "ANALYZE small");

  // Disable MergeJoin & INLJ so HashJoin Build/Probe orientation is directly
  // governed by `CteScan` vs `small` estimated cardinality.
  ExecOk(*sess, "SET enable_mergejoin = off");
  ExecOk(*sess, "SET enable_inlj = off");

  const std::string sql =
      "WITH c AS MATERIALIZED (SELECT id, k, pad FROM big) "
      "SELECT c.id, small.id FROM c JOIN small ON c.k = small.k";
  const std::string plan = ExplainText(*sess, sql);

  // `CTEScan` must estimate ~2000 rows (NOT legacy hardcoded `rows=100`!).
  EXPECT_NE(plan.find("CTEScan on c"), std::string::npos) << plan;
  EXPECT_NE(plan.find("rows=2000"), std::string::npos) << plan;
  EXPECT_EQ(plan.find("CTEScan on c (cost=10.00 rows=100)"), std::string::npos)
      << plan;

  // `HashJoin` Build child (`children[0]`, listed first in EXPLAIN) MUST be
  // `small` (20 rows) rather than `CTEScan` (2000 rows)!
  const size_t hj_pos = plan.find("HashJoin");
  ASSERT_NE(hj_pos, std::string::npos) << plan;
  const size_t small_pos = plan.find("small", hj_pos);
  const size_t cte_scan_pos = plan.find("CTEScan on c", hj_pos);
  ASSERT_NE(small_pos, std::string::npos) << plan;
  ASSERT_NE(cte_scan_pos, std::string::npos) << plan;
  EXPECT_LT(small_pos, cte_scan_pos)
      << "Expected small table (20 rows) on Build side before CteScan (2000 "
         "rows):\n"
      << plan;

  // Verify exact result parity against non-materialized baseline.
  const auto res_mat = FormatSortedRows(ExecOk(*sess, sql));
  const auto res_base = FormatSortedRows(ExecOk(
      *sess, "SELECT big.id, small.id FROM big JOIN small ON big.k = small.k"));
  EXPECT_EQ(res_mat, res_base);
}

TEST(CteStatsPropagationTest, SmallVsLargeCteDrivesInljVsHashJoin) {
  auto dir = FreshTestDir("rocksql_cte_stats_inlj");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE src (id INT PRIMARY KEY, fk INT)");
  ExecOk(*sess, "CREATE TABLE dim (id INT PRIMARY KEY, payload TEXT)");
  ExecOk(*sess,
         "INSERT INTO src SELECT g, g FROM generate_series(1, 2000) AS g");
  ExecOk(*sess,
         "INSERT INTO dim SELECT g, 'd_' || g::TEXT "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(*sess, "ANALYZE src");
  ExecOk(*sess, "ANALYZE dim");

  // Small materialized CTE (3 rows) joined on `dim.id` PK -> selects INLJ!
  const std::string small_cte_sql =
      "WITH c AS MATERIALIZED (SELECT id, fk FROM src WHERE id <= 3) "
      "SELECT c.id, dim.payload FROM c JOIN dim ON c.fk = dim.id";
  const std::string small_plan = ExplainText(*sess, small_cte_sql);
  EXPECT_NE(small_plan.find("IndexNestedLoopJoin"), std::string::npos)
      << small_plan;

  // Large materialized CTE (2000 rows) joined on `dim.id` PK -> does NOT pick
  // INLJ (prefers HashJoin / MergeJoin)!
  const std::string large_cte_sql =
      "WITH c AS MATERIALIZED (SELECT id, fk FROM src) "
      "SELECT c.id, dim.payload FROM c JOIN dim ON c.fk = dim.id";
  const std::string large_plan = ExplainText(*sess, large_cte_sql);
  EXPECT_EQ(large_plan.find("IndexNestedLoopJoin"), std::string::npos)
      << large_plan;

  EXPECT_EQ(ExecOk(*sess, small_cte_sql).rows.size(), 3u);
  EXPECT_EQ(ExecOk(*sess, large_cte_sql).rows.size(), 2000u);
}

TEST(CteStatsPropagationTest,
     DecorrelatedCteDerivedWrappedCteSubqueryAndRecursiveParity) {
  auto dir = FreshTestDir("rocksql_cte_stats_decorr_and_subq");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE orders (id INT PRIMARY KEY, cid INT, amt INT)");
  ExecOk(*sess, "CREATE TABLE items (id INT PRIMARY KEY, oid INT, qty INT)");
  ExecOk(*sess,
         "INSERT INTO orders SELECT g, g % 50, g * 10 "
         "FROM generate_series(1, 1000) AS g");
  ExecOk(*sess,
         "INSERT INTO items SELECT g, (g % 1000) + 1, g % 7 "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(*sess, "ANALYZE orders");
  ExecOk(*sess, "ANALYZE items");

  // 1. Decorrelated correlated aggregate subquery (`__decorr_outer` CTE):
  //    verify accurate post-filter CteScan row estimate and exact parity.
  {
    const std::string sql =
        "SELECT o.id, o.amt "
        "FROM orders o "
        "WHERE o.id <= 10 AND o.amt > "
        "  (SELECT COALESCE(SUM(i.qty), 0) FROM items i WHERE i.oid = o.id)";
    const std::string plan = ExplainText(*sess, sql);
    // Any `__decorr_outer` CTEScan must reflect ~10 rows, NOT hardcoded 100!
    EXPECT_EQ(plan.find("CTEScan on __decorr_outer (cost=10.00 rows=100)"),
              std::string::npos)
        << plan;
    // id=1 has amt=10 vs sum(qty)=6+5=11, so id=2..10 match (9 rows).
    EXPECT_EQ(ExecOk(*sess, sql).rows.size(), 9u);
  }

  // 2. Materialized CTE wrapped in a derived table joined externally (C5:
  //    `PhysicalHashJoin` sits ABOVE `PhysicalCteAnchorNode`).
  {
    const std::string sql =
        "SELECT sub.id, i.qty FROM ("
        "  WITH c AS MATERIALIZED (SELECT id, cid FROM orders WHERE cid = 5) "
        "  SELECT id, cid FROM c"
        ") sub JOIN items i ON sub.id = i.oid";
    const auto res = FormatSortedRows(ExecOk(*sess, sql));
    const auto base = FormatSortedRows(
        ExecOk(*sess,
               "SELECT o.id, i.qty FROM orders o JOIN items i ON o.id = i.oid "
               "WHERE o.cid = 5"));
    EXPECT_EQ(res, base);
  }

  // 3. Expression subquery referencing an outer materialized CTE + recursive
  //    CTE + INTERSECT end-to-end parity.
  {
    const std::string sql =
        "WITH c AS MATERIALIZED (SELECT id, amt FROM orders WHERE id <= 5) "
        "SELECT c.id, (SELECT MAX(c2.amt) FROM c c2) FROM c ORDER BY c.id";
    const auto qr = ExecOk(*sess, sql);
    ASSERT_EQ(qr.rows.size(), 5u);
    EXPECT_EQ(qr.rows[0][1].GetInt4(), 50);

    const auto rec_qr = ExecOk(
        *sess,
        "WITH RECURSIVE seq(n) AS ("
        "  SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 5"
        ") SELECT n FROM seq INTERSECT SELECT id FROM orders ORDER BY n");
    ASSERT_EQ(rec_qr.rows.size(), 5u);
    EXPECT_EQ(rec_qr.rows[4][0].GetInt4(), 5);
  }
}

}  // namespace
