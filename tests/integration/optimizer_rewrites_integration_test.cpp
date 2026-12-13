// =============================================================================
// tests/integration/optimizer_rewrites_integration_test.cpp — End-to-End SQL
// & EXPLAIN Integration Suite
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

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
  QueryResult res = ExecOk(sess, std::string("EXPLAIN ") + std::string(sql));
  std::string out;
  for (const auto& row : res.rows) {
    if (!row.empty()) {
      out += row[0].GetText();
      out += '\n';
    }
  }
  return out;
}

size_t CountOccurrences(const std::string& haystack, std::string_view needle) {
  size_t count = 0;
  size_t pos = 0;
  while ((pos = haystack.find(needle, pos)) != std::string::npos) {
    ++count;
    pos += needle.size();
  }
  return count;
}

std::string MakeIntList(int start, int end, bool add_null = false) {
  std::string s;
  for (int i = start; i <= end; ++i) {
    if (!s.empty())
      s += ", ";
    s += std::to_string(i);
  }
  if (add_null) {
    s += ", NULL";
  }
  return s;
}

TEST(OptimizerRewritesIntegrationTest,
     CrossAggregateUnionSetOpAndCtePushdownEndToEnd) {
  auto dir = FreshTestDir("rocksql_p42a_int_pushdown");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE t1 (id INT PRIMARY KEY, a INT, b INT, c INT, v INT)");
  ExecOk(*sess, "CREATE TABLE t2 (id INT PRIMARY KEY, a INT, v INT)");
  ExecOk(*sess, "CREATE INDEX idx_t1_a ON t1(a)");
  ExecOk(*sess, "CREATE INDEX idx_t2_a ON t2(a)");
  ExecOk(*sess,
         "INSERT INTO t1 SELECT g, g % 100, g % 5, g % 3, g "
         "FROM generate_series(1, 1000) AS g");
  ExecOk(*sess,
         "INSERT INTO t2 SELECT g, g % 100, g * 2 "
         "FROM generate_series(1, 1000) AS g");
  ExecOk(*sess, "ANALYZE t1");
  ExecOk(*sess, "ANALYZE t2");

  // 1. Cross-`LogicalAggregate` pushdown unlocks `IndexScan` underneath
  //    `HashAgg` for both `HAVING` and derived-table outer `WHERE`.
  {
    const std::string sql_having =
        "SELECT a, SUM(v) FROM t1 GROUP BY a HAVING a = 42";
    const std::string plan = ExplainText(*sess, sql_having);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;

    auto r1 = ExecOk(*sess, sql_having);
    ASSERT_EQ(r1.rows.size(), 1u);
    EXPECT_EQ(r1.rows[0][0].GetInt4(), 42);
    EXPECT_EQ(r1.rows[0][1].GetInt8(), 4920);

    const std::string sql_sub =
        "SELECT a, s FROM (SELECT a, SUM(v) AS s FROM t1 GROUP BY a) sub "
        "WHERE sub.a = 42 AND sub.s > 4000";
    const std::string plan_sub = ExplainText(*sess, sql_sub);
    EXPECT_NE(plan_sub.find("IndexScan"), std::string::npos) << plan_sub;

    auto r2 = ExecOk(*sess, sql_sub);
    ASSERT_EQ(r2.rows.size(), 1u);
    EXPECT_EQ(r2.rows[0][1].GetInt8(), 4920);
  }

  // 2. `GROUPING SETS ((a, b), (a, c))` pushes common key `a = 42` into
  //    `IndexScan`, while `ROLLUP(a, b)` keeps grand-total intact.
  {
    const std::string sql_gs =
        "SELECT a, b, c, COUNT(*) FROM t1 "
        "GROUP BY GROUPING SETS ((a, b), (a, c)) HAVING a = 42";
    const std::string plan_gs = ExplainText(*sess, sql_gs);
    EXPECT_NE(plan_gs.find("IndexScan"), std::string::npos) << plan_gs;

    auto r_gs = ExecOk(*sess, sql_gs);
    // 10 rows have a = 42 (42, 142, ..., 942): all have b = 2 (42 % 5 == 2 -> 1
    // group for (a,b)) and c in {0,1,2} (3 groups for (a,c)) => 4 groups total.
    EXPECT_EQ(r_gs.rows.size(), 4u);

    auto r_rollup =
        ExecOk(*sess,
               "SELECT a, b, COUNT(*) FROM t1 GROUP BY ROLLUP(a, b) "
               "HAVING a IS NULL");
    ASSERT_EQ(r_rollup.rows.size(), 1u);
    EXPECT_EQ(r_rollup.rows[0][2].GetInt8(), 1000);
  }

  // 3. `UNION ALL`, `INTERSECT`, and `EXCEPT` push `id = 42` into `IndexScan`
  //    on BOTH branches!
  {
    const std::string sql_u =
        "SELECT id, v FROM ("
        "  SELECT id, v FROM t1 UNION ALL SELECT id, v FROM t2"
        ") u WHERE u.id = 42 ORDER BY v";
    const std::string plan_u = ExplainText(*sess, sql_u);
    EXPECT_EQ(CountOccurrences(plan_u, "IndexScan"), 2u) << plan_u;

    auto ru = ExecOk(*sess, sql_u);
    ASSERT_EQ(ru.rows.size(), 2u);
    EXPECT_EQ(ru.rows[0][1].GetInt4(), 42);
    EXPECT_EQ(ru.rows[1][1].GetInt4(), 84);

    const std::string sql_i =
        "SELECT id FROM ("
        "  SELECT id FROM t1 INTERSECT SELECT id FROM t2"
        ") s WHERE s.id = 42";
    const std::string plan_i = ExplainText(*sess, sql_i);
    EXPECT_EQ(CountOccurrences(plan_i, "IndexScan"), 2u) << plan_i;

    auto ri = ExecOk(*sess, sql_i);
    ASSERT_EQ(ri.rows.size(), 1u);
    EXPECT_EQ(ri.rows[0][0].GetInt4(), 42);

    const std::string sql_e =
        "SELECT id FROM ("
        "  SELECT id FROM t1 EXCEPT SELECT id FROM t2"
        ") s WHERE s.id = 42";
    const std::string plan_e = ExplainText(*sess, sql_e);
    EXPECT_EQ(CountOccurrences(plan_e, "IndexScan"), 2u) << plan_e;

    auto re = ExecOk(*sess, sql_e);
    EXPECT_TRUE(re.rows.empty());
  }

  // 4. Explicit `AS MATERIALIZED` keeps optimization fence (`SeqScan`), while
  //    auto-materialized CTE pushes common `a = 42` into producer `IndexScan`!
  {
    const std::string mat_plan =
        ExplainText(*sess,
                    "WITH c AS MATERIALIZED (SELECT id, a, v FROM t1) "
                    "SELECT id FROM c WHERE a = 42");
    EXPECT_NE(mat_plan.find("CTEAnchor (c)"), std::string::npos) << mat_plan;
    EXPECT_EQ(mat_plan.find("IndexScan"), std::string::npos) << mat_plan;

    const std::string auto_sql =
        "WITH c AS (SELECT id, a, v FROM t1) "
        "SELECT c1.id, c2.v FROM c c1 JOIN c c2 ON c1.id = c2.id "
        "WHERE c1.a = 42 AND c2.a = 42 ORDER BY c1.id";
    const std::string auto_plan = ExplainText(*sess, auto_sql);
    EXPECT_NE(auto_plan.find("CTEAnchor (c)"), std::string::npos) << auto_plan;
    EXPECT_NE(auto_plan.find("IndexScan"), std::string::npos) << auto_plan;

    auto ra = ExecOk(*sess, auto_sql);
    EXPECT_EQ(ra.rows.size(), 10u);
    EXPECT_EQ(ra.rows[0][0].GetInt4(), 42);
  }
}

TEST(OptimizerRewritesIntegrationTest,
     EcRangePropagationAndCnfFactoringEndToEnd) {
  auto dir = FreshTestDir("rocksql_p42a_int_ec_cnf");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE t1 (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE TABLE t2 (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE INDEX idx_t1_k ON t1(k)");
  ExecOk(*sess, "CREATE INDEX idx_t2_k ON t2(k)");
  ExecOk(
      *sess,
      "INSERT INTO t1 SELECT g, g, g % 10 FROM generate_series(1, 1000) AS g");
  ExecOk(
      *sess,
      "INSERT INTO t2 SELECT g, g, g % 10 FROM generate_series(1, 1000) AS g");
  ExecOk(*sess, "ANALYZE t1");
  ExecOk(*sess, "ANALYZE t2");

  // 1. EC range propagation: `a.k >= 990` propagates to `b.k >= 990` -> BOTH
  //    sides use `IndexScan`!
  {
    const std::string sql =
        "SELECT a.id, b.id FROM t1 a JOIN t2 b ON a.k = b.k "
        "WHERE a.k >= 990 ORDER BY a.id";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(CountOccurrences(plan, "IndexScan"), 2u) << plan;

    auto res = ExecOk(*sess, sql);
    ASSERT_EQ(res.rows.size(), 11u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 990);
    EXPECT_EQ(res.rows[10][0].GetInt4(), 1000);
  }

  // 2. CNF factoring: `(k = 42 AND v = 2) OR (k = 42 AND v = 9)` extracts
  //    `k = 42` -> unlocks `IndexScan` on `idx_t1_k`!
  {
    const std::string sql =
        "SELECT id FROM t1 WHERE (k = 42 AND v = 2) OR (k = 42 AND v = 9)";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;

    auto res = ExecOk(*sess, sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 42);
  }

  // 3. Cross-table range contradiction collapses to empty `Values`.
  {
    const std::string sql =
        "SELECT a.id FROM t1 a JOIN t2 b ON a.k = b.k "
        "WHERE a.k > 500 AND b.k < 100";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("Values"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("SeqScan"), std::string::npos) << plan;

    auto res = ExecOk(*sess, sql);
    EXPECT_TRUE(res.rows.empty());
  }
}

TEST(OptimizerRewritesIntegrationTest, LargeInAndNotInHashJoinParityEndToEnd) {
  auto dir = FreshTestDir("rocksql_p42a_int_large_in");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE t (id INT PRIMARY KEY, u INT)");
  ExecOk(*sess,
         "INSERT INTO t SELECT g, "
         "CASE WHEN g % 40 = 0 THEN NULL ELSE g END "
         "FROM generate_series(1, 2000) AS g");
  ExecOk(*sess, "ANALYZE t");

  // 1. Oversized `IN (1..1500)` (`> 1024`) on PK -> `HashJoin` (`SEMI`) over
  //    `Values`, matching `enable_hashjoin = off` identically!
  {
    const std::string sql = "SELECT COUNT(*), SUM(id) FROM t WHERE id IN (" +
                            MakeIntList(1, 1500) + ")";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("HashJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("SEMI"), std::string::npos) << plan;
    EXPECT_NE(plan.find("Values"), std::string::npos) << plan;

    auto r_on = ExecOk(*sess, sql);
    ExecOk(*sess, "SET enable_hashjoin = off");
    auto r_off = ExecOk(*sess, sql);
    ExecOk(*sess, "SET enable_hashjoin = on");

    ASSERT_EQ(r_on.rows.size(), 1u);
    ASSERT_EQ(r_off.rows.size(), 1u);
    EXPECT_EQ(r_on.rows[0][0].GetInt8(), 1500);
    EXPECT_EQ(r_on.rows[0][0].GetInt8(), r_off.rows[0][0].GetInt8());
    EXPECT_EQ(r_on.rows[0][1].GetInt8(), r_off.rows[0][1].GetInt8());
  }

  // 2. Unindexed `u IN (1..120)` -> `HashJoin (SEMI)` with exact parity vs
  //    `enable_hashjoin = off`; indexed `id IN (1..120)` stays `IndexScan`!
  {
    const std::string unidx_sql =
        "SELECT COUNT(*), SUM(id) FROM t WHERE u IN (" + MakeIntList(1, 120) +
        ")";
    const std::string plan_u = ExplainText(*sess, unidx_sql);
    EXPECT_NE(plan_u.find("HashJoin"), std::string::npos) << plan_u;
    EXPECT_NE(plan_u.find("SEMI"), std::string::npos) << plan_u;

    auto r_on = ExecOk(*sess, unidx_sql);
    ExecOk(*sess, "SET enable_hashjoin = off");
    auto r_off = ExecOk(*sess, unidx_sql);
    ExecOk(*sess, "SET enable_hashjoin = on");
    EXPECT_EQ(r_on.rows[0][0].GetInt8(), r_off.rows[0][0].GetInt8());
    EXPECT_EQ(r_on.rows[0][1].GetInt8(), r_off.rows[0][1].GetInt8());

    const std::string idx_sql =
        "SELECT COUNT(*) FROM t WHERE id IN (" + MakeIntList(1, 120) + ")";
    const std::string plan_i = ExplainText(*sess, idx_sql);
    EXPECT_NE(plan_i.find("IndexScan"), std::string::npos) << plan_i;
    EXPECT_EQ(plan_i.find("SEMI"), std::string::npos) << plan_i;
  }

  // 3. `u NOT IN (1..120)` -> `HashJoin (ANTI)` with `IS NOT NULL` guard
  //    matching `enable_hashjoin = off` identically; `u NOT IN (1..120, NULL)`
  //    returns 0 rows.
  {
    const std::string ni_sql =
        "SELECT COUNT(*), SUM(id) FROM t WHERE u NOT IN (" +
        MakeIntList(1, 120) + ")";
    const std::string plan_ni = ExplainText(*sess, ni_sql);
    EXPECT_NE(plan_ni.find("HashJoin"), std::string::npos) << plan_ni;
    EXPECT_NE(plan_ni.find("ANTI"), std::string::npos) << plan_ni;

    auto r_on = ExecOk(*sess, ni_sql);
    ExecOk(*sess, "SET enable_hashjoin = off");
    auto r_off = ExecOk(*sess, ni_sql);
    ExecOk(*sess, "SET enable_hashjoin = on");
    EXPECT_EQ(r_on.rows[0][0].GetInt8(), r_off.rows[0][0].GetInt8());
    EXPECT_EQ(r_on.rows[0][1].GetInt8(), r_off.rows[0][1].GetInt8());

    auto r_null =
        ExecOk(*sess, "SELECT id FROM t WHERE u NOT IN (" +
                          MakeIntList(1, 120, /*add_null=*/true) + ")");
    EXPECT_TRUE(r_null.rows.empty());
  }

  // 4. `ORDER BY id LIMIT 10` with `u IN (1..120)` keeps streaming sort-
  //    eliminated `Limit` (no `TopN` or `Sort` in `EXPLAIN`)!
  {
    const std::string ord_sql = "SELECT id, u FROM t WHERE u IN (" +
                                MakeIntList(1, 120) + ") ORDER BY id LIMIT 10";
    const std::string plan = ExplainText(*sess, ord_sql);
    EXPECT_NE(plan.find("Limit"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;

    auto res = ExecOk(*sess, ord_sql);
    ASSERT_EQ(res.rows.size(), 10u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[9][0].GetInt4(), 10);
  }
}

}  // namespace
