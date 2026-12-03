// =============================================================================
// tests/integration/optimizer_guc_test.cpp — Planner GUCs, Result Parity,
// Nested Subquery Inheritance & Plan Cache Invalidation Integration Tests
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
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

void ExpectSqlState(Session& sess, std::string_view sql, SqlState expected) {
  auto res = sess.Execute(sql);
  ASSERT_FALSE(res.ok()) << "Expected failure for SQL: " << sql;
  EXPECT_EQ(res.status().sql_state(), expected)
      << "SQL: " << sql << " msg: " << res.status().message();
}

std::string ShowGuc(Session& sess, std::string_view name) {
  QueryResult qr = ExecOk(sess, std::string("SHOW ") + std::string(name));
  EXPECT_EQ(qr.rows.size(), 1u);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return {};
  }
  return qr.rows[0][0].GetText();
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
      if (i > 0) line += "|";
      line += row[i].IsNull() ? "NULL" : row[i].ToPgText();
    }
    lines.push_back(std::move(line));
  }
  std::sort(lines.begin(), lines.end());
  return lines;
}

TEST(OptimizerGucTest, TransactionalGucLifecycleAndDoubleParsingEdgeCases) {
  auto dir = FreshTestDir("rocksql_opt_guc_lifecycle");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // 1. Defaults.
  EXPECT_EQ(ShowGuc(*sess, "enable_seqscan"), "on");
  EXPECT_EQ(ShowGuc(*sess, "enable_indexscan"), "on");
  EXPECT_EQ(ShowGuc(*sess, "enable_hashjoin"), "on");
  EXPECT_EQ(ShowGuc(*sess, "enable_mergejoin"), "on");
  EXPECT_EQ(ShowGuc(*sess, "enable_nestloop"), "on");
  EXPECT_EQ(ShowGuc(*sess, "enable_inlj"), "on");
  EXPECT_EQ(ShowGuc(*sess, "enable_runtime_filter"), "on");
  EXPECT_EQ(ShowGuc(*sess, "seq_page_cost"), "1");
  EXPECT_EQ(ShowGuc(*sess, "random_page_cost"), "4");

  // 2. Hardened `ParsePgDoubleGuc` edge cases (I6).
  ExecOk(*sess, "SET seq_page_cost = +1.5");
  EXPECT_EQ(ShowGuc(*sess, "seq_page_cost"), "1.5");
  ExecOk(*sess, "SET seq_page_cost = ' 2.5 '");
  EXPECT_EQ(ShowGuc(*sess, "seq_page_cost"), "2.5");
  ExecOk(*sess, "SET seq_page_cost = -0");
  EXPECT_EQ(ShowGuc(*sess, "seq_page_cost"), "0");
  ExecOk(*sess, "SET seq_page_cost = 1e3");
  EXPECT_EQ(ShowGuc(*sess, "seq_page_cost"), "1000");
  ExecOk(*sess, "SET random_page_cost = 1e9");
  EXPECT_EQ(ShowGuc(*sess, "random_page_cost"), "1e+09");

  ExpectSqlState(*sess, "SET seq_page_cost = -1",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlState(*sess, "SET seq_page_cost = '+-1'",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlState(*sess, "SET seq_page_cost = '0x1p4'",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlState(*sess, "SET seq_page_cost = 'NaN'",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlState(*sess, "SET seq_page_cost = 'Inf'",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlState(*sess, "SET seq_page_cost = '1e10'",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlState(*sess, "SET seq_page_cost = ''",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlState(*sess, "SET seq_page_cost = 'abc'",
                 SqlState::INVALID_PARAMETER_VALUE);
  ExpectSqlState(*sess, "SET enable_hashjoin = maybe",
                 SqlState::INVALID_PARAMETER_VALUE);

  ExecOk(*sess, "RESET ALL");
  EXPECT_EQ(ShowGuc(*sess, "seq_page_cost"), "1");
  EXPECT_EQ(ShowGuc(*sess, "random_page_cost"), "4");

  // 3. Transactional `SET`, `SET LOCAL`, `SAVEPOINT`, `ROLLBACK TO SAVEPOINT`,
  //    `COMMIT`, `ROLLBACK`, `SET ... TO DEFAULT`, and `RESET`.
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "SET enable_hashjoin = off");
  ExecOk(*sess, "SET LOCAL random_page_cost = 12.5");
  EXPECT_EQ(ShowGuc(*sess, "enable_hashjoin"), "off");
  EXPECT_EQ(ShowGuc(*sess, "random_page_cost"), "12.5");

  ExecOk(*sess, "SAVEPOINT sp1");
  ExecOk(*sess, "SET enable_indexscan = off");
  ExecOk(*sess, "SET seq_page_cost = 9.5");
  EXPECT_EQ(ShowGuc(*sess, "enable_indexscan"), "off");
  EXPECT_EQ(ShowGuc(*sess, "seq_page_cost"), "9.5");

  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp1");
  EXPECT_EQ(ShowGuc(*sess, "enable_indexscan"), "on");
  EXPECT_EQ(ShowGuc(*sess, "seq_page_cost"), "1");
  EXPECT_EQ(ShowGuc(*sess, "enable_hashjoin"), "off");
  EXPECT_EQ(ShowGuc(*sess, "random_page_cost"), "12.5");

  // `COMMIT` keeps `SET` (`enable_hashjoin = off`), discards `SET LOCAL`
  // (`random_page_cost` returns to `4`).
  ExecOk(*sess, "COMMIT");
  EXPECT_EQ(ShowGuc(*sess, "enable_hashjoin"), "off");
  EXPECT_EQ(ShowGuc(*sess, "random_page_cost"), "4");

  // `ROLLBACK` reverts `SET` made inside the aborted block.
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "SET enable_mergejoin = off");
  EXPECT_EQ(ShowGuc(*sess, "enable_mergejoin"), "off");
  ExecOk(*sess, "ROLLBACK");
  EXPECT_EQ(ShowGuc(*sess, "enable_mergejoin"), "on");

  ExecOk(*sess, "SET enable_hashjoin TO DEFAULT");
  EXPECT_EQ(ShowGuc(*sess, "enable_hashjoin"), "on");
}

TEST(OptimizerGucTest,
     EndToEndPlanSwitchingResultParityAndSubqueryInheritance) {
  auto dir = FreshTestDir("rocksql_opt_guc_parity");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE t1 (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*sess, "CREATE TABLE t2 (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*sess, "CREATE INDEX idx_t2_k ON t2(k)");

  ExecOk(*sess,
         "INSERT INTO t1 SELECT g, CASE WHEN g % 10 = 0 THEN NULL ELSE g % 50 END, "
         "'l_' || g::TEXT FROM generate_series(1, 120) AS g");
  ExecOk(*sess,
         "INSERT INTO t2 SELECT g, CASE WHEN g % 15 = 0 THEN NULL ELSE g % 60 END, "
         "'r_' || g::TEXT FROM generate_series(1, 150) AS g");
  ExecOk(*sess, "ANALYZE t1");
  ExecOk(*sess, "ANALYZE t2");

  // 1. All join types produce exact same results across HashJoin, MergeJoin,
  //    INLJ, and NestedLoopJoin.
  const std::vector<std::string> join_queries = {
      "SELECT t1.id, t2.id FROM t1 INNER JOIN t2 ON t1.k = t2.k",
      "SELECT t1.id, t2.id FROM t1 LEFT JOIN t2 ON t1.k = t2.k",
      "SELECT t1.id, t2.id FROM t1 RIGHT JOIN t2 ON t1.k = t2.k",
      "SELECT t1.id, t2.id FROM t1 FULL JOIN t2 ON t1.k = t2.k",
      "SELECT t1.id FROM t1 WHERE EXISTS (SELECT 1 FROM t2 WHERE t2.k = t1.k)",
      "SELECT t1.id FROM t1 WHERE NOT EXISTS (SELECT 1 FROM t2 WHERE t2.k = t1.k)",
      "SELECT t1.id FROM t1 WHERE t1.k NOT IN (SELECT t2.k FROM t2 WHERE t2.id <= 10)",
  };

  for (const std::string& sql : join_queries) {
    ExecOk(*sess, "RESET ALL");
    const auto baseline = FormatSortedRows(ExecOk(*sess, sql));

    // Force MergeJoin / NLJ (disable HashJoin + INLJ).
    ExecOk(*sess, "SET enable_hashjoin = off");
    ExecOk(*sess, "SET enable_inlj = off");
    EXPECT_EQ(FormatSortedRows(ExecOk(*sess, sql)), baseline) << "MJ: " << sql;

    // Force NestedLoopJoin (disable HashJoin + MergeJoin + INLJ).
    ExecOk(*sess, "SET enable_mergejoin = off");
    const std::string nlj_plan = ExplainText(*sess, sql);
    EXPECT_NE(nlj_plan.find("NestedLoopJoin"), std::string::npos)
        << "SQL: " << sql << "\n"
        << nlj_plan;
    EXPECT_EQ(FormatSortedRows(ExecOk(*sess, sql)), baseline) << "NLJ: " << sql;
  }

  // 2. Nested uncorrelated scalar subquery inherits outer `enable_indexscan`!
  ExecOk(*sess, "RESET ALL");
  const std::string subq_sql =
      "SELECT id, (SELECT pad FROM t2 WHERE id = 42) FROM t1 WHERE id = 1";
  {
    const std::string plan_on = ExplainText(*sess, subq_sql);
    EXPECT_NE(plan_on.find("IndexScan"), std::string::npos) << plan_on;
    const auto rows_on = FormatSortedRows(ExecOk(*sess, subq_sql));

    ExecOk(*sess, "SET enable_indexscan = off");
    const std::string plan_off = ExplainText(*sess, subq_sql);
    EXPECT_EQ(plan_off.find("IndexScan"), std::string::npos) << plan_off;
    EXPECT_EQ(FormatSortedRows(ExecOk(*sess, subq_sql)), rows_on);
  }

  // 3. `enable_runtime_filter = off` omits `rf_build=` and `rf=` from EXPLAIN.
  ExecOk(*sess, "RESET ALL");
  const std::string rf_sql =
      "SELECT t1.id, t2.id FROM t1 JOIN t2 ON t1.k = t2.k WHERE t1.id <= 10";
  {
    ExecOk(*sess, "SET enable_inlj = off");
    ExecOk(*sess, "SET enable_mergejoin = off");
    const std::string plan_rf_on = ExplainText(*sess, rf_sql);
    EXPECT_NE(plan_rf_on.find("rf_build="), std::string::npos) << plan_rf_on;

    ExecOk(*sess, "SET enable_runtime_filter = off");
    const std::string plan_rf_off = ExplainText(*sess, rf_sql);
    EXPECT_EQ(plan_rf_off.find("rf_build="), std::string::npos) << plan_rf_off;
    EXPECT_EQ(plan_rf_off.find("rf="), std::string::npos) << plan_rf_off;
  }
}

TEST(OptimizerGucTest, PreparedStatementPlanCacheInvalidatesOnOptimizerGucs) {
  auto dir = FreshTestDir("rocksql_opt_guc_plan_cache");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE pc (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*sess, "CREATE INDEX idx_pc_k ON pc(k)");
  ExecOk(*sess,
         "INSERT INTO pc SELECT g, (g % 20) + 1, 'v_' || g::TEXT "
         "FROM generate_series(1, 200) AS g");
  ExecOk(*sess, "ANALYZE pc");

  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");

  ASSERT_TRUE(
      sess->Parse("q_pc", "SELECT id, pad FROM pc WHERE k = $1", {23}).ok());

  auto exec_q = [&](const std::string& param_str) -> PortalExecuteResult {
    EXPECT_TRUE(sess->Bind("p_pc", "q_pc", {0}, {param_str}, {0}).ok());
    auto res = sess->ExecutePortal("p_pc", 0);
    EXPECT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(sess->ClosePortal("p_pc").ok());
    return res.ok() ? res.value() : PortalExecuteResult{};
  };

  // Run 1 & 2: caches Generic Plan with 0 invalidations.
  const auto r1 = exec_q("5");
  const auto r2 = exec_q("5");
  EXPECT_EQ(r1.rows.size(), r2.rows.size());
  auto st = sess->GetPreparedStatementStats("q_pc");
  ASSERT_TRUE(st.has_value());
  EXPECT_TRUE(st->has_cached_generic_plan);
  EXPECT_EQ(st->cache_invalidations, 0u);
  EXPECT_EQ(st->generic_plan_executions, 2u);

  // Flip `enable_indexscan = off` -> invalidates cached Generic Plan!
  ExecOk(*sess, "SET enable_indexscan = off");
  const auto r3 = exec_q("5");
  EXPECT_EQ(r3.rows.size(), r1.rows.size());
  st = sess->GetPreparedStatementStats("q_pc");
  EXPECT_EQ(st->cache_invalidations, 1u);

  // Flip `random_page_cost` -> invalidates again!
  ExecOk(*sess, "SET enable_indexscan = on");
  ExecOk(*sess, "SET random_page_cost = 100");
  const auto r4 = exec_q("5");
  EXPECT_EQ(r4.rows.size(), r1.rows.size());
  st = sess->GetPreparedStatementStats("q_pc");
  EXPECT_EQ(st->cache_invalidations, 2u);

  // Flip `enable_runtime_filter = off` -> invalidates again!
  ExecOk(*sess, "SET enable_runtime_filter = off");
  const auto r5 = exec_q("5");
  EXPECT_EQ(r5.rows.size(), r1.rows.size());
  st = sess->GetPreparedStatementStats("q_pc");
  EXPECT_EQ(st->cache_invalidations, 3u);
}

}  // namespace
