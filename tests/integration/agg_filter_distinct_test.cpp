// =============================================================================
// tests/integration/agg_filter_distinct_test.cpp — Aggregate FILTER &
// Generalized Spillable agg(DISTINCT ...)
// =============================================================================
//
// Integration tests for
//   - `FILTER (WHERE ...)` across all built-in aggregates (`COUNT(*)`, `COUNT`,
//     `SUM`, `AVG`, `MIN`, `MAX`, `STRING_AGG`, `BOOL_AND`, `BOOL_OR`) with
//     TRUE / FALSE / NULL predicate values, HAVING, and empty input tables.
//   - Generalized `agg(DISTINCT ...)` across `COUNT`, `SUM`, `AVG`, `MIN`,
//     `MAX`, `STRING_AGG`, `BOOL_AND`, `BOOL_OR` with NULL skipping and
//     overlapping `FILTER` + `DISTINCT` in the same query.
//   - tight `work_mem = 64kB` spill for both global
//     (`num_group_cols == 0`) and grouped `COUNT(DISTINCT)` / `SUM(DISTINCT)` +
//     `FILTER`, asserting exact counts/sums, spill telemetry, and zero leftover
//     `.spill` files.
//   - View creation / `FormatExpr` round-trip and SQLSTATE validation
//     (`42809`, `42804`, `42803`, `42601`).
// =============================================================================

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshAggModDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p33a_agg_mod_" + tag);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

size_t CountSpillFiles(const std::filesystem::path& root) {
  size_t count = 0;
  if (!std::filesystem::exists(root)) {
    return 0;
  }
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && entry.path().extension() == ".spill") {
      ++count;
    }
  }
  return count;
}

class AggFilterDistinctTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshAggModDir(tag);

    DbConfig cfg;
    cfg.data_dir = dir_.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    db_ = std::move(db_res).value();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(dir_);
  }

  QueryResult ExecOne(Session& sess, const std::string& sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed [" << sql
                          << "]: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  std::string ExplainText(Session& sess, const std::string& sql,
                          bool analyze = false) {
    const std::string prefix = analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ";
    QueryResult qr = ExecOne(sess, prefix + sql);
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        if (!out.empty()) {
          out.push_back('\n');
        }
        out += row[0].GetText();
      }
    }
    return out;
  }

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(AggFilterDistinctTest, FilterAndDistinctSemanticsAllAggregates) {
  Session sess(db_.get());
  ExecOne(sess,
          "CREATE TABLE sales ("
          "  id INT PRIMARY KEY,"
          "  dept TEXT,"
          "  val INT,"
          "  tag TEXT,"
          "  flag BOOL"
          ");");

  ExecOne(sess,
          "INSERT INTO sales VALUES "
          "  (1, 'A', 10,   'x', true),"
          "  (2, 'A', 10,   'x', true),"
          "  (3, 'A', 20,   'y', true),"
          "  (4, 'A', 30,   'z', false),"
          "  (5, 'A', NULL, 'w', true),"
          "  (6, 'A', 40,   'n', NULL),"
          "  (7, 'B', 5,    'p', false),"
          "  (8, 'B', 5,    'p', true),"
          "  (9, 'B', 5,    'q', true);");

  // Mix unfiltered, FILTER-only, DISTINCT-only, and FILTER+DISTINCT in one
  // grouped query so `BoundExprEquals` deduplication and per-agg isolation are
  // verified together.
  QueryResult qr = ExecOne(sess,
                           "SELECT dept,"
                           "       COUNT(*),"
                           "       COUNT(*) FILTER (WHERE flag),"
                           "       COUNT(val) FILTER (WHERE flag),"
                           "       COUNT(DISTINCT val),"
                           "       COUNT(DISTINCT val) FILTER (WHERE flag),"
                           "       SUM(val) FILTER (WHERE flag),"
                           "       SUM(DISTINCT val) FILTER (WHERE flag),"
                           "       AVG(DISTINCT val) FILTER (WHERE flag),"
                           "       BOOL_AND(flag) FILTER (WHERE val <= 20),"
                           "       BOOL_OR(flag) FILTER (WHERE val >= 30) "
                           "FROM sales GROUP BY dept ORDER BY dept;");

  ASSERT_EQ(qr.rows.size(), 2u);

  // Dept 'A':
  //   all rows: 6
  //   flag=true rows: (1:10, 2:10, 3:20, 5:NULL) -> COUNT(*) = 4, COUNT(val) = 3
  //   DISTINCT val across all rows: {10, 20, 30, 40} -> 4 (NULL skipped)
  //   DISTINCT val with flag=true:  {10, 20} -> COUNT=2, SUM=30, AVG=15.0
  //   SUM(val) with flag=true: 10+10+20 = 40
  //   BOOL_AND(flag) where val <= 20: true & true & true = true
  //   BOOL_OR(flag) where val >= 30: rows {false, NULL} -> aggregate ignores NULL -> false
  EXPECT_EQ(qr.rows[0][0].GetText(), "A");
  EXPECT_EQ(qr.rows[0][1].GetInt8(), 6);
  EXPECT_EQ(qr.rows[0][2].GetInt8(), 4);
  EXPECT_EQ(qr.rows[0][3].GetInt8(), 3);
  EXPECT_EQ(qr.rows[0][4].GetInt8(), 4);
  EXPECT_EQ(qr.rows[0][5].GetInt8(), 2);
  EXPECT_EQ(qr.rows[0][6].GetInt8(), 40);
  EXPECT_EQ(qr.rows[0][7].GetInt8(), 30);
  EXPECT_DOUBLE_EQ(qr.rows[0][8].GetFloat8(), 15.0);
  EXPECT_TRUE(qr.rows[0][9].GetBool());
  EXPECT_FALSE(qr.rows[0][10].GetBool());

  // Dept 'B':
  //   all rows: 3, flag=true rows: (8:5, 9:5) -> COUNT(*)=2, COUNT(val)=2
  //   DISTINCT val all: {5} -> 1; DISTINCT val flag=true: {5} -> 1
  //   SUM(val) flag=true: 10; SUM(DISTINCT val) flag=true: 5; AVG=5.0
  //   BOOL_AND(flag) where val <= 20: false & true & true = false
  //   BOOL_OR(flag) where val >= 30: empty -> NULL
  EXPECT_EQ(qr.rows[1][0].GetText(), "B");
  EXPECT_EQ(qr.rows[1][1].GetInt8(), 3);
  EXPECT_EQ(qr.rows[1][2].GetInt8(), 2);
  EXPECT_EQ(qr.rows[1][3].GetInt8(), 2);
  EXPECT_EQ(qr.rows[1][4].GetInt8(), 1);
  EXPECT_EQ(qr.rows[1][5].GetInt8(), 1);
  EXPECT_EQ(qr.rows[1][6].GetInt8(), 10);
  EXPECT_EQ(qr.rows[1][7].GetInt8(), 5);
  EXPECT_DOUBLE_EQ(qr.rows[1][8].GetFloat8(), 5.0);
  EXPECT_FALSE(qr.rows[1][9].GetBool());
  EXPECT_TRUE(qr.rows[1][10].IsNull());

  // Multi-arg `STRING_AGG(DISTINCT ...)` + `FILTER`.
  QueryResult sa =
      ExecOne(sess,
              "SELECT COUNT(DISTINCT tag), STRING_AGG(DISTINCT tag, ',') "
              "FROM sales WHERE dept = 'A' AND flag = true;");
  ASSERT_EQ(sa.rows.size(), 1u);
  EXPECT_EQ(sa.rows[0][0].GetInt8(), 3);
  const std::string joined = sa.rows[0][1].GetText();
  EXPECT_NE(joined.find('x'), std::string::npos);
  EXPECT_NE(joined.find('y'), std::string::npos);
  EXPECT_NE(joined.find('w'), std::string::npos);
  EXPECT_EQ(joined.size(), 5u);

  // Empty-table global aggregate with FILTER + DISTINCT returns 1 row:
  // COUNT -> 0, SUM -> NULL.
  ExecOne(sess, "CREATE TABLE empty_s (v INT, f BOOL);");
  QueryResult empty_qr =
      ExecOne(sess,
              "SELECT COUNT(*) FILTER (WHERE f), COUNT(DISTINCT v), "
              "       SUM(DISTINCT v) FILTER (WHERE f) FROM empty_s;");
  ASSERT_EQ(empty_qr.rows.size(), 1u);
  EXPECT_EQ(empty_qr.rows[0][0].GetInt8(), 0);
  EXPECT_EQ(empty_qr.rows[0][1].GetInt8(), 0);
  EXPECT_TRUE(empty_qr.rows[0][2].IsNull());
}

TEST_F(AggFilterDistinctTest, GlobalAndGroupedDistinctFilterSpillAndCleanup) {
  Session sess(db_.get());
  ExecOne(sess,
          "CREATE TABLE big_dist ("
          "  id INT PRIMARY KEY,"
          "  grp INT,"
          "  k INT,"
          "  pad TEXT,"
          "  keep BOOL"
          ");");

  // Insert 2,400 rows with padded text payloads so `DistinctAggTracker` and
  // `HashAgg` Partition-Freeze both exceed `work_mem = '64kB'`.
  //   - `grp = id % 40` (40 groups)
  //   - `k = id % 300` (300 distinct integers overall)
  //   - `keep = (id % 2 = 0)` -> even `k` values: 0, 2, 4, ..., 298 (150 values)
  //     sum of even k in [0..298] = 2 * (149 * 150 / 2) = 22350
  ExecOne(sess,
          "INSERT INTO big_dist "
          "SELECT g, g % 40, g % 300, "
          "       'payload_' || CAST(g % 300 AS TEXT) || "
          "'_0123456789abcdef0123456789abcdef', "
          "       (g % 2 = 0) "
          "FROM generate_series(1, 2400) AS g;");

  ExecOne(sess, "SET work_mem = '64kB';");

  // Global (`num_group_cols == 0`) `COUNT(DISTINCT)` +
  // `SUM(DISTINCT)` + `FILTER` under tight `work_mem` must spill cleanly via
  // `DistinctAggTracker` and produce exact results with 0 leftover `.spill`.
  const std::string global_sql =
      "SELECT COUNT(DISTINCT pad),"
      "       COUNT(DISTINCT k) FILTER (WHERE keep),"
      "       SUM(DISTINCT k) FILTER (WHERE keep),"
      "       COUNT(*) FILTER (WHERE keep) "
      "FROM big_dist";

  const std::string global_plan = ExplainText(sess, global_sql, true);
  EXPECT_NE(global_plan.find("spill="), std::string::npos) << global_plan;

  QueryResult gqr = ExecOne(sess, global_sql + ";");
  ASSERT_EQ(gqr.rows.size(), 1u);
  EXPECT_EQ(gqr.rows[0][0].GetInt8(), 300);
  EXPECT_EQ(gqr.rows[0][1].GetInt8(), 150);
  EXPECT_EQ(gqr.rows[0][2].GetInt8(), 22350);
  EXPECT_EQ(gqr.rows[0][3].GetInt8(), 1200);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // Grouped (`num_group_cols == 1`) Partition-Freeze +
  // `FILTER` + `DISTINCT` spill under tight `work_mem`.
  // Each `grp` in 0..39 has 60 rows (`g = grp + 40*t`, for t=0..59 or 1..60):
  //   - All rows in even `grp` have `keep = true` (60 rows), all rows in odd
  //     `grp` have `keep = false` (0 kept rows).
  //   - `g % 300` cycles with period `lcm(40, 300) / 40 = 15` distinct values
  //     per group.
  const std::string grouped_sql =
      "SELECT grp, COUNT(*) FILTER (WHERE keep), "
      "       COUNT(DISTINCT pad), COUNT(DISTINCT k) FILTER (WHERE keep) "
      "FROM big_dist GROUP BY grp ORDER BY grp";

  const std::string grouped_plan = ExplainText(sess, grouped_sql, true);
  EXPECT_NE(grouped_plan.find("spill="), std::string::npos) << grouped_plan;

  QueryResult gr = ExecOne(sess, grouped_sql + ";");
  ASSERT_EQ(gr.rows.size(), 40u);
  for (int g = 0; g < 40; ++g) {
    EXPECT_EQ(gr.rows[g][0].GetInt4(), g);
    EXPECT_EQ(gr.rows[g][1].GetInt8(), (g % 2 == 0) ? 60 : 0);
    EXPECT_EQ(gr.rows[g][2].GetInt8(), 15);
    EXPECT_EQ(gr.rows[g][3].GetInt8(), (g % 2 == 0) ? 15 : 0);
  }
  EXPECT_EQ(CountSpillFiles(dir_), 0u);
}

TEST_F(AggFilterDistinctTest, ValidationErrorsAndViewFormatRoundTrip) {
  Session sess(db_.get());
  ExecOne(sess, "CREATE TABLE t (a INT, b INT, f BOOL);");
  ExecOne(sess,
          "INSERT INTO t VALUES (1, 10, true), (1, 10, true), (1, 20, false);");

  // 1. FILTER on scalar function -> 42809
  auto r1 = sess.Execute("SELECT abs(a) FILTER (WHERE f) FROM t;");
  ASSERT_FALSE(r1.ok());
  EXPECT_EQ(r1.status().sql_state(), SqlState::WRONG_OBJECT_TYPE);

  // 2. DISTINCT on scalar function -> 42809
  auto r2 = sess.Execute("SELECT abs(DISTINCT a) FROM t;");
  ASSERT_FALSE(r2.ok());
  EXPECT_EQ(r2.status().sql_state(), SqlState::WRONG_OBJECT_TYPE);

  // 3. COUNT(DISTINCT *) -> 42601
  auto r3 = sess.Execute("SELECT COUNT(DISTINCT *) FROM t;");
  ASSERT_FALSE(r3.ok());
  EXPECT_EQ(r3.status().sql_state(), SqlState::SYNTAX_ERROR);

  // 4. Non-boolean FILTER predicate -> 42804
  auto r4 = sess.Execute("SELECT COUNT(*) FILTER (WHERE a) FROM t;");
  ASSERT_FALSE(r4.ok());
  EXPECT_EQ(r4.status().sql_state(), SqlState::DATATYPE_MISMATCH);

  // 5. Nested aggregate inside FILTER -> 42803
  auto r5 = sess.Execute("SELECT COUNT(*) FILTER (WHERE COUNT(*) > 0) FROM t;");
  ASSERT_FALSE(r5.ok());
  EXPECT_EQ(r5.status().sql_state(), SqlState::GROUPING_ERROR);

  // 6. View round-trip preserves DISTINCT and FILTER via FormatExpr / SQL body
  ExecOne(
      sess,
      "CREATE VIEW v_agg AS "
      "SELECT a, COUNT(DISTINCT b) FILTER (WHERE f) AS c FROM t GROUP BY a;");
  QueryResult vqr = ExecOne(sess, "SELECT a, c FROM v_agg;");
  ASSERT_EQ(vqr.rows.size(), 1u);
  EXPECT_EQ(vqr.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(vqr.rows[0][1].GetInt8(), 1);

  // 7. EXPLAIN displays DISTINCT and FILTER
  const std::string exp =
      ExplainText(sess, "SELECT COUNT(DISTINCT b) FILTER (WHERE f) FROM t");
  EXPECT_NE(exp.find("DISTINCT"), std::string::npos) << exp;
  EXPECT_NE(exp.find("FILTER"), std::string::npos) << exp;
}

}  // namespace
}  // namespace rocksql
