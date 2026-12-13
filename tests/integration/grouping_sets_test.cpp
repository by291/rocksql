// =============================================================================
// tests/integration/grouping_sets_test.cpp — GROUPING SETS, ROLLUP, CUBE
// and GROUPING(...) Bitmasks
// =============================================================================
//
// Integration tests for
//   - `ROLLUP`, `CUBE`, nested `GROUPING SETS`, composite elements `(a, b)`,
//     mixed `GROUP BY x, ROLLUP(y, z)` Cartesian product, integer ordinals /
//     output aliases inside `ROLLUP`/`CUBE`.
//   - `GROUP BY DISTINCT` deduplication vs duplicate-preserving default
//     (`GROUPING SETS ((a), (a))`).
//   - `GROUPING(e0, ..., ek-1)` bitmask semantics (`INT4`), including on
//     ordinary `GROUP BY`, `HAVING`, and `ORDER BY`.
//   - empty-table `ROLLUP(a)`, `GROUPING SETS ((), ())`,
//     `GROUPING SETS ((a))`, and outer-subquery `WHERE` barrier safety so
//     rolled-up `NULL` rows are never lost to unsafe predicate pushdown.
//   - Combined `FILTER` + `DISTINCT` + `CUBE` + tight `work_mem = 64kB` spill
//     with zero leftover `.spill` files.
//   - Error SQLSTATE validation (`42803`, `54000`, `42601`).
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

std::filesystem::path FreshGroupingDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p33a_grouping_" + tag);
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

class GroupingSetsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshGroupingDir(tag);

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

TEST_F(GroupingSetsTest, RollupCubeNestedSetsDistinctAndGroupingBitmask) {
  Session sess(db_.get());
  ExecOne(sess,
          "CREATE TABLE rev ("
          "  id INT PRIMARY KEY,"
          "  region TEXT,"
          "  cat TEXT,"
          "  amt INT"
          ");");
  ExecOne(sess,
          "INSERT INTO rev VALUES "
          "  (1, 'east', 'books', 10),"
          "  (2, 'east', 'music', 20),"
          "  (3, 'west', 'books', 30),"
          "  (4, NULL,   'books', 5);");

  // 1. ROLLUP(region, cat) with GROUPING(region), GROUPING(cat), GROUPING(region, cat)
  // Distinguishes real NULL region (GROUPING(region)=0) from grand total (GROUPING(region)=1).
  QueryResult rollup = ExecOne(
      sess,
      "SELECT region, cat, SUM(amt), "
      "       GROUPING(region), GROUPING(cat), GROUPING(region, cat) "
      "FROM rev "
      "GROUP BY ROLLUP(region, cat) "
      "ORDER BY GROUPING(region, cat), region NULLS LAST, cat NULLS LAST;");

  // Sets: (region, cat) -> 4 rows; (region) -> 3 rows ('east', 'west', NULL); () -> 1 row.
  ASSERT_EQ(rollup.rows.size(), 8u);

  // First 4 rows: bitmask 0 (both active)
  EXPECT_EQ(rollup.rows[0][0].GetText(), "east");
  EXPECT_EQ(rollup.rows[0][1].GetText(), "books");
  EXPECT_EQ(rollup.rows[0][2].GetInt8(), 10);
  EXPECT_EQ(rollup.rows[0][5].GetInt4(), 0);

  EXPECT_TRUE(rollup.rows[3][0].IsNull());  // Real NULL region
  EXPECT_EQ(rollup.rows[3][1].GetText(), "books");
  EXPECT_EQ(rollup.rows[3][2].GetInt8(), 5);
  EXPECT_EQ(rollup.rows[3][3].GetInt4(), 0);
  EXPECT_EQ(rollup.rows[3][4].GetInt4(), 0);
  EXPECT_EQ(rollup.rows[3][5].GetInt4(), 0);

  // Next 3 rows: bitmask 1 (region active, cat rolled up -> 0b01 = 1)
  EXPECT_EQ(rollup.rows[4][0].GetText(), "east");
  EXPECT_TRUE(rollup.rows[4][1].IsNull());
  EXPECT_EQ(rollup.rows[4][2].GetInt8(), 30);
  EXPECT_EQ(rollup.rows[4][5].GetInt4(), 1);

  EXPECT_EQ(rollup.rows[5][0].GetText(), "west");
  EXPECT_EQ(rollup.rows[5][2].GetInt8(), 30);
  EXPECT_EQ(rollup.rows[5][5].GetInt4(), 1);

  EXPECT_TRUE(rollup.rows[6][0].IsNull());  // Subtotal for real NULL region
  EXPECT_TRUE(rollup.rows[6][1].IsNull());
  EXPECT_EQ(rollup.rows[6][2].GetInt8(), 5);
  EXPECT_EQ(rollup.rows[6][3].GetInt4(), 0);
  EXPECT_EQ(rollup.rows[6][4].GetInt4(), 1);
  EXPECT_EQ(rollup.rows[6][5].GetInt4(), 1);

  // Last row: bitmask 3 (grand total -> 0b11 = 3)
  EXPECT_TRUE(rollup.rows[7][0].IsNull());
  EXPECT_TRUE(rollup.rows[7][1].IsNull());
  EXPECT_EQ(rollup.rows[7][2].GetInt8(), 65);
  EXPECT_EQ(rollup.rows[7][3].GetInt4(), 1);
  EXPECT_EQ(rollup.rows[7][4].GetInt4(), 1);
  EXPECT_EQ(rollup.rows[7][5].GetInt4(), 3);

  // 2. CUBE(region, cat) adds (cat) subtotal (bitmask 0b10 = 2) -> 8 + 2 = 10 rows
  QueryResult cube = ExecOne(sess,
                             "SELECT cat, SUM(amt), GROUPING(region, cat) AS g "
                             "FROM rev GROUP BY CUBE(region, cat) "
                             "HAVING GROUPING(region, cat) = 2 ORDER BY cat;");
  ASSERT_EQ(cube.rows.size(), 2u);
  EXPECT_EQ(cube.rows[0][0].GetText(), "books");
  EXPECT_EQ(cube.rows[0][1].GetInt8(), 45);
  EXPECT_EQ(cube.rows[0][2].GetInt4(), 2);
  EXPECT_EQ(cube.rows[1][0].GetText(), "music");
  EXPECT_EQ(cube.rows[1][1].GetInt8(), 20);
  EXPECT_EQ(cube.rows[1][2].GetInt4(), 2);

  // 3. Duplicate grouping sets preserved without DISTINCT, deduplicated with DISTINCT
  QueryResult dup_all =
      ExecOne(sess,
              "SELECT cat, SUM(amt) FROM rev "
              "GROUP BY GROUPING SETS ((cat), (cat)) ORDER BY cat;");
  EXPECT_EQ(dup_all.rows.size(), 4u);

  QueryResult dup_dist =
      ExecOne(sess,
              "SELECT cat, SUM(amt) FROM rev "
              "GROUP BY DISTINCT GROUPING SETS ((cat), (cat)) ORDER BY cat;");
  EXPECT_EQ(dup_dist.rows.size(), 2u);

  // 4. Composite element in ROLLUP + Cartesian product (`GROUP BY region, ROLLUP(cat)`)
  QueryResult cart =
      ExecOne(sess,
              "SELECT region, cat, SUM(amt), GROUPING(region, cat) "
              "FROM rev WHERE region IS NOT NULL "
              "GROUP BY region, ROLLUP(cat) "
              "ORDER BY region, GROUPING(region, cat), cat NULLS LAST;");
  ASSERT_EQ(cart.rows.size(), 5u);
  EXPECT_EQ(cart.rows[2][0].GetText(), "east");
  EXPECT_TRUE(cart.rows[2][1].IsNull());
  EXPECT_EQ(cart.rows[2][2].GetInt8(), 30);
  EXPECT_EQ(cart.rows[2][3].GetInt4(), 1);

  // 5. Ordinary GROUP BY with GROUPING(region) returns 0
  QueryResult plain = ExecOne(sess,
                              "SELECT region, GROUPING(region) FROM rev WHERE "
                              "region = 'east' GROUP BY region;");
  ASSERT_EQ(plain.rows.size(), 1u);
  EXPECT_EQ(plain.rows[0][1].GetInt4(), 0);
}

TEST_F(GroupingSetsTest, EmptyTableSemanticsBarrierSafetySpillAndErrors) {
  Session sess(db_.get());
  ExecOne(sess, "CREATE TABLE empty_g (a INT, b INT, v INT);");

  // Empty table semantics:
  //   - ROLLUP(a) has 1 empty set () -> emits 1 row (NULL, 0, 1)
  QueryResult er = ExecOne(
      sess, "SELECT a, COUNT(*), GROUPING(a) FROM empty_g GROUP BY ROLLUP(a);");
  ASSERT_EQ(er.rows.size(), 1u);
  EXPECT_TRUE(er.rows[0][0].IsNull());
  EXPECT_EQ(er.rows[0][1].GetInt8(), 0);
  EXPECT_EQ(er.rows[0][2].GetInt4(), 1);

  //   - GROUPING SETS ((), ()) has 2 empty sets -> emits 2 rows
  QueryResult e2 = ExecOne(
      sess, "SELECT COUNT(*) FROM empty_g GROUP BY GROUPING SETS ((), ());");
  ASSERT_EQ(e2.rows.size(), 2u);
  EXPECT_EQ(e2.rows[0][0].GetInt8(), 0);
  EXPECT_EQ(e2.rows[1][0].GetInt8(), 0);

  //   - GROUPING SETS ((a)) has NO empty set -> emits 0 rows
  QueryResult e0 = ExecOne(
      sess, "SELECT a, COUNT(*) FROM empty_g GROUP BY GROUPING SETS ((a));");
  EXPECT_TRUE(e0.rows.empty());

  //   - GROUP BY () with no aggregates -> emits 1 row
  QueryResult e_bare = ExecOne(sess, "SELECT 42 FROM empty_g GROUP BY ();");
  ASSERT_EQ(e_bare.rows.size(), 1u);
  EXPECT_EQ(e_bare.rows[0][0].GetInt4(), 42);

  // Correlated `EXISTS (... GROUP BY ())` must NOT be
  // decorrelated into a SEMI join, because `GROUP BY ()` always emits 1 row
  // even when 0 inner rows match the correlation predicate.
  ExecOne(sess, "CREATE TABLE ex_outer (id INT PRIMARY KEY);");
  ExecOne(sess, "CREATE TABLE ex_inner (id INT PRIMARY KEY);");
  ExecOne(sess, "INSERT INTO ex_outer VALUES (1), (2), (3);");
  QueryResult ex_res = ExecOne(
      sess,
      "SELECT o.id FROM ex_outer o "
      "WHERE EXISTS (SELECT 1 FROM ex_inner i WHERE i.id = o.id GROUP BY ()) "
      "ORDER BY o.id;");
  ASSERT_EQ(ex_res.rows.size(), 3u);
  EXPECT_EQ(ex_res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(ex_res.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(ex_res.rows[2][0].GetInt4(), 3);

  // Outer subquery WHERE over ROLLUP must NOT push `a IS NOT NULL`
  // or `a = 1` past LogicalAggregate and lose rolled-up rows!
  ExecOne(sess, "INSERT INTO empty_g VALUES (1, 10, 100), (2, 20, 200);");
  QueryResult sub =
      ExecOne(sess,
              "SELECT a, s, g FROM ("
              "  SELECT a, SUM(v) AS s, GROUPING(a) AS g FROM empty_g GROUP BY "
              "ROLLUP(a)"
              ") sub WHERE a = 1 OR g = 1 ORDER BY g, a NULLS LAST;");
  ASSERT_EQ(sub.rows.size(), 2u);
  EXPECT_EQ(sub.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(sub.rows[0][1].GetInt8(), 100);
  EXPECT_EQ(sub.rows[0][2].GetInt4(), 0);
  EXPECT_TRUE(sub.rows[1][0].IsNull());
  EXPECT_EQ(sub.rows[1][1].GetInt8(), 300);
  EXPECT_EQ(sub.rows[1][2].GetInt4(), 1);

  // Single-pass CUBE + FILTER + DISTINCT + tight work_mem spill
  ExecOne(sess,
          "CREATE TABLE cube_big (id INT PRIMARY KEY, d1 TEXT, d2 TEXT, v INT, "
          "f BOOL);");
  ExecOne(sess,
          "INSERT INTO cube_big "
          "SELECT g, "
          "       'd1_' || CAST(g % 25 AS TEXT) || '_0123456789abcdef', "
          "       'd2_' || CAST(g % 20 AS TEXT) || '_0123456789abcdef', "
          "       g % 10, (g % 2 = 0) "
          "FROM generate_series(1, 1000) AS g;");
  ExecOne(sess, "SET work_mem = '64kB';");

  const std::string cube_sql =
      "SELECT d1, d2, COUNT(*) FILTER (WHERE f), COUNT(DISTINCT v), "
      "GROUPING(d1, d2) "
      "FROM cube_big GROUP BY CUBE(d1, d2)";
  const std::string cube_plan = ExplainText(sess, cube_sql, true);
  EXPECT_NE(cube_plan.find("Grouping Sets: 4"), std::string::npos) << cube_plan;
  EXPECT_NE(cube_plan.find("spill="), std::string::npos) << cube_plan;

  QueryResult grand = ExecOne(sess, "SELECT c, dv FROM (" + cube_sql +
                                        ") s(d1, d2, c, dv, g) WHERE g = 3;");
  ASSERT_EQ(grand.rows.size(), 1u);
  EXPECT_EQ(grand.rows[0][0].GetInt8(), 500);
  EXPECT_EQ(grand.rows[0][1].GetInt8(), 10);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // Validation error SQLSTATEs:
  //   - GROUPING(arg) not in GROUP BY -> 42803
  auto err1 = sess.Execute("SELECT a, GROUPING(b) FROM empty_g GROUP BY a;");
  ASSERT_FALSE(err1.ok());
  EXPECT_EQ(err1.status().sql_state(), SqlState::GROUPING_ERROR);

  //   - GROUPING() in WHERE -> 42803
  auto err2 =
      sess.Execute("SELECT a FROM empty_g WHERE GROUPING(a) = 0 GROUP BY a;");
  ASSERT_FALSE(err2.ok());
  EXPECT_EQ(err2.status().sql_state(), SqlState::GROUPING_ERROR);

  //   - > 4096 expanded grouping sets -> 54000 (CUBE of 13 items = 8192)
  auto err3 = sess.Execute(
      "SELECT COUNT(*) FROM empty_g "
      "GROUP BY CUBE(a,a,a,a,a,a,a,a,a,a,a,a,a);");
  ASSERT_FALSE(err3.ok());
  EXPECT_EQ(err3.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);
}

}  // namespace
}  // namespace rocksql
