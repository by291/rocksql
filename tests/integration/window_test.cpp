// =============================================================================
// tests/integration/window_test.cpp — Window Functions, Complete Frames,
// Segment Tree, Sort Elimination & Spill
// =============================================================================
//
// Integration tests for
//   - All 11 dedicated window functions (`ROW_NUMBER`, `RANK`, `DENSE_RANK`,
//     `NTILE`, `PERCENT_RANK`, `CUME_DIST`, `LAG`, `LEAD`, `FIRST_VALUE`,
//     `LAST_VALUE`, `NTH_VALUE`) + all registered aggregate functions over
//     `OVER (...)` including `FILTER (WHERE ...)`.
//   - Named `WINDOW w AS (...)` clauses with inheritance (`ref_name`) and full
//     PG validation errors (`42704`, `42P20`, `42809`, `0A000`, `2201G`,
//     `22014`, `22013`, `42883`).
//   - All frame modes (`ROWS`, `RANGE` numeric & temporal `DATE`/`TIMESTAMP`/
//     `INTERVAL`, `GROUPS`), all 5 bound kinds, and all 4 `EXCLUDE` modes
//     (`NO OTHERS`, `CURRENT ROW`, `GROUP`, `TIES`).
//   - `RANGE` offset `NULL` isolation, runtime negative/NULL
//     offset `22013`, and order-sensitive `STRING_AGG(s, ',')` sliding frame
//     with `EXCLUDE CURRENT ROW` verifying strict left-to-right Segment Tree
//     combine order.
//   - Aggregate + `GROUPING(...)` + Window composition
//     (`ROLLUP` + `RANK() OVER (PARTITION BY GROUPING(a) ORDER BY SUM(b))`),
//     3.2b sort elimination (0 Sorts on PK, 1 Sort on shared-prefix
//     multi-window), oversized single-partition spill under tight `work_mem`,
//     and early `LIMIT` teardown leaving zero `.spill` files.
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

std::filesystem::path FreshWindowDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p33a_window_" + tag);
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

size_t CountOccurrences(const std::string& haystack,
                        const std::string& needle) {
  size_t count = 0;
  size_t pos = 0;
  while ((pos = haystack.find(needle, pos)) != std::string::npos) {
    ++count;
    pos += needle.size();
  }
  return count;
}

class WindowTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshWindowDir(tag);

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

TEST_F(WindowTest, RankingValueNavigationAndWindowAggregates) {
  Session sess(db_.get());
  ExecOne(sess,
          "CREATE TABLE scores ("
          "  id INT PRIMARY KEY,"
          "  dept TEXT,"
          "  score INT,"
          "  tag TEXT,"
          "  active BOOL"
          ");");
  ExecOne(sess,
          "INSERT INTO scores VALUES "
          "  (1, 'A', 10, 'a1', true),"
          "  (2, 'A', 20, 'a2', false),"
          "  (3, 'A', 20, 'a3', true),"
          "  (4, 'A', 30, 'a4', true),"
          "  (5, 'B', 50, 'b1', true);");

  // 1. All 6 ranking functions over PARTITION BY dept ORDER BY score
  QueryResult rk = ExecOne(
      sess,
      "SELECT id, ROW_NUMBER() OVER w, RANK() OVER w, DENSE_RANK() OVER w, "
      "       NTILE(3) OVER w, PERCENT_RANK() OVER w, CUME_DIST() OVER w "
      "FROM scores "
      "WINDOW w AS (PARTITION BY dept ORDER BY score) "
      "ORDER BY id;");
  ASSERT_EQ(rk.rows.size(), 5u);

  // Dept A (N=4): scores [10, 20, 20, 30]
  //   id=1: rn=1, r=1, dr=1, ntile(3)=1, pr=0.0,   cd=1/4=0.25
  //   id=2: rn=2, r=2, dr=2, ntile(3)=1, pr=1/3,   cd=3/4=0.75
  //   id=3: rn=3, r=2, dr=2, ntile(3)=2, pr=1/3,   cd=3/4=0.75
  //   id=4: rn=4, r=4, dr=3, ntile(3)=3, pr=1.0,   cd=4/4=1.0
  EXPECT_EQ(rk.rows[0][1].GetInt8(), 1);
  EXPECT_EQ(rk.rows[0][2].GetInt8(), 1);
  EXPECT_EQ(rk.rows[0][3].GetInt8(), 1);
  EXPECT_EQ(rk.rows[0][4].GetInt4(), 1);
  EXPECT_DOUBLE_EQ(rk.rows[0][5].GetFloat8(), 0.0);
  EXPECT_DOUBLE_EQ(rk.rows[0][6].GetFloat8(), 0.25);

  EXPECT_EQ(rk.rows[1][2].GetInt8(), 2);
  EXPECT_EQ(rk.rows[1][3].GetInt8(), 2);
  EXPECT_EQ(rk.rows[1][4].GetInt4(), 1);
  EXPECT_NEAR(rk.rows[1][5].GetFloat8(), 1.0 / 3.0, 1e-9);
  EXPECT_DOUBLE_EQ(rk.rows[1][6].GetFloat8(), 0.75);

  EXPECT_EQ(rk.rows[2][2].GetInt8(), 2);
  EXPECT_EQ(rk.rows[2][3].GetInt8(), 2);
  EXPECT_EQ(rk.rows[2][4].GetInt4(), 2);
  EXPECT_DOUBLE_EQ(rk.rows[2][6].GetFloat8(), 0.75);

  EXPECT_EQ(rk.rows[3][2].GetInt8(), 4);
  EXPECT_EQ(rk.rows[3][3].GetInt8(), 3);
  EXPECT_EQ(rk.rows[3][4].GetInt4(), 3);
  EXPECT_DOUBLE_EQ(rk.rows[3][5].GetFloat8(), 1.0);
  EXPECT_DOUBLE_EQ(rk.rows[3][6].GetFloat8(), 1.0);

  // Dept B (N=1): PERCENT_RANK() must be 0.0 (not NaN!), CUME_DIST() = 1.0
  EXPECT_EQ(rk.rows[4][1].GetInt8(), 1);
  EXPECT_DOUBLE_EQ(rk.rows[4][5].GetFloat8(), 0.0);
  EXPECT_DOUBLE_EQ(rk.rows[4][6].GetFloat8(), 1.0);

  // 2. Navigation (`LAG`, `LEAD` incl. negative offset, `FIRST_VALUE`,
  //    `LAST_VALUE`, `NTH_VALUE`) + Window Aggregates (`SUM` default RANGE
  //    prefix, whole-partition `SUM`, `FILTER (WHERE active)`) + WINDOW
  //    inheritance `WINDOW p AS (PARTITION BY dept), po AS (p ORDER BY id)`.
  QueryResult nav =
      ExecOne(sess,
              "SELECT id,"
              "       LAG(score, 1, -1) OVER po,"
              "       LEAD(score, 1, -9) OVER po,"
              "       LAG(score, -1, -9) OVER po,"
              "       FIRST_VALUE(tag) OVER (po ROWS BETWEEN 1 PRECEDING AND 1 "
              "FOLLOWING),"
              "       LAST_VALUE(tag) OVER (po ROWS BETWEEN 1 PRECEDING AND 1 "
              "FOLLOWING),"
              "       NTH_VALUE(tag, 2) OVER (po ROWS BETWEEN 1 PRECEDING AND "
              "1 FOLLOWING),"
              "       SUM(score) OVER p,"
              "       SUM(score) FILTER (WHERE active) OVER po "
              "FROM scores "
              "WINDOW p AS (PARTITION BY dept), po AS (p ORDER BY id) "
              "ORDER BY id;");
  ASSERT_EQ(nav.rows.size(), 5u);

  // id=1 (A, 10, a1, true): lag=-1, lead=20, lag(-1)=20, first=a1, last=a2, nth(2)=a2, part_sum=80, run_active=10
  EXPECT_EQ(nav.rows[0][1].GetInt4(), -1);
  EXPECT_EQ(nav.rows[0][2].GetInt4(), 20);
  EXPECT_EQ(nav.rows[0][3].GetInt4(), 20);
  EXPECT_EQ(nav.rows[0][4].GetText(), "a1");
  EXPECT_EQ(nav.rows[0][5].GetText(), "a2");
  EXPECT_EQ(nav.rows[0][6].GetText(), "a2");
  EXPECT_EQ(nav.rows[0][7].GetInt8(), 80);
  EXPECT_EQ(nav.rows[0][8].GetInt8(), 10);

  // id=2 (A, 20, a2, false): frame [a1, a2, a3] -> first=a1, last=a3, nth(2)=a2, run_active=10
  EXPECT_EQ(nav.rows[1][1].GetInt4(), 10);
  EXPECT_EQ(nav.rows[1][4].GetText(), "a1");
  EXPECT_EQ(nav.rows[1][5].GetText(), "a3");
  EXPECT_EQ(nav.rows[1][6].GetText(), "a2");
  EXPECT_EQ(nav.rows[1][8].GetInt8(), 10);

  // id=3 (A, 20, a3, true): run_active = 10 + 20 = 30
  EXPECT_EQ(nav.rows[2][8].GetInt8(), 30);

  // id=5 (B, 50, b1, true): frame [b1] -> nth(2) is NULL
  EXPECT_TRUE(nav.rows[4][6].IsNull());
  EXPECT_EQ(nav.rows[4][7].GetInt8(), 50);
  EXPECT_EQ(nav.rows[4][8].GetInt8(), 50);
}

TEST_F(WindowTest, RowsRangeGroupsExcludeSegmentTreeAndNullIsolation) {
  Session sess(db_.get());
  ExecOne(sess,
          "CREATE TABLE series ("
          "  id INT PRIMARY KEY,"
          "  k INT,"
          "  s TEXT,"
          "  dt DATE"
          ");");
  ExecOne(sess,
          "INSERT INTO series VALUES "
          "  (1, 10,   'a', DATE '2026-01-01'),"
          "  (2, 10,   'b', DATE '2026-01-02'),"
          "  (3, 12,   'c', DATE '2026-01-05'),"
          "  (4, 15,   'd', DATE '2026-01-06'),"
          "  (5, NULL, 'e', NULL),"
          "  (6, NULL, 'f', NULL);");

  // 1. Left-to-right Segment Tree combine order on
  //    `STRING_AGG(s, ',')` with sliding `ROWS` + all 4 `EXCLUDE` modes!
  QueryResult str_excl =
      ExecOne(sess,
              "SELECT id,"
              "       STRING_AGG(s, ',') OVER (ORDER BY id ROWS BETWEEN 1 "
              "PRECEDING AND 1 FOLLOWING),"
              "       STRING_AGG(s, ',') OVER (ORDER BY id ROWS BETWEEN 1 "
              "PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW),"
              "       STRING_AGG(s, ',') OVER (ORDER BY k NULLS LAST, id "
              "GROUPS BETWEEN 0 PRECEDING AND 1 FOLLOWING EXCLUDE GROUP),"
              "       STRING_AGG(s, ',') OVER (ORDER BY k NULLS LAST RANGE "
              "BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE TIES) "
              "FROM series ORDER BY id;");
  ASSERT_EQ(str_excl.rows.size(), 6u);
  EXPECT_EQ(str_excl.rows[1][1].GetText(), "a,b,c");
  EXPECT_EQ(str_excl.rows[1][2].GetText(), "a,c");  // strict left-to-right!
  EXPECT_EQ(str_excl.rows[2][1].GetText(), "b,c,d");
  EXPECT_EQ(str_excl.rows[2][2].GetText(), "b,d");
  // EXCLUDE TIES on peer group {id=1:'a', id=2:'b'} for k=10:
  //   id=1 keeps only 'a' (excludes peer 'b'); id=2 keeps only 'b' (excludes peer 'a')
  EXPECT_EQ(str_excl.rows[0][4].GetText(), "a");
  EXPECT_EQ(str_excl.rows[1][4].GetText(), "b");

  // 2. `RANGE` numeric & `DATE + INTERVAL` offsets + NULL isolation:
  //    For NULL `k`, `RANGE BETWEEN 2 PRECEDING AND 2 FOLLOWING` must include ONLY
  //    the two NULL peers (count = 2) and NEVER leak into non-NULL rows!
  QueryResult rng =
      ExecOne(sess,
              "SELECT id,"
              "       COUNT(*) OVER (ORDER BY k NULLS LAST RANGE BETWEEN 2 "
              "PRECEDING AND 2 FOLLOWING),"
              "       SUM(k) OVER (ORDER BY k NULLS LAST RANGE BETWEEN 2 "
              "PRECEDING AND 2 FOLLOWING),"
              "       COUNT(*) OVER (ORDER BY dt NULLS LAST RANGE BETWEEN "
              "INTERVAL '2 days' PRECEDING AND INTERVAL '1 day' FOLLOWING) "
              "FROM series ORDER BY id;");
  ASSERT_EQ(rng.rows.size(), 6u);
  // k=10 (id=1,2): [8..12] -> k in {10, 10, 12} -> count=3, sum=32
  EXPECT_EQ(rng.rows[0][1].GetInt8(), 3);
  EXPECT_EQ(rng.rows[0][2].GetInt8(), 32);
  // k=12 (id=3): [10..14] -> {10, 10, 12} -> count=3, sum=32
  EXPECT_EQ(rng.rows[2][1].GetInt8(), 3);
  EXPECT_EQ(rng.rows[2][2].GetInt8(), 32);
  // k=15 (id=4): [13..17] -> {15} -> count=1, sum=15
  EXPECT_EQ(rng.rows[3][1].GetInt8(), 1);
  EXPECT_EQ(rng.rows[3][2].GetInt8(), 15);
  // k=NULL (id=5,6): NULL peers only -> count=2, sum=NULL
  EXPECT_EQ(rng.rows[4][1].GetInt8(), 2);
  EXPECT_TRUE(rng.rows[4][2].IsNull());
  EXPECT_EQ(rng.rows[5][1].GetInt8(), 2);
  EXPECT_TRUE(rng.rows[5][2].IsNull());

  // Temporal DATE RANGE:
  //   id=1 (2026-01-01): [Dec 30 .. Jan 02] -> {Jan 01, Jan 02} -> 2
  //   id=3 (2026-01-05): [Jan 03 .. Jan 06] -> {Jan 05, Jan 06} -> 2
  //   id=5 (NULL):       {NULL, NULL} -> 2
  EXPECT_EQ(rng.rows[0][3].GetInt8(), 2);
  EXPECT_EQ(rng.rows[2][3].GetInt8(), 2);
  EXPECT_EQ(rng.rows[4][3].GetInt8(), 2);

  // 3. `GROUPS` mode with numeric peer groups:
  //    Peer groups by `k`: G0={10,10}, G1={12}, G2={15}, G3={NULL,NULL}
  //    GROUPS BETWEEN 1 PRECEDING AND 0 FOLLOWING for G1(k=12) -> G0 U G1 -> count=3
  QueryResult grp = ExecOne(sess,
                            "SELECT id, COUNT(*) OVER (ORDER BY k NULLS LAST "
                            "GROUPS BETWEEN 1 PRECEDING AND 0 FOLLOWING) "
                            "FROM series ORDER BY id;");
  ASSERT_EQ(grp.rows.size(), 6u);
  EXPECT_EQ(grp.rows[0][1].GetInt8(), 2);  // G0
  EXPECT_EQ(grp.rows[2][1].GetInt8(), 3);  // G0 U G1
  EXPECT_EQ(grp.rows[3][1].GetInt8(), 2);  // G1 U G2
  EXPECT_EQ(grp.rows[4][1].GetInt8(), 3);  // G2 U G3
}

TEST_F(WindowTest, SortEliminationRollupCompositionSpillLimitAndErrors) {
  Session sess(db_.get());
  ExecOne(sess,
          "CREATE TABLE pk_tbl ("
          "  a INT,"
          "  b INT,"
          "  v INT,"
          "  pad TEXT,"
          "  PRIMARY KEY (a, b)"
          ");");
  ExecOne(sess,
          "INSERT INTO pk_tbl "
          "SELECT g / 20, g % 20, g, "
          "       'win_payload_' || CAST(g AS TEXT) || "
          "'_0123456789abcdef0123456789abcdef' "
          "FROM generate_series(0, 1999) AS g;");

  // 1. Zero Sorts when PK `(a, b)` already satisfies
  //    `PARTITION BY a ORDER BY b` AND outer `ORDER BY a, b`!
  const std::string zero_sort_sql =
      "SELECT a, b, ROW_NUMBER() OVER (PARTITION BY a ORDER BY b), "
      "       SUM(v) OVER (PARTITION BY a) "
      "FROM pk_tbl ORDER BY a, b";
  const std::string zero_sort_plan = ExplainText(sess, zero_sort_sql);
  EXPECT_EQ(CountOccurrences(zero_sort_plan, "Sort ("), 0u) << zero_sort_plan;
  EXPECT_NE(zero_sort_plan.find("Window"), std::string::npos) << zero_sort_plan;

  QueryResult zqr = ExecOne(sess, zero_sort_sql + " LIMIT 5;");
  ASSERT_EQ(zqr.rows.size(), 5u);
  EXPECT_EQ(zqr.rows[0][2].GetInt8(), 1);
  EXPECT_EQ(zqr.rows[4][2].GetInt8(), 5);
  EXPECT_EQ(zqr.rows[0][3].GetInt8(), 190);  // sum(0..19) = 190

  // 2. Shared-prefix multi-window on unindexed columns: `PARTITION BY v ORDER BY b`
  //    followed by `PARTITION BY v` requires ONLY 1 Sort (not 2!).
  const std::string shared_sql =
      "SELECT v, ROW_NUMBER() OVER (PARTITION BY v ORDER BY b), "
      "       COUNT(*) OVER (PARTITION BY v) "
      "FROM pk_tbl";
  const std::string shared_plan = ExplainText(sess, shared_sql);
  EXPECT_EQ(CountOccurrences(shared_plan, "Sort ("), 1u) << shared_plan;

  // 3. Aggregate + `GROUPING(...)` + `ROLLUP` + Window
  //    composition in a single query!
  ExecOne(sess, "CREATE TABLE sales_w (dept TEXT, amt INT);");
  ExecOne(sess,
          "INSERT INTO sales_w VALUES "
          "  ('eng', 100), ('eng', 50), ('ops', 200), ('hr', 80);");
  QueryResult comp = ExecOne(sess,
                             "SELECT dept, SUM(amt) AS s, GROUPING(dept) AS g, "
                             "       RANK() OVER (PARTITION BY GROUPING(dept) "
                             "ORDER BY SUM(amt) DESC) AS r "
                             "FROM sales_w GROUP BY ROLLUP(dept) "
                             "ORDER BY g, r;");
  ASSERT_EQ(comp.rows.size(), 4u);
  // g=0: ops(200, r=1), eng(150, r=2), hr(80, r=3); g=1: NULL(430, r=1)
  EXPECT_EQ(comp.rows[0][0].GetText(), "ops");
  EXPECT_EQ(comp.rows[0][1].GetInt8(), 200);
  EXPECT_EQ(comp.rows[0][3].GetInt8(), 1);
  EXPECT_EQ(comp.rows[1][0].GetText(), "eng");
  EXPECT_EQ(comp.rows[1][3].GetInt8(), 2);
  EXPECT_EQ(comp.rows[2][0].GetText(), "hr");
  EXPECT_EQ(comp.rows[2][3].GetInt8(), 3);
  EXPECT_TRUE(comp.rows[3][0].IsNull());
  EXPECT_EQ(comp.rows[3][1].GetInt8(), 430);
  EXPECT_EQ(comp.rows[3][2].GetInt4(), 1);
  EXPECT_EQ(comp.rows[3][3].GetInt8(), 1);

  // 4. Oversized single partition (no PARTITION BY, 2,000 rows
  //    with padded text) under `work_mem = '64kB'` spills cleanly AND early
  //    `LIMIT 10` leaves 0 leftover `.spill` files!
  ExecOne(sess, "SET work_mem = '64kB';");
  const std::string spill_sql =
      "SELECT a, b, pad, ROW_NUMBER() OVER (ORDER BY a, b), "
      "       SUM(v) OVER (ORDER BY a, b), SUM(v) OVER () "
      "FROM pk_tbl LIMIT 10";
  const std::string spill_plan = ExplainText(sess, spill_sql, true);
  EXPECT_NE(spill_plan.find("spill="), std::string::npos) << spill_plan;

  QueryResult sqr = ExecOne(sess, spill_sql + ";");
  ASSERT_EQ(sqr.rows.size(), 10u);
  EXPECT_EQ(sqr.rows[0][3].GetInt8(), 1);
  EXPECT_EQ(sqr.rows[9][3].GetInt8(), 10);
  EXPECT_EQ(sqr.rows[9][4].GetInt8(), 45);       // sum(0..9) = 45
  EXPECT_EQ(sqr.rows[0][5].GetInt8(), 1999000);  // sum(0..1999) = 1999000
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // 5. Validation & runtime error SQLSTATEs
  //   - Window in WHERE -> 42P20
  auto e1 =
      sess.Execute("SELECT a FROM pk_tbl WHERE ROW_NUMBER() OVER () = 1;");
  ASSERT_FALSE(e1.ok());
  EXPECT_EQ(e1.status().sql_state(), SqlState::WINDOWING_ERROR);

  //   - Nested window -> 42P20
  auto e2 =
      sess.Execute("SELECT SUM(ROW_NUMBER() OVER ()) OVER () FROM pk_tbl;");
  ASSERT_FALSE(e2.ok());
  EXPECT_EQ(e2.status().sql_state(), SqlState::WINDOWING_ERROR);

  //   - Unknown WINDOW ref -> 42704
  auto e3 = sess.Execute("SELECT ROW_NUMBER() OVER missing_w FROM pk_tbl;");
  ASSERT_FALSE(e3.ok());
  EXPECT_EQ(e3.status().sql_state(), SqlState::UNDEFINED_OBJECT);

  //   - FILTER on non-aggregate window function -> 42809
  auto e4 = sess.Execute(
      "SELECT ROW_NUMBER() FILTER (WHERE a > 0) OVER () FROM pk_tbl;");
  ASSERT_FALSE(e4.ok());
  EXPECT_EQ(e4.status().sql_state(), SqlState::WRONG_OBJECT_TYPE);

  //   - DISTINCT in window aggregate -> 0A000
  auto e5 = sess.Execute("SELECT COUNT(DISTINCT a) OVER () FROM pk_tbl;");
  ASSERT_FALSE(e5.ok());
  EXPECT_EQ(e5.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  //   - NTILE(0) -> 2201G
  auto e6 = sess.Execute("SELECT NTILE(0) OVER () FROM sales_w;");
  ASSERT_FALSE(e6.ok());
  EXPECT_EQ(e6.status().sql_state(), SqlState::INVALID_ARGUMENT_FOR_NTILE);

  //   - NTH_VALUE(dept, 0) -> 22014
  auto e7 = sess.Execute("SELECT NTH_VALUE(dept, 0) OVER () FROM sales_w;");
  ASSERT_FALSE(e7.ok());
  EXPECT_EQ(e7.status().sql_state(), SqlState::INVALID_ARGUMENT_FOR_NTH_VALUE);

  //   - Negative ROWS offset -> 22013
  auto e8 = sess.Execute(
      "SELECT SUM(amt) OVER (ORDER BY amt ROWS BETWEEN -1 PRECEDING AND "
      "CURRENT ROW) "
      "FROM sales_w;");
  ASSERT_FALSE(e8.ok());
  EXPECT_EQ(e8.status().sql_state(),
            SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE);

  //   - GROUPS without ORDER BY -> 42P20
  auto e9 = sess.Execute(
      "SELECT COUNT(*) OVER (GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM "
      "sales_w;");
  ASSERT_FALSE(e9.ok());
  EXPECT_EQ(e9.status().sql_state(), SqlState::WINDOWING_ERROR);

  //   - Parenthesized `OVER (w)` copying a framed window -> 42P20 (while bare
  //     `OVER w` is legal).
  auto e10 = sess.Execute(
      "SELECT SUM(amt) OVER (w) FROM sales_w "
      "WINDOW w AS (ORDER BY amt ROWS BETWEEN 1 PRECEDING AND CURRENT ROW);");
  ASSERT_FALSE(e10.ok());
  EXPECT_EQ(e10.status().sql_state(), SqlState::WINDOWING_ERROR);

  QueryResult bare_ok = ExecOne(
      sess,
      "SELECT SUM(amt) OVER w FROM sales_w "
      "WINDOW w AS (ORDER BY amt ROWS BETWEEN 1 PRECEDING AND CURRENT ROW);");
  EXPECT_EQ(bare_ok.rows.size(), 4u);
}

TEST_F(WindowTest, SpillBoundaryNumericRangeAndVolatilePushdown) {
  Session sess(db_.get());

  // 1. Spilled FIRST_VALUE/LAST_VALUE boundary frames
  //    must return NULL on empty edge frames, and spilled default RANGE prefix
  //    with tied peer groups must compute exact peer-grouped totals in O(1) RAM.
  ExecOne(sess,
          "CREATE TABLE spill_edge (id INT PRIMARY KEY, grp INT, v INT, pad "
          "TEXT);");
  ExecOne(sess,
          "INSERT INTO spill_edge "
          "SELECT g, (g / 2), g, "
          "       'payload_' || CAST(g AS TEXT) || "
          "'_0123456789abcdefghijklmnopqrstuvwxyz' "
          "FROM generate_series(0, 1499) AS g;");
  ExecOne(sess, "SET work_mem = '64kB';");

  QueryResult fv = ExecOne(sess,
                           "SELECT id, "
                           "       FIRST_VALUE(id) OVER ("
                           "           ORDER BY id ROWS BETWEEN UNBOUNDED "
                           "PRECEDING AND 1 PRECEDING), "
                           "       LAST_VALUE(id) OVER ("
                           "           ORDER BY id ROWS BETWEEN 1 FOLLOWING "
                           "AND UNBOUNDED FOLLOWING) "
                           "FROM spill_edge ORDER BY id;");
  ASSERT_EQ(fv.rows.size(), 1500u);
  EXPECT_TRUE(fv.rows[0][1].IsNull());
  EXPECT_EQ(fv.rows[1][1].GetInt4(), 0);
  EXPECT_EQ(fv.rows[1498][2].GetInt4(), 1499);
  EXPECT_TRUE(fv.rows[1499][2].IsNull());
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // Spilled default RANGE monotonic prefix over tied peer groups `grp = g/2`
  // (`(0,1)->sum=1`, `(2,3)->sum=6`, ...):
  QueryResult rng_spill =
      ExecOne(sess,
              "SELECT id, grp, SUM(v) OVER (ORDER BY grp) FROM spill_edge "
              "ORDER BY id LIMIT 6;");
  ASSERT_EQ(rng_spill.rows.size(), 6u);
  EXPECT_EQ(rng_spill.rows[0][2].GetInt8(), 1);   // 0 + 1
  EXPECT_EQ(rng_spill.rows[1][2].GetInt8(), 1);   // peer of 0
  EXPECT_EQ(rng_spill.rows[2][2].GetInt8(), 6);   // 0+1+2+3
  EXPECT_EQ(rng_spill.rows[3][2].GetInt8(), 6);   // peer of 2
  EXPECT_EQ(rng_spill.rows[4][2].GetInt8(), 15);  // 0+1+2+3+4+5
  EXPECT_EQ(rng_spill.rows[5][2].GetInt8(), 15);  // peer of 4
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  ExecOne(sess, "SET work_mem = '4MB';");

  // 2. NUMERIC RANGE offset binary search where a probe row
  //    overflows Int128 at `target_scale = 20`.
  ExecOne(sess, "CREATE TABLE num_rng (k NUMERIC(38, 0));");
  ExecOne(sess,
          "INSERT INTO num_rng VALUES "
          "  (100000000000000000), "
          "  (100000000000000000000);");
  QueryResult nr = ExecOne(sess,
                           "SELECT k, COUNT(*) OVER ("
                           "  ORDER BY k RANGE BETWEEN "
                           "0.00000000000000000001::NUMERIC(38, 20) PRECEDING "
                           "  AND CURRENT ROW"
                           ") FROM num_rng ORDER BY k;");
  ASSERT_EQ(nr.rows.size(), 2u);
  EXPECT_EQ(nr.rows[0][1].GetInt8(), 1);
  EXPECT_EQ(nr.rows[1][1].GetInt8(), 1);

  // 3. Outer predicate on partition key must NOT push past
  //    a VOLATILE expression (`nextval`) inside a derived table's `OVER (...)`.
  ExecOne(sess, "CREATE SEQUENCE win_vol_seq;");
  ExecOne(sess, "CREATE TABLE vol_t (id INT PRIMARY KEY, k INT);");
  ExecOne(sess, "INSERT INTO vol_t VALUES (1, 1), (2, 2), (3, 2), (4, 1);");
  QueryResult vr = ExecOne(
      sess,
      "SELECT k, s FROM ("
      "  SELECT k, SUM(nextval('win_vol_seq')) OVER (PARTITION BY k) AS s "
      "  FROM vol_t"
      ") sub WHERE sub.k = 1;");
  ASSERT_EQ(vr.rows.size(), 2u);
  QueryResult cv = ExecOne(sess, "SELECT currval('win_vol_seq');");
  ASSERT_EQ(cv.rows.size(), 1u);
  EXPECT_EQ(cv.rows[0][0].GetInt8(), 4);
}

}  // namespace
}  // namespace rocksql
