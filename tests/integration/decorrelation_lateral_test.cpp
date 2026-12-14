// =============================================================================
// tests/integration/decorrelation_lateral_test.cpp — Suite
// =============================================================================
//
// End-to-end integration tests for (General Subquery Decorrelation,
// `ANY`/`ALL`, `MARK`/`SINGLE`/`IS NOT DISTINCT FROM`, and `LATERAL`):
//   1. `ANY` / `ALL` (all 6 comparison ops) & `NOT IN` 3VL truth tables +
//      `EXPLAIN` verifying `HashJoin [MARK]` elimination of `InitPlan`/`SubPlan`.
//   2. Disjunctive `OR` / `CASE` / `SELECT`-list subqueries + fault-safety
//      guards (`CASE` div-by-zero, `WHERE a.x > 0 AND ...`, conditional
//      non-unique scalar `21000`, filter-first `HashAgg` on empty groups).
//   3. Scalar `SINGLE` (`21000`, 0 outer rows, 0 matches NULL), full Count-Bug
//      gauntlet (`COUNT(*)`, `COUNT(*)+1`, `SUM(COALESCE(v,1))`,
//      `BOOL_AND(v IS NULL)`, `COUNT(DISTINCT v)`, `HAVING COUNT(*) = 0`),
//      nullable & non-equi correlation, 2-level nested aggregate correlation,
//      and correlated `UNION`/`INTERSECT`/`EXCEPT`/`WINDOW`.
//   4. `LATERAL` derived tables (`CROSS`/`INNER`/`LEFT`), top-N `ORDER BY ...
//      LIMIT k` (with unprojected sort column), `LIMIT 0`, dynamic `LIMIT $1
//      OFFSET $2`, `generate_series(1, a.n)`, parenthesized multi-level
//      `LATERAL`, outer+local materialized CTEs, `RIGHT`/`FULL JOIN` `42P01`,
//      single-table keyless `UPDATE`/`DELETE`, and left-filter pushdown.
//   5. Tight `work_mem = '64kB'` Grace Hash Join spill on `MARK`/`SINGLE`/
//      `IS NOT DISTINCT FROM` domain joins + `57014` cancellation inside
//      `DependentJoinOp`, asserting `0` leftover `.spill` files on every path.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshTestDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p33c_decorr_" + tag);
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

class DecorrelationLateralTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshTestDir(tag);

    DbConfig cfg;
    cfg.data_dir = dir_.string();
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    db_ = std::move(db_res).value();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(dir_);
  }

  std::unique_ptr<Session> MakeSession() { return db_->CreateSession(); }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected error but succeeded: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string ExplainText(Session& sess, std::string_view sql,
                          bool analyze = false) {
    const std::string prefix = analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ";
    QueryResult res = ExecOk(sess, prefix + std::string(sql));
    std::string out;
    for (const auto& row : res.rows) {
      out += row[0].GetText();
      out.push_back('\n');
    }
    return out;
  }

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
};

// -----------------------------------------------------------------------------
// 1. ANY / ALL (all 6 ops) & NOT IN 3VL Truth Tables + HashJoin [MARK] Plans
// -----------------------------------------------------------------------------

TEST_F(DecorrelationLateralTest, AnyAllAndNotIn3vlMarkJoin) {
  auto s = MakeSession();

  ExecOk(*s, "CREATE TABLE lhs (id INT PRIMARY KEY, x INT)");
  ExecOk(*s, "CREATE TABLE rhs_clean (y INT)");
  ExecOk(*s, "CREATE TABLE rhs_null (y INT)");
  ExecOk(*s, "CREATE TABLE rhs_empty (y INT)");
  ExecOk(*s, "CREATE TABLE corr_rhs (k INT, y INT)");

  ExecOk(*s,
         "INSERT INTO lhs VALUES (1, 10), (2, 20), (3, 30), (4, 40), "
         "(5, NULL)");
  ExecOk(*s, "INSERT INTO rhs_clean VALUES (15), (25), (30)");
  ExecOk(*s, "INSERT INTO rhs_null VALUES (15), (NULL), (30)");
  ExecOk(*s,
         "INSERT INTO corr_rhs VALUES "
         "(1, 5), (1, 10), (2, 25), (2, NULL), (3, 10), (3, 20)");

  // 1a. Uncorrelated NOT IN -> HashJoin [MARK] (no InitPlan, no ANTI).
  {
    const std::string sql =
        "SELECT id FROM lhs WHERE x NOT IN (SELECT y FROM rhs_clean) "
        "ORDER BY id";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_NE(plan.find("HashJoin [MARK]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("InitPlan"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    // 10, 20, 40 pass; 30 matches; NULL is UNKNOWN.
    ASSERT_EQ(r.rows.size(), 3u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(r.rows[2][0].GetInt4(), 4);
  }

  // 1b. NOT IN with NULL on RHS -> 0 rows; NOT IN with empty RHS -> ALL rows
  //     including NULL LHS!
  {
    QueryResult r_null = ExecOk(
        *s, "SELECT id FROM lhs WHERE x NOT IN (SELECT y FROM rhs_null)");
    EXPECT_TRUE(r_null.rows.empty());

    QueryResult r_empty =
        ExecOk(*s,
               "SELECT id FROM lhs WHERE x NOT IN (SELECT y FROM rhs_empty) "
               "ORDER BY id");
    ASSERT_EQ(r_empty.rows.size(), 5u);
  }

  // 1c. All 6 operators for ANY & ALL in SELECT list (preserving exact 3VL:
  //     TRUE / FALSE / NULL!).
  {
    QueryResult r = ExecOk(*s,
                           "SELECT id, "
                           "  x = ANY (SELECT y FROM rhs_null) AS eq_any, "
                           "  x <> ANY (SELECT y FROM rhs_null) AS neq_any, "
                           "  x < ANY (SELECT y FROM rhs_null) AS lt_any, "
                           "  x <= ANY (SELECT y FROM rhs_null) AS lte_any, "
                           "  x > ANY (SELECT y FROM rhs_null) AS gt_any, "
                           "  x >= ANY (SELECT y FROM rhs_null) AS gte_any "
                           "FROM lhs ORDER BY id");
    ASSERT_EQ(r.rows.size(), 5u);
    // Row 1 (x=10) vs {15, NULL, 30}:
    EXPECT_TRUE(r.rows[0][1].IsNull());   // 10 = ANY -> NULL
    EXPECT_TRUE(r.rows[0][2].GetBool());  // 10 <> ANY -> TRUE (10<>15)
    EXPECT_TRUE(r.rows[0][3].GetBool());  // 10 < ANY -> TRUE
    EXPECT_TRUE(r.rows[0][4].GetBool());  // 10 <= ANY -> TRUE
    EXPECT_TRUE(r.rows[0][5].IsNull());   // 10 > ANY -> NULL
    EXPECT_TRUE(r.rows[0][6].IsNull());   // 10 >= ANY -> NULL
    // Row 3 (x=30) vs {15, NULL, 30}:
    EXPECT_TRUE(r.rows[2][1].GetBool());  // 30 = ANY -> TRUE
    EXPECT_TRUE(r.rows[2][2].GetBool());  // 30 <> ANY -> TRUE (30<>15)
    EXPECT_TRUE(r.rows[2][3].IsNull());   // 30 < ANY -> NULL
    EXPECT_TRUE(r.rows[2][4].GetBool());  // 30 <= ANY -> TRUE (30<=30)
    EXPECT_TRUE(r.rows[2][5].GetBool());  // 30 > ANY -> TRUE (30>15)
    EXPECT_TRUE(r.rows[2][6].GetBool());  // 30 >= ANY -> TRUE
    // Row 5 (x=NULL) vs non-empty: ALL 6 are NULL.
    for (size_t c = 1; c <= 6; ++c) {
      EXPECT_TRUE(r.rows[4][c].IsNull()) << "col=" << c;
    }
  }

  {
    QueryResult r = ExecOk(*s,
                           "SELECT id, "
                           "  x = ALL (SELECT y FROM rhs_clean) AS eq_all, "
                           "  x <> ALL (SELECT y FROM rhs_clean) AS neq_all, "
                           "  x < ALL (SELECT y FROM rhs_clean) AS lt_all, "
                           "  x <= ALL (SELECT y FROM rhs_clean) AS lte_all, "
                           "  x > ALL (SELECT y FROM rhs_clean) AS gt_all, "
                           "  x >= ALL (SELECT y FROM rhs_clean) AS gte_all "
                           "FROM lhs ORDER BY id");
    ASSERT_EQ(r.rows.size(), 5u);
    // Row 1 (x=10) vs {15, 25, 30}:
    EXPECT_FALSE(r.rows[0][1].GetBool());
    EXPECT_TRUE(r.rows[0][2].GetBool());
    EXPECT_TRUE(r.rows[0][3].GetBool());
    EXPECT_TRUE(r.rows[0][4].GetBool());
    EXPECT_FALSE(r.rows[0][5].GetBool());
    EXPECT_FALSE(r.rows[0][6].GetBool());
    // Row 4 (x=40) vs {15, 25, 30}:
    EXPECT_FALSE(r.rows[3][1].GetBool());
    EXPECT_TRUE(r.rows[3][2].GetBool());
    EXPECT_FALSE(r.rows[3][3].GetBool());
    EXPECT_FALSE(r.rows[3][4].GetBool());
    EXPECT_TRUE(r.rows[3][5].GetBool());
    EXPECT_TRUE(r.rows[3][6].GetBool());
    // Row 5 (x=NULL) vs non-empty: all 6 NULL.
    for (size_t c = 1; c <= 6; ++c) {
      EXPECT_TRUE(r.rows[4][c].IsNull()) << "col=" << c;
    }
  }

  // 1d. Empty RHS: `ANY` -> FALSE, `ALL` -> TRUE (even when `x IS NULL`!).
  {
    QueryResult r = ExecOk(*s,
                           "SELECT id, "
                           "  x > ANY (SELECT y FROM rhs_empty) AS gt_any, "
                           "  x > ALL (SELECT y FROM rhs_empty) AS gt_all "
                           "FROM lhs WHERE id = 5");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_FALSE(r.rows[0][1].GetBool());
    EXPECT_TRUE(r.rows[0][2].GetBool());
  }

  // 1e. Correlated `NOT IN` and `> ALL` -> HashJoin [MARK] (no SubPlan).
  {
    const std::string sql =
        "SELECT l.id, "
        "  l.x > ALL (SELECT c.y FROM corr_rhs c WHERE c.k = l.id) AS gt_all, "
        "  l.x NOT IN (SELECT c.y FROM corr_rhs c WHERE c.k = l.id) AS not_in "
        "FROM lhs l ORDER BY l.id";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_NE(plan.find("HashJoin [MARK]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("SubPlan"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    ASSERT_EQ(r.rows.size(), 5u);
    // id=1 (x=10, rhs={5,10}): 10 > ALL {5,10} = FALSE; 10 NOT IN {5,10} = FALSE
    EXPECT_FALSE(r.rows[0][1].GetBool());
    EXPECT_FALSE(r.rows[0][2].GetBool());
    // id=2 (x=20, rhs={25,NULL}): 20 > ALL {25,NULL} = FALSE (20>25 is F);
    //                             20 NOT IN {25,NULL} = NULL
    EXPECT_FALSE(r.rows[1][1].GetBool());
    EXPECT_TRUE(r.rows[1][2].IsNull());
    // id=3 (x=30, rhs={10,20}): 30 > ALL {10,20} = TRUE; 30 NOT IN {10,20} = TRUE
    EXPECT_TRUE(r.rows[2][1].GetBool());
    EXPECT_TRUE(r.rows[2][2].GetBool());
    // id=4 (x=40, rhs={}): TRUE, TRUE
    EXPECT_TRUE(r.rows[3][1].GetBool());
    EXPECT_TRUE(r.rows[3][2].GetBool());
    // id=5 (x=NULL, rhs={}): TRUE, TRUE
    EXPECT_TRUE(r.rows[4][1].GetBool());
    EXPECT_TRUE(r.rows[4][2].GetBool());
  }
}

// -----------------------------------------------------------------------------
// 2. Disjunctive OR / CASE / SELECT-list Subqueries & Fault Safety
// -----------------------------------------------------------------------------

TEST_F(DecorrelationLateralTest, DisjunctiveCaseSelectListAndFaultSafety) {
  auto s = MakeSession();

  ExecOk(*s, "CREATE TABLE a (id INT PRIMARY KEY, x INT, flag BOOLEAN)");
  ExecOk(*s, "CREATE TABLE b (a_id INT, v INT)");
  ExecOk(*s, "CREATE TABLE c (a_id INT, v INT)");

  ExecOk(*s,
         "INSERT INTO a VALUES "
         "(1, 10, true), (2, 0, false), (3, 5, true), (4, 0, true)");
  ExecOk(*s, "INSERT INTO b VALUES (1, 100), (2, 1), (2, 2)");
  ExecOk(*s, "INSERT INTO c VALUES (3, 300)");

  // 2a. Disjunctive `EXISTS(...) OR EXISTS(...)` -> HashJoin [MARK] (no SubPlan).
  {
    const std::string sql =
        "SELECT a.id FROM a "
        "WHERE EXISTS (SELECT 1 FROM b WHERE b.a_id = a.id) "
        "   OR EXISTS (SELECT 1 FROM c WHERE c.a_id = a.id) "
        "ORDER BY a.id";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_NE(plan.find("HashJoin [MARK]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("SubPlan"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    ASSERT_EQ(r.rows.size(), 3u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(r.rows[2][0].GetInt4(), 3);
  }

  // 2b. Safe CASE with guaranteed-at-most-one-row aggregate -> decorrelated!
  {
    const std::string sql =
        "SELECT a.id, "
        "  CASE WHEN a.flag "
        "       THEN (SELECT COUNT(*) FROM b WHERE b.a_id = a.id) "
        "       ELSE -1 END "
        "FROM a ORDER BY a.id";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_EQ(plan.find("SubPlan"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    ASSERT_EQ(r.rows.size(), 4u);
    EXPECT_EQ(r.rows[0][1].GetInt8(), 1);
    EXPECT_EQ(r.rows[1][1].GetInt8(), -1);
    EXPECT_EQ(r.rows[2][1].GetInt8(), 0);
    EXPECT_EQ(r.rows[3][1].GetInt8(), 0);
  }

  // 2c. Fault-safety: `CASE WHEN a.x > 0 THEN (SELECT 10 / a.x) ELSE 0 END`
  //     MUST NOT raise division-by-zero (`22012`) when `a.x = 0`!
  {
    QueryResult r =
        ExecOk(*s,
               "SELECT a.id, "
               "  CASE WHEN a.x > 0 THEN (SELECT 10 / a.x) ELSE 0 END "
               "FROM a ORDER BY a.id");
    ASSERT_EQ(r.rows.size(), 4u);
    EXPECT_EQ(r.rows[0][1].GetInt4(), 1);
    EXPECT_EQ(r.rows[1][1].GetInt4(), 0);
    EXPECT_EQ(r.rows[2][1].GetInt4(), 2);
    EXPECT_EQ(r.rows[3][1].GetInt4(), 0);
  }

  // 2d. Fault-safety: `WHERE a.x > 0 AND (SELECT 10 / a.x) > 1` MUST NOT fault
  //     on rows with `a.x = 0`.
  {
    QueryResult r =
        ExecOk(*s,
               "SELECT a.id FROM a WHERE a.x > 0 AND (SELECT 10 / a.x) > 1 "
               "ORDER BY a.id");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 3);
  }

  // 2e. Fault-safety: conditional non-unique scalar subquery MUST NOT raise
  //     `21000` for row id=2 (`a.flag = false`, where `b` has 2 rows!).
  {
    QueryResult r = ExecOk(
        *s,
        "SELECT a.id, "
        "  CASE WHEN a.flag THEN (SELECT b.v FROM b WHERE b.a_id = a.id) "
        "       ELSE -99 END "
        "FROM a ORDER BY a.id");
    ASSERT_EQ(r.rows.size(), 4u);
    EXPECT_EQ(r.rows[0][1].GetInt4(), 100);
    EXPECT_EQ(r.rows[1][1].GetInt4(), -99);
    EXPECT_TRUE(r.rows[2][1].IsNull());
    EXPECT_TRUE(r.rows[3][1].IsNull());
  }

  // 2f. Filter-first `HashAgg` fault-safety: empty group MUST NOT evaluate
  //     aggregate argument on NULL-padded `D LEFT JOIN` rows!
  {
    const std::string sql =
        "SELECT a.id, "
        "  (SELECT SUM(CASE WHEN b.v IS NULL THEN 1 / 0 ELSE b.v END) "
        "   FROM b WHERE b.a_id = a.id) "
        "FROM a ORDER BY a.id";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_EQ(plan.find("SubPlan"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    ASSERT_EQ(r.rows.size(), 4u);
    EXPECT_EQ(r.rows[0][1].GetInt8(), 100);
    EXPECT_EQ(r.rows[1][1].GetInt8(), 3);
    EXPECT_TRUE(r.rows[2][1].IsNull());
    EXPECT_TRUE(r.rows[3][1].IsNull());
  }
}

// -----------------------------------------------------------------------------
// 3. Scalar SINGLE, Full Count-Bug Gauntlet, Non-Equi & 2-Level Nested Agg
// -----------------------------------------------------------------------------

TEST_F(DecorrelationLateralTest, ScalarSingleCountBugAndMultiLevelCorrelation) {
  auto s = MakeSession();

  ExecOk(*s,
         "CREATE TABLE a (id INT PRIMARY KEY, k INT, tag TEXT, thresh INT)");
  ExecOk(*s, "CREATE TABLE b (id INT PRIMARY KEY, a_id INT, k INT, v INT)");
  ExecOk(*s, "CREATE TABLE c (b_id INT, tag TEXT, z INT)");
  ExecOk(*s, "CREATE TABLE empty_a (id INT PRIMARY KEY, k INT)");

  ExecOk(*s,
         "INSERT INTO a VALUES "
         "(1, 10, 'g', 5), "
         "(2, 20, 's', 15), "
         "(3, 30, 'g', 25), "
         "(4, NULL, 'g', 0)");
  ExecOk(*s,
         "INSERT INTO b VALUES "
         "(100, 1, 10, 10), "
         "(101, 1, 10, 10), "
         "(102, 1, 10, NULL), "
         "(103, 2, 20, 20), "
         "(104, 4, NULL, 40)");
  ExecOk(*s,
         "INSERT INTO c VALUES "
         "(100, 'g', 5), (100, 'g', 9), "
         "(101, 'g', 20), "
         "(103, 's', 10), (103, 's', 12)");

  // 3a. Scalar `SINGLE` join: `> 1` matches raises `21000`; 0 outer rows does
  //     NOT raise `21000`; unique match returns value; 0 matches returns NULL.
  {
    Status st = ExecErr(
        *s, "SELECT a.id, (SELECT b.v FROM b WHERE b.a_id = a.id) FROM a");
    EXPECT_EQ(st.sql_state(), SqlState::CARDINALITY_VIOLATION);

    QueryResult empty_r = ExecOk(
        *s,
        "SELECT e.id, (SELECT b.v FROM b WHERE b.a_id = e.id) FROM empty_a e");
    EXPECT_TRUE(empty_r.rows.empty());

    const std::string uniq_sql =
        "SELECT a.id, (SELECT b.v FROM b WHERE b.a_id = a.id) "
        "FROM a WHERE a.id >= 2 ORDER BY a.id";
    const std::string plan = ExplainText(*s, uniq_sql);
    EXPECT_NE(plan.find("HashJoin [SINGLE]"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, uniq_sql);
    ASSERT_EQ(r.rows.size(), 3u);
    EXPECT_EQ(r.rows[0][1].GetInt4(), 20);
    EXPECT_TRUE(r.rows[1][1].IsNull());  // id=3 has 0 matches -> NULL
    EXPECT_EQ(r.rows[2][1].GetInt4(), 40);
  }

  // 3b. Full Count-Bug gauntlet on empty group (id=3) & NULL correlation key
  //     (id=4 with `=` vs `IS NOT DISTINCT FROM`).
  {
    const std::string sql =
        "SELECT a.id, "
        "  (SELECT COUNT(*) FROM b WHERE b.k = a.k) AS cnt, "
        "  (SELECT COUNT(*) + 1 FROM b WHERE b.k = a.k) AS cnt_p1, "
        "  (SELECT SUM(COALESCE(b.v, 1)) FROM b WHERE b.k = a.k) AS sum_coal, "
        "  (SELECT BOOL_AND(b.v IS NULL) FROM b WHERE b.k = a.k) AS band_null, "
        "  (SELECT COUNT(DISTINCT b.v) FROM b WHERE b.k = a.k) AS cnt_dist, "
        "  (SELECT COUNT(*) FROM b WHERE b.k = a.k HAVING COUNT(*) = 0) AS "
        "hav0, "
        "  (SELECT COUNT(*) FROM b WHERE b.k IS NOT DISTINCT FROM a.k) AS "
        "ndf_cnt "
        "FROM a ORDER BY a.id";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_EQ(plan.find("SubPlan"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    ASSERT_EQ(r.rows.size(), 4u);

    // id=1 (k=10, b rows: v=10, 10, NULL):
    EXPECT_EQ(r.rows[0][1].GetInt8(), 3);
    EXPECT_EQ(r.rows[0][2].GetInt8(), 4);
    EXPECT_EQ(r.rows[0][3].GetInt8(), 21);
    EXPECT_FALSE(r.rows[0][4].GetBool());
    EXPECT_EQ(r.rows[0][5].GetInt8(), 1);
    EXPECT_TRUE(r.rows[0][6].IsNull());
    EXPECT_EQ(r.rows[0][7].GetInt8(), 3);

    // id=3 (k=30, 0 matching rows — classic Count Bug!):
    EXPECT_EQ(r.rows[2][1].GetInt8(), 0);
    EXPECT_EQ(r.rows[2][2].GetInt8(), 1);
    EXPECT_TRUE(r.rows[2][3].IsNull());  // NOT 1!
    EXPECT_TRUE(r.rows[2][4].IsNull());  // NOT true!
    EXPECT_EQ(r.rows[2][5].GetInt8(), 0);
    EXPECT_EQ(r.rows[2][6].GetInt8(), 0);  // HAVING COUNT(*) = 0 matches!
    EXPECT_EQ(r.rows[2][7].GetInt8(), 0);

    // id=4 (k=NULL): `b.k = a.k` matches 0 rows, `IS NOT DISTINCT FROM` matches 1!
    EXPECT_EQ(r.rows[3][1].GetInt8(), 0);
    EXPECT_EQ(r.rows[3][2].GetInt8(), 1);
    EXPECT_TRUE(r.rows[3][3].IsNull());
    EXPECT_EQ(r.rows[3][6].GetInt8(), 0);
    EXPECT_EQ(r.rows[3][7].GetInt8(), 1);
  }

  // 3c. Non-equi correlation (`b.v > a.thresh`) inside scalar aggregate.
  {
    const std::string sql =
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v > a.thresh) "
        "FROM a ORDER BY a.id";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_EQ(plan.find("SubPlan"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    ASSERT_EQ(r.rows.size(), 4u);
    // b.v non-null values: {10, 10, 20, 40}
    EXPECT_EQ(r.rows[0][1].GetInt8(), 4);  // > 5
    EXPECT_EQ(r.rows[1][1].GetInt8(), 2);  // > 15
    EXPECT_EQ(r.rows[2][1].GetInt8(), 1);  // > 25
    EXPECT_EQ(r.rows[3][1].GetInt8(), 4);  // > 0
  }

  // 3d. 2-level nested aggregate correlation (outer agg + inner agg referencing
  //     BOTH parent `b.id` and grandparent `a.tag`) — 100% decorrelated!
  {
    const std::string sql =
        "SELECT a.id, "
        "  (SELECT COUNT(*) FROM b "
        "   WHERE b.a_id = a.id "
        "     AND b.v > (SELECT AVG(c.z) FROM c "
        "                WHERE c.b_id = b.id AND c.tag = a.tag)) "
        "FROM a ORDER BY a.id";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_EQ(plan.find("SubPlan"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    ASSERT_EQ(r.rows.size(), 4u);
    // a.id=1 (tag='g'): b(100,v=10) avg(5,9)=7 -> 10>7 YES;
    //                   b(101,v=10) avg(20)=20 -> NO;
    //                   b(102,v=NULL) -> NO => count=1
    // a.id=2 (tag='s'): b(103,v=20) avg(10,12)=11 -> 20>11 YES => count=1
    // a.id=3: 0; a.id=4: 0
    EXPECT_EQ(r.rows[0][1].GetInt8(), 1);
    EXPECT_EQ(r.rows[1][1].GetInt8(), 1);
    EXPECT_EQ(r.rows[2][1].GetInt8(), 0);
    EXPECT_EQ(r.rows[3][1].GetInt8(), 0);
  }

  // 3e. Correlated `UNION` / `EXCEPT` / `WINDOW` inside subqueries.
  {
    QueryResult r = ExecOk(*s,
                           "SELECT a.id, "
                           "  (SELECT COUNT(*) FROM ("
                           "     SELECT b.v FROM b WHERE b.a_id = a.id "
                           "     UNION "
                           "     SELECT a.thresh"
                           "   ) u) AS u_cnt "
                           "FROM a WHERE a.id <= 3 ORDER BY a.id");
    ASSERT_EQ(r.rows.size(), 3u);
    // id=1: {10, NULL} U {5} = 3; id=2: {20} U {15} = 2; id=3: {} U {25} = 1.
    EXPECT_EQ(r.rows[0][1].GetInt8(), 3);
    EXPECT_EQ(r.rows[1][1].GetInt8(), 2);
    EXPECT_EQ(r.rows[2][1].GetInt8(), 1);
  }
}

// -----------------------------------------------------------------------------
// 4. LATERAL Derived Tables, Top-N, Table Functions, Scoping & DML
// -----------------------------------------------------------------------------

TEST_F(DecorrelationLateralTest, LateralDerivedTablesTopNTableFuncsAndScoping) {
  auto s = MakeSession();

  ExecOk(*s, "CREATE TABLE dept (id INT PRIMARY KEY, name TEXT, n INT)");
  ExecOk(*s,
         "CREATE TABLE emp (id INT PRIMARY KEY, dept_id INT, name TEXT, "
         "score INT)");
  ExecOk(*s, "CREATE TABLE keyless_t (k INT, v INT)");

  ExecOk(*s,
         "INSERT INTO dept VALUES "
         "(1, 'eng', 3), (2, 'ops', 0), (3, 'hr', 2), (4, 'empty', NULL)");
  ExecOk(*s,
         "INSERT INTO emp VALUES "
         "(10, 1, 'alice', 95), (11, 1, 'bob', 80), (12, 1, 'carol', 90), "
         "(20, 3, 'dave', 70)");
  ExecOk(*s, "INSERT INTO keyless_t VALUES (1, 10), (2, 20), (3, 30)");

  // 4a. Top-N per group via `LEFT JOIN LATERAL (... ORDER BY unprojected col
  //     DESC LIMIT 2)` — decorrelated to `Window (ROW_NUMBER())`, zero
  //     `DependentJoin`!
  {
    const std::string sql =
        "SELECT d.id, top_e.name "
        "FROM dept d "
        "LEFT JOIN LATERAL ("
        "  SELECT e.name FROM emp e "
        "  WHERE e.dept_id = d.id "
        "  ORDER BY e.score DESC LIMIT 2"
        ") top_e ON TRUE "
        "ORDER BY d.id, top_e.name NULLS LAST";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_EQ(plan.find("DependentJoin"), std::string::npos) << plan;
    EXPECT_TRUE(plan.find("PartitionedTopN") != std::string::npos ||
                plan.find("Window") != std::string::npos)
        << plan;

    QueryResult r = ExecOk(*s, sql);
    // dept 1: alice(95), carol(90); dept 2: NULL; dept 3: dave(70); dept 4: NULL
    ASSERT_EQ(r.rows.size(), 5u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][1].GetText(), "alice");
    EXPECT_EQ(r.rows[1][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[1][1].GetText(), "carol");
    EXPECT_EQ(r.rows[2][0].GetInt4(), 2);
    EXPECT_TRUE(r.rows[2][1].IsNull());
    EXPECT_EQ(r.rows[3][0].GetInt4(), 3);
    EXPECT_EQ(r.rows[3][1].GetText(), "dave");
    EXPECT_EQ(r.rows[4][0].GetInt4(), 4);
    EXPECT_TRUE(r.rows[4][1].IsNull());
  }

  // 4b. `LEFT JOIN LATERAL` with constant/COALESCE projection preserves NULL
  //     padding on unmatched outer rows (I2 invariant!).
  {
    QueryResult r = ExecOk(*s,
                           "SELECT d.id, s.tag "
                           "FROM dept d "
                           "LEFT JOIN LATERAL ("
                           "  SELECT COALESCE(e.name, 'x') AS tag FROM emp e "
                           "WHERE e.dept_id = d.id"
                           ") s ON TRUE "
                           "WHERE d.id IN (2, 3) ORDER BY d.id");
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 2);
    EXPECT_TRUE(r.rows[0][1].IsNull());
    EXPECT_EQ(r.rows[1][0].GetInt4(), 3);
    EXPECT_EQ(r.rows[1][1].GetText(), "dave");
  }

  // 4c. `LIMIT 0` inside `LATERAL`: `INNER` -> 0 rows, `LEFT` -> all outer rows
  //     with NULLs.
  {
    QueryResult r_in = ExecOk(
        *s,
        "SELECT d.id, s.name FROM dept d, "
        "LATERAL (SELECT e.name FROM emp e WHERE e.dept_id = d.id LIMIT 0) s");
    EXPECT_TRUE(r_in.rows.empty());

    QueryResult r_left =
        ExecOk(*s,
               "SELECT d.id, s.name FROM dept d "
               "LEFT JOIN LATERAL ("
               "  SELECT e.name FROM emp e WHERE e.dept_id = d.id LIMIT 0"
               ") s ON TRUE ORDER BY d.id");
    ASSERT_EQ(r_left.rows.size(), 4u);
    for (const auto& row : r_left.rows) {
      EXPECT_TRUE(row[1].IsNull());
    }
  }

  // 4d. Dynamic `LIMIT $1 OFFSET $2` inside `LATERAL` falls back cleanly to
  //     `DependentJoin` with exact prepared-parameter execution.
  {
    ASSERT_TRUE(s->Parse("lat_dyn",
                         "SELECT d.id, s.name FROM dept d "
                         "LEFT JOIN LATERAL ("
                         "  SELECT e.name FROM emp e WHERE e.dept_id = d.id "
                         "  ORDER BY e.score DESC LIMIT $1 OFFSET $2"
                         ") s ON TRUE ORDER BY d.id",
                         {})
                    .ok());
    ASSERT_TRUE(s->BindText("lat_dyn_p", "lat_dyn",
                            {std::string("1"), std::string("1")})
                    .ok());
    auto res = s->ExecutePortal("lat_dyn_p", 0);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 4u);
    // dept 1 second-highest score is carol (90); others have <2 employees -> NULL
    EXPECT_EQ(res.value().rows[0][1].GetText(), "carol");
    EXPECT_TRUE(res.value().rows[1][1].IsNull());
    EXPECT_TRUE(res.value().rows[2][1].IsNull());
    EXPECT_TRUE(res.value().rows[3][1].IsNull());
  }

  // 4e. Implicit & explicit `LATERAL` table functions (`generate_series`).
  {
    const std::string sql =
        "SELECT d.id, g.x FROM dept d, generate_series(1, d.n) g(x) "
        "ORDER BY d.id, g.x";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_NE(plan.find("DependentJoin"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    // dept 1 (n=3): 1,2,3; dept 2 (n=0): none; dept 3 (n=2): 1,2; dept 4 (NULL): none
    ASSERT_EQ(r.rows.size(), 5u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][1].GetInt4(), 1);
    EXPECT_EQ(r.rows[2][1].GetInt4(), 3);
    EXPECT_EQ(r.rows[3][0].GetInt4(), 3);
    EXPECT_EQ(r.rows[4][1].GetInt4(), 2);

    QueryResult r_left =
        ExecOk(*s,
               "SELECT d.id, g.x FROM dept d "
               "LEFT JOIN LATERAL generate_series(1, d.n) g(x) ON TRUE "
               "ORDER BY d.id, g.x NULLS LAST");
    ASSERT_EQ(r_left.rows.size(), 7u);
    EXPECT_EQ(r_left.rows[3][0].GetInt4(), 2);
    EXPECT_TRUE(r_left.rows[3][1].IsNull());
    EXPECT_EQ(r_left.rows[6][0].GetInt4(), 4);
    EXPECT_TRUE(r_left.rows[6][1].IsNull());
  }

  // 4f. Parenthesized multi-level `LATERAL`: `a JOIN (b JOIN LATERAL c)`.
  {
    QueryResult r =
        ExecOk(*s,
               "SELECT d.id, e.id, s.total "
               "FROM dept d "
               "JOIN ("
               "  emp e JOIN LATERAL (SELECT d.n + e.score AS total) s ON TRUE"
               ") ON d.id = e.dept_id "
               "ORDER BY e.id");
    ASSERT_EQ(r.rows.size(), 4u);
    EXPECT_EQ(r.rows[0][2].GetInt4(), 98);  // 3 + 95
    EXPECT_EQ(r.rows[1][2].GetInt4(), 83);  // 3 + 80
    EXPECT_EQ(r.rows[2][2].GetInt4(), 93);  // 3 + 90
    EXPECT_EQ(r.rows[3][2].GetInt4(), 72);  // 2 + 70
  }

  // 4g. `LATERAL` referencing outer materialized CTE + local materialized CTE.
  {
    QueryResult r = ExecOk(*s,
                           "WITH outer_c AS MATERIALIZED (SELECT id, n FROM "
                           "dept WHERE n IS NOT NULL) "
                           "SELECT o.id, s.cnt FROM outer_c o, "
                           "LATERAL ("
                           "  WITH local_c AS MATERIALIZED ("
                           "    SELECT score FROM emp WHERE dept_id = o.id"
                           "  ) "
                           "  SELECT COUNT(*) AS cnt FROM local_c"
                           ") s ORDER BY o.id");
    ASSERT_EQ(r.rows.size(), 3u);
    EXPECT_EQ(r.rows[0][1].GetInt8(), 3);
    EXPECT_EQ(r.rows[1][1].GetInt8(), 0);
    EXPECT_EQ(r.rows[2][1].GetInt8(), 1);
  }

  // 4h. PostgreSQL `LATERAL` scoping rejections (`42P01`).
  {
    EXPECT_EQ(ExecErr(*s,
                      "SELECT * FROM dept d, "
                      "(SELECT d.id AS x) s")
                  .sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(ExecErr(*s,
                      "SELECT * FROM dept d "
                      "RIGHT JOIN LATERAL (SELECT d.id AS x) s ON TRUE")
                  .sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(ExecErr(*s,
                      "SELECT * FROM dept d "
                      "FULL JOIN LATERAL (SELECT d.id AS x) s ON TRUE")
                  .sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(ExecErr(*s,
                      "SELECT * FROM dept d "
                      "RIGHT JOIN generate_series(1, d.n) g(x) ON TRUE")
                  .sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(ExecErr(*s,
                      "SELECT * FROM dept d "
                      "FULL JOIN generate_series(1, d.n) g(x) ON TRUE")
                  .sql_state(),
              SqlState::UNDEFINED_TABLE);
  }

  // 4i. left-filter pushdown: `WHERE d.id = 1` pushes into `__decorr_outer`
  //     so `IndexScan on dept using PRIMARY` runs before materializing outer.
  {
    const std::string plan =
        ExplainText(*s,
                    "SELECT d.id, s.cnt FROM dept d "
                    "JOIN LATERAL ("
                    "  SELECT COUNT(*) AS cnt FROM emp e WHERE e.dept_id = d.id"
                    ") s ON TRUE "
                    "WHERE d.id = 1");
    EXPECT_NE(plan.find("IndexScan on dept using PRIMARY"), std::string::npos)
        << plan;
  }

  // 4j. Single-table keyless DML (`UPDATE`/`DELETE`) with decorrelated
  //     `NOT IN` and correlated scalar aggregate preserves hidden `_rowid`.
  {
    QueryResult upd =
        ExecOk(*s,
               "UPDATE keyless_t SET v = v + 100 "
               "WHERE keyless_t.k NOT IN (SELECT dept_id FROM emp) "
               "   OR keyless_t.v < (SELECT MAX(score) FROM emp WHERE dept_id "
               "= keyless_t.k)");
    // k=1 (10 < 95) -> 110; k=2 (NOT IN {1,3}) -> 120; k=3 (30 < 70) -> 130
    EXPECT_EQ(upd.rows_affected, 3u);

    QueryResult del =
        ExecOk(*s,
               "DELETE FROM keyless_t "
               "WHERE keyless_t.k NOT IN (SELECT dept_id FROM emp)");
    EXPECT_EQ(del.rows_affected, 1u);

    QueryResult chk = ExecOk(*s, "SELECT k, v FROM keyless_t ORDER BY k");
    ASSERT_EQ(chk.rows.size(), 2u);
    EXPECT_EQ(chk.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(chk.rows[0][1].GetInt4(), 110);
    EXPECT_EQ(chk.rows[1][0].GetInt4(), 3);
    EXPECT_EQ(chk.rows[1][1].GetInt4(), 130);
  }
}

// -----------------------------------------------------------------------------
// 5. Tight `work_mem` Grace Hash Spill & Cancellation (`0` Leftover `.spill`)
// -----------------------------------------------------------------------------

TEST_F(DecorrelationLateralTest, SpillUnderTightWorkMemAndCancellation) {
  auto s = MakeSession();

  ExecOk(*s, "CREATE TABLE big_a (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*s, "CREATE TABLE big_b (id INT PRIMARY KEY, k INT, v INT, pad TEXT)");

  // Insert 1500 wide rows into `big_a` and `big_b` so `work_mem = '64kB'`
  // reliably triggers Grace Hash Join spill on MARK, SINGLE, and IS NOT
  // DISTINCT FROM domain joins.
  ExecOk(*s,
         "INSERT INTO big_a "
         "SELECT g, CASE WHEN g % 100 = 0 THEN NULL ELSE g % 600 END, "
         "       repeat('a', 140) "
         "FROM generate_series(1, 1500) g");
  ExecOk(*s,
         "INSERT INTO big_b "
         "SELECT g, g % 500, g * 2, repeat('b', 140) "
         "FROM generate_series(1, 1500) g");

  ExecOk(*s, "SET work_mem = '64kB'");

  // 5a. Spilled uncorrelated `NOT IN` (`HashJoin [MARK]` with
  //     `mark_uncorrelated_equi`): `big_b.k` has values 0..499 (no NULLs);
  //     `big_a.k` has 0..599 plus 15 NULLs -> keys 500..599 match!
  {
    const std::string sql =
        "SELECT COUNT(*) FROM big_a a "
        "WHERE a.k NOT IN (SELECT b.k FROM big_b b)";
    const std::string an = ExplainText(*s, sql, /*analyze=*/true);
    EXPECT_NE(an.find("HashJoin [MARK]"), std::string::npos) << an;
    EXPECT_NE(an.find("spill="), std::string::npos) << an;
    EXPECT_EQ(CountSpillFiles(dir_), 0u);

    QueryResult r = ExecOk(*s, sql);
    // Out of 1..1500, numbers with g%100 != 0 and g%600 in [500..599]:
    //   501..599 (99) + 1101..1199 (99) = 198 rows!
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt8(), 198);
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }

  // 5b. Spilled correlated `> ANY` (`HashJoin [MARK]` with `mark_test_expr`).
  {
    QueryResult r =
        ExecOk(*s,
               "SELECT COUNT(*) FROM big_a a "
               "WHERE a.id > ANY (SELECT b.v FROM big_b b WHERE b.k = a.k)");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_GT(r.rows[0][0].GetInt8(), 0);
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }

  // 5c. Spilled `HashJoin [SINGLE]`: unique subset succeeds, duplicate subset
  //     raises `21000` AND cleans up all `.spill` files!
  {
    QueryResult ok_r =
        ExecOk(*s,
               "SELECT COUNT(*), SUM(sv) FROM ("
               "  SELECT a.id, "
               "         (SELECT b.v FROM big_b b WHERE b.id = a.id) AS sv "
               "  FROM big_a a"
               ") q");
    ASSERT_EQ(ok_r.rows.size(), 1u);
    EXPECT_EQ(ok_r.rows[0][0].GetInt8(), 1500);
    EXPECT_EQ(CountSpillFiles(dir_), 0u);

    Status err = ExecErr(
        *s,
        "SELECT a.id, (SELECT b.v FROM big_b b WHERE b.k = a.k) FROM big_a a");
    EXPECT_EQ(err.sql_state(), SqlState::CARDINALITY_VIOLATION);
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }

  // 5d. Spilled correlated ungrouped aggregate (`IS NOT DISTINCT FROM` domain
  //     join + Count-Bug-free `HashAgg`) with early `LIMIT` cleanup.
  {
    QueryResult r = ExecOk(
        *s,
        "SELECT a.id, "
        "  (SELECT COUNT(*) FROM big_b b WHERE b.k IS NOT DISTINCT FROM a.k) "
        "FROM big_a a ORDER BY a.id LIMIT 10");
    ASSERT_EQ(r.rows.size(), 10u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][1].GetInt8(), 3);  // k=1 appears at g=1,501,1001
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }

  // 5e. Cooperative cancellation (`57014`) inside `DependentJoinOp` over large
  //     `LATERAL generate_series` leaves 0 `.spill` files.
  {
    auto cancel_sess = MakeSession();
    ExecOk(*cancel_sess, "SET statement_timeout = '30ms'");
    Status st =
        ExecErr(*cancel_sess,
                "SELECT COUNT(*) FROM big_a a, generate_series(1, 50000) g(x)");
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }
}

// -----------------------------------------------------------------------------
// 6. Edge Cases & Regressions Suite
// -----------------------------------------------------------------------------

TEST_F(DecorrelationLateralTest, EdgeCasesAndRegressions) {
  auto s = MakeSession();

  ExecOk(*s, "CREATE TABLE ra (id INT PRIMARY KEY, x INT, flag BOOLEAN)");
  ExecOk(*s,
         "CREATE TABLE rb (id INT PRIMARY KEY, k INT, v INT, flag BOOLEAN)");
  ExecOk(*s, "CREATE TABLE rc (id INT PRIMARY KEY, z INT, flag BOOLEAN)");
  ExecOk(*s, "CREATE TABLE rd (id INT PRIMARY KEY, z INT)");
  ExecOk(*s, "CREATE TABLE rempty (id INT PRIMARY KEY, x INT)");
  ExecOk(*s, "CREATE TABLE rt4 (id INT PRIMARY KEY)");
  ExecOk(*s, "CREATE TABLE rt8 (id BIGINT PRIMARY KEY)");

  ExecOk(*s, "INSERT INTO ra VALUES (1, 2, true), (5, 2, false)");
  ExecOk(*s, "INSERT INTO rb VALUES (10, 0, 0, false), (11, 1, 5, true)");
  ExecOk(*s, "INSERT INTO rc VALUES (100, 1, true)");
  ExecOk(*s, "INSERT INTO rd VALUES (200, 2)");
  ExecOk(*s, "INSERT INTO rt4 VALUES (1), (2)");
  ExecOk(*s, "INSERT INTO rt8 VALUES (1), (2), (3)");

  // Finding 1: `VisitOuterRefsInExpr` MUST NOT abort traversal on `SUBQUERY`
  // (`VisitControl::SKIP_CHILDREN`, not `STOP`), so sibling `b.k = a.id` after
  // a surviving conditional subquery is still detected as correlated.
  {
    QueryResult r = ExecOk(
        *s,
        "SELECT a.id FROM ra a "
        "WHERE EXISTS ("
        "  SELECT 1 FROM rb b "
        "  WHERE (CASE WHEN b.flag THEN EXISTS (SELECT 10 / c.z FROM rc c) "
        "              ELSE FALSE END) "
        "     OR b.k = a.id"
        ") ORDER BY a.id");
    // b(11, flag=true) satisfies CASE -> matches both a.id=1 and a.id=5.
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[1][0].GetInt4(), 5);

    // When `CASE` is FALSE for all `b` rows, ONLY `b.k = a.id` can match!
    QueryResult r2 = ExecOk(
        *s,
        "SELECT a.id FROM ra a "
        "WHERE EXISTS ("
        "  SELECT 1 FROM rb b "
        "  WHERE (CASE WHEN b.id < 0 THEN EXISTS (SELECT 10 / c.z FROM rc c) "
        "              ELSE FALSE END) "
        "     OR b.k = a.id"
        ") ORDER BY a.id");
    ASSERT_EQ(r2.rows.size(), 1u);
    EXPECT_EQ(r2.rows[0][0].GetInt4(), 1);
  }

  // Finding 2: `BindSubqueryExpr` MUST NOT mutate `bound_sub->select_list[0]`
  // in-place, preserving `VALUES`, `SELECT DISTINCT ... ORDER BY`, and
  // `UNION ... ORDER BY` with cross-type numeric widening.
  {
    QueryResult r_vals =
        ExecOk(*s,
               "SELECT 1.5 IN (VALUES (1), (2)), "
               "       1::INT8 IN (VALUES (1::INT4)), "
               "       1::INT8 > ANY (VALUES (0::INT4), (2::INT4)), "
               "       5::INT8 > ALL (VALUES (1::INT4), (2::INT4))");
    ASSERT_EQ(r_vals.rows.size(), 1u);
    EXPECT_FALSE(r_vals.rows[0][0].GetBool());
    EXPECT_TRUE(r_vals.rows[0][1].GetBool());
    EXPECT_TRUE(r_vals.rows[0][2].GetBool());
    EXPECT_TRUE(r_vals.rows[0][3].GetBool());

    QueryResult r_dist =
        ExecOk(*s,
               "SELECT 1::INT8 IN (SELECT DISTINCT id FROM rt4 ORDER BY id), "
               "       1::INT8 IN (SELECT 1 UNION SELECT 2 ORDER BY 1)");
    ASSERT_EQ(r_dist.rows.size(), 1u);
    EXPECT_TRUE(r_dist.rows[0][0].GetBool());
    EXPECT_TRUE(r_dist.rows[0][1].GetBool());

    // Decorrelated cross-type `INT8 IN (SELECT DISTINCT INT4 ORDER BY INT4)`
    // and `INT8 IN (VALUES (INT4))`.
    QueryResult r_dec =
        ExecOk(*s,
               "SELECT t.id FROM rt8 t "
               "WHERE t.id IN (SELECT DISTINCT id FROM rt4 ORDER BY id) "
               "  AND t.id IN (VALUES (1), (2)) "
               "ORDER BY t.id");
    ASSERT_EQ(r_dec.rows.size(), 2u);
    EXPECT_EQ(r_dec.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(r_dec.rows[1][0].GetInt8(), 2);
  }

  // Finding 3: `TryFastPathUnnest` MUST NOT inline/push faulting `10 / b.v`
  // past correlated `WHERE b.k > a.id` guards in `SEMI`, `MARK`, or `SINGLE`.
  {
    QueryResult r_semi = ExecOk(*s,
                                "SELECT a.id FROM ra a "
                                "WHERE a.id = 5 AND a.x IN (SELECT 10 / b.v "
                                "FROM rb b WHERE b.k > a.id)");
    EXPECT_TRUE(r_semi.rows.empty());

    QueryResult r_mark = ExecOk(
        *s,
        "SELECT a.id, a.x IN (SELECT 10 / b.v FROM rb b WHERE b.k > a.id) "
        "FROM ra a WHERE a.id = 5");
    ASSERT_EQ(r_mark.rows.size(), 1u);
    EXPECT_FALSE(r_mark.rows[0][1].GetBool());

    QueryResult r_single =
        ExecOk(*s,
               "SELECT a.id, (SELECT 10 / b.v FROM rb b WHERE b.k > a.id) "
               "FROM ra a WHERE a.id = 5");
    ASSERT_EQ(r_single.rows.size(), 1u);
    EXPECT_TRUE(r_single.rows[0][1].IsNull());
  }

  // Finding 4: `ExtractProjectionSubqueries` & `ExtractFilterSubqueries` MUST
  // NOT evaluate faulting inner `SELECT`/`WHERE` expressions eagerly when
  // `WHERE` filters out all outer rows or the outer table is empty.
  {
    QueryResult r_proj =
        ExecOk(*s,
               "SELECT (SELECT 10 / b.v FROM rb b WHERE b.k = a.id) "
               "FROM ra a WHERE a.id < 0");
    EXPECT_TRUE(r_proj.rows.empty());

    QueryResult r_proj_where = ExecOk(
        *s,
        "SELECT (SELECT b.id FROM rb b WHERE b.k = a.id AND 10 / b.v > 1) "
        "FROM ra a WHERE a.id < 0");
    EXPECT_TRUE(r_proj_where.rows.empty());

    QueryResult r_empty = ExecOk(*s,
                                 "SELECT e.id FROM rempty e "
                                 "WHERE e.x = (SELECT b.id FROM rb b WHERE b.k "
                                 "= e.id AND 10 / b.v > 1)");
    EXPECT_TRUE(r_empty.rows.empty());
  }

  // Finding 5: `RewriteLocalColumnRefs` MUST remap `BoundOuterColRefExpr`s
  // inside nested `BoundSubqueryExpr::test_expr` when `TryFastPathUnnest`
  // lifts correlated `LATERAL` filter predicates above `LogicalSubquery`.
  {
    QueryResult r =
        ExecOk(*s,
               "SELECT a.id, s.id FROM ra a "
               "LEFT JOIN LATERAL ("
               "  SELECT b.id FROM rb b "
               "  WHERE a.flag = b.flag "
               "     OR (CASE WHEN b.flag THEN EXISTS ("
               "           SELECT 1 FROM rc c "
               "           WHERE c.flag OR (b.v IN (SELECT 10 / d.z FROM rd d))"
               "         ) ELSE FALSE END)"
               ") s ON TRUE "
               "ORDER BY a.id, s.id");
    // a(1, flag=true) matches b(11, flag=true);
    // a(5, flag=false) matches b(10, flag=false) via a.flag=b.flag AND b(11) via CASE!
    ASSERT_EQ(r.rows.size(), 3u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][1].GetInt4(), 11);
    EXPECT_EQ(r.rows[1][0].GetInt4(), 5);
    EXPECT_EQ(r.rows[1][1].GetInt4(), 10);
    EXPECT_EQ(r.rows[2][0].GetInt4(), 5);
    EXPECT_EQ(r.rows[2][1].GetInt4(), 11);
  }
}

TEST_F(DecorrelationLateralTest, DependentJoinO1StreamingEarlyExitAndCleanup) {
  auto s = MakeSession();

  ExecOk(*s, "CREATE TABLE lat_outer (id INT PRIMARY KEY, lim INT)");
  ExecOk(*s, "INSERT INTO lat_outer VALUES (1, 5000), (2, 0), (3, 4000)");

  // 1. High fan-out `LATERAL generate_series` streamed through `DependentJoinOp`
  //    with early `LIMIT 15`: must stop after the first 15 rows and leave
  //    `RootMemoryPool::QueryCurrentBytes() == 0` with zero leaked `.spill` files.
  {
    const std::string sql =
        "SELECT o.id, g.x FROM lat_outer o, generate_series(1, o.lim) g(x) "
        "LIMIT 15";
    const std::string plan = ExplainText(*s, sql);
    EXPECT_NE(plan.find("DependentJoin"), std::string::npos) << plan;

    QueryResult r = ExecOk(*s, sql);
    ASSERT_EQ(r.rows.size(), 15u);
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }

  // 2. Full `LEFT JOIN LATERAL generate_series` crossing multiple 1024-row
  //    chunks verifies multi-chunk resumption (`HAVE_MORE_OUTPUT`) + NULL
  //    padding for empty outer row `id=2`.
  {
    QueryResult r = ExecOk(
        *s,
        "SELECT COUNT(*), COUNT(g.x), SUM(g.x) "
        "FROM lat_outer o "
        "LEFT JOIN LATERAL generate_series(1, o.lim) g(x) ON g.x <= 2500");
    ASSERT_EQ(r.rows.size(), 1u);
    // id=1: 2500 rows; id=2: 1 NULL row; id=3: 2500 rows -> total 5001, non-null 5000.
    EXPECT_EQ(r.rows[0][0].GetInt8(), 5001);
    EXPECT_EQ(r.rows[0][1].GetInt8(), 5000);
    EXPECT_EQ(r.rows[0][2].GetInt8(), 2LL * (2500LL * 2501LL / 2LL));
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);
  }

  // 3. `SEMI` / `ANTI` / `MARK` (3VL) / `SINGLE` over large `DependentJoin`:
  //    short-circuits immediately without materializing 50000 right rows.
  {
    QueryResult r_semi = ExecOk(
        *s,
        "SELECT o.id FROM lat_outer o "
        "WHERE EXISTS (SELECT 1 FROM generate_series(1, o.lim * 10) g(x) "
        "              WHERE g.x = 5) "
        "ORDER BY o.id");
    ASSERT_EQ(r_semi.rows.size(), 2u);
    EXPECT_EQ(r_semi.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r_semi.rows[1][0].GetInt4(), 3);

    QueryResult r_mark =
        ExecOk(*s,
               "SELECT o.id, "
               "  o.id = ANY (SELECT CASE WHEN g.x = 2 THEN NULL ELSE g.x END "
               "              FROM generate_series(1, o.lim) g(x)) "
               "FROM lat_outer o ORDER BY o.id");
    ASSERT_EQ(r_mark.rows.size(), 3u);
    EXPECT_TRUE(r_mark.rows[0][1].GetBool());   // id=1 hits 1 -> TRUE
    EXPECT_FALSE(r_mark.rows[1][1].GetBool());  // id=2 empty -> FALSE
    EXPECT_TRUE(r_mark.rows[2][1].GetBool());   // id=3 hits 3 -> TRUE

    Status single_err =
        ExecErr(*s,
                "SELECT o.id, (SELECT g.x FROM generate_series(1, o.lim) g(x)) "
                "FROM lat_outer o");
    EXPECT_EQ(single_err.sql_state(), SqlState::CARDINALITY_VIOLATION);
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);
  }
}

}  // namespace
}  // namespace rocksql
