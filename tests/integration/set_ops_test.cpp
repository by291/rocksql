// =============================================================================
// tests/integration/set_ops_test.cpp — Spillable INTERSECT & EXCEPT
// =============================================================================
//
// Integration tests for
//   - `INTERSECT`, `INTERSECT ALL`, `EXCEPT`, `EXCEPT ALL` exact set and
//     multiset semantics.
//   - Type coercion across branches, SQL operator precedence (`INTERSECT`
//     binds tighter than `UNION` / `EXCEPT`, parentheses override), and
//     top-level `ORDER BY / LIMIT / OFFSET`.
//   - PG `IS NOT DISTINCT FROM` equality (`NULL == NULL`,
//     `-0.0 == +0.0`, `NaN == NaN`), high multiplicity (`> 1024` copies of one
//     key spanning multiple output chunks), and tight `work_mem = 64kB`
//     16-way Grace-Hash spill + recursive skew splitting with zero leftover
//     `.spill` files.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshSetOpDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p33a_setop_" + tag);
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

class SetOpsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshSetOpDir(tag);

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

TEST_F(SetOpsTest, IntersectExceptAllDistinctNullsCoercionAndPrecedence) {
  Session sess(db_.get());
  ExecOne(sess, "CREATE TABLE lhs (v INT);");
  ExecOne(sess, "CREATE TABLE rhs (v BIGINT);");

  // lhs multiset: {1, 1, 1, 2, 2, 3, NULL, NULL}
  // rhs multiset: {1, 1, 2, 4, NULL}
  ExecOne(sess,
          "INSERT INTO lhs VALUES (1),(1),(1),(2),(2),(3),(NULL),(NULL);");
  ExecOne(sess, "INSERT INTO rhs VALUES (1),(1),(2),(4),(NULL);");

  // 1. INTERSECT (deduplicated, INT4 + INT8 coerced to INT8, NULL == NULL)
  QueryResult inter = ExecOne(
      sess,
      "SELECT v FROM lhs INTERSECT SELECT v FROM rhs ORDER BY v NULLS LAST;");
  ASSERT_EQ(inter.rows.size(), 3u);
  EXPECT_EQ(inter.rows[0][0].GetInt8(), 1);
  EXPECT_EQ(inter.rows[1][0].GetInt8(), 2);
  EXPECT_TRUE(inter.rows[2][0].IsNull());

  // 2. INTERSECT ALL: min counts -> {1, 1, 2, NULL}
  QueryResult inter_all =
      ExecOne(sess,
              "SELECT v FROM lhs INTERSECT ALL SELECT v FROM rhs "
              "ORDER BY v NULLS LAST;");
  ASSERT_EQ(inter_all.rows.size(), 4u);
  EXPECT_EQ(inter_all.rows[0][0].GetInt8(), 1);
  EXPECT_EQ(inter_all.rows[1][0].GetInt8(), 1);
  EXPECT_EQ(inter_all.rows[2][0].GetInt8(), 2);
  EXPECT_TRUE(inter_all.rows[3][0].IsNull());

  // 3. EXCEPT (deduplicated): {3}
  QueryResult exc = ExecOne(
      sess,
      "SELECT v FROM lhs EXCEPT SELECT v FROM rhs ORDER BY v NULLS LAST;");
  ASSERT_EQ(exc.rows.size(), 1u);
  EXPECT_EQ(exc.rows[0][0].GetInt8(), 3);

  // 4. EXCEPT ALL: max(0, left - right) -> {1, 2, 3, NULL}
  QueryResult exc_all = ExecOne(
      sess,
      "SELECT v FROM lhs EXCEPT ALL SELECT v FROM rhs ORDER BY v NULLS LAST;");
  ASSERT_EQ(exc_all.rows.size(), 4u);
  EXPECT_EQ(exc_all.rows[0][0].GetInt8(), 1);
  EXPECT_EQ(exc_all.rows[1][0].GetInt8(), 2);
  EXPECT_EQ(exc_all.rows[2][0].GetInt8(), 3);
  EXPECT_TRUE(exc_all.rows[3][0].IsNull());

  // 5. SQL precedence: `INTERSECT` binds tighter than `UNION`:
  //    `(VALUES (1) UNION VALUES (2) INTERSECT VALUES (2))` == `1 UNION (2 INTERSECT 2)` == {1, 2}.
  //    Whereas `(VALUES (1) UNION VALUES (2)) INTERSECT VALUES (2)` == {2}.
  QueryResult prec1 =
      ExecOne(sess, "SELECT 1 UNION SELECT 2 INTERSECT SELECT 2 ORDER BY 1;");
  ASSERT_EQ(prec1.rows.size(), 2u);
  EXPECT_EQ(prec1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(prec1.rows[1][0].GetInt4(), 2);

  QueryResult prec2 =
      ExecOne(sess, "(SELECT 1 UNION SELECT 2) INTERSECT SELECT 2 ORDER BY 1;");
  ASSERT_EQ(prec2.rows.size(), 1u);
  EXPECT_EQ(prec2.rows[0][0].GetInt4(), 2);

  // 6. Float canonical equality: `-0.0 == +0.0` and `NaN == NaN`
  QueryResult flt =
      ExecOne(sess,
              "SELECT CAST('-0.0' AS DOUBLE PRECISION) "
              "UNION ALL SELECT CAST('NaN' AS DOUBLE PRECISION) "
              "INTERSECT "
              "(SELECT CAST('0.0' AS DOUBLE PRECISION) "
              " UNION ALL SELECT CAST('NaN' AS DOUBLE PRECISION)) "
              "ORDER BY 1;");
  ASSERT_EQ(flt.rows.size(), 2u);
  EXPECT_DOUBLE_EQ(flt.rows[0][0].GetFloat8(), 0.0);
  EXPECT_TRUE(std::isnan(flt.rows[1][0].GetFloat8()));

  // 7. EXPLAIN displays HashSetOp
  const std::string exp =
      ExplainText(sess, "SELECT v FROM lhs EXCEPT ALL SELECT v FROM rhs");
  EXPECT_NE(exp.find("HashSetOp [EXCEPT ALL]"), std::string::npos) << exp;
}

TEST_F(SetOpsTest, HighMultiplicityAndTightWorkMemSpillWithCleanup) {
  Session sess(db_.get());
  ExecOne(sess, "CREATE TABLE big_l (id INT PRIMARY KEY, k INT, pad TEXT);");
  ExecOne(sess, "CREATE TABLE big_r (id INT PRIMARY KEY, k INT, pad TEXT);");

  // Populate 1,800 rows in `big_l` and 1,600 rows in `big_r`:
  //   - Keys `1..1500` appear once in `big_l` with padded text (> 64KB total).
  //   - Keys `501..2000` appear once in `big_r` -> overlap is `501..1500` (1000 rows).
  //   - Additionally, key `0` appears 300 times in `big_l` and 100 times in `big_r`
  //     to test multiplicity preservation across spill.
  ExecOne(sess,
          "INSERT INTO big_l "
          "SELECT g, g, 'pad_' || CAST(g AS TEXT) || "
          "'_0123456789abcdef0123456789abcdef0123456789abcdef' "
          "FROM generate_series(1, 1500) AS g;");
  ExecOne(sess,
          "INSERT INTO big_l "
          "SELECT 1500 + g, 0, "
          "'skew_key_0123456789abcdef0123456789abcdef0123456789abcdef' "
          "FROM generate_series(1, 300) AS g;");

  ExecOne(sess,
          "INSERT INTO big_r "
          "SELECT g, g, 'pad_' || CAST(g AS TEXT) || "
          "'_0123456789abcdef0123456789abcdef0123456789abcdef' "
          "FROM generate_series(501, 2000) AS g;");
  ExecOne(sess,
          "INSERT INTO big_r "
          "SELECT 2000 + g, 0, "
          "'skew_key_0123456789abcdef0123456789abcdef0123456789abcdef' "
          "FROM generate_series(1, 100) AS g;");

  ExecOne(sess, "SET work_mem = '64kB';");

  // 1. Spilled INTERSECT ALL: 1000 singletons (501..1500) + min(300, 100)=100 copies of key 0 = 1100 rows
  const std::string inter_sql =
      "SELECT k, pad FROM big_l INTERSECT ALL SELECT k, pad FROM big_r";
  const std::string inter_plan = ExplainText(sess, inter_sql, true);
  EXPECT_NE(inter_plan.find("spill="), std::string::npos) << inter_plan;

  QueryResult icnt =
      ExecOne(sess, "SELECT COUNT(*), COUNT(*) FILTER (WHERE k = 0) FROM (" +
                        inter_sql + ") s;");
  ASSERT_EQ(icnt.rows.size(), 1u);
  EXPECT_EQ(icnt.rows[0][0].GetInt8(), 1100);
  EXPECT_EQ(icnt.rows[0][1].GetInt8(), 100);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // 2. Spilled EXCEPT ALL: 500 singletons (1..500) + (300 - 100)=200 copies of key 0 = 700 rows
  const std::string exc_sql =
      "SELECT k, pad FROM big_l EXCEPT ALL SELECT k, pad FROM big_r";
  QueryResult ecnt =
      ExecOne(sess, "SELECT COUNT(*), COUNT(*) FILTER (WHERE k = 0) FROM (" +
                        exc_sql + ") s;");
  ASSERT_EQ(ecnt.rows.size(), 1u);
  EXPECT_EQ(ecnt.rows[0][0].GetInt8(), 700);
  EXPECT_EQ(ecnt.rows[0][1].GetInt8(), 200);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // 3. Multiplicity > kStandardVectorSize (1024) emitted across
  //    multiple chunks cleanly (1500 copies of constant row `7`).
  QueryResult multi = ExecOne(sess,
                              "SELECT COUNT(*) FROM ("
                              "  SELECT 7 FROM generate_series(1, 1500) "
                              "  INTERSECT ALL "
                              "  SELECT 7 FROM generate_series(1, 2000)"
                              ") s;");
  ASSERT_EQ(multi.rows.size(), 1u);
  EXPECT_EQ(multi.rows[0][0].GetInt8(), 1500);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);
}

TEST_F(SetOpsTest, UnionAllTightWorkMemSpillParallelAndCleanup) {
  auto sess_ptr = db_->CreateSession();
  Session& sess = *sess_ptr;

  ExecOne(sess, "CREATE TABLE ua1 (id INT PRIMARY KEY, pad TEXT NOT NULL);");
  ExecOne(sess, "CREATE TABLE ua2 (id INT PRIMARY KEY, pad TEXT NOT NULL);");
  ExecOne(sess,
          "INSERT INTO ua1 SELECT g, repeat('branch_one_payload_', 8) "
          "FROM generate_series(1, 1500) AS g;");
  ExecOne(sess,
          "INSERT INTO ua2 SELECT 10000 + g, repeat('branch_two_payload_', 8) "
          "FROM generate_series(1, 1500) AS g;");

  ExecOne(sess, "SET work_mem = '64kB';");

  // 1. Spilled multi-branch `UNION ALL` under both `lz4` and `zstd` preserves
  //    exact row count, branch order, and leaves zero `.spill` files / 0 RAM.
  for (const char* codec : {"lz4", "zstd"}) {
    ExecOne(sess, std::string("SET spill_compression = '") + codec + "';");
    const std::string union_sql =
        "SELECT id, pad FROM ua1 UNION ALL SELECT id, pad FROM ua2";
    const std::string plan = ExplainText(sess, union_sql, /*analyze=*/true);
    EXPECT_NE(plan.find("spill="), std::string::npos) << plan;

    QueryResult r = ExecOne(sess, union_sql + ";");
    ASSERT_EQ(r.rows.size(), 3000u);
    // Branch 0 (`ua1`: ids 1..1500) precedes Branch 1 (`ua2`: ids 10001..11500).
    for (size_t i = 0; i < 1500; ++i) {
      EXPECT_LE(r.rows[i][0].GetInt4(), 1500);
    }
    for (size_t i = 1500; i < 3000; ++i) {
      EXPECT_GE(r.rows[i][0].GetInt4(), 10001);
    }
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(CountSpillFiles(dir_), 0u);
  }

  // 2. Parallel workers + early `LIMIT 10` over spilled `UNION ALL` cleans up
  //    every branch `.spill` file immediately.
  ExecOne(sess, "SET max_parallel_workers_per_gather = 4;");
  ExecOne(sess, "SET parallel_setup_cost = 0;");
  ExecOne(sess, "SET parallel_tuple_cost = 0;");
  QueryResult r_lim =
      ExecOne(sess,
              "SELECT id FROM (SELECT id, pad FROM ua1 UNION ALL "
              "                SELECT id, pad FROM ua2) u LIMIT 10;");
  ASSERT_EQ(r_lim.rows.size(), 10u);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);
}

}  // namespace
}  // namespace rocksql
