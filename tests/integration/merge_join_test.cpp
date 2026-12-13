// =============================================================================
// tests/integration/merge_join_test.cpp — Streaming PhysicalMergeJoin
// =============================================================================
//
// End-to-end integration tests for (`PhysicalMergeJoin`):
//   - All 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`)
//     with pre-sorted PK / index inputs (ZERO input Sorts!)
//   - Composite NULL key safety `(1, NULL)` vs `(1, 5)` under `ASC NULLS LAST`
//     and `DESC NULLS FIRST`
//   - `residual_condition` rejecting 100% of candidate matches (non-empty chunk
//     invariant + exact outer/unmatched emission)
//   - Duplicate-key M x N cross-products + skewed `RightGroupBuffer` spill
//     under `work_mem = '64kB'` with zero leftover `.spill` files
//   - Downstream `ORDER BY` Sort elimination (including `DESC` backward index
//     scans and reordered composite keys) + `LIMIT` early-stop
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshMergeJoinDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p32b_mj_" + tag);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

class MergeJoinTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshMergeJoinDir(tag);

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

  std::string ExplainText(Session& sess, const std::string& sql,
                          bool analyze = false) {
    const std::string prefix = analyze ? "EXPLAIN ANALYZE " : "EXPLAIN ";
    auto res = sess.Execute(prefix + sql);
    EXPECT_TRUE(res.ok()) << prefix << "failed for [" << sql
                          << "]: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return "";
    }
    std::string out;
    for (const auto& row : res.value().back().rows) {
      if (!row.empty() && !row[0].IsNull()) {
        if (!out.empty()) {
          out.push_back('\n');
        }
        out += row[0].GetText();
      }
    }
    return out;
  }

  std::vector<std::vector<std::string>> QueryRows(Session& sess,
                                                  const std::string& sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "Query failed for [" << sql
                          << "]: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return {};
    }
    std::vector<std::vector<std::string>> rows;
    for (const auto& r : res.value().back().rows) {
      std::vector<std::string> str_row;
      str_row.reserve(r.size());
      for (const Value& v : r) {
        if (v.IsNull()) {
          str_row.push_back("NULL");
        } else if (v.Type().id == TypeId::INT4) {
          str_row.push_back(std::to_string(v.GetInt4()));
        } else if (v.Type().id == TypeId::INT8) {
          str_row.push_back(std::to_string(v.GetInt8()));
        } else if (v.Type().id == TypeId::TEXT) {
          str_row.push_back(v.GetText());
        } else {
          str_row.push_back("?");
        }
      }
      rows.push_back(std::move(str_row));
    }
    return rows;
  }

  size_t CountSpillFiles() const {
    const auto tmp_dir = dir_ / "tmp";
    if (!std::filesystem::exists(tmp_dir)) {
      return 0;
    }
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(tmp_dir)) {
      if (entry.path().extension() == ".spill") {
        ++count;
      }
    }
    return count;
  }

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(MergeJoinTest, AllSixJoinTypesPreSortedPkAndResidualRejection) {
  auto sess = std::make_unique<Session>(db_.get());

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE lhs (id INT PRIMARY KEY, v INT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rhs (id INT PRIMARY KEY, w INT NOT NULL)")
          .ok());

  // lhs: ids 1..20 (v = id * 10); rhs: ids 10..30 (w = id * 100).
  // Overlap: 10..20 (11 rows); lhs-only: 1..9 (9 rows); rhs-only: 21..30 (10 rows).
  ASSERT_TRUE(sess->Execute("INSERT INTO lhs SELECT g, g * 10 "
                            "FROM generate_series(1, 20) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO rhs SELECT g, g * 100 "
                            "FROM generate_series(10, 30) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE lhs").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rhs").ok());

  // 1. INNER JOIN -> MergeJoin with ZERO Sort nodes!
  {
    const std::string sql =
        "SELECT l.id, l.v, r.w FROM lhs l INNER JOIN rhs r ON l.id = r.id";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("MergeJoin [INNER]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 11u);
    EXPECT_EQ(rows.front()[0], "10");
    EXPECT_EQ(rows.back()[0], "20");
  }

  // 2. LEFT JOIN -> MergeJoin [LEFT] with ZERO Sort!
  {
    const std::string sql =
        "SELECT l.id, r.id FROM lhs l LEFT JOIN rhs r ON l.id = r.id";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("MergeJoin [LEFT]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 20u);
    EXPECT_EQ(rows[0], (std::vector<std::string>{"1", "NULL"}));
    EXPECT_EQ(rows[8], (std::vector<std::string>{"9", "NULL"}));
    EXPECT_EQ(rows[9], (std::vector<std::string>{"10", "10"}));
    EXPECT_EQ(rows[19], (std::vector<std::string>{"20", "20"}));
  }

  // 3. RIGHT JOIN -> MergeJoin [RIGHT] with ZERO Sort!
  {
    const std::string sql =
        "SELECT l.id, r.id FROM lhs l RIGHT JOIN rhs r ON l.id = r.id";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("MergeJoin [RIGHT]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 21u);
    EXPECT_EQ(rows[0], (std::vector<std::string>{"10", "10"}));
    EXPECT_EQ(rows[10], (std::vector<std::string>{"20", "20"}));
    EXPECT_EQ(rows[11], (std::vector<std::string>{"NULL", "21"}));
    EXPECT_EQ(rows[20], (std::vector<std::string>{"NULL", "30"}));
  }

  // 4. FULL OUTER JOIN -> MergeJoin [FULL] with ZERO Sort!
  {
    const std::string sql =
        "SELECT l.id, r.id FROM lhs l FULL JOIN rhs r ON l.id = r.id";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("MergeJoin [FULL]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 30u);
    EXPECT_EQ(rows[0], (std::vector<std::string>{"1", "NULL"}));
    EXPECT_EQ(rows[9], (std::vector<std::string>{"10", "10"}));
    EXPECT_EQ(rows[20], (std::vector<std::string>{"NULL", "21"}));
    EXPECT_EQ(rows[29], (std::vector<std::string>{"NULL", "30"}));
  }

  // 5. SEMI JOIN (`EXISTS`) -> MergeJoin [SEMI]!
  {
    const std::string sql =
        "SELECT l.id FROM lhs l WHERE EXISTS "
        "(SELECT 1 FROM rhs r WHERE r.id = l.id)";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("MergeJoin [SEMI]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 11u);
    EXPECT_EQ(rows.front()[0], "10");
    EXPECT_EQ(rows.back()[0], "20");
  }

  // 6. ANTI JOIN (`NOT EXISTS`) -> MergeJoin [ANTI]!
  {
    const std::string sql =
        "SELECT l.id FROM lhs l WHERE NOT EXISTS "
        "(SELECT 1 FROM rhs r WHERE r.id = l.id)";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("MergeJoin [ANTI]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 9u);
    EXPECT_EQ(rows.front()[0], "1");
    EXPECT_EQ(rows.back()[0], "9");
  }

  // 7. Residual rejecting 100% of overlapping matches (`l.v + r.w < 0`):
  //    - INNER returns 0 rows cleanly (non-empty chunk loop invariant!)
  //    - FULL returns all 20 lhs NULL-padded + all 21 rhs NULL-padded = 41 rows!
  {
    const auto inner_zero =
        QueryRows(*sess,
                  "SELECT l.id, r.id FROM lhs l INNER JOIN rhs r "
                  "ON l.id = r.id AND l.v + r.w < 0");
    EXPECT_TRUE(inner_zero.empty());

    const auto full_all =
        QueryRows(*sess,
                  "SELECT l.id, r.id FROM lhs l FULL JOIN rhs r "
                  "ON l.id = r.id AND l.v + r.w < 0");
    EXPECT_EQ(full_all.size(), 41u);
  }

  sess.reset();
}

TEST_F(MergeJoinTest,
       CompositeNullKeysBackwardDescSortElimAndLimitShortCircuit) {
  auto sess = std::make_unique<Session>(db_.get());

  ASSERT_TRUE(sess->Execute("CREATE TABLE c_left ("
                            "id INT PRIMARY KEY, "
                            "k1 INT, "
                            "k2 INT)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE c_right ("
                            "id INT PRIMARY KEY, "
                            "k1 INT, "
                            "k2 INT)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_cl_k12 ON c_left(k1, k2)").ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_cr_k12 ON c_right(k1, k2)").ok());

  // Include tricky composite NULLs `(1, NULL)`, `(NULL, 5)`, `(NULL, NULL)`
  // alongside matching `(1, 5)` and `(2, 10)`!
  ASSERT_TRUE(sess->Execute("INSERT INTO c_left VALUES "
                            "(1, 1, 5), (2, 1, NULL), (3, 2, 10), "
                            "(4, NULL, 5), (5, NULL, NULL), (6, 3, 20)")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO c_right VALUES "
                            "(10, 1, 5), (11, 1, NULL), (12, 2, 10), "
                            "(13, NULL, 5), (14, NULL, NULL), (15, 4, 30)")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE c_left").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE c_right").ok());

  // 1. Composite NULLs under `ORDER BY l.k1 ASC, l.k2 ASC`: `(1, NULL)` MUST
  //    NOT match `(1, NULL)`, MUST NOT skip `(1, 5)`, and FULL JOIN emits every
  //    unmatched NULL-containing row exactly once!
  {
    const auto inner_asc =
        QueryRows(*sess,
                  "SELECT l.id, r.id FROM c_left l INNER JOIN c_right r "
                  "ON l.k1 = r.k1 AND l.k2 = r.k2 "
                  "ORDER BY l.k1 ASC, l.k2 ASC");
    ASSERT_EQ(inner_asc.size(), 2u);
    EXPECT_EQ(inner_asc[0], (std::vector<std::string>{"1", "10"}));
    EXPECT_EQ(inner_asc[1], (std::vector<std::string>{"3", "12"}));

    const auto full_rows =
        QueryRows(*sess,
                  "SELECT l.id, r.id FROM c_left l FULL JOIN c_right r "
                  "ON l.k1 = r.k1 AND l.k2 = r.k2");
    // 2 matched + 4 unmatched left + 4 unmatched right = 10 rows!
    EXPECT_EQ(full_rows.size(), 10u);
  }

  // 2. Composite NULLs under `DESC NULLS FIRST`: `(1, NULL)` arrives BEFORE
  //    `(1, 5)` in both streams -> still MUST match `(1, 5)` cleanly!
  {
    const auto left_desc =
        QueryRows(*sess,
                  "SELECT l.id, r.id FROM c_left l LEFT JOIN c_right r "
                  "ON l.k1 = r.k1 AND l.k2 = r.k2 "
                  "ORDER BY l.k1 DESC NULLS FIRST, l.k2 DESC NULLS FIRST");
    ASSERT_EQ(left_desc.size(), 6u);
    int matched = 0;
    for (const auto& r : left_desc) {
      if (r[0] == "1") {
        EXPECT_EQ(r[1], "10");
        ++matched;
      } else if (r[0] == "3") {
        EXPECT_EQ(r[1], "12");
        ++matched;
      } else {
        EXPECT_EQ(r[1], "NULL");
      }
    }
    EXPECT_EQ(matched, 2);
  }

  // 3. Downstream `ORDER BY a.id DESC LIMIT 5` over two PK tables ->
  //    `Limit -> MergeJoin -> (Backward IndexScan, Backward IndexScan)` with
  //    ZERO `Sort` and ZERO `TopN`!
  {
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE big_a (id INT PRIMARY KEY, va INT)").ok());
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE big_b (id INT PRIMARY KEY, vb INT)").ok());
    ASSERT_TRUE(sess->Execute("INSERT INTO big_a SELECT g, g * 2 "
                              "FROM generate_series(1, 200) AS g")
                    .ok());
    ASSERT_TRUE(sess->Execute("INSERT INTO big_b SELECT g, g * 3 "
                              "FROM generate_series(1, 200) AS g")
                    .ok());
    ASSERT_TRUE(sess->Execute("ANALYZE big_a").ok());
    ASSERT_TRUE(sess->Execute("ANALYZE big_b").ok());

    const std::string sql =
        "SELECT a.id, a.va, b.vb FROM big_a a INNER JOIN big_b b "
        "ON a.id = b.id ORDER BY a.id DESC LIMIT 5";
    const std::string plan = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_NE(plan.find("MergeJoin [INNER]"), std::string::npos) << plan;
    EXPECT_NE(plan.find("backward"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_EQ(rows[0][0], "200");
    EXPECT_EQ(rows[4][0], "196");
  }

  sess.reset();
}

TEST_F(MergeJoinTest, SkewedDuplicateKeyGroupSpillsUnderWorkMemAndCleansUp) {
  auto sess = std::make_unique<Session>(db_.get());

  ASSERT_TRUE(sess->Execute("CREATE TABLE dup_l ("
                            "id INT NOT NULL, "
                            "k INT NOT NULL, "
                            "lpad TEXT NOT NULL, "
                            "PRIMARY KEY (k, id))")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE dup_r ("
                            "id INT NOT NULL, "
                            "k INT NOT NULL, "
                            "rpad TEXT NOT NULL, "
                            "PRIMARY KEY (k, id))")
                  .ok());

  // Key `k = 1`: 10 left rows x 80 right rows (each right row ~2 KiB -> ~160 KiB
  // > 64 KiB `work_mem`!), forcing `RightGroupBuffer` to spill and rewind
  // across 10 left rows -> 800 matched rows!
  // Plus unmatched left (`k = 0`: 2 rows) and unmatched right (`k = 2`: 3 rows).
  ASSERT_TRUE(
      sess->Execute("INSERT INTO dup_l VALUES (1, 0, 'l0'), (2, 0, 'l1')")
          .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO dup_l "
                            "SELECT g + 10, 1, 'L_' || g::text "
                            "FROM generate_series(1, 10) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO dup_r "
                            "SELECT g, 1, repeat('R', 2000) || g::text "
                            "FROM generate_series(1, 80) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO dup_r VALUES "
                            "(201, 2, 'r0'), (202, 2, 'r1'), (203, 2, 'r2')")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE dup_l").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE dup_r").ok());

  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());

  const std::string sql =
      "SELECT l.id, r.id, r.rpad FROM dup_l l FULL JOIN dup_r r "
      "ON l.k = r.k ORDER BY l.k ASC";
  const std::string plan = ExplainText(*sess, sql, /*analyze=*/true);
  EXPECT_NE(plan.find("MergeJoin [FULL]"), std::string::npos) << plan;
  EXPECT_NE(plan.find("spill="), std::string::npos) << plan;

  const auto rows = QueryRows(*sess, sql);
  // 2 unmatched left + (10 * 80 = 800) matched + 3 unmatched right = 805 rows!
  EXPECT_EQ(rows.size(), 805u);

  // Zero leftover `.spill` files after completion!
  EXPECT_EQ(CountSpillFiles(), 0u);

  sess.reset();
}

TEST_F(MergeJoinTest,
       VolatileKeyDisqualifiesMergeJoinWideningCastAndConstAlign) {
  auto sess = std::make_unique<Session>(db_.get());

  // 1. P0 #1: VOLATILE join key (`nextval`) MUST NOT choose MergeJoin (which
  //    would evaluate the key twice per row across SortSink + MergeJoinSource!).
  ASSERT_TRUE(sess->Execute("CREATE TABLE va (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE vb (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(sess->Execute("CREATE SEQUENCE mj_vol_seq").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO va SELECT g FROM generate_series(1, 20) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO vb SELECT g FROM generate_series(1, 20) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE va").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE vb").ok());

  {
    const std::string sql =
        "SELECT va.id, vb.id FROM va JOIN vb "
        "ON (va.id * 0 + nextval('mj_vol_seq'))::int = vb.id "
        "ORDER BY vb.id LIMIT 5";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("HashJoin"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 5u);
    // `nextval('mj_vol_seq')` must have advanced ONCE per `va` row (20 total,
    // NOT 40!), so the next `nextval` is 21.
    const auto seq_next = QueryRows(*sess, "SELECT nextval('mj_vol_seq')");
    ASSERT_EQ(seq_next.size(), 1u);
    EXPECT_EQ(seq_next[0][0], "21");
  }

  // 2. P2 #5: Lossless `INT4 -> INT8` widening cast across PK-ordered tables
  //    selects `MergeJoin` with ZERO input Sorts!
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE t4 (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE t8 (id BIGINT PRIMARY KEY, w INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t4 SELECT g, g * 2 "
                            "FROM generate_series(1, 50) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t8 SELECT g, g * 3 "
                            "FROM generate_series(1, 50) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE t4").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE t8").ok());

  {
    const std::string sql =
        "SELECT t4.id, t8.w FROM t4 JOIN t8 ON t4.id = t8.id "
        "ORDER BY t4.id ASC LIMIT 5";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("MergeJoin [INNER]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_EQ(rows[0][0], "1");
    EXPECT_EQ(rows[4][0], "5");
  }

  // 3. P2 #4: Leading constant `WHERE a.k = 5 ORDER BY a.k ASC, a.y DESC`
  //    still aligns MergeJoin on `y DESC` and eliminates Sort!
  ASSERT_TRUE(sess->Execute("CREATE TABLE ca (k INT NOT NULL, y INT NOT NULL, "
                            "PRIMARY KEY (k, y))")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE cb (y INT PRIMARY KEY, w INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO ca SELECT 5, g "
                            "FROM generate_series(1, 40) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO cb SELECT g, g * 10 "
                            "FROM generate_series(1, 40) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE ca").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE cb").ok());

  {
    const std::string sql =
        "SELECT ca.k, ca.y, cb.w FROM ca JOIN cb ON ca.y = cb.y "
        "WHERE ca.k = 5 ORDER BY ca.k ASC, ca.y DESC LIMIT 5";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("MergeJoin [INNER]"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_EQ(rows[0][1], "40");
    EXPECT_EQ(rows[4][1], "36");
  }

  sess.reset();
}

}  // namespace
}  // namespace rocksql
