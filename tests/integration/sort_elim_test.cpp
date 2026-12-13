// =============================================================================
// tests/integration/sort_elim_test.cpp — Backward IndexScan & Sort Elim
// =============================================================================
//
// End-to-end integration tests for
//   - PK SeqScan ASC Sort elimination & Backward PK IndexScan DESC LIMIT
//   - Secondary index Backward scan + covering backward scan + NULLS FIRST/LAST
//   - Single-column nullable UNIQUE(u) 4-way ordering (ASC/DESC x NULLS F/L)
//   - Multi-column nullable UNIQUE(a, b) safety (keeps Sort)
//   - Composite index `WHERE a = 5 ORDER BY b DESC` & `IN (...) ORDER BY DESC`
//   - CTE / derived table `LogicalSubquery` order propagation
//   - Unindexed rare filter cost-based SeqScan retention
//   - MVCC RYOW + Snapshot Isolation + SERIALIZABLE (SSI) backward ordered scan
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshSortElimDir(const std::string& tag) {
  static std::atomic<uint64_t> counter{0};
  const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
  auto dir = std::filesystem::temp_directory_path() /
             ("rocksql_p32b_sortelim_" + tag + "_" + std::to_string(id));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

class SortElimTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshSortElimDir(tag);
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

  std::string ExplainText(Session& sess, const std::string& sql) {
    auto res = sess.Execute("EXPLAIN " + sql);
    EXPECT_TRUE(res.ok()) << "EXPLAIN failed for [" << sql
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

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(SortElimTest, PkBackwardCoveringUniqueNullsAndSubquerySortElim) {
  auto sess = std::make_unique<Session>(db_.get());

  ASSERT_TRUE(sess->Execute("CREATE TABLE items ("
                            "id INT PRIMARY KEY, "
                            "grp INT NOT NULL, "
                            "score INT, "
                            "u INT UNIQUE, "
                            "rare INT NOT NULL, "
                            "tag TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_score ON items(score)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE INDEX idx_grp_score ON items(grp, score)").ok());

  // Populate 120 rows with NULLs in `score` and `u`, plus 1 rare row (`rare=1`).
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  for (int i = 1; i <= 120; ++i) {
    const std::string score_str =
        (i % 25 == 0) ? "NULL" : std::to_string((i * 17) % 100);
    const std::string u_str = (i % 30 == 0) ? "NULL" : std::to_string(i * 10);
    const int grp = (i % 4) + 1;
    const int rare = (i == 77) ? 1 : 0;
    ASSERT_TRUE(sess->Execute("INSERT INTO items VALUES (" + std::to_string(i) +
                              ", " + std::to_string(grp) + ", " + score_str +
                              ", " + u_str + ", " + std::to_string(rare) +
                              ", 't" + std::to_string(i) + "')")
                    .ok());
  }
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE items").ok());

  // 1. PK `ORDER BY id ASC` (and `ASC NULLS FIRST` because PK is NOT NULL):
  //    SeqScan eliminates Sort!
  {
    const std::string plan =
        ExplainText(*sess, "SELECT id, tag FROM items ORDER BY id ASC LIMIT 5");
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;

    const std::string plan_nf = ExplainText(
        *sess, "SELECT id FROM items ORDER BY id ASC NULLS FIRST LIMIT 5");
    EXPECT_EQ(plan_nf.find("Sort"), std::string::npos) << plan_nf;
  }

  // 2. PK `ORDER BY id DESC LIMIT 5` -> Backward PK IndexScan, ZERO Sort!
  {
    const std::string sql =
        "SELECT id, tag FROM items ORDER BY id DESC LIMIT 5";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("backward"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_EQ(rows[0][0], "120");
    EXPECT_EQ(rows[4][0], "116");
  }

  // 3. Covering Backward Secondary Index Scan:
  //    `SELECT score, id FROM items ORDER BY score DESC NULLS FIRST LIMIT 6`
  {
    const std::string sql =
        "SELECT score, id FROM items ORDER BY score DESC NULLS FIRST LIMIT 6";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_score"), std::string::npos) << plan;
    EXPECT_NE(plan.find("covering"), std::string::npos) << plan;
    EXPECT_NE(plan.find("backward"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 6u);
    // 4 NULL scores (ids 25, 50, 75, 100) come FIRST in DESC NULLS FIRST!
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(rows[i][0], "NULL");
    }
    EXPECT_NE(rows[4][0], "NULL");
  }

  // 4. Nullable `ORDER BY score ASC NULLS FIRST` MUST keep Sort/TopN (index
  //    stores NULLs last in ASC), whereas `WHERE score IS NOT NULL` eliminates
  //    Sort/TopN completely!
  {
    const std::string plan_keep = ExplainText(
        *sess,
        "SELECT score FROM items ORDER BY score ASC NULLS FIRST LIMIT 5");
    EXPECT_TRUE(plan_keep.find("Sort") != std::string::npos ||
                plan_keep.find("TopN") != std::string::npos)
        << plan_keep;

    const auto rows = QueryRows(
        *sess,
        "SELECT score FROM items ORDER BY score ASC NULLS FIRST LIMIT 5");
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_EQ(rows[0][0], "NULL");
    EXPECT_EQ(rows[3][0], "NULL");
    EXPECT_NE(rows[4][0], "NULL");

    const std::string plan_elim =
        ExplainText(*sess,
                    "SELECT score FROM items WHERE score IS NOT NULL "
                    "ORDER BY score ASC NULLS FIRST LIMIT 5");
    EXPECT_EQ(plan_elim.find("Sort"), std::string::npos) << plan_elim;
    EXPECT_NE(plan_elim.find("idx_score"), std::string::npos) << plan_elim;
  }

  // 5. Single-column nullable UNIQUE(u): ALL FOUR combinations eliminate Sort
  //    with exact PostgreSQL NULL placement!
  struct UniqueCase {
    std::string order_clause;
    bool nulls_at_front;
    std::string first_non_null;
  };
  const std::vector<UniqueCase> unique_cases = {
      {"ORDER BY u ASC NULLS LAST", false, "10"},
      {"ORDER BY u ASC NULLS FIRST", true, "10"},
      {"ORDER BY u DESC NULLS FIRST", true, "1190"},
      {"ORDER BY u DESC NULLS LAST", false, "1190"},
  };
  for (const UniqueCase& uc : unique_cases) {
    const std::string sql =
        "SELECT u FROM items " + uc.order_clause + " LIMIT 6";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << uc.order_clause << "\n"
                                                    << plan;
    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 6u);
    if (uc.nulls_at_front) {
      // 4 NULLs (ids 30, 60, 90, 120) appear first, followed by extreme value.
      for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(rows[i][0], "NULL") << uc.order_clause;
      }
      EXPECT_EQ(rows[4][0], uc.first_non_null) << uc.order_clause;
    } else {
      EXPECT_EQ(rows[0][0], uc.first_non_null) << uc.order_clause;
    }
  }

  // 6. Existing LogicalIndexScan flipped to BACKWARD:
  //    a) `WHERE grp = 2 ORDER BY score DESC NULLS FIRST` (composite index)
  //    b) `WHERE id IN (10, 2, 7, 1) ORDER BY id DESC` (multi-range)
  {
    const std::string sql_comp =
        "SELECT score FROM items WHERE grp = 2 "
        "ORDER BY score DESC NULLS FIRST LIMIT 5";
    const std::string plan_comp = ExplainText(*sess, sql_comp);
    EXPECT_EQ(plan_comp.find("Sort"), std::string::npos) << plan_comp;
    EXPECT_NE(plan_comp.find("idx_grp_score"), std::string::npos) << plan_comp;
    EXPECT_NE(plan_comp.find("backward"), std::string::npos) << plan_comp;

    const std::string sql_in =
        "SELECT id FROM items WHERE id IN (10, 2, 7, 1) ORDER BY id DESC";
    const std::string plan_in = ExplainText(*sess, sql_in);
    EXPECT_EQ(plan_in.find("Sort"), std::string::npos) << plan_in;
    EXPECT_NE(plan_in.find("backward"), std::string::npos) << plan_in;

    const auto rows_in = QueryRows(*sess, sql_in);
    ASSERT_EQ(rows_in.size(), 4u);
    EXPECT_EQ(rows_in[0][0], "10");
    EXPECT_EQ(rows_in[1][0], "7");
    EXPECT_EQ(rows_in[2][0], "2");
    EXPECT_EQ(rows_in[3][0], "1");
  }

  // 7. CTE / derived table (`LogicalSubquery`) propagates required order!
  {
    const std::string sql =
        "WITH cte AS (SELECT id, score FROM items) "
        "SELECT id, score FROM cte ORDER BY score DESC NULLS FIRST LIMIT 5";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_score"), std::string::npos) << plan;
    EXPECT_NE(plan.find("backward"), std::string::npos) << plan;
  }

  // 8. Rare unindexed filter (`rare = 1`, sel = 1/120) with `LIMIT 5`:
  //    cost model MUST NOT choose a non-covering full index scan over SeqScan!
  {
    const std::string sql =
        "SELECT id, tag FROM items WHERE rare = 1 ORDER BY score DESC LIMIT 5";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;
    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(rows[0][0], "77");
  }

  sess.reset();
}

TEST_F(SortElimTest, MultiColumnNullableUniqueKeepsSortAndExactOrder) {
  auto sess = std::make_unique<Session>(db_.get());

  ASSERT_TRUE(sess->Execute("CREATE TABLE pairs ("
                            "id INT PRIMARY KEY, "
                            "a INT, "
                            "b INT, "
                            "UNIQUE (a, b))")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO pairs VALUES "
                            "(1, 10, NULL), "
                            "(2, 10, 5), "
                            "(3, 20, NULL), "
                            "(4, 5, 100), "
                            "(5, NULL, 1)")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE pairs").ok());

  // Multi-column nullable UNIQUE(a, b) stores `(10, NULL)` in `0x00` and
  // `(10, 5)` in `0x01`, so scanning the index directly would interleave `a`!
  // Planner MUST keep `Sort` and return exact `(a ASC, b ASC)` order.
  const std::string sql = "SELECT a, b FROM pairs ORDER BY a ASC, b ASC";
  const std::string plan = ExplainText(*sess, sql);
  EXPECT_NE(plan.find("Sort"), std::string::npos) << plan;

  const auto rows = QueryRows(*sess, sql);
  ASSERT_EQ(rows.size(), 5u);
  EXPECT_EQ(rows[0][0], "5");
  EXPECT_EQ(rows[0][1], "100");
  EXPECT_EQ(rows[1][0], "10");
  EXPECT_EQ(rows[1][1], "5");
  EXPECT_EQ(rows[2][0], "10");
  EXPECT_EQ(rows[2][1], "NULL");
  EXPECT_EQ(rows[3][0], "20");
  EXPECT_EQ(rows[3][1], "NULL");
  EXPECT_EQ(rows[4][0], "NULL");
  EXPECT_EQ(rows[4][1], "1");

  sess.reset();
}

TEST_F(SortElimTest, BackwardOrderedScanMvccRyowAndSerializableSsi) {
  auto s1 = std::make_unique<Session>(db_.get());
  auto s2 = std::make_unique<Session>(db_.get());

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE acct (id INT PRIMARY KEY, grp INT, bal INT)")
          .ok());
  ASSERT_TRUE(s1->Execute("CREATE INDEX idx_bal ON acct(bal)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO acct VALUES "
                          "(1, 1, 100), (2, 1, 200), (3, 2, 300), (4, 2, 400)")
                  .ok());
  ASSERT_TRUE(s1->Execute("ANALYZE acct").ok());

  // 1. RYOW + Snapshot isolation under backward PK scan:
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO acct VALUES (5, 1, 500)").ok());
  ASSERT_TRUE(s1->Execute("DELETE FROM acct WHERE id = 3").ok());

  const auto ryow_rows =
      QueryRows(*s1, "SELECT id FROM acct ORDER BY id DESC LIMIT 4");
  ASSERT_EQ(ryow_rows.size(), 4u);
  EXPECT_EQ(ryow_rows[0][0], "5");
  EXPECT_EQ(ryow_rows[1][0], "4");
  EXPECT_EQ(ryow_rows[2][0], "2");
  EXPECT_EQ(ryow_rows[3][0], "1");
  ASSERT_TRUE(s1->Execute("ROLLBACK").ok());

  // 2. SERIALIZABLE write-skew detected via backward index scan SIRead locks!
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
  ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());

  // Both transactions perform backward ordered scans (Sort eliminated ->
  // Backward IndexScan registering SIRead locks) and update disjoint rows.
  ASSERT_TRUE(s1->Execute("SELECT id FROM acct ORDER BY id DESC LIMIT 2").ok());
  ASSERT_TRUE(s2->Execute("SELECT id FROM acct ORDER BY id DESC LIMIT 2").ok());

  ASSERT_TRUE(s1->Execute("UPDATE acct SET bal = bal - 50 WHERE id = 3").ok());
  ASSERT_TRUE(s2->Execute("UPDATE acct SET bal = bal - 50 WHERE id = 4").ok());

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  auto c2 = s2->Execute("COMMIT");
  EXPECT_FALSE(c2.ok());
  EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);

  s1.reset();
  s2.reset();
}

TEST_F(SortElimTest, UniqueNullPartitionSkipNestedLimitAndEcPrefixSkip) {
  auto sess = std::make_unique<Session>(db_.get());

  // 1. P1 #3: Nullable single-column `UNIQUE(u)` with `WHERE u IS NOT NULL`
  //    and `ORDER BY u DESC LIMIT 3` MUST scan `0x01` non-NULL partition FIRST
  //    (`unique_nulls_first = false`) rather than reading all 200 NULL rows!
  ASSERT_TRUE(sess->Execute("CREATE TABLE sparse_u ("
                            "id INT PRIMARY KEY, "
                            "u INT UNIQUE, "
                            "pad TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO sparse_u "
                    "SELECT g, CASE WHEN g <= 100 THEN NULL ELSE g END, "
                    "'p_' || g::text "
                    "FROM generate_series(1, 210) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE sparse_u").ok());

  {
    const std::string sql =
        "SELECT id, u, pad FROM sparse_u WHERE u IS NOT NULL "
        "ORDER BY u DESC LIMIT 3";
    auto ea_res = sess->Execute("EXPLAIN ANALYZE " + sql);
    ASSERT_TRUE(ea_res.ok()) << ea_res.status().message();
    std::string plan;
    for (const auto& row : ea_res.value().back().rows) {
      if (!row.empty() && !row[0].IsNull()) {
        plan += row[0].GetText() + "\n";
      }
    }
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;
    EXPECT_NE(plan.find("backward"), std::string::npos) << plan;
    // If `0x00` (200 NULL rows) had been scanned first, `IndexScan` actual rows
    // would be >= 203 instead of 3!
    EXPECT_NE(plan.find("actual rows=3 "), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 3u);
    EXPECT_EQ(rows[0][1], "210");
    EXPECT_EQ(rows[2][1], "208");
  }

  // 2. P2 #4: `WHERE a = b ORDER BY a ASC, c ASC` on `PK(a, b, c)` skips
  //    EC-equivalent provided key `b` and eliminates `Sort`!
  ASSERT_TRUE(sess->Execute("CREATE TABLE tri ("
                            "a INT NOT NULL, "
                            "b INT NOT NULL, "
                            "c INT NOT NULL, "
                            "PRIMARY KEY (a, b, c))")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO tri VALUES "
                            "(1, 1, 30), (1, 1, 10), (1, 2, 5), "
                            "(2, 2, 20), (2, 2, 40)")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE tri").ok());

  {
    const std::string sql =
        "SELECT a, b, c FROM tri WHERE a = b ORDER BY a ASC, c ASC";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;

    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_EQ(rows[0], (std::vector<std::string>{"1", "1", "10"}));
    EXPECT_EQ(rows[1], (std::vector<std::string>{"1", "1", "30"}));
    EXPECT_EQ(rows[2], (std::vector<std::string>{"2", "2", "20"}));
    EXPECT_EQ(rows[3], (std::vector<std::string>{"2", "2", "40"}));
  }

  // 3. P1 #2: Outer `LIMIT 5` wrapping inner `OFFSET 150 LIMIT 50` must
  //    preserve `OFFSET 150` in `child_limit_rows` (`155` rows, not `5`!).
  ASSERT_TRUE(sess->Execute("CREATE TABLE big_off ("
                            "id INT PRIMARY KEY, "
                            "v INT NOT NULL, "
                            "pad TEXT NOT NULL)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_bo_v ON big_off(v)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO big_off "
                            "SELECT g, (g * 31) % 200, 'x_' || g::text "
                            "FROM generate_series(1, 200) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE big_off").ok());

  {
    const std::string sql =
        "SELECT id, v, pad FROM ("
        "  SELECT id, v, pad FROM big_off ORDER BY v ASC OFFSET 150 LIMIT 50"
        ") sub LIMIT 5";
    const auto rows = QueryRows(*sess, sql);
    ASSERT_EQ(rows.size(), 5u);
    // Verify exact result against flat query.
    const auto ref = QueryRows(
        *sess,
        "SELECT id, v, pad FROM big_off ORDER BY v ASC OFFSET 150 LIMIT 5");
    EXPECT_EQ(rows, ref);
  }

  sess.reset();
}

}  // namespace
}  // namespace rocksql
