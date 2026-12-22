// =============================================================================
// tests/integration/expr_partial_index_cbo_test.cpp
// =============================================================================
//
// End-to-end CBO statistics and costing integration tests for expression and
// partial B-Tree indexes:
//   1. `ANALYZE` populates `TableStats::index_stats` (`indexed_row_count`,
//      `indexed_frac`, and per-expression-key `ColumnStats` MCV / histogram /
//      NDV) and persists them across Database restarts.
//   2. Cost-based access-path selection uses expression-key MCV/histogram
//      selectivity to choose `IndexScan` on rare values, `SeqScan` on skewed
//      common values, and compact partial indexes over full indexes.
//   3. Partial expression index statistics NEVER contaminate selectivity
//      estimates for queries whose filter does NOT imply the partial index
//      predicate (`PredicateImplies` guard), while accurately conditioning
//      queries that DO imply the partial predicate.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <string_view>

#include "catalog/catalog.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class ExprPartialIndexCboTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto now_ns =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_expr_partial_cbo_" + std::string(info->name()) + "_" +
               std::to_string(now_ns));
    std::filesystem::remove_all(db_dir_);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  void OpenDb() {
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.auto_analyze_interval_ms = 0;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res.value());
  }

  void ReopenDb() {
    db_.reset();
    OpenDb();
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\nError: "
                          << (res.ok() ? "" : res.status().message());
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  std::string ExplainText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, "EXPLAIN " + std::string(sql));
    std::string plan;
    for (const auto& row : qr.rows) {
      if (!row.empty()) {
        plan += row[0].GetText();
        plan.push_back('\n');
      }
    }
    return plan;
  }

  // Parses the top-level `rows=<N>` estimate from an `EXPLAIN` plan string.
  static std::optional<double> ParseTopLevelRows(const std::string& plan) {
    const std::regex re(R"(rows=([0-9]+(?:\.[0-9]+)?))");
    std::smatch m;
    if (!std::regex_search(plan, m, re)) {
      return std::nullopt;
    }
    return std::stod(m[1].str());
  }

  // Populates the 2,000-row skewed JSONB dataset used by Tests 1 & 2:
  //   - 200 rows (`10%`) have `active = true`, 1,800 (`90%`) `active = false`.
  //   - 85% of rows overall (and 85% of active rows: 170/200) have
  //     `doc->>'city' = 'common'`.
  //   - 15% of rows overall (300 rows, including 30 active rows) have 300
  //     distinct rare cities `rare_001` .. `rare_300`.
  void PopulateSkewedDocsTable(Session& sess) {
    ExecOk(sess,
           "CREATE TABLE docs ("
           "  id INT PRIMARY KEY,"
           "  active BOOLEAN NOT NULL,"
           "  doc JSONB NOT NULL"
           ")");

    ExecOk(sess, "BEGIN");
    int rare_seq = 0;
    for (int i = 1; i <= 2000; ++i) {
      const bool active = (i <= 200);
      // Among the 200 active rows, rows 1..30 are rare (`rare_001`..`rare_030`)
      // and rows 31..200 are `'common'`. Among the 1,800 inactive rows, rows
      // 201..470 are rare (`rare_031`..`rare_300`) and 471..2000 are `'common'`.
      const bool is_rare = (i <= 30) || (i >= 201 && i <= 470);
      std::string city = "common";
      if (is_rare) {
        ++rare_seq;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "rare_%03d", rare_seq);
        city = buf;
      }

      // Score distribution: 90% have score = 0, 10% have scores 1..200.
      const int score = (i <= 200) ? i : 0;

      const std::string sql =
          "INSERT INTO docs VALUES (" + std::to_string(i) + ", " +
          (active ? "true" : "false") + ", '{\"city\":\"" + city +
          "\",\"score\":" + std::to_string(score) + "}'::jsonb)";
      ExecOk(sess, sql);
    }
    ExecOk(sess, "COMMIT");
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

// -----------------------------------------------------------------------------
// 1. ANALYZE Populates Expression-Key Stats & Partial Index Fraction + Persist
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexCboTest, AnalyzePopulatesExprKeyStatsAndPartialFrac) {
  auto sess = db_->CreateSession();
  PopulateSkewedDocsTable(*sess);

  ExecOk(*sess, "CREATE INDEX idx_city ON docs ((doc->>'city'))");
  ExecOk(*sess,
         "CREATE INDEX idx_active_city ON docs ((doc->>'city')) "
         "WHERE active = true");
  ExecOk(*sess, "ANALYZE docs");

  auto verify_stats = [&]() {
    auto tbl_res = db_->catalog()->GetTable("public", "docs");
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
    auto tbl = tbl_res.value();
    ASSERT_NE(tbl, nullptr);

    const IndexCatalogEntry* full_idx = nullptr;
    const IndexCatalogEntry* part_idx = nullptr;
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (idx.index_name == "idx_city") {
        full_idx = &idx;
      } else if (idx.index_name == "idx_active_city") {
        part_idx = &idx;
      }
    }
    ASSERT_NE(full_idx, nullptr);
    ASSERT_NE(part_idx, nullptr);

    auto stats = db_->catalog()->GetTableStats(tbl->table_id);
    ASSERT_NE(stats, nullptr);
    EXPECT_EQ(stats->row_count, 2000u);

    // Full expression index stats: 2,000 rows, indexed_frac == 1.0, MCV
    // captures 'common' at ~0.85, NDV == 301.
    const IndexStats* full_is = stats->FindIndexStats(full_idx->index_id);
    ASSERT_NE(full_is, nullptr);
    EXPECT_EQ(full_is->indexed_row_count, 2000u);
    EXPECT_NEAR(full_is->indexed_frac, 1.0, 0.01);

    const ColumnStats* full_cs =
        stats->FindIndexExprKeyStats(full_idx->index_id, 0);
    ASSERT_NE(full_cs, nullptr);
    EXPECT_EQ(full_cs->ndv, 301u);
    EXPECT_NEAR(full_cs->null_frac, 0.0, 1e-6);
    bool found_common_full = false;
    for (const McvEntry& m : full_cs->mcv) {
      if (!m.value.IsNull() && m.value.Type().id == TypeId::TEXT &&
          m.value.GetText() == "common") {
        found_common_full = true;
        EXPECT_NEAR(m.freq, 0.85, 0.02);
      }
    }
    EXPECT_TRUE(found_common_full);

    // Partial expression index stats: 200 rows, indexed_frac == 0.10, MCV
    // captures conditional 'common' frequency (~0.85 of the 200 active rows).
    const IndexStats* part_is = stats->FindIndexStats(part_idx->index_id);
    ASSERT_NE(part_is, nullptr);
    EXPECT_EQ(part_is->indexed_row_count, 200u);
    EXPECT_NEAR(part_is->indexed_frac, 0.10, 0.01);

    const ColumnStats* part_cs =
        stats->FindIndexExprKeyStats(part_idx->index_id, 0);
    ASSERT_NE(part_cs, nullptr);
    EXPECT_EQ(part_cs->ndv, 31u);
    bool found_common_part = false;
    for (const McvEntry& m : part_cs->mcv) {
      if (!m.value.IsNull() && m.value.Type().id == TypeId::TEXT &&
          m.value.GetText() == "common") {
        found_common_part = true;
        EXPECT_NEAR(m.freq, 0.85, 0.02);
      }
    }
    EXPECT_TRUE(found_common_part);
  };

  verify_stats();

  // Verify `IndexStats` survive Database restart (`cf_sys` protobuf reload).
  sess.reset();
  ReopenDb();
  verify_stats();
}

// -----------------------------------------------------------------------------
// 2. CBO Selects IndexScan vs SeqScan & Compact Partial Over Full Index
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexCboTest, CboSelectsIndexVsSeqScanUsingExprStats) {
  auto sess = db_->CreateSession();
  PopulateSkewedDocsTable(*sess);

  ExecOk(*sess, "CREATE INDEX idx_city ON docs ((doc->>'city'))");
  ExecOk(*sess,
         "CREATE INDEX idx_active_city ON docs ((doc->>'city')) "
         "WHERE active = true");
  ExecOk(*sess,
         "CREATE INDEX idx_score ON docs ((CAST(doc->>'score' AS INT)))");
  ExecOk(*sess, "ANALYZE docs");

  // 2a. Rare value (`rare_001`, 1/2000 rows) -> IndexScan on `idx_city`.
  {
    const std::string q = "SELECT id FROM docs WHERE doc->>'city' = 'rare_001'";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_city"), std::string::npos) << plan;
    QueryResult qr = ExecOk(*sess, q);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
  }

  // 2b. Skewed MCV value (`common`, 85% of table) -> SeqScan beats IndexScan.
  {
    const std::string q = "SELECT id FROM docs WHERE doc->>'city' = 'common'";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("IndexScan"), std::string::npos) << plan;
  }

  // 2c. Query implying partial predicate (`active = true`) prefers compact
  //     partial `idx_active_city` over full `idx_city`.
  {
    const std::string q =
        "SELECT id FROM docs "
        "WHERE active = true AND doc->>'city' = 'rare_001'";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_active_city"), std::string::npos) << plan;
    QueryResult qr = ExecOk(*sess, q);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
  }

  // 2d. Numeric expression histogram range: selective `score > 190` uses
  //     `IndexScan` on `idx_score`, while `score >= 0` (100% of rows) chooses
  //     `SeqScan`.
  {
    const std::string q_sel =
        "SELECT id FROM docs WHERE CAST(doc->>'score' AS INT) > 190";
    const std::string plan_sel = ExplainText(*sess, q_sel);
    EXPECT_NE(plan_sel.find("IndexScan"), std::string::npos) << plan_sel;
    EXPECT_NE(plan_sel.find("idx_score"), std::string::npos) << plan_sel;
    QueryResult qr = ExecOk(*sess, q_sel);
    EXPECT_EQ(qr.rows.size(), 10u);

    const std::string q_wide =
        "SELECT id FROM docs WHERE CAST(doc->>'score' AS INT) >= 0";
    const std::string plan_wide = ExplainText(*sess, q_wide);
    EXPECT_NE(plan_wide.find("SeqScan"), std::string::npos) << plan_wide;
    EXPECT_EQ(plan_wide.find("IndexScan"), std::string::npos) << plan_wide;
  }
}

// -----------------------------------------------------------------------------
// 3. Partial Expression Index Stats Must Not Contaminate Unrelated Queries
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexCboTest,
       PartialExprStatsDoNotContaminateUnrelatedQueries) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE accounts ("
         "  id INT PRIMARY KEY,"
         "  archived BOOLEAN NOT NULL,"
         "  doc JSONB NOT NULL"
         ")");

  // 200 rows (`10%`): `archived = true`, 100% have `doc->>'tier' = 'free'`.
  // 1,800 rows (`90%`): `archived = false`, only 9 (`0.5%`) have `'free'` and
  // 1,791 have `'pro'`.
  ExecOk(*sess, "BEGIN");
  for (int i = 1; i <= 2000; ++i) {
    const bool archived = (i <= 200);
    const std::string tier = (archived || i <= 209) ? "free" : "pro";
    const std::string sql = "INSERT INTO accounts VALUES (" +
                            std::to_string(i) + ", " +
                            (archived ? "true" : "false") + ", '{\"tier\":\"" +
                            tier + "\"}'::jsonb)";
    ExecOk(*sess, sql);
  }
  ExecOk(*sess, "COMMIT");

  ExecOk(*sess,
         "CREATE INDEX idx_arch_tier ON accounts ((doc->>'tier')) "
         "WHERE archived = true");
  ExecOk(*sess, "ANALYZE accounts");

  // Confirm `idx_arch_tier` recorded `indexed_frac = 0.10` and `tier = 'free'`
  // conditional frequency `= 1.0` inside the archived subset.
  {
    auto tbl_res = db_->catalog()->GetTable("public", "accounts");
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
    auto tbl = tbl_res.value();
    ASSERT_NE(tbl, nullptr);
    ASSERT_EQ(tbl->indexes.size(), 1u);
    auto stats = db_->catalog()->GetTableStats(tbl->table_id);
    ASSERT_NE(stats, nullptr);
    const IndexStats* is = stats->FindIndexStats(tbl->indexes[0].index_id);
    ASSERT_NE(is, nullptr);
    EXPECT_NEAR(is->indexed_frac, 0.10, 0.01);
    const ColumnStats* cs =
        stats->FindIndexExprKeyStats(tbl->indexes[0].index_id, 0);
    ASSERT_NE(cs, nullptr);
    ASSERT_FALSE(cs->mcv.empty());
    EXPECT_EQ(cs->mcv[0].value.GetText(), "free");
    EXPECT_NEAR(cs->mcv[0].freq, 1.0, 0.01);
  }

  // Unrelated query (`archived = false`) MUST NOT inherit `freq = 1.0` from
  // `idx_arch_tier` (which would estimate ~1,800 rows). Without contamination
  // it falls back to default equality selectivity (~180 rows).
  {
    const std::string q =
        "SELECT id FROM accounts "
        "WHERE doc->>'tier' = 'free' AND archived = false";
    const std::string plan = ExplainText(*sess, q);
    auto rows_opt = ParseTopLevelRows(plan);
    ASSERT_TRUE(rows_opt.has_value()) << plan;
    EXPECT_LT(*rows_opt, 400.0) << plan;

    QueryResult qr = ExecOk(*sess, q);
    EXPECT_EQ(qr.rows.size(), 9u);
  }

  // Implied query (`archived = true`) DOES safely use `idx_arch_tier`'s
  // conditional distribution (`freq = 1.0` over the 200 archived rows ->
  // estimated rows ~200 rather than ~20).
  {
    const std::string q =
        "SELECT id FROM accounts "
        "WHERE doc->>'tier' = 'free' AND archived = true";
    const std::string plan = ExplainText(*sess, q);
    auto rows_opt = ParseTopLevelRows(plan);
    ASSERT_TRUE(rows_opt.has_value()) << plan;
    EXPECT_GT(*rows_opt, 150.0) << plan;
    EXPECT_LE(*rows_opt, 250.0) << plan;

    QueryResult qr = ExecOk(*sess, q);
    EXPECT_EQ(qr.rows.size(), 200u);
  }
}

// -----------------------------------------------------------------------------
// 4. Self-Implied Partial Predicate Scales By indexed_frac & Post-Proj Safety
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexCboTest,
       SelfImpliedPartialPredicateScalesByIndexedFracAndPostProjSafe) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE sparse_docs ("
         "  id INT PRIMARY KEY,"
         "  doc JSONB NOT NULL"
         ")");
  // 2,000 rows: only 20 (`1%`) have non-null `doc->>'tier' = 'pro'`; 1,980
  // (`99%`) lack `'tier'` (NULL).
  ExecOk(*sess, "BEGIN");
  for (int i = 1; i <= 2000; ++i) {
    const std::string payload = (i <= 20) ? "'{\"tier\":\"pro\"}'" : "'{}'";
    ExecOk(*sess, "INSERT INTO sparse_docs VALUES (" + std::to_string(i) +
                      ", " + payload + "::jsonb)");
  }
  ExecOk(*sess, "COMMIT");

  ExecOk(*sess,
         "CREATE INDEX idx_nn_tier ON sparse_docs ((doc->>'tier')) "
         "WHERE (doc->>'tier') IS NOT NULL");
  ExecOk(*sess, "ANALYZE sparse_docs");

  // `doc->>'tier' = 'pro'` ITSELF implies `(doc->>'tier') IS NOT NULL`, with
  // `indexed_frac = 0.01` and conditional `freq('pro') = 1.0`. Estimated rows
  // MUST be `2000 * 0.01 * 1.0 = 20` (NOT unscaled `2000`!) and choose
  // `IndexScan` on `idx_nn_tier`.
  {
    const std::string q =
        "SELECT id FROM sparse_docs WHERE doc->>'tier' = 'pro'";
    const std::string plan = ExplainText(*sess, q);
    auto rows_opt = ParseTopLevelRows(plan);
    ASSERT_TRUE(rows_opt.has_value()) << plan;
    EXPECT_LE(*rows_opt, 60.0) << plan;
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_nn_tier"), std::string::npos) << plan;

    QueryResult qr = ExecOk(*sess, q);
    EXPECT_EQ(qr.rows.size(), 20u);
  }

  // Post-projection reordered columns above a `LIMIT` barrier: `doc1` has 95%
  // `'hot'`, while `doc2` has 0% `'hot'`. Filtering `WHERE a->>'k' = 'hot'`
  // where `a` is aliased to `doc2` in slot 0 (same position as `doc1`!) MUST
  // NOT alias `doc1`'s expression stats onto `doc2`!
  {
    ExecOk(*sess,
           "CREATE TABLE two_docs ("
           "  doc1 JSONB NOT NULL,"
           "  doc2 JSONB NOT NULL,"
           "  id INT PRIMARY KEY"
           ")");
    ExecOk(*sess, "BEGIN");
    for (int i = 1; i <= 1000; ++i) {
      const std::string d1 =
          (i <= 950) ? "'{\"k\":\"hot\"}'" : "'{\"k\":\"cold\"}'";
      ExecOk(*sess, "INSERT INTO two_docs VALUES (" + d1 +
                        "::jsonb, "
                        "'{\"k\":\"other\"}'::jsonb, " +
                        std::to_string(i) + ")");
    }
    ExecOk(*sess, "COMMIT");
    ExecOk(*sess, "CREATE INDEX idx_d1_k ON two_docs ((doc1->>'k'))");
    ExecOk(*sess, "ANALYZE two_docs");

    const std::string q =
        "SELECT id FROM (SELECT doc2 AS a, doc1 AS b, id FROM two_docs LIMIT "
        "500) sub "
        "WHERE a->>'k' = 'hot'";
    const std::string plan = ExplainText(*sess, q);
    auto rows_opt = ParseTopLevelRows(plan);
    ASSERT_TRUE(rows_opt.has_value()) << plan;
    // If `doc1`'s 0.95 MCV falsely aliased `a` (`doc2`), estimated rows would
    // be `500 * 0.95 = 475`! With col_id guard, it uses default `0.10` (`50`).
    EXPECT_LT(*rows_opt, 150.0) << plan;
  }
}

}  // namespace
}  // namespace rocksql
