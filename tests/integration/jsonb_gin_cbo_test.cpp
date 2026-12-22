// =============================================================================
// tests/integration/jsonb_gin_cbo_test.cpp — JSONB Structural CBO & Cost Tests
// =============================================================================
//
// Verifies off-snapshot `JsonbColumnStats` collection, persistence across DB
// reopen, selectivity estimation, and cost-based `GinIndexScan` decisions:
//   1. `ANALYZE` populates `ColumnStats::jsonb_stats` even for wide (> 1 KiB)
//      JSONB documents, strictly counts top-level keys in `top_keys`, and
//      survives DB close + reopen via Protobuf `ColumnStatsPb.jsonb_stats`.
//   2. Selective `@>` / `?` chooses `GinIndexScan`, while high-frequency
//      `doc ? 'common'` (90% of rows) chooses `SeqScan`.
//   3. `jsonb_path_ops` beats `jsonb_ops` on `@>` queries when both exist.
//   4. Partial GIN (`WHERE active = true`, `indexed_frac = 0.05`) beats full
//      GIN (`indexed_frac = 1.0`).
//   5. Unindexed `doc->>'code' = '42'` (numeric), `doc->>'ok' = 'true'` (bool),
//      and `doc->>'tag' = 'rare'` (string) produce accurate row estimates.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <regex>
#include <string>
#include <string_view>

#include "catalog/catalog.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class JsonbGinCboTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_gin_cbo_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(db_dir_);
  }

  void OpenDb() {
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  QueryResult ExecOk(Session& s, std::string_view sql) {
    auto res = s.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  "
                          << (res.ok() ? "" : res.status().message());
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  std::string ExplainText(Session& s, std::string_view sql) {
    QueryResult qr = ExecOk(s, "EXPLAIN " + std::string(sql));
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText() + "\n";
      }
    }
    return out;
  }

  // Parses the top-most `rows=<N>` estimate from RockSQL's EXPLAIN output.
  double ExtractTopEstimatedRows(const std::string& plan_text) {
    static const std::regex kRowsRe(R"(rows=([0-9]+(?:\.[0-9]+)?))");
    std::smatch m;
    if (std::regex_search(plan_text, m, kRowsRe)) {
      return std::stod(m[1].str());
    }
    return -1.0;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(JsonbGinCboTest, AnalyzeCollectsWideJsonbStatsPersistsAndDrivesCbo) {
  {
    auto s = db_->CreateSession();
    ExecOk(*s,
           "CREATE TABLE events ("
           "  id INT PRIMARY KEY,"
           "  active BOOL NOT NULL,"
           "  doc JSONB"
           ")");

    // 400 wide (> 1.5 KiB each!) JSONB documents:
    //   - 95% have `"common"` top-level key and `"nested": {"deep_only": 1}`
    //   - 2% (8 rows) have `"rare"` key, `"tag": "vip"`, `"code": 42`,
    //     `"ok": true`
    //   - 5% (20 rows) have `active = true`
    const std::string pad(1500, 'p');
    ExecOk(*s, "BEGIN");
    for (int i = 1; i <= 400; ++i) {
      const bool active = (i <= 20);
      const bool rare = (i <= 8);
      std::string json;
      if (rare) {
        json =
            "{\"common\": 1, \"rare\": 1, \"tag\": \"vip\", \"code\": 42, "
            "\"ok\": true, \"nested\": {\"deep_only\": 1}, \"pad\": \"" +
            pad + "\"}";
      } else if (i <= 380) {
        json = "{\"common\": 1, \"tag\": \"std\", \"code\": " +
               std::to_string(100 + (i % 50)) +
               ", \"ok\": false, \"nested\": {\"deep_only\": 1}, \"pad\": \"" +
               pad + "\"}";
      } else {
        json = "{\"other\": 1, \"pad\": \"" + pad + "\"}";
      }
      ExecOk(*s, "INSERT INTO events VALUES (" + std::to_string(i) + ", " +
                     (active ? "true" : "false") + ", '" + json + "')");
    }
    ExecOk(*s, "COMMIT");

    ExecOk(*s, "CREATE INDEX idx_ev_ops ON events USING gin (doc)");
    ExecOk(*s, "ANALYZE events");

    // 1. Verify `JsonbColumnStats` was populated even though every doc > 1 KiB,
    //    and `deep_only` (nested!) is NOT in top-level `top_keys`!
    auto tbl_res = db_->catalog()->GetTable("public", "events");
    ASSERT_TRUE(tbl_res.ok());
    auto stats = db_->catalog()->GetTableStats(tbl_res.value()->table_id);
    ASSERT_NE(stats, nullptr);
    const ColumnStats* doc_cs = nullptr;
    for (const ColumnStats& cs : stats->column_stats) {
      if (cs.col_id == tbl_res.value()->columns[2].col_id) {
        doc_cs = &cs;
        break;
      }
    }
    ASSERT_NE(doc_cs, nullptr);
    ASSERT_TRUE(doc_cs->jsonb_stats.has_value());
    EXPECT_EQ(doc_cs->jsonb_stats->sampled_docs, 400u);

    bool saw_common = false;
    bool saw_deep_only = false;
    for (const JsonbKeyFreq& kf : doc_cs->jsonb_stats->top_keys) {
      if (kf.key == "common") {
        saw_common = true;
        EXPECT_NEAR(kf.freq, 0.95, 0.02);
      }
      if (kf.key == "deep_only") {
        saw_deep_only = true;
      }
    }
    EXPECT_TRUE(saw_common);
    EXPECT_FALSE(saw_deep_only);
  }

  // Reopen DB and verify `JsonbColumnStats` persisted cleanly across restart!
  db_.reset();
  OpenDb();

  auto s = db_->CreateSession();

  // 2. Selective `doc ? 'rare'` (2%) picks `GinIndexScan`; high-frequency
  //    `doc ? 'common'` (95%) cleanly picks `SeqScan`!
  const std::string rare_plan =
      ExplainText(*s, "SELECT id FROM events WHERE doc ? 'rare'");
  EXPECT_NE(rare_plan.find("GinIndexScan"), std::string::npos) << rare_plan;

  const std::string common_plan =
      ExplainText(*s, "SELECT id FROM events WHERE doc ? 'common'");
  EXPECT_EQ(common_plan.find("GinIndexScan"), std::string::npos)
      << "High-frequency 95% predicate should prefer SeqScan:\n"
      << common_plan;

  // 3. `jsonb_path_ops` beats `jsonb_ops` on `@>` queries when both exist!
  ExecOk(*s,
         "CREATE INDEX idx_ev_path ON events USING gin (doc jsonb_path_ops)");
  const std::string path_plan = ExplainText(
      *s, "SELECT id FROM events WHERE doc @> '{\"tag\": \"vip\"}'");
  EXPECT_NE(path_plan.find("using idx_ev_path"), std::string::npos)
      << "Expected jsonb_path_ops to beat jsonb_ops on @>:\n"
      << path_plan;

  // 4. Compact partial GIN (`WHERE active = true`, `indexed_frac = 0.05`) beats
  //    full GIN (`indexed_frac = 1.0`) when `active = true` is present!
  ExecOk(*s,
         "CREATE INDEX idx_ev_active_path ON events USING gin (doc "
         "jsonb_path_ops) WHERE active = true");
  ExecOk(*s, "ANALYZE events");
  const std::string partial_plan = ExplainText(
      *s,
      "SELECT id FROM events WHERE active = true AND doc @> '{\"tag\": "
      "\"vip\"}'");
  EXPECT_NE(partial_plan.find("using idx_ev_active_path"), std::string::npos)
      << "Expected compact partial GIN to beat full GIN:\n"
      << partial_plan;

  // 5. Unindexed `doc->>'code' = '42'`, `doc->>'ok' = 'true'`, and
  //    `doc->>'tag' = 'vip'` all estimate ~8 rows (actual = 8 out of 400)!
  const double est_num = ExtractTopEstimatedRows(
      ExplainText(*s, "SELECT id FROM events WHERE doc->>'code' = '42'"));
  EXPECT_GE(est_num, 4.0);
  EXPECT_LE(est_num, 16.0);

  const double est_bool = ExtractTopEstimatedRows(
      ExplainText(*s, "SELECT id FROM events WHERE doc->>'ok' = 'true'"));
  EXPECT_GE(est_bool, 4.0);
  EXPECT_LE(est_bool, 16.0);

  const double est_str = ExtractTopEstimatedRows(
      ExplainText(*s, "SELECT id FROM events WHERE doc->>'tag' = 'vip'"));
  EXPECT_GE(est_str, 4.0);
  EXPECT_LE(est_str, 16.0);
}

}  // namespace
}  // namespace rocksql
