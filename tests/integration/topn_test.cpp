// =============================================================================
// tests/integration/topn_test.cpp — PhysicalTopN Bounded Heap & Spill
// =============================================================================
//
// End-to-end integration tests for (`PhysicalTopN`):
//   - Pattern 1 (`Limit(Sort)`) and Pattern 2 (`Limit(StripProjection(Sort))`
//     with hidden sort column -> `Projection -> TopN`)
//   - Precedence over ordered scans (`Limit -> Backward IndexScan` wins)
//   - Non-fusion of pure `OFFSET` and `LockRows` between `Limit` and `Sort`
//   - Exact tie-breaking arrival-order stability
//   - `LIMIT 0` zero-work fast path
//   - Dynamic `$1`/`$2` params (`LIMIT NULL`, negative `22003` on empty table,
//     `LIMIT 9223372036854775807 OFFSET 1` overflow safety)
//   - Mid-stream `work_mem = 64kB` spill handoff (`SortRun 0` + `SortRun 1+`)
//     preserving exact stability and leaving zero `.spill` files behind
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

std::filesystem::path FreshTopNDir(const std::string& tag) {
  auto dir =
      std::filesystem::temp_directory_path() / ("rocksql_p32b_topn_" + tag);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

class TopNTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshTopNDir(tag);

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

TEST_F(TopNTest, FusionPatternsPrecedenceStabilityAndLimitZero) {
  auto sess = std::make_unique<Session>(db_.get());

  ASSERT_TRUE(sess->Execute("CREATE TABLE events ("
                            "id INT PRIMARY KEY, "
                            "bucket INT, "
                            "val INT, "
                            "label TEXT)")
                  .ok());

  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  for (int i = 1; i <= 100; ++i) {
    const std::string bucket_str =
        (i % 20 == 0) ? "NULL" : std::to_string(i % 7);
    const int val = ((i * 37) % 50);
    ASSERT_TRUE(sess->Execute("INSERT INTO events VALUES (" +
                              std::to_string(i) + ", " + bucket_str + ", " +
                              std::to_string(val) + ", 'ev_" +
                              std::to_string(i) + "')")
                    .ok());
  }
  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE events").ok());

  // 1. Pattern 1 (`Limit(Sort)`): all projected columns include sort key.
  {
    const std::string sql =
        "SELECT id, val FROM events ORDER BY val DESC, id ASC LIMIT 5 OFFSET 2";
    const std::string plan = ExplainText(*sess, sql, /*analyze=*/true);
    EXPECT_NE(plan.find("TopN"), std::string::npos) << plan;
    EXPECT_NE(plan.find("limit=5"), std::string::npos) << plan;
    EXPECT_NE(plan.find("offset=2"), std::string::npos) << plan;
    EXPECT_NE(plan.find("memory="), std::string::npos) << plan;

    const auto topn_rows = QueryRows(*sess, sql);
    // Compare against full sorted table (pure OFFSET 0 keeps Sort).
    const auto full_rows = QueryRows(
        *sess, "SELECT id, val FROM events ORDER BY val DESC, id ASC OFFSET 0");
    ASSERT_EQ(topn_rows.size(), 5u);
    ASSERT_GE(full_rows.size(), 7u);
    for (size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(topn_rows[i], full_rows[i + 2]);
    }
  }

  // 2. Pattern 2 (`Limit(StripProjection(Sort))`): hidden sort column (`val`
  //    is not in SELECT list) -> `Projection -> TopN`!
  {
    const std::string sql =
        "SELECT label FROM events ORDER BY val ASC, id ASC LIMIT 6 OFFSET 4";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("TopN"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Limit ("), std::string::npos) << plan;

    const auto topn_rows = QueryRows(*sess, sql);
    const auto full_rows = QueryRows(
        *sess, "SELECT label FROM events ORDER BY val ASC, id ASC OFFSET 0");
    ASSERT_EQ(topn_rows.size(), 6u);
    for (size_t i = 0; i < 6; ++i) {
      EXPECT_EQ(topn_rows[i], full_rows[i + 4]);
    }
  }

  // 3. Tie-breaking stability: rows sharing the same `bucket` MUST keep their
  //    exact PK-scan arrival order (`id` ascending) even without `id` in ORDER BY!
  {
    const std::string sql =
        "SELECT id, bucket FROM events ORDER BY bucket ASC LIMIT 18 OFFSET 5";
    const std::string plan = ExplainText(*sess, sql);
    EXPECT_NE(plan.find("TopN"), std::string::npos) << plan;

    const auto topn_rows = QueryRows(*sess, sql);
    const auto full_rows = QueryRows(
        *sess, "SELECT id, bucket FROM events ORDER BY bucket ASC OFFSET 0");
    ASSERT_EQ(topn_rows.size(), 18u);
    for (size_t i = 0; i < 18; ++i) {
      EXPECT_EQ(topn_rows[i], full_rows[i + 5]) << "Mismatch at row " << i;
    }
  }

  // 4. Precedence: `ORDER BY id DESC LIMIT 5` uses Backward PK IndexScan +
  //    streaming `Limit`, NOT `TopN`!
  {
    const std::string plan =
        ExplainText(*sess, "SELECT id FROM events ORDER BY id DESC LIMIT 5");
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;
    EXPECT_NE(plan.find("Limit"), std::string::npos) << plan;
    EXPECT_NE(plan.find("backward"), std::string::npos) << plan;
  }

  // 5. Pure OFFSET (no LIMIT) and `FOR UPDATE` (`LockRows` between Limit & Sort)
  //    MUST NOT fuse into `TopN`!
  {
    const std::string plan_off =
        ExplainText(*sess, "SELECT id, val FROM events ORDER BY val OFFSET 5");
    EXPECT_EQ(plan_off.find("TopN"), std::string::npos) << plan_off;
    EXPECT_NE(plan_off.find("Sort"), std::string::npos) << plan_off;

    const std::string plan_lock = ExplainText(
        *sess, "SELECT id, val FROM events ORDER BY val LIMIT 5 FOR UPDATE");
    EXPECT_EQ(plan_lock.find("TopN"), std::string::npos) << plan_lock;
    EXPECT_NE(plan_lock.find("LockRows"), std::string::npos) << plan_lock;
  }

  // 6. `LIMIT 0` zero-work fast path returns 0 rows cleanly.
  {
    const auto rows = QueryRows(
        *sess, "SELECT id, val FROM events ORDER BY val DESC LIMIT 0");
    EXPECT_TRUE(rows.empty());
  }

  sess.reset();
}

TEST_F(TopNTest, DynamicParamsNegative22003AndOverflowSafeBounds) {
  auto sess = std::make_unique<Session>(db_.get());

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE empty_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE nums (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO nums VALUES (1, 30), (2, 10), (3, 20)").ok());

  // 1. Overflow safety: `LIMIT 9223372036854775807 OFFSET 1` must NOT trigger
  //    signed `int64_t` overflow UB and must fall back cleanly to Sort slicing!
  {
    const auto rows = QueryRows(*sess,
                                "SELECT id, v FROM nums ORDER BY v ASC "
                                "LIMIT 9223372036854775807 OFFSET 1");
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0][0], "3");
    EXPECT_EQ(rows[1][0], "1");
  }

  // 2. Dynamic `LIMIT NULL` returns ALL rows sorted!
  {
    ASSERT_TRUE(
        sess->Parse("p_dyn",
                    "SELECT id, v FROM nums ORDER BY v ASC LIMIT $1 OFFSET $2",
                    {0, 0})
            .ok());
    ASSERT_TRUE(
        sess->BindText("pt_null", "p_dyn", {std::nullopt, std::string("1")})
            .ok());
    auto res = sess->ExecutePortal("pt_null", 0);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 2u);
    EXPECT_EQ(res.value().rows[0][0].GetInt4(), 3);
    EXPECT_EQ(res.value().rows[1][0].GetInt4(), 1);
  }

  // 3. Negative dynamic `LIMIT $1` / `OFFSET $2` fails with SQLSTATE `22003`
  //    even on an EMPTY table!
  {
    ASSERT_TRUE(sess->Parse("p_neg",
                            "SELECT id, v FROM empty_t ORDER BY v ASC "
                            "LIMIT $1 OFFSET $2",
                            {0, 0})
                    .ok());
    ASSERT_TRUE(sess->BindText("pt_neg_lim", "p_neg",
                               {std::string("-1"), std::string("0")})
                    .ok());
    auto res_lim = sess->ExecutePortal("pt_neg_lim", 0);
    EXPECT_FALSE(res_lim.ok());
    EXPECT_EQ(res_lim.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    ASSERT_TRUE(sess->BindText("pt_neg_off", "p_neg",
                               {std::string("5"), std::string("-2")})
                    .ok());
    auto res_off = sess->ExecutePortal("pt_neg_off", 0);
    EXPECT_FALSE(res_off.ok());
    EXPECT_EQ(res_off.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
  }

  sess.reset();
}

TEST_F(TopNTest, MidStreamWorkMemSpillHandoffPreservesStabilityAndCleansUp) {
  auto sess = std::make_unique<Session>(db_.get());

  ASSERT_TRUE(sess->Execute("CREATE TABLE wide_rows ("
                            "id INT PRIMARY KEY, "
                            "k INT NOT NULL, "
                            "pad TEXT NOT NULL)")
                  .ok());

  // 240 rows x ~2 KiB payload (~480 KiB total) with heavy key ties (`k = i % 8`).
  // With `work_mem = '64kB'` and `LIMIT 80 OFFSET 10` (`K = 90` rows ~ 180 KiB),
  // TopN fills its heap until `work_mem` trips mid-stream, flushes sorted heap
  // as `SortRun 0`, frees heap memory, and finishes via external `SortSink`!
  ASSERT_TRUE(
      sess->Execute("INSERT INTO wide_rows "
                    "SELECT g, ((g * 3) % 8), repeat('x', 2000) || g::text "
                    "FROM generate_series(1, 240) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE wide_rows").ok());

  // Reference exact stable order under large work_mem (`OFFSET 0` -> Sort).
  const auto ref_rows =
      QueryRows(*sess, "SELECT id, k FROM wide_rows ORDER BY k ASC OFFSET 0");
  ASSERT_EQ(ref_rows.size(), 240u);

  // Drop `work_mem` to `64kB` and execute `TopN` with wide payload (`pad`).
  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());

  const std::string sql =
      "SELECT id, k, pad FROM wide_rows ORDER BY k ASC LIMIT 80 OFFSET 10";
  const std::string explain_an = ExplainText(*sess, sql, /*analyze=*/true);
  EXPECT_NE(explain_an.find("TopN"), std::string::npos) << explain_an;
  EXPECT_NE(explain_an.find("spill="), std::string::npos) << explain_an;
  EXPECT_NE(explain_an.find("runs="), std::string::npos) << explain_an;

  const auto spill_rows = QueryRows(*sess, sql);
  ASSERT_EQ(spill_rows.size(), 80u);
  for (size_t i = 0; i < 80; ++i) {
    EXPECT_EQ(spill_rows[i][0], ref_rows[i + 10][0])
        << "Arrival-order stability mismatch across spill handoff at row " << i;
    EXPECT_EQ(spill_rows[i][1], ref_rows[i + 10][1]);
  }

  // Zero leftover `.spill` files after completion!
  EXPECT_EQ(CountSpillFiles(), 0u);

  sess.reset();
}

}  // namespace
}  // namespace rocksql
