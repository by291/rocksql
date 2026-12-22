// =============================================================================
// tests/integration/expr_partial_index_opt_test.cpp — Expression & Partial
// B-Tree Index Optimizer Discovery, Sort Elision, and Legacy IsBtree Audit Tests
// =============================================================================
//
// Verifies:
//   - Expression B-Tree discovery including canonical JSONB subscript
//     (`doc['profile']['email']` <-> `doc->'profile'->'email'`), composite
//     `(tenant_id, (doc->>'age')::int)`, `BETWEEN`, and `IN (...)` multi-range
//     scans.
//   - Partial index (`WHERE`) implication positive & negative cases (strictly
//     never scanning a partial index when the query predicate does not imply
//     the index predicate).
//   - Localized expression `ORDER BY` sort elision (`Sort` removed for
//     single-table `ORDER BY (expr) [DESC] LIMIT N` on matching expression and
//     partial expression indexes).
//   - Review Focus #4: partial unique indexes NEVER misfire `UniqueKey` /
//     `PointPlan` / `INLJ` / `OrderedAgg` when query does not imply the partial
//     predicate.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class ExprPartialIndexOptTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_expr_partial_opt_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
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

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

// -----------------------------------------------------------------------------
// 1. Expression B-Tree Discovery & Canonical JSONB Subscript Match
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexOptTest,
       ExpressionBtreeDiscoveryAndJsonbSubscriptCanonicalMatch) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  tenant_id INT NOT NULL,"
         "  name TEXT NOT NULL,"
         "  doc JSONB NOT NULL"
         ")");

  // Populate 300 rows so selective IndexScan clearly beats SeqScan.
  ExecOk(*sess, "BEGIN");
  for (int i = 1; i <= 300; ++i) {
    const int tenant = (i % 10) + 1;
    const int age = 15 + (i % 60);
    const std::string email = "user" + std::to_string(i) + "@example.com";
    const std::string name = "User_" + std::to_string(i);
    const std::string sql =
        "INSERT INTO docs VALUES (" + std::to_string(i) + ", " +
        std::to_string(tenant) + ", '" + name + "', " + "'{\"email\":\"" +
        email + "\",\"age\":" + std::to_string(age) +
        ",\"profile\":{\"email\":\"" + email + "\"}}'::jsonb)";
    ExecOk(*sess, sql);
  }
  ExecOk(*sess, "COMMIT");

  ExecOk(*sess, "CREATE INDEX idx_doc_email ON docs ((doc->>'email'))");
  ExecOk(*sess,
         "CREATE INDEX idx_profile_email ON docs ((doc->'profile'->'email'))");
  ExecOk(*sess,
         "CREATE INDEX idx_tenant_age ON docs "
         "(tenant_id, CAST(doc->>'age' AS INT))");
  ExecOk(*sess, "CREATE UNIQUE INDEX idx_lower_name ON docs (lower(name))");
  ExecOk(*sess, "ANALYZE docs");

  // 1a. Direct JSONB `->>` expression equality.
  {
    const std::string q =
        "SELECT id FROM docs WHERE doc->>'email' = 'user42@example.com'";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_doc_email"), std::string::npos) << plan;
    QueryResult qr = ExecOk(*sess, q);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 42);
  }

  // 1b. Canonical JSONB subscript (`doc['profile']['email']`) matches index
  //     defined via `doc->'profile'->'email'`!
  {
    const std::string q =
        "SELECT id FROM docs "
        "WHERE doc['profile']['email'] = '\"user77@example.com\"'::jsonb";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_profile_email"), std::string::npos) << plan;
    QueryResult qr = ExecOk(*sess, q);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 77);
  }

  // 1c. Composite plain + expression key with BETWEEN range.
  {
    const std::string q =
        "SELECT id FROM docs "
        "WHERE tenant_id = 3 AND CAST(doc->>'age' AS INT) BETWEEN 25 AND 40 "
        "ORDER BY id";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_tenant_age"), std::string::npos) << plan;
    QueryResult qr_idx = ExecOk(*sess, q);

    ExecOk(*sess, "SET enable_indexscan = off");
    QueryResult qr_seq = ExecOk(*sess, q);
    ExecOk(*sess, "SET enable_indexscan = on");

    ASSERT_EQ(qr_idx.rows.size(), qr_seq.rows.size());
    EXPECT_GT(qr_idx.rows.size(), 0u);
    for (size_t i = 0; i < qr_idx.rows.size(); ++i) {
      EXPECT_EQ(qr_idx.rows[i][0].GetInt4(), qr_seq.rows[i][0].GetInt4());
    }
  }

  // 1d. Expression IN (...) multi-range scan.
  {
    const std::string q =
        "SELECT id FROM docs "
        "WHERE lower(name) IN ('user_5', 'user_100', 'user_250') "
        "ORDER BY id";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_lower_name"), std::string::npos) << plan;
    QueryResult qr = ExecOk(*sess, q);
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 5);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 100);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 250);
  }
}

// -----------------------------------------------------------------------------
// 2. Partial Index Implication (Positive & Negative)
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexOptTest, PartialIndexImplicationPositiveAndNegative) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE orders ("
         "  id INT PRIMARY KEY,"
         "  customer_id INT NOT NULL,"
         "  status TEXT NOT NULL,"
         "  amount INT NOT NULL"
         ")");

  ExecOk(*sess, "BEGIN");
  for (int i = 1; i <= 400; ++i) {
    const int cust = (i % 50) + 1;
    const std::string status = (i % 4 == 0) ? "open" : "closed";
    const int amount = (i % 10) * 60;  // 0, 60, 120, ..., 540
    ExecOk(*sess, "INSERT INTO orders VALUES (" + std::to_string(i) + ", " +
                      std::to_string(cust) + ", '" + status + "', " +
                      std::to_string(amount) + ")");
  }
  ExecOk(*sess, "COMMIT");

  ExecOk(*sess,
         "CREATE INDEX idx_open_high_cust ON orders (customer_id) "
         "WHERE status = 'open' AND amount > 100");
  ExecOk(*sess, "ANALYZE orders");

  // Positive 1: `amount >= 250` implies `amount > 100`.
  {
    const std::string q =
        "SELECT id FROM orders "
        "WHERE customer_id = 7 AND status = 'open' AND amount >= 250 "
        "ORDER BY id";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("idx_open_high_cust"), std::string::npos) << plan;

    QueryResult qr_idx = ExecOk(*sess, q);
    ExecOk(*sess, "SET enable_indexscan = off");
    QueryResult qr_seq = ExecOk(*sess, q);
    ExecOk(*sess, "SET enable_indexscan = on");
    ASSERT_EQ(qr_idx.rows.size(), qr_seq.rows.size());
    for (size_t i = 0; i < qr_idx.rows.size(); ++i) {
      EXPECT_EQ(qr_idx.rows[i][0].GetInt4(), qr_seq.rows[i][0].GetInt4());
    }
  }

  // Positive 2: `amount = 480` implies `amount > 100`.
  {
    const std::string q =
        "SELECT id FROM orders "
        "WHERE customer_id = 9 AND status = 'open' AND amount = 480";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("idx_open_high_cust"), std::string::npos) << plan;
  }

  // Negative 1: `amount >= 50` does NOT imply `amount > 100` -> MUST NOT use
  // `idx_open_high_cust` and MUST return rows with `amount = 60`!
  {
    const std::string q =
        "SELECT id FROM orders "
        "WHERE customer_id = 7 AND status = 'open' AND amount >= 50 "
        "ORDER BY id";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_EQ(plan.find("idx_open_high_cust"), std::string::npos) << plan;

    QueryResult qr = ExecOk(*sess, q);
    ExecOk(*sess, "SET enable_indexscan = off");
    QueryResult qr_seq = ExecOk(*sess, q);
    ExecOk(*sess, "SET enable_indexscan = on");
    ASSERT_EQ(qr.rows.size(), qr_seq.rows.size());
  }

  // Negative 2: missing `status = 'open'` -> MUST NOT use partial index!
  {
    const std::string q = "SELECT count(*) FROM orders WHERE customer_id = 7";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_EQ(plan.find("idx_open_high_cust"), std::string::npos) << plan;
    QueryResult qr = ExecOk(*sess, q);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 8);
  }
}

// -----------------------------------------------------------------------------
// 3. Localized Expression ORDER BY Sort Elision
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexOptTest, LocalizedExpressionOrderBySortElision) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE events ("
         "  id INT PRIMARY KEY,"
         "  active BOOLEAN NOT NULL,"
         "  doc JSONB NOT NULL"
         ")");

  ExecOk(*sess, "BEGIN");
  for (int i = 1; i <= 300; ++i) {
    const std::string active = (i % 2 == 0) ? "true" : "false";
    char ts_buf[32];
    std::snprintf(ts_buf, sizeof(ts_buf), "2026-01-%02dT%02d:%02d:00Z",
                  ((i - 1) % 28) + 1, (i / 28) % 24, i % 60);
    ExecOk(*sess, "INSERT INTO events VALUES (" + std::to_string(i) + ", " +
                      active + ", '{\"created_at\":\"" + std::string(ts_buf) +
                      "\",\"score\":" + std::to_string(i * 3) + "}'::jsonb)");
  }
  ExecOk(*sess, "COMMIT");

  ExecOk(*sess,
         "CREATE INDEX idx_active_created_desc ON events "
         "((doc->>'created_at') DESC) WHERE active = true");
  ExecOk(*sess,
         "CREATE INDEX idx_all_score ON events ((CAST(doc->>'score' AS INT)))");
  ExecOk(*sess, "ANALYZE events");

  // 3a. Partial expression index elides Sort when WHERE implies predicate.
  {
    const std::string q =
        "SELECT id, doc->>'created_at' FROM events "
        "WHERE active = true ORDER BY doc->>'created_at' DESC LIMIT 5";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("idx_active_created_desc"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;

    QueryResult qr_idx = ExecOk(*sess, q);
    ExecOk(*sess, "SET enable_indexscan = off");
    QueryResult qr_seq = ExecOk(*sess, q);
    ExecOk(*sess, "SET enable_indexscan = on");

    ASSERT_EQ(qr_idx.rows.size(), 5u);
    ASSERT_EQ(qr_seq.rows.size(), 5u);
    for (size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(qr_idx.rows[i][1].GetText(), qr_seq.rows[i][1].GetText());
    }
  }

  // 3b. Non-partial expression index elides Sort with backward scan (DESC on
  //     ASC index).
  {
    const std::string q =
        "SELECT id FROM events ORDER BY CAST(doc->>'score' AS INT) DESC LIMIT "
        "5";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_NE(plan.find("idx_all_score"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;

    QueryResult qr = ExecOk(*sess, q);
    ASSERT_EQ(qr.rows.size(), 5u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 300);
    EXPECT_EQ(qr.rows[4][0].GetInt4(), 296);
  }

  // 3c. Missing `WHERE active = true` MUST NOT use partial index for Sort
  //     elision (keeps Sort and includes inactive rows!).
  {
    const std::string q =
        "SELECT id FROM events ORDER BY doc->>'created_at' DESC LIMIT 5";
    const std::string plan = ExplainText(*sess, q);
    EXPECT_EQ(plan.find("idx_active_created_desc"), std::string::npos) << plan;
    EXPECT_TRUE(plan.find("Sort") != std::string::npos ||
                plan.find("TopN") != std::string::npos)
        << plan;
  }
}

// -----------------------------------------------------------------------------
// 4. Partial Unique Does Not Misfire UniqueKey / PointPlan / INLJ / OrderedAgg
//    (Review Focus #4)
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexOptTest,
       PartialUniqueDoesNotMisfireUniqueKeyOrPointPlan) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE items ("
         "  id INT PRIMARY KEY,"
         "  code TEXT NOT NULL,"
         "  active BOOLEAN NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_active_code ON items (code) "
         "WHERE active = true");

  ExecOk(*sess,
         "INSERT INTO items VALUES "
         "  (1, 'DUP', false),"
         "  (2, 'DUP', false),"
         "  (3, 'DUP', true),"
         "  (4, 'AAA', false),"
         "  (5, 'ZZZ', true)");

  // 4a. SELECT * WHERE code = 'DUP' must NOT use PointPlan / partial unique
  //     index; must return ALL 3 rows (ids 1, 2, 3)!
  {
    QueryResult qr =
        ExecOk(*sess, "SELECT id FROM items WHERE code = 'DUP' ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 3);
  }

  // 4b. SELECT DISTINCT code must NOT eliminate Distinct via UniqueKey!
  {
    QueryResult qr =
        ExecOk(*sess, "SELECT DISTINCT code FROM items ORDER BY code");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "AAA");
    EXPECT_EQ(qr.rows[1][0].GetText(), "DUP");
    EXPECT_EQ(qr.rows[2][0].GetText(), "ZZZ");
  }

  // 4c. SELECT MIN(code) must NOT use partial index (must see inactive 'AAA')!
  {
    QueryResult qr = ExecOk(*sess, "SELECT MIN(code) FROM items");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "AAA");
  }

  // 4d. Self-join on `code` must NOT use partial index INLJ (must produce
  //     3*3 + 1 + 1 = 11 join pairs)!
  {
    QueryResult qr = ExecOk(
        *sess, "SELECT count(*) FROM items a JOIN items b ON a.code = b.code");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 11);
  }
}

// -----------------------------------------------------------------------------
// 5. Review Hardening: Numeric JSONB Subscripts & EXPLAIN Expression Cond Label
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexOptTest,
       NumericJsonbSubscriptDoesNotFalseMatchJsonGetAndExplainPrintsExpr) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE mixed_docs ("
         "  id INT PRIMARY KEY,"
         "  doc JSONB NOT NULL"
         ")");
  ExecOk(*sess,
         "INSERT INTO mixed_docs VALUES "
         "  (1, '[\"arr_zero\", \"arr_one\"]'::jsonb),"
         "  (2, '{\"0\": \"obj_zero\", \"email\": \"a@b.com\"}'::jsonb)");
  ExecOk(*sess, "CREATE INDEX idx_json_str0 ON mixed_docs ((doc -> '0'))");
  ExecOk(*sess, "CREATE INDEX idx_json_int0 ON mixed_docs ((doc -> 0))");
  ExecOk(*sess,
         "CREATE INDEX idx_json_email ON mixed_docs ((doc ->> 'email'))");

  // `doc['0']` on a JSONB array accesses element 0 (`"arr_zero"`), whereas
  // `doc -> '0'` returns NULL on arrays. Must NOT falsely use `idx_json_str0`
  // and drop row 1!
  {
    QueryResult qr = ExecOk(
        *sess,
        "SELECT id FROM mixed_docs WHERE doc['0'] = '\"arr_zero\"'::jsonb");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
  }

  // `doc[0]` on a JSONB object accesses key `"0"` (`"obj_zero"`), whereas
  // `doc -> 0` returns NULL on objects. Must NOT falsely use `idx_json_int0`
  // and drop row 2!
  {
    QueryResult qr = ExecOk(
        *sess,
        "SELECT id FROM mixed_docs WHERE doc[0] = '\"obj_zero\"'::jsonb");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 2);
  }

  // `EXPLAIN` on an expression index scan MUST print the expression SQL rather
  // than mislabeling expression key `col_idx == 0` as column 0 (`id`).
  {
    ExecOk(*sess, "SET enable_seqscan = off");
    const std::string plan = ExplainText(
        *sess, "SELECT id FROM mixed_docs WHERE doc ->> 'email' = 'a@b.com'");
    ExecOk(*sess, "SET enable_seqscan = on");
    EXPECT_NE(plan.find("idx_json_email"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("id = 'a@b.com'"), std::string::npos) << plan;
    EXPECT_NE(plan.find("email"), std::string::npos) << plan;
  }
}

}  // namespace
}  // namespace rocksql
