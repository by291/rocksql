// =============================================================================
// Integration tests for RockSQL basic subquery decorrelation:
//   - Subquery Decorrelation (`Optimizer::DecorrelateSubqueries`)
//   - `JoinType::SEMI` and `JoinType::ANTI` across Logical/Physical plans
//   - `HashJoin [SEMI]` / `HashJoin [ANTI]` execution (deduplicated matches,
//     NULL key handling, residual conditions, >1024 multi-batch fan-out)
//   - `NOT IN` never falsely decorrelated into naive `ANTI`
//   - Fallback to Task 4 `SubqueryExecutor` for LIMIT, GROUP BY, aggregates,
//     non-equi OR, grandparent outer refs, and correlated IN
//   - `NestedLoopJoin [SEMI]` / `NestedLoopJoin [ANTI]` fallback semantics
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/logical_plan.hpp"
#include "plan/explain.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

QueryResult MustExecOne(Session* s, std::string_view sql) {
  auto res = s->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\nError: "
                        << (res.ok() ? "" : res.status().message());
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value()[0]);
}

std::string ExplainText(Session* s, std::string_view sql) {
  QueryResult exp = MustExecOne(s, std::string("EXPLAIN ") + std::string(sql));
  std::string text;
  for (const auto& row : exp.rows) {
    text += row[0].GetText() + "\n";
  }
  return text;
}

std::unique_ptr<Database> OpenDecorrelateDb(const ScopedTempDir& dir) {
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  EXPECT_TRUE(
      s->Execute(
           "CREATE TABLE accounts (id INT, name TEXT, tier TEXT, bonus INT)")
          .ok());
  EXPECT_TRUE(
      s->Execute("CREATE TABLE orders (id INT PRIMARY KEY, cust_id INT, "
                 "amount INT, status TEXT)")
          .ok());
  EXPECT_TRUE(
      s->Execute("CREATE TABLE items (id INT PRIMARY KEY, order_id INT, "
                 "tag TEXT)")
          .ok());
  EXPECT_TRUE(
      s->Execute("CREATE TABLE empty_orders (id INT PRIMARY KEY, cust_id INT)")
          .ok());

  // Accounts include NULL id to verify SEMI rejects NULL while ANTI emits NULL.
  EXPECT_TRUE(s->Execute("INSERT INTO accounts VALUES "
                         "(1, 'alice', 'gold', 100), "
                         "(2, 'bob', 'silver', 50), "
                         "(3, 'carol', 'bronze', 10), "
                         "(4, 'dave', 'gold', 60), "
                         "(NULL, 'nobody', 'none', 0)")
                  .ok());

  // Orders include duplicate cust_id=1 and a NULL cust_id row.
  EXPECT_TRUE(s->Execute("INSERT INTO orders VALUES "
                         "(10, 1, 150, 'paid'), "
                         "(11, 1, 80, 'paid'), "
                         "(12, 2, 200, 'pending'), "
                         "(13, 4, 40, 'paid'), "
                         "(14, NULL, 500, 'paid')")
                  .ok());

  EXPECT_TRUE(s->Execute("INSERT INTO items VALUES "
                         "(100, 10, 'gold'), "
                         "(101, 12, 'silver'), "
                         "(102, 13, 'gold')")
                  .ok());

  return db;
}

}  // namespace

TEST(SubqueryDecorrelateBasicTest,
     UncorrelatedInAndCorrelatedExistsSemiAntiPlansAndResults) {
  ScopedTempDir tmp("rocksql_m4_decorrelate_basic_test");
  auto db = OpenDecorrelateDb(tmp);
  auto s = db->CreateSession();

  // 1. Uncorrelated IN -> HashJoin [SEMI], deduplicating duplicate build keys
  //    and skipping NULLs on both probe and build sides.
  {
    const std::string sql =
        "SELECT c.id, c.name FROM accounts c "
        "WHERE c.id IN (SELECT o.cust_id FROM orders o) "
        "ORDER BY c.id";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 3u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetText(), "alice");
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[1][1].GetText(), "bob");
    EXPECT_EQ(res.rows[2][0].GetInt4(), 4);
    EXPECT_EQ(res.rows[2][1].GetText(), "dave");
  }

  // 2. Uncorrelated IN with INT4 -> INT8 coercion and computed test_expr.
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE c.id + 0 IN (SELECT CAST(o.cust_id AS BIGINT) FROM orders o "
        "                   WHERE o.status = 'paid') "
        "ORDER BY c.id";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 4);
  }

  // 3. Correlated EXISTS -> HashJoin [SEMI] with inner filter pushed down.
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE EXISTS (SELECT 1 FROM orders o "
        "              WHERE o.cust_id = c.id AND o.amount > 50) "
        "ORDER BY c.id";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
  }

  // 4. Correlated EXISTS with cross-side residual predicate (`o.amount > c.bonus`).
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE EXISTS (SELECT 1 FROM orders o "
        "              WHERE o.cust_id = c.id AND o.amount > c.bonus) "
        "ORDER BY c.id";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    // alice: 150 > 100 (match); bob: 200 > 50 (match); dave: 40 <= 60 (no).
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
  }

  // 5. Correlated NOT EXISTS -> HashJoin [ANTI], preserving outer NULL keys!
  {
    const std::string sql =
        "SELECT c.id, c.name FROM accounts c "
        "WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id) "
        "ORDER BY c.id NULLS LAST";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [ANTI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 3);
    EXPECT_EQ(res.rows[0][1].GetText(), "carol");
    EXPECT_TRUE(res.rows[1][0].IsNull());
    EXPECT_EQ(res.rows[1][1].GetText(), "nobody");
  }

  // 6. Correlated NOT EXISTS with cross-side residual (`o.amount > c.bonus`).
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE NOT EXISTS (SELECT 1 FROM orders o "
        "                  WHERE o.cust_id = c.id AND o.amount > c.bonus) "
        "ORDER BY c.id NULLS LAST";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [ANTI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    // carol (0 orders), dave (order 40 <= bonus 60), nobody (NULL id).
    ASSERT_EQ(res.rows.size(), 3u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 3);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 4);
    EXPECT_TRUE(res.rows[2][0].IsNull());
  }

  // 7. Correlated NOT EXISTS against empty build table returns all outer rows.
  {
    const std::string sql =
        "SELECT c.name FROM accounts c "
        "WHERE NOT EXISTS (SELECT 1 FROM empty_orders e WHERE e.cust_id = "
        "c.id) "
        "ORDER BY c.name";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [ANTI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 5u);
  }

  // 8. Chained SEMI + ANTI joins, multi-table inner JOIN inside EXISTS,
  //    correlated EXISTS over outer JOIN, and $1 parameters in decorrelation.
  {
    const std::string chained_sql =
        "SELECT c.name FROM accounts c "
        "WHERE EXISTS (SELECT 1 FROM orders o JOIN items i ON i.order_id = "
        "o.id "
        "              WHERE o.cust_id = c.id AND i.tag = c.tier) "
        "  AND NOT EXISTS (SELECT 1 FROM empty_orders e WHERE e.cust_id = "
        "c.id) "
        "ORDER BY c.id";
    const std::string chained_plan = ExplainText(s.get(), chained_sql);
    EXPECT_TRUE(chained_plan.find("HashJoin [SEMI]") != std::string::npos ||
                chained_plan.find("HashJoin [RIGHT_SEMI]") != std::string::npos)
        << chained_plan;
    EXPECT_NE(chained_plan.find("HashJoin [ANTI]"), std::string::npos)
        << chained_plan;

    QueryResult chained_res = MustExecOne(s.get(), chained_sql);
    // alice (gold + item 100 gold), bob (silver + item 101 silver), dave (gold + item 102 gold).
    ASSERT_EQ(chained_res.rows.size(), 3u);
    EXPECT_EQ(chained_res.rows[0][0].GetText(), "alice");
    EXPECT_EQ(chained_res.rows[1][0].GetText(), "bob");
    EXPECT_EQ(chained_res.rows[2][0].GetText(), "dave");

    const std::string outer_join_sql =
        "SELECT c.name, o.id FROM accounts c "
        "JOIN orders o ON c.id = o.cust_id "
        "WHERE EXISTS (SELECT 1 FROM items i WHERE i.order_id = o.id) "
        "ORDER BY o.id";
    const std::string oj_plan = ExplainText(s.get(), outer_join_sql);
    EXPECT_NE(oj_plan.find("HashJoin [SEMI]"), std::string::npos) << oj_plan;
    QueryResult oj_res = MustExecOne(s.get(), outer_join_sql);
    ASSERT_EQ(oj_res.rows.size(), 3u);
    EXPECT_EQ(oj_res.rows[0][1].GetInt4(), 10);
    EXPECT_EQ(oj_res.rows[1][1].GetInt4(), 12);
    EXPECT_EQ(oj_res.rows[2][1].GetInt4(), 13);

    ASSERT_TRUE(
        s->Parse("dec_param_q",
                 "SELECT c.name FROM accounts c "
                 "WHERE EXISTS (SELECT 1 FROM orders o "
                 "              WHERE o.cust_id = c.id AND o.amount >= $1 "
                 "                AND o.amount > c.bonus + $2) "
                 "ORDER BY c.id",
                 {})
            .ok());
    ASSERT_TRUE(s->BindText("dec_param_p", "dec_param_q",
                            {std::string("100"), std::string("60")})
                    .ok());
    auto param_res = s->ExecutePortal("dec_param_p", 0);
    ASSERT_TRUE(param_res.ok()) << param_res.status().message();
    // alice: 150 >= 100 and 150 > 160 (no); bob: 200 >= 100 and 200 > 110 (yes).
    ASSERT_EQ(param_res.value().rows.size(), 1u);
    EXPECT_EQ(param_res.value().rows[0][0].GetText(), "bob");
  }
}

TEST(SubqueryDecorrelateBasicTest, NotInNullSafetyAndComplexSubqueryFallbacks) {
  ScopedTempDir tmp("rocksql_m4_decorrelate_safety_test");
  auto db = OpenDecorrelateDb(tmp);
  auto s = db->CreateSession();

  // 1. `NOT IN` when RHS contains NULL MUST return 0 rows,
  //    MUST NOT emit an unsafe `HashJoin [ANTI]`, and uses null-aware `MARK`.
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE c.id NOT IN (SELECT o.cust_id FROM orders o)";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_EQ(plan.find("HashJoin [ANTI]"), std::string::npos) << plan;
    EXPECT_NE(plan.find("HashJoin [MARK]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    EXPECT_TRUE(res.rows.empty());
  }

  // 2. `NOT IN` when RHS has no NULLs still excludes outer NULL `c.id`.
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE c.id NOT IN (SELECT o.cust_id FROM orders o "
        "                   WHERE o.cust_id IS NOT NULL)";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_EQ(plan.find("HashJoin [ANTI]"), std::string::npos) << plan;
    EXPECT_NE(plan.find("HashJoin [MARK]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 3);
  }

  // 3. Constant LIMIT inside correlated EXISTS is decorrelated via ROW_NUMBER()
  //    in, while OFFSET stays on SubqueryExecutor.
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id LIMIT 1) "
        "ORDER BY c.id";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 3u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 4);

    const std::string off_sql =
        "SELECT c.id FROM accounts c "
        "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id "
        "              LIMIT 1 OFFSET 0) ORDER BY c.id";
    const std::string off_plan = ExplainText(s.get(), off_sql);
    EXPECT_EQ(off_plan.find("HashJoin [SEMI]"), std::string::npos) << off_plan;
    QueryResult off_res = MustExecOne(s.get(), off_sql);
    ASSERT_EQ(off_res.rows.size(), 3u);
  }

  // 4. GROUP BY / HAVING inside correlated EXISTS is decorrelated in.
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE EXISTS (SELECT o.cust_id FROM orders o "
        "              WHERE o.cust_id = c.id "
        "              GROUP BY o.cust_id HAVING COUNT(*) > 1)";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
  }

  // 5. Un-grouped aggregate inside correlated EXISTS always yields 1 row
  //    (Count-Bug-free decorrelation via D LEFT JOIN + __present IS NOT NULL).
  {
    const std::string sql =
        "SELECT c.name FROM accounts c "
        "WHERE EXISTS (SELECT COUNT(*) FROM orders o WHERE o.cust_id = c.id) "
        "ORDER BY c.name";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 5u);
  }

  // 6. Non-equi OR predicate in correlated EXISTS lowers to NestedLoopJoin [SEMI].
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE EXISTS (SELECT 1 FROM orders o "
        "              WHERE o.cust_id = c.id OR o.amount = c.bonus) "
        "ORDER BY c.id NULLS LAST";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_EQ(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 3u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 4);
  }

  // 7. Grandparent outer reference inside nested EXISTS is decorrelated in 3.3c.
  {
    const std::string sql =
        "SELECT c.id FROM accounts c "
        "WHERE EXISTS (SELECT 1 FROM orders o "
        "              WHERE o.cust_id = c.id "
        "                AND EXISTS (SELECT 1 FROM items i "
        "                            WHERE i.order_id = o.id AND i.tag = "
        "c.tier)) "
        "ORDER BY c.id";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 3u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 4);
  }

  // 8. DML UPDATE/DELETE with decorrelated EXISTS / NOT EXISTS preserves _rowid.
  {
    QueryResult upd = MustExecOne(
        s.get(),
        "UPDATE accounts SET bonus = bonus + 1 "
        "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = accounts.id)");
    EXPECT_EQ(upd.rows_affected, 3u);

    QueryResult del = MustExecOne(s.get(),
                                  "DELETE FROM accounts "
                                  "WHERE NOT EXISTS (SELECT 1 FROM orders o "
                                  "WHERE o.cust_id = accounts.id)");
    EXPECT_EQ(del.rows_affected, 2u);

    QueryResult check =
        MustExecOne(s.get(), "SELECT id, bonus FROM accounts ORDER BY id");
    ASSERT_EQ(check.rows.size(), 3u);
    EXPECT_EQ(check.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(check.rows[0][1].GetInt4(), 101);
    EXPECT_EQ(check.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(check.rows[1][1].GetInt4(), 51);
    EXPECT_EQ(check.rows[2][0].GetInt4(), 4);
    EXPECT_EQ(check.rows[2][1].GetInt4(), 61);
  }
}

TEST(SubqueryDecorrelateBasicTest,
     MultiBatchSemiAntiDuplicateKeysAndNestedLoopFallback) {
  ScopedTempDir tmp("rocksql_m4_decorrelate_multibatch_test");
  auto db = Database::Open(
                DbConfig{.data_dir = tmp.path.string(), .gc_interval_ms = 0})
                .value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE big_outer (k INT, thresh INT)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE big_inner (k INT, val INT)").ok());

  // Insert 1500 outer rows across multiple 1024-row DataChunk batches:
  //   - keys 1..1400 (even keys have thresh=10, odd keys have thresh=100)
  //   - 100 NULL key rows
  {
    std::ostringstream oss;
    oss << "INSERT INTO big_outer VALUES ";
    for (int i = 1; i <= 1400; ++i) {
      if (i > 1)
        oss << ", ";
      oss << "(" << i << ", " << ((i % 2 == 0) ? 10 : 100) << ")";
    }
    for (int i = 0; i < 100; ++i) {
      oss << ", (NULL, 0)";
    }
    ASSERT_TRUE(s->Execute(oss.str()).ok());
  }

  // Insert > 2500 inner rows:
  //   - keys 1..1000 each duplicated twice (val=5 and val=50)
  //   - 1150 extra duplicate rows for k=42 (val=5) plus 1 matching row (val=200)
  //     to test >1024 single-bucket cand_chunk_ pagination in SEMI/ANTI!
  //   - 50 NULL key rows
  {
    std::ostringstream oss;
    oss << "INSERT INTO big_inner VALUES ";
    bool first = true;
    auto append = [&](const std::string& tup) {
      if (!first)
        oss << ", ";
      first = false;
      oss << tup;
    };
    for (int i = 1; i <= 1000; ++i) {
      append("(" + std::to_string(i) + ", 5)");
      append("(" + std::to_string(i) + ", 50)");
    }
    for (int i = 0; i < 1150; ++i) {
      append("(42, 5)");
    }
    append("(42, 200)");
    for (int i = 0; i < 50; ++i) {
      append("(NULL, 999)");
    }
    ASSERT_TRUE(s->Execute(oss.str()).ok());
  }

  // 1. Multi-batch HashJoin [SEMI] without residual: keys 1..1000 -> 1000 rows.
  {
    const std::string sql =
        "SELECT COUNT(*), SUM(o.k) FROM big_outer o "
        "WHERE o.k IN (SELECT i.k FROM big_inner i)";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 1000);
    EXPECT_EQ(res.rows[0][1].GetInt8(), 500500);
  }

  // 2. Multi-batch HashJoin [SEMI] with residual (`i.val > o.thresh`) and >1024
  //    bucket on k=42: only even keys in 1..1000 have thresh=10 < max val=50
  //    (plus k=42 has val=200 > 10), so 500 rows match!
  {
    const std::string sql =
        "SELECT COUNT(*) FROM big_outer o "
        "WHERE EXISTS (SELECT 1 FROM big_inner i "
        "              WHERE i.k = o.k AND i.val > o.thresh)";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [SEMI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 500);
  }

  // 3. Multi-batch HashJoin [ANTI] with residual:
  //    1500 total - 500 matched = 1000 rows (500 odd in 1..1000 + 400 in
  //    1001..1400 + 100 NULLs)!
  {
    const std::string sql =
        "SELECT COUNT(*) FROM big_outer o "
        "WHERE NOT EXISTS (SELECT 1 FROM big_inner i "
        "                  WHERE i.k = o.k AND i.val > o.thresh)";
    const std::string plan = ExplainText(s.get(), sql);
    EXPECT_NE(plan.find("HashJoin [ANTI]"), std::string::npos) << plan;

    QueryResult res = MustExecOne(s.get(), sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 1000);
  }

  // 4. Direct NestedLoopJoin [SEMI] and [ANTI] execution verification (including
  //    left-only output schema and non-equi condition over left || right).
  {
    auto catalog = db->catalog();
    auto txn = db->txn_manager()->Begin();
    auto outer_tbl = catalog->GetTable("public", "big_outer").value();
    auto inner_tbl = catalog->GetTable("public", "big_inner").value();

    auto run_nlj = [&](JoinType jt, std::unique_ptr<PhysicalExpr> cond) {
      auto left = std::make_unique<PhysicalSeqScanNode>(
          outer_tbl, std::vector<uint32_t>{0, 1},
          std::vector<ColumnSchema>{{"k", {TypeId::INT4}},
                                    {"thresh", {TypeId::INT4}}});
      auto right = std::make_unique<PhysicalFilterNode>(
          std::make_unique<PhysicalBinaryExpr>(
              BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
              std::make_unique<PhysicalColumnRefExpr>(
                  0u, LogicalType{TypeId::INT4}),
              std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(42))),
          std::vector<ColumnSchema>{{"k", {TypeId::INT4}},
                                    {"val", {TypeId::INT4}}},
          std::make_unique<PhysicalSeqScanNode>(
              inner_tbl, std::vector<uint32_t>{0, 1},
              std::vector<ColumnSchema>{{"k", {TypeId::INT4}},
                                        {"val", {TypeId::INT4}}}));
      auto nlj = std::make_unique<PhysicalNestedLoopJoinNode>(
          jt, std::move(cond), std::move(left), std::move(right));
      EXPECT_EQ(nlj->schema.size(), 2u);
      auto exec = PipelineBuilder::BuildExecutor(*nlj, txn.get(), catalog,
                                                 false, nullptr)
                      .value();
      EXPECT_TRUE(exec->Execute().ok());
      return exec->TakeResultRows();
    };

    // Non-equi condition: `outer.k = inner.k AND inner.val > outer.thresh`
    // (only k=42 matches inner k=42).
    auto make_cond = []() {
      auto c1 = std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          std::make_unique<PhysicalColumnRefExpr>(0u,
                                                  LogicalType{TypeId::INT4}),
          std::make_unique<PhysicalColumnRefExpr>(2u,
                                                  LogicalType{TypeId::INT4}));
      auto c2 = std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
          std::make_unique<PhysicalColumnRefExpr>(3u,
                                                  LogicalType{TypeId::INT4}),
          std::make_unique<PhysicalColumnRefExpr>(1u,
                                                  LogicalType{TypeId::INT4}));
      return std::make_unique<PhysicalBoolExpr>(BoolOp::AND, std::move(c1),
                                                std::move(c2));
    };

    auto semi_rows = run_nlj(JoinType::SEMI, make_cond());
    ASSERT_EQ(semi_rows.size(), 1u);
    EXPECT_EQ(semi_rows[0][0].GetInt4(), 42);

    auto anti_rows = run_nlj(JoinType::ANTI, make_cond());
    EXPECT_EQ(anti_rows.size(), 1499u);
    EXPECT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }
}
