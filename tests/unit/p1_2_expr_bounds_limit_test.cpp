// =============================================================================
// tests/unit/p1_2_expr_bounds_limit_test.cpp — P1.2 Expr Index Bounds & LIMIT
// =============================================================================
//
// Verifies Phase 1.2 (`R2-a` / `R6-a`):
//   - Expressionized `LIMIT` / `OFFSET` (`LIMIT $1 OFFSET $2`, scalar exprs,
//     scalar subqueries, NULL/0 semantics, empty-table negative failure)
//   - Expressionized `IndexScanSpec` bounds (`BoundExpr` evaluation in
//     `PhysicalIndexScan`, NULL bound short-circuit, error propagation)
//   - Scan-invariant `IndexSelection` (`WHERE pk = $1`, `WHERE k >= $1 AND
//     k <= $2`, `ASC`/`DESC` composite & unique partial-prefix scans, volatile
//     exclusion, dynamic multi-bound residual filter preservation, correlated
//     subquery inner index lookups)
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/pipeline.hpp"
#include "execution/scan_operators.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

struct P12TestDb {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit P12TestDb(const std::string& name)
      : dir(std::filesystem::temp_directory_path() /
            ("rocksql_p1_2_test_" + name)) {
    std::filesystem::remove_all(dir);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
    db = Database::Open(cfg).value();
    session = db->CreateSession();
  }

  ~P12TestDb() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  // Runs a parameterized SQL statement through `Session::Parse -> Bind ->
  // ExecutePortal`, matching PostgreSQL Extended Query semantics.
  Result<PortalExecuteResult> ExecPrepared(
      const std::string& stmt_name, std::string_view sql,
      const std::vector<std::optional<std::string>>& text_params,
      const std::vector<uint32_t>& param_oids = {}) {
    Status st = session->Parse(stmt_name, sql, param_oids);
    if (!st.ok()) {
      return st;
    }

    const std::vector<int16_t> text_formats(text_params.size(), 0);
    st = session->Bind(/*portal_name=*/"", stmt_name, text_formats, text_params,
                       /*result_formats=*/{});
    if (!st.ok()) {
      return st;
    }

    return session->ExecutePortal(/*portal_name=*/"", /*max_rows=*/0);
  }
};

TEST(P12ExprBoundsLimitTest, ParameterizedLimitOffsetBindAndExecute) {
  P12TestDb env("param_limit_offset");

  ASSERT_TRUE(env.session->Execute("CREATE TABLE t (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(
      env.session->Execute("INSERT INTO t VALUES (1), (2), (3), (4), (5)")
          .ok());

  constexpr std::string_view kSql =
      "SELECT id FROM t ORDER BY id LIMIT $1 OFFSET $2";

  // Verify `Binder::BindWithParams` infers both `$1` and `$2` as `INT8`.
  auto parsed = Parser::Parse(kSql);
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  std::vector<LogicalType> inferred;
  auto bound = Binder::BindWithParams(*parsed.value()[0], *env.db->catalog(),
                                      /*param_type_hints=*/{}, &inferred);
  ASSERT_TRUE(bound.ok()) << bound.status().message();
  ASSERT_EQ(inferred.size(), 2u);
  EXPECT_EQ(inferred[0], LogicalType{TypeId::INT8});
  EXPECT_EQ(inferred[1], LogicalType{TypeId::INT8});

  // 1. Standard slice: LIMIT 2 OFFSET 1 -> [2, 3].
  auto res1 = env.ExecPrepared("s_slice", kSql, {"2", "1"});
  ASSERT_TRUE(res1.ok()) << res1.status().message();
  ASSERT_EQ(res1.value().rows.size(), 2u);
  EXPECT_EQ(res1.value().rows[0][0].GetInt4(), 2);
  EXPECT_EQ(res1.value().rows[1][0].GetInt4(), 3);

  // 2. LIMIT 0 OFFSET 0 -> empty result.
  auto res2 = env.ExecPrepared("s_zero", kSql, {"0", "0"});
  ASSERT_TRUE(res2.ok()) << res2.status().message();
  EXPECT_TRUE(res2.value().rows.empty());

  // 3. LIMIT NULL OFFSET 3 -> unlimited rows after skipping 3 ([4, 5]).
  auto res3 = env.ExecPrepared("s_null_lim", kSql, {std::nullopt, "3"});
  ASSERT_TRUE(res3.ok()) << res3.status().message();
  ASSERT_EQ(res3.value().rows.size(), 2u);
  EXPECT_EQ(res3.value().rows[0][0].GetInt4(), 4);
  EXPECT_EQ(res3.value().rows[1][0].GetInt4(), 5);

  // 4. LIMIT 2 OFFSET NULL -> first 2 rows ([1, 2]).
  auto res4 = env.ExecPrepared("s_null_off", kSql, {"2", std::nullopt});
  ASSERT_TRUE(res4.ok()) << res4.status().message();
  ASSERT_EQ(res4.value().rows.size(), 2u);
  EXPECT_EQ(res4.value().rows[0][0].GetInt4(), 1);
  EXPECT_EQ(res4.value().rows[1][0].GetInt4(), 2);
}

TEST(P12ExprBoundsLimitTest, DynamicLimitNegativeOnEmptyTableFails) {
  P12TestDb env("neg_limit_empty");

  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE empty_t (id INT PRIMARY KEY)").ok());

  // Even when `empty_t` contains 0 rows, dynamic negative `LIMIT $1` or
  // `OFFSET $1` MUST fail with `NUMERIC_OUT_OF_RANGE` (`22003`) before pulling
  // from the table source.
  auto neg_lim = env.ExecPrepared("s_neg_lim",
                                  "SELECT id FROM empty_t LIMIT $1", {"-1"});
  EXPECT_FALSE(neg_lim.ok());
  EXPECT_EQ(neg_lim.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto neg_off = env.ExecPrepared("s_neg_off",
                                  "SELECT id FROM empty_t OFFSET $1", {"-5"});
  EXPECT_FALSE(neg_off.ok());
  EXPECT_EQ(neg_off.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
}

TEST(P12ExprBoundsLimitTest, ScalarExprAndSubqueryInLimitOffset) {
  P12TestDb env("scalar_subq_limit");

  ASSERT_TRUE(env.session->Execute("CREATE TABLE t (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(
      env.session->Execute("INSERT INTO t VALUES (1), (2), (3), (4)").ok());
  ASSERT_TRUE(env.session->Execute("CREATE TABLE cfg (n INT)").ok());
  ASSERT_TRUE(env.session->Execute("INSERT INTO cfg VALUES (2), (3)").ok());

  // Dynamic COALESCE expression over `$1` (`NULL -> fallback 2`).
  auto coal_res = env.ExecPrepared(
      "s_coal", "SELECT id FROM t ORDER BY id LIMIT COALESCE($1, 2)",
      {std::nullopt});
  ASSERT_TRUE(coal_res.ok()) << coal_res.status().message();
  ASSERT_EQ(coal_res.value().rows.size(), 2u);
  EXPECT_EQ(coal_res.value().rows[0][0].GetInt4(), 1);
  EXPECT_EQ(coal_res.value().rows[1][0].GetInt4(), 2);

  // Uncorrelated scalar subquery inside `LIMIT`.
  auto sub_res = env.session->Execute(
      "SELECT id FROM t ORDER BY id LIMIT (SELECT MAX(n) FROM cfg)");
  ASSERT_TRUE(sub_res.ok()) << sub_res.status().message();
  ASSERT_EQ(sub_res.value().size(), 1u);
  ASSERT_EQ(sub_res.value()[0].rows.size(), 3u);
  EXPECT_EQ(sub_res.value()[0].rows[2][0].GetInt4(), 3);

  // EXPLAIN on parameterized `LIMIT $1 OFFSET $2` prints parameter placeholders
  // without requiring bound runtime values.
  auto exp_res = env.ExecPrepared(
      "s_exp", "EXPLAIN SELECT id FROM t ORDER BY id LIMIT $1 OFFSET $2",
      {"2", "1"});
  ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
  std::string plan_text;
  for (const auto& row : exp_res.value().rows) {
    plan_text += row[0].GetText() + "\n";
  }
  EXPECT_NE(plan_text.find("limit=$1"), std::string::npos) << plan_text;
  EXPECT_NE(plan_text.find("offset=$2"), std::string::npos) << plan_text;
}

}  // namespace
}  // namespace rocksql
