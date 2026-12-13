// =============================================================================
// tests/unit/expr_bounds_limit_test.cpp — Expr Index Bounds & LIMIT
// =============================================================================
//
// Verifies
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
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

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

    st = session->BindText(/*portal_name=*/"", stmt_name, text_params);
    if (!st.ok()) {
      return st;
    }

    return session->ExecutePortal(/*portal_name=*/"", /*max_rows=*/0);
  }
};

TEST(ExprBoundsLimitTest, ParameterizedLimitOffsetBindAndExecute) {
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
  auto bound = Binder::BindWithParams(*parsed.value()[0], env.db->catalog()->View(),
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

TEST(ExprBoundsLimitTest, DynamicLimitNegativeOnEmptyTableFails) {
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

TEST(ExprBoundsLimitTest, ScalarExprAndSubqueryInLimitOffset) {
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

  // Compound constant NULL `LIMIT COALESCE(NULL::INT8, NULL::INT8)` folds away
  // the vacuous `LogicalLimit` completely so `EXPLAIN` never emits `Limit ()`.
  auto null_coal_exp = env.session->Execute(
      "EXPLAIN SELECT id FROM t LIMIT COALESCE(NULL::INT8, NULL::INT8)");
  ASSERT_TRUE(null_coal_exp.ok()) << null_coal_exp.status().message();
  std::string null_coal_plan;
  for (const auto& row : null_coal_exp.value()[0].rows) {
    null_coal_plan += row[0].GetText() + "\n";
  }
  EXPECT_EQ(null_coal_plan.find("Limit"), std::string::npos) << null_coal_plan;
}

TEST(ExprBoundsLimitTest, PhysicalIndexScanEvaluatesParamAndNullShortCircuit) {
  P12TestDb env("phys_idx_param_null");

  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE items (id INT PRIMARY KEY, v INT)")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute("INSERT INTO items VALUES (1, 10), (2, 20), (3, 30)")
          .ok());

  auto tbl_res = env.db->catalog()->GetTable("public", "items");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  const auto& table = tbl_res.value();

  auto run_pk_lookup = [&](const Value& param_val) -> Result<std::vector<int32_t>> {
    std::unique_ptr<Transaction> txn = env.db->txn_manager()->Begin();

    PhysicalIndexScanSpec spec;
    PhysicalIndexScanRange rng;
    rng.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::INT4}));
    rng.is_point_lookup = true;
    spec.ranges.push_back(std::move(rng));

    std::vector<Value> params{param_val};
    ExecContext exec_ctx;
    exec_ctx.config.txn = txn.get();
    exec_ctx.services.catalog = env.db->catalog();
    exec_ctx.config.params = &params;

    PhysicalIndexScan scan(table, std::move(spec), {0u, 1u}, txn.get(),
                           &exec_ctx);
    DataChunk chunk;
    chunk.Initialize(scan.OutputTypes());

    std::vector<int32_t> vals;
    while (true) {
      auto step = scan.GetData(&chunk);
      if (!step.ok()) {
        (void)env.db->txn_manager()->Abort(txn.get());
        return step.status();
      }
      if (step.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        vals.push_back(chunk.data(1).GetValue(r).GetInt4());
      }
    }

    (void)env.db->txn_manager()->Commit(txn.get());
    return vals;
  };

  // 1. Matching parameter `$1 = 2` -> returns row (2, 20).
  auto hit = run_pk_lookup(Value::MakeInt4(2));
  ASSERT_TRUE(hit.ok()) << hit.status().message();
  EXPECT_EQ(hit.value(), (std::vector<int32_t>{20}));

  // 2. Missing parameter `$1 = 999` -> returns 0 rows cleanly.
  auto miss = run_pk_lookup(Value::MakeInt4(999));
  ASSERT_TRUE(miss.ok()) << miss.status().message();
  EXPECT_TRUE(miss.value().empty());

  // 3. NULL parameter `$1 = NULL` -> short-circuits cleanly to 0 rows without
  //    reaching `KeyCodec` encoding.
  auto null_hit = run_pk_lookup(Value::Null(TypeId::INT4));
  ASSERT_TRUE(null_hit.ok()) << null_hit.status().message();
  EXPECT_TRUE(null_hit.value().empty());
}

TEST(ExprBoundsLimitTest, PhysicalIndexScanPropagatesBoundEvalError) {
  P12TestDb env("phys_idx_eval_err");

  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE items (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(env.session->Execute("INSERT INTO items VALUES (1), (2)").ok());

  auto tbl_res = env.db->catalog()->GetTable("public", "items");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  std::unique_ptr<Transaction> txn = env.db->txn_manager()->Begin();

  // Construct a `PhysicalIndexScanSpec` whose runtime bound expression divides
  // by `$1` (`1 / $1`), then bind `$1 = 0` so `EnsureBoundsEvaluated()`
  // propagates `SqlState::DIVISION_BY_ZERO` (`22012`).
  PhysicalIndexScanSpec spec;
  PhysicalIndexScanRange rng;
  rng.eq_prefix_exprs.push_back(std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::DIV, LogicalType{TypeId::INT4},
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)),
      std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::INT4})));
  rng.is_point_lookup = true;
  spec.ranges.push_back(std::move(rng));

  std::vector<Value> params{Value::MakeInt4(0)};
  ExecContext exec_ctx;
  exec_ctx.config.txn = txn.get();
  exec_ctx.services.catalog = env.db->catalog();
  exec_ctx.config.params = &params;

  PhysicalIndexScan scan(tbl_res.value(), std::move(spec), {0u}, txn.get(),
                         &exec_ctx);
  DataChunk chunk;
  chunk.Initialize(scan.OutputTypes());

  auto step = scan.GetData(&chunk);
  EXPECT_FALSE(step.ok());
  EXPECT_EQ(step.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  (void)env.db->txn_manager()->Abort(txn.get());
}

// Helper returning the deepest leaf `PhysicalPlanNode` along the left spine.
const PhysicalPlanNode* FindPlanLeaf(const PhysicalPlanNode* node) {
  while (node != nullptr && !node->children.empty() &&
         node->children[0] != nullptr) {
    node = node->children[0].get();
  }
  return node;
}

TEST(ExprBoundsLimitTest, ParameterizedPkAndSecondaryIndexSelection) {
  P12TestDb env("param_idx_selection");

  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE users (id INT PRIMARY KEY, k INT, val INT, "
              "note TEXT)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("CREATE INDEX idx_k ON users (k)").ok());
  ASSERT_TRUE(
      env.session->Execute("CREATE INDEX idx_val ON users (val)").ok());

  // Populate enough rows and run ANALYZE so `CostModel` uses live `TableStats`
  // when comparing parameterized `IndexScan` against `SeqScan`.
  for (int i = 1; i <= 100; ++i) {
    ASSERT_TRUE(env.session
                    ->Execute("INSERT INTO users VALUES (" + std::to_string(i) +
                              ", " + std::to_string(i * 10) + ", " +
                              std::to_string(i % 25) + ", 'row" +
                              std::to_string(i) + "')")
                    .ok());
  }
  ASSERT_TRUE(env.session->Execute("ANALYZE users").ok());

  auto plan_and_explain = [&](std::string_view sql)
      -> std::pair<std::unique_ptr<PhysicalPlanNode>, std::string> {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok()) << sql;
    std::vector<LogicalType> param_types;
    auto bound = Binder::BindWithParams(*parsed.value()[0], env.db->catalog()->View(),
                                        {}, &param_types);
    EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << sql;
    auto opt = Planner::OptimizeLogicalPlan(std::move(logical).value(),
                                            env.db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*opt, env.db->catalog()->View());
    EXPECT_TRUE(phys.ok()) << sql << ": " << phys.status().message();
    std::string exp = Planner::FormatExplain(*phys.value());
    return {std::move(phys).value(), std::move(exp)};
  };

  // 1. Parameterized PK point lookup (`WHERE id = $1`) eliminates Filter.
  {
    auto [plan, exp] =
        plan_and_explain("SELECT note FROM users WHERE id = $1");
    ASSERT_EQ(plan->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(plan->children[0]->kind, PhysicalPlanKind::INDEX_SCAN) << exp;
    const auto* scan =
        static_cast<const PhysicalIndexScanNode*>(plan->children[0].get());
    EXPECT_FALSE(scan->spec.index.has_value());
    EXPECT_TRUE(scan->spec.AllPointLookups());
    EXPECT_NE(exp.find("IndexScan on users using PRIMARY"), std::string::npos)
        << exp;
    EXPECT_NE(exp.find("cond=[id = $1]"), std::string::npos) << exp;

    auto res = env.ExecPrepared(
        "s_pk_eq", "SELECT note FROM users WHERE id = $1", {"42"});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 1u);
    EXPECT_EQ(res.value().rows[0][0].GetText(), "row42");

    // NULL parameter returns 0 rows cleanly.
    auto res_null = env.ExecPrepared(
        "s_pk_null", "SELECT note FROM users WHERE id = $1", {std::nullopt});
    ASSERT_TRUE(res_null.ok()) << res_null.status().message();
    EXPECT_TRUE(res_null.value().rows.empty());
  }

  // 2. Scan-invariant scalar arithmetic (`WHERE id = $1 + 1`) uses PK point
  //    lookup and evaluates `$1 + 1` at runtime.
  {
    auto [plan, exp] =
        plan_and_explain("SELECT note FROM users WHERE id = $1 + 1");
    ASSERT_EQ(plan->children[0]->kind, PhysicalPlanKind::INDEX_SCAN) << exp;
    EXPECT_NE(exp.find("cond=[id = $1 + 1]"), std::string::npos) << exp;

    auto res = env.ExecPrepared(
        "s_pk_expr", "SELECT note FROM users WHERE id = $1 + 1", {"41"});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 1u);
    EXPECT_EQ(res.value().rows[0][0].GetText(), "row42");
  }

  // 3. Covering secondary index equality (`SELECT id FROM users WHERE val = $1`)
  //    with live `TableStats` still picks covering `IndexScan`.
  {
    auto [plan, exp] =
        plan_and_explain("SELECT id FROM users WHERE val = $1");
    ASSERT_EQ(plan->children[0]->kind, PhysicalPlanKind::INDEX_SCAN) << exp;
    const auto* scan =
        static_cast<const PhysicalIndexScanNode*>(plan->children[0].get());
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_val");
    EXPECT_TRUE(scan->spec.is_covering);
    EXPECT_NE(exp.find("cond=[val = $1]"), std::string::npos) << exp;

    auto res = env.ExecPrepared(
        "s_cov_eq", "SELECT id FROM users WHERE val = $1 ORDER BY id", {"7"});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 4u);
    EXPECT_EQ(res.value().rows[0][0].GetInt4(), 7);
    EXPECT_EQ(res.value().rows[3][0].GetInt4(), 82);
  }

  // 4. Parameterized secondary range scan (`WHERE k >= $1 AND k <= $2`).
  {
    auto [plan, exp] = plan_and_explain(
        "SELECT id FROM users WHERE k >= $1 AND k <= $2");
    ASSERT_EQ(plan->children[0]->kind, PhysicalPlanKind::INDEX_SCAN) << exp;
    const auto* scan =
        static_cast<const PhysicalIndexScanNode*>(plan->children[0].get());
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_k");
    EXPECT_NE(exp.find("k >= $1"), std::string::npos) << exp;
    EXPECT_NE(exp.find("k <= $2"), std::string::npos) << exp;

    auto res = env.ExecPrepared(
        "s_range",
        "SELECT id FROM users WHERE k >= $1 AND k <= $2 ORDER BY id",
        {"200", "230"});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 4u);
    EXPECT_EQ(res.value().rows[0][0].GetInt4(), 20);
    EXPECT_EQ(res.value().rows[3][0].GetInt4(), 23);

    // Inverted runtime bounds (`$1 > $2`) yield 0 rows cleanly.
    auto empty_res = env.ExecPrepared(
        "s_range_inv",
        "SELECT id FROM users WHERE k >= $1 AND k <= $2 ORDER BY id",
        {"300", "200"});
    ASSERT_TRUE(empty_res.ok()) << empty_res.status().message();
    EXPECT_TRUE(empty_res.value().rows.empty());
  }
}

TEST(ExprBoundsLimitTest,
     VolatileFunctionRejectedAndDynamicMultiBoundPreservesResidual) {
  P12TestDb env("volatile_and_multibound");

  ASSERT_TRUE(
      env.session
          ->Execute("CREATE TABLE t (id INT PRIMARY KEY, k INT)")
          .ok());
  ASSERT_TRUE(env.session->Execute("CREATE INDEX idx_k ON t (k)").ok());
  ASSERT_TRUE(
      env.session
          ->Execute(
              "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30), (4, 40), "
              "(5, 50)")
          .ok());

  // 1. Volatile function (`pg_backend_pid()`) MUST NOT be pushed into an
  //    `IndexScanSpec` bound (must remain `SeqScan` + `Filter`).
  {
    auto parsed =
        Parser::Parse("SELECT id FROM t WHERE id = pg_backend_pid()");
    ASSERT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], env.db->catalog()->View());
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value()).value();
    auto opt = Planner::OptimizeLogicalPlan(std::move(logical),
                                            env.db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*opt, env.db->catalog()->View()).value();
    EXPECT_EQ(FindPlanLeaf(phys.get())->kind, PhysicalPlanKind::SEQ_SCAN)
        << Planner::FormatExplain(*phys);
    ASSERT_EQ(phys->children[0]->kind, PhysicalPlanKind::FILTER)
        << Planner::FormatExplain(*phys);
  }

  // 2. Duplicate dynamic lower bounds (`WHERE k >= $1 AND k >= $2`): only one
  //    enters `spec.range_low`; the other MUST stay in a residual `Filter` so
  //    both `($1=20, $2=40)` and `($1=40, $2=20)` return `{4, 5}`.
  {
    constexpr std::string_view kSql =
        "SELECT id FROM t WHERE k >= $1 AND k >= $2 ORDER BY id";
    auto parsed = Parser::Parse(kSql);
    ASSERT_TRUE(parsed.ok());
    std::vector<LogicalType> pt;
    auto bound = Binder::BindWithParams(*parsed.value()[0], env.db->catalog()->View(),
                                        {}, &pt);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    auto opt = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound.value()).value(), env.db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*opt, env.db->catalog()->View()).value();
    const std::string exp = Planner::FormatExplain(*phys);
    EXPECT_EQ(FindPlanLeaf(phys.get())->kind, PhysicalPlanKind::INDEX_SCAN)
        << exp;
    EXPECT_NE(exp.find("Filter"), std::string::npos) << exp;

    auto r1 = env.ExecPrepared("s_multi_lo_1", kSql, {"20", "40"});
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    ASSERT_EQ(r1.value().rows.size(), 2u);
    EXPECT_EQ(r1.value().rows[0][0].GetInt4(), 4);
    EXPECT_EQ(r1.value().rows[1][0].GetInt4(), 5);

    auto r2 = env.ExecPrepared("s_multi_lo_2", kSql, {"40", "20"});
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    ASSERT_EQ(r2.value().rows.size(), 2u);
    EXPECT_EQ(r2.value().rows[0][0].GetInt4(), 4);
    EXPECT_EQ(r2.value().rows[1][0].GetInt4(), 5);
  }

  // 3. Conflicting dynamic PK equalities (`WHERE id = $1 AND id = $2`): keeps
  //    second equality in residual `Filter` so mismatching params yield 0 rows
  //    and matching params yield 1 row.
  {
    constexpr std::string_view kSql =
        "SELECT id FROM t WHERE id = $1 AND id = $2";
    auto mismatch = env.ExecPrepared("s_eq_diff", kSql, {"2", "3"});
    ASSERT_TRUE(mismatch.ok()) << mismatch.status().message();
    EXPECT_TRUE(mismatch.value().rows.empty());

    auto match = env.ExecPrepared("s_eq_same", kSql, {"2", "2"});
    ASSERT_TRUE(match.ok()) << match.status().message();
    ASSERT_EQ(match.value().rows.size(), 1u);
    EXPECT_EQ(match.value().rows[0][0].GetInt4(), 2);
  }
}

TEST(ExprBoundsLimitTest, CorrelatedSubqueryUsesInnerIndexLookup) {
  P12TestDb env("correlated_inner_idx");

  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE t (id INT PRIMARY KEY, ref_id INT)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE u (id INT PRIMARY KEY, v TEXT)").ok());
  ASSERT_TRUE(
      env.session
          ->Execute(
              "INSERT INTO t VALUES (1, 10), (2, 20), (3, NULL), (4, 999)")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute("INSERT INTO u VALUES (10, 'ten'), (20, 'twenty')")
          .ok());

  constexpr std::string_view kSql =
      "SELECT t.id, (SELECT u.v FROM u WHERE u.id = t.ref_id) "
      "FROM t ORDER BY t.id";

  // Verify the inner correlated subquery plan selects PK `PhysicalIndexScanNode`
  // with `BoundOuterColRefExpr` (`outer#ref_id`).
  {
    auto parsed = Parser::Parse(kSql);
    ASSERT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], env.db->catalog()->View());
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    const auto& outer_sel = static_cast<const BoundSelect&>(*bound.value());
    ASSERT_EQ(outer_sel.select_list.size(), 2u);
    ASSERT_EQ(outer_sel.select_list[1].expr->kind, BoundExprKind::SUBQUERY);
    const auto& sub_expr =
        static_cast<const BoundSubqueryExpr&>(*outer_sel.select_list[1].expr);
    ASSERT_NE(sub_expr.subquery, nullptr);

    auto inner_logical = Planner::CreateLogicalPlan(*sub_expr.subquery).value();
    auto inner_opt = Planner::OptimizeLogicalPlan(std::move(inner_logical),
                                                  env.db->catalog()->View());
    auto inner_phys =
        Planner::CreatePhysicalPlan(*inner_opt, env.db->catalog()->View()).value();
    const std::string inner_exp = Planner::FormatExplain(*inner_phys);

    ASSERT_EQ(inner_phys->children.size(), 1u);
    ASSERT_EQ(inner_phys->children[0]->kind, PhysicalPlanKind::INDEX_SCAN)
        << inner_exp;
    const auto* scan =
        static_cast<const PhysicalIndexScanNode*>(inner_phys->children[0].get());
    EXPECT_TRUE(scan->spec.AllPointLookups());
    ASSERT_EQ(scan->spec.ranges.size(), 1u);
    ASSERT_EQ(scan->spec.ranges[0].eq_prefix_exprs.size(), 1u);
    EXPECT_EQ(scan->spec.ranges[0].eq_prefix_exprs[0]->kind,
              PhysicalExprKind::OUTER_COLUMN_REF);
    EXPECT_NE(inner_exp.find("cond=[id = outer#ref_id]"), std::string::npos)
        << inner_exp;
  }

  // Execute end-to-end and verify matching, NULL outer key, and missing rows.
  auto res = env.session->Execute(kSql);
  ASSERT_TRUE(res.ok()) << res.status().message();
  ASSERT_EQ(res.value().size(), 1u);
  const auto& rows = res.value()[0].rows;
  ASSERT_EQ(rows.size(), 4u);
  EXPECT_EQ(rows[0][0].GetInt4(), 1);
  EXPECT_EQ(rows[0][1].GetText(), "ten");
  EXPECT_EQ(rows[1][0].GetInt4(), 2);
  EXPECT_EQ(rows[1][1].GetText(), "twenty");
  EXPECT_EQ(rows[2][0].GetInt4(), 3);
  EXPECT_TRUE(rows[2][1].IsNull());
  EXPECT_EQ(rows[3][0].GetInt4(), 4);
  EXPECT_TRUE(rows[3][1].IsNull());
}

TEST(ExprBoundsLimitTest, CompositeDescAndUniquePartialPrefixDynamicRange) {
  P12TestDb env("composite_desc_unique_dyn");

  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE events ("
              "id INT PRIMARY KEY, grp INT, ts INT, tag TEXT)")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute("CREATE INDEX idx_grp_ts_desc ON events (grp ASC, ts DESC)")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute("CREATE UNIQUE INDEX idx_u_grp_tag ON events (grp, tag)")
          .ok());

  ASSERT_TRUE(
      env.session
          ->Execute(
              "INSERT INTO events VALUES "
              "(1, 1, 100, 'a'), "
              "(2, 1, 200, NULL), "
              "(3, 1, 300, 'b'), "
              "(4, 1, NULL, 'c'), "
              "(5, 2, 200, 'a')")
          .ok());

  // 1. Composite `(grp ASC, ts DESC)` with parameterized equality + range:
  //    MUST exclude NULL `ts` rows and handle inverted DESC byte order.
  {
    constexpr std::string_view kSql =
        "SELECT id FROM events WHERE grp = $1 AND ts >= $2 AND ts <= $3 "
        "ORDER BY id";
    auto r1 = env.ExecPrepared("s_desc_1", kSql, {"1", "100", "250"});
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    ASSERT_EQ(r1.value().rows.size(), 2u);
    EXPECT_EQ(r1.value().rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r1.value().rows[1][0].GetInt4(), 2);

    // One-sided lower bound on DESC column (`ts > $2`) must still exclude NULL.
    auto r2 = env.ExecPrepared(
        "s_desc_2",
        "SELECT id FROM events WHERE grp = $1 AND ts > $2 ORDER BY id",
        {"1", "150"});
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    ASSERT_EQ(r2.value().rows.size(), 2u);
    EXPECT_EQ(r2.value().rows[0][0].GetInt4(), 2);
    EXPECT_EQ(r2.value().rows[1][0].GetInt4(), 3);
  }

  // 2. Partial-prefix lookup on composite UNIQUE index `(grp, tag)` via
  //    `WHERE grp = $1` MUST return BOTH non-NULL-tag rows (`0x01` partition)
  //    and NULL-tag rows (`0x00` partition) including row id=2!
  {
    ASSERT_TRUE(
        env.session->Execute("DROP INDEX idx_grp_ts_desc").ok());

    constexpr std::string_view kSql =
        "SELECT id FROM events WHERE grp = $1 ORDER BY id";
    auto parsed = Parser::Parse(kSql);
    ASSERT_TRUE(parsed.ok());
    std::vector<LogicalType> pt;
    auto bound = Binder::BindWithParams(*parsed.value()[0], env.db->catalog()->View(),
                                        {}, &pt);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    auto opt = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound.value()).value(), env.db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*opt, env.db->catalog()->View()).value();
    const auto* leaf = FindPlanLeaf(phys.get());
    ASSERT_EQ(leaf->kind, PhysicalPlanKind::INDEX_SCAN)
        << Planner::FormatExplain(*phys);
    const auto* scan = static_cast<const PhysicalIndexScanNode*>(leaf);
    ASSERT_TRUE(scan->spec.index.has_value());
    EXPECT_EQ(scan->spec.index->index_name, "idx_u_grp_tag");
    EXPECT_FALSE(scan->spec.AllPointLookups());

    auto res = env.ExecPrepared("s_uniq_partial", kSql, {"1"});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 4u);
    EXPECT_EQ(res.value().rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.value().rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.value().rows[2][0].GetInt4(), 3);
    EXPECT_EQ(res.value().rows[3][0].GetInt4(), 4);
  }
}

}  // namespace
}  // namespace rocksql
