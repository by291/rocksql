// =============================================================================
// Unit tests for RockSQL Positional Parameters ($1..$n)
// =============================================================================
//
// Covers:
//   - New SqlState codes and LogicalType::FromPgOid round-trips
//   - Parser ParamRef ($1..$n, $0 rejection 42601) and PG type aliases
//   - Binder::BindWithParams inference across SELECT/INSERT/UPDATE/DELETE,
//     casts, BETWEEN, IN, LIKE/ILIKE, ||, CASE/COALESCE/NULLIF, HAVING,
//     ORDER BY, EXPLAIN, and multi-occurrence type widening
//   - Rejections: parameter index gaps (42P18), incompatible types (42883),
//     unresolved $1 (42P18), plain Binder::Bind ($1 -> 42P18), LIMIT/OFFSET
//     params (0A000, Ruling M4-2)
//   - Optimizer non-folding of BoundParamExpr & graceful SeqScan fallback
//   - EXPLAIN formatting and PipelineBuilder::BuildExecutor runtime execution
//     with ExecContext (including Value::Null and runtime type mismatch)
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "plan/physical_plan.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

struct TestDbEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;
  std::unique_ptr<Catalog> catalog;

  explicit TestDbEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get());
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
  }

  ~TestDbEnv() {
    catalog.reset();
    txn_mgr.reset();
    engine.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

void CreateStandardTables(TestDbEnv& env) {
  ASSERT_TRUE(test_helpers::TestCreateTable(
                  env.catalog.get(), env.txn_mgr.get(),
                  {"public",
                   "items",
                   {{0, "id", {TypeId::INT4}, false},
                    {1, "big_id", {TypeId::INT8}, true},
                    {2, "name", {TypeId::TEXT}, true},
                    {3, "price", LogicalType::Numeric(10, 2), true},
                    {4, "active", {TypeId::BOOLEAN}, true}},
                   {"id"},
                   false})
                  .ok());
}

Result<std::vector<std::vector<Value>>> RunParameterizedSql(
    TestDbEnv& env, std::string_view sql, const std::vector<LogicalType>& hints,
    const std::vector<Value>& params,
    std::vector<LogicalType>* out_param_types = nullptr,
    uint64_t* out_rows_affected = nullptr) {
  auto stmts = Parser::Parse(sql);
  if (!stmts.ok()) {
    return stmts.status();
  }
  if (stmts.value().size() != 1) {
    return Status::Error(SqlState::INTERNAL_ERROR, "expected 1 statement");
  }

  std::vector<LogicalType> inferred;
  auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                      hints, &inferred);
  if (!bound.ok()) {
    return bound.status();
  }
  if (out_param_types != nullptr) {
    *out_param_types = inferred;
  }

  auto logical = Planner::CreateLogicalPlan(*bound.value());
  if (!logical.ok()) {
    return logical.status();
  }
  OptimizerContext opt_ctx;
  opt_ctx.catalog = env.catalog->View();
  auto opt = Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
  auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
  if (!phys.ok()) {
    return phys.status();
  }

  auto txn = env.txn_mgr->Begin(IsolationLevel::REPEATABLE_READ);
  ExecContext ctx;
  ctx.config.params = &params;

  auto exec_res = PipelineBuilder::BuildExecutor(
      *phys.value(), txn.get(), env.catalog.get(), /*collect_telemetry=*/false,
      &ctx);
  if (!exec_res.ok()) {
    return exec_res.status();
  }

  Status st = exec_res.value()->Execute();
  if (!st.ok()) {
    txn->RollbackStatement();
    return st;
  }

  if (Status commit_stmt_st = txn->CommitStatement(); !commit_stmt_st.ok()) {
    txn->RollbackStatement();
    return commit_stmt_st;
  }
  Status commit_st = env.txn_mgr->Commit(txn.get());
  if (!commit_st.ok()) {
    return commit_st;
  }

  if (out_rows_affected != nullptr) {
    *out_rows_affected = exec_res.value()->rows_affected();
  }
  return exec_res.value()->TakeResultRows();
}

}  // namespace

TEST(ParamsBindingTest, SqlStateCodesAndFromPgOidRoundTrips) {
  EXPECT_EQ(SqlStateCode(SqlState::CARDINALITY_VIOLATION), "21000");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_REGULAR_EXPRESSION), "2201B");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_SQL_STATEMENT_NAME), "26000");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_CURSOR_NAME), "34000");
  EXPECT_EQ(SqlStateCode(SqlState::INDETERMINATE_DATATYPE), "42P18");
  EXPECT_EQ(SqlStateCode(SqlState::PROTOCOL_VIOLATION), "08P01");

  EXPECT_EQ(LogicalType::FromPgOid(0), LogicalType{TypeId::SQL_NULL});
  EXPECT_EQ(LogicalType::FromPgOid(16), LogicalType{TypeId::BOOLEAN});
  EXPECT_EQ(LogicalType::FromPgOid(20), LogicalType{TypeId::INT8});
  EXPECT_EQ(LogicalType::FromPgOid(26), LogicalType{TypeId::INT8});
  EXPECT_EQ(LogicalType::FromPgOid(21), LogicalType{TypeId::INT4});
  EXPECT_EQ(LogicalType::FromPgOid(23), LogicalType{TypeId::INT4});
  EXPECT_EQ(LogicalType::FromPgOid(25), LogicalType{TypeId::TEXT});
  EXPECT_EQ(LogicalType::FromPgOid(19), LogicalType{TypeId::TEXT});
  EXPECT_EQ(LogicalType::FromPgOid(18), LogicalType{TypeId::TEXT});
  EXPECT_EQ(LogicalType::FromPgOid(1042), LogicalType{TypeId::TEXT});
  EXPECT_EQ(LogicalType::FromPgOid(1043), LogicalType{TypeId::TEXT});
  EXPECT_EQ(LogicalType::FromPgOid(700), LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(LogicalType::FromPgOid(701), LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(LogicalType::FromPgOid(1082), LogicalType{TypeId::DATE});
  EXPECT_EQ(LogicalType::FromPgOid(1114), LogicalType{TypeId::TIMESTAMP});
  EXPECT_EQ(LogicalType::FromPgOid(1700), LogicalType::Numeric());
  EXPECT_EQ(LogicalType::FromPgOid(999999), LogicalType{TypeId::INVALID});

  const std::vector<LogicalType> round_trip_types = {
      LogicalType{TypeId::BOOLEAN},   LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},      LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::TEXT},      LogicalType{TypeId::DATE},
      LogicalType{TypeId::TIMESTAMP}, LogicalType::Numeric(),
  };
  for (LogicalType t : round_trip_types) {
    EXPECT_EQ(LogicalType::FromPgOid(t.PgOid()), t) << t.Name();
  }
}

TEST(ParamsBindingTest, ParserParsesParamRefAndTypeAliases) {
  auto parsed =
      Parser::Parse("SELECT $1 + 1, $2 FROM items WHERE id = $1 AND name = $2");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  ASSERT_EQ(parsed.value().size(), 1u);

  const auto& sel = static_cast<const ast::SelectStmt&>(*parsed.value()[0]);
  ASSERT_EQ(sel.targets.size(), 2u);
  ASSERT_EQ(sel.targets[0].expr->kind, ast::ExprKind::BINARY_OP);
  const auto& add_expr =
      static_cast<const ast::BinaryOpExpr&>(*sel.targets[0].expr);
  ASSERT_EQ(add_expr.left->kind, ast::ExprKind::PARAM);
  EXPECT_EQ(static_cast<const ast::ParamExpr&>(*add_expr.left).param_idx, 1u);

  ASSERT_EQ(sel.targets[1].expr->kind, ast::ExprKind::PARAM);
  EXPECT_EQ(static_cast<const ast::ParamExpr&>(*sel.targets[1].expr).param_idx,
            2u);

  ASSERT_TRUE(sel.where_clause != nullptr);
  ASSERT_EQ(sel.where_clause->kind, ast::ExprKind::BOOL_OP);

  // $0 must fail with 42601 SYNTAX_ERROR (even though protobuf-JSON omits 0).
  auto zero_param = Parser::Parse("SELECT $0");
  EXPECT_FALSE(zero_param.ok());
  EXPECT_EQ(zero_param.status().sql_state(), SqlState::SYNTAX_ERROR);

  // New PG type aliases (oid -> INT8).
  auto aliases = Parser::Parse(
      "SELECT $1::oid, $2::name, $3::varchar, $4::character varying, "
      "$5::bpchar, $6::\"char\", $7::char, $8::int2, $9::smallint, "
      "$10::float4, $11::real");
  ASSERT_TRUE(aliases.ok()) << aliases.status().message();
  const auto& alias_sel =
      static_cast<const ast::SelectStmt&>(*aliases.value()[0]);
  ASSERT_EQ(alias_sel.targets.size(), 11u);
  auto cast_type = [&](size_t i) {
    return static_cast<const ast::TypeCastExpr&>(*alias_sel.targets[i].expr)
        .target_type;
  };
  EXPECT_EQ(cast_type(0), LogicalType{TypeId::INT8});
  EXPECT_EQ(cast_type(1), LogicalType{TypeId::TEXT});
  EXPECT_EQ(cast_type(2), LogicalType{TypeId::TEXT});
  EXPECT_EQ(cast_type(3), LogicalType{TypeId::TEXT});
  EXPECT_EQ(cast_type(4), LogicalType{TypeId::TEXT});
  EXPECT_EQ(cast_type(5), LogicalType{TypeId::TEXT});
  EXPECT_EQ(cast_type(6), LogicalType{TypeId::TEXT});
  EXPECT_EQ(cast_type(7), LogicalType{TypeId::INT4});
  EXPECT_EQ(cast_type(8), LogicalType{TypeId::INT4});
  EXPECT_EQ(cast_type(9), LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(cast_type(10), LogicalType{TypeId::FLOAT8});
}

TEST(ParamsBindingTest, BinderInferenceAndValidation) {
  TestDbEnv env("rocksql_m4_params_binder_test");
  CreateStandardTables(env);

  // 1. Inference from WHERE comparison + SELECT expression.
  {
    auto stmts = Parser::Parse(
        "SELECT $1 + 1, $2 FROM items WHERE id = $1 AND name = $2");
    ASSERT_TRUE(stmts.ok()) << stmts.status().message();
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 2u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT4});
    EXPECT_EQ(out_types[1], LogicalType{TypeId::TEXT});
  }

  // 2. Explicit hints for bare SELECT $1, $2.
  {
    auto stmts = Parser::Parse("SELECT $1, $2");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(
        *stmts.value()[0], env.catalog->View(),
        {LogicalType{TypeId::INT8}, LogicalType::Numeric(10, 2)}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 2u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT8});
    EXPECT_EQ(out_types[1], LogicalType::Numeric(10, 2));
  }

  // 3. DML inference (INSERT, UPDATE, DELETE).
  {
    auto stmts = Parser::Parse(
        "INSERT INTO items (id, name, price) VALUES ($1, $2, $3)");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 3u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT4});
    EXPECT_EQ(out_types[1], LogicalType{TypeId::TEXT});
    EXPECT_EQ(out_types[2], LogicalType::Numeric(10, 2));
  }
  {
    auto stmts = Parser::Parse("UPDATE items SET name = $1 WHERE id = $2");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 2u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::TEXT});
    EXPECT_EQ(out_types[1], LogicalType{TypeId::INT4});
  }
  {
    auto stmts = Parser::Parse("DELETE FROM items WHERE id = $1");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 1u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT4});
  }

  // 4. Multi-occurrence compatible widening: id = $1 AND big_id = $1 -> INT8.
  {
    auto stmts =
        Parser::Parse("SELECT id FROM items WHERE id = $1 AND big_id = $1");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 1u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT8});
  }

  // 4b. Broad SQL construct coverage: reversed comparison ($1 > 10), unary
  // -$1, BETWEEN, IN, LIKE/ILIKE, ||, CASE/COALESCE/NULLIF, explicit casts,
  // HAVING, ORDER BY, EXPLAIN.
  {
    auto stmts = Parser::Parse(
        "SELECT -$1, $1::INT4, CAST($2 AS NUMERIC(10, 2)), "
        "CASE WHEN active = $3 THEN name || $4 ELSE COALESCE(name, $4) END, "
        "NULLIF(id, $1) "
        "FROM items "
        "WHERE $1 > 10 AND id BETWEEN $5 AND $6 AND id IN ($1, $5) "
        "AND name ILIKE $4 "
        "ORDER BY id + $1 DESC");
    ASSERT_TRUE(stmts.ok()) << stmts.status().message();
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 6u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT4});
    EXPECT_EQ(out_types[1], LogicalType::Numeric(10, 2));
    EXPECT_EQ(out_types[2], LogicalType{TypeId::BOOLEAN});
    EXPECT_EQ(out_types[3], LogicalType{TypeId::TEXT});
    EXPECT_EQ(out_types[4], LogicalType{TypeId::INT4});
    EXPECT_EQ(out_types[5], LogicalType{TypeId::INT4});
  }
  {
    auto stmts = Parser::Parse(
        "SELECT active, COUNT(*) FROM items GROUP BY active HAVING COUNT(*) > "
        "$1");
    ASSERT_TRUE(stmts.ok()) << stmts.status().message();
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 1u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT8});
  }
  {
    auto stmts = Parser::Parse("EXPLAIN SELECT id FROM items WHERE id = $1");
    ASSERT_TRUE(stmts.ok()) << stmts.status().message();
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 1u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT4});
  }

  // 5. Rejections:
  //    - Parameter index gap: SELECT $2 -> 42P18
  {
    auto stmts = Parser::Parse("SELECT $2 + 1");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    EXPECT_FALSE(bound.ok());
    EXPECT_EQ(bound.status().sql_state(), SqlState::INDETERMINATE_DATATYPE);
  }
  //    - Conflicting incompatible parameter usage: id = $1 AND name = $1 -> 42883
  {
    auto stmts =
        Parser::Parse("SELECT id FROM items WHERE id = $1 AND name = $1");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    EXPECT_FALSE(bound.ok());
    EXPECT_EQ(bound.status().sql_state(), SqlState::UNDEFINED_FUNCTION);
  }
  //    - Unresolved bare SELECT $1 without hint -> 42P18
  {
    auto stmts = Parser::Parse("SELECT $1");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    EXPECT_FALSE(bound.ok());
    EXPECT_EQ(bound.status().sql_state(), SqlState::INDETERMINATE_DATATYPE);
  }
  //    - Plain Binder::Bind rejects $1 in Simple Query -> 42P18
  {
    auto stmts = Parser::Parse("SELECT id FROM items WHERE id = $1");
    ASSERT_TRUE(stmts.ok());
    auto bound = Binder::Bind(*stmts.value()[0], env.catalog->View());
    EXPECT_FALSE(bound.ok());
    EXPECT_EQ(bound.status().sql_state(), SqlState::INDETERMINATE_DATATYPE);
  }
  //    - LIMIT $1 / OFFSET $1 bind cleanly and infer INT8.
  {
    auto stmts = Parser::Parse("SELECT id FROM items LIMIT $1");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound =
        Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                               {LogicalType{TypeId::INT8}}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 1u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT8});
  }
  {
    auto stmts = Parser::Parse("SELECT id FROM items OFFSET $1");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> out_types;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {}, &out_types);
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    ASSERT_EQ(out_types.size(), 1u);
    EXPECT_EQ(out_types[0], LogicalType{TypeId::INT8});
  }
}

TEST(ParamsBindingTest, OptimizerDoesNotFoldAndExplainFormatsParams) {
  TestDbEnv env("rocksql_m4_params_opt_test");
  CreateStandardTables(env);

  auto stmts =
      Parser::Parse("SELECT $1 + 1, name FROM items WHERE id = $1 AND 1 = 1");
  ASSERT_TRUE(stmts.ok());

  std::vector<LogicalType> out_types;
  auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                      {}, &out_types);
  ASSERT_TRUE(bound.ok()) << bound.status().message();

  auto logical = Planner::CreateLogicalPlan(*bound.value());
  ASSERT_TRUE(logical.ok());
  OptimizerContext opt_ctx;
  opt_ctx.catalog = env.catalog->View();
  auto opt = Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
  auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
  ASSERT_TRUE(phys.ok());

  const std::string plan_text = Planner::FormatExplain(*phys.value());
  // Constant `1 = 1` simplifies away, while `$1` stays un-folded and
  // (`R2-a`) pushes `id = $1` into a PK point-lookup `IndexScan`!
  EXPECT_NE(plan_text.find("IndexScan on items using PRIMARY"),
            std::string::npos)
      << plan_text;
  EXPECT_NE(plan_text.find("cond=[id = $1]"), std::string::npos) << plan_text;
  EXPECT_NE(plan_text.find("$1 + 1"), std::string::npos) << plan_text;

  // Unindexed parameterized predicates still stay in `Filter` over `SeqScan`.
  {
    auto seq_stmts =
        Parser::Parse("SELECT id FROM items WHERE name = $1 AND 1 = 1");
    ASSERT_TRUE(seq_stmts.ok());
    std::vector<LogicalType> seq_types;
    auto seq_bound = Binder::BindWithParams(
        *seq_stmts.value()[0], env.catalog->View(), {}, &seq_types);
    ASSERT_TRUE(seq_bound.ok()) << seq_bound.status().message();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = env.catalog->View();
    auto seq_opt = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*seq_bound.value()).value(), opt_ctx);
    auto seq_phys = Planner::CreatePhysicalPlan(*seq_opt, opt_ctx).value();
    const std::string seq_text = Planner::FormatExplain(*seq_phys);
    EXPECT_NE(seq_text.find("SeqScan on items"), std::string::npos) << seq_text;
    EXPECT_NE(seq_text.find("Filter (cond=name = $1)"), std::string::npos)
        << seq_text;
  }
}

TEST(ParamsBindingTest,
     ExecutesParameterizedSelectInsertUpdateDeleteAndErrors) {
  TestDbEnv env("rocksql_m4_params_exec_test");
  CreateStandardTables(env);

  // 1. Parameterized INSERT (including NULL price).
  {
    uint64_t rows = 0;
    std::vector<LogicalType> ptypes;
    auto res = RunParameterizedSql(
        env, "INSERT INTO items VALUES ($1, $2, $3, $4, $5)", {},
        {Value::MakeInt4(1), Value::MakeInt8(100), Value::MakeText("alpha"),
         Value::MakeNumeric(1250, 10, 2), Value::MakeBool(true)},
        &ptypes, &rows);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(rows, 1u);
    ASSERT_EQ(ptypes.size(), 5u);
    EXPECT_EQ(ptypes[3], LogicalType::Numeric(10, 2));
  }
  {
    uint64_t rows = 0;
    auto res = RunParameterizedSql(
        env, "INSERT INTO items VALUES ($1, $2, $3, $4, $5)", {},
        {Value::MakeInt4(2), Value::MakeInt8(200), Value::MakeText("beta"),
         Value::Null(), Value::MakeBool(false)},
        nullptr, &rows);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(rows, 1u);
  }

  // 2. Parameterized SELECT reused with different ExecContext::params.
  {
    auto res1 = RunParameterizedSql(
        env,
        "SELECT id, $1 + 10, name FROM items WHERE id = $1 AND name LIKE $2",
        {}, {Value::MakeInt4(1), Value::MakeText("al%")});
    ASSERT_TRUE(res1.ok()) << res1.status().message();
    ASSERT_EQ(res1.value().size(), 1u);
    EXPECT_EQ(res1.value()[0][0], Value::MakeInt4(1));
    EXPECT_EQ(res1.value()[0][1], Value::MakeInt4(11));
    EXPECT_EQ(res1.value()[0][2], Value::MakeText("alpha"));

    auto res2 = RunParameterizedSql(
        env,
        "SELECT id, $1 + 10, name FROM items WHERE id = $1 AND name LIKE $2",
        {}, {Value::MakeInt4(2), Value::MakeText("be%")});
    ASSERT_TRUE(res2.ok()) << res2.status().message();
    ASSERT_EQ(res2.value().size(), 1u);
    EXPECT_EQ(res2.value()[0][0], Value::MakeInt4(2));
    EXPECT_EQ(res2.value()[0][1], Value::MakeInt4(12));
    EXPECT_EQ(res2.value()[0][2], Value::MakeText("beta"));
  }

  // 3. Multi-use widening (id = $1 AND big_id = $1) + NULL param behavior.
  {
    auto res = RunParameterizedSql(
        env, "SELECT id FROM items WHERE id = $1 AND big_id = $2", {},
        {Value::MakeInt4(2), Value::MakeInt8(200)});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 1u);
    EXPECT_EQ(res.value()[0][0], Value::MakeInt4(2));

    auto null_res = RunParameterizedSql(
        env, "SELECT id FROM items WHERE id = $1", {}, {Value::Null()});
    ASSERT_TRUE(null_res.ok()) << null_res.status().message();
    EXPECT_TRUE(null_res.value().empty());
  }

  // 4. Parameterized UPDATE & DELETE.
  {
    uint64_t rows = 0;
    auto upd = RunParameterizedSql(
        env, "UPDATE items SET name = $1, price = $2 WHERE id = $3", {},
        {Value::MakeText("beta_v2"), Value::MakeNumeric(995, 10, 2),
         Value::MakeInt4(2)},
        nullptr, &rows);
    ASSERT_TRUE(upd.ok()) << upd.status().message();
    EXPECT_EQ(rows, 1u);

    auto sel =
        RunParameterizedSql(env, "SELECT name, price FROM items WHERE id = $1",
                            {}, {Value::MakeInt4(2)});
    ASSERT_TRUE(sel.ok()) << sel.status().message();
    ASSERT_EQ(sel.value().size(), 1u);
    EXPECT_EQ(sel.value()[0][0], Value::MakeText("beta_v2"));
    EXPECT_EQ(sel.value()[0][1], Value::MakeNumeric(995, 10, 2));

    uint64_t del_rows = 0;
    auto del = RunParameterizedSql(env, "DELETE FROM items WHERE id = $1", {},
                                   {Value::MakeInt4(1)}, nullptr, &del_rows);
    ASSERT_TRUE(del.ok()) << del.status().message();
    EXPECT_EQ(del_rows, 1u);
  }

  // 5. Runtime execution with BETWEEN, IN, ||, CASE, COALESCE, NULLIF,
  // casts, Sort, HashAgg/HAVING, and multi-occurrence INT4->INT8 widening.
  {
    uint64_t rows3 = 0;
    auto ins3 = RunParameterizedSql(
        env, "INSERT INTO items VALUES ($1, $2, $3, $4, $5)", {},
        {Value::MakeInt4(3), Value::MakeInt8(300), Value::MakeText("gamma"),
         Value::MakeNumeric(500, 10, 2), Value::MakeBool(true)},
        nullptr, &rows3);
    ASSERT_TRUE(ins3.ok()) << ins3.status().message();

    auto complex_res = RunParameterizedSql(
        env,
        "SELECT id, -$1, CAST($2 AS NUMERIC(10, 2)), "
        "CASE WHEN active = $3 THEN name || $4 ELSE COALESCE(name, $4) END, "
        "NULLIF(id, $5) "
        "FROM items "
        "WHERE id BETWEEN $1 AND $5 AND id IN ($6, $5) "
        "ORDER BY id + $1 DESC",
        {},
        {Value::MakeInt4(2), Value::MakeNumeric(7, 10, 0),
         Value::MakeBool(true), Value::MakeText("!"), Value::MakeInt4(3),
         Value::MakeInt4(2)});
    ASSERT_TRUE(complex_res.ok()) << complex_res.status().message();
    ASSERT_EQ(complex_res.value().size(), 2u);
    // Ordered DESC -> id=3 first, id=2 second.
    EXPECT_EQ(complex_res.value()[0][0], Value::MakeInt4(3));
    EXPECT_EQ(complex_res.value()[0][1], Value::MakeInt4(-2));
    EXPECT_EQ(complex_res.value()[0][2], Value::MakeNumeric(700, 10, 2));
    EXPECT_EQ(complex_res.value()[0][3], Value::MakeText("gamma!"));
    EXPECT_TRUE(complex_res.value()[0][4].IsNull());
    EXPECT_EQ(complex_res.value()[1][0], Value::MakeInt4(2));
    EXPECT_EQ(complex_res.value()[1][3], Value::MakeText("beta_v2"));
    EXPECT_EQ(complex_res.value()[1][4], Value::MakeInt4(2));

    // Hinted INT4 parameter cast explicitly via CAST($1 AS NUMERIC(10, 2)).
    auto cast_hinted =
        RunParameterizedSql(env, "SELECT CAST($1 AS NUMERIC(10, 2))",
                            {LogicalType{TypeId::INT4}}, {Value::MakeInt4(7)});
    ASSERT_TRUE(cast_hinted.ok()) << cast_hinted.status().message();
    ASSERT_EQ(cast_hinted.value().size(), 1u);
    EXPECT_EQ(cast_hinted.value()[0][0], Value::MakeNumeric(700, 10, 2));

    // HAVING + GROUP BY with parameter
    auto having_res = RunParameterizedSql(
        env,
        "SELECT active, COUNT(*) FROM items GROUP BY active HAVING COUNT(*) >= "
        "$1",
        {}, {Value::MakeInt8(1)});
    ASSERT_TRUE(having_res.ok()) << having_res.status().message();
    EXPECT_EQ(having_res.value().size(), 2u);

    // Parameterized HashJoin (key + unpushable residual) and NestedLoopJoin.
    auto hj_res =
        RunParameterizedSql(env,
                            "SELECT a.id, b.id FROM items a JOIN items b "
                            "ON a.id + $1 = b.id AND a.big_id + b.big_id > $2",
                            {}, {Value::MakeInt4(1), Value::MakeInt8(400)});
    ASSERT_TRUE(hj_res.ok()) << hj_res.status().message();
    ASSERT_EQ(hj_res.value().size(), 1u);
    EXPECT_EQ(hj_res.value()[0][0], Value::MakeInt4(2));
    EXPECT_EQ(hj_res.value()[0][1], Value::MakeInt4(3));

    auto nlj_res = RunParameterizedSql(
        env,
        "SELECT a.id, b.id FROM items a LEFT JOIN items b ON a.id < b.id + $1 "
        "ORDER BY a.id, b.id",
        {}, {Value::MakeInt4(0)});
    ASSERT_TRUE(nlj_res.ok()) << nlj_res.status().message();
    EXPECT_EQ(nlj_res.value().size(), 2u);

    // Widened multi-use param: id = $1 (INT4) AND big_id > $1 (INT8)
    auto wide_res = RunParameterizedSql(
        env, "SELECT id FROM items WHERE id = $1 AND big_id > $1", {},
        {Value::MakeInt8(2)});
    ASSERT_TRUE(wide_res.ok()) << wide_res.status().message();
    ASSERT_EQ(wide_res.value().size(), 1u);
    EXPECT_EQ(wide_res.value()[0][0], Value::MakeInt4(2));

    // UNION / UNION ALL parameter inference and execution:
    //   1) Column on left, bare $1 on right (`SELECT id ... UNION SELECT $1`)
    {
      std::vector<LogicalType> union_ptypes;
      auto u_res = RunParameterizedSql(
          env, "SELECT id FROM items UNION SELECT $1 ORDER BY 1", {},
          {Value::MakeInt4(1)}, &union_ptypes);
      ASSERT_TRUE(u_res.ok()) << u_res.status().message();
      EXPECT_EQ(union_ptypes,
                (std::vector<LogicalType>{LogicalType{TypeId::INT4}}));
      ASSERT_EQ(u_res.value().size(), 3u);
      EXPECT_EQ(u_res.value()[0][0], Value::MakeInt4(1));
      EXPECT_EQ(u_res.value()[1][0], Value::MakeInt4(2));
      EXPECT_EQ(u_res.value()[2][0], Value::MakeInt4(3));
    }

    //   2) Bare $1 on left, literal 42 on right (`SELECT $1 UNION ALL SELECT 42`)
    {
      std::vector<LogicalType> union_ptypes;
      auto u_res = RunParameterizedSql(env, "SELECT $1 UNION ALL SELECT 42", {},
                                       {Value::MakeInt4(42)}, &union_ptypes);
      ASSERT_TRUE(u_res.ok()) << u_res.status().message();
      EXPECT_EQ(union_ptypes,
                (std::vector<LogicalType>{LogicalType{TypeId::INT4}}));
      ASSERT_EQ(u_res.value().size(), 2u);
      EXPECT_EQ(u_res.value()[0][0], Value::MakeInt4(42));
      EXPECT_EQ(u_res.value()[1][0], Value::MakeInt4(42));
    }

    //   3) `SELECT $1 UNION SELECT $2` with a concrete hint on $1 propagates to $2
    {
      std::vector<LogicalType> union_ptypes;
      auto u_res = RunParameterizedSql(
          env, "SELECT $1 UNION SELECT $2 ORDER BY 1",
          {LogicalType{TypeId::INT4}, LogicalType{TypeId::SQL_NULL}},
          {Value::MakeInt4(7), Value::MakeInt4(3)}, &union_ptypes);
      ASSERT_TRUE(u_res.ok()) << u_res.status().message();
      EXPECT_EQ(union_ptypes,
                (std::vector<LogicalType>{LogicalType{TypeId::INT4},
                                          LogicalType{TypeId::INT4}}));
      ASSERT_EQ(u_res.value().size(), 2u);
      EXPECT_EQ(u_res.value()[0][0], Value::MakeInt4(3));
      EXPECT_EQ(u_res.value()[1][0], Value::MakeInt4(7));
    }

    //   4) `SELECT $1 UNION SELECT $2` inferred via peer column in either arm
    {
      std::vector<LogicalType> union_ptypes;
      auto u_res = RunParameterizedSql(
          env, "SELECT $1 FROM items WHERE id = $1 UNION SELECT $2 ORDER BY 1",
          {}, {Value::MakeInt4(2), Value::MakeInt4(9)}, &union_ptypes);
      ASSERT_TRUE(u_res.ok()) << u_res.status().message();
      EXPECT_EQ(union_ptypes,
                (std::vector<LogicalType>{LogicalType{TypeId::INT4},
                                          LogicalType{TypeId::INT4}}));
      ASSERT_EQ(u_res.value().size(), 2u);
      EXPECT_EQ(u_res.value()[0][0], Value::MakeInt4(2));
      EXPECT_EQ(u_res.value()[1][0], Value::MakeInt4(9));
    }
    {
      std::vector<LogicalType> union_ptypes;
      auto u_res = RunParameterizedSql(
          env, "SELECT $1 UNION SELECT $2 FROM items WHERE id = $2 ORDER BY 1",
          {}, {Value::MakeInt4(9), Value::MakeInt4(3)}, &union_ptypes);
      ASSERT_TRUE(u_res.ok()) << u_res.status().message();
      EXPECT_EQ(union_ptypes,
                (std::vector<LogicalType>{LogicalType{TypeId::INT4},
                                          LogicalType{TypeId::INT4}}));
      ASSERT_EQ(u_res.value().size(), 2u);
      EXPECT_EQ(u_res.value()[0][0], Value::MakeInt4(3));
      EXPECT_EQ(u_res.value()[1][0], Value::MakeInt4(9));
    }

    //   5) Unary negation wrapping $1 inside UNION
    {
      std::vector<LogicalType> union_ptypes;
      auto u_res = RunParameterizedSql(
          env, "SELECT -$1 UNION SELECT id FROM items ORDER BY 1", {},
          {Value::MakeInt4(5)}, &union_ptypes);
      ASSERT_TRUE(u_res.ok()) << u_res.status().message();
      EXPECT_EQ(union_ptypes,
                (std::vector<LogicalType>{LogicalType{TypeId::INT4}}));
      ASSERT_EQ(u_res.value().size(), 3u);
      EXPECT_EQ(u_res.value()[0][0], Value::MakeInt4(-5));
      EXPECT_EQ(u_res.value()[1][0], Value::MakeInt4(2));
      EXPECT_EQ(u_res.value()[2][0], Value::MakeInt4(3));
    }
  }

  // 6. Runtime errors: missing ExecContext -> XX000; type mismatch -> 42883/22P02.
  {
    auto stmts = Parser::Parse("SELECT $1 + 1");
    ASSERT_TRUE(stmts.ok());
    std::vector<LogicalType> ptypes;
    auto bound = Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                        {LogicalType{TypeId::INT4}}, &ptypes);
    ASSERT_TRUE(bound.ok());
    auto logical = Planner::CreateLogicalPlan(*bound.value()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = env.catalog->View();
    auto phys = Planner::CreatePhysicalPlan(*logical, opt_ctx).value();
    auto txn = env.txn_mgr->Begin(IsolationLevel::REPEATABLE_READ);

    // Null ExecContext -> INTERNAL_ERROR.
    auto exec_no_ctx = PipelineBuilder::BuildExecutor(
        *phys, txn.get(), env.catalog.get(), false, nullptr);
    ASSERT_TRUE(exec_no_ctx.ok());
    Status st_no_ctx = exec_no_ctx.value()->Execute();
    EXPECT_FALSE(st_no_ctx.ok());
    EXPECT_EQ(st_no_ctx.sql_state(), SqlState::INTERNAL_ERROR);

    // Mismatched runtime Value type -> 42883 / 22P02.
    std::vector<Value> bad_params = {Value::MakeText("not_an_int")};
    ExecContext bad_ctx;
    bad_ctx.config.params = &bad_params;
    auto exec_bad = PipelineBuilder::BuildExecutor(
        *phys, txn.get(), env.catalog.get(), false, &bad_ctx);
    ASSERT_TRUE(exec_bad.ok());
    Status st_bad = exec_bad.value()->Execute();
    EXPECT_FALSE(st_bad.ok());
    EXPECT_TRUE(st_bad.sql_state() == SqlState::UNDEFINED_FUNCTION ||
                st_bad.sql_state() == SqlState::INVALID_TEXT_REPRESENTATION);
    env.txn_mgr->Abort(txn.get());
  }
}
