// Unit and end-to-end SQL expression tests for scalar functions, casts, and operators:
//   - NUMERIC / DECIMAL[(p[,s])], DATE, TIMESTAMP parsing & TIMESTAMPTZ rejection
//   - Exact checked NUMERIC(p, s) arithmetic (+, -, *, /, %), overflow & div-zero
//   - DATE/TIMESTAMP comparisons and DATE +/- INT4, DATE - DATE arithmetic
//   - LIKE / NOT LIKE / ILIKE / NOT ILIKE with %, _, \ escapes and UTF-8 '_'
//   - Searched & simple CASE WHEN with per-row short-circuiting
//   - COALESCE short-circuiting, NULLIF desugaring, || concatenation
//   - IS [NOT] DISTINCT FROM (NULL-safe + PG float total equality)
//   - Scalar built-ins: ABS, LOWER, UPPER, LENGTH / CHAR_LENGTH / CHARACTER_LENGTH
//   - Planner constant folding, column pruning, and EXPLAIN formatting

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "optimizer/planner.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

}  // namespace

TEST(ExpressionsTest,
     NumericExactArithmeticCaseCoalesceLikeDistinctAndBuiltins) {
  auto tmp = FreshTestDir("rocksql_m3_expr_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE prod (id INT PRIMARY KEY, price NUMERIC(10,2), "
                 "name TEXT, d DATE)")
          .ok());
  ASSERT_TRUE(s->Execute("INSERT INTO prod VALUES "
                         "(1, '0.10', 'Apple Pie', '2026-01-15'), "
                         "(2, '0.20', NULL, '2026-02-28'), "
                         "(3, '10.50', 'apricot_jam', '2026-03-01')")
                  .ok());

  // Exact NUMERIC(10,2) addition: 0.10 + 0.20 = 0.30 (no binary float drift)
  auto r1_res =
      s->Execute("SELECT (0.10::NUMERIC(10,2) + 0.20::NUMERIC(10,2))::TEXT");
  ASSERT_TRUE(r1_res.ok()) << r1_res.status().message();
  auto r1 = r1_res.value()[0];
  EXPECT_EQ(r1.rows[0][0].GetText(), "0.30");

  // CASE WHEN, COALESCE, NULLIF, ||, LOWER/UPPER/LENGTH, ABS, LIKE/ILIKE, IS NOT DISTINCT FROM
  auto r2_res = s->Execute(
      "SELECT id, "
      "  CASE WHEN price > 1.00::NUMERIC(10,2) THEN 'high' ELSE 'low' END, "
      "  COALESCE(name, 'unknown'), "
      "  LOWER(COALESCE(name, 'NONE')) || '!' "
      "FROM prod "
      "WHERE name ILIKE 'ap%' OR name IS NOT DISTINCT FROM NULL");
  ASSERT_TRUE(r2_res.ok()) << r2_res.status().message();
  auto r2 = r2_res.value()[0];
  ASSERT_EQ(r2.rows.size(), 3u);
  EXPECT_EQ(r2.rows[0][1].GetText(), "low");
  EXPECT_EQ(r2.rows[1][2].GetText(), "unknown");
  EXPECT_EQ(r2.rows[2][3].GetText(), "apricot_jam!");

  auto r3_res = s->Execute(
      "SELECT ABS(-7), LENGTH('hello'), NULLIF(5, 5), NULLIF(5, 6), "
      "'2026-03-01'::DATE - '2026-02-28'::DATE");
  ASSERT_TRUE(r3_res.ok()) << r3_res.status().message();
  auto r3 = r3_res.value()[0];
  EXPECT_EQ(r3.rows[0][0].GetInt4(), 7);
  EXPECT_EQ(r3.rows[0][1].GetInt4(), 5);
  EXPECT_TRUE(r3.rows[0][2].IsNull());
  EXPECT_EQ(r3.rows[0][3].GetInt4(), 5);
  EXPECT_EQ(r3.rows[0][4].GetInt4(), 1);

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(ExpressionsTest, ParserTypeNamesAndNewExpressionNodes) {
  auto parsed = Parser::Parse(
      "CREATE TABLE t ("
      "  a NUMERIC,"
      "  b NUMERIC(10),"
      "  c DECIMAL(12, 4),"
      "  d DATE,"
      "  e TIMESTAMP"
      ");"
      "SELECT a::NUMERIC(8, 2), b::DECIMAL, "
      "  CASE c WHEN 1 THEN 'one' ELSE 'other' END, "
      "  COALESCE(NULL, 'fallback'), "
      "  NULLIF(a, b), "
      "  'x' || 'y', "
      "  'abc' LIKE 'a%', 'abc' NOT LIKE 'z%', "
      "  'Abc' ILIKE 'a%', 'Abc' NOT ILIKE 'z%', "
      "  a IS DISTINCT FROM b, a IS NOT DISTINCT FROM NULL, "
      "  ABS(-5), pg_catalog.lower('HI'), UPPER('hi'), "
      "  LENGTH('abc'), CHAR_LENGTH('abcd'), CHARACTER_LENGTH('abcde') "
      "FROM t;");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  ASSERT_EQ(parsed.value().size(), 2u);

  auto* create = static_cast<ast::CreateTableStmt*>(parsed.value()[0].get());
  ASSERT_EQ(create->columns.size(), 5u);
  EXPECT_EQ(create->columns[0].type, LogicalType::Numeric(18, 6));
  EXPECT_EQ(create->columns[1].type, LogicalType::Numeric(10, 0));
  EXPECT_EQ(create->columns[2].type, LogicalType::Numeric(12, 4));
  EXPECT_EQ(create->columns[3].type, LogicalType{TypeId::DATE});
  EXPECT_EQ(create->columns[4].type, LogicalType{TypeId::TIMESTAMP});

  auto* sel = static_cast<ast::SelectStmt*>(parsed.value()[1].get());
  ASSERT_EQ(sel->targets.size(), 18u);
  EXPECT_EQ(sel->targets[2].expr->kind, ast::ExprKind::CASE);
  EXPECT_EQ(sel->targets[3].expr->kind, ast::ExprKind::COALESCE);
  EXPECT_EQ(sel->targets[4].expr->kind, ast::ExprKind::FUNC_CALL);
  EXPECT_EQ(sel->targets[5].expr->kind, ast::ExprKind::BINARY_OP);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[5].expr.get())->op,
            ast::BinaryOp::CONCAT);
  EXPECT_EQ(sel->targets[6].expr->kind, ast::ExprKind::BINARY_OP);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[6].expr.get())->op,
            ast::BinaryOp::LIKE);
  EXPECT_EQ(sel->targets[7].expr->kind, ast::ExprKind::BOOL_OP);
  EXPECT_EQ(static_cast<ast::BoolOpExpr*>(sel->targets[7].expr.get())->op,
            ast::BoolOp::NOT);
  EXPECT_EQ(sel->targets[8].expr->kind, ast::ExprKind::BINARY_OP);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[8].expr.get())->op,
            ast::BinaryOp::ILIKE);
  EXPECT_EQ(sel->targets[9].expr->kind, ast::ExprKind::BOOL_OP);
  EXPECT_EQ(static_cast<ast::BoolOpExpr*>(sel->targets[9].expr.get())->op,
            ast::BoolOp::NOT);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[10].expr.get())->op,
            ast::BinaryOp::IS_DISTINCT_FROM);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[11].expr.get())->op,
            ast::BinaryOp::IS_NOT_DISTINCT_FROM);

  // Unsupported types (INET/CIDR) -> 0A000
  const char* unsup[] = {
      "CREATE TABLE bad (ip INET)",
      "CREATE TABLE bad (net CIDR)",
      "SELECT 'a'::INET",
  };
  for (const char* sql : unsup) {
    auto r = Parser::Parse(sql);
    EXPECT_FALSE(r.ok()) << sql;
    EXPECT_EQ(r.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql << " -> " << r.status().message();
  }

  // Unknown function names are validated in Binder (not Parser) -> 42883
  {
    auto tmp = FreshTestDir("rocksql_m3_unknown_fn_bind");
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();
    auto parsed = Parser::Parse("SELECT STDDEV(1)");
    ASSERT_TRUE(parsed.ok());
    ASSERT_EQ(parsed.value().size(), 1u);
    auto bound = Binder::Bind(*parsed.value()[0], CatalogView(cat.get()));
    EXPECT_FALSE(bound.ok());
    EXPECT_EQ(bound.status().sql_state(), SqlState::UNDEFINED_FUNCTION);

    // Non-aggregate ORDER BY parses cleanly and is rejected in Binder -> 42809
    auto ord_parsed = Parser::Parse("SELECT ABS(1 ORDER BY 1)");
    ASSERT_TRUE(ord_parsed.ok());
    ASSERT_EQ(ord_parsed.value().size(), 1u);
    auto ord_bound =
        Binder::Bind(*ord_parsed.value()[0], CatalogView(cat.get()));
    EXPECT_FALSE(ord_bound.ok());
    EXPECT_EQ(ord_bound.status().sql_state(), SqlState::WRONG_OBJECT_TYPE);
    cat.reset();
    eng.reset();
    std::filesystem::remove_all(tmp);
  }

  // Invalid NUMERIC precision/scale -> 22003
  const char* bad_num_specs[] = {
      "CREATE TABLE bad (n NUMERIC(0))",
      "CREATE TABLE bad (n NUMERIC(39))",
      "CREATE TABLE bad (n NUMERIC(10, 11))",
      "CREATE TABLE bad (n NUMERIC(-1))",
      "CREATE TABLE bad (n NUMERIC(10, -2))",
  };
  for (const char* sql : bad_num_specs) {
    auto r = Parser::Parse(sql);
    EXPECT_FALSE(r.ok()) << sql;
    EXPECT_EQ(r.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE)
        << sql << " -> " << r.status().message();
  }
}

TEST(ExpressionsTest, NumericArithmeticPrecisionOverflowAndDateOps) {
  auto tmp = FreshTestDir("rocksql_m3_num_date_ops");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE nums (id INT PRIMARY KEY, "
                 "a NUMERIC(10,2), b NUMERIC(8,4), d DATE, ts TIMESTAMP)")
          .ok());
  ASSERT_TRUE(
      s->Execute("INSERT INTO nums VALUES "
                 "(1, '10.50', '2.5000', '2026-02-28', '2026-02-28 12:30:00'), "
                 "(2, '-3.25', '0.0000', '2024-02-29', '2024-02-29 00:00:00'), "
                 "(3, NULL, '1.2500', '2026-03-01', '2026-03-01 06:00:00')")
          .ok());

  // +, -, *, /, % on NUMERIC (aligned scales and exact multiplication/division)
  auto r_arith = s->Execute(
      "SELECT id, "
      "  (a + b)::TEXT, "
      "  (a - b)::TEXT, "
      "  (a * b)::TEXT, "
      "  (a / '3.00'::NUMERIC(4,2))::TEXT, "
      "  (a % '4.00'::NUMERIC(4,2))::TEXT "
      "FROM nums WHERE id = 1");
  ASSERT_TRUE(r_arith.ok()) << r_arith.status().message();
  const auto& row0 = r_arith.value()[0].rows[0];
  EXPECT_EQ(row0[1].GetText(), "13.0000");
  EXPECT_EQ(row0[2].GetText(), "8.0000");
  EXPECT_EQ(row0[3].GetText(), "26.250000");
  EXPECT_EQ(row0[4].GetText(), "3.500000");
  EXPECT_EQ(row0[5].GetText(), "2.50");

  // Mixed INT4 + NUMERIC and NUMERIC(38, 0) max precision arithmetic
  auto r_mix = s->Execute(
      "SELECT (2 * '1.25'::NUMERIC(10,2))::TEXT, "
      "  ('99999999999999999999999999999999999999'::NUMERIC(38,0) - "
      "   '1'::NUMERIC(38,0))::TEXT, "
      "  (10.00::NUMERIC(10,2) / NULL)::TEXT, "
      "  ('0.00000000000000000000000010'::NUMERIC(38,26) * "
      "   '2.00000000000000000000000000'::NUMERIC(38,26))::TEXT");
  ASSERT_TRUE(r_mix.ok()) << r_mix.status().message();
  EXPECT_EQ(r_mix.value()[0].rows[0][0].GetText(), "2.50");
  EXPECT_EQ(r_mix.value()[0].rows[0][1].GetText(),
            "99999999999999999999999999999999999998");
  EXPECT_TRUE(r_mix.value()[0].rows[0][2].IsNull());
  EXPECT_EQ(r_mix.value()[0].rows[0][3].GetText(),
            "0.00000000000000000000000020000000000000");

  // Division by zero -> 22012
  auto div0 = s->Execute("SELECT a / b FROM nums WHERE id = 2");
  EXPECT_FALSE(div0.ok());
  EXPECT_EQ(div0.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  auto mod0 = s->Execute("SELECT a % b FROM nums WHERE id = 2");
  EXPECT_FALSE(mod0.ok());
  EXPECT_EQ(mod0.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  // Precision overflow on + and * -> 22003
  auto add_ov =
      s->Execute("SELECT '99.99'::NUMERIC(4,2) + '0.01'::NUMERIC(4,2)");
  EXPECT_FALSE(add_ov.ok());
  EXPECT_EQ(add_ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto big_add_ov = s->Execute(
      "SELECT '90000000000000000000000000000000000000'::NUMERIC(38,0) + "
      "       '90000000000000000000000000000000000000'::NUMERIC(38,0)");
  EXPECT_FALSE(big_add_ov.ok());
  EXPECT_EQ(big_add_ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto mul_ov = s->Execute(
      "SELECT '100000000000000000000'::NUMERIC(21,0) * "
      "       '100000000000000000000'::NUMERIC(21,0)");
  EXPECT_FALSE(mul_ov.ok());
  EXPECT_EQ(mul_ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // Regression: q == 2^128 - 1 in 256-bit -> 128-bit multiplication rounding
  // must fail with 22003 rather than wrapping UInt128 to 0, and rounding
  // 10^p - 1 -> 10^p must also fail with 22003.
  auto mul_wrap_ov = s->Execute(
      "SELECT '3.6'::NUMERIC(38,1) * "
      "       '0.94522879700260684295381835397713392071'::NUMERIC(38,38)");
  EXPECT_FALSE(mul_wrap_ov.ok());
  EXPECT_EQ(mul_wrap_ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto mul_round_ov = s->Execute(
      "SELECT '0.99999999999999999999'::NUMERIC(20,20) * "
      "       '1.00000000000000000001'::NUMERIC(21,20)");
  EXPECT_FALSE(mul_round_ov.ok());
  EXPECT_EQ(mul_round_ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // DATE +/- INT4, INT4 + DATE, DATE - DATE, and DATE/TIMESTAMP comparisons
  auto r_date = s->Execute(
      "SELECT id, (d + 1)::TEXT, (2 + d)::TEXT, (d - 1)::TEXT, "
      "  d - '2026-02-27'::DATE "
      "FROM nums WHERE d >= '2026-02-28' AND ts > '2024-12-31 23:59:59'");
  ASSERT_TRUE(r_date.ok()) << r_date.status().message();
  ASSERT_EQ(r_date.value()[0].rows.size(), 2u);
  EXPECT_EQ(r_date.value()[0].rows[0][0].GetInt4(), 1);
  EXPECT_EQ(r_date.value()[0].rows[0][1].GetText(), "2026-03-01");
  EXPECT_EQ(r_date.value()[0].rows[0][2].GetText(), "2026-03-02");
  EXPECT_EQ(r_date.value()[0].rows[0][3].GetText(), "2026-02-27");
  EXPECT_EQ(r_date.value()[0].rows[0][4].GetInt4(), 1);

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(ExpressionsTest, CaseShortCircuitCoalesceNullifLikeDistinctAndBuiltins) {
  auto tmp = FreshTestDir("rocksql_m3_expr_edge_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE rows_t (id INT PRIMARY KEY, x INT, s TEXT, f FLOAT8)")
          .ok());
  ASSERT_TRUE(s->Execute("INSERT INTO rows_t VALUES "
                         "(1, 0, '100% real_deal\\ok', -0.0), "
                         "(2, 5, 'Café 🚀', 'NaN'), "
                         "(3, NULL, NULL, 'NaN'), "
                         "(4, 2, 'aaaaaaaaaaaaaaaaaaaaaaaaab', 0.0)")
                  .ok());

  // CASE WHEN short-circuiting: x = 0 and x IS NULL MUST NOT divide by 0!
  auto r_sc = s->Execute(
      "SELECT id, "
      "  CASE WHEN x IS NULL THEN -1 WHEN x = 0 THEN 0 ELSE 10 / x END, "
      "  CASE x WHEN 0 THEN 'zero' WHEN 5 THEN 'five' END, "
      "  COALESCE(x, 1 / 1, 1 / 0) "
      "FROM rows_t");
  ASSERT_TRUE(r_sc.ok()) << r_sc.status().message();
  const auto& sc_rows = r_sc.value()[0].rows;
  ASSERT_EQ(sc_rows.size(), 4u);
  EXPECT_EQ(sc_rows[0][1].GetInt4(), 0);
  EXPECT_EQ(sc_rows[0][2].GetText(), "zero");
  EXPECT_EQ(sc_rows[0][3].GetInt4(), 0);

  EXPECT_EQ(sc_rows[1][1].GetInt4(), 2);
  EXPECT_EQ(sc_rows[1][2].GetText(), "five");
  EXPECT_EQ(sc_rows[1][3].GetInt4(), 5);

  EXPECT_EQ(sc_rows[2][1].GetInt4(), -1);
  EXPECT_TRUE(sc_rows[2][2].IsNull());
  EXPECT_EQ(sc_rows[2][3].GetInt4(), 1);

  EXPECT_EQ(sc_rows[3][1].GetInt4(), 5);
  EXPECT_TRUE(sc_rows[3][2].IsNull());
  EXPECT_EQ(sc_rows[3][3].GetInt4(), 2);

  // LIKE / NOT LIKE / ILIKE / NOT ILIKE: escapes, UTF-8 '_', linear wildcard stress
  auto r_like = s->Execute(
      "SELECT "
      "  s LIKE '100\\% real\\_deal\\\\ok', "
      "  s NOT LIKE '100\\% real\\_deal\\\\ok', "
      "  s ILIKE '100\\% REAL\\_DEAL\\\\OK', "
      "  s NOT ILIKE 'nope%', "
      "  'é' LIKE '_', "
      "  'ab' LIKE '_', "
      "  'a' LIKE NULL, "
      "  NULL NOT LIKE 'a%' "
      "FROM rows_t WHERE id = 1");
  ASSERT_TRUE(r_like.ok()) << r_like.status().message();
  const auto& lk = r_like.value()[0].rows[0];
  EXPECT_TRUE(lk[0].GetBool());
  EXPECT_FALSE(lk[1].GetBool());
  EXPECT_TRUE(lk[2].GetBool());
  EXPECT_TRUE(lk[3].GetBool());
  EXPECT_TRUE(lk[4].GetBool());
  EXPECT_FALSE(lk[5].GetBool());
  EXPECT_TRUE(lk[6].IsNull());
  EXPECT_TRUE(lk[7].IsNull());

  // Pathological multi-% pattern completes instantaneously (linear-time matcher)
  auto r_stress = s->Execute(
      "SELECT id FROM rows_t WHERE s LIKE 'a%a%a%a%a%a%a%a%a%a%a%a%c'");
  ASSERT_TRUE(r_stress.ok()) << r_stress.status().message();
  EXPECT_TRUE(r_stress.value()[0].rows.empty());

  // IS [NOT] DISTINCT FROM: NULL-safe + PG float equality (-0.0 == +0.0, NaN == NaN)
  auto r_dist = s->Execute(
      "SELECT "
      "  NULL IS DISTINCT FROM NULL, "
      "  NULL IS NOT DISTINCT FROM NULL, "
      "  NULL IS DISTINCT FROM 1, "
      "  NULL IS NOT DISTINCT FROM 1, "
      "  (-0.0::FLOAT8) IS NOT DISTINCT FROM (0.0::FLOAT8), "
      "  ('NaN'::FLOAT8) IS NOT DISTINCT FROM ('NaN'::FLOAT8), "
      "  ('NaN'::FLOAT8) IS DISTINCT FROM (1.0::FLOAT8)");
  ASSERT_TRUE(r_dist.ok()) << r_dist.status().message();
  const auto& dr = r_dist.value()[0].rows[0];
  EXPECT_FALSE(dr[0].GetBool());
  EXPECT_TRUE(dr[1].GetBool());
  EXPECT_TRUE(dr[2].GetBool());
  EXPECT_FALSE(dr[3].GetBool());
  EXPECT_TRUE(dr[4].GetBool());
  EXPECT_TRUE(dr[5].GetBool());
  EXPECT_TRUE(dr[6].GetBool());

  // Built-ins: UTF-8 LENGTH, UPPER, LOWER, ABS across types, NULLIF, CONCAT
  auto r_fn = s->Execute(
      "SELECT LENGTH(s), CHAR_LENGTH('café'), CHARACTER_LENGTH('🚀'), "
      "  UPPER('aBc'), LOWER('XyZ'), "
      "  ABS(-42), ABS(-9000000000), ABS(-3.5::FLOAT8), "
      "ABS(-1.25::NUMERIC(6,2)), "
      "  COALESCE(NULL, NULL), NULLIF(NULL, 5), 'hi' || NULL "
      "FROM rows_t WHERE id = 2");
  ASSERT_TRUE(r_fn.ok()) << r_fn.status().message();
  const auto& fn = r_fn.value()[0].rows[0];
  EXPECT_EQ(fn[0].GetInt4(), 6);  // "Café 🚀" -> 6 UTF-8 code points
  EXPECT_EQ(fn[1].GetInt4(), 4);
  EXPECT_EQ(fn[2].GetInt4(), 1);
  EXPECT_EQ(fn[3].GetText(), "ABC");
  EXPECT_EQ(fn[4].GetText(), "xyz");
  EXPECT_EQ(fn[5].GetInt4(), 42);
  EXPECT_EQ(fn[6].GetInt8(), 9000000000LL);
  EXPECT_DOUBLE_EQ(fn[7].GetFloat8(), 3.5);
  EXPECT_EQ(fn[8].ToPgText(), "1.25");
  EXPECT_TRUE(fn[9].IsNull());
  EXPECT_TRUE(fn[10].IsNull());
  EXPECT_TRUE(fn[11].IsNull());

  // ABS(INT32_MIN) -> 22003 (and planner folding leaves it unfolded!)
  auto abs_ov = s->Execute("SELECT ABS((-2147483648)::INT4)");
  EXPECT_FALSE(abs_ov.ok());
  EXPECT_EQ(abs_ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // Constant folding of safe CASE WHEN untaken branch has runtime error
  auto safe_case = s->Execute("SELECT CASE WHEN 1 = 1 THEN 42 ELSE 1 / 0 END");
  ASSERT_TRUE(safe_case.ok()) << safe_case.status().message();
  EXPECT_EQ(safe_case.value()[0].rows[0][0].GetInt4(), 42);

  // Semantic type mismatches -> 42883 (UNDEFINED_FUNCTION)
  const char* bad_semantics[] = {
      "SELECT 1 || 2",
      "SELECT 'a' || 1",
      "SELECT 123 LIKE '1%'",
      "SELECT ABS('abc')",
      "SELECT ABS()",
      "SELECT LOWER(123)",
      "SELECT LENGTH(123)",
      "SELECT NULLIF(1, s) FROM rows_t",
      "SELECT CASE WHEN 123 THEN 1 ELSE 0 END",
      "SELECT CASE WHEN x = 1 THEN 1 ELSE s END FROM rows_t",
      "SELECT COALESCE(x, s) FROM rows_t",
  };
  for (const char* sql : bad_semantics) {
    auto r = s->Execute(sql);
    EXPECT_FALSE(r.ok()) << sql;
    EXPECT_EQ(r.status().sql_state(), SqlState::UNDEFINED_FUNCTION)
        << sql << " -> " << r.status().message();
  }

  // EXPLAIN formatting & CloneExpr via BETWEEN/IN over new expressions
  auto r_explain = s->Execute(
      "EXPLAIN SELECT COALESCE(s, 'none') || '!', ABS(x), "
      "  CASE WHEN x > 0 THEN 'pos' ELSE 'nonpos' END "
      "FROM rows_t "
      "WHERE s ILIKE 'a%' AND x IS NOT DISTINCT FROM 2 "
      "  AND COALESCE(x, 0) BETWEEN 1 AND 10");
  ASSERT_TRUE(r_explain.ok()) << r_explain.status().message();
  std::string plan_joined;
  for (const auto& r : r_explain.value()[0].rows) {
    plan_joined += r[0].GetText() + "\n";
  }
  EXPECT_NE(plan_joined.find("COALESCE"), std::string::npos) << plan_joined;
  EXPECT_NE(plan_joined.find("ABS"), std::string::npos) << plan_joined;
  EXPECT_NE(plan_joined.find("CASE WHEN"), std::string::npos) << plan_joined;
  EXPECT_NE(plan_joined.find("ILIKE"), std::string::npos) << plan_joined;
  EXPECT_NE(plan_joined.find("IS NOT DISTINCT FROM"), std::string::npos)
      << plan_joined;

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(ExpressionsTest, PlannerConstantFoldingAndColumnPruningOverM3Exprs) {
  auto tmp = FreshTestDir("rocksql_m3_fold_prune_test");
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

  CreateTableRequest req;
  req.table_name = "items";
  req.columns = {
      {0, "unused", {TypeId::INT4}, false},
      {1, "tag", {TypeId::TEXT}, true},
      {2, "val", {TypeId::INT4}, true},
      {3, "price", LogicalType::Numeric(10, 2), true},
  };
  req.pk_column_names = {"unused"};
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), eng.get(), req).ok());

  // 1. Constant folding of expressions, leaving overflow unfolded for runtime.
  {
    auto parsed = Parser::Parse(
                      "SELECT 0.10::NUMERIC(10,2) + 0.20::NUMERIC(10,2), "
                      "  CASE WHEN 1 = 1 THEN 42 ELSE 1 / 0 END, "
                      "  NULLIF(5, 5), "
                      "  COALESCE(NULL, 'ok'), "
                      "  'abc' LIKE 'a%', "
                      "  NULL IS NOT DISTINCT FROM NULL, "
                      "  ABS(-7), "
                      "  99.99::NUMERIC(4,2) + 0.01::NUMERIC(4,2), "
                      "  ABS((-2147483648)::INT4)")
                      .value();
    auto bound = Binder::Bind(*parsed[0], cat->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto physical =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();

    ASSERT_EQ(physical->kind, PhysicalPlanKind::PROJECTION);
    const auto& proj = static_cast<const PhysicalProjectionNode&>(*physical);
    ASSERT_EQ(proj.expressions.size(), 9u);
    for (size_t i = 0; i < 7; ++i) {
      EXPECT_EQ(proj.expressions[i]->kind, PhysicalExprKind::CONSTANT) << i;
    }
    EXPECT_EQ(static_cast<const PhysicalConstantExpr&>(*proj.expressions[0])
                  .value.ToPgText(),
              "0.30");
    EXPECT_EQ(static_cast<const PhysicalConstantExpr&>(*proj.expressions[1])
                  .value.GetInt4(),
              42);
    EXPECT_TRUE(static_cast<const PhysicalConstantExpr&>(*proj.expressions[2])
                    .value.IsNull());
    EXPECT_EQ(static_cast<const PhysicalConstantExpr&>(*proj.expressions[3])
                  .value.GetText(),
              "ok");
    EXPECT_TRUE(static_cast<const PhysicalConstantExpr&>(*proj.expressions[4])
                    .value.GetBool());
    EXPECT_TRUE(static_cast<const PhysicalConstantExpr&>(*proj.expressions[5])
                    .value.GetBool());
    EXPECT_EQ(static_cast<const PhysicalConstantExpr&>(*proj.expressions[6])
                  .value.GetInt4(),
              7);

    // Overflowing expressions remain unfolded so execution reports 22003.
    EXPECT_EQ(proj.expressions[7]->kind, PhysicalExprKind::BINARY);
    EXPECT_EQ(proj.expressions[8]->kind, PhysicalExprKind::SCALAR_FUNC);
  }

  // 2. Column pruning & col_idx remapping inside CASE, COALESCE, SCALAR_FUNC, LIKE.
  {
    auto parsed = Parser::Parse(
                      "SELECT CASE WHEN val > 0 THEN LOWER(COALESCE(tag, 'x')) "
                      "ELSE 'y' END "
                      "FROM items WHERE tag ILIKE 'k%'")
                      .value();
    auto bound = Binder::Bind(*parsed[0], cat->View()).value();
    auto logical = Planner::CreateLogicalPlan(*bound).value();
    logical =
        Planner::OptimizeLogicalPlan(std::move(logical), OptimizerContext{});
    auto physical =
        Planner::CreatePhysicalPlan(*logical, OptimizerContext{}).value();

    ASSERT_EQ(physical->kind, PhysicalPlanKind::PROJECTION);
    const auto* filter =
        static_cast<const PhysicalFilterNode*>(physical->children[0].get());
    const auto* scan =
        static_cast<const PhysicalSeqScanNode*>(filter->children[0].get());
    EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{1u, 2u}));
    ASSERT_EQ(scan->schema.size(), 2u);
    EXPECT_EQ(scan->schema[0].name, "tag");
    EXPECT_EQ(scan->schema[1].name, "val");
  }

  cat.reset();
  eng.reset();
  std::filesystem::remove_all(tmp);
}
