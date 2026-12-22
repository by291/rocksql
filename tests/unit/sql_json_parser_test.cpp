// =============================================================================
// tests/unit/sql_json_parser_test.cpp — PG 17/18 SQL/JSON Parser & Deparser Tests
// =============================================================================
//
// Verifies PostgreSQL 17/18 SQL/JSON AST parsing, semantic/syntax rejections,
// and lossless `ast::FormatExpr` -> `Parser::ParseExpr` round-trips for:
//   - `JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`
//   - `JSON_OBJECT`, `JSON_ARRAY` (value & subquery), `JSON(...)`,
//     `JSON_SCALAR`, `JSON_SERIALIZE`
//   - `IS [NOT] JSON [VALUE|OBJECT|ARRAY|SCALAR] [WITH UNIQUE KEYS]`
//   - `JSON_OBJECTAGG`, `JSON_ARRAYAGG`, and general aggregate `ORDER BY`
// =============================================================================

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"

namespace rocksql {
namespace {

TEST(SqlJsonParserTest, ParsesAndDeparsesAllSqlJsonExpressionsLosslessly) {
  const std::vector<std::string_view> roundtrip_exprs = {
      // Query functions (`JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY`)
      "JSON_EXISTS(doc, '$.a')",
      "JSON_EXISTS(doc, '$.a ? (@ == $v)' PASSING 42 AS v TRUE ON ERROR)",
      "JSON_EXISTS(doc, '$.a' UNKNOWN ON ERROR)",
      "JSON_EXISTS(doc, '$.a' ERROR ON ERROR)",
      "JSON_VALUE(doc, '$.email')",
      "JSON_VALUE(doc, '$.price' RETURNING numeric(10, 2) DEFAULT 0 ON EMPTY "
      "ERROR ON ERROR)",
      "JSON_VALUE(doc FORMAT JSON, '$.x' PASSING 'a' AS k, 1 AS n RETURNING "
      "int4 NULL ON EMPTY DEFAULT -1 ON ERROR)",
      "JSON_QUERY(doc, '$.items')",
      "JSON_QUERY(doc, '$.items[*]' RETURNING jsonb WITH UNCONDITIONAL WRAPPER "
      "EMPTY ARRAY ON EMPTY EMPTY OBJECT ON ERROR)",
      "JSON_QUERY(doc, '$.items[*]' RETURNING text WITH CONDITIONAL WRAPPER "
      "DEFAULT '[]' ON EMPTY NULL ON ERROR)",
      "JSON_QUERY(doc, '$.name' RETURNING text WITHOUT WRAPPER OMIT QUOTES)",
      "JSON_QUERY(doc, '$.name' RETURNING bytea KEEP QUOTES)",

      // Constructors
      "JSON_OBJECT()",
      "JSON_OBJECT('a': 1, 'b': 'x' ABSENT ON NULL WITH UNIQUE KEYS RETURNING "
      "jsonb)",
      "JSON_OBJECT('a' VALUE '{\"k\":1}' FORMAT JSON NULL ON NULL WITHOUT "
      "UNIQUE KEYS RETURNING text)",
      "JSON_ARRAY()",
      "JSON_ARRAY(1, NULL, '{\"x\":2}' FORMAT JSON NULL ON NULL RETURNING "
      "jsonb)",
      "JSON_ARRAY(1, 2 ABSENT ON NULL RETURNING bytea)",
      "JSON('{\"a\": 1}' WITH UNIQUE KEYS)",
      "JSON(raw_col FORMAT JSON WITHOUT UNIQUE KEYS)",
      "JSON_SCALAR(42)",
      "JSON_SERIALIZE(doc RETURNING text)",
      "JSON_SERIALIZE(doc FORMAT JSON RETURNING bytea)",

      // `IS [NOT] JSON` canonical deparse round-trip (fixes DDL/index persistence)
      "doc IS JSON",
      "doc IS NOT JSON",
      "doc IS JSON OBJECT WITH UNIQUE KEYS",
      "doc IS NOT JSON ARRAY",
      "doc IS JSON SCALAR",

      // SQL/JSON aggregates & general aggregate `ORDER BY`
      "JSON_ARRAYAGG(v ORDER BY k DESC NULLS FIRST ABSENT ON NULL RETURNING "
      "jsonb)",
      "JSON_ARRAYAGG(v FORMAT JSON NULL ON NULL RETURNING text)",
      "JSON_OBJECTAGG(k: v ABSENT ON NULL WITH UNIQUE KEYS RETURNING jsonb)",
      "JSON_OBJECTAGG(k VALUE v FORMAT JSON NULL ON NULL WITHOUT UNIQUE KEYS) "
      "FILTER (WHERE v IS NOT NULL)",
      "array_agg(v ORDER BY k DESC NULLS LAST, id ASC)",
  };

  for (std::string_view expr_sql : roundtrip_exprs) {
    auto parsed = Parser::ParseExpr(expr_sql);
    ASSERT_TRUE(parsed.ok()) << "Failed to parse: " << expr_sql << " -> "
                             << parsed.status().message();

    const std::string formatted = ast::FormatExpr(*parsed.value());
    ASSERT_FALSE(formatted.empty()) << "Empty FormatExpr for: " << expr_sql;

    // Re-parse canonical output and verify stable idempotent formatting!
    auto reparsed = Parser::ParseExpr(formatted);
    ASSERT_TRUE(reparsed.ok())
        << "Failed to re-parse FormatExpr output!\n  orig: " << expr_sql
        << "\n  fmt : " << formatted
        << "\n  err : " << reparsed.status().message();
    EXPECT_EQ(ast::FormatExpr(*reparsed.value()), formatted)
        << "Non-idempotent FormatExpr for: " << expr_sql;
  }
}

TEST(SqlJsonParserTest, ParsesJsonArraySubqueryAndRejectsInvalidClauses) {
  // `JSON_ARRAY(SELECT ...)` parses as `SubqueryExpr(SubqueryKind::JSON_ARRAY)`.
  // PostgreSQL 17/18 always sets `absent_on_null = true` on the subquery form.
  {
    auto parsed = Parser::ParseExpr(
        "JSON_ARRAY(SELECT x FROM t ORDER BY x RETURNING text)");
    ASSERT_TRUE(parsed.ok()) << parsed.status().message();
    ASSERT_EQ(parsed.value()->kind, ast::ExprKind::SUBQUERY);
    const auto& sub = static_cast<const ast::SubqueryExpr&>(*parsed.value());
    EXPECT_EQ(sub.sub_kind, ast::SubqueryKind::JSON_ARRAY);
    EXPECT_TRUE(sub.json_absent_on_null);
    ASSERT_TRUE(sub.json_returning_type.has_value());
    EXPECT_EQ(sub.json_returning_type->resolved, LogicalType{TypeId::TEXT});
  }

  // Default `JSON_ARRAY(SELECT ...)` omits NULLs (`absent_on_null == true`)
  // and has omitted RETURNING.
  {
    auto parsed = Parser::ParseExpr("JSON_ARRAY(SELECT x FROM t)");
    ASSERT_TRUE(parsed.ok()) << parsed.status().message();
    const auto& sub = static_cast<const ast::SubqueryExpr&>(*parsed.value());
    EXPECT_EQ(sub.sub_kind, ast::SubqueryKind::JSON_ARRAY);
    EXPECT_TRUE(sub.json_absent_on_null);
    EXPECT_FALSE(sub.json_returning_type.has_value());
  }

  // Reject explicit `RETURNING json` (`0A000`, consistent with `::json`).
  for (std::string_view bad_json_ret : {
           "JSON_OBJECT('a': 1 RETURNING json)",
           "JSON_ARRAY(1 RETURNING json)",
           "JSON_QUERY(doc, '$' RETURNING json)",
           "JSON_ARRAYAGG(v RETURNING json)",
           "JSON_OBJECTAGG(k: v RETURNING json)",
       }) {
    auto res = Parser::ParseExpr(bad_json_ret);
    ASSERT_FALSE(res.ok()) << bad_json_ret;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << bad_json_ret;
  }

  // Reject non-UTF8 encoding (`0A000`).
  {
    auto res =
        Parser::ParseExpr("JSON_OBJECT('a': 'x' FORMAT JSON ENCODING UTF16)");
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  }

  // Reject `QUOTES` combined with `WITH WRAPPER` (`42601`).
  {
    auto res = Parser::ParseExpr(
        "JSON_QUERY(doc, '$.a' RETURNING text WITH WRAPPER OMIT QUOTES)");
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Reject duplicate `PASSING` variable name (`42601`).
  {
    auto res =
        Parser::ParseExpr("JSON_VALUE(doc, '$.a' PASSING 1 AS v, 2 AS v)");
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::SYNTAX_ERROR);
  }

  // Reject `OVER (...)` on `JSON_ARRAYAGG` / `JSON_OBJECTAGG` (`0A000`).
  {
    auto r1 = Parser::ParseExpr("JSON_ARRAYAGG(v) OVER ()");
    ASSERT_FALSE(r1.ok());
    EXPECT_EQ(r1.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

    auto r2 = Parser::ParseExpr("JSON_OBJECTAGG(k: v) OVER ()");
    ASSERT_FALSE(r2.ok());
    EXPECT_EQ(r2.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  }
}

TEST(SqlJsonParserTest, ParsesJsonTableSyntaxAndRejectsUnsupportedClauses) {
  // Full PG 17/18 `JSON_TABLE` syntax with all 5 column kinds, PASSING,
  // nested siblings, top-level ERROR ON ERROR, LATERAL, and column aliases.
  {
    auto res = Parser::Parse(
        "SELECT * FROM docs d, "
        "LATERAL JSON_TABLE("
        "  d.doc FORMAT JSON ENCODING UTF8, "
        "  '$.orders[*]' AS ord_path "
        "  PASSING 10 AS min_v, '{\"a\":1}' FORMAT JSON AS cfg "
        "  COLUMNS ("
        "    rn FOR ORDINALITY, "
        "    oid INT PATH '$.id' DEFAULT 0 ON EMPTY ERROR ON ERROR, "
        "    raw_meta TEXT FORMAT JSON PATH '$.meta' WITH CONDITIONAL WRAPPER "
        "      EMPTY OBJECT ON EMPTY DEFAULT '{}' ON ERROR, "
        "    has_tag BOOLEAN EXISTS PATH '$.tags[*]' TRUE ON ERROR, "
        "    NESTED PATH '$.items[*]' AS items_path COLUMNS ("
        "      item_rn FOR ORDINALITY, "
        "      sku TEXT PATH '$.sku'"
        "    ), "
        "    NESTED '$.notes[*]' COLUMNS ("
        "      note TEXT PATH '$'"
        "    )"
        "  ) "
        "  ERROR ON ERROR"
        ") AS jt(c1, c2, c3, c4, c5, c6, c7)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 1u);
    ASSERT_EQ(res.value()[0]->kind, ast::StmtKind::SELECT);
    const auto& sel = static_cast<const ast::SelectStmt&>(*res.value()[0]);
    ASSERT_NE(sel.from_expr, nullptr);
    ASSERT_EQ(sel.from_expr->kind, ast::TableExprKind::JOIN);
    const auto& join = static_cast<const ast::JoinTableExpr&>(*sel.from_expr);
    ASSERT_NE(join.right, nullptr);
    ASSERT_EQ(join.right->kind, ast::TableExprKind::JSON_TABLE);

    const auto& jt = static_cast<const ast::JsonTableExpr&>(*join.right);
    EXPECT_TRUE(jt.is_lateral);
    EXPECT_EQ(jt.context_format, JsonFormatKind::JSON);
    EXPECT_EQ(jt.root_path_str, "$.orders[*]");
    EXPECT_EQ(jt.root_path_name, "ord_path");
    EXPECT_EQ(jt.on_error, JsonBehaviorKind::ERROR_VAL);
    EXPECT_EQ(jt.alias, "jt");
    ASSERT_EQ(jt.col_aliases.size(), 7u);
    ASSERT_EQ(jt.passing.size(), 2u);
    EXPECT_EQ(jt.passing[0].name, "min_v");
    EXPECT_EQ(jt.passing[1].format, JsonFormatKind::JSON);
    ASSERT_EQ(jt.columns.size(), 6u);
    EXPECT_EQ(jt.columns[0].kind, JsonTableColKind::ORDINALITY);
    EXPECT_EQ(jt.columns[1].kind, JsonTableColKind::REGULAR);
    EXPECT_EQ(jt.columns[1].on_empty.kind, JsonBehaviorKind::DEFAULT_EXPR);
    EXPECT_EQ(jt.columns[1].on_error.kind, JsonBehaviorKind::ERROR_VAL);
    EXPECT_EQ(jt.columns[2].kind, JsonTableColKind::FORMATTED);
    EXPECT_EQ(jt.columns[2].wrapper, JsonWrapperKind::CONDITIONAL);
    EXPECT_EQ(jt.columns[2].on_empty.kind, JsonBehaviorKind::EMPTY_OBJECT);
    EXPECT_EQ(jt.columns[3].kind, JsonTableColKind::EXISTS);
    EXPECT_EQ(jt.columns[3].on_error.kind, JsonBehaviorKind::TRUE_VAL);
    EXPECT_EQ(jt.columns[4].kind, JsonTableColKind::NESTED);
    EXPECT_EQ(jt.columns[4].path_name, "items_path");
    ASSERT_EQ(jt.columns[4].nested_columns.size(), 2u);
    EXPECT_EQ(jt.columns[5].kind, JsonTableColKind::NESTED);
    ASSERT_EQ(jt.columns[5].nested_columns.size(), 1u);
  }

  // Reject `json` column type (`0A000`), non-UTF8 encoding (`0A000`),
  // WITH WRAPPER + OMIT QUOTES (`42601`), and duplicate PASSING (`42601`).
  {
    auto r_json = Parser::Parse(
        "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS (a json))");
    ASSERT_FALSE(r_json.ok());
    EXPECT_EQ(r_json.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

    auto r_enc = Parser::Parse(
        "SELECT * FROM JSON_TABLE('{}' FORMAT JSON ENCODING UTF16, '$' "
        "COLUMNS (a INT))");
    ASSERT_FALSE(r_enc.ok());
    EXPECT_EQ(r_enc.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

    auto r_wq = Parser::Parse(
        "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS ("
        "  a TEXT FORMAT JSON WITH WRAPPER OMIT QUOTES))");
    ASSERT_FALSE(r_wq.ok());
    EXPECT_EQ(r_wq.status().sql_state(), SqlState::SYNTAX_ERROR);

    auto r_dup_pass = Parser::Parse(
        "SELECT * FROM JSON_TABLE('{}'::jsonb, '$' "
        "PASSING 1 AS x, 2 AS x COLUMNS (a INT))");
    ASSERT_FALSE(r_dup_pass.ok());
    EXPECT_EQ(r_dup_pass.status().sql_state(), SqlState::SYNTAX_ERROR);
  }
}

}  // namespace
}  // namespace rocksql
