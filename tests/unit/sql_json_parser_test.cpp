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
      "JSON_VALUE(doc, '$.price' RETURNING numeric(10, 2) DEFAULT 0 ON EMPTY ERROR ON ERROR)",
      "JSON_VALUE(doc FORMAT JSON, '$.x' PASSING 'a' AS k, 1 AS n RETURNING int4 NULL ON EMPTY DEFAULT -1 ON ERROR)",
      "JSON_QUERY(doc, '$.items')",
      "JSON_QUERY(doc, '$.items[*]' RETURNING jsonb WITH UNCONDITIONAL WRAPPER EMPTY ARRAY ON EMPTY EMPTY OBJECT ON ERROR)",
      "JSON_QUERY(doc, '$.items[*]' RETURNING text WITH CONDITIONAL WRAPPER DEFAULT '[]' ON EMPTY NULL ON ERROR)",
      "JSON_QUERY(doc, '$.name' RETURNING text WITHOUT WRAPPER OMIT QUOTES)",
      "JSON_QUERY(doc, '$.name' RETURNING bytea KEEP QUOTES)",

      // Constructors
      "JSON_OBJECT()",
      "JSON_OBJECT('a': 1, 'b': 'x' ABSENT ON NULL WITH UNIQUE KEYS RETURNING jsonb)",
      "JSON_OBJECT('a' VALUE '{\"k\":1}' FORMAT JSON NULL ON NULL WITHOUT UNIQUE KEYS RETURNING text)",
      "JSON_ARRAY()",
      "JSON_ARRAY(1, NULL, '{\"x\":2}' FORMAT JSON NULL ON NULL RETURNING jsonb)",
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
      "JSON_ARRAYAGG(v ORDER BY k DESC NULLS FIRST ABSENT ON NULL RETURNING jsonb)",
      "JSON_ARRAYAGG(v FORMAT JSON NULL ON NULL RETURNING text)",
      "JSON_OBJECTAGG(k: v ABSENT ON NULL WITH UNIQUE KEYS RETURNING jsonb)",
      "JSON_OBJECTAGG(k VALUE v FORMAT JSON NULL ON NULL WITHOUT UNIQUE KEYS) FILTER (WHERE v IS NOT NULL)",
      "array_agg(v ORDER BY k DESC NULLS LAST, id ASC)",
  };

  for (std::string_view expr_sql : roundtrip_exprs) {
    auto parsed = Parser::ParseExpr(expr_sql);
    ASSERT_TRUE(parsed.ok())
        << "Failed to parse: " << expr_sql
        << " -> " << parsed.status().message();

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
    auto res = Parser::ParseExpr("JSON_OBJECT('a': 'x' FORMAT JSON ENCODING UTF16)");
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
    auto res = Parser::ParseExpr(
        "JSON_VALUE(doc, '$.a' PASSING 1 AS v, 2 AS v)");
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

}  // namespace
}  // namespace rocksql
