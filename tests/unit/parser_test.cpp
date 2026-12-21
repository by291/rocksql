// Unit tests for RockSQL SQL Parser (`libpg-query` JSON -> Internal AST):
//   - Multi-statement parsing for DDL/DML/SELECT statements
//   - Protobuf-JSON omitted default fields (0, "", false) in A_Const & nodes
//   - Large integer (INT8), FLOAT8, unary minus/plus, and boundary literals
//   - All type aliases (INT/INTEGER/INT4, BIGINT/INT8, DOUBLE PRECISION/
//     FLOAT/FLOAT8, BOOL/BOOLEAN, TEXT/VARCHAR/CHAR) and TypeCastExpr
//   - Column-level and table-level PRIMARY KEY, NOT NULL, NULL, IF NOT EXISTS
//   - DROP TABLE [IF EXISTS] [schema.]table
//   - INSERT with/without column list and multi-row VALUES
//   - SELECT without FROM, qualified ColumnRef, Star/table.*, BoolExpr, NullTest
//   - Syntax errors (42601) and unsupported PG features (0A000)

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "parser/parser.hpp"

using namespace rocksql;

TEST(ParserTest, ParsesCoreStatementsAndMultiStatements) {
  auto r = Parser::Parse(
      "CREATE TABLE t (id INT PRIMARY KEY, name TEXT NOT NULL, score DOUBLE "
      "PRECISION);"
      "INSERT INTO t VALUES (1, 'alice', 9.5), (2, 'bob', NULL);"
      "SELECT id, name::TEXT AS n FROM t WHERE id > 0 AND score IS NOT NULL;");
  ASSERT_TRUE(r.ok()) << r.status().message();
  ASSERT_EQ(r.value().size(), 3u);
  EXPECT_EQ(r.value()[0]->kind, ast::StmtKind::CREATE_TABLE);
  EXPECT_EQ(r.value()[1]->kind, ast::StmtKind::INSERT);
  EXPECT_EQ(r.value()[2]->kind, ast::StmtKind::SELECT);

  auto* create = static_cast<ast::CreateTableStmt*>(r.value()[0].get());
  EXPECT_EQ(create->table_name, "t");
  ASSERT_EQ(create->columns.size(), 3u);
  EXPECT_EQ(create->columns[0].name, "id");
  EXPECT_EQ(create->columns[0].type, LogicalType{TypeId::INT4});
  EXPECT_TRUE(create->columns[0].is_primary_key);
  EXPECT_FALSE(create->columns[0].nullable);
  EXPECT_EQ(create->columns[1].name, "name");
  EXPECT_EQ(create->columns[1].type, LogicalType{TypeId::TEXT});
  EXPECT_FALSE(create->columns[1].nullable);
  EXPECT_FALSE(create->columns[1].is_primary_key);
  EXPECT_EQ(create->columns[2].name, "score");
  EXPECT_EQ(create->columns[2].type, LogicalType{TypeId::FLOAT8});
  EXPECT_TRUE(create->columns[2].nullable);

  auto* ins = static_cast<ast::InsertStmt*>(r.value()[1].get());
  EXPECT_EQ(ins->table_name, "t");
  EXPECT_TRUE(ins->columns.empty());
  ASSERT_EQ(ins->values_rows.size(), 2u);
  ASSERT_EQ(ins->values_rows[0].size(), 3u);
  ASSERT_EQ(ins->values_rows[1].size(), 3u);
  EXPECT_EQ(ins->values_rows[1][2]->kind, ast::ExprKind::LITERAL);
  EXPECT_TRUE(static_cast<ast::LiteralExpr*>(ins->values_rows[1][2].get())
                  ->value.IsNull());

  auto* sel = static_cast<ast::SelectStmt*>(r.value()[2].get());
  ASSERT_EQ(sel->targets.size(), 2u);
  EXPECT_EQ(sel->targets[1].alias, "n");
  EXPECT_EQ(sel->targets[1].expr->kind, ast::ExprKind::TYPE_CAST);
  ASSERT_TRUE(sel->from_table.has_value());
  EXPECT_EQ(sel->from_table->table_name, "t");
  EXPECT_TRUE(sel->where_clause != nullptr);
}

TEST(ParserTest, EmptySyntaxErrorAndUnsupportedFeature) {
  auto empty = Parser::Parse("   ;  ");
  ASSERT_TRUE(empty.ok());
  EXPECT_TRUE(empty.value().empty());

  auto blank = Parser::Parse("   ");
  ASSERT_TRUE(blank.ok());
  EXPECT_TRUE(blank.value().empty());

  auto syn = Parser::Parse("SELEC 1");
  EXPECT_FALSE(syn.ok());
  EXPECT_EQ(syn.status().sql_state(), SqlState::SYNTAX_ERROR);

  auto unsup = Parser::Parse("CREATE RULE r AS ON INSERT TO t DO NOTHING");
  EXPECT_FALSE(unsup.ok());
  EXPECT_EQ(unsup.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
}

TEST(ParserTest, ProtobufOmittedDefaultsAndNumericLiteralBoundaries) {
  // Zero int (ival: {}), empty string (sval: {}), false bool (boolval: {}),
  // true bool, NULL, large int (> INT32_MAX -> INT8), INT64_MIN, float.
  auto r = Parser::Parse(
      "SELECT 0, '', FALSE, TRUE, NULL, 2147483648, -42, "
      "-2147483648, -9223372036854775808, 1.25e2;");
  ASSERT_TRUE(r.ok()) << r.status().message();
  ASSERT_EQ(r.value().size(), 1u);
  auto* sel = static_cast<ast::SelectStmt*>(r.value()[0].get());
  EXPECT_FALSE(sel->from_table.has_value());
  ASSERT_EQ(sel->targets.size(), 10u);

  // 0 -> INT4(0)
  ASSERT_EQ(sel->targets[0].expr->kind, ast::ExprKind::LITERAL);
  EXPECT_EQ(static_cast<ast::LiteralExpr*>(sel->targets[0].expr.get())->value,
            Value::MakeInt4(0));

  // '' -> TEXT("")
  ASSERT_EQ(sel->targets[1].expr->kind, ast::ExprKind::LITERAL);
  EXPECT_EQ(static_cast<ast::LiteralExpr*>(sel->targets[1].expr.get())->value,
            Value::MakeText(""));

  // FALSE -> BOOLEAN(false)
  ASSERT_EQ(sel->targets[2].expr->kind, ast::ExprKind::LITERAL);
  EXPECT_EQ(static_cast<ast::LiteralExpr*>(sel->targets[2].expr.get())->value,
            Value::MakeBool(false));

  // TRUE -> BOOLEAN(true)
  ASSERT_EQ(sel->targets[3].expr->kind, ast::ExprKind::LITERAL);
  EXPECT_EQ(static_cast<ast::LiteralExpr*>(sel->targets[3].expr.get())->value,
            Value::MakeBool(true));

  // NULL -> SQL_NULL
  ASSERT_EQ(sel->targets[4].expr->kind, ast::ExprKind::LITERAL);
  EXPECT_TRUE(static_cast<ast::LiteralExpr*>(sel->targets[4].expr.get())
                  ->value.IsNull());

  // 2147483648 -> INT8(2147483648)
  ASSERT_EQ(sel->targets[5].expr->kind, ast::ExprKind::LITERAL);
  EXPECT_EQ(static_cast<ast::LiteralExpr*>(sel->targets[5].expr.get())->value,
            Value::MakeInt8(2147483648LL));

  // -42 -> INT4(-42)
  ASSERT_EQ(sel->targets[6].expr->kind, ast::ExprKind::LITERAL);
  EXPECT_EQ(static_cast<ast::LiteralExpr*>(sel->targets[6].expr.get())->value,
            Value::MakeInt4(-42));

  // -2147483648 -> INT8(-2147483648) or INT4(INT32_MIN) depending on PG const
  ASSERT_EQ(sel->targets[7].expr->kind, ast::ExprKind::LITERAL);
  const Value& v7 =
      static_cast<ast::LiteralExpr*>(sel->targets[7].expr.get())->value;
  EXPECT_TRUE(v7 == Value::MakeInt4(std::numeric_limits<int32_t>::min()) ||
              v7 == Value::MakeInt8(-2147483648LL));

  // -9223372036854775808 -> INT8(INT64_MIN)
  ASSERT_EQ(sel->targets[8].expr->kind, ast::ExprKind::LITERAL);
  EXPECT_EQ(static_cast<ast::LiteralExpr*>(sel->targets[8].expr.get())->value,
            Value::MakeInt8(std::numeric_limits<int64_t>::min()));

  // 1.25e2 -> FLOAT8(125.0)
  ASSERT_EQ(sel->targets[9].expr->kind, ast::ExprKind::LITERAL);
  EXPECT_EQ(static_cast<ast::LiteralExpr*>(sel->targets[9].expr.get())->value,
            Value::MakeFloat8(125.0));
}

TEST(ParserTest, CreateAndDropTableVariantsAndTypeAliases) {
  auto r = Parser::Parse(
      "CREATE TABLE IF NOT EXISTS analytics.events ("
      "  a INTEGER NOT NULL,"
      "  b INT8 NULL,"
      "  c BIGINT,"
      "  d FLOAT,"
      "  e BOOLEAN,"
      "  f VARCHAR(64),"
      "  g CHAR(4),"
      "  \"MixedCase\" INT4,"
      "  PRIMARY KEY (a, b)"
      ");"
      "DROP TABLE IF EXISTS analytics.events;"
      "DROP TABLE simple_tbl;");
  ASSERT_TRUE(r.ok()) << r.status().message();
  ASSERT_EQ(r.value().size(), 3u);

  auto* create = static_cast<ast::CreateTableStmt*>(r.value()[0].get());
  EXPECT_EQ(create->schema_name, "analytics");
  EXPECT_EQ(create->table_name, "events");
  EXPECT_TRUE(create->if_not_exists);
  ASSERT_EQ(create->columns.size(), 8u);
  EXPECT_EQ(create->columns[0].type, LogicalType{TypeId::INT4});
  EXPECT_FALSE(create->columns[0].nullable);
  EXPECT_EQ(create->columns[1].type, LogicalType{TypeId::INT8});
  EXPECT_TRUE(create->columns[1].nullable);
  EXPECT_EQ(create->columns[2].type, LogicalType{TypeId::INT8});
  EXPECT_EQ(create->columns[3].type, LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(create->columns[4].type, LogicalType{TypeId::BOOLEAN});
  EXPECT_EQ(create->columns[5].type, LogicalType{TypeId::TEXT});
  EXPECT_EQ(create->columns[6].type, LogicalType{TypeId::TEXT});
  EXPECT_EQ(create->columns[7].name, "MixedCase");
  EXPECT_EQ(create->columns[7].type, LogicalType{TypeId::INT4});
  EXPECT_EQ(create->table_pk_cols, (std::vector<std::string>{"a", "b"}));

  auto* drop1 = static_cast<ast::DropTableStmt*>(r.value()[1].get());
  ASSERT_EQ(drop1->targets.size(), 1u);
  EXPECT_EQ(drop1->targets[0].schema_name, "analytics");
  EXPECT_EQ(drop1->targets[0].table_name, "events");
  EXPECT_TRUE(drop1->if_exists);

  auto* drop2 = static_cast<ast::DropTableStmt*>(r.value()[2].get());
  ASSERT_EQ(drop2->targets.size(), 1u);
  EXPECT_TRUE(drop2->targets[0].schema_name.empty());
  EXPECT_EQ(drop2->targets[0].table_name, "simple_tbl");
  EXPECT_FALSE(drop2->if_exists);
}

TEST(ParserTest, InsertAndSelectExpressionsAndOperators) {
  auto r = Parser::Parse(
      "INSERT INTO public.users (id, name) VALUES (1, 'a'), (2, 'b');"
      "SELECT *, u.*, u.id, -u.id, +u.id, "
      "       (a + b) * c - d / e % f, "
      "       CAST(id AS BIGINT), "
      "       (a = 1 OR b <> 2) AND NOT (c IS NULL) "
      "FROM public.users AS u "
      "WHERE u.id >= 10 AND u.id != 20 AND u.name IS NOT NULL;");
  ASSERT_TRUE(r.ok()) << r.status().message();
  ASSERT_EQ(r.value().size(), 2u);

  auto* ins = static_cast<ast::InsertStmt*>(r.value()[0].get());
  EXPECT_EQ(ins->schema_name, "public");
  EXPECT_EQ(ins->table_name, "users");
  EXPECT_EQ(ins->columns, (std::vector<std::string>{"id", "name"}));
  ASSERT_EQ(ins->values_rows.size(), 2u);

  auto* sel = static_cast<ast::SelectStmt*>(r.value()[1].get());
  ASSERT_TRUE(sel->from_table.has_value());
  EXPECT_EQ(sel->from_table->schema_name, "public");
  EXPECT_EQ(sel->from_table->table_name, "users");
  EXPECT_EQ(sel->from_table->alias, "u");
  ASSERT_EQ(sel->targets.size(), 8u);

  // * and u.*
  ASSERT_EQ(sel->targets[0].expr->kind, ast::ExprKind::STAR);
  EXPECT_TRUE(static_cast<ast::StarExpr*>(sel->targets[0].expr.get())
                  ->table_name.empty());
  ASSERT_EQ(sel->targets[1].expr->kind, ast::ExprKind::STAR);
  EXPECT_EQ(static_cast<ast::StarExpr*>(sel->targets[1].expr.get())->table_name,
            "u");

  // u.id
  ASSERT_EQ(sel->targets[2].expr->kind, ast::ExprKind::COLUMN_REF);
  auto* cref = static_cast<ast::ColumnRefExpr*>(sel->targets[2].expr.get());
  EXPECT_FALSE(cref->is_unqualified());
  EXPECT_EQ(cref->schema_name(), "");
  EXPECT_EQ(cref->table_name(), "u");
  EXPECT_EQ(cref->column_name(), "id");

  // -u.id and +u.id
  ASSERT_EQ(sel->targets[3].expr->kind, ast::ExprKind::UNARY_OP);
  EXPECT_EQ(static_cast<ast::UnaryOpExpr*>(sel->targets[3].expr.get())->op,
            ast::UnaryOp::MINUS);
  ASSERT_EQ(sel->targets[4].expr->kind, ast::ExprKind::UNARY_OP);
  EXPECT_EQ(static_cast<ast::UnaryOpExpr*>(sel->targets[4].expr.get())->op,
            ast::UnaryOp::PLUS);

  // CAST(id AS BIGINT)
  ASSERT_EQ(sel->targets[6].expr->kind, ast::ExprKind::TYPE_CAST);
  EXPECT_EQ(
      static_cast<ast::TypeCastExpr*>(sel->targets[6].expr.get())->target_type,
      LogicalType{TypeId::INT8});

  // 3-arg AND in WHERE: u.id >= 10 AND u.id != 20 AND u.name IS NOT NULL
  ASSERT_TRUE(sel->where_clause != nullptr);
  ASSERT_EQ(sel->where_clause->kind, ast::ExprKind::BOOL_OP);
  auto* where_bool = static_cast<ast::BoolOpExpr*>(sel->where_clause.get());
  EXPECT_EQ(where_bool->op, ast::BoolOp::AND);
  EXPECT_EQ(where_bool->args.size(), 3u);
  ASSERT_EQ(where_bool->args[2]->kind, ast::ExprKind::NULL_TEST);
  EXPECT_EQ(
      static_cast<ast::NullTestExpr*>(where_bool->args[2].get())->test_kind,
      ast::NullTestKind::IS_NOT_NULL);
}

TEST(ParserTest, UnsupportedClausesAndStatementsReturnFeatureNotSupported) {
  const char* unsupported_queries[] = {
      "SELECT DISTINCT ON (id) id FROM t",
      "SELECT id FROM t ORDER BY id USING <",
      "SELECT id FROM t ORDER BY id FETCH FIRST 5 ROWS WITH TIES",
      "WITH c AS (SELECT id FROM t FOR UPDATE) SELECT * FROM c",
      "WITH RECURSIVE cte AS (SELECT 1 AS x) SEARCH BREADTH FIRST BY x SET seq "
      "SELECT * FROM cte",
      "WITH RECURSIVE cte AS (SELECT 1 AS x) CYCLE x SET is_cycle USING path "
      "SELECT * FROM cte",
      "SELECT * FROM a NATURAL JOIN b",
      "SELECT 'a' LIKE ANY (SELECT 'a')",
      "GRANT SELECT ON t TO PUBLIC",
      "CREATE TABLE t (x INET)",
      "DROP TRIGGER tr ON t",
  };

  for (const char* sql : unsupported_queries) {
    auto res = Parser::Parse(sql);
    EXPECT_FALSE(res.ok()) << "Expected failure for: " << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << "SQL: " << sql << " -> " << res.status().message();
  }
}

TEST(ParserTest, ExhaustiveOperatorsQualifiedRefsTypeCastsAndErrorCases) {
  // All binary arithmetic & comparison operators, 3-part ColumnRef & Star,
  // NULL::INT4 cast, 2-arg OR, 1-arg NOT, IS NULL, FLOAT(53), INT64_MAX,
  // and overflow integer (> INT64_MAX -> FLOAT8).
  auto r = Parser::Parse(
      "SELECT s.t.col, s.t.*, NULL::INT4, 9223372036854775807, "
      "       100000000000000000000, "
      "       1 + 2 - 3 * 4 / 5 % 6, "
      "       a = 1, a <> 2, a != 3, a < 4, a <= 5, a > 6, a >= 7, "
      "       (a = 1 OR b = 2), NOT (a IS NULL) "
      "FROM s.t;"
      "CREATE TABLE types_all ("
      "  c1 INT, c2 INTEGER, c3 INT4, c4 BIGINT, c5 INT8,"
      "  c6 DOUBLE PRECISION, c7 FLOAT, c8 FLOAT(53), c9 FLOAT8,"
      "  c10 BOOL, c11 BOOLEAN, c12 TEXT, c13 VARCHAR, c14 CHARACTER "
      "VARYING(12),"
      "  c15 CHAR, c16 CHARACTER(3)"
      ");");
  ASSERT_TRUE(r.ok()) << r.status().message();
  ASSERT_EQ(r.value().size(), 2u);

  auto* sel = static_cast<ast::SelectStmt*>(r.value()[0].get());
  ASSERT_EQ(sel->targets.size(), 15u);

  // 3-part ColumnRef: s.t.col
  ASSERT_EQ(sel->targets[0].expr->kind, ast::ExprKind::COLUMN_REF);
  auto* cref3 = static_cast<ast::ColumnRefExpr*>(sel->targets[0].expr.get());
  EXPECT_FALSE(cref3->is_unqualified());
  EXPECT_EQ(cref3->schema_name(), "s");
  EXPECT_EQ(cref3->table_name(), "t");
  EXPECT_EQ(cref3->column_name(), "col");

  // 3-part Star: s.t.*
  ASSERT_EQ(sel->targets[1].expr->kind, ast::ExprKind::STAR);
  auto* star3 = static_cast<ast::StarExpr*>(sel->targets[1].expr.get());
  EXPECT_EQ(star3->schema_name, "s");
  EXPECT_EQ(star3->table_name, "t");

  // NULL::INT4
  ASSERT_EQ(sel->targets[2].expr->kind, ast::ExprKind::TYPE_CAST);
  auto* cast_null = static_cast<ast::TypeCastExpr*>(sel->targets[2].expr.get());
  EXPECT_EQ(cast_null->target_type, LogicalType{TypeId::INT4});
  EXPECT_TRUE(
      static_cast<ast::LiteralExpr*>(cast_null->arg.get())->value.IsNull());

  // INT64_MAX -> INT8
  EXPECT_EQ(static_cast<ast::LiteralExpr*>(sel->targets[3].expr.get())->value,
            Value::MakeInt8(std::numeric_limits<int64_t>::max()));

  // > INT64_MAX -> FLOAT8
  EXPECT_EQ(
      static_cast<ast::LiteralExpr*>(sel->targets[4].expr.get())->value.Type(),
      LogicalType{TypeId::FLOAT8});

  // Comparison ops including != normalized to NEQ
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[6].expr.get())->op,
            ast::BinaryOp::EQ);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[7].expr.get())->op,
            ast::BinaryOp::NEQ);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[8].expr.get())->op,
            ast::BinaryOp::NEQ);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[9].expr.get())->op,
            ast::BinaryOp::LT);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[10].expr.get())->op,
            ast::BinaryOp::LE);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[11].expr.get())->op,
            ast::BinaryOp::GT);
  EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[12].expr.get())->op,
            ast::BinaryOp::GE);

  // OR and NOT(IS NULL)
  auto* or_expr = static_cast<ast::BoolOpExpr*>(sel->targets[13].expr.get());
  EXPECT_EQ(or_expr->op, ast::BoolOp::OR);
  EXPECT_EQ(or_expr->args.size(), 2u);

  auto* not_expr = static_cast<ast::BoolOpExpr*>(sel->targets[14].expr.get());
  EXPECT_EQ(not_expr->op, ast::BoolOp::NOT);
  ASSERT_EQ(not_expr->args.size(), 1u);
  EXPECT_EQ(not_expr->args[0]->kind, ast::ExprKind::NULL_TEST);
  EXPECT_EQ(static_cast<ast::NullTestExpr*>(not_expr->args[0].get())->test_kind,
            ast::NullTestKind::IS_NULL);

  // All type aliases
  auto* create = static_cast<ast::CreateTableStmt*>(r.value()[1].get());
  ASSERT_EQ(create->columns.size(), 16u);
  EXPECT_EQ(create->columns[0].type, LogicalType{TypeId::INT4});
  EXPECT_EQ(create->columns[1].type, LogicalType{TypeId::INT4});
  EXPECT_EQ(create->columns[2].type, LogicalType{TypeId::INT4});
  EXPECT_EQ(create->columns[3].type, LogicalType{TypeId::INT8});
  EXPECT_EQ(create->columns[4].type, LogicalType{TypeId::INT8});
  EXPECT_EQ(create->columns[5].type, LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(create->columns[6].type, LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(create->columns[7].type, LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(create->columns[8].type, LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(create->columns[9].type, LogicalType{TypeId::BOOLEAN});
  EXPECT_EQ(create->columns[10].type, LogicalType{TypeId::BOOLEAN});
  EXPECT_EQ(create->columns[11].type, LogicalType{TypeId::TEXT});
  EXPECT_EQ(create->columns[12].type, LogicalType{TypeId::TEXT});
  EXPECT_EQ(create->columns[13].type, LogicalType{TypeId::TEXT});
  EXPECT_EQ(create->columns[14].type, LogicalType{TypeId::TEXT});
  EXPECT_EQ(create->columns[15].type, LogicalType{TypeId::TEXT});

  // Conflicting constraints / bad length modifiers / NUL bytes -> SYNTAX_ERROR
  const char* syntax_errors[] = {
      "CREATE TABLE t (a INT PRIMARY KEY, b INT PRIMARY KEY)",
      "CREATE TABLE t (a INT PRIMARY KEY, b INT, PRIMARY KEY (b))",
      "CREATE TABLE t (a INT NOT NULL NULL)",
      "CREATE TABLE t (a INT PRIMARY KEY NULL)",
      "CREATE TABLE t (a VARCHAR(0))",
      "SELECT * FROM t WHERE a = 'unterminated",
  };
  for (const char* sql : syntax_errors) {
    auto res = Parser::Parse(sql);
    EXPECT_FALSE(res.ok()) << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::SYNTAX_ERROR) << sql;
  }

  // Embedded NUL byte in SQL view -> SYNTAX_ERROR
  std::string_view nul_sql("SELECT 1\0; SELECT 2", 19);
  auto nul_res = Parser::Parse(nul_sql);
  EXPECT_FALSE(nul_res.ok());
  EXPECT_EQ(nul_res.status().sql_state(), SqlState::SYNTAX_ERROR);

  // Float overflow literal -> NUMERIC_OUT_OF_RANGE
  auto f_over = Parser::Parse("SELECT 1e500");
  EXPECT_FALSE(f_over.ok());
  EXPECT_EQ(f_over.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // Additional unsupported constructs -> FEATURE_NOT_SUPPORTED
  const char* extra_unsup[] = {
      "CREATE TABLE t (a CIDR)",          "SELECT B'101'",
      "SELECT 'a' LIKE ALL (SELECT 'a')", "SELECT 1 BETWEEN SYMMETRIC 0 AND 2",
      "SELECT 'abc' SIMILAR TO 'a%'",     "SELECT * FROM ONLY t",
      "SELECT db.s.t.col.field FROM t",   "SELECT 1 IS DOCUMENT",
      "CREATE TEMP TABLE tmp (id INT)",   "DROP INDEX idx1, idx2",
  };
  for (const char* sql : extra_unsup) {
    auto res = Parser::Parse(sql);
    EXPECT_FALSE(res.ok()) << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << "SQL: " << sql << " -> " << res.status().message();
  }
}

TEST(ParserTest, P22aSequencesDefaultsCheckUniqueAndFormatRoundTrip) {
  // 1. CREATE / ALTER / DROP SEQUENCE with full options.
  auto seq_res = Parser::Parse(
      "CREATE SEQUENCE IF NOT EXISTS my_seq AS integer INCREMENT BY -2 "
      "MINVALUE -100 MAXVALUE 100 START WITH 50 CACHE 4 CYCLE "
      "OWNED BY public.orders.id;"
      "ALTER SEQUENCE IF EXISTS my_seq INCREMENT BY 5 NO MINVALUE NO MAXVALUE "
      "RESTART WITH 10 NO CYCLE OWNED BY NONE;"
      "DROP SEQUENCE IF EXISTS my_seq;");
  ASSERT_TRUE(seq_res.ok()) << seq_res.status().message();
  ASSERT_EQ(seq_res.value().size(), 3u);

  ASSERT_EQ(seq_res.value()[0]->kind, ast::StmtKind::CREATE_SEQUENCE);
  const auto& cs =
      static_cast<const ast::CreateSequenceStmt&>(*seq_res.value()[0]);
  EXPECT_EQ(cs.seq_name, "my_seq");
  EXPECT_TRUE(cs.if_not_exists);
  EXPECT_EQ(cs.options.data_type, LogicalType{TypeId::INT4});
  EXPECT_EQ(cs.options.increment, -2);
  EXPECT_EQ(cs.options.min_value, -100);
  EXPECT_EQ(cs.options.max_value, 100);
  EXPECT_EQ(cs.options.start_value, 50);
  EXPECT_EQ(cs.options.cache_size, 4);
  EXPECT_EQ(cs.options.cycle, true);
  EXPECT_EQ(cs.options.owned_by_table, "orders");
  EXPECT_EQ(cs.options.owned_by_col, "id");

  ASSERT_EQ(seq_res.value()[1]->kind, ast::StmtKind::ALTER_SEQUENCE);
  const auto& as =
      static_cast<const ast::AlterSequenceStmt&>(*seq_res.value()[1]);
  EXPECT_TRUE(as.if_exists);
  EXPECT_EQ(as.options.increment, 5);
  EXPECT_TRUE(as.options.no_min_value);
  EXPECT_TRUE(as.options.no_max_value);
  EXPECT_TRUE(as.options.has_restart);
  EXPECT_EQ(as.options.restart_value, 10);
  EXPECT_EQ(as.options.cycle, false);
  EXPECT_TRUE(as.options.has_owned_by);
  EXPECT_TRUE(as.options.owned_by_none);

  ASSERT_EQ(seq_res.value()[2]->kind, ast::StmtKind::DROP_SEQUENCE);

  // 2. CREATE TABLE with SERIAL / BIGSERIAL / IDENTITY / DEFAULT / CHECK /
  //    UNIQUE (column & table level).
  auto ct_res = Parser::Parse(
      "CREATE TABLE orders ("
      "  id INT GENERATED ALWAYS AS IDENTITY (START WITH 10 INCREMENT BY 2) "
      "     PRIMARY KEY,"
      "  seq_no BIGSERIAL,"
      "  code TEXT DEFAULT 'NEW' UNIQUE,"
      "  qty INT DEFAULT 1 CHECK (qty > 0),"
      "  CONSTRAINT uq_pair UNIQUE (seq_no, code),"
      "  CONSTRAINT chk_qty CHECK (qty < 1000)"
      ")");
  ASSERT_TRUE(ct_res.ok()) << ct_res.status().message();
  const auto& ct = static_cast<const ast::CreateTableStmt&>(*ct_res.value()[0]);
  ASSERT_EQ(ct.columns.size(), 4u);
  EXPECT_EQ(ct.columns[0].identity, IdentityKind::ALWAYS);
  ASSERT_TRUE(ct.columns[0].identity_options.has_value());
  EXPECT_EQ(ct.columns[0].identity_options->start_value, 10);
  EXPECT_EQ(ct.columns[0].identity_options->increment, 2);
  EXPECT_TRUE(ct.columns[1].is_serial);
  EXPECT_EQ(ct.columns[1].type, LogicalType{TypeId::INT8});
  EXPECT_FALSE(ct.columns[2].default_expr_sql.empty());
  EXPECT_TRUE(ct.columns[2].is_unique);
  ASSERT_EQ(ct.columns[3].checks.size(), 1u);
  ASSERT_EQ(ct.unique_constraints.size(), 1u);
  EXPECT_EQ(ct.unique_constraints[0].name, "uq_pair");
  ASSERT_EQ(ct.check_constraints.size(), 1u);
  EXPECT_EQ(ct.check_constraints[0].name, "chk_qty");

  // 3. INSERT DEFAULT VALUES, OVERRIDING SYSTEM/USER VALUE, VALUES (DEFAULT),
  //    UPDATE SET col = DEFAULT.
  auto dml_res = Parser::Parse(
      "INSERT INTO orders DEFAULT VALUES;"
      "INSERT INTO orders OVERRIDING SYSTEM VALUE VALUES (1, DEFAULT, 'a', 2);"
      "INSERT INTO orders OVERRIDING USER VALUE VALUES (2, 3, 'b', 4);"
      "UPDATE orders SET qty = DEFAULT WHERE id = 1;");
  ASSERT_TRUE(dml_res.ok()) << dml_res.status().message();
  ASSERT_EQ(dml_res.value().size(), 4u);
  EXPECT_TRUE(
      static_cast<const ast::InsertStmt&>(*dml_res.value()[0]).default_values);
  const auto& ins1 = static_cast<const ast::InsertStmt&>(*dml_res.value()[1]);
  EXPECT_EQ(ins1.overriding, ast::OverridingKind::SYSTEM_VALUE);
  EXPECT_EQ(ins1.values_rows[0][1]->kind, ast::ExprKind::DEFAULT_VALUE);
  EXPECT_EQ(static_cast<const ast::InsertStmt&>(*dml_res.value()[2]).overriding,
            ast::OverridingKind::USER_VALUE);
  EXPECT_EQ(static_cast<const ast::UpdateStmt&>(*dml_res.value()[3])
                .assignments[0]
                .value->kind,
            ast::ExprKind::DEFAULT_VALUE);

  // 4. `ast::FormatExpr` + `Parser::ParseExpr` canonical round-trip.
  const char* round_trip_exprs[] = {
      "'it''s ok'",
      "COALESCE(a, 0) + 1",
      "CASE WHEN qty > 0 THEN qty * 2 ELSE -1 END",
      "nextval('public.orders_id_seq'::regclass)",
      "a IS NOT NULL AND (b <> 'x' OR c >= 10.5)",
  };
  for (const char* expr_sql : round_trip_exprs) {
    auto p1 = Parser::ParseExpr(expr_sql);
    ASSERT_TRUE(p1.ok()) << expr_sql << ": " << p1.status().message();
    const std::string formatted = ast::FormatExpr(*p1.value());
    auto p2 = Parser::ParseExpr(formatted);
    ASSERT_TRUE(p2.ok()) << formatted << ": " << p2.status().message();
    EXPECT_EQ(ast::FormatExpr(*p2.value()), formatted);
  }

  // 5. Unsupported 2.2a constraint modifiers -> `0A000`.
  const char* unsup_22a[] = {
      "CREATE TABLE t (a INT CHECK (a > 0) NO INHERIT)",
      "CREATE TABLE t (a INT UNIQUE NULLS NOT DISTINCT)",
      "CREATE TABLE t (a INT UNIQUE DEFERRABLE)",
      "CREATE TABLE t (a INT GENERATED ALWAYS AS (1) VIRTUAL)",
      "DROP SEQUENCE my_seq CASCADE",
  };
  for (const char* sql : unsup_22a) {
    auto r_unsup = Parser::Parse(sql);
    EXPECT_FALSE(r_unsup.ok()) << sql;
    EXPECT_EQ(r_unsup.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql;
  }
}

TEST(ParserTest, P22bAlterTableTruncateCtasForeignKeyAndDropCascade) {
  // 1. CREATE TABLE with inline & table-level FOREIGN KEY + named PRIMARY KEY.
  {
    auto r = Parser::Parse(
        "CREATE TABLE child ("
        "  id INT CONSTRAINT child_pk PRIMARY KEY,"
        "  pid INT REFERENCES parent(id) ON DELETE CASCADE ON UPDATE SET NULL,"
        "  a INT, b INT,"
        "  CONSTRAINT fk_ab FOREIGN KEY (a, b) REFERENCES p2(x, y) "
        "    MATCH SIMPLE ON DELETE SET DEFAULT ON UPDATE RESTRICT"
        ")");
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().size(), 1u);
    const auto& ct = static_cast<const ast::CreateTableStmt&>(*r.value()[0]);
    EXPECT_EQ(ct.columns[0].pk_constraint_name, "child_pk");
    ASSERT_EQ(ct.columns[1].foreign_keys.size(), 1u);
    EXPECT_EQ(ct.columns[1].foreign_keys[0].ref_table, "parent");
    EXPECT_EQ(ct.columns[1].foreign_keys[0].on_delete,
              ForeignKeyAction::CASCADE);
    EXPECT_EQ(ct.columns[1].foreign_keys[0].on_update,
              ForeignKeyAction::SET_NULL);
    ASSERT_EQ(ct.foreign_keys.size(), 1u);
    EXPECT_EQ(ct.foreign_keys[0].name, "fk_ab");
    EXPECT_EQ(ct.foreign_keys[0].columns, (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(ct.foreign_keys[0].ref_columns,
              (std::vector<std::string>{"x", "y"}));
    EXPECT_EQ(ct.foreign_keys[0].on_delete, ForeignKeyAction::SET_DEFAULT);
    EXPECT_EQ(ct.foreign_keys[0].on_update, ForeignKeyAction::RESTRICT);
  }

  // 2. ALTER TABLE all 9 action categories + RENAME TABLE / RENAME COLUMN.
  {
    auto r = Parser::Parse(
        "ALTER TABLE IF EXISTS t RENAME TO t2;"
        "ALTER TABLE t2 RENAME COLUMN old_c TO new_c;"
        "ALTER TABLE t2 "
        "  ADD COLUMN IF NOT EXISTS x INT DEFAULT 1 NOT NULL CHECK (x > 0), "
        "  DROP COLUMN IF EXISTS y CASCADE, "
        "  ALTER COLUMN x SET DEFAULT 2, "
        "  ALTER COLUMN x DROP DEFAULT, "
        "  ALTER COLUMN x SET NOT NULL, "
        "  ALTER COLUMN x DROP NOT NULL, "
        "  ALTER COLUMN x TYPE BIGINT USING x + 1, "
        "  ADD CONSTRAINT pk2 PRIMARY KEY (id), "
        "  ADD CONSTRAINT uq2 UNIQUE (x), "
        "  ADD CONSTRAINT chk2 CHECK (x >= 0), "
        "  ADD CONSTRAINT fk2 FOREIGN KEY (x) REFERENCES parent(id) "
        "    ON DELETE CASCADE, "
        "  DROP CONSTRAINT IF EXISTS old_con CASCADE;");
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().size(), 3u);

    const auto& a0 = static_cast<const ast::AlterTableStmt&>(*r.value()[0]);
    EXPECT_TRUE(a0.if_exists);
    ASSERT_EQ(a0.actions.size(), 1u);
    EXPECT_EQ(a0.actions[0].kind, ast::AlterTableActionKind::RENAME_TABLE);
    EXPECT_EQ(a0.actions[0].new_name, "t2");

    const auto& a1 = static_cast<const ast::AlterTableStmt&>(*r.value()[1]);
    ASSERT_EQ(a1.actions.size(), 1u);
    EXPECT_EQ(a1.actions[0].kind, ast::AlterTableActionKind::RENAME_COLUMN);
    EXPECT_EQ(a1.actions[0].col_name, "old_c");
    EXPECT_EQ(a1.actions[0].new_name, "new_c");

    const auto& a2 = static_cast<const ast::AlterTableStmt&>(*r.value()[2]);
    ASSERT_EQ(a2.actions.size(), 12u);
    EXPECT_EQ(a2.actions[0].kind, ast::AlterTableActionKind::ADD_COLUMN);
    EXPECT_TRUE(a2.actions[0].if_not_exists);
    EXPECT_EQ(a2.actions[1].kind, ast::AlterTableActionKind::DROP_COLUMN);
    EXPECT_TRUE(a2.actions[1].if_exists);
    EXPECT_TRUE(a2.actions[1].cascade);
    EXPECT_EQ(a2.actions[2].kind, ast::AlterTableActionKind::SET_DEFAULT);
    EXPECT_EQ(a2.actions[3].kind, ast::AlterTableActionKind::DROP_DEFAULT);
    EXPECT_EQ(a2.actions[4].kind, ast::AlterTableActionKind::SET_NOT_NULL);
    EXPECT_EQ(a2.actions[5].kind, ast::AlterTableActionKind::DROP_NOT_NULL);
    EXPECT_EQ(a2.actions[6].kind, ast::AlterTableActionKind::ALTER_COLUMN_TYPE);
    EXPECT_EQ(a2.actions[6].new_type.id, TypeId::INT8);
    EXPECT_NE(a2.actions[6].using_expr, nullptr);
    EXPECT_EQ(a2.actions[7].kind, ast::AlterTableActionKind::ADD_PRIMARY_KEY);
    EXPECT_EQ(a2.actions[8].kind, ast::AlterTableActionKind::ADD_UNIQUE);
    EXPECT_EQ(a2.actions[9].kind, ast::AlterTableActionKind::ADD_CHECK);
    EXPECT_EQ(a2.actions[10].kind, ast::AlterTableActionKind::ADD_FOREIGN_KEY);
    EXPECT_EQ(a2.actions[11].kind, ast::AlterTableActionKind::DROP_CONSTRAINT);
    EXPECT_TRUE(a2.actions[11].cascade);
  }

  // 3. TRUNCATE, CREATE TABLE AS, multi-table DROP TABLE & DROP INDEX CASCADE.
  {
    auto r = Parser::Parse(
        "TRUNCATE TABLE a, public.b RESTART IDENTITY CASCADE;"
        "CREATE TABLE IF NOT EXISTS snap (c1, c2) AS SELECT 1, 'hi' WITH NO "
        "DATA;"
        "DROP TABLE IF EXISTS t1, t2 CASCADE;"
        "DROP INDEX IF EXISTS idx1 CASCADE;");
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().size(), 4u);

    const auto& tr = static_cast<const ast::TruncateStmt&>(*r.value()[0]);
    ASSERT_EQ(tr.targets.size(), 2u);
    EXPECT_TRUE(tr.restart_identity);
    EXPECT_TRUE(tr.cascade);

    const auto& ctas =
        static_cast<const ast::CreateTableAsStmt&>(*r.value()[1]);
    EXPECT_TRUE(ctas.if_not_exists);
    EXPECT_TRUE(ctas.skip_data);
    EXPECT_EQ(ctas.col_names, (std::vector<std::string>{"c1", "c2"}));

    const auto& dt = static_cast<const ast::DropTableStmt&>(*r.value()[2]);
    ASSERT_EQ(dt.targets.size(), 2u);
    EXPECT_TRUE(dt.if_exists);
    EXPECT_TRUE(dt.cascade);

    const auto& di = static_cast<const ast::DropIndexStmt&>(*r.value()[3]);
    EXPECT_TRUE(di.if_exists);
    EXPECT_TRUE(di.cascade);
  }

  // 4. Unsupported modifiers -> `0A000`.
  const char* unsup_22b[] = {
      "CREATE TABLE c (id INT REFERENCES p(id) MATCH FULL)",
      "CREATE TABLE c (id INT REFERENCES p(id) DEFERRABLE)",
      "ALTER TABLE c ADD CONSTRAINT fk FOREIGN KEY (id) REFERENCES p(id) NOT "
      "VALID",
      "CREATE UNLOGGED MATERIALIZED VIEW mv AS SELECT 1",
      "SELECT 1 INTO new_t",
      "ALTER TABLE t SET LOGGED",
  };
  for (const char* sql : unsup_22b) {
    auto r_unsup = Parser::Parse(sql);
    EXPECT_FALSE(r_unsup.ok()) << sql;
    EXPECT_EQ(r_unsup.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql;
  }
}

TEST(ParserTest, SchemaViewAndSearchPathStatements) {
  // 1. CREATE / DROP / ALTER SCHEMA.
  {
    auto r = Parser::Parse(
        "CREATE SCHEMA IF NOT EXISTS analytics;"
        "DROP SCHEMA IF EXISTS s1, s2 CASCADE;"
        "ALTER SCHEMA analytics RENAME TO reporting;");
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().size(), 3u);

    const auto& cs = static_cast<const ast::CreateSchemaStmt&>(*r.value()[0]);
    EXPECT_EQ(cs.schema_name, "analytics");
    EXPECT_TRUE(cs.if_not_exists);

    const auto& ds = static_cast<const ast::DropSchemaStmt&>(*r.value()[1]);
    EXPECT_EQ(ds.schema_names, (std::vector<std::string>{"s1", "s2"}));
    EXPECT_TRUE(ds.if_exists);
    EXPECT_TRUE(ds.cascade);

    const auto& as = static_cast<const ast::AlterSchemaStmt&>(*r.value()[2]);
    EXPECT_EQ(as.old_name, "analytics");
    EXPECT_EQ(as.new_name, "reporting");
  }

  // 2. CREATE [OR REPLACE] / DROP / ALTER VIEW + canonical protobuf deparsing.
  {
    auto r = Parser::Parse(
        "CREATE OR REPLACE VIEW app.v_users (uid, uname) AS "
        "SELECT id, name FROM app.users WHERE active = true;"
        "DROP VIEW IF EXISTS app.v1, v2 CASCADE;"
        "ALTER VIEW IF EXISTS app.v_users RENAME TO v_active_users;");
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().size(), 3u);

    const auto& cv = static_cast<const ast::CreateViewStmt&>(*r.value()[0]);
    EXPECT_EQ(cv.schema_name, "app");
    EXPECT_EQ(cv.view_name, "v_users");
    EXPECT_TRUE(cv.or_replace);
    EXPECT_EQ(cv.col_names, (std::vector<std::string>{"uid", "uname"}));
    ASSERT_NE(cv.query, nullptr);
    EXPECT_FALSE(cv.query_sql.empty());
    // Re-parsing deparsed `query_sql` must succeed cleanly.
    auto reparsed = Parser::Parse(cv.query_sql);
    ASSERT_TRUE(reparsed.ok())
        << cv.query_sql << ": " << reparsed.status().message();
    ASSERT_EQ(reparsed.value().size(), 1u);
    EXPECT_EQ(reparsed.value()[0]->kind, ast::StmtKind::SELECT);

    const auto& dv = static_cast<const ast::DropViewStmt&>(*r.value()[1]);
    ASSERT_EQ(dv.targets.size(), 2u);
    EXPECT_EQ(dv.targets[0].schema_name, "app");
    EXPECT_EQ(dv.targets[0].table_name, "v1");
    EXPECT_EQ(dv.targets[1].schema_name, "");
    EXPECT_EQ(dv.targets[1].table_name, "v2");
    EXPECT_TRUE(dv.if_exists);
    EXPECT_TRUE(dv.cascade);

    const auto& av = static_cast<const ast::AlterViewStmt&>(*r.value()[2]);
    EXPECT_EQ(av.schema_name, "app");
    EXPECT_EQ(av.view_name, "v_users");
    EXPECT_TRUE(av.if_exists);
    EXPECT_EQ(av.new_name, "v_active_users");
  }

  // 3. Multi-arg and single-string `SET search_path` + `DEFAULT`/`RESET`/`SHOW`.
  {
    auto r = Parser::Parse(
        "SET search_path = \"$user\", app, public;"
        "SET LOCAL search_path TO 's1, s2';"
        "SET search_path TO DEFAULT;"
        "RESET search_path;"
        "SHOW search_path;");
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().size(), 5u);

    const auto& s1 = static_cast<const ast::SetGucStmt&>(*r.value()[0]);
    EXPECT_EQ(s1.name, "search_path");
    EXPECT_FALSE(s1.is_local);
    EXPECT_EQ(s1.value_list,
              (std::vector<std::string>{"$user", "app", "public"}));

    const auto& s2 = static_cast<const ast::SetGucStmt&>(*r.value()[1]);
    EXPECT_EQ(s2.name, "search_path");
    EXPECT_TRUE(s2.is_local);
    EXPECT_EQ(s2.value_text, "s1, s2");
    EXPECT_EQ(s2.value_list, (std::vector<std::string>{"s1, s2"}));

    const auto& s3 = static_cast<const ast::SetGucStmt&>(*r.value()[2]);
    EXPECT_TRUE(s3.is_default);

    const auto& s4 = static_cast<const ast::SetGucStmt&>(*r.value()[3]);
    EXPECT_TRUE(s4.is_reset);

    const auto& s5 = static_cast<const ast::ShowGucStmt&>(*r.value()[4]);
    EXPECT_EQ(s5.name, "search_path");
  }

  // 4. Unsupported modifiers -> `0A000`.
  const char* unsup_22c[] = {
      "CREATE SCHEMA s AUTHORIZATION rocksql",
      "CREATE SCHEMA s CREATE TABLE t (id INT)",
      "CREATE TEMP VIEW tv AS SELECT 1",
      "CREATE VIEW v WITH (security_barrier = true) AS SELECT 1",
      "CREATE VIEW v AS SELECT 1 WITH CHECK OPTION",
  };
  for (const char* sql : unsup_22c) {
    auto r_unsup = Parser::Parse(sql);
    EXPECT_FALSE(r_unsup.ok()) << sql;
    EXPECT_EQ(r_unsup.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql;
  }
}

TEST(ParserTest, GeometryTypeParsing) {
  // 1. Valid GEOMETRY typmod variants (unconstrained, subtype-only, subtype +
  //    SRID, Geometry + SRID, arrays, case-insensitivity, pg_catalog prefix).
  {
    auto r = Parser::Parse(
        "CREATE TABLE t ("
        "  g1 GEOMETRY,"
        "  g2 GEOMETRY(Point),"
        "  g3 GEOMETRY(Polygon, 4326),"
        "  g4 GEOMETRY(MultiLineString, 4326)[],"
        "  g5 GEOMETRY(Geometry, 4326),"
        "  g6 GEOMETRY(Point, 0),"
        "  g7 GEOMETRY(GEOMETRYCOLLECTION, 999999),"
        "  g8 pg_catalog.geometry(linestring, 3857)"
        ");");
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().size(), 1u);

    const auto& ct = static_cast<const ast::CreateTableStmt&>(*r.value()[0]);
    ASSERT_EQ(ct.columns.size(), 8u);

    const LogicalType expected_types[] = {
        LogicalType::Geometry(),
        LogicalType::Geometry(GeometrySubtype::POINT, 0),
        LogicalType::Geometry(GeometrySubtype::POLYGON, 4326),
        LogicalType::Array(
            LogicalType::Geometry(GeometrySubtype::MULTILINESTRING, 4326)),
        LogicalType::Geometry(GeometrySubtype::ANY, 4326),
        LogicalType::Geometry(GeometrySubtype::POINT, 0),
        LogicalType::Geometry(GeometrySubtype::GEOMETRYCOLLECTION, 999999),
        LogicalType::Geometry(GeometrySubtype::LINESTRING, 3857),
    };
    for (size_t i = 0; i < 8; ++i) {
      EXPECT_TRUE(ct.columns[i].type_ref.IsResolved()) << "col " << i;
      EXPECT_EQ(ct.columns[i].type, expected_types[i]) << "col " << i;
    }

    EXPECT_EQ(ct.columns[0].type.GeomSubtype(), GeometrySubtype::ANY);
    EXPECT_EQ(ct.columns[0].type.GeomSrid(), 0);
    EXPECT_EQ(ct.columns[1].type.GeomSubtype(), GeometrySubtype::POINT);
    EXPECT_EQ(ct.columns[1].type.GeomSrid(), 0);
    EXPECT_EQ(ct.columns[2].type.GeomSubtype(), GeometrySubtype::POLYGON);
    EXPECT_EQ(ct.columns[2].type.GeomSrid(), 4326);
    EXPECT_EQ(ct.columns[3].type.ArrayElemType().GeomSubtype(),
              GeometrySubtype::MULTILINESTRING);
    EXPECT_EQ(ct.columns[3].type.ArrayElemType().GeomSrid(), 4326);
    EXPECT_EQ(ct.columns[4].type.GeomSubtype(), GeometrySubtype::ANY);
    EXPECT_EQ(ct.columns[4].type.GeomSrid(), 4326);

    const char* expected_type_sqls[] = {
        "geometry",
        "geometry(Point)",
        "geometry(Polygon,4326)",
        "geometry(MultiLineString,4326)[]",
        "geometry(Geometry,4326)",
        "geometry(Point)",
        "geometry(GeometryCollection,999999)",
        "geometry(LineString,3857)",
    };
    for (size_t i = 0; i < 8; ++i) {
      const std::string formatted_type =
          ast::FormatLogicalTypeSql(ct.columns[i].type);
      EXPECT_EQ(formatted_type, expected_type_sqls[i]) << "col " << i;
      auto reparsed_ddl =
          Parser::Parse("CREATE TABLE rt (c " + formatted_type + ");");
      ASSERT_TRUE(reparsed_ddl.ok())
          << formatted_type << ": " << reparsed_ddl.status().message();
      const auto& rt_ct =
          static_cast<const ast::CreateTableStmt&>(*reparsed_ddl.value()[0]);
      EXPECT_EQ(rt_ct.columns[0].type, ct.columns[i].type) << "col " << i;
    }
  }

  // 2. Quoted subtype names and mixed-case casts + `FormatExpr` round-trip.
  {
    const char* cast_sqls[] = {
        "CAST(x AS geometry)",
        "CAST(x AS geometry(Point))",
        "CAST(x AS geometry(Polygon,4326))",
        "CAST(x AS geometry(MultiLineString,4326)[])",
        "CAST(x AS geometry(Geometry,4326))",
        "CAST(x AS geometry(Point,0))",
        "CAST(x AS geometry('multipoint', 4326))",
    };
    const char* expected_fmt[] = {
        "CAST(x AS geometry)",
        "CAST(x AS geometry(Point))",
        "CAST(x AS geometry(Polygon,4326))",
        "CAST(x AS geometry(MultiLineString,4326)[])",
        "CAST(x AS geometry(Geometry,4326))",
        "CAST(x AS geometry(Point))",
        "CAST(x AS geometry(MultiPoint,4326))",
    };
    for (size_t i = 0; i < 7; ++i) {
      auto p1 = Parser::ParseExpr(cast_sqls[i]);
      ASSERT_TRUE(p1.ok()) << cast_sqls[i] << ": " << p1.status().message();
      const std::string formatted = ast::FormatExpr(*p1.value());
      EXPECT_EQ(formatted, expected_fmt[i]);

      auto p2 = Parser::ParseExpr(formatted);
      ASSERT_TRUE(p2.ok()) << formatted << ": " << p2.status().message();
      EXPECT_EQ(ast::FormatExpr(*p2.value()), formatted);
      ASSERT_EQ(p1.value()->kind, ast::ExprKind::TYPE_CAST);
      ASSERT_EQ(p2.value()->kind, ast::ExprKind::TYPE_CAST);
      EXPECT_EQ(
          static_cast<const ast::TypeCastExpr&>(*p1.value()).target_type,
          static_cast<const ast::TypeCastExpr&>(*p2.value()).target_type);
    }

    // Typed NULL geometry literal formatting round-trip.
    const LogicalType pt4326 =
        LogicalType::Geometry(GeometrySubtype::POINT, 4326);
    const ast::LiteralExpr null_geom(Value::Null(pt4326));
    const std::string null_sql = ast::FormatExpr(null_geom);
    EXPECT_EQ(null_sql, "CAST(NULL AS geometry(Point,4326))");
    auto reparsed_null = Parser::ParseExpr(null_sql);
    ASSERT_TRUE(reparsed_null.ok()) << reparsed_null.status().message();
    ASSERT_EQ(reparsed_null.value()->kind, ast::ExprKind::TYPE_CAST);
    EXPECT_EQ(
        static_cast<const ast::TypeCastExpr&>(*reparsed_null.value())
            .target_type,
        pt4326);
  }

  // 3. Invalid GEOMETRY type modifiers -> SQLSTATE 22023.
  const char* bad_geom_sqls[] = {
      "CREATE TABLE bad (g GEOMETRY(Bogus, 4326))",
      "CREATE TABLE bad (g GEOMETRY(Point, -1))",
      "CREATE TABLE bad (g GEOMETRY(Point, 1000000))",
      "CREATE TABLE bad (g GEOMETRY(Point, 4326, 1))",
      "CREATE TABLE bad (g GEOMETRY(4326))",
      "SELECT 'POINT(1 2)'::geometry(PointZ, 4326)",
  };
  for (const char* sql : bad_geom_sqls) {
    auto res = Parser::Parse(sql);
    EXPECT_FALSE(res.ok()) << sql;
    if (!res.ok()) {
      EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
          << sql << " -> " << res.status().message();
    }
  }
}

TEST(ParserTest, OverlapAndDistanceOperatorParsing) {
  auto parsed = Parser::Parse("SELECT a && b, a <-> b");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  ASSERT_EQ(parsed.value().size(), 1u);
  ASSERT_EQ(parsed.value()[0]->kind, ast::StmtKind::SELECT);

  const auto& sel = static_cast<const ast::SelectStmt&>(*parsed.value()[0]);
  ASSERT_EQ(sel.targets.size(), 2u);

  // `&&` must parse to `ast::BinaryOp::OVERLAPS` (not `FuncCallExpr("array_overlap")`).
  ASSERT_EQ(sel.targets[0].expr->kind, ast::ExprKind::BINARY_OP);
  const auto& bin_overlap =
      static_cast<const ast::BinaryOpExpr&>(*sel.targets[0].expr);
  EXPECT_EQ(bin_overlap.op, ast::BinaryOp::OVERLAPS);
  const std::string fmt_overlap = ast::FormatExpr(*sel.targets[0].expr);
  EXPECT_EQ(fmt_overlap, "(a && b)");
  auto re_overlap = Parser::ParseExpr(fmt_overlap);
  ASSERT_TRUE(re_overlap.ok()) << re_overlap.status().message();
  EXPECT_EQ(ast::FormatExpr(*re_overlap.value()), fmt_overlap);

  // `<->` must parse to `ast::BinaryOp::VEC_L2_DIST` and render `"(a <-> b)"`.
  ASSERT_EQ(sel.targets[1].expr->kind, ast::ExprKind::BINARY_OP);
  const auto& bin_dist =
      static_cast<const ast::BinaryOpExpr&>(*sel.targets[1].expr);
  EXPECT_EQ(bin_dist.op, ast::BinaryOp::VEC_L2_DIST);
  const std::string fmt_dist = ast::FormatExpr(*sel.targets[1].expr);
  EXPECT_EQ(fmt_dist, "(a <-> b)");
  auto re_dist = Parser::ParseExpr(fmt_dist);
  ASSERT_TRUE(re_dist.ok()) << re_dist.status().message();
  EXPECT_EQ(ast::FormatExpr(*re_dist.value()), fmt_dist);

  // DDL expression round-trip for CHECK (`&&`) and GENERATED (`<->`).
  auto ddl = Parser::Parse(
      "CREATE TABLE geo_ops_rt ("
      "  id INT PRIMARY KEY,"
      "  g GEOMETRY CHECK (g && 'POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))'),"
      "  dist FLOAT8 GENERATED ALWAYS AS (g <-> 'POINT(0 0)') STORED"
      ")");
  ASSERT_TRUE(ddl.ok()) << ddl.status().message();
  ASSERT_EQ(ddl.value().size(), 1u);
  const auto& ct = static_cast<const ast::CreateTableStmt&>(*ddl.value()[0]);
  ASSERT_EQ(ct.columns.size(), 3u);
  ASSERT_EQ(ct.columns[1].checks.size(), 1u);
  EXPECT_NE(ct.columns[1].checks[0].expr_sql.find("&&"), std::string::npos);
  auto rt_chk = Parser::ParseExpr(ct.columns[1].checks[0].expr_sql);
  ASSERT_TRUE(rt_chk.ok()) << rt_chk.status().message();
  EXPECT_EQ(rt_chk.value()->kind, ast::ExprKind::BINARY_OP);
  EXPECT_EQ(ast::FormatExpr(*rt_chk.value()), ct.columns[1].checks[0].expr_sql);

  EXPECT_NE(ct.columns[2].generated_expr_sql.find("<->"), std::string::npos);
  auto rt_gen = Parser::ParseExpr(ct.columns[2].generated_expr_sql);
  ASSERT_TRUE(rt_gen.ok()) << rt_gen.status().message();
  EXPECT_EQ(rt_gen.value()->kind, ast::ExprKind::BINARY_OP);
  EXPECT_EQ(ast::FormatExpr(*rt_gen.value()),
            ct.columns[2].generated_expr_sql);
}

TEST(ParserTest, ColumnRefExprPartsAccessorsAndEmptySafety) {
  // Empty `parts` must never read out of bounds and must not appear unqualified.
  ast::ColumnRefExpr empty_ref(std::vector<std::string>{});
  EXPECT_TRUE(empty_ref.parts.empty());
  EXPECT_FALSE(empty_ref.is_unqualified());
  EXPECT_EQ(empty_ref.schema_name(), "");
  EXPECT_EQ(empty_ref.table_name(), "");
  EXPECT_EQ(empty_ref.column_name(), "");
  EXPECT_EQ(ast::FormatExpr(empty_ref), "");

  // 1-part: `col`
  auto p1 = Parser::ParseExpr("col");
  ASSERT_TRUE(p1.ok()) << p1.status().message();
  ASSERT_EQ(p1.value()->kind, ast::ExprKind::COLUMN_REF);
  const auto& c1 = static_cast<const ast::ColumnRefExpr&>(*p1.value());
  EXPECT_EQ(c1.parts, (std::vector<std::string>{"col"}));
  EXPECT_TRUE(c1.is_unqualified());
  EXPECT_EQ(c1.schema_name(), "");
  EXPECT_EQ(c1.table_name(), "");
  EXPECT_EQ(c1.column_name(), "col");
  EXPECT_EQ(ast::FormatExpr(c1), "col");

  // 2-part: `tbl.col`
  auto p2 = Parser::ParseExpr("tbl.col");
  ASSERT_TRUE(p2.ok()) << p2.status().message();
  ASSERT_EQ(p2.value()->kind, ast::ExprKind::COLUMN_REF);
  const auto& c2 = static_cast<const ast::ColumnRefExpr&>(*p2.value());
  EXPECT_EQ(c2.parts, (std::vector<std::string>{"tbl", "col"}));
  EXPECT_FALSE(c2.is_unqualified());
  EXPECT_EQ(c2.schema_name(), "");
  EXPECT_EQ(c2.table_name(), "tbl");
  EXPECT_EQ(c2.column_name(), "col");
  EXPECT_EQ(ast::FormatExpr(c2), "tbl.col");

  // 3-part: `sch.tbl.col`
  auto p3 = Parser::ParseExpr("sch.tbl.col");
  ASSERT_TRUE(p3.ok()) << p3.status().message();
  ASSERT_EQ(p3.value()->kind, ast::ExprKind::COLUMN_REF);
  const auto& c3 = static_cast<const ast::ColumnRefExpr&>(*p3.value());
  EXPECT_EQ(c3.parts, (std::vector<std::string>{"sch", "tbl", "col"}));
  EXPECT_FALSE(c3.is_unqualified());
  EXPECT_EQ(c3.schema_name(), "sch");
  EXPECT_EQ(c3.table_name(), "tbl");
  EXPECT_EQ(c3.column_name(), "col");
  EXPECT_EQ(ast::FormatExpr(c3), "sch.tbl.col");

  // 4-part: `sch.tbl.col.field` (field chain starts at `parts[3]`)
  auto p4 = Parser::ParseExpr("sch.tbl.col.field");
  ASSERT_TRUE(p4.ok()) << p4.status().message();
  ASSERT_EQ(p4.value()->kind, ast::ExprKind::COLUMN_REF);
  const auto& c4 = static_cast<const ast::ColumnRefExpr&>(*p4.value());
  EXPECT_EQ(c4.parts, (std::vector<std::string>{"sch", "tbl", "col", "field"}));
  EXPECT_FALSE(c4.is_unqualified());
  EXPECT_EQ(c4.schema_name(), "sch");
  EXPECT_EQ(c4.table_name(), "tbl");
  EXPECT_EQ(c4.column_name(), "col");
  EXPECT_EQ(ast::FormatExpr(c4), "sch.tbl.col.field");

  // 5-part constructed ref: accessors stay bounded to `parts[0..2]`.
  ast::ColumnRefExpr c5(
      std::vector<std::string>{"sch", "tbl", "col", "f1", "f2"});
  EXPECT_FALSE(c5.is_unqualified());
  EXPECT_EQ(c5.schema_name(), "sch");
  EXPECT_EQ(c5.table_name(), "tbl");
  EXPECT_EQ(c5.column_name(), "col");
  EXPECT_EQ(ast::FormatExpr(c5), "sch.tbl.col.f1.f2");

  // Convenience constructor builds `parts` in `(schema, table, column)` order.
  ast::ColumnRefExpr ctor_ref("col", "tbl", "sch");
  EXPECT_EQ(ctor_ref.parts, (std::vector<std::string>{"sch", "tbl", "col"}));
  EXPECT_FALSE(ctor_ref.is_unqualified());
  EXPECT_EQ(ctor_ref.schema_name(), "sch");
  EXPECT_EQ(ctor_ref.table_name(), "tbl");
  EXPECT_EQ(ctor_ref.column_name(), "col");
}
