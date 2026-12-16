// =============================================================================
// tests/integration/sql_json_test.cpp — PG 17/18 SQL/JSON Integration Tests
// =============================================================================
//
// End-to-end integration tests verifying PostgreSQL 17/18 Standard SQL/JSON:
//   - Constructors: `JSON_OBJECT`, `JSON_ARRAY` (value list & subquery),
//     `JSON(...)`, `JSON_SCALAR`, `JSON_SERIALIZE`
//   - `IS [NOT] JSON` on `TEXT`/`JSONB`/`BYTEA` + persistent `CHECK` /
//     `DEFAULT` / `GENERATED STORED` / partial index across `Database` reopen
//   - Query functions: `JSON_EXISTS`, `JSON_VALUE`, `JSON_QUERY` (Task 4)
//   - Aggregates & general per-aggregate `ORDER BY` + external spill (Task 6)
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

class SqlJsonTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_sql_json_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(db_dir_);
  }

  void OpenDb() {
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  void ReopenDb() {
    db_.reset();
    OpenDb();
  }

  QueryResult ExecOk(Session& s, std::string_view sql) {
    auto res = s.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  "
                          << (res.ok() ? "" : res.status().message());
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  void ExpectError(Session& s, std::string_view sql, SqlState expected_state) {
    auto res = s.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected error for SQL: " << sql;
    if (!res.ok()) {
      EXPECT_EQ(res.status().sql_state(), expected_state)
          << "SQL: " << sql << " msg: " << res.status().message();
    }
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(SqlJsonTest, ConstructorsAndJsonArraySubquery) {
  Session s(db_.get());

  // 1. `JSON_OBJECT`: empty, NULL ON NULL (default), ABSENT ON NULL,
  //    FORMAT JSON, WITHOUT UNIQUE KEYS (last wins), RETURNING text/bytea.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  JSON_OBJECT()::text, "
        "  JSON_OBJECT('a': 1, 'b': NULL)::text, "
        "  JSON_OBJECT('a': 1, 'b': NULL ABSENT ON NULL)::text, "
        "  JSON_OBJECT('k': '[1,2]' FORMAT JSON)::text, "
        "  JSON_OBJECT('a': 1, 'a': 2 WITHOUT UNIQUE KEYS)::text, "
        "  JSON_OBJECT('x': 'hi' RETURNING text), "
        "  encode(JSON_OBJECT('x': 1 RETURNING bytea), 'escape')");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].ToPgText(), "{}");
    EXPECT_EQ(r.rows[0][1].ToPgText(), "{\"a\": 1, \"b\": null}");
    EXPECT_EQ(r.rows[0][2].ToPgText(), "{\"a\": 1}");
    EXPECT_EQ(r.rows[0][3].ToPgText(), "{\"k\": [1, 2]}");
    EXPECT_EQ(r.rows[0][4].ToPgText(), "{\"a\": 2}");
    EXPECT_EQ(r.rows[0][5].Type().id, TypeId::TEXT);
    EXPECT_EQ(r.rows[0][5].GetText(), "{\"x\": \"hi\"}");
    EXPECT_EQ(r.rows[0][6].GetText(), "{\"x\": 1}");
  }

  // `JSON_OBJECT` error cases: duplicate key with `WITH UNIQUE KEYS` (`22030`)
  // and NULL key (`22004`).
  ExpectError(s, "SELECT JSON_OBJECT('a': 1, 'a': 2 WITH UNIQUE KEYS)",
              SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE);
  ExpectError(s, "SELECT JSON_OBJECT(NULL: 1)",
              SqlState::NULL_VALUE_NOT_ALLOWED);

  // 2. `JSON_ARRAY` value-list form: empty, default ABSENT ON NULL, NULL ON
  //    NULL, FORMAT JSON, RETURNING text/bytea.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  JSON_ARRAY()::text, "
        "  JSON_ARRAY(1, NULL, 'x')::text, "
        "  JSON_ARRAY(1, NULL, 'x' NULL ON NULL)::text, "
        "  JSON_ARRAY('{\"a\":1}' FORMAT JSON, 2)::text, "
        "  JSON_ARRAY(1, 2 RETURNING text), "
        "  encode(JSON_ARRAY(1, 2 RETURNING bytea), 'escape')");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].ToPgText(), "[]");
    EXPECT_EQ(r.rows[0][1].ToPgText(), "[1, \"x\"]");
    EXPECT_EQ(r.rows[0][2].ToPgText(), "[1, null, \"x\"]");
    EXPECT_EQ(r.rows[0][3].ToPgText(), "[{\"a\": 1}, 2]");
    EXPECT_EQ(r.rows[0][4].Type().id, TypeId::TEXT);
    EXPECT_EQ(r.rows[0][4].GetText(), "[1, 2]");
    EXPECT_EQ(r.rows[0][5].GetText(), "[1, 2]");
  }

  // 3. `JSON(...)`, `JSON_SCALAR(...)`, and `JSON_SERIALIZE(...)`.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  JSON('{\"a\": 1, \"a\": 2}')::text, "
        "  JSON(NULL::text), "
        "  JSON_SCALAR(42)::text, "
        "  JSON_SCALAR('hello')::text, "
        "  JSON_SCALAR(NULL::int4), "
        "  JSON_SERIALIZE('{\"b\":1,\"a\":2}'::jsonb), "
        "  encode(JSON_SERIALIZE('{\"a\":1}'::jsonb RETURNING bytea), "
        "'escape'), "
        "  JSON_SERIALIZE('{\"k\": 1}' FORMAT JSON RETURNING text)");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].ToPgText(), "{\"a\": 2}");
    EXPECT_TRUE(r.rows[0][1].IsNull());
    EXPECT_EQ(r.rows[0][2].ToPgText(), "42");
    EXPECT_EQ(r.rows[0][3].ToPgText(), "\"hello\"");
    EXPECT_TRUE(r.rows[0][4].IsNull());
    EXPECT_EQ(r.rows[0][5].Type().id, TypeId::TEXT);
    EXPECT_EQ(r.rows[0][5].GetText(), "{\"a\": 2, \"b\": 1}");
    EXPECT_EQ(r.rows[0][6].GetText(), "{\"a\": 1}");
    EXPECT_EQ(r.rows[0][7].GetText(), "{\"k\": 1}");
  }

  ExpectError(s, "SELECT JSON('{\"a\": 1, \"a\": 2}' WITH UNIQUE KEYS)",
              SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE);
  ExpectError(s, "SELECT JSON('{bad')", SqlState::INVALID_JSON_TEXT);
  ExpectError(s, "SELECT JSON('\\xff'::bytea)",
              SqlState::CHARACTER_NOT_IN_REPERTOIRE);

  // 4. `JSON_ARRAY(SELECT ...)`: uncorrelated, empty, correlated, FORMAT JSON,
  //    RETURNING text, and multi-column rejection.
  ExecOk(s, "CREATE TABLE groups_t (gid INT PRIMARY KEY)");
  ExecOk(s, "CREATE TABLE items_t (id INT PRIMARY KEY, gid INT, v TEXT)");
  ExecOk(s, "INSERT INTO groups_t VALUES (1), (2), (3)");
  ExecOk(s,
         "INSERT INTO items_t VALUES "
         "(1, 1, 'a'), (2, 1, NULL), (3, 1, 'b'), (4, 2, '{\"x\":1}')");

  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  JSON_ARRAY(SELECT v FROM items_t WHERE gid = 1 ORDER BY id)::text, "
        "  JSON_ARRAY(SELECT v FROM items_t WHERE gid = 99)::text, "
        "  JSON_ARRAY(SELECT v FROM items_t WHERE gid = 2 FORMAT JSON "
        "             RETURNING text)");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].ToPgText(), "[\"a\", \"b\"]");
    EXPECT_EQ(r.rows[0][1].ToPgText(), "[]");
    EXPECT_EQ(r.rows[0][2].Type().id, TypeId::TEXT);
    EXPECT_EQ(r.rows[0][2].GetText(), "[{\"x\": 1}]");
  }

  {
    auto r = ExecOk(
        s,
        "SELECT g.gid, "
        "       JSON_ARRAY(SELECT i.v FROM items_t i WHERE i.gid = g.gid "
        "                  ORDER BY i.id)::text "
        "FROM groups_t g ORDER BY g.gid");
    ASSERT_EQ(r.rows.size(), 3u);
    EXPECT_EQ(r.rows[0][1].ToPgText(), "[\"a\", \"b\"]");
    EXPECT_EQ(r.rows[1][1].ToPgText(), "[\"{\\\"x\\\":1}\"]");
    EXPECT_EQ(r.rows[2][1].ToPgText(), "[]");
  }

  ExpectError(s, "SELECT JSON_ARRAY(SELECT id, v FROM items_t)",
              SqlState::SYNTAX_ERROR);
}

TEST_F(SqlJsonTest, IsJsonByteaAndDdlPersistenceAndImmutability) {
  {
    Session s(db_.get());

    // `IS JSON` on `BYTEA` (valid UTF-8 JSON, invalid UTF-8 -> false, invalid
    // JSON -> false, NULL -> NULL).
    auto r = ExecOk(
        s,
        "SELECT "
        "  '{\"a\":1}'::bytea IS JSON OBJECT, "
        "  '{\"a\":1,\"a\":2}'::bytea IS JSON OBJECT WITH UNIQUE KEYS, "
        "  '\\xff'::bytea IS JSON, "
        "  '\\xff'::bytea IS NOT JSON, "
        "  NULL::bytea IS JSON");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_TRUE(r.rows[0][0].GetBool());
    EXPECT_FALSE(r.rows[0][1].GetBool());
    EXPECT_FALSE(r.rows[0][2].GetBool());
    EXPECT_TRUE(r.rows[0][3].GetBool());
    EXPECT_TRUE(r.rows[0][4].IsNull());

    // Persistent `CHECK (doc IS JSON OBJECT WITH UNIQUE KEYS)`, `DEFAULT`,
    // `GENERATED STORED`, and partial index `WHERE (doc IS JSON OBJECT)`.
    ExecOk(s,
           "CREATE TABLE docs_ddl ("
           "  id INT PRIMARY KEY, "
           "  raw TEXT CHECK (raw IS JSON OBJECT WITH UNIQUE KEYS), "
           "  meta JSONB DEFAULT JSON_OBJECT('v': 1), "
           "  tag JSONB GENERATED ALWAYS AS (JSON_OBJECT('id': id)) STORED"
           ")");
    ExecOk(s,
           "CREATE INDEX idx_docs_ddl_valid ON docs_ddl (id) "
           "WHERE (raw IS JSON OBJECT)");
    ExecOk(s, "INSERT INTO docs_ddl (id, raw) VALUES (1, '{\"a\": 1}')");
    ExpectError(s,
                "INSERT INTO docs_ddl (id, raw) VALUES (2, '{\"a\":1,\"a\":2}')",
                SqlState::CHECK_VIOLATION);

    // Immutability rejection: `TIMESTAMPTZ` inside `JSON_OBJECT` /
    // `JSON_SCALAR` depends on session `TimeZone` (`STABLE`, not `IMMUTABLE`).
    ExecOk(s, "CREATE TABLE tz_tbl (id INT PRIMARY KEY, ts TIMESTAMPTZ)");
    ExpectError(s,
                "CREATE TABLE tz_bad ("
                "  ts TIMESTAMPTZ, "
                "  j JSONB GENERATED ALWAYS AS (JSON_OBJECT('ts': ts)) STORED"
                ")",
                SqlState::INVALID_OBJECT_DEFINITION);
    ExpectError(s, "CREATE INDEX idx_tz_scalar ON tz_tbl ((JSON_SCALAR(ts)))",
                SqlState::INVALID_OBJECT_DEFINITION);
  }

  // Reopen the database to prove canonical `ast::FormatExpr` DDL round-trip!
  ReopenDb();
  {
    Session s(db_.get());
    auto r = ExecOk(s, "SELECT id, raw, meta::text, tag::text FROM docs_ddl");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][2].GetText(), "{\"v\": 1}");
    EXPECT_EQ(r.rows[0][3].GetText(), "{\"id\": 1}");

    // Persisted CHECK, DEFAULT, and GENERATED STORED still work after reopen.
    ExecOk(s, "INSERT INTO docs_ddl (id, raw) VALUES (3, '{\"ok\": true}')");
    ExpectError(s, "INSERT INTO docs_ddl (id, raw) VALUES (4, '[1, 2]')",
                SqlState::CHECK_VIOLATION);

    auto r2 = ExecOk(
        s,
        "SELECT id, meta::text, tag::text FROM docs_ddl WHERE raw IS JSON OBJECT "
        "ORDER BY id");
    ASSERT_EQ(r2.rows.size(), 2u);
    EXPECT_EQ(r2.rows[1][0].GetInt4(), 3);
    EXPECT_EQ(r2.rows[1][1].GetText(), "{\"v\": 1}");
    EXPECT_EQ(r2.rows[1][2].GetText(), "{\"id\": 3}");
  }
}

TEST_F(SqlJsonTest, JsonExistsValueQueryAndLazyDefaults) {
  Session s(db_.get());

  // 1. `JSON_EXISTS` with PASSING, ON ERROR behaviors, and NULL propagation.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  JSON_EXISTS('{\"a\": 10}'::jsonb, '$.a'), "
        "  JSON_EXISTS('{\"a\": 10}'::jsonb, '$.b'), "
        "  JSON_EXISTS('{\"a\": 10}'::jsonb, '$.a ? (@ == $v)' PASSING 10 AS v), "
        "  JSON_EXISTS('{\"a\": 10}'::jsonb, 'strict $.b'), "
        "  JSON_EXISTS('{\"a\": 10}'::jsonb, 'strict $.b' TRUE ON ERROR), "
        "  JSON_EXISTS('{\"a\": 10}'::jsonb, 'strict $.b' UNKNOWN ON ERROR), "
        "  JSON_EXISTS(NULL::jsonb, '$.a'), "
        "  JSON_EXISTS('{\"a\": 1}'::jsonb, NULL::jsonpath)");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_TRUE(r.rows[0][0].GetBool());
    EXPECT_FALSE(r.rows[0][1].GetBool());
    EXPECT_TRUE(r.rows[0][2].GetBool());
    EXPECT_FALSE(r.rows[0][3].GetBool());
    EXPECT_TRUE(r.rows[0][4].GetBool());
    EXPECT_TRUE(r.rows[0][5].IsNull());
    EXPECT_TRUE(r.rows[0][6].IsNull());
    EXPECT_TRUE(r.rows[0][7].IsNull());
  }
  ExpectError(s,
              "SELECT JSON_EXISTS('{\"a\": 1}'::jsonb, 'strict $.b' ERROR ON ERROR)",
              SqlState::SQL_JSON_MEMBER_NOT_FOUND);

  // 2. `JSON_VALUE`: scalar extraction, RETURNING types, JSON `null` -> SQL NULL
  //    (must NOT trigger ON EMPTY / ON ERROR), and error SQLSTATEs.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  JSON_VALUE('{\"email\": \"a@b.c\"}'::jsonb, '$.email'), "
        "  JSON_VALUE('{\"n\": 42}'::jsonb, '$.n' RETURNING int4), "
        "  JSON_VALUE('{\"p\": \"12.34\"}'::jsonb, '$.p' RETURNING numeric(10, 2)), "
        "  JSON_VALUE('{\"x\": null}'::jsonb, '$.x' RETURNING int4 DEFAULT 99 ON EMPTY DEFAULT -1 ON ERROR), "
        "  JSON_VALUE('{\"a\": 1}'::jsonb, '$.missing' RETURNING int4 DEFAULT 77 ON EMPTY), "
        "  JSON_VALUE('{\"a\": \"oops\"}'::jsonb, '$.a' RETURNING int4 DEFAULT -5 ON ERROR), "
        "  JSON_VALUE('{\"a\": 1}'::jsonb, '$.a' RETURNING int4 DEFAULT (1/0) ON EMPTY DEFAULT (1/0) ON ERROR)");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].Type().id, TypeId::TEXT);
    EXPECT_EQ(r.rows[0][0].GetText(), "a@b.c");
    EXPECT_EQ(r.rows[0][1].GetInt4(), 42);
    EXPECT_EQ(r.rows[0][2].ToPgText(), "12.34");
    EXPECT_TRUE(r.rows[0][3].IsNull());
    EXPECT_EQ(r.rows[0][4].GetInt4(), 77);
    EXPECT_EQ(r.rows[0][5].GetInt4(), -5);
    EXPECT_EQ(r.rows[0][6].GetInt4(), 1);
  }
  ExpectError(s, "SELECT JSON_VALUE('{\"a\": 1}'::jsonb, '$.b' ERROR ON EMPTY)",
              SqlState::NO_SQL_JSON_ITEM);
  ExpectError(s, "SELECT JSON_VALUE('[1, 2]'::jsonb, '$[*]' ERROR ON ERROR)",
              SqlState::MORE_THAN_ONE_SQL_JSON_ITEM);
  ExpectError(s,
              "SELECT JSON_VALUE('{\"a\": [1, 2]}'::jsonb, '$.a' ERROR ON ERROR)",
              SqlState::SQL_JSON_SCALAR_REQUIRED);
  // Malformed `TEXT FORMAT JSON` context raises `22032`, NOT caught by ON ERROR.
  ExpectError(
      s,
      "SELECT JSON_VALUE('{bad' FORMAT JSON, '$.a' DEFAULT 'x' ON ERROR)",
      SqlState::INVALID_JSON_TEXT);

  // 3. `JSON_QUERY`: WRAPPER, QUOTES, JSON `null` preserved as `'null'::jsonb`,
  //    EMPTY ARRAY / EMPTY OBJECT, and RETURNING array.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  JSON_QUERY('{\"a\": [1, 2]}'::jsonb, '$.a')::text, "
        "  JSON_QUERY('{\"a\": null}'::jsonb, '$.a')::text, "
        "  JSON_QUERY('[1, 2, 3]'::jsonb, '$[*]' WITH UNCONDITIONAL WRAPPER)::text, "
        "  JSON_QUERY('{\"a\": 1}'::jsonb, '$.missing' WITH UNCONDITIONAL WRAPPER)::text, "
        "  JSON_QUERY('{\"a\": 1}'::jsonb, '$.a' WITH CONDITIONAL WRAPPER)::text, "
        "  JSON_QUERY('{\"a\": [1, 2]}'::jsonb, '$.a' WITH CONDITIONAL WRAPPER)::text, "
        "  JSON_QUERY('{\"s\": \"hi\"}'::jsonb, '$.s' RETURNING text KEEP QUOTES), "
        "  JSON_QUERY('{\"s\": \"hi\"}'::jsonb, '$.s' RETURNING text OMIT QUOTES), "
        "  JSON_QUERY('{\"a\": 1}'::jsonb, '$.missing' EMPTY ARRAY ON EMPTY)::text, "
        "  JSON_QUERY('{\"a\": 1}'::jsonb, '$.missing' EMPTY OBJECT ON EMPTY)::text, "
        "  JSON_QUERY('{\"nums\": [10, 20]}'::jsonb, '$.nums' RETURNING int4[])::text");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].ToPgText(), "[1, 2]");
    ASSERT_FALSE(r.rows[0][1].IsNull());
    EXPECT_EQ(r.rows[0][1].ToPgText(), "null");
    EXPECT_EQ(r.rows[0][2].ToPgText(), "[1, 2, 3]");
    EXPECT_EQ(r.rows[0][3].ToPgText(), "[]");
    EXPECT_EQ(r.rows[0][4].ToPgText(), "[1]");
    EXPECT_EQ(r.rows[0][5].ToPgText(), "[1, 2]");
    EXPECT_EQ(r.rows[0][6].GetText(), "\"hi\"");
    EXPECT_EQ(r.rows[0][7].GetText(), "hi");
    EXPECT_EQ(r.rows[0][8].ToPgText(), "[]");
    EXPECT_EQ(r.rows[0][9].ToPgText(), "{}");
    EXPECT_EQ(r.rows[0][10].ToPgText(), "{10,20}");
  }
  ExpectError(
      s, "SELECT JSON_QUERY('{\"s\":\"a\"}'::jsonb, '$.s' RETURNING jsonb OMIT QUOTES)",
      SqlState::SYNTAX_ERROR);

  // 4. Mixed-chunk lazy `DEFAULT` evaluation: `on_empty_expr` ONLY runs on empty
  //    rows, and `on_error_expr` ONLY runs on error rows.
  ExecOk(s, "CREATE TABLE lazy_t (id INT PRIMARY KEY, doc JSONB, p JSONPATH)");
  ExecOk(s,
         "INSERT INTO lazy_t VALUES "
         "(1, '{\"a\": 10}', '$.a'), "
         "(2, '{\"b\": 20}', '$.a'), "
         "(3, '{\"a\": \"bad\"}', '$.a')");
  {
    auto r = ExecOk(
        s,
        "SELECT id, "
        "       JSON_VALUE(doc, p RETURNING int4 "
        "         DEFAULT (CASE WHEN id = 2 THEN -2 ELSE 1/0 END) ON EMPTY "
        "         DEFAULT (CASE WHEN id = 3 THEN -3 ELSE 1/0 END) ON ERROR) "
        "FROM lazy_t ORDER BY id");
    ASSERT_EQ(r.rows.size(), 3u);
    EXPECT_EQ(r.rows[0][1].GetInt4(), 10);
    EXPECT_EQ(r.rows[1][1].GetInt4(), -2);
    EXPECT_EQ(r.rows[2][1].GetInt4(), -3);
  }

  // 5. Prepared `$1` `JSONPATH` parameter inference (OID 4072) + `PASSING $2`.
  {
    auto parse_st = s.Parse(
        "p_json_q",
        "SELECT id, JSON_VALUE(doc, $1 PASSING $2 AS lim RETURNING int4) "
        "FROM lazy_t WHERE JSON_EXISTS(doc, $1 PASSING $2 AS lim) ORDER BY id",
        {0u, 23u});
    ASSERT_TRUE(parse_st.ok()) << parse_st.message();
    auto desc = s.DescribeStatement("p_json_q");
    ASSERT_TRUE(desc.ok()) << desc.status().message();
    ASSERT_EQ(desc.value().param_types.size(), 2u);
    EXPECT_EQ(desc.value().param_types[0].PgOid(), 4072u);

    auto bind_st = s.BindText(
        "port_json_q", "p_json_q",
        {std::optional<std::string>("$.a ? (@ >= $lim)"),
         std::optional<std::string>("5")});
    ASSERT_TRUE(bind_st.ok()) << bind_st.message();
    auto exec_res = s.ExecutePortal("port_json_q", 0);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    ASSERT_EQ(exec_res.value().rows.size(), 1u);
    EXPECT_EQ(exec_res.value().rows[0][0].GetInt4(), 1);
    EXPECT_EQ(exec_res.value().rows[0][1].GetInt4(), 10);
    ASSERT_TRUE(s.CloseStatement("p_json_q").ok());
  }
}

TEST_F(SqlJsonTest, JsonQueryExprDdlPersistenceAndImmutability) {
  {
    Session s(db_.get());
    ExecOk(s,
           "CREATE TABLE orders_json ("
           "  id INT PRIMARY KEY, "
           "  doc JSONB CHECK (JSON_EXISTS(doc, '$.id')), "
           "  code INT GENERATED ALWAYS AS "
           "    (JSON_VALUE(doc, '$.code' RETURNING int4 DEFAULT 0 ON EMPTY)) STORED, "
           "  ts TIMESTAMPTZ, "
           "  p JSONPATH"
           ")");
    ExecOk(s,
           "CREATE INDEX idx_orders_email ON orders_json "
           "((JSON_VALUE(doc, '$.email')))");
    ExecOk(s,
           "INSERT INTO orders_json (id, doc) VALUES "
           "(1, '{\"id\": 1, \"code\": 42, \"email\": \"a@x.io\"}'), "
           "(2, '{\"id\": 2, \"email\": \"b@x.io\"}')");
    ExpectError(s,
                "INSERT INTO orders_json (id, doc) VALUES (3, '{\"no_id\": 1}')",
                SqlState::CHECK_VIOLATION);

    // Immutability rejections (`42P17` / `INVALID_OBJECT_DEFINITION`):
    // TIMESTAMPTZ returning, `.datetime()` in path, TIMESTAMPTZ in PASSING,
    // and non-constant path column.
    ExpectError(
        s,
        "CREATE INDEX idx_bad_tz ON orders_json "
        "((JSON_VALUE(doc, '$.ts' RETURNING timestamptz)))",
        SqlState::INVALID_OBJECT_DEFINITION);
    ExpectError(
        s,
        "CREATE INDEX idx_bad_dt ON orders_json "
        "((JSON_EXISTS(doc, '$.d.datetime()')))",
        SqlState::INVALID_OBJECT_DEFINITION);
    ExpectError(
        s,
        "CREATE INDEX idx_bad_pass_tz ON orders_json "
        "((JSON_EXISTS(doc, '$.a ? (@ == $v)' PASSING ts AS v)))",
        SqlState::INVALID_OBJECT_DEFINITION);
    ExpectError(
        s,
        "CREATE INDEX idx_bad_dyn_path ON orders_json "
        "((JSON_VALUE(doc, p)))",
        SqlState::INVALID_OBJECT_DEFINITION);
  }

  // Reopen DB to verify persisted CHECK, GENERATED STORED, and expression index.
  ReopenDb();
  {
    Session s(db_.get());
    ExecOk(s,
           "INSERT INTO orders_json (id, doc) VALUES "
           "(4, '{\"id\": 4, \"code\": 99, \"email\": \"c@x.io\"}')");
    ExpectError(s,
                "INSERT INTO orders_json (id, doc) VALUES (5, '{}')",
                SqlState::CHECK_VIOLATION);
    auto r = ExecOk(s,
                    "SELECT id, code FROM orders_json "
                    "WHERE JSON_VALUE(doc, '$.email') = 'c@x.io'");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 4);
    EXPECT_EQ(r.rows[0][1].GetInt4(), 99);
  }
}

}  // namespace
}  // namespace rocksql
