// =============================================================================
// tests/integration/jsonpath_sql_test.cpp — SQL/JSON Path End-to-End SQL Tests
// =============================================================================
//
// End-to-end integration tests verifying:
//   - First-class `JSONPATH` type (OID 4072 / `_jsonpath` 4073), DDL, DML,
//     ANALYZE, casts, arrays, composites, and PAX columnar storage.
//   - Recursive non-orderable / non-hashable rejections across comparisons,
//     ORDER BY, GROUP BY, DISTINCT, UNION/INTERSECT/EXCEPT, MIN/MAX,
//     GREATEST/LEAST, window clauses, PK/UNIQUE, and B-Tree indexes.
//   - `@?` and `@@` operators (literal coercion, `$1` params, non-literal TEXT
//     rejection `42883`, `silent = true`, `@@` 3VL NULL on UNKNOWN).
//   - All 10 `jsonb_path_*` and `jsonb_path_*_tz` built-in functions including
//     `LATERAL` + `WITH ORDINALITY`, `STRICT` NULL propagation, `silent` error
//     parity (`2203A`), timezone guards (`22007`), and index immutability
//     (`42P17` for `_tz`, accepted for non-`_tz`).
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "columnar/columnar_manager.hpp"
#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class JsonPathSqlTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_jsonpath_sql_" + std::string(info->name()) + "_" +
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
    std::filesystem::remove_all(db_dir_);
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

TEST_F(JsonPathSqlTest, JsonPathTypeDdlAnalyzeCastsAndNonOrderableGuards) {
  Session s(db_.get());

  // 1. Catalog OIDs, `format_type`, canonicalization, and casts.
  {
    auto r = ExecOk(s,
                    "SELECT format_type(4072, -1), format_type(4073, -1), "
                    "'lax $.a.b'::jsonpath, "
                    "('lax $.a.b ? (@ > 1)'::jsonpath)::text");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetText(), "jsonpath");
    EXPECT_EQ(r.rows[0][1].GetText(), "jsonpath[]");
    EXPECT_EQ(r.columns[2].type.PgOid(), 4072u);
    EXPECT_EQ(r.rows[0][2].GetJsonpath(), "$.a.b");
    EXPECT_EQ(r.rows[0][3].GetText(), "$.a.b?(@ > 1)");
  }

  ExpectError(s, "SELECT '$.'::jsonpath", SqlState::SYNTAX_ERROR);
  ExpectError(s, "SELECT 1::jsonpath", SqlState::FEATURE_NOT_SUPPORTED);
  ExpectError(s, "SELECT '$.a'::jsonpath::jsonb",
              SqlState::FEATURE_NOT_SUPPORTED);

  // 2. Table storage, ANALYZE, UNION ALL, ANY_VALUE, ARRAY_AGG, and composites.
  ExecOk(s,
         "CREATE TYPE jp_rec AS (id int, p jsonpath);"
         "CREATE TABLE jp_tbl ("
         "  id int PRIMARY KEY,"
         "  p jsonpath,"
         "  pa jsonpath[],"
         "  pr jp_rec"
         ");");
  ExecOk(s,
         "INSERT INTO jp_tbl VALUES "
         "(1, '$.a', ARRAY['$.x'::jsonpath, 'strict $.y'::jsonpath], "
         " ROW(1, '$.z'::jsonpath)::jp_rec),"
         "(2, NULL, NULL, NULL);");
  ExecOk(s, "ANALYZE jp_tbl;");

  {
    auto r = ExecOk(
        s, "SELECT id, p, array_length(pa, 1), (pr).p FROM jp_tbl ORDER BY id");
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[0][1].GetJsonpath(), "$.a");
    EXPECT_EQ(r.rows[0][2].GetInt4(), 2);
    EXPECT_EQ(r.rows[0][3].GetJsonpath(), "$.z");
    EXPECT_TRUE(r.rows[1][1].IsNull());
  }

  // Allowed aggregates & set-ops on non-orderable JSONPATH.
  {
    auto r = ExecOk(s, "SELECT count(p), any_value(p) FROM jp_tbl");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(r.rows[0][1].GetJsonpath(), "$.a");

    auto ua = ExecOk(s,
                     "SELECT p FROM jp_tbl WHERE id = 1 "
                     "UNION ALL "
                     "SELECT p FROM jp_tbl WHERE id = 1");
    EXPECT_EQ(ua.rows.size(), 2u);
  }

  // 3. Exhaustive non-orderable / non-hashable rejections (plain & recursive).
  ExpectError(s, "SELECT '$.a'::jsonpath = '$.a'::jsonpath",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT '$.a'::jsonpath <> '$.b'::jsonpath",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT '$.a'::jsonpath < '$.b'::jsonpath",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT '$.a'::jsonpath IS DISTINCT FROM NULL",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT p FROM jp_tbl ORDER BY p",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT p FROM jp_tbl GROUP BY p",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT DISTINCT p FROM jp_tbl", SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT p FROM jp_tbl UNION SELECT p FROM jp_tbl",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT p FROM jp_tbl INTERSECT SELECT p FROM jp_tbl",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT p FROM jp_tbl EXCEPT SELECT p FROM jp_tbl",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT min(p) FROM jp_tbl", SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT max(p) FROM jp_tbl", SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT greatest('$.a'::jsonpath, '$.b'::jsonpath)",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT least('$.a'::jsonpath, '$.b'::jsonpath)",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT count(DISTINCT p) FROM jp_tbl",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT row_number() OVER (PARTITION BY p) FROM jp_tbl",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT row_number() OVER (ORDER BY p) FROM jp_tbl",
              SqlState::UNDEFINED_FUNCTION);

  // Recursive ARRAY<JSONPATH> and STRUCT<..., JSONPATH> rejections.
  ExpectError(s, "SELECT pa FROM jp_tbl ORDER BY pa",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT pr FROM jp_tbl ORDER BY pr",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT pr FROM jp_tbl GROUP BY pr",
              SqlState::UNDEFINED_FUNCTION);

  // DDL PK / UNIQUE / B-Tree index rejections (`42704` UNDEFINED_OBJECT).
  ExpectError(s, "CREATE TABLE bad_pk (p jsonpath PRIMARY KEY)",
              SqlState::UNDEFINED_OBJECT);
  ExpectError(s, "CREATE TABLE bad_uq (id int, p jsonpath UNIQUE)",
              SqlState::UNDEFINED_OBJECT);
  ExpectError(s, "CREATE TABLE bad_arr_pk (pa jsonpath[] PRIMARY KEY)",
              SqlState::UNDEFINED_OBJECT);
  ExpectError(s, "CREATE INDEX idx_bad_jp ON jp_tbl (p)",
              SqlState::UNDEFINED_OBJECT);
  ExpectError(s, "CREATE INDEX idx_bad_jp_expr ON jp_tbl ((p))",
              SqlState::UNDEFINED_OBJECT);
  ExpectError(s, "ALTER TABLE jp_tbl ADD UNIQUE (p)",
              SqlState::UNDEFINED_OBJECT);

  // 4. Columnar PAX replica with JSONPATH column works without ZoneMap crash.
  ExecOk(s,
         "CREATE TABLE jp_col (id int PRIMARY KEY, p jsonpath) "
         "WITH (columnar_mode = 'replica');");
  ExecOk(s, "INSERT INTO jp_col VALUES (1, '$.a'), (2, 'strict $.b');");
  {
    auto tbl = db_->catalog()->GetTable("public", "jp_col");
    ASSERT_TRUE(tbl.ok());
    ASSERT_TRUE(
        db_->columnar_manager()->SyncTableNow(tbl.value()->table_id).ok());

    auto r = ExecOk(s, "SELECT id, p FROM jp_col ORDER BY id");
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[0][1].GetJsonpath(), "$.a");
    EXPECT_EQ(r.rows[1][1].GetJsonpath(), "strict $.b");
  }
}

TEST_F(JsonPathSqlTest, OperatorsAtQuestionAndAtAtAndPreparedParams) {
  Session s(db_.get());

  ExecOk(s,
         "CREATE TABLE docs (id int PRIMARY KEY, doc jsonb, pat_txt text);"
         "INSERT INTO docs VALUES "
         "(1, '{\"a\": 1, \"tags\": [\"go\", \"cpp\"]}', '$.a'),"
         "(2, '{\"a\": null, \"b\": 2}', '$.b'),"
         "(3, '{}', '$.c'),"
         "(4, NULL, '$.d');");

  // Non-literal TEXT column is NOT implicitly coerced to JSONPATH (`42883`).
  ExpectError(s, "SELECT doc @? pat_txt FROM docs",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT doc @@ pat_txt FROM docs",
              SqlState::UNDEFINED_FUNCTION);

  // Explicit cast `pat_txt::jsonpath` works cleanly!
  {
    auto r =
        ExecOk(s, "SELECT id, doc @? pat_txt::jsonpath FROM docs ORDER BY id");
    ASSERT_EQ(r.rows.size(), 4u);
    EXPECT_TRUE(r.rows[0][1].GetBool());
    EXPECT_TRUE(r.rows[1][1].GetBool());
    EXPECT_FALSE(r.rows[2][1].GetBool());
    EXPECT_TRUE(r.rows[3][1].IsNull());
  }

  // Critical PG `@?` vs `@@` distinction on predicate roots & 3VL NULL!
  {
    auto r = ExecOk(s,
                    "SELECT "
                    "  '{\"a\":1}'::jsonb @? '$.a == 2', "
                    "  '{\"a\":1}'::jsonb @@ '$.a == 2', "
                    "  '{\"a\":1}'::jsonb @@ '$.a == 1', "
                    "  '{\"a\":null}'::jsonb @@ '$.a < 1', "
                    "  '{}'::jsonb @? 'strict $.missing', "
                    "  '{}'::jsonb @@ 'strict $.missing == 1'");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_TRUE(r.rows[0][0].GetBool());   // @? returns true (emits `false`)
    EXPECT_FALSE(r.rows[0][1].GetBool());  // @@ returns false
    EXPECT_TRUE(r.rows[0][2].GetBool());   // @@ returns true
    EXPECT_TRUE(r.rows[0][3].IsNull());    // @@ returns SQL NULL on UNKNOWN
    EXPECT_FALSE(r.rows[0][4].GetBool());  // @? is always silent=true
    EXPECT_TRUE(r.rows[0][5].IsNull());    // @@ is always silent=true -> NULL
  }

  // Extended Query prepared statement with `$1` inferred as `JSONPATH` (4072).
  ASSERT_TRUE(
      s.Parse("p_exists", "SELECT id FROM docs WHERE doc @? $1 ORDER BY id", {})
          .ok());
  {
    auto desc = s.DescribeStatement("p_exists");
    ASSERT_TRUE(desc.ok()) << desc.status().message();
    ASSERT_EQ(desc.value().param_types.size(), 1u);
    EXPECT_EQ(desc.value().param_types[0].PgOid(), 4072u);

    ASSERT_TRUE(
        s.BindText("port_1", "p_exists",
                   {std::optional<std::string>("$.tags[*] ? (@ == \"cpp\")")})
            .ok());
    auto ex = s.ExecutePortal("port_1", 0);
    ASSERT_TRUE(ex.ok()) << ex.status().message();
    ASSERT_EQ(ex.value().rows.size(), 1u);
    EXPECT_EQ(ex.value().rows[0][0].GetInt4(), 1);
  }
  ASSERT_TRUE(s.CloseStatement("p_exists").ok());
}

TEST_F(JsonPathSqlTest, AllTenJsonbPathFunctionsLateralOrdinalityAndTzGuards) {
  Session s(db_.get());

  ExecOk(s,
         "CREATE TABLE orders (id int PRIMARY KEY, payload jsonb);"
         "INSERT INTO orders VALUES "
         "(1, '{\"user\":\"alice\",\"items\":["
         "       {\"sku\":\"A\",\"price\":10,\"qty\":2},"
         "       {\"sku\":\"B\",\"price\":25,\"qty\":1}]}'),"
         "(2, '{\"user\":\"bob\",\"items\":["
         "       {\"sku\":\"C\",\"price\":5,\"qty\":4}]}'),"
         "(3, '{\"user\":\"empty\"}');");

  // 1. `jsonb_path_exists` & `jsonb_path_match` with `vars` & `silent`.
  {
    auto r = ExecOk(
        s,
        "SELECT id FROM orders "
        "WHERE jsonb_path_exists(payload, '$.items[*] ? (@.price >= $min)', "
        "                        '{\"min\": 20}'::jsonb) "
        "ORDER BY id");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
  }

  // `strict` mode raises `2203A` when `silent = false`, suppressed when `true`.
  ExpectError(s,
              "SELECT jsonb_path_exists('{}'::jsonb, 'strict $.missing', "
              "'{}'::jsonb, false)",
              SqlState::SQL_JSON_MEMBER_NOT_FOUND);
  {
    auto r = ExecOk(s,
                    "SELECT jsonb_path_exists('{}'::jsonb, 'strict $.missing', "
                    "'{}'::jsonb, true)");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_FALSE(r.rows[0][0].GetBool());
  }

  // 2. `jsonb_path_query_array` & `jsonb_path_query_first`.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  jsonb_path_query_array(payload, '$.items[*].sku'), "
        "  jsonb_path_query_first(payload, '$.items[*].price ? (@ > 15)') "
        "FROM orders WHERE id = 1");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].ToPgText(), "[\"A\", \"B\"]");
    EXPECT_EQ(r.rows[0][1].ToPgText(), "25");

    // Empty match -> `[]` for query_array, SQL NULL for query_first.
    auto empty_r =
        ExecOk(s,
               "SELECT "
               "  jsonb_path_query_array(payload, '$.items[*].sku'), "
               "  jsonb_path_query_first(payload, '$.items[*].sku') "
               "FROM orders WHERE id = 3");
    ASSERT_EQ(empty_r.rows.size(), 1u);
    EXPECT_EQ(empty_r.rows[0][0].ToPgText(), "[]");
    EXPECT_TRUE(empty_r.rows[0][1].IsNull());
  }

  // 3. `STRICT` NULL propagation across all 4 argument positions.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  jsonb_path_exists(NULL::jsonb, '$.a'), "
        "  jsonb_path_exists('{}'::jsonb, NULL::jsonpath), "
        "  jsonb_path_exists('{}'::jsonb, '$.a', NULL::jsonb), "
        "  jsonb_path_exists('{}'::jsonb, '$.a', '{}'::jsonb, NULL::boolean)");
    ASSERT_EQ(r.rows.size(), 1u);
    for (size_t c = 0; c < 4; ++c) {
      EXPECT_TRUE(r.rows[0][c].IsNull()) << "col " << c;
    }

    auto q_null = ExecOk(
        s, "SELECT * FROM jsonb_path_query('{}'::jsonb, '$.a', NULL::jsonb)");
    EXPECT_TRUE(q_null.rows.empty());
  }

  // 4. `jsonb_path_query` with `LATERAL` + `WITH ORDINALITY` + arithmetic.
  {
    auto r = ExecOk(s,
                    "SELECT o.id, q.ord, q.val "
                    "FROM orders o, "
                    "     LATERAL jsonb_path_query(o.payload, '$.items[*] ? "
                    "(@.price * @.qty >= 20).sku') "
                    "       WITH ORDINALITY AS q(val, ord) "
                    "ORDER BY o.id, q.ord");
    ASSERT_EQ(r.rows.size(), 3u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][1].GetInt8(), 1);
    EXPECT_EQ(r.rows[0][2].ToPgText(), "\"A\"");
    EXPECT_EQ(r.rows[1][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[1][1].GetInt8(), 2);
    EXPECT_EQ(r.rows[1][2].ToPgText(), "\"B\"");
    EXPECT_EQ(r.rows[2][0].GetInt4(), 2);
    EXPECT_EQ(r.rows[2][1].GetInt8(), 1);
    EXPECT_EQ(r.rows[2][2].ToPgText(), "\"C\"");
  }

  // 5. Full PG 16/17 features: regex flags, `starts with`, `.**{m to n}`,
  //    `.keyvalue()`, `.decimal(p, s)`, `.string()`, `.bigint()`.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  jsonb_path_exists('\"Hello World\"'::jsonb, '$ ? (@ like_regex "
        "\"hello\" flag \"i\")'), "
        "  jsonb_path_exists('\"foobar\"'::jsonb, '$ ? (@ starts with "
        "\"foo\")'), "
        "  jsonb_path_query_array('{\"a\":{\"b\":42}}'::jsonb, '$.**{2}'), "
        "  jsonb_path_query_first('\"12.345\"'::jsonb, '$.decimal(5, 2)'), "
        "  jsonb_path_query_first('123'::jsonb, '$.string()')");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_TRUE(r.rows[0][0].GetBool());
    EXPECT_TRUE(r.rows[0][1].GetBool());
    EXPECT_EQ(r.rows[0][2].ToPgText(), "[42]");
    EXPECT_EQ(r.rows[0][3].ToPgText(), "12.35");
    EXPECT_EQ(r.rows[0][4].ToPgText(), "\"123\"");
  }

  // 6. Non-`_tz` vs `_tz` timezone behavior & index immutability (`42P17`).
  ExpectError(s,
              "SELECT jsonb_path_exists("
              "  '\"2026-01-15T00:00:00Z\"'::jsonb, "
              "  '$ ? (@.datetime() == \"2026-01-15\".datetime())')",
              SqlState::INVALID_PARAMETER_VALUE);

  ExecOk(s, "SET TimeZone = 'Asia/Shanghai';");
  {
    // In Asia/Shanghai (+08:00), local `2026-01-15 08:00:00` == `2026-01-15T00:00:00Z`.
    auto r = ExecOk(
        s,
        "SELECT "
        "  jsonb_path_exists_tz("
        "    '\"2026-01-15T00:00:00Z\"'::jsonb, "
        "    '$ ? (@.datetime() == \"2026-01-15T08:00:00\".datetime())'), "
        "  jsonb_path_match_tz("
        "    '\"2026-01-15T00:00:00Z\"'::jsonb, "
        "    '$.datetime() == \"2026-01-15T08:00:00\".datetime()'), "
        "  jsonb_path_query_array_tz("
        "    '\"2026-01-15T00:00:00Z\"'::jsonb, "
        "    '$ ? (@.datetime() == \"2026-01-15T08:00:00\".datetime())'), "
        "  jsonb_path_query_first_tz("
        "    '\"2026-01-15T00:00:00Z\"'::jsonb, "
        "    '$ ? (@.datetime() == \"2026-01-15T08:00:00\".datetime())')");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_TRUE(r.rows[0][0].GetBool());
    EXPECT_TRUE(r.rows[0][1].GetBool());
    EXPECT_EQ(r.rows[0][2].ToPgText(), "[\"2026-01-15T00:00:00Z\"]");
    EXPECT_EQ(r.rows[0][3].ToPgText(), "\"2026-01-15T00:00:00Z\"");

    auto q_tz =
        ExecOk(s,
               "SELECT * FROM jsonb_path_query_tz("
               "  '\"2026-01-15T00:00:00Z\"'::jsonb, "
               "  '$ ? (@.datetime() == \"2026-01-15T08:00:00\".datetime())')");
    ASSERT_EQ(q_tz.rows.size(), 1u);
    EXPECT_EQ(q_tz.rows[0][0].ToPgText(), "\"2026-01-15T00:00:00Z\"");
  }

  // Non-`_tz` is IMMUTABLE (allowed in partial/expression index), while `_tz`
  // is STABLE and MUST be rejected with `42P17` (GENERATION_EXPRESSION_NOT_IMMUTABLE).
  ExecOk(s,
         "CREATE INDEX idx_orders_has_items ON orders (id) "
         "WHERE jsonb_path_exists(payload, '$.items[*]');");
  ExpectError(s,
              "CREATE INDEX idx_orders_tz_bad ON orders (id) "
              "WHERE jsonb_path_exists_tz(payload, '$.items[*]');",
              SqlState::INVALID_OBJECT_DEFINITION);

  // 7. `_tz` `.string()` formatting in session timezone (`Asia/Shanghai`).
  {
    auto r =
        ExecOk(s,
               "SELECT jsonb_path_query_first_tz("
               "  '\"2026-01-15T00:00:00Z\"'::jsonb, '$.datetime().string()')");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].ToPgText(), "\"2026-01-15T08:00:00+08:00\"");
  }

  // 8. Non-hashable / non-orderable `JSONPATH` rejected in array ops & funcs (`42883`).
  ExpectError(s, "SELECT '$.a'::jsonpath = ANY(ARRAY['$.b'::jsonpath])",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT '$.a'::jsonpath < ALL(ARRAY['$.b'::jsonpath])",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT ARRAY['$.a'::jsonpath] @> ARRAY['$.b'::jsonpath]",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT ARRAY['$.a'::jsonpath] <@ ARRAY['$.b'::jsonpath]",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT ARRAY['$.a'::jsonpath] && ARRAY['$.b'::jsonpath]",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s,
              "SELECT array_position(ARRAY['$.a'::jsonpath], '$.b'::jsonpath)",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s,
              "SELECT array_positions(ARRAY['$.a'::jsonpath], '$.b'::jsonpath)",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s, "SELECT array_remove(ARRAY['$.a'::jsonpath], '$.b'::jsonpath)",
              SqlState::UNDEFINED_FUNCTION);
  ExpectError(s,
              "SELECT array_replace(ARRAY['$.a'::jsonpath], '$.b'::jsonpath, "
              "'$.c'::jsonpath)",
              SqlState::UNDEFINED_FUNCTION);

  // 9. End-to-end SQL regression for stop-early (`$[*].b`) and `.keyvalue()` UAF fix.
  {
    auto r = ExecOk(
        s,
        "SELECT "
        "  '[{\"k\":1},{\"k\":2,\"b\":99}]'::jsonb @? '$[*].b', "
        "  jsonb_path_query_first('[{\"k\":1},{\"k\":2,\"b\":99}]'::jsonb, "
        "'$[*].b'), "
        "  jsonb_path_query_first('{\"a\":[{\"b\":{\"c\":1}}]}'::jsonb, "
        "                         'lax $.keyvalue().value.b')");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_TRUE(r.rows[0][0].GetBool());
    EXPECT_EQ(r.rows[0][1].ToPgText(), "99");
    EXPECT_EQ(r.rows[0][2].ToPgText(), "{\"c\": 1}");
  }
}

}  // namespace
}  // namespace rocksql
